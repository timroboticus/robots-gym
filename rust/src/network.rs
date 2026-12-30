//! Networks that were trained elsewhere, as the programs of robots run them.

use std::collections::VecDeque;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, SystemTime};

/// Little-endian numbers, as `robots_gym.get` writes them.
struct Numbers<'a>(&'a [u8]);

impl Numbers<'_> {
    fn u32(&mut self) -> Result<u32, String> {
        let (head, rest) = self.0.split_first_chunk().ok_or("the file is cut off")?;
        self.0 = rest;
        Ok(u32::from_le_bytes(*head))
    }

    fn f32s(&mut self, count: usize) -> Result<Vec<f32>, String> {
        let read = |_| self.u32().map(f32::from_bits);
        (0..count).map(read).collect()
    }
}

#[derive(Clone)]
struct Layer {
    /// One row per output.
    weights: Vec<f32>,
    biases: Vec<f32>,
}

/// A file with a header begins with these bytes. One without begins with its count of layers, which is small.
const MAGIC: [u8; 4] = *b"RBNN";
/// The version of the header that [`Network::save`] writes: after [`MAGIC`] this number and the activation.
pub const VERSION: u32 = 1;
const ELU: u32 = 0;

/// A fully connected network with ELU between its layers.
#[derive(Clone)]
pub struct Network(Vec<Layer>);

impl Network {
    /// Reads a file with or without a header: the count of layers, then for each its rows, columns, weights
    /// (one row per output) and biases, all little-endian.
    pub fn load(file: &[u8], inputs: usize, outputs: usize) -> Result<Self, String> {
        let mut numbers = Numbers(file);
        if let Some(rest) = file.strip_prefix(&MAGIC) {
            numbers = Numbers(rest);
            let version = numbers.u32()?;
            if version != VERSION {
                return Err(format!(
                    "the file is of version {version}, this program reads {VERSION}"
                ));
            }
            if numbers.u32()? != ELU {
                return Err("its layers are joined by something other than ELU".into());
            }
        }
        let mut width = inputs;
        let mut layers = Vec::new();
        for _ in 0..numbers.u32()? {
            let (rows, columns) = (numbers.u32()? as usize, numbers.u32()? as usize);
            if columns != width {
                return Err(format!("a layer has {columns} inputs instead of {width}"));
            }
            layers.push(Layer {
                weights: numbers.f32s(rows * columns)?,
                biases: numbers.f32s(rows)?,
            });
            width = rows;
        }
        if width != outputs {
            return Err(format!("it has {width} outputs, for {outputs} joints"));
        }
        if !numbers.0.is_empty() {
            return Err(format!("{} bytes too many", numbers.0.len()));
        }
        let finite = |layer: &Layer| {
            layer
                .weights
                .iter()
                .chain(&layer.biases)
                .all(|v| v.is_finite())
        };
        if !layers.iter().all(finite) {
            return Err("some of its numbers are not finite".into());
        }
        Ok(Self(layers))
    }

    /// The file with a header, as [`Network::load`] reads it.
    pub fn save(&self) -> Vec<u8> {
        let mut file = MAGIC.to_vec();
        let mut put = |n: u32| file.extend(n.to_le_bytes());
        put(VERSION);
        put(ELU);
        put(self.0.len() as u32);
        for layer in &self.0 {
            let rows = layer.biases.len();
            put(rows as u32);
            put((layer.weights.len() / rows.max(1)) as u32);
            layer
                .weights
                .iter()
                .chain(&layer.biases)
                .for_each(|v| put(v.to_bits()));
        }
        file
    }

    pub fn run(&self, mut values: Vec<f32>) -> Vec<f32> {
        for (i, layer) in self.0.iter().enumerate() {
            if i > 0 {
                values.iter_mut().for_each(|v| {
                    if *v < 0.0 {
                        *v = v.exp_m1();
                    }
                });
            }
            let rows = layer.weights.chunks_exact(values.len());
            values = rows
                .zip(&layer.biases)
                .map(|(row, bias)| bias + row.iter().zip(&values).map(|(w, v)| w * v).sum::<f32>())
                .collect();
        }
        values
    }

    pub fn macs(&self) -> f64 {
        self.0.iter().map(|l| l.weights.len() as f64).sum()
    }
}

/// The last `count` rows after adding `row`, oldest first. The first one stands in for what was
/// before it.
pub fn remember(frames: &mut VecDeque<Vec<f32>>, row: Vec<f32>, count: usize) -> Vec<f32> {
    if frames.is_empty() {
        frames.resize(count, row.clone());
    }
    frames.pop_front();
    frames.push_back(row);
    frames.iter().flatten().copied().collect()
}

/// A file that changed is read once nothing has written to it for this long.
pub const SETTLED: Duration = Duration::from_millis(500);

/// When a file was last written, and its length.
type Stamp = (SystemTime, u64);

fn stamp(file: &Path) -> Option<Stamp> {
    let about = std::fs::metadata(file).ok()?;
    Some((about.modified().ok()?, about.len()))
}

struct Slot {
    /// Empty for a network that came from no file.
    file: PathBuf,
    sizes: (usize, usize),
    now: Mutex<Arc<Network>>,
    /// The file as it was when it was last read, and why it was refused then.
    read: Mutex<(Option<Stamp>, Option<String>)>,
}

impl Slot {
    fn put(&self, bytes: &[u8]) -> Result<(), String> {
        let network = Network::load(bytes, self.sizes.0, self.sizes.1)?;
        *self.now.lock().unwrap_or_else(PoisonError::into_inner) = Arc::new(network);
        Ok(())
    }

    /// Reads the file again. A file that changed while it was read is not taken.
    fn read(&self) -> Result<(), String> {
        let before = stamp(&self.file);
        let bytes = std::fs::read(&self.file).map_err(|e| e.to_string());
        let mut read = self.read.lock().unwrap_or_else(PoisonError::into_inner);
        let result = match bytes {
            Ok(_) if stamp(&self.file) != before => Err("it changed while it was read".into()),
            Ok(bytes) => self.put(&bytes),
            Err(e) => Err(e),
        };
        *read = (before, result.clone().err());
        result
    }
}

/// A network that can be replaced while robots run it. Copies run the same one: a decision takes the network as it
/// is then, so it is replaced between two decisions.
#[derive(Clone)]
pub struct Live(Arc<Slot>);

impl Live {
    /// A network that is in no file.
    pub fn fixed(network: Network, inputs: usize, outputs: usize) -> Self {
        Self(Arc::new(Slot {
            file: PathBuf::new(),
            sizes: (inputs, outputs),
            now: Mutex::new(Arc::new(network)),
            read: Mutex::default(),
        }))
    }

    pub fn read(file: &Path, inputs: usize, outputs: usize) -> Result<Self, String> {
        let mut live = Self::fixed(Network(Vec::new()), inputs, outputs);
        Arc::get_mut(&mut live.0).expect("just made").file = file.to_path_buf();
        live.0.read()?;
        Ok(live)
    }

    pub fn now(&self) -> Arc<Network> {
        self.0
            .now
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    pub fn run(&self, values: Vec<f32>) -> Vec<f32> {
        self.now().run(values)
    }

    pub fn macs(&self) -> f64 {
        self.now().macs()
    }
}

/// What became of a network's file.
#[derive(Clone, Debug, PartialEq)]
pub struct Reload {
    pub file: PathBuf,
    /// Why it was refused: the robots then go on with the network that they had.
    pub result: Result<(), String>,
}

impl fmt::Display for Reload {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match &self.result {
            Ok(()) => write!(f, "{}: read again", self.file.display()),
            Err(why) => write!(f, "{}: {why}; kept the one before", self.file.display()),
        }
    }
}

/// The networks of a loaded robot that came from files, and those chosen from files since. Each can be replaced
/// while the robots made from it run: they keep what they remember, and decide with the new one from their next
/// decision on.
#[derive(Clone, Default)]
pub struct Networks(Arc<Mutex<Vec<Live>>>);

impl Networks {
    fn all(&self) -> Vec<Live> {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    pub(crate) fn add(&self, live: &Live) {
        if !live.0.file.as_os_str().is_empty() {
            let mut all = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            all.push(live.clone());
        }
    }

    /// The network of `file` with these sizes, which is read if it is new here or has changed since it was read.
    pub(crate) fn of(&self, file: &Path, inputs: usize, outputs: usize) -> Result<Live, String> {
        let same = |live: &&Live| live.0.file == file && live.0.sizes == (inputs, outputs);
        if let Some(live) = self.all().iter().find(same) {
            let (read, refused) = live
                .0
                .read
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone();
            if stamp(file) != read {
                live.0.read()?;
            } else if let Some(refused) = refused {
                return Err(refused);
            }
            return Ok(live.clone());
        }
        let live = Live::read(file, inputs, outputs)?;
        self.add(&live);
        Ok(live)
    }

    pub fn files(&self) -> Vec<PathBuf> {
        self.all().iter().map(|live| live.0.file.clone()).collect()
    }

    /// Puts the network in `bytes` in the place of the one that was read from `file`: its whole path, or the end of
    /// it, such as `legs.bin`. The file itself stays as it is.
    pub fn replace(&self, file: &Path, bytes: &[u8]) -> Result<(), String> {
        let all = self.all();
        let mut found = all
            .iter()
            .filter(|live| live.0.file.ends_with(file))
            .peekable();
        if found.peek().is_none() {
            return Err(format!("no network here is from `{}`", file.display()));
        }
        found.try_for_each(|live| live.0.put(bytes))
    }

    /// Reads every file again now.
    pub fn reload(&self) -> Vec<Reload> {
        let all = self.all();
        let all = all.iter().map(|live| Reload {
            file: live.0.file.clone(),
            result: live.0.read(),
        });
        all.collect()
    }

    /// Reads the files again that have changed since they were read, once they have been left alone for
    /// [`SETTLED`]: a file that is still being written waits for a later call.
    pub fn poll(&self) -> Vec<Reload> {
        let mut reloads = Vec::new();
        for live in self.all() {
            // A file that is gone for a moment is being replaced.
            let Some(is) = stamp(&live.0.file) else {
                continue;
            };
            let read = live.0.read.lock().unwrap_or_else(PoisonError::into_inner).0;
            if Some(is) != read && is.0.elapsed().map_or(true, |age| age >= SETTLED) {
                reloads.push(Reload {
                    file: live.0.file.clone(),
                    result: live.0.read(),
                });
            }
        }
        reloads
    }

    /// Calls [`Networks::poll`] every so often on a thread of its own, until what it returns is dropped.
    pub fn watch(&self, every: Duration) -> Watch {
        let (tell, reloads) = mpsc::channel();
        let (stop, stopped) = mpsc::channel::<()>();
        let networks = self.clone();
        std::thread::spawn(move || {
            while stopped.recv_timeout(every) == Err(RecvTimeoutError::Timeout) {
                let mut reloads = networks.poll().into_iter();
                if reloads.any(|reload| tell.send(reload).is_err()) {
                    return;
                }
            }
        });
        Watch {
            reloads: Mutex::new(reloads),
            _stop: stop,
        }
    }
}

/// From [`Networks::watch`].
pub struct Watch {
    reloads: Mutex<mpsc::Receiver<Reload>>,
    _stop: mpsc::Sender<()>,
}

impl Watch {
    /// What was read again or refused since the last call.
    pub fn reloads(&self) -> Vec<Reload> {
        let reloads = self.reloads.lock().unwrap_or_else(PoisonError::into_inner);
        reloads.try_iter().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::walker::tests::fixed_network;

    #[test]
    fn a_file_is_read_with_and_without_a_header() {
        let numbers = [1u32, 2, 3]
            .into_iter()
            .chain([1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 0.5, -0.5].map(f32::to_bits));
        let plain: Vec<u8> = numbers.flat_map(u32::to_le_bytes).collect();
        let network = Network::load(&plain, 3, 2).unwrap();
        let saved = network.save();
        assert!(saved.starts_with(b"RBNN"));
        let again = Network::load(&saved, 3, 2).unwrap();
        let seen = vec![1.0, 0.0, -1.0];
        assert_eq!(network.run(seen.clone()), vec![-1.5, -2.5]);
        assert_eq!(again.run(seen), vec![-1.5, -2.5]);

        let mut newer = saved.clone();
        newer[4] = 2;
        let refused = Network::load(&newer, 3, 2).err().unwrap();
        assert!(refused.contains("version 2"), "{refused}");
        assert!(Network::load(&saved[..saved.len() - 1], 3, 2).is_err());
    }

    /// A folder with a network that answers `first`, read as a robot does.
    fn watched(name: &str, first: f32) -> (PathBuf, Networks, Live) {
        let folder = std::env::temp_dir().join(format!("{name}-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let file = folder.join("policy.bin");
        std::fs::write(&file, fixed_network(3, &[first; 2], &[])).unwrap();
        let networks = Networks::default();
        let live = networks.of(&file, 3, 2).unwrap();
        (file, networks, live)
    }

    fn settle() {
        std::thread::sleep(SETTLED + Duration::from_millis(100));
    }

    #[test]
    fn a_file_that_changed_is_read_again() {
        let (file, networks, live) = watched("changed", 1.0);
        let running = live.clone();
        settle();
        assert_eq!(networks.poll(), []);
        // As training writes it: beside it, then moved over it.
        let new = file.with_extension("new");
        std::fs::write(&new, fixed_network(3, &[2.0; 2], &[])).unwrap();
        std::fs::rename(&new, &file).unwrap();
        assert_eq!(networks.poll(), [], "not left alone for long enough yet");
        assert_eq!(running.run(vec![0.0; 3]), [1.0; 2]);
        settle();
        let reloads = networks.poll();
        assert_eq!(reloads.len(), 1);
        assert_eq!(
            reloads[0].to_string(),
            format!("{}: read again", file.display())
        );
        assert_eq!(running.run(vec![0.0; 3]), [2.0; 2]);
        assert_eq!(networks.poll(), []);
        std::fs::remove_dir_all(file.parent().unwrap()).unwrap();
    }

    #[test]
    fn a_bad_file_is_refused() {
        let (file, networks, live) = watched("bad", 1.0);
        for bytes in [
            fixed_network(4, &[2.0; 2], &[]),
            fixed_network(3, &[f32::NAN; 2], &[]),
            b"no".to_vec(),
        ] {
            std::fs::write(&file, bytes).unwrap();
            settle();
            let reloads = networks.poll();
            assert!(reloads[0].result.is_err(), "{}", reloads[0]);
            assert_eq!(live.run(vec![0.0; 3]), [1.0; 2]);
            assert_eq!(networks.poll(), [], "told once");
        }
        assert!(networks.replace(Path::new("policy.bin"), b"no").is_err());
        assert!(
            networks
                .replace(Path::new("other.bin"), &fixed_network(3, &[2.0; 2], &[]))
                .is_err()
        );
        networks
            .replace(Path::new("policy.bin"), &fixed_network(3, &[2.0; 2], &[]))
            .unwrap();
        assert_eq!(live.run(vec![0.0; 3]), [2.0; 2]);
        std::fs::remove_dir_all(file.parent().unwrap()).unwrap();
    }

    #[test]
    fn a_file_written_in_two_halves_is_read_when_it_is_whole() {
        let (file, networks, live) = watched("halves", 1.0);
        let bytes = fixed_network(3, &[2.0; 2], &[]);
        let (first, second) = bytes.split_at(bytes.len() / 2);
        std::fs::write(&file, first).unwrap();
        settle();
        let reloads = networks.poll();
        assert_eq!(reloads[0].result, Err("the file is cut off".into()));
        assert_eq!(live.run(vec![0.0; 3]), [1.0; 2]);
        let mut whole = std::fs::OpenOptions::new()
            .append(true)
            .open(&file)
            .unwrap();
        std::io::Write::write_all(&mut whole, second).unwrap();
        drop(whole);
        settle();
        assert_eq!(networks.poll()[0].result, Ok(()));
        assert_eq!(live.run(vec![0.0; 3]), [2.0; 2]);
        std::fs::remove_dir_all(file.parent().unwrap()).unwrap();
    }

    #[test]
    fn a_watch_tells_what_it_read() {
        let (file, networks, live) = watched("watch", 1.0);
        let watch = networks.watch(Duration::from_millis(50));
        std::fs::write(&file, fixed_network(3, &[2.0; 2], &[])).unwrap();
        settle();
        std::thread::sleep(Duration::from_millis(200));
        assert_eq!(watch.reloads().len(), 1);
        assert_eq!(live.run(vec![0.0; 3]), [2.0; 2]);
        std::fs::remove_dir_all(file.parent().unwrap()).unwrap();
    }
}
