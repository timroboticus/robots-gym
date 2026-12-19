//! Everything specific to robots that walk: their files, actions and the policy that others trained.

use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use engine::prelude::*;
use framework::prelude::*;
use rand::Rng;

/// What the actions ask for at 1, within what the policy manages: speed ahead (m/s), turning right
/// (rad/s) and speed to the right (m/s).
const FULL: [f32; 3] = [0.5, 1.5, 0.5];
/// The policy hardly turns on the spot, so it walks at least this fast while turning.
const TURNING_MPS: f32 = 0.35;
/// How the policy was trained.
const RATE_HZ: f32 = 25.0;
const ACTION_RAD: f32 = 0.25;

/// How getting up and finding a way were trained: `getup.py` and `roam.py` in the training module.
const FRAMES: usize = 5;
const GETUP_RAD: f32 = 0.5;
const GETUP_S: f32 = 8.0;
pub const DEPTH_PX: (u32, u32) = (16, 9);
pub const DEPTH_PIXELS: usize = (DEPTH_PX.0 * DEPTH_PX.1) as usize;
const PILOT_HZ: f32 = 5.0;
const PILOT_FRAMES: usize = 3;
const PILOT_ROW: usize = DEPTH_PIXELS + 6;

/// Below this, the trunk leans so far that walking is over.
const FALLEN_UP: f32 = 0.6;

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

/// A fully connected network with ELU between its layers.
#[derive(Clone)]
pub struct Network(Vec<Layer>);

impl Network {
    fn load(file: &[u8], inputs: usize, outputs: usize) -> Result<Self, String> {
        let mut numbers = Numbers(file);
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
        Ok(Self(layers))
    }

    fn run(&self, mut values: Vec<f32>) -> Vec<f32> {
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

    fn macs(&self) -> f64 {
        self.0.iter().map(|l| l.weights.len() as f64).sum()
    }
}

/// Networks that were trained for this robot, next to its file. It does without those it lacks.
#[derive(Clone, Default)]
struct Extras {
    getup: Option<Network>,
    pilot: Option<Network>,
}

#[derive(Clone)]
struct Joint {
    drive: String,
    /// The angle that actions count from.
    start: f32,
    ends: (f32, f32),
    /// How far getting up may push it, a little past its ends.
    reach: (f32, f32),
}

/// What the program is doing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Mode {
    Walking,
    /// Waits until it lies still.
    Fallen,
    GettingUp,
}

#[derive(Clone)]
pub struct Walker {
    network: Network,
    extras: Extras,
    joints: Vec<Joint>,
    imu: String,
    camera: Option<String>,
    last_action: Vec<f32>,
    mode: Mode,
    since_s: f32,
    /// Since when it has been still, or standing.
    calm_s: Option<f32>,
    frames: VecDeque<Vec<f32>>,
    pilot_frames: VecDeque<Vec<f32>>,
    pilot_wish: [f32; 2],
    pilot_next_s: f32,
    doing: Arc<AtomicU8>,
    /// File of the policy that walks.
    pub walking: PathBuf,
    /// The robot without looks, so that it collides as plain boxes and cylinders.
    pub plain: Arc<JointedBuild>,
}

impl Walker {
    /// Ahead, turning right, to the right, and whether it finds its own way.
    pub const ACTIONS: usize = 4;

    pub fn macs(&self) -> f64 {
        let pilot = self.extras.pilot.as_ref().map_or(0.0, Network::macs);
        let getup = self.extras.getup.as_ref().map_or(0.0, Network::macs);
        // Only one of them moves the joints at a time.
        self.network.macs().max(getup) + pilot * f64::from(PILOT_HZ / RATE_HZ)
    }

    /// A copy for a new robot, and where to read what that one is doing.
    pub fn launch(&self) -> (Self, Arc<AtomicU8>) {
        let mut own = self.clone();
        own.doing = Arc::default();
        let doing = own.doing.clone();
        (own, doing)
    }

    /// Every joint somewhere between its ends.
    pub fn any_angles(&self, rng: &mut impl Rng) -> Vec<f32> {
        let ends = self.joints.iter().map(|j| j.ends);
        ends.map(|(low, high)| rng.random_range(low..high))
            .collect()
    }

    fn switch(&mut self, mode: Mode, now: f32) {
        self.mode = mode;
        self.since_s = now;
        self.calm_s = None;
        self.frames.clear();
        self.pilot_frames.clear();
        self.last_action.fill(0.0);
        self.doing.store(mode as u8, Ordering::Relaxed);
    }

    /// Whether `calm` has held for `seconds`.
    fn calm_for(&mut self, calm: bool, now: f32, seconds: f32) -> bool {
        if !calm {
            self.calm_s = None;
            return false;
        }
        now - *self.calm_s.get_or_insert(now) >= seconds
    }
}

/// Reads a robot whose body is in a folder of `bodies`, and the networks in the folder `extras`.
pub fn load(
    design: &JointedDesign,
    bodies: &Path,
    catalog: &PartCatalog,
    extras: &Path,
) -> Result<(JointedBuild, Walker), String> {
    let folder = bodies.join(&design.body);
    let read = |name: &str| {
        std::fs::read(folder.join(name)).map_err(|e| {
            format!(
                "{}: {e}; get it with: python -m robots_gym.get {}",
                folder.join(name).display(),
                design.body
            )
        })
    };
    let body = String::from_utf8(read("body.ron")?).map_err(|e| e.to_string())?;
    let body = Link::from_ron(&body).map_err(|e| format!("body.ron:{e}"))?;
    let mut meshes = Meshes::new();
    load_meshes(&body, &read, &mut meshes)?;
    let build = build_jointed(design, &body, &meshes, catalog).map_err(|r| r.to_string())?;
    let plain_body = without_looks(body);
    let plain = build_jointed(design, &plain_body, &meshes, catalog);
    let plain = Arc::new(plain.map_err(|r| r.to_string())?);

    let mut limits = BTreeMap::new();
    joint_limits(&plain_body, &mut limits);
    let joints: Vec<_> = design
        .joints
        .iter()
        .map(|j| {
            let past = j.peak_torque_nm.unwrap_or(j.torque_limit_nm) / j.stiffness_nm_per_rad;
            let (low, high) = limits[&j.name];
            Joint {
                drive: JointedBuild::drive(&j.name),
                start: j.start_rad,
                ends: (low, high),
                reach: (low - past, high + past),
            }
        })
        .collect();
    let camera = build
        .netlist
        .parts
        .iter()
        .find(|(_, s)| matches!(&s.model, Model::Camera(c) if c.depth.is_some()));
    let camera = camera.map(|(name, _)| name.clone());
    let imu = build
        .netlist
        .parts
        .iter()
        .find(|(_, s)| matches!(s.model, Model::Imu { .. }))
        .ok_or("a robot that walks needs an IMU")?;
    let imu = imu.0.clone();
    let network = Network::load(&read("policy.bin")?, 9 + 3 * joints.len(), joints.len())
        .map_err(|e| format!("policy.bin: {e}"))?;
    let count = joints.len();
    let trained = |name: &str, inputs: usize, outputs: usize| match std::fs::read(extras.join(name))
    {
        Ok(file) => Network::load(&file, inputs, outputs)
            .map(Some)
            .map_err(|e| format!("{}: {e}", extras.join(name).display())),
        Err(_) => Ok(None),
    };
    let walker = Walker {
        network,
        extras: Extras {
            getup: trained("getup.bin", FRAMES * (6 + 3 * count), count)?,
            pilot: trained("pilot.bin", PILOT_FRAMES * PILOT_ROW, 2)?,
        },
        joints,
        imu,
        camera,
        last_action: vec![0.0; count],
        mode: Mode::Walking,
        since_s: 0.0,
        calm_s: None,
        frames: VecDeque::new(),
        pilot_frames: VecDeque::new(),
        pilot_wish: [0.0; 2],
        pilot_next_s: 0.0,
        doing: Arc::default(),
        walking: folder.join("policy.bin"),
        plain,
    };
    Ok((build, walker))
}

fn joint_limits(link: &Link, limits: &mut BTreeMap<String, (f32, f32)>) {
    if let Some(joint) = &link.joint {
        limits.insert(joint.name.clone(), joint.limits_rad);
    }
    for child in &link.children {
        joint_limits(child, limits);
    }
}

fn without_looks(mut link: Link) -> Link {
    link.looks.clear();
    link.children = link.children.into_iter().map(without_looks).collect();
    link
}

fn load_meshes(
    link: &Link,
    read: &impl Fn(&str) -> Result<Vec<u8>, String>,
    meshes: &mut Meshes,
) -> Result<(), String> {
    for look in &link.looks {
        let file = read(&format!("meshes/{}.mesh", look.mesh))?;
        let mut numbers = Numbers(&file);
        let (corners, triangles) = (numbers.u32()?, numbers.u32()?);
        let corners = (0..corners).map(|_| {
            let xyz = [numbers.u32()?, numbers.u32()?, numbers.u32()?];
            Ok(xyz.map(f32::from_bits).into())
        });
        let corners = corners.collect::<Result<_, String>>()?;
        let triangles = (0..triangles)
            .map(|_| Ok([numbers.u32()?, numbers.u32()?, numbers.u32()?]))
            .collect::<Result<_, String>>()?;
        meshes.insert(look.mesh.clone(), (corners, triangles));
    }
    for child in &link.children {
        load_meshes(child, read, meshes)?;
    }
    Ok(())
}

/// From x right, y up, z back to the policy's x ahead, y left, z up.
fn ahead_left_up(v: bevy::math::Vec3) -> [f32; 3] {
    [-v.z, -v.x, v.y]
}

/// What the robot measures of itself.
struct Body {
    gyro: [f32; 3],
    up: [f32; 3],
    /// From the starting angles.
    angles: Vec<f32>,
    speeds: Vec<f32>,
}

impl Walker {
    fn measure(&self, io: &ProgramIo) -> Option<Body> {
        let imu = io.imu(&self.imu)?;
        let joints: Vec<_> = self
            .joints
            .iter()
            .map(|j| io.joint(&j.drive))
            .collect::<Option<_>>()?;
        Some(Body {
            gyro: ahead_left_up(imu.gyro_rad_s),
            up: ahead_left_up(imu.up?),
            angles: joints
                .iter()
                .zip(&self.joints)
                .map(|(j, own)| j.angle_rad - own.start)
                .collect(),
            speeds: joints.iter().map(|j| j.velocity_rad_s).collect(),
        })
    }

    /// The next mode, given what it measures.
    fn decide(&mut self, body: &Body, now: f32) {
        let spin = body.gyro.iter().map(|w| w * w).sum::<f32>().sqrt();
        let off = body.angles.iter().map(|a| a * a).sum::<f32>() / body.angles.len() as f32;
        let fastest = body.speeds.iter().fold(0.0f32, |m, s| m.max(s.abs()));
        let here_s = now - self.since_s;
        match self.mode {
            Mode::Walking if body.up[2] < FALLEN_UP => self.switch(Mode::Fallen, now),
            Mode::Fallen if self.extras.getup.is_some() => {
                let still = self.calm_for(spin < 0.3 && fastest < 0.5, now, 0.3);
                if still || here_s > 3.0 {
                    self.switch(Mode::GettingUp, now);
                }
            }
            Mode::GettingUp => {
                let standing = body.up[2] > 0.97 && off < 0.04 && spin < 0.5;
                if self.calm_for(standing, now, 0.5) {
                    self.switch(Mode::Walking, now);
                } else if here_s > GETUP_S {
                    self.switch(Mode::Fallen, now);
                }
            }
            _ => {}
        }
    }

    fn steer(&mut self, io: &ProgramIo, body: &Body) -> [f32; 3] {
        let asked: [f32; 4] = std::array::from_fn(|i| io.operator[i].clamp(-1.0, 1.0));
        if asked[3] > 0.0 {
            return self.find_way(io, body);
        }
        self.pilot_frames.clear();
        [asked[0], asked[1], asked[2]]
    }

    /// The pilot's wish, from the last few depth pictures.
    fn find_way(&mut self, io: &ProgramIo, body: &Body) -> [f32; 3] {
        let Some(pilot) = &self.extras.pilot else {
            return [0.0; 3];
        };
        if self.pilot_frames.is_empty() {
            self.pilot_next_s = io.time_s;
            self.pilot_wish = [0.0; 2];
        }
        if io.time_s + 1e-3 >= self.pilot_next_s {
            let depth = self.camera.as_ref().and_then(|c| io.depth(c));
            let Some(depth) = depth.filter(|d| d.distances_m.len() == DEPTH_PIXELS) else {
                return [0.0; 3];
            };
            self.pilot_next_s += 1.0 / PILOT_HZ;
            let mut row: Vec<f32> = depth.distances_m.iter().map(|d| nearness(*d)).collect();
            row.extend(body.up);
            row.push(body.gyro[2]);
            row.extend(self.pilot_wish);
            let wish = pilot.run(remember(&mut self.pilot_frames, row, PILOT_FRAMES));
            self.pilot_wish = [wish[0].clamp(-0.5, 1.0), wish[1].clamp(-1.0, 1.0)];
        }
        [self.pilot_wish[0], self.pilot_wish[1], 0.0]
    }

    fn walk(&mut self, wish: [f32; 3], body: &Body) {
        let [mut ahead, right_turn, right] = std::array::from_fn(|i| wish[i] * FULL[i]);
        if right_turn.abs() > 0.1 && ahead.abs() < TURNING_MPS {
            ahead = TURNING_MPS.copysign(ahead);
        }
        let mut seen = vec![ahead, -right, -right_turn];
        seen.extend(body.gyro);
        seen.extend(body.up.map(|u| -u));
        seen.extend(&body.angles);
        seen.extend(&body.speeds);
        seen.extend(&self.last_action);
        self.last_action = self.network.run(seen);
    }

    fn get_up(&mut self, body: &Body) {
        let Some(getup) = &self.extras.getup else {
            return;
        };
        let mut row = body.up.to_vec();
        row.extend(body.gyro.map(|w| w * 0.25));
        row.extend(&body.angles);
        row.extend(body.speeds.iter().map(|s| s * 0.05));
        row.extend(&self.last_action);
        self.last_action = getup.run(remember(&mut self.frames, row, FRAMES));
        for action in &mut self.last_action {
            *action = action.clamp(-6.0, 6.0);
        }
    }
}

/// The last `count` rows after adding `row`, oldest first. The first one stands in for what was
/// before it.
fn remember(frames: &mut VecDeque<Vec<f32>>, row: Vec<f32>, count: usize) -> Vec<f32> {
    if frames.is_empty() {
        frames.resize(count, row.clone());
    }
    frames.pop_front();
    frames.push_back(row);
    frames.iter().flatten().copied().collect()
}

/// 1 for what is right at the camera, 0 for what is too far to see. Nothing is seen too near.
fn nearness(distance_m: f32) -> f32 {
    if distance_m.is_nan() {
        0.0
    } else {
        1.0 - distance_m / 3.0
    }
}

impl Program for Walker {
    fn rate_hz(&self) -> f32 {
        RATE_HZ
    }

    fn reset(&mut self) {
        self.switch(Mode::Walking, 0.0);
    }

    fn tick(&mut self, io: &ProgramIo) -> PolicyCommand {
        if let Some(body) = self.measure(io) {
            self.decide(&body, io.time_s);
            match self.mode {
                Mode::Walking => {
                    let wish = self.steer(io, &body);
                    self.walk(wish, &body);
                }
                Mode::Fallen => {}
                Mode::GettingUp => self.get_up(&body),
            }
        }
        let mut command = PolicyCommand::default();
        let scale = match self.mode {
            Mode::GettingUp => {
                command[PEAK_CHANNEL] = 1.0;
                GETUP_RAD
            }
            _ => ACTION_RAD,
        };
        for ((out, action), joint) in command.iter_mut().zip(&self.last_action).zip(&self.joints) {
            *out = action * scale + joint.start;
            if self.mode == Mode::GettingUp {
                *out = out.clamp(joint.reach.0, joint.reach.1);
            }
        }
        command
    }
}
