//! Everything specific to robots that walk: their files, actions and the policy that others trained.

use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use engine::bevy::math::{Quat, Vec3};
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

/// How the rest was trained: `getup.py`, `copy_stairs.py` and `roam.py` in the training module.
const FRAMES: usize = 5;
const GETUP_RAD: f32 = 0.5;
/// If it isn't up by then, it tries another way.
const GETUP_S: f32 = 5.0;
const WAYS: usize = 4;
pub const DEPTH_PX: (u32, u32) = (32, 18);
pub const DEPTH_PIXELS: usize = (DEPTH_PX.0 * DEPTH_PX.1) as usize;
const PILOT_HZ: f32 = 5.0;
const PILOT_FRAMES: usize = 3;
/// The pilot sees every other row and column.
const PILOT_PIXELS: usize = DEPTH_PIXELS / 4;
const PILOT_ROW: usize = PILOT_PIXELS + 10;

/// It climbs by this many pictures, this far apart: it can't see what is at its feet by now.
const STAIRS_PICTURES: usize = 4;
const STAIRS_AGO_S: f32 = 0.48;
/// It goes on climbing for this long after it saw the last step: long enough to cross a landing.
const STAIRS_OVER_S: f32 = 3.5;
/// Half the angles of view of the depth camera, as tangents.
const DEPTH_SPAN: (f32, f32) = (0.949, 0.5543);
/// From the axis on which the head tilts to the camera.
const EYE_AHEAD_M: f32 = 0.0435;
/// Heights of the steps that it looks out for. Two steps down may look like one.
const STEP_UP_M: std::ops::Range<f32> = 0.03..0.17;
const STEP_DOWN_M: std::ops::Range<f32> = 0.03..0.4;
/// Nearer than this are its own feet.
const STEP_FROM_M: f32 = 0.15;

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
    stairs: Option<Network>,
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
    /// Like walking, with its eyes on the steps.
    Climbing,
}

#[derive(Clone)]
pub struct Walker {
    network: Network,
    extras: Extras,
    joints: Vec<Joint>,
    /// Turns it left, and tilts it up. The policies don't know of it.
    head: Vec<Joint>,
    head_aim: [f32; 2],
    imu: String,
    camera: Option<String>,
    last_action: Vec<f32>,
    mode: Mode,
    since_s: f32,
    /// Since when it has been still, or standing.
    calm_s: Option<f32>,
    /// Times that it tried to get up since it last stood.
    tries: usize,
    frames: VecDeque<Vec<f32>>,
    /// When each picture was taken, and how near everything in it was. Then how the head was turned.
    pictures: VecDeque<(f32, Vec<f32>)>,
    step_seen_s: f32,
    step_in_last: bool,
    pilot_frames: VecDeque<Vec<f32>>,
    /// Ahead and turning right, then the head to the right and up.
    pilot_wish: [f32; 4],
    pilot_next_s: f32,
    doing: Arc<AtomicU8>,
    /// File of the policy that walks.
    pub walking: PathBuf,
    /// The robot without looks, so that it collides as plain boxes and cylinders.
    pub plain: Arc<JointedBuild>,
}

impl Walker {
    /// Ahead, turning right, to the right, whether it finds its own way, and the head to the right
    /// and up, from where it rests.
    pub const ACTIONS: usize = 6;

    pub fn macs(&self) -> f64 {
        let pilot = self.extras.pilot.as_ref().map_or(0.0, Network::macs);
        let getup = self.extras.getup.as_ref().map_or(0.0, Network::macs);
        let stairs = self.extras.stairs.as_ref().map_or(0.0, Network::macs);
        // Only one of them moves the joints at a time.
        self.network.macs().max(getup).max(stairs) + pilot * f64::from(PILOT_HZ / RATE_HZ)
    }

    /// A copy for a new robot, and where to read what that one is doing.
    pub fn launch(&self) -> (Self, Arc<AtomicU8>) {
        let mut own = self.clone();
        own.doing = Arc::default();
        let doing = own.doing.clone();
        (own, doing)
    }

    /// Every joint but the head's somewhere between its ends.
    pub fn any_angles(&self, rng: &mut impl Rng) -> Vec<f32> {
        let ends = self.joints.iter().map(|j| j.ends);
        ends.map(|(low, high)| rng.random_range(low..high))
            .chain(self.head.iter().map(|j| j.start))
            .collect()
    }

    /// Every joint but the head's near where it starts, off by up to `share` of its range.
    pub fn near_start(&self, share: f32, rng: &mut impl Rng) -> Vec<f32> {
        let joints = self.joints.iter();
        joints
            .map(|j| {
                let (low, high) = j.ends;
                let off = rng.random_range(-share..share) * (high - low);
                (j.start + off).clamp(low, high)
            })
            .chain(self.head.iter().map(|j| j.start))
            .collect()
    }

    fn switch(&mut self, mode: Mode, now: f32) {
        self.mode = mode;
        self.since_s = now;
        self.calm_s = None;
        self.frames.clear();
        self.pilot_frames.clear();
        if matches!(mode, Mode::Fallen | Mode::GettingUp) {
            self.last_action.fill(0.0);
        }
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
    for addition in &design.additions {
        joint_limits(&addition.link, &mut limits);
    }
    let mut joints: Vec<_> = design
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
    let is_head = |j: &DrivenJoint| j.name.starts_with("head_");
    let first = design.joints.iter().position(is_head);
    let first = first.unwrap_or(joints.len());
    if !matches!(joints.len() - first, 0 | 2) || !design.joints[first..].iter().all(is_head) {
        return Err("the last two joints have to be the ones that turn and tilt the head".into());
    }
    let head = joints.split_off(first);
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
            getup: trained("getup.bin", FRAMES * (6 + 3 * count) + WAYS, count)?,
            stairs: trained(
                "stairs.bin",
                FRAMES * (9 + 3 * count) + STAIRS_PICTURES * (DEPTH_PIXELS + 2),
                count,
            )?,
            pilot: trained("pilot.bin", PILOT_FRAMES * PILOT_ROW, 4)?,
        },
        joints,
        head,
        head_aim: [0.0; 2],
        imu,
        camera,
        last_action: vec![0.0; count],
        mode: Mode::Walking,
        since_s: 0.0,
        calm_s: None,
        tries: 0,
        frames: VecDeque::new(),
        pictures: VecDeque::new(),
        step_seen_s: 0.0,
        step_in_last: false,
        pilot_frames: VecDeque::new(),
        pilot_wish: [0.0; 4],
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
fn ahead_left_up(v: Vec3) -> [f32; 3] {
    [-v.z, -v.x, v.y]
}

/// What the robot measures of itself.
struct Body {
    gyro: [f32; 3],
    up: [f32; 3],
    /// From the starting angles.
    angles: Vec<f32>,
    speeds: Vec<f32>,
    /// Of the head: to the left, and up.
    head: [f32; 2],
}

impl Walker {
    fn measure(&self, io: &ProgramIo) -> Option<Body> {
        let imu = io.imu(&self.imu)?;
        let joints: Vec<_> = self
            .joints
            .iter()
            .map(|j| io.joint(&j.drive))
            .collect::<Option<_>>()?;
        let mut head = [0.0; 2];
        for (angle, joint) in head.iter_mut().zip(&self.head) {
            *angle = io.joint(&joint.drive)?.angle_rad;
        }
        Some(Body {
            head,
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
            Mode::Walking | Mode::Climbing if body.up[2] < FALLEN_UP => {
                self.switch(Mode::Fallen, now)
            }
            Mode::Walking if self.step_seen_s == now && self.extras.stairs.is_some() => {
                self.switch(Mode::Climbing, now)
            }
            Mode::Climbing if now - self.step_seen_s > STAIRS_OVER_S => {
                self.switch(Mode::Walking, now)
            }
            Mode::Fallen if self.extras.getup.is_some() => {
                let still = self.calm_for(spin < 0.3 && fastest < 0.5, now, 0.3);
                if still || here_s > 3.0 {
                    self.switch(Mode::GettingUp, now);
                }
            }
            Mode::GettingUp => {
                let standing = body.up[2] > 0.97 && off < 0.04 && spin < 0.5;
                if self.calm_for(standing, now, 0.5) {
                    self.tries = 0;
                    self.switch(Mode::Walking, now);
                } else if here_s > GETUP_S {
                    self.tries += 1;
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
            self.pilot_wish = [0.0; 4];
        }
        if io.time_s + 1e-3 >= self.pilot_next_s {
            let Some((_, picture)) = self.pictures.back() else {
                return [0.0; 3];
            };
            self.pilot_next_s += 1.0 / PILOT_HZ;
            let mut row = for_pilot(&picture[..DEPTH_PIXELS]);
            row.extend(body.up);
            row.push(body.gyro[2]);
            row.extend(self.pilot_wish);
            row.extend(body.head);
            let wish = pilot.run(remember(&mut self.pilot_frames, row, PILOT_FRAMES));
            self.pilot_wish = std::array::from_fn(|i| wish[i].clamp(-1.0, 1.0));
            self.pilot_wish[0] = self.pilot_wish[0].max(-0.5);
        }
        self.head_aim = [self.pilot_wish[2], self.pilot_wish[3]];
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

    fn look(&mut self, io: &ProgramIo, body: &Body) {
        let depth = self.camera.as_ref().and_then(|c| io.depth(c));
        let Some(depth) = depth.filter(|d| d.distances_m.len() == DEPTH_PIXELS) else {
            self.pictures.clear();
            return;
        };
        if self.pictures.back().is_some_and(|p| p.0 == depth.taken_s) {
            return;
        }
        let mut near: Vec<f32> = depth.distances_m.iter().map(|d| nearness(*d)).collect();
        near.extend(body.head);
        self.pictures.push_back((depth.taken_s, near));
        let old = depth.taken_s - STAIRS_AGO_S * (STAIRS_PICTURES - 1) as f32;
        while self.pictures.get(1).is_some_and(|p| p.0 <= old) {
            self.pictures.pop_front();
        }
        let step = sees_step(&depth.distances_m, body);
        // One picture alone may be wrong.
        if step && self.step_in_last {
            self.step_seen_s = io.time_s;
        }
        self.step_in_last = step;
    }

    fn climb(&mut self, wish: [f32; 3], body: &Body) {
        let Some(newest) = self.pictures.back().map(|p| p.0) else {
            return;
        };
        let Some(stairs) = &self.extras.stairs else {
            return;
        };
        let [ahead, right_turn, right] = std::array::from_fn(|i| wish[i] * FULL[i]);
        let mut row = vec![ahead, -right, -right_turn];
        row.extend(body.gyro);
        row.extend(body.up.map(|u| -u));
        row.extend(&body.angles);
        row.extend(body.speeds.iter().map(|s| s * 0.05));
        // Walking leaves far larger ones behind.
        row.extend(self.last_action.iter().map(|a| a.clamp(-8.0, 8.0)));
        let mut seen = remember(&mut self.frames, row, FRAMES);
        for i in 0..STAIRS_PICTURES {
            let then = newest + 1e-3 - STAIRS_AGO_S * i as f32;
            let mut older = self.pictures.iter().rev();
            let picture = older.find(|p| p.0 <= then).unwrap_or(&self.pictures[0]);
            seen.extend(&picture.1);
        }
        self.last_action = stairs.run(seen);
        for action in &mut self.last_action {
            *action = action.clamp(-8.0, 8.0);
        }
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
        let mut seen = remember(&mut self.frames, row, FRAMES);
        seen.extend((0..WAYS).map(|way| f32::from(way == self.tries % WAYS)));
        self.last_action = getup.run(seen);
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

/// Every other row and column, the same from the left as from the right.
fn for_pilot(picture: &[f32]) -> Vec<f32> {
    let width = DEPTH_PX.0 as usize;
    let rows = picture.chunks_exact(width).step_by(2);
    rows.flat_map(|row| {
        let (left, right) = row.split_at(width / 2);
        let left = left.iter().step_by(2);
        left.chain(right.iter().skip(1).step_by(2)).copied()
    })
    .collect()
}

/// Whether flat ground ahead of it lies a step higher or lower than flat ground nearer by. Heights
/// themselves are no use: they are off by centimetres while it sways.
fn sees_step(distances_m: &[f32], body: &Body) -> bool {
    let (width, height) = (DEPTH_PX.0 as usize, DEPTH_PX.1 as usize);
    let [ahead, left, up] = body.up;
    let level = Quat::from_rotation_arc(Vec3::new(-left, up, -ahead).normalize(), Vec3::Y);
    let turn = level * Quat::from_rotation_y(body.head[0]) * Quat::from_rotation_x(body.head[1]);
    let across = |i: usize, n: usize| (2 * i + 1) as f32 / n as f32 - 1.0;
    let place = |column: usize, row: usize| {
        let (x, y) = (across(column, width), across(row, height));
        let ray = Vec3::new(x * DEPTH_SPAN.0, -y * DEPTH_SPAN.1, -1.0);
        turn * (ray * distances_m[row * width + column] + Vec3::new(0.0, 0.0, -EYE_AHEAD_M))
    };
    // How far ahead, and how high.
    let mut flat = Vec::new();
    for column in 0..width {
        for row in 1..height {
            let (far, near) = (place(column, row - 1), place(column, row));
            let apart = near.z - far.z;
            if (near.y - far.y).abs() < 0.018
                && (0.02..0.2).contains(&apart)
                && near.x.abs() < 0.25
                && -near.z > STEP_FROM_M
                && -far.z < 0.9
            {
                flat.push((-(near.z + far.z) / 2.0, (near.y + far.y) / 2.0));
            }
        }
    }
    let middle = |from: f32, to: f32| {
        let inside = flat.iter().filter(|p| p.0 > from && p.0 <= to);
        let mut heights: Vec<f32> = inside.map(|p| p.1).collect();
        heights.sort_by(f32::total_cmp);
        (heights.len() >= 6).then(|| heights[heights.len() / 2])
    };
    (0..13).any(|i| {
        let edge = 0.25 + 0.05 * i as f32;
        let (near, far) = (middle(edge - 0.3, edge), middle(edge, edge + 0.3));
        near.zip(far).is_some_and(|(near, far)| {
            STEP_UP_M.contains(&(far - near)) || STEP_DOWN_M.contains(&(near - far))
        })
    })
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
        self.head_aim = [io.operator[4], io.operator[5]].map(|a| a.clamp(-1.0, 1.0));
        if let Some(body) = self.measure(io) {
            self.look(io, &body);
            self.decide(&body, io.time_s);
            match self.mode {
                Mode::Walking => {
                    let wish = self.steer(io, &body);
                    self.walk(wish, &body);
                }
                Mode::Climbing => {
                    let wish = self.steer(io, &body);
                    self.climb(wish, &body);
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
            Mode::Climbing => {
                command[PEAK_CHANNEL] = 1.0;
                // 45 degrees down. Any lower, and its own chest is in the way.
                self.head_aim = [0.0, -0.5];
                ACTION_RAD
            }
            _ => ACTION_RAD,
        };
        for ((out, action), joint) in command.iter_mut().zip(&self.last_action).zip(&self.joints) {
            *out = action * scale + joint.start;
            if self.mode == Mode::GettingUp {
                *out = out.clamp(joint.reach.0, joint.reach.1);
            }
        }
        let first = self.joints.len();
        // Positive angles turn it left.
        let aim = [-self.head_aim[0], self.head_aim[1]];
        for (i, (joint, aim)) in self.head.iter().zip(aim).enumerate() {
            let (low, high) = joint.ends;
            let way = if aim < 0.0 {
                joint.start - low
            } else {
                high - joint.start
            };
            command[first + i] = joint.start + aim * way;
        }
        command
    }
}
