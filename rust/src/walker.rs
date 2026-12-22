//! Everything specific to robots that walk: their files, actions and the policy that others trained.

use std::collections::{BTreeMap, VecDeque};
use std::f32::consts::PI;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU32, Ordering};

use engine::bevy::math::{Mat3, Quat, Vec2, Vec3};
#[cfg(test)]
use engine::bevy::prelude::Transform;
use engine::prelude::*;
use framework::prelude::*;
use rand::Rng;
use serde::Deserialize;

use crate::kneel::Kneeler;
use crate::skeleton::Skeleton;
use crate::stance::{Stance, Wish};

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
/// Actions beyond this are for holding the elbows against their stops.
const MOST: f32 = 8.0;
/// If it isn't up by then, it tries another way.
const GETUP_S: f32 = 5.0;
const WAYS: usize = 4;
/// Kneeling: whether to be down (above 0), and where the hand should go from the trunk's origin, ahead, left and up (m).
const KNEEL_ACTIONS: usize = 4;
/// Bowing to the floor it leans far; below this it has fallen.
const KNEEL_FALLEN_UP: f32 = 0.3;
/// Told to stand, it falls back on getting up if it isn't standing by then.
const KNEEL_UP_S: f32 = 6.0;
/// Whether to stand still and reach, and to take a step.
const STANCE_ACTIONS: usize = 2;
/// Whether to keep the camera on a place, and where that is from the trunk's origin, ahead, left and up (m).
const LOOK_ACTIONS: usize = 4;
/// Height of the head's tilt axis over the trunk's origin, and how far ahead of the pan axis it is.
const TILT_UP_M: f32 = 0.412;
const TILT_AHEAD_M: f32 = 0.04;
/// How slowly the heading that the head keeps to follows the trunk's: shorter than this sways.
const STEADY_S: f32 = 0.4;
/// How far ahead the head is aimed for: what it asks holds until the next tick, and the servos take a little too.
const HEAD_AHEAD_S: f32 = 0.04;
pub const DEPTH_PX: (u32, u32) = (32, 18);
pub const DEPTH_PIXELS: usize = (DEPTH_PX.0 * DEPTH_PX.1) as usize;
/// On a course, the camera's picture is this much finer. Its middle pixels are those of the smaller one.
const FINER: usize = 3;
pub const CAMERA_PX: (u32, u32) = (DEPTH_PX.0 * FINER as u32, DEPTH_PX.1 * FINER as u32);
const PILOT_HZ: f32 = 5.0;
const PILOT_FRAMES: usize = 3;
/// The pilot sees every other row and column.
const PILOT_PIXELS: usize = DEPTH_PIXELS / 4;
const PILOT_ROW: usize = PILOT_PIXELS + 10;

/// On a course it also gets where the post is: sine and cosine to the right, distance, time since it
/// saw it, and whether it ever did.
const COURSE_ROW: usize = PILOT_ROW + 5;
const COURSE_FAR_M: f32 = 5.0;
/// And, for each pixel of its picture, the height of the tallest thing that the camera sees there:
/// a mug is too small for the pixels themselves.
const COURSE_INPUTS: usize = PILOT_FRAMES * (COURSE_ROW + PILOT_PIXELS);
/// Height of its eyes, and what counts as 1.
const EYE_M: f32 = 0.82;
const TALL_M: f32 = 0.1;
/// How far from the floor a point may be to count as floor, at first and then again.
const FLOOR_M: [f32; 2] = [0.12, 0.03];
const COURSE_AGO_S: f32 = 5.0;
/// A detector may take this long.
const TRACK_S: f32 = 1.0;

/// With `legs.bin`, which was trained by `legs.py`.
const LEGS_FULL: [f32; 3] = [1.0, 1.5, 0.5];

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

/// How fast a program of ours turns the arms when it holds them itself.
const ARM_RAD_S: f32 = 2.0;
/// A gripper is told to close this much past where its tips meet, so that they press on what they hold.
const SQUEEZE_M: f32 = 0.003;

/// Arms that hold something in front, for the left arm and then the right, as actions: shoulder pitch, roll, yaw,
/// elbow pitch and roll. The upper arms hang, the forearms point ahead, and the jaws close across.
pub const HOLDING: [f32; 10] = [
    0.333, -0.667, 0.0, 0.783, -0.331, -0.333, 0.667, 0.0, -0.783, 0.331,
];

/// How upright (the trunk's up) and how still it must be before it stands still with the program.
const SETTLED_UP: f32 = 0.97;
const SETTLED_RAD_S: f32 = 0.3;

/// What a design adds for `hands=True`: grippers, with what turns, feeds and joins them.
#[derive(Clone, Debug, Deserialize)]
pub struct Hands {
    parts: Vec<PartInstance>,
    wires: Vec<(String, String)>,
    servos: BTreeMap<String, Servo>,
    /// Of the grippers, left first.
    joints: Vec<DrivenJoint>,
    /// Their roles, left first, for the arms in the design's `roles`.
    hands: Vec<Hand>,
    /// What the legs kneel on, left first.
    knees: Vec<String>,
    additions: Vec<Addition>,
}

/// A gripper's jaw angle for a width, which may be below 0 to press.
fn jaw_angle_rad(gripper: &Width, width_m: f32, (low, high): (f32, f32)) -> f32 {
    let (mut low, mut high) = (low - 0.5, high);
    for _ in 0..30 {
        let middle = (low + high) / 2.0;
        if gripper.width_m(middle) < width_m {
            low = middle;
        } else {
            high = middle;
        }
    }
    (low + high) / 2.0
}

fn find_link<'a>(link: &'a Link, name: &str) -> Option<&'a Link> {
    if link.name == name {
        return Some(link);
    }
    link.children
        .iter()
        .find_map(|child| find_link(child, name))
}

/// The middle of the first pad of `finger`, in the frame of the link it is on.
fn pad_of(body: &Link, finger: &str) -> Option<(String, Vec3)> {
    let (link, index) = framework::roles::pads(body, finger).into_iter().next()?;
    let shape = find_link(body, &link)?.shapes.get(index)?;
    Some((link, shape.position_m))
}

/// The body with what was built onto it.
fn with_additions(body: &Link, additions: &[Addition]) -> Link {
    fn attach(link: &mut Link, addition: &Addition) -> bool {
        if link.name == addition.on {
            link.children.push(addition.link.clone());
            return true;
        }
        link.children.iter_mut().any(|c| attach(c, addition))
    }
    let mut body = body.clone();
    for addition in additions {
        attach(&mut body, addition);
    }
    body
}

impl Hands {
    /// The design with them.
    pub fn add_to(&self, design: &JointedDesign) -> Result<JointedDesign, String> {
        let names: Vec<_> = self.joints.iter().map(|j| &j.name).collect();
        let told: Vec<_> = self.hands.iter().map(|g| &g.joint).collect();
        if names.len() != 2 || names != told || self.knees.len() != 2 {
            return Err(
                "`hands` needs two `joints`, left and right, a hand for each and two `knees`"
                    .into(),
            );
        }
        let mut design = design.clone();
        let roles = &mut design.roles;
        if roles.arms.len() != 2 || roles.legs.len() != 2 {
            return Err("`hands` needs two arms and two legs in the design's `roles`".into());
        }
        for (arm, hand) in roles.arms.iter_mut().zip(&self.hands) {
            arm.hand = Some(hand.clone());
        }
        for (leg, knee) in roles.legs.iter_mut().zip(&self.knees) {
            leg.knee = Some(knee.clone());
        }
        design.electronics.parts.extend(self.parts.iter().cloned());
        design.electronics.wires.extend(self.wires.iter().cloned());
        design.servos.extend(self.servos.clone());
        design.joints.extend(self.joints.iter().cloned());
        design.additions.extend(self.additions.iter().cloned());
        Ok(design)
    }
}

#[derive(Clone)]
pub struct HandJoint {
    pub drive: String,
    pub width: Width,
    /// The middles of the fixed pad and of the moving one, each in the frame of the link it is on.
    pub pads: [(String, Vec3); 2],
    ends: (f32, f32),
    speed_rad_s: f32,
    setpoint: f32,
    start: f32,
}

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
    pub fn load(file: &[u8], inputs: usize, outputs: usize) -> Result<Self, String> {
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

/// Networks that were trained for this robot, next to its file. It does without those it lacks.
#[derive(Clone, Default)]
struct Extras {
    getup: Option<Network>,
    stairs: Option<Network>,
    pilot: Option<Network>,
    course: Option<Network>,
    legs: Option<Network>,
    kneel: Option<Network>,
    /// Stepping to a place while standing, with `step.bin`, trained by `step.py`.
    step: Option<Network>,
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
    /// Down on its knees with a hand at a place, or getting up from there.
    Kneeling,
    /// Still on its feet, balanced, reaching with a hand or taking a short step.
    Standing,
}

/// What the program tells about itself while it runs.
pub struct Shared {
    /// As a [`Mode`].
    pub mode: AtomicU8,
    /// Bits of where it believes the post is: rad to the right, m and seconds ago.
    pub post: [AtomicU32; 3],
}

impl Default for Shared {
    fn default() -> Self {
        Self {
            mode: AtomicU8::new(0),
            post: [0; 3].map(|_| AtomicU32::new(f32::NAN.to_bits())),
        }
    }
}

/// Where it was and looked at some moment, in its own reckoning: x ahead and y to the left of where
/// it started.
#[derive(Clone)]
struct Moment {
    time_s: f32,
    at: Vec2,
    left_rad: f32,
    /// Turns a direction as its camera sees it to one that is level and ahead along -Z.
    view: Quat,
}

#[derive(Clone)]
pub struct Walker {
    network: Network,
    extras: Extras,
    joints: Vec<Joint>,
    /// Turns it left, and tilts it up. The policies don't know of it.
    head: Vec<Joint>,
    /// Grippers, left and right, if it has them.
    pub hands: Vec<HandJoint>,
    /// Places of the arms' joints in `joints`, when it has hands.
    arm_joints: Vec<usize>,
    /// The left and the right arm, from the shoulder to the middle between the pads, when it has hands.
    pub arms: Vec<crate::arm::Arm>,
    /// The middle of each sole, left then right, on the link that holds it.
    pub soles: Vec<(String, Vec3)>,
    /// What the arms are told while a policy of ours holds them, or until they are back where walking wants them.
    arm_setpoint: Option<Vec<f32>>,
    /// What the operator asks of kneeling, as in [`KNEEL_ACTIONS`].
    kneel_wish: [f32; KNEEL_ACTIONS],
    /// Whether to stand still (above 0.5 also reaching to the kneel's place, from 1 leaning and bending to it), and
    /// a step.
    stance_wish: [f32; STANCE_ACTIONS],
    stepped: bool,
    stance: Option<Stance>,
    /// When it was told to stand up from kneeling.
    kneel_up_s: Option<f32>,
    /// Kneels by a fixed sequence when there is no `kneel.bin`.
    kneeler: Option<Kneeler>,
    head_aim: [f32; 2],
    /// A place that the camera stays on, in its own reckoning like `track`, with how it was told.
    gaze: Option<(Vec3, [f32; 3])>,
    /// The heading that a steadied head keeps to, in its reckoning: the trunk's without its sway.
    steady_left_rad: f32,
    /// Turning left that it last asked of its legs (rad/s).
    asked_turn: f32,
    /// Its joints may give their peak torque while the operator holds the arms up.
    arms_peak: bool,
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
    /// Heights in the newest picture, and as many of them as the pilot remembers.
    tall: Vec<f32>,
    tall_frames: VecDeque<Vec<f32>>,
    /// Ahead and turning right, then the head to the right and up.
    pilot_wish: [f32; 4],
    pilot_next_s: f32,
    /// Whether the pilot goes to the post.
    on_course: bool,
    roams: bool,
    track: VecDeque<Moment>,
    /// Speed ahead and to the left that it last asked of its legs.
    asked_mps: Vec2,
    /// The post, reckoned like `track`, and when it last saw it.
    post: Option<(Vec2, f32)>,
    tags_s: f32,
    doing: Arc<Shared>,
    /// File of the policy that walks.
    pub walking: PathBuf,
    /// The robot without looks, so that it collides as plain boxes and cylinders.
    pub plain: Arc<JointedBuild>,
}

impl Walker {
    /// Ahead, turning right, to the right, whether it finds its own way (above 0) or goes to a place
    /// (below 0), and the head to the right and up, from where it rests. When it goes to a place, the
    /// first three can say where that is; see [`Walker::hear`].
    pub const ACTIONS: usize = 6;

    /// With hands, the width of each gripper, whether the arms do as told (above 0), an angle for each joint
    /// of the arms, and [`KNEEL_ACTIONS`].
    pub fn action_size(&self) -> usize {
        if self.hands.is_empty() {
            Self::ACTIONS
        } else {
            self.look_at() + LOOK_ACTIONS
        }
    }

    fn kneel_at(&self) -> usize {
        Self::ACTIONS + self.hands.len() + 1 + self.arm_joints.len()
    }

    fn look_at(&self) -> usize {
        self.kneel_at() + KNEEL_ACTIONS + STANCE_ACTIONS
    }

    pub fn macs(&self) -> f64 {
        let macs = |network: &Option<Network>| network.as_ref().map_or(0.0, Network::macs);
        let pilot = macs(&self.extras.pilot).max(macs(&self.extras.course));
        let walking = self.network.macs() + macs(&self.extras.legs);
        let getup = self.extras.getup.as_ref().map_or(0.0, Network::macs);
        let stairs = self.extras.stairs.as_ref().map_or(0.0, Network::macs);
        let kneel = macs(&self.extras.kneel).max(macs(&self.extras.step));
        // Only one of them moves the joints at a time.
        walking.max(getup).max(stairs).max(kneel) + pilot * f64::from(PILOT_HZ / RATE_HZ)
    }

    /// A copy for a new robot, and where to read what that one is doing.
    pub fn launch(&self) -> (Self, Arc<Shared>) {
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
        self.tall_frames.clear();
        if matches!(
            mode,
            Mode::Fallen | Mode::GettingUp | Mode::Kneeling | Mode::Standing
        ) {
            self.last_action.fill(0.0);
        }
        if mode != Mode::Standing
            && let Some(stance) = &mut self.stance
        {
            stance.idle();
        }
        self.kneel_up_s = None;
        if mode != Mode::Kneeling
            && let Some(kneeler) = &mut self.kneeler
        {
            kneeler.idle();
        }
        self.doing.mode.store(mode as u8, Ordering::Relaxed);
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
    hands: Option<&Hands>,
    body: Option<&str>,
) -> Result<(JointedBuild, Walker), String> {
    let with_hands = hands.map(|h| h.add_to(design)).transpose()?;
    let design = with_hands.as_ref().unwrap_or(design);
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
    let body = match body {
        Some(text) => text.to_string(),
        None => String::from_utf8(read("body.ron")?).map_err(|e| e.to_string())?,
    };
    let body = Link::from_ron(&body).map_err(|e| format!("body.ron:{e}"))?;
    let mut meshes = Meshes::new();
    load_meshes(&body, &read, &mut meshes)?;
    let build = build_jointed(design, &body, &meshes, catalog).map_err(|r| r.to_string())?;
    let plain_body = without_looks(body);
    let plain = build_plain(design, &plain_body, catalog);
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
    let whole = with_additions(&plain_body, &design.additions);
    let roles = &design.roles;
    let grippers: Vec<&Hand> = roles.arms.iter().filter_map(|a| a.hand.as_ref()).collect();
    let gripping = joints.split_off(joints.len() - grippers.len());
    let own = &design.joints[design.joints.len() - grippers.len()..];
    if own.iter().zip(&grippers).any(|(j, g)| j.name != g.joint) {
        return Err("the joints of the hands have to be the last, left first".into());
    }
    let hands: Vec<_> = gripping
        .into_iter()
        .zip(own)
        .zip(&grippers)
        .map(|((joint, own), gripper)| HandJoint {
            pads: gripper
                .fingers
                .clone()
                .map(|f| pad_of(&whole, &f).unwrap_or_default()),
            drive: joint.drive,
            width: gripper.width.unwrap_or(Width {
                pad_m: (0.0, 0.0),
                face_m: 0.0,
            }),
            ends: joint.ends,
            speed_rad_s: own.max_speed_rad_s.unwrap_or(f32::INFINITY),
            setpoint: joint.start,
            start: joint.start,
        })
        .collect();
    let head_joints: Vec<&String> = roles
        .head
        .iter()
        .flat_map(|h| h.pan.iter().chain(&h.tilt))
        .collect();
    let is_head = |j: &DrivenJoint| head_joints.contains(&&j.name);
    let first = design.joints.iter().position(is_head);
    let first = first.unwrap_or(joints.len());
    if !matches!(joints.len() - first, 0 | 2)
        || !design.joints[first..joints.len()].iter().all(is_head)
    {
        return Err("the last two joints have to be the ones that turn and tilt the head".into());
    }
    let head = joints.split_off(first);
    let arm_joints = if hands.is_empty() {
        Vec::new()
    } else {
        let arms = design.joints[..first].iter().enumerate();
        let ours = |name: &String| roles.arms.iter().any(|a| a.joints.contains(name));
        arms.filter(|(_, j)| ours(&j.name))
            .map(|(i, _)| i)
            .collect()
    };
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
    let arms = if hands.is_empty() {
        Vec::new()
    } else {
        roles
            .arms
            .iter()
            .map(|arm| arm_of(design, &whole, arm))
            .collect::<Result<_, _>>()?
    };
    let kneeler = match &hands[..] {
        [left, right] => {
            let names: Vec<String> = design.joints[..first]
                .iter()
                .map(|j| j.name.clone())
                .collect();
            Kneeler::new(
                &plain_body,
                &design.additions,
                roles,
                &names,
                joints.iter().map(|j| j.start).collect(),
                joints.iter().map(|j| j.ends).collect(),
                design.joints[..first]
                    .iter()
                    .map(|j| j.stiffness_nm_per_rad)
                    .collect(),
                [&left.pads, &right.pads],
            )
        }
        _ => None,
    };
    let stance = if arms.len() == 2 {
        let names: Vec<String> = design.joints[..first]
            .iter()
            .map(|j| j.name.clone())
            .collect();
        let skeleton = Skeleton::new(&plain_body, &design.additions, &names);
        let own = &design.joints[..first];
        Stance::new(
            skeleton,
            roles,
            &names,
            arms.clone(),
            joints.iter().map(|j| j.ends).collect(),
            own.iter().map(|j| j.stiffness_nm_per_rad).collect(),
            own.iter().map(|j| j.torque_limit_nm).collect(),
        )
    } else {
        None
    };
    let soles = roles
        .legs
        .iter()
        .filter_map(|leg| {
            let link = find_link(&plain_body, &leg.foot)?;
            Some((link.name.clone(), link.shapes.first()?.position_m))
        })
        .collect();
    let walker = Walker {
        arms,
        soles,
        network,
        extras: Extras {
            // The grippers and knee pads change how it gets up, so it has a network of its own for that.
            getup: trained(
                if hands.is_empty() {
                    "getup.bin"
                } else {
                    "getup-hands.bin"
                },
                FRAMES * (6 + 3 * count) + WAYS,
                count,
            )?,
            stairs: trained(
                "stairs.bin",
                FRAMES * (9 + 3 * count) + STAIRS_PICTURES * (DEPTH_PIXELS + 2),
                count,
            )?,
            pilot: trained("pilot.bin", PILOT_FRAMES * PILOT_ROW, 4)?,
            course: trained("course.bin", COURSE_INPUTS, 4)?,
            legs: trained("legs.bin", FRAMES * (9 + 3 * count), count)?,
            kneel: if hands.is_empty() {
                None
            } else {
                trained(
                    "kneel.bin",
                    FRAMES * (6 + 3 * count) + WAYS + KNEEL_ACTIONS,
                    count,
                )?
            },
            step: if hands.is_empty() {
                None
            } else {
                trained(
                    "step.bin",
                    FRAMES * (6 + 3 * count) + WAYS + KNEEL_ACTIONS,
                    count,
                )?
            },
        },
        joints,
        head,
        hands,
        arm_joints,
        arm_setpoint: None,
        arms_peak: false,
        kneel_wish: [0.0; KNEEL_ACTIONS],
        stance_wish: [0.0; STANCE_ACTIONS],
        stepped: false,
        stance,
        kneel_up_s: None,
        kneeler,
        head_aim: [0.0; 2],
        gaze: None,
        steady_left_rad: 0.0,
        asked_turn: 0.0,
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
        tall: Vec::new(),
        tall_frames: VecDeque::new(),
        pilot_wish: [0.0; 4],
        pilot_next_s: 0.0,
        on_course: false,
        roams: false,
        track: VecDeque::new(),
        asked_mps: Vec2::ZERO,
        post: None,
        tags_s: -1.0,
        doing: Arc::default(),
        walking: folder.join("policy.bin"),
        plain,
    };
    Ok((build, walker))
}

/// One arm as an arm on a base, the trunk: its joints, and the place between the pads of its gripper when they are
/// parallel, where the fingers point and the way they close.
fn arm_of(
    design: &JointedDesign,
    body: &Link,
    role: &framework::roles::Arm,
) -> Result<crate::arm::Arm, String> {
    let hand = role
        .hand
        .clone()
        .ok_or("each arm with hands needs a `hand`")?;
    let mut arm = design.clone();
    arm.joints.retain(|j| role.joints.contains(&j.name));
    crate::arm::describe(&arm, body, hand)
}

pub(crate) fn joint_limits(link: &Link, limits: &mut BTreeMap<String, (f32, f32)>) {
    if let Some(joint) = &link.joint {
        limits.extend(joint.limits_rad.map(|ends| (joint.name.clone(), ends)));
    }
    for child in &link.children {
        joint_limits(child, limits);
    }
}

pub(crate) fn without_looks(mut link: Link) -> Link {
    link.looks.clear();
    link.children = link.children.into_iter().map(without_looks).collect();
    link
}

pub(crate) fn load_meshes(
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
pub fn ahead_left_up(v: Vec3) -> [f32; 3] {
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

    /// Rooms without steps: it doesn't climb, so that it doesn't take the edges of furniture for steps.
    pub fn on_flat_floors(&mut self) {
        self.extras.stairs = None;
    }

    /// While the operator holds the arms, every joint may give its peak torque: the shoulders' 4 N·m that they
    /// keep up for long nearly all go to holding the arm itself out at table height.
    pub fn with_arms_at_peak(&mut self) {
        self.arms_peak = true;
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
            Mode::Walking
                if self.kneel_wish[0] > 0.0
                    && (self.extras.kneel.is_some() || self.kneeler.is_some()) =>
            {
                self.switch(Mode::Kneeling, now)
            }
            // Only once it stands upright and still: the program holds the feet and the trunk as it finds them.
            Mode::Walking
                if self.stance_wish[0] > 0.0
                    && self.stance.is_some()
                    && body.up[2] > SETTLED_UP
                    && body.gyro.iter().all(|w| w.abs() < SETTLED_RAD_S) =>
            {
                self.switch(Mode::Standing, now)
            }
            Mode::Walking if self.step_seen_s == now && self.extras.stairs.is_some() => {
                self.switch(Mode::Climbing, now)
            }
            Mode::Kneeling if body.up[2] < KNEEL_FALLEN_UP => self.switch(Mode::Fallen, now),
            Mode::Kneeling if self.kneel_wish[0] <= 0.0 => {
                let up_s = *self.kneel_up_s.get_or_insert(now);
                let standing = body.up[2] > 0.97 && off < 0.04 && spin < 0.5;
                if self.calm_for(standing, now, 0.5) {
                    self.switch(Mode::Walking, now);
                } else if now - up_s > KNEEL_UP_S {
                    self.switch(Mode::Fallen, now);
                }
            }
            Mode::Kneeling => self.kneel_up_s = None,
            Mode::Standing if body.up[2] < KNEEL_FALLEN_UP => self.switch(Mode::Fallen, now),
            Mode::Standing
                if self.stance_wish[0] <= 0.0
                    && self.stance.as_ref().is_some_and(|s| s.settled(now)) =>
            {
                self.switch(Mode::Walking, now)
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
        self.roams = asked[3] > 0.0;
        if asked[3] != 0.0 {
            let on_course = asked[3] < 0.0;
            if on_course != self.on_course {
                self.pilot_frames.clear();
                self.tall_frames.clear();
            }
            self.on_course = on_course;
            if on_course {
                self.hear(asked, io.time_s);
            }
            return self.find_way(io, body);
        }
        self.on_course = false;
        self.pilot_frames.clear();
        self.tall_frames.clear();
        [asked[0], asked[1], asked[2]]
    }

    /// Somebody else saw where to go, such as a detector: the direction in half turns to the right,
    /// the distance, and how long ago.
    fn hear(&mut self, [right, far, ago_s, _]: [f32; 4], now: f32) {
        let seen_s = now - ago_s.max(0.0);
        if far > 0.0
            && let Some(then) = self.moment(seen_s)
        {
            let off = Vec2::from_angle(-right * PI) * far * COURSE_FAR_M;
            let place = then.at + Vec2::from_angle(then.left_rad).rotate(off);
            self.post = Some((place, seen_s));
        }
    }

    fn moment(&self, time_s: f32) -> Option<&Moment> {
        let away = |m: &&Moment| (m.time_s - time_s).abs();
        let track = self.track.iter();
        track.min_by(|a, b| away(a).total_cmp(&away(b)))
    }

    /// Keeps count of where it goes, and of where the post must be by now.
    fn reckon(&mut self, io: &ProgramIo, body: &Body) {
        let now = io.time_s;
        let (mut at, mut left_rad) = (Vec2::ZERO, 0.0);
        if let Some(last) = self.track.back() {
            let dt = now - last.time_s;
            let spin: f32 = body.gyro.iter().zip(&body.up).map(|(g, u)| g * u).sum();
            left_rad = last.left_rad + spin * dt;
            at = last.at + Vec2::from_angle(left_rad).rotate(self.asked_mps) * dt;
        }
        let view = body.view();
        self.track.push_back(Moment {
            time_s: now,
            at,
            left_rad,
            view,
        });
        while self.track[0].time_s < now - TRACK_S {
            self.track.pop_front();
        }
        let tags = self.camera.as_ref().and_then(|c| io.tags(c));
        if let Some(tags) = tags.filter(|t| t.taken_s > self.tags_s) {
            self.tags_s = tags.taken_s;
            let then = self.moment(tags.taken_s).expect("has one by now");
            let nearest = tags.seen.iter().map(|t| t.position_m);
            if let Some(tag) = nearest.min_by(|a, b| a.length().total_cmp(&b.length())) {
                let level = then.view * (tag + Vec3::new(0.0, 0.0, -EYE_AHEAD_M));
                let off = Vec2::new(-level.z, -level.x);
                // The tag is on the post's surface.
                let off = off + off.normalize_or_zero() * crate::course::POST_M.x / 2.0;
                let post = then.at + Vec2::from_angle(then.left_rad).rotate(off);
                self.post = Some((post, tags.taken_s));
            }
        }
        let told = self.post_now(now).unwrap_or([f32::NAN; 3]);
        for (bits, value) in self.doing.post.iter().zip(told) {
            bits.store(value.to_bits(), Ordering::Relaxed);
        }
    }

    /// To the right (rad), how far, and how long ago it saw it.
    fn post_now(&self, now: f32) -> Option<[f32; 3]> {
        let ((post, seen_s), here) = (self.post?, self.track.back()?);
        let off = Vec2::from_angle(-here.left_rad).rotate(post - here.at);
        Some([-off.to_angle(), off.length(), now - seen_s])
    }

    fn find_way(&mut self, io: &ProgramIo, body: &Body) -> [f32; 3] {
        let post = self.on_course.then(|| self.post_now(io.time_s));
        if let Some(Some([_, far_m, _])) = post
            // Its reckoning may be off by a little.
            && far_m < crate::course::THERE_M - 0.1
        {
            return [0.0; 3];
        }
        let pilot = if self.on_course {
            &self.extras.course
        } else {
            &self.extras.pilot
        };
        let Some(pilot) = pilot else {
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
            match post {
                None => {}
                Some(None) => row.extend([0.0, 0.0, 0.0, 1.0, 0.0]),
                Some(Some([right, far_m, ago_s])) => row.extend([
                    right.sin(),
                    right.cos(),
                    (far_m / COURSE_FAR_M).min(1.0),
                    (ago_s / COURSE_AGO_S).min(1.0),
                    1.0,
                ]),
            }
            let mut seen = remember(&mut self.pilot_frames, row, PILOT_FRAMES);
            if self.on_course {
                let mut tall = self.tall.clone();
                tall.resize(PILOT_PIXELS, 0.0);
                seen.extend(remember(&mut self.tall_frames, tall, PILOT_FRAMES));
            }
            let wish = pilot.run(seen);
            self.pilot_wish = std::array::from_fn(|i| wish[i].clamp(-1.0, 1.0));
            self.pilot_wish[0] = self.pilot_wish[0].max(-0.5);
        }
        self.head_aim = [self.pilot_wish[2], self.pilot_wish[3]];
        [self.pilot_wish[0], self.pilot_wish[1], 0.0]
    }

    fn walk(&mut self, wish: [f32; 3], body: &Body) {
        // The pilot that roams learned with the designers' policy alone.
        let legs = self.extras.legs.as_ref().filter(|_| !self.roams);
        let full = if legs.is_some() { LEGS_FULL } else { FULL };
        let [mut ahead, right_turn, right] = std::array::from_fn(|i| wish[i] * full[i]);
        if legs.is_none() && right_turn.abs() > 0.1 && ahead.abs() < TURNING_MPS {
            ahead = TURNING_MPS.copysign(ahead);
        }
        self.asked_mps = Vec2::new(ahead, -right);
        self.asked_turn = -right_turn;
        // It falls if asked for more than it knows.
        let known = ahead.clamp(-FULL[0], FULL[0]);
        let mut seen = vec![known, -right, -right_turn];
        seen.extend(body.gyro);
        seen.extend(body.up.map(|u| -u));
        seen.extend(&body.angles);
        seen.extend(&body.speeds);
        seen.extend(&self.last_action);
        let mut action = self.network.run(seen);
        if let Some(legs) = legs {
            let row = self.senses([ahead, -right, -right_turn], body);
            let more = legs.run(remember(&mut self.frames, row, FRAMES));
            action.iter_mut().zip(more).for_each(|(a, m)| *a += m);
        } else {
            self.frames.clear();
        }
        self.last_action = action;
    }

    /// A row of what the networks that climb and correct the walk remember.
    fn senses(&self, wish: [f32; 3], body: &Body) -> Vec<f32> {
        let mut row = wish.to_vec();
        row.extend(body.gyro);
        row.extend(body.up.map(|u| -u));
        row.extend(&body.angles);
        row.extend(body.speeds.iter().map(|s| s * 0.05));
        // Walking leaves far larger ones behind.
        row.extend(self.last_action.iter().map(|a| a.clamp(-MOST, MOST)));
        row
    }

    fn look(&mut self, io: &ProgramIo, body: &Body) {
        let depth = self.camera.as_ref().and_then(|c| io.depth(c));
        let fine = (CAMERA_PX.0 * CAMERA_PX.1) as usize;
        let Some(depth) = depth.filter(|d| [DEPTH_PIXELS, fine].contains(&d.distances_m.len()))
        else {
            self.pictures.clear();
            return;
        };
        if self.pictures.back().is_some_and(|p| p.0 == depth.taken_s) {
            return;
        }
        if depth.distances_m.len() == fine {
            let then = self.moment(depth.taken_s);
            let view = then.map_or_else(|| body.view(), |m| m.view);
            self.tall = tallest(&depth.distances_m, view);
        }
        let distances_m = smaller(&depth.distances_m);
        let mut near: Vec<f32> = distances_m.iter().map(|d| nearness(*d)).collect();
        near.extend(body.head);
        self.pictures.push_back((depth.taken_s, near));
        let old = depth.taken_s - STAIRS_AGO_S * (STAIRS_PICTURES - 1) as f32;
        while self.pictures.get(1).is_some_and(|p| p.0 <= old) {
            self.pictures.pop_front();
        }
        let step = sees_step(&distances_m, body);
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
        let row = self.senses([ahead, -right, -right_turn], body);
        self.asked_mps = Vec2::new(ahead, -right);
        let mut seen = remember(&mut self.frames, row, FRAMES);
        for i in 0..STAIRS_PICTURES {
            let then = newest + 1e-3 - STAIRS_AGO_S * i as f32;
            let mut older = self.pictures.iter().rev();
            let picture = older.find(|p| p.0 <= then).unwrap_or(&self.pictures[0]);
            seen.extend(&picture.1);
        }
        self.last_action = stairs.run(seen);
        for action in &mut self.last_action {
            *action = action.clamp(-MOST, MOST);
        }
    }

    /// As getting up the open way, and then where the hand should go and whether to be down.
    fn kneel(&mut self, body: &Body, now: f32) {
        let Some(kneel) = &self.extras.kneel else {
            let Some(kneeler) = &mut self.kneeler else {
                return;
            };
            let angles: Vec<f32> = body
                .angles
                .iter()
                .zip(&self.joints)
                .map(|(a, j)| a + j.start)
                .collect();
            let trunk = |[ahead, left, up]: [f32; 3]| Vec3::new(-left, up, -ahead);
            let wanted = kneeler.angles(
                &angles,
                trunk(body.up),
                trunk(body.gyro),
                self.kneel_wish,
                now,
            );
            self.last_action = wanted
                .iter()
                .zip(&self.joints)
                .map(|(a, j)| (a - j.start) / GETUP_RAD)
                .collect();
            return;
        };
        let mut row = body.up.to_vec();
        row.extend(body.gyro.map(|w| w * 0.25));
        row.extend(&body.angles);
        row.extend(body.speeds.iter().map(|s| s * 0.05));
        row.extend(&self.last_action);
        let mut seen = remember(&mut self.frames, row, FRAMES);
        seen.extend((0..WAYS).map(|way| f32::from(way == 0)));
        let [down, ahead, left, up] = self.kneel_wish;
        seen.extend([ahead, left, up, f32::from(down > 0.0)]);
        self.last_action = kneel.run(seen);
        for action in &mut self.last_action {
            *action = action.clamp(-6.0, 6.0);
        }
    }

    fn stand(&mut self, body: &Body, now: f32) {
        let Some(stance) = &mut self.stance else {
            return;
        };
        let [still, step] = self.stance_wish;
        let [_, ahead, left, up] = self.kneel_wish;
        // A network steps for as long as the operator holds the number up; the program starts anew after it.
        if let Some(network) = &self.extras.step {
            if step > 0.0 {
                // It begins as it practised, without what the program last did.
                if !self.stepped {
                    self.frames.clear();
                    self.last_action.iter_mut().for_each(|a| *a = 0.0);
                }
                self.stepped = true;
                stance.idle();
                let mut row = body.up.to_vec();
                row.extend(body.gyro.map(|w| w * 0.25));
                row.extend(&body.angles);
                row.extend(body.speeds.iter().map(|s| s * 0.05));
                row.extend(&self.last_action);
                let mut seen = remember(&mut self.frames, row, FRAMES);
                seen.extend((0..WAYS).map(|way| f32::from(way == 0)));
                seen.extend([ahead, left, up, 1.0]);
                self.last_action = network.run(seen);
                for action in &mut self.last_action {
                    *action = action.clamp(-6.0, 6.0);
                }
                return;
            }
            self.stepped = false;
        }
        let stepping = step > 0.0 && !self.stepped;
        self.stepped = step > 0.0;
        let wish = Wish {
            reach: (still > 0.5).then_some(Vec3::new(-left, up, -ahead)),
            lean: still >= 1.0,
            step: stepping.then_some((Vec2::new(-left, -ahead), up)),
        };
        let angles: Vec<f32> = body
            .angles
            .iter()
            .zip(&self.joints)
            .map(|(a, j)| a + j.start)
            .collect();
        let trunk = |[ahead, left, up]: [f32; 3]| Vec3::new(-left, up, -ahead);
        let mut wanted = stance.angles(&angles, trunk(body.up), trunk(body.gyro), &wish, now);
        if wanted.iter().any(|a| !a.is_finite()) {
            wanted = angles.clone();
        }
        self.last_action = wanted
            .iter()
            .zip(&self.joints)
            .map(|(a, j)| (a - j.start) / GETUP_RAD)
            .collect();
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
pub fn remember(frames: &mut VecDeque<Vec<f32>>, row: Vec<f32>, count: usize) -> Vec<f32> {
    if frames.is_empty() {
        frames.resize(count, row.clone());
    }
    frames.pop_front();
    frames.push_back(row);
    frames.iter().flatten().copied().collect()
}

/// The picture of `DEPTH_PX` in the camera's finer one.
pub fn smaller(picture: &[f32]) -> Vec<f32> {
    if picture.len() == DEPTH_PIXELS {
        return picture.to_vec();
    }
    let rows = picture.as_chunks::<{ CAMERA_PX.0 as usize }>().0.iter();
    rows.skip(FINER / 2)
        .step_by(FINER)
        .flat_map(|row| row.iter().skip(FINER / 2).step_by(FINER).copied())
        .collect()
}

/// For each pixel that the pilot gets, the height of the tallest thing in that part of the picture.
/// It takes every other row and column, so that the pilot's own pixels are among them. `course.py`
/// in training does the same.
fn tallest(distances_m: &[f32], view: Quat) -> Vec<f32> {
    let (width, height) = (CAMERA_PX.0 as usize, CAMERA_PX.1 as usize);
    let part = 2 * FINER;
    let across = |i: usize, n: usize| (2 * i + 1) as f32 / n as f32 - 1.0;
    let mut points = Vec::new();
    for row in (1..height).step_by(2) {
        for pair in 0..width / 2 {
            let column = 2 * pair + usize::from(pair < width / 4);
            let distance_m = distances_m[row * width + column];
            if distance_m.is_nan() {
                continue;
            }
            let (x, y) = (across(column, width), across(row, height));
            let ray = Vec3::new(x * DEPTH_SPAN.0, -y * DEPTH_SPAN.1, -1.0);
            let place = view * ray * distance_m;
            let cell = row / part * (width / part) + column / part;
            points.push((cell, Vec3::new(1.0, place.x, place.z), EYE_M + place.y));
        }
    }
    // It only knows roughly which way is up, so it looks for the floor in the picture.
    let mut floor = Vec3::ZERO;
    for near_m in FLOOR_M {
        // Without points, the floor is where it should be.
        let (mut square, mut sum) = (Mat3::IDENTITY, Vec3::ZERO);
        for &(_, at, high) in &points {
            if (high - floor.dot(at)).abs() < near_m {
                square += Mat3::from_cols(at * at.x, at * at.y, at * at.z);
                sum += at * high;
            }
        }
        floor = square.inverse() * sum;
    }
    let mut tallest = vec![f32::NEG_INFINITY; PILOT_PIXELS];
    for (cell, at, high) in points {
        tallest[cell] = tallest[cell].max(high - floor.dot(at));
    }
    let scaled = |high: f32| (high / TALL_M).clamp(-0.5, 1.0);
    let seen = tallest.into_iter();
    seen.map(|high| if high.is_finite() { scaled(high) } else { 0.0 })
        .collect()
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
impl Body {
    /// Turns what its camera sees to a frame that is level, with -Z ahead and x to the right.
    fn view(&self) -> Quat {
        let [ahead, left, up] = self.up;
        let level = Quat::from_rotation_arc(Vec3::new(-left, up, -ahead).normalize(), Vec3::Y);
        level * Quat::from_rotation_y(self.head[0]) * Quat::from_rotation_x(self.head[1])
    }
}

fn sees_step(distances_m: &[f32], body: &Body) -> bool {
    let (width, height) = (DEPTH_PX.0 as usize, DEPTH_PX.1 as usize);
    let turn = body.view();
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
        self.track.clear();
        self.post = None;
        self.gaze = None;
        self.steady_left_rad = 0.0;
        self.arm_setpoint = None;
        for hand in &mut self.hands {
            hand.setpoint = hand.start;
        }
    }

    fn tick(&mut self, io: &ProgramIo) -> PolicyCommand {
        self.head_aim = [io.operator[4], io.operator[5]].map(|a| a.clamp(-1.0, 1.0));
        if !self.hands.is_empty() {
            let at = self.kneel_at();
            self.kneel_wish
                .copy_from_slice(&io.operator[at..at + KNEEL_ACTIONS]);
            let at = at + KNEEL_ACTIONS;
            self.stance_wish
                .copy_from_slice(&io.operator[at..at + STANCE_ACTIONS]);
        }
        let mut steady = None;
        if let Some(body) = self.measure(io) {
            self.look(io, &body);
            self.reckon(io, &body);
            self.hold_gaze(io);
            self.asked_mps = Vec2::ZERO;
            self.asked_turn = 0.0;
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
                Mode::Kneeling => self.kneel(&body, io.time_s),
                Mode::Standing => self.stand(&body, io.time_s),
            }
            steady = self.steadied(&body);
        }
        let mut command = PolicyCommand::default();
        let scale = match self.mode {
            Mode::GettingUp | Mode::Kneeling | Mode::Standing => {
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
        let corrected = self.mode == Mode::Walking && !self.frames.is_empty();
        for ((out, action), joint) in command.iter_mut().zip(&self.last_action).zip(&self.joints) {
            let action = if corrected {
                action.clamp(-MOST, MOST)
            } else {
                *action
            };
            *out = action * scale + joint.start;
            if matches!(self.mode, Mode::GettingUp | Mode::Kneeling | Mode::Standing) {
                *out = out.clamp(joint.reach.0, joint.reach.1);
            }
        }
        let first = self.joints.len();
        let angles = steady.unwrap_or_else(|| self.aimed());
        for (i, (joint, angle)) in self.head.iter().zip(angles).enumerate() {
            command[first + i] = angle.clamp(joint.ends.0, joint.ends.1);
        }
        if !self.hands.is_empty() {
            self.use_hands(io, &mut command);
        }
        command
    }
}

impl Walker {
    /// The head's angles, left and up, for `head_aim` as the trunk is turned and tilted.
    fn aimed(&self) -> [f32; 2] {
        // Positive angles turn it left.
        let aim = [-self.head_aim[0], self.head_aim[1]];
        std::array::from_fn(|i| {
            let joint = &self.head[i];
            let (low, high) = joint.ends;
            let way = if aim[i] < 0.0 {
                joint.start - low
            } else {
                high - joint.start
            };
            joint.start + aim[i] * way
        })
    }

    /// Takes a new place to look at when the operator tells one, as it is from where it stands now.
    fn hold_gaze(&mut self, io: &ProgramIo) {
        if self.hands.is_empty() {
            return;
        }
        let at = self.look_at();
        let [on, ahead, left, up] = std::array::from_fn(|i| io.operator[at + i]);
        if on <= 0.0 {
            self.gaze = None;
            return;
        }
        let told = [ahead, left, up];
        if self.gaze.is_some_and(|(_, was)| was == told) {
            return;
        }
        let Some(here) = self.track.back() else {
            return;
        };
        let flat = here.at + Vec2::from_angle(here.left_rad).rotate(Vec2::new(ahead, left));
        self.gaze = Some((flat.extend(up), told));
    }

    /// The head's angles that keep the camera steady while it walks: level as told whatever the trunk's tilt, and
    /// turned from a heading without the trunk's sway, or on the place it looks at. `None` while another program aims
    /// it, or while it lies.
    fn steadied(&mut self, body: &Body) -> Option<[f32; 2]> {
        let here = self.track.back()?.clone();
        let dt = 1.0 / RATE_HZ;
        self.steady_left_rad += self.asked_turn * dt;
        let sway = (here.left_rad - self.steady_left_rad + PI).rem_euclid(2.0 * PI) - PI;
        self.steady_left_rad += sway * (dt / STEADY_S).min(1.0);
        let others = self.roams || self.on_course;
        if others || !matches!(self.mode, Mode::Walking | Mode::Standing | Mode::Kneeling) {
            self.steady_left_rad = here.left_rad;
            return None;
        }
        let (turn, rise) = if let Some((place, _)) = self.gaze {
            let off = Vec2::from_angle(-here.left_rad).rotate(place.truncate() - here.at);
            let far = (off.length() - TILT_AHEAD_M).max(0.05);
            (off.y.atan2(off.x), (place.z - TILT_UP_M).atan2(far))
        } else {
            let [pan, tilt] = self.aimed();
            (pan - sway, tilt)
        };
        // How the trunk will be tilted by then, from how fast it turns.
        let up = Vec3::from(body.up);
        let up = up - Vec3::from(body.gyro).cross(up) * HEAD_AHEAD_S;
        Some(head_angles(up.into(), turn, rise))
    }
}

/// The pan and tilt that point the camera `turn` to the left of the trunk's heading and `rise` up from level, however
/// the trunk is tilted. `up` is which way is up as the trunk measures it, ahead, left and up.
fn head_angles(up: [f32; 3], turn: f32, rise: f32) -> [f32; 2] {
    let up = Vec3::from(up).normalize_or(Vec3::Z);
    let ahead = (Vec3::X - up * up.x).normalize_or(Vec3::X);
    let left = up.cross(ahead);
    let way = (ahead * turn.cos() + left * turn.sin()) * rise.cos() + up * rise.sin();
    [way.y.atan2(way.x), way.z.atan2(way.truncate().length())]
}

impl Walker {
    /// Grippers and, if told so while it is on its feet, the arms, no faster than [`ARM_RAD_S`].
    fn use_hands(&mut self, io: &ProgramIo, command: &mut PolicyCommand) {
        let first = self.joints.len() + self.head.len();
        let told = &io.operator[Self::ACTIONS..];
        let lying = matches!(self.mode, Mode::Fallen | Mode::GettingUp);
        for (i, hand) in self.hands.iter_mut().enumerate() {
            // Not quite open, where it would push against its stop.
            let widest = hand.width.width_m(hand.ends.1 - 0.03);
            let narrowest = hand.width.width_m(hand.ends.0) - SQUEEZE_M;
            let share = (told[i].clamp(-1.0, 1.0) + 1.0) / 2.0;
            let width = narrowest + share * (widest - narrowest);
            // On the floor the jaws are shut, tips together without pressing, as getting up was practised.
            let wanted = if lying {
                hand.ends.0
            } else {
                jaw_angle_rad(&hand.width, width, hand.ends)
            };
            let most = hand.speed_rad_s / RATE_HZ;
            hand.setpoint += (wanted - hand.setpoint).clamp(-most, most);
            command[first + i] = hand.setpoint;
        }
        let told = &told[self.hands.len()..];
        // Whatever network moves the legs, the arms are the operator's, except while getting up and kneeling, which
        // need them.
        let reaching = self.mode == Mode::Standing && self.stance_wish[0] > 0.5;
        let standing =
            !matches!(self.mode, Mode::Fallen | Mode::GettingUp | Mode::Kneeling) && !reaching;
        let walking: Vec<f32> = self.arm_joints.iter().map(|&j| command[j]).collect();
        if self.arms_peak && standing && told[0] > 0.0 {
            command[PEAK_CHANNEL] = 1.0;
        }
        let wanted: Vec<f32> = if standing && told[0] > 0.0 {
            let joints = self.arm_joints.iter().zip(&told[1..]);
            joints
                .map(|(&j, a)| {
                    let (low, high) = self.joints[j].ends;
                    low + (high - low) * (a.clamp(-1.0, 1.0) + 1.0) / 2.0
                })
                .collect()
        } else if standing && self.arm_setpoint.is_some() {
            walking.clone()
        } else {
            self.arm_setpoint = None;
            return;
        };
        let most = ARM_RAD_S / RATE_HZ;
        let setpoint = self.arm_setpoint.get_or_insert(walking);
        let mut there = true;
        for ((setpoint, wanted), &j) in setpoint.iter_mut().zip(&wanted).zip(&self.arm_joints) {
            let by = wanted - *setpoint;
            there &= by.abs() <= most;
            *setpoint += by.clamp(-most, most);
            command[j] = *setpoint;
        }
        if there && told[0] <= 0.0 {
            self.arm_setpoint = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Settings;
    use crate::episode::{Episode, EpisodeConfig, HeadlessSim, RobotLayout, load_robot};
    use crate::places::Place;
    use engine::prelude::{BodyDef, BodyTree, GeomDef, JointDef, Shape, TreeBodies};

    fn settings(hands: bool) -> Settings {
        let robots = Path::new(env!("CARGO_MANIFEST_DIR")).join("../src/robots_gym/robots");
        Settings {
            robot: robots.join("humanoid.ron"),
            parts_dirs: Vec::new(),
            control_hz: 20,
            macs: 10_000.0,
            max_steer: 0.3,
            arena_size_m: 4.0,
            obstacles: 0,
            obstacle_size_m: (0.1, 0.4),
            spawn_clearance_m: 0.4,
            goal_distance_m: (1.0, 2.5),
            goal_clearance_m: 0.25,
            ambient_c: (25.0, 25.0),
            battery_soc: (1.0, 1.0),
            floor: "concrete".into(),
            wind_mps: None,
            wind_gusts: 0.2,
            visibility_m: None,
            floor_friction: None,
            marker: false,
            picture_px: None,
            picture_hz: None,
            fallen: false,
            fallen_where: "open".into(),
            stairs_m: None,
            terrain: None,
            course: false,
            fine_depth: false,
            lighting: None,
            furnished: false,
            room_size_m: (4.0, 6.0),
            robot_radius_m: 0.3,
            things: (0, 0),
            target: None,
            vision_s: None,
            thing: None,
            reach_m: (0.15, 0.26),
            damage: false,
            wear: None,
            broken: (0, 0),
            broken_parts: Vec::new(),
            keep_wear: false,
            spread: 0.0,
            hands,
            clean: false,
            room_type: None,
            mess: None,
            object_variety: false,
            dirt_specks: 0,
            rig: None,
            variants: None,
            bounce: false,
            sensor_bias: false,
            bus_drop_rate: None,
            gear_play: false,
            lens_dust: false,
        }
    }

    /// Needs the humanoid in `$ROBOTS_BODIES`: `python -m robots_gym.get humanoid`.
    fn humanoid(hands: bool) -> Option<EpisodeConfig> {
        let bodies = PathBuf::from(std::env::var("ROBOTS_BODIES").ok()?);
        let world = settings(hands);
        let text = std::fs::read_to_string(&world.robot).unwrap();
        let machine = load_robot(&world.robot, &text, &world, &bodies, None).unwrap();
        let layout = RobotLayout::new(&machine).unwrap();
        let arena = engine::prelude::ArenaConfig {
            obstacle_count: 0,
            ..Default::default()
        };
        let arena = arena
            .with_materials(&parts::catalog(), "concrete", "plywood")
            .unwrap();
        Some(EpisodeConfig {
            machine,
            layout,
            arena,
            room: None,
            thing: None,
            place: Place::Open,
            updates_per_action: 3,
            world,
            variety: None,
        })
    }

    /// Carries a mug of `kg` in the left gripper for 10 s at 0.4 m/s, then stands for 3 minutes. The arms hang, or
    /// with `ahead` the elbows are bent by 45° and it doesn't stop. Returns how far it slipped while walking.
    fn carry(config: &EpisodeConfig, kg: f32, ahead: bool) -> f32 {
        let mut sim = HeadlessSim::new(config, 1).unwrap();
        let mut action = vec![0.0; config.machine.action_size()];
        // The left gripper just touches the mug.
        action[6..8].copy_from_slice(&[0.535, 1.0]);
        if ahead {
            action[8] = 1.0;
            let elbow = 0.8 / 1.57;
            action[9..19].copy_from_slice(&[
                0.333,
                -0.667,
                0.0,
                2.0 * elbow - 1.0,
                -0.331,
                -0.333,
                0.667,
                0.0,
                1.0 - 2.0 * elbow,
                0.331,
            ]);
        }
        let run = |sim: &mut HeadlessSim, action: &[f32], steps: usize| {
            (0..steps).for_each(|_| sim.step(config, action));
        };
        run(&mut sim, &action, 40);
        let palm = |sim: &HeadlessSim| {
            let world = sim.world();
            let robot = world.resource::<Episode>().robot;
            let palm = world.get::<TreeBodies>(robot).unwrap().0["hand_left_palm"];
            *world.get::<Transform>(palm).unwrap()
        };
        // 8 cm wide and 10 cm high, against the fixed pad, and as upright as it can be between the pads. What it is
        // made of doesn't matter, as the pads' friction counts alone.
        let at = palm(&sim);
        let middle = at.transform_point(Vec3::new(0.0, -0.09, -0.011 + 0.04));
        let up = at.rotation.inverse() * Vec3::Y;
        let upright = at.rotation * Quat::from_rotation_z((-up.x).atan2(up.y));
        let mut mug = BodyDef::new("mug", JointDef::Free)
            .at(Transform::from_translation(middle).with_rotation(upright));
        let shape = Shape::Cylinder {
            radius: 0.04,
            length: 0.1,
        };
        mug.geoms.push(GeomDef::new(
            "mug",
            shape,
            kg,
            parts::catalog().materials["abs"].clone(),
        ));
        let mug = sim.world_mut().spawn(BodyTree(mug)).id();
        let in_hand = |sim: &HeadlessSim| {
            let at = sim.world().get::<Transform>(mug).unwrap().translation;
            palm(sim).compute_affine().inverse().transform_point3(at)
        };
        let signal = |sim: &HeadlessSim, name: &str| {
            let columns = crate::signals::columns(config);
            let mut row = vec![0.0; columns.iter().map(|c| c.1).sum()];
            crate::signals::write(sim.world(), config, &mut row);
            let at: usize = columns
                .iter()
                .take_while(|c| c.0 != name)
                .map(|c| c.1)
                .sum();
            row[at..].to_vec()
        };
        action[6] = -1.0;
        run(&mut sim, &action, 20);
        let held = in_hand(&sim);
        action[0] = 0.4;
        let mut slipped = 0.0f32;
        for _ in 0..200 {
            sim.step(config, &action);
            slipped = slipped.max(in_hand(&sim).distance(held));
        }
        let up = signal(&sim, "true_up")[0];
        println!("{kg} kg, ahead {ahead}: walking 10 s, slipped {slipped:.4} m, up {up:.2}");
        if ahead {
            // The designers' policy falls when it stops with its elbows bent.
            return slipped;
        }
        action[0] = 0.0;
        let drive = config
            .layout
            .health_names
            .iter()
            .position(|n| n == "hand_left_joint drive");
        let before = in_hand(&sim);
        run(&mut sim, &action, 3600);
        let hot = signal(&sim, "true_temperatures_c")[drive.unwrap()];
        println!(
            "  standing 3 minutes: slipped {:.4} m, servo at {hot:.1} C",
            in_hand(&sim).distance(before)
        );
        slipped
    }

    /// Prints what it measures: `cargo test --release holds_a_mug -- --ignored --nocapture`.
    #[test]
    #[ignore = "needs the humanoid's body"]
    fn holds_a_mug_while_it_walks() {
        let Some(config) = humanoid(true) else {
            return;
        };
        // With 0.5 kg and the elbows bent the designers' policy falls.
        let slipped: Vec<f32> = [(0.3, false), (0.5, false), (0.3, true)]
            .into_iter()
            .map(|(kg, ahead)| carry(&config, kg, ahead))
            .collect();
        assert!(slipped.iter().all(|s| *s < 0.05), "{slipped:?}");
    }

    #[test]
    fn a_mug_stands_out_from_the_floor() {
        let view = Quat::from_rotation_x(-0.5);
        let (width, height) = CAMERA_PX;
        let across = |i: u32, n: u32| (2 * i + 1) as f32 / n as f32 - 1.0;
        let mut picture = Vec::new();
        for (row, column) in (0..height).flat_map(|r| (0..width).map(move |c| (r, c))) {
            let (x, y) = (across(column, width), across(row, height));
            let ray = view * Vec3::new(x * DEPTH_SPAN.0, -y * DEPTH_SPAN.1, -1.0);
            let floor = -EYE_M / ray.y;
            // 8 cm wide and 10 cm high, 1.5 m away.
            let front = -1.5 / ray.z;
            let on_mug =
                (ray.x * front).abs() < 0.04 && (0.0..0.1).contains(&(EYE_M + ray.y * front));
            picture.push(if on_mug { front } else { floor });
        }
        // It is wrong about which way is up.
        let tall = tallest(
            &picture,
            Quat::from_rotation_z(0.02) * Quat::from_rotation_x(-0.52),
        );
        let highest = tall.iter().copied().fold(0.0, f32::max) * TALL_M;
        assert!((0.05..0.1).contains(&highest), "{highest}");
        assert!(tall.iter().filter(|t| t.abs() > 0.05).count() <= 4);
        assert_eq!(smaller(&picture).len(), DEPTH_PIXELS);
    }
}
