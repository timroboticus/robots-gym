//! Everything specific to robots that walk: their files, actions and the policy that others trained.

use std::collections::{BTreeMap, VecDeque};
use std::f32::consts::PI;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use bevy::prelude::{Commands, Entity, Transform};
use engine::bevy::math::{Mat3, Quat, Vec2, Vec3};
use engine::prelude::*;
use framework::prelude::*;
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::PyDict;
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use serde::Deserialize;

use crate::body::ahead_left_up;
use crate::config::Settings;
use crate::episode::{Doing, EpisodeConfig};
use crate::kneel::Kneeler;
use crate::machine::{JointedKind, Machine, OwnBody, Robot};
use crate::network::{Live, Networks, remember};
use crate::places::{FALL_CLEAR_M, FALL_TRIES, Fall, Place};
use crate::skeleton::Skeleton;
use crate::stance::{Stance, Wish};

mod hands;
mod head;
mod load;
mod networks;
mod pilot;
mod sight;
mod stairs;
#[cfg(test)]
pub(crate) mod tests;
mod whole;

pub use hands::{HandJoint, Hands};
pub use load::load;
pub use sight::smaller;
use whole::Reckoner;
pub use whole::Tick;

pub use crate::contract::humanoid::*;

/// If it isn't up by then, it tries another way.
const GETUP_S: f32 = 5.0;
/// Bowing to the floor it leans far; below this it has fallen.
const KNEEL_FALLEN_UP: f32 = 0.3;
/// Told to stand, it falls back on getting up if it isn't standing by then.
const KNEEL_UP_S: f32 = 6.0;
/// Height of the head's tilt axis over the trunk's origin, and how far ahead of the pan axis it is.
const TILT_UP_M: f32 = 0.412;
const TILT_AHEAD_M: f32 = 0.04;
/// How slowly the heading that the head keeps to follows the trunk's: shorter than this sways.
const STEADY_S: f32 = 0.4;
/// How far ahead the head is aimed for: what it asks holds until the next tick, and the servos take a little too.
const HEAD_AHEAD_S: f32 = 0.04;
/// On a course, for each pixel of its picture, the height of the tallest thing that the camera sees there:
/// a mug is too small for the pixels themselves.
const COURSE_INPUTS: usize = PILOT_FRAMES * (COURSE_ROW + PILOT_PIXELS);
/// A detector may take this long.
const TRACK_S: f32 = 1.0;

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

/// How upright (the trunk's up) and how still it must be before it stands still with the program.
const SETTLED_UP: f32 = 0.97;
const SETTLED_RAD_S: f32 = 0.3;
/// And how long it must have walked: just put down, it is still but not yet on its feet, and falls.
const SETTLED_S: f32 = 0.5;

/// Below this, the trunk leans so far that walking is over.
const FALLEN_UP: f32 = 0.6;

/// Networks that were trained for this robot, next to its file. It does without those it lacks.
#[derive(Clone, Default)]
struct Extras {
    getup: Option<Live>,
    stairs: Option<Live>,
    /// Runs a `ninja` course, with `agility.bin`, trained by `agility.py`: sees and moves as `stairs` does.
    agility: Option<Live>,
    pilot: Option<Live>,
    course: Option<Live>,
    legs: Option<Live>,
    kneel: Option<Live>,
    /// Stepping to a place while standing, with `step.bin`, trained by `step.py`.
    step: Option<Live>,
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
    /// One network moves every joint, the head's and the jaws' too.
    Whole,
}

/// Which network moves the legs while it is up.
#[derive(Clone, Default)]
pub enum Choice {
    /// Walks, and climbs where it sees steps.
    #[default]
    Own,
    Walk,
    /// This one always, with the inputs of `stairs.bin`, and what the actions ask of it at 1.
    Always(Live, [f32; 3]),
    /// This one moves every joint whenever the robot is up: see [`whole_row`]. What the operator says is then where
    /// a thing is and where it should end, not speeds.
    Whole(Live),
}

/// What the program tells about itself while it runs, and hears from outside.
pub struct Shared {
    /// Taken at the next tick.
    pub choose: Mutex<Option<Choice>>,
    /// As a [`Mode`].
    pub mode: AtomicU8,
    /// Bits of where it believes the post is: rad to the right, m and seconds ago.
    pub post: [AtomicU32; 3],
    /// Bits of where it believes the thing and its place are, as a whole-body network's row has them.
    pub goal: [AtomicU32; 6],
    /// Bits of where it believes its trunk is from where it began: by its legs ahead, left and up (m) and turned
    /// left (rad), then by the speeds that it asked of its legs ahead, left and turned left.
    pub reckoned: [AtomicU32; 7],
    /// While there is a list, every decision of a whole-body network is added to it.
    pub ticks: Mutex<Option<Vec<Tick>>>,
}

impl Default for Shared {
    fn default() -> Self {
        Self {
            choose: Mutex::default(),
            mode: AtomicU8::new(0),
            post: [0; 3].map(|_| AtomicU32::new(f32::NAN.to_bits())),
            goal: [0; 6].map(|_| AtomicU32::new(f32::NAN.to_bits())),
            reckoned: [0; 7].map(|_| AtomicU32::new(f32::NAN.to_bits())),
            ticks: Mutex::default(),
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
    network: Live,
    /// Every network of its own that came from a file, and those chosen from files.
    pub networks: Networks,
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
    /// In a `ninja` world `agility.bin`, if there is one.
    choice: Choice,
    /// Its joints may give their peak torque while the operator holds the arms up.
    arms_peak: bool,
    imu: String,
    camera: Option<String>,
    last_action: Vec<f32>,
    /// What the operator said last, or nothing of it while that is a whole-body network's goal.
    told: PolicyCommand,
    /// Of a whole-body network: its last action for every joint, and what it is to bring where, in its own
    /// reckoning, with how that was told.
    whole_last: Vec<f32>,
    /// The angle that it tells each joint, which its actions move. Empty until it takes over.
    whole_told: Vec<f32>,
    goal: Option<([Vec3; 2], [f32; 6])>,
    /// The same as the network's row has it now.
    goal_now: [f32; 6],
    reckoner: Option<Reckoner>,
    mode: Mode,
    since_s: f32,
    /// Since when it has been still, or standing.
    calm_s: Option<f32>,
    /// Times that it tried to get up since it last stood.
    tries: usize,
    frames: VecDeque<Vec<f32>>,
    /// When each picture was taken, and how near everything in it was, then how the head was turned. Last the
    /// middle of the finer picture, if the camera takes that.
    pictures: VecDeque<(f32, Vec<f32>, Vec<f32>)>,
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

    /// With hands, where each part of the action begins: the grippers' widths, whether the arms do as told and
    /// their angles, kneeling, standing still and looking.
    pub fn action_at(&self) -> Option<[(&'static str, usize); 5]> {
        (!self.hands.is_empty()).then(|| {
            [
                ("hands", Self::ACTIONS),
                ("arms", Self::ACTIONS + self.hands.len()),
                ("kneel", self.kneel_at()),
                ("stand", self.kneel_at() + KNEEL_ACTIONS),
                ("look", self.look_at()),
            ]
        })
    }

    /// Of each joint of the arms, left arm first, when it has hands: its drive, the angle that walking holds it
    /// at, and its ends.
    pub fn arm_joints(&self) -> impl Iterator<Item = (&str, f32, (f32, f32))> {
        let joints = self.arm_joints.iter().map(|&j| &self.joints[j]);
        joints.map(|j| (j.drive.as_str(), j.start, j.ends))
    }

    pub fn macs(&self) -> f64 {
        let macs = |network: &Option<Live>| network.as_ref().map_or(0.0, Live::macs);
        let pilot = macs(&self.extras.pilot).max(macs(&self.extras.course));
        let walking = self.network.macs() + macs(&self.extras.legs);
        let getup = macs(&self.extras.getup);
        let stairs = macs(&self.extras.stairs).max(macs(&self.extras.agility));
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
        self.whole_last.fill(0.0);
        self.whole_told.clear();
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

/// What the robot measures of itself.
struct Body {
    gyro: [f32; 3],
    up: [f32; 3],
    /// From the starting angles.
    angles: Vec<f32>,
    speeds: Vec<f32>,
    /// Of the head: to the left, and up.
    head: [f32; 2],
    head_speeds: [f32; 2],
    /// Of each jaw: its angle from where it starts, and its speed.
    jaws: Vec<[f32; 2]>,
}

impl Walker {
    fn measure(&self, io: &ProgramIo) -> Option<Body> {
        let imu = io.imu(&self.imu)?;
        let joints: Vec<_> = self
            .joints
            .iter()
            .map(|j| io.joint(&j.drive))
            .collect::<Option<_>>()?;
        let (mut head, mut head_speeds) = ([0.0; 2], [0.0; 2]);
        for (i, joint) in self.head.iter().enumerate() {
            let reading = io.joint(&joint.drive)?;
            (head[i], head_speeds[i]) = (reading.angle_rad, reading.velocity_rad_s);
        }
        let jaw = |hand: &HandJoint| {
            let reading = io.joint(&hand.drive).unwrap_or_default();
            [reading.angle_rad - hand.start, reading.velocity_rad_s]
        };
        Some(Body {
            head,
            head_speeds,
            jaws: self.hands.iter().map(jaw).collect(),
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

    /// A `ninja` world: `agility.bin` takes over, if there is one.
    pub fn on_ninja_course(&mut self) {
        if let Some(agility) = &self.extras.agility {
            self.choice = Choice::Always(agility.clone(), NINJA_FULL);
        }
    }

    /// Does what it was told from outside, unless it is down: then once it is up.
    fn hear_choice(&mut self, now: f32) {
        if !matches!(self.mode, Mode::Walking | Mode::Climbing | Mode::Whole) {
            return;
        }
        let choose = &self.doing.choose;
        let new = choose.lock().unwrap_or_else(PoisonError::into_inner).take();
        if let Some(choice) = new {
            self.choice = choice;
            self.switch(Mode::Walking, now);
        }
    }

    /// While the operator holds the arms, every joint may give its peak torque: the shoulders' 4 N·m that they
    /// keep up for long nearly all go to holding the arm itself out at table height.
    pub fn with_arms_at_peak(&mut self) {
        self.arms_peak = true;
    }

    #[cfg(test)]
    pub fn arms_at_peak(&mut self, on: bool) {
        self.arms_peak = on;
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
            Mode::Walking if matches!(self.choice, Choice::Always(..)) => {
                self.switch(Mode::Climbing, now)
            }
            Mode::Walking if matches!(self.choice, Choice::Whole(_)) => {
                self.switch(Mode::Whole, now)
            }
            Mode::Whole if body.up[2] < WHOLE_FALLEN_UP => self.switch(Mode::Fallen, now),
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
                    && here_s >= SETTLED_S
                    && body.up[2] > SETTLED_UP
                    && body.gyro.iter().all(|w| w.abs() < SETTLED_RAD_S) =>
            {
                self.switch(Mode::Standing, now)
            }
            Mode::Walking
                if self.step_seen_s == now
                    && self.extras.stairs.is_some()
                    && matches!(self.choice, Choice::Own) =>
            {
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
            Mode::Climbing
                if !matches!(self.choice, Choice::Always(..))
                    && now - self.step_seen_s > STAIRS_OVER_S =>
            {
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
        self.goal = None;
        if let Some(reckoner) = &mut self.reckoner {
            reckoner.begin();
        }
        self.steady_left_rad = 0.0;
        self.arm_setpoint = None;
        for hand in &mut self.hands {
            hand.setpoint = hand.start;
        }
    }

    fn tick(&mut self, io: &ProgramIo) -> PolicyCommand {
        self.hear_choice(io.time_s);
        // With a whole-body network the operator's numbers are its goal, and nothing else is asked.
        let goal = matches!(self.choice, Choice::Whole(_)).then_some(io.operator);
        self.told = if goal.is_some() {
            PolicyCommand::default()
        } else {
            io.operator
        };
        self.head_aim = [self.told[4], self.told[5]].map(|a| a.clamp(-1.0, 1.0));
        if !self.hands.is_empty() {
            let at = self.kneel_at();
            self.kneel_wish
                .copy_from_slice(&self.told[at..at + KNEEL_ACTIONS]);
            let at = at + KNEEL_ACTIONS;
            self.stance_wish
                .copy_from_slice(&self.told[at..at + STANCE_ACTIONS]);
        }
        let mut steady = None;
        if let Some(body) = self.measure(io) {
            self.look(io, &body);
            self.reckon(io, &body);
            self.reckon_by_legs(io.time_s, &body, goal);
            self.hold_gaze();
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
                Mode::Whole => self.whole(io.time_s, &body),
            }
            steady = self.steadied(&body);
        }
        if self.mode == Mode::Whole {
            return self.whole_command();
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
            self.use_hands(&mut command);
        }
        command
    }
}

/// Any robot with joints that no other kind claims. Its body and looks are in the folder of its `body` in `bodies`.
pub const KIND: JointedKind = JointedKind {
    claims: |_| true,
    own_body: |_, name, _, bodies| OwnBody {
        body: bodies.join(name).join("body.ron"),
        looks: bodies.join(name),
        carried: None,
    },
    load: |file| {
        let hands = file.kind.hands.as_ref().filter(|_| file.settings.hands);
        let design = JointedDesign {
            bolted: file.settings.rig.is_some(),
            ..file.design.clone()
        };
        let extras = file.extras();
        let (build, mut program) = load(
            &design,
            file.bodies,
            file.catalog,
            &extras,
            hands,
            file.body,
        )?;
        if file.settings.ninja.is_some() {
            program.on_ninja_course();
        }
        if file.settings.clean {
            program.on_flat_floors();
            program.with_arms_at_peak();
        }
        Ok(Arc::new(Robot { build, program }))
    },
};

impl Machine for Robot<JointedBuild, Walker> {
    fn netlist(&self) -> &Netlist {
        &self.build.netlist
    }

    fn report(&self) -> &Report {
        &self.build.report
    }

    fn action_size(&self) -> usize {
        self.program.action_size()
    }

    fn spawn(
        &self,
        commands: &mut Commands,
        at: Transform,
        posture: Option<&Posture>,
        _computer: &str,
    ) -> Entity {
        let (walker, doing) = self.program.launch();
        let robot = match posture {
            Some(posture) => spawn_posed(commands, &self.build, posture, walker),
            None => spawn_jointed(commands, &self.build, at, walker),
        };
        commands.entity(robot).insert(Doing(doing));
        robot
    }

    fn chase_camera(&self) -> (f32, f32) {
        (1.6, 0.7)
    }

    fn jointed(&self) -> Option<&JointedBuild> {
        Some(&self.build)
    }

    fn macs(&self) -> Option<f64> {
        Some(self.program.macs())
    }

    fn networks(&self) -> Option<&Networks> {
        Some(&self.program.networks)
    }

    fn walks(&self) -> bool {
        true
    }

    fn gets_up(&self) -> bool {
        true
    }

    fn turns_head(&self) -> bool {
        true
    }

    fn action_at(&self) -> Option<[(&'static str, usize); 5]> {
        self.program.action_at()
    }

    fn fall(&self, place: Place, start: Vec2, rng: &mut ChaCha8Rng) -> Option<Fall> {
        // A random posture can put a hand into the robot's legs or below the floor, which MuJoCo then pushes
        // out with hundreds of newtons before it has even fallen.
        let walker = &self.program;
        let hands: Vec<&str> = walker
            .hands
            .iter()
            .flat_map(|h| h.pads.iter().map(|p| p.0.as_str()))
            .collect();
        let mut fall = Fall::random(place, walker, start, rng);
        for _ in 0..FALL_TRIES {
            if hands.is_empty() || !self.build.overlaps(&fall.posture, &hands) {
                break;
            }
            fall = Fall::random(place, walker, start, rng);
        }
        let low = self.build.lowest(&fall.posture);
        if low < FALL_CLEAR_M {
            fall.posture.trunk.translation.y += FALL_CLEAR_M - low;
        }
        Some(fall)
    }

    fn hands(&self) -> &[HandJoint] {
        &self.program.hands
    }

    fn hand_arms(&self) -> &[crate::arm::Arm] {
        &self.program.arms
    }

    fn soles(&self) -> &[(String, Vec3)] {
        &self.program.soles
    }

    fn practice_build(&self) -> Option<&JointedBuild> {
        Some(&self.program.plain)
    }

    fn spawn_for_practice(
        &self,
        commands: &mut Commands,
        _config: &EpisodeConfig,
    ) -> Option<(Entity, Option<Entity>)> {
        let program = self.program.clone();
        let robot = spawn_jointed(commands, &self.program.plain, Transform::IDENTITY, program);
        Some((robot, None))
    }

    #[cfg(feature = "python")]
    fn describe(&self, robot: &Bound<PyDict>, _world: &Settings) -> PyResult<()> {
        robot.set_item("walking", self.program.walking.to_string_lossy())
    }
}

impl Walker {
    /// Numbers in and out of a network that can take the place of `stairs.bin` or `agility.bin`.
    pub fn climber_size(&self) -> (usize, usize) {
        let count = self.joints.len();
        let pictures = STAIRS_PICTURES * (DEPTH_PIXELS + 2);
        (FRAMES * (9 + 3 * count) + pictures, count)
    }

    /// Numbers in and out of a whole-body network: [`whole_inputs`], and every joint with the head's and the jaws'.
    pub fn whole_size(&self) -> (usize, usize) {
        let count = self.joints.len() + self.head.len() + self.hands.len();
        (whole_inputs(count), count)
    }

    /// Of each joint in a whole-body network's order: its drive, the angle that actions count from, and its ends.
    pub fn whole_joints(&self) -> Vec<(String, f32, (f32, f32))> {
        let joints = self.joints.iter().chain(&self.head);
        let joints = joints.map(|j| (j.drive.clone(), j.start, j.ends));
        let hands = self.hands.iter();
        joints
            .chain(hands.map(|h| (h.drive.clone(), h.start, h.ends)))
            .collect()
    }

    pub fn stairs(&self) -> Option<&Live> {
        self.extras.stairs.as_ref()
    }

    pub fn agility(&self) -> Option<&Live> {
        self.extras.agility.as_ref()
    }
}
