//! What every kind of robot does for an episode, whatever it is: [`Machine`], and the list of kinds that can load a
//! robot's file.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use bevy::prelude::*;
use engine::prelude::*;
use framework::prelude::*;
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::PyDict;
use rand_chacha::ChaCha8Rng;
use serde::Deserialize;

use crate::arm::Arm;
use crate::config::Settings;
use crate::duck::Gait;
use crate::episode::{EpisodeConfig, RobotLayout};
use crate::kiwi::Omni;
use crate::network::Networks;
use crate::places::{Fall, Place};
use crate::walker::{HandJoint, Hands};
use crate::wheeled::Odometry;
use crate::{arm, duck, kiwi, walker};

/// A robot as built, and the program that moves it.
#[derive(Clone)]
pub struct Robot<B, P> {
    pub build: B,
    pub program: P,
}

/// A kind of robot: how it is spawned and told what to do, and what it can do, which the settings, signals and the
/// viewer ask of it. Methods with a default are what a kind without that ability does.
pub trait Machine: Send + Sync {
    fn netlist(&self) -> &Netlist;

    /// Warnings from the wiring and mechanical checks.
    fn report(&self) -> &Report;

    /// Numbers in one action.
    fn action_size(&self) -> usize;

    /// Number *i* of the command is number *i* of the action, unless the kind says otherwise.
    fn command(&self, action: &[f32]) -> PolicyCommand {
        let mut command = PolicyCommand::default();
        command[..action.len()].copy_from_slice(action);
        command
    }

    /// On its feet or wheels, unless there is a `posture` for a robot that falls.
    fn spawn(
        &self,
        commands: &mut Commands,
        at: Transform,
        posture: Option<&Posture>,
        computer: &str,
    ) -> Entity;

    /// How far behind and above it the viewer's camera follows it (m).
    fn chase_camera(&self) -> (f32, f32);

    /// A robot with joints.
    fn jointed(&self) -> Option<&JointedBuild> {
        None
    }

    /// Of its program, if it runs networks of ours; otherwise `WorldConfig.macs`.
    fn macs(&self) -> Option<f64> {
        None
    }

    /// The networks of its program that came from files.
    fn networks(&self) -> Option<&Networks> {
        None
    }

    /// What a robot with an arm does until it gets its first action, which keeps it as it starts.
    fn rest_action(&self) -> Option<Vec<f32>> {
        None
    }

    /// Of a robot that drives on two wheels.
    fn wheel_base(&self) -> Option<&WheelBase> {
        None
    }

    /// Keeps count of where it went, after every update.
    fn reckon(&self, _odometry: &mut Odometry, _circuit: &Circuit, _layout: &RobotLayout) {}

    fn arm(&self) -> Option<&Arm> {
        None
    }

    /// Of an arm that it carries: the link whose frame the arm works in, and where that is on the robot.
    fn arm_base(&self) -> Option<(&str, Vec3)> {
        None
    }

    /// Bolted to a table.
    fn at_table(&self) -> bool {
        false
    }

    /// Its first three actions walk: ahead, turning right and to the right.
    fn walks(&self) -> bool {
        false
    }

    /// Falls, gets up again and finds its way on a course: what `course` and `fallen` need. Its program tells
    /// which of these it is doing.
    fn gets_up(&self) -> bool {
        false
    }

    /// Turns its head, whose camera looks where it is turned.
    fn turns_head(&self) -> bool {
        false
    }

    /// How it lies at the start, for `fallen`.
    fn fall(&self, _place: Place, _start: Vec2, _rng: &mut ChaCha8Rng) -> Option<Fall> {
        None
    }

    /// With hands, where each part of its action begins, by name.
    fn action_at(&self) -> Option<[(&'static str, usize); 5]> {
        None
    }

    /// Grippers of a robot with `hands=True`.
    fn hands(&self) -> &[HandJoint] {
        &[]
    }

    /// The arms that end in its [`Machine::hands`], left first.
    fn hand_arms(&self) -> &[Arm] {
        &[]
    }

    /// The middle of each sole, left then right, on the link that holds it.
    fn soles(&self) -> &[(String, Vec3)] {
        &[]
    }

    /// The robot that practice elsewhere gets, if it can.
    fn practice_build(&self) -> Option<&JointedBuild> {
        None
    }

    /// For [`crate::episode::export`]: the robot as practice wants it, and what lies on its table.
    fn spawn_for_practice(
        &self,
        _commands: &mut Commands,
        _config: &EpisodeConfig,
    ) -> Option<(Entity, Option<Entity>)> {
        None
    }

    #[cfg(feature = "python")]
    /// What practice elsewhere needs to know of this kind, added to `robot`.
    fn describe(&self, _robot: &Bound<PyDict>, _world: &Settings) -> PyResult<()> {
        Ok(())
    }
}

impl dyn Machine + '_ {
    /// An arm on a robot that moves about, not bolted to a table.
    pub fn carries_arm(&self) -> bool {
        self.arm().is_some() && !self.at_table()
    }
}

/// What a robot's file says of its kind. Only designs for a body from elsewhere name one.
#[derive(Deserialize)]
pub(crate) struct Kind {
    pub body: Option<String>,
    #[serde(default)]
    pub omni: Option<Omni>,
    #[serde(default)]
    pub gait: Option<Gait>,
    #[serde(default)]
    pub hands: Option<Hands>,
    #[serde(default)]
    pub bolted: bool,
}

impl Kind {
    pub fn of(design: &str) -> Result<Self, String> {
        let options = ron::Options::default()
            .with_default_extension(ron::extensions::Extensions::IMPLICIT_SOME);
        options.from_str(design).map_err(|e| e.to_string())
    }
}

/// A robot's file with joints, and where everything that it needs is.
pub struct Loading<'a> {
    pub file: &'a Path,
    pub kind: &'a Kind,
    pub design: &'a JointedDesign,
    pub settings: &'a Settings,
    pub bodies: &'a Path,
    pub catalog: &'a PartCatalog,
    /// Replaces the text of the robot's own body.
    pub body: Option<&'a str>,
}

impl Loading<'_> {
    /// The folder beside the file, with the same name, which may hold networks and bodies.
    pub fn extras(&self) -> PathBuf {
        self.file.with_extension("")
    }
}

/// Where the body of a robot with joints is: its file, the folder with its looks, and a body that it carries on its
/// first link, as the folder of that and its place.
pub struct OwnBody {
    pub body: PathBuf,
    pub looks: PathBuf,
    pub carried: Option<(PathBuf, Vec3)>,
}

impl OwnBody {
    /// Its body in the folder beside its file, its looks in that of `name` in `bodies`.
    pub fn beside(name: &str, extras: &Path, bodies: &Path) -> Self {
        Self {
            body: extras.join("body.ron"),
            looks: bodies.join(name),
            carried: None,
        }
    }
}

/// A kind of robot with joints, as its file tells it.
pub struct JointedKind {
    /// Whether a file is of this kind.
    pub claims: fn(&Kind) -> bool,
    /// Where its body is: `name` is the file's `body`, `extras` the folder beside the file.
    pub own_body: fn(kind: &Kind, name: &str, extras: &Path, bodies: &Path) -> OwnBody,
    pub load: fn(&Loading) -> Result<Arc<dyn Machine>, String>,
}

/// The kinds of robot with joints. The first that claims a file is its kind; the last claims any.
pub const JOINTED: [JointedKind; 4] = [kiwi::KIND, duck::KIND, arm::KIND, walker::KIND];

impl Kind {
    /// Of a robot with joints; `None` for one on wheels, whose file names no body.
    pub fn jointed(&self) -> Option<&'static JointedKind> {
        self.body.as_ref()?;
        JOINTED.iter().find(|kind| (kind.claims)(self))
    }
}
