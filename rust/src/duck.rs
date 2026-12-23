//! A small robot with two legs that walks with a network of ours and nothing else.

use std::collections::{BTreeMap, VecDeque};
use std::f32::consts::TAU;
use std::path::Path;
use std::sync::Arc;

use bevy::prelude::{Commands, Entity, Transform};
use engine::prelude::*;
use framework::prelude::*;
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::PyDict;
use serde::Deserialize;

use crate::body::{ahead_left_up, joint_limits, own_body, with_meshes};
use crate::config::Settings;
use crate::episode::EpisodeConfig;
use crate::machine::{JointedKind, Machine, OwnBody, Robot};
use crate::network::{Live, Networks, remember};

pub use crate::contract::duck::*;

/// Below this, it leans so far that walking is over.
const FALLEN_UP: f32 = 0.5;

/// The part of a robot's design that only this kind has.
#[derive(Clone, Debug, Deserialize)]
pub struct Gait {
    pub fastest_mps: f32,
    pub fastest_aside_mps: f32,
    pub fastest_rad_s: f32,
    /// Of a step with both feet.
    pub rhythm_hz: f32,
    /// How many joints the network moves. They come first in the design.
    pub legs: usize,
    /// Joints of the legs without whose servo it still walks. Without any other, it stands still.
    #[serde(default)]
    pub walks_without: Vec<String>,
}

#[derive(Clone)]
struct Leg {
    drive: String,
    start: f32,
    ends: (f32, f32),
    needed: bool,
}

#[derive(Clone)]
pub struct Duck {
    pub gait: Gait,
    network: Option<Live>,
    pub networks: Networks,
    legs: Vec<Leg>,
    /// Angles of all joints when it stands.
    stand: PolicyCommand,
    imu: String,
    /// Under the left and the right foot.
    switches: [String; 2],
    frames: VecDeque<Vec<f32>>,
    last: Vec<f32>,
    /// From 0 to 1 while it steps.
    phase: Option<f32>,
    /// The robot without looks, so that it collides as plain boxes.
    pub plain: Arc<JointedBuild>,
}

/// Reads a robot whose body is in the folder `extras`, beside its network `walk.bin`. Without that, it only stands.
pub fn load(
    design: &JointedDesign,
    gait: &Gait,
    bodies: &Path,
    catalog: &PartCatalog,
    extras: &Path,
    body: Option<&str>,
) -> Result<(JointedBuild, Duck), String> {
    let (body, meshes) = with_meshes(own_body(extras, body)?, &bodies.join(&design.body));
    let build = build_jointed(design, &body, &meshes, catalog).map_err(|r| r.to_string())?;
    let plain = build_plain(design, &body, catalog);
    let plain = Arc::new(plain.map_err(|r| r.to_string())?);

    let mut limits = BTreeMap::new();
    joint_limits(&body, &mut limits);
    let legs = design.joints.iter().take(gait.legs).map(|j| {
        let ends = limits.get(&j.name).copied();
        Ok(Leg {
            drive: JointedBuild::drive(&j.name),
            start: j.start_rad,
            ends: ends.ok_or_else(|| format!("joint `{}` needs limits", j.name))?,
            needed: !gait.walks_without.contains(&j.name),
        })
    });
    let legs: Vec<Leg> = legs.collect::<Result<_, String>>()?;
    let known = |name: &&String| legs.iter().any(|l| l.drive == JointedBuild::drive(name));
    if let Some(name) = gait.walks_without.iter().find(|n| !known(n)) {
        return Err(format!("`walks_without`: the legs have no joint `{name}`"));
    }
    let mut stand = PolicyCommand::default();
    for (angle, joint) in stand.iter_mut().zip(&design.joints) {
        *angle = joint.start_rad;
    }
    let named = |want: fn(&Model) -> bool| {
        let parts = build.netlist.parts.iter();
        let found = parts.filter(move |(_, s)| want(&s.model));
        found.map(|(name, _)| name.clone())
    };
    let imu = named(|m| matches!(m, Model::Imu { .. })).next();
    let switches: Vec<String> = named(|m| matches!(m, Model::Switch { .. })).collect();
    let file = extras.join("walk.bin");
    let networks = Networks::default();
    let network = if file.exists() {
        let network = Live::read(&file, FRAMES * (13 + 3 * legs.len()), legs.len());
        let network = network.map_err(|e| format!("{}: {e}", file.display()))?;
        networks.add(&network);
        Some(network)
    } else {
        None
    };
    let duck = Duck {
        gait: gait.clone(),
        network,
        networks,
        last: vec![0.0; legs.len()],
        legs,
        stand,
        imu: imu.ok_or("a robot that walks needs an IMU")?,
        switches: switches
            .try_into()
            .map_err(|_| "a robot with a `gait` needs a switch under each of its two feet")?,
        frames: VecDeque::new(),
        phase: None,
        plain,
    };
    Ok((build, duck))
}

impl Duck {
    /// Ahead, turning right, and to the right.
    pub const ACTIONS: usize = 3;

    pub fn macs(&self) -> f64 {
        self.network.as_ref().map_or(0.0, Live::macs)
    }

    fn forget(&mut self) {
        self.frames.clear();
        self.last.fill(0.0);
        self.phase = None;
    }

    /// Everything it measures, or `None` without something that it needs. Another joint that tells nothing is
    /// taken to be where it should be, and the switch of a foot to follow the rhythm.
    fn senses(&self, io: &ProgramIo, wish: [f32; 3]) -> Option<Vec<f32>> {
        let imu = io.imu(&self.imu)?;
        let joints = self.legs.iter().zip(&self.last).map(|(leg, action)| {
            let joint = io.joint(&leg.drive);
            match joint {
                Some(j) => Some((j.angle_rad - leg.start, j.velocity_rad_s)),
                None => (!leg.needed).then_some((ACTION_RAD * action, 0.0)),
            }
        });
        let joints: Vec<_> = joints.collect::<Option<_>>()?;
        let (angles, speeds): (Vec<f32>, Vec<f32>) = joints.into_iter().unzip();
        let rhythm = self.phase.map_or([0.0; 2], |phase| {
            let (sin, cos) = (TAU * phase).sin_cos();
            [sin, cos]
        });
        let mut switches = [0.0; 2];
        for ((pressed, switch), lifts) in switches
            .iter_mut()
            .zip(&self.switches)
            .zip([rhythm[0], -rhythm[0]])
        {
            *pressed = f32::from(io.switch(switch).unwrap_or(lifts <= 0.0));
        }
        Some(row(
            wish,
            ahead_left_up(imu.gyro_rad_s),
            ahead_left_up(imu.up?),
            &angles,
            &speeds,
            &self.last,
            switches,
            rhythm,
        ))
    }
}

impl Program for Duck {
    fn rate_hz(&self) -> f32 {
        RATE_HZ
    }

    fn reset(&mut self) {
        self.forget();
    }

    fn tick(&mut self, io: &ProgramIo) -> PolicyCommand {
        let asked: [f32; 3] = std::array::from_fn(|i| io.operator[i].clamp(-1.0, 1.0));
        self.phase = asked.iter().any(|a| a.abs() > STILL).then(|| {
            let next = |phase: f32| (phase + self.gait.rhythm_hz / RATE_HZ).fract();
            self.phase.map_or(0.0, next)
        });
        let [ahead, right_turn, right] = asked;
        let wish = [
            ahead * self.gait.fastest_mps,
            -right * self.gait.fastest_aside_mps,
            -right_turn * self.gait.fastest_rad_s,
        ];
        let row = self.senses(io, wish).filter(|row| row[8] > FALLEN_UP);
        let mut command = self.stand;
        let (Some(row), Some(network)) = (row, &self.network) else {
            self.forget();
            return command;
        };
        let seen = remember(&mut self.frames, row, FRAMES);
        self.last = network.run(seen);
        for ((out, action), leg) in command.iter_mut().zip(&mut self.last).zip(&self.legs) {
            *action = action.clamp(-MOST, MOST);
            *out = (leg.start + ACTION_RAD * *action).clamp(leg.ends.0, leg.ends.1);
        }
        command
    }
}

/// A robot whose file has a `gait`.
pub const KIND: JointedKind = JointedKind {
    claims: |kind| kind.gait.is_some(),
    own_body: |_, name, extras, bodies| OwnBody::beside(name, extras, bodies),
    load: |file| {
        let gait = file.kind.gait.as_ref().expect("claimed");
        let extras = file.extras();
        let (build, program) = load(
            file.design,
            gait,
            file.bodies,
            file.catalog,
            &extras,
            file.body,
        )?;
        Ok(Arc::new(Robot { build, program }))
    },
};

impl Machine for Robot<JointedBuild, Duck> {
    fn netlist(&self) -> &Netlist {
        &self.build.netlist
    }

    fn report(&self) -> &Report {
        &self.build.report
    }

    fn action_size(&self) -> usize {
        Duck::ACTIONS
    }

    fn spawn(
        &self,
        commands: &mut Commands,
        at: Transform,
        _posture: Option<&Posture>,
        _computer: &str,
    ) -> Entity {
        spawn_jointed(commands, &self.build, at, self.program.clone())
    }

    fn chase_camera(&self) -> (f32, f32) {
        (0.8, 0.4)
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
        let gait = &self.program.gait;
        let row = PyDict::new(robot.py());
        for (key, value) in [
            ("fastest_mps", gait.fastest_mps),
            ("fastest_aside_mps", gait.fastest_aside_mps),
            ("fastest_rad_s", gait.fastest_rad_s),
            ("rhythm_hz", gait.rhythm_hz),
        ] {
            row.set_item(key, value.to_string().parse::<f64>()?)?;
        }
        row.set_item("legs", gait.legs)?;
        robot.set_item("gait", row)
    }
}
