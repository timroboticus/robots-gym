//! An arm that drives around: on a base with omni wheels, which goes ahead, sideways and turns, all at once.

use std::f32::consts::{FRAC_PI_2, TAU};
use std::path::Path;
use std::sync::Arc;

use bevy::prelude::*;
use engine::prelude::*;
use framework::prelude::*;
use objects::RoomLayout;
use rand::Rng;
use rand_chacha::ChaCha8Rng;
use serde::Deserialize;

use crate::arm::{Arm, RATE_HZ, describe};
use crate::body::{own_body, read_body, with_meshes};
use crate::episode::RobotLayout;
use crate::machine::{JointedKind, Machine, OwnBody, Robot};
use crate::wheeled::{Odometry, forward};

/// Ahead, to the right, and turning to the right.
pub const MOVES: usize = 3;

/// The part of a robot's design that only this kind has.
#[derive(Clone, Debug, Deserialize)]
pub struct Omni {
    fastest_mps: f32,
    fastest_rad_s: f32,
    wheel_rad_s: f32,
    ramp_s: f32,
    pub(crate) arm: Carried,
}

#[derive(Clone, Debug, Deserialize)]
pub(crate) struct Carried {
    pub body: String,
    /// On the first link of the base.
    pub at_m: Vec3,
}

#[derive(Clone)]
pub struct Kiwi {
    pub arm: Arm,
    /// The arm's first link, whose frame the arm works in.
    pub arm_base: String,
    omni: Omni,
    /// For each wheel, how fast it turns (rad/s) at 1 m/s ahead, at 1 m/s to the right and at 1 rad/s to the right.
    turns: Mat3,
    counts_per_rad: f32,
    speed: Vec3,
}

/// Reads a robot whose base is in the folder `extras`, and its arm in one beside it.
pub fn load(
    design: &JointedDesign,
    omni: &Omni,
    bodies: &Path,
    catalog: &PartCatalog,
    extras: &Path,
    body: Option<&str>,
) -> Result<(JointedBuild, Kiwi), String> {
    let mut body = own_body(extras, body)?;
    let mut carried = read_body(&extras.with_file_name(&omni.arm.body))?;
    carried.name = format!("{}_base", omni.arm.body);
    carried.position_m = omni.arm.at_m;

    let wheels = design.joints.iter().take_while(|j| j.by_speed);
    let turns: Vec<Vec3> = wheels
        .map(|j| wheel_turns(&body, &j.name, catalog))
        .collect::<Result<_, _>>()?;
    let [left, back, right] = turns[..] else {
        return Err("the first three joints have to be omni wheels".into());
    };
    let turns = Mat3::from_cols(left, back, right).transpose();
    if turns.determinant().abs() < 1e-3 {
        return Err("with its wheels like this, it can't go everywhere".into());
    }

    let of_arm = design.joints.iter().filter(|j| !j.by_speed).cloned();
    let alone = JointedDesign {
        joints: of_arm.collect(),
        ..design.clone()
    };
    let hand = design.roles.arms.first().and_then(|a| a.hand.clone());
    let arm = describe(
        &alone,
        &carried,
        hand.ok_or("its arm needs a `hand` in its `roles`")?,
    )?;
    let arm_base = carried.name.clone();
    body.children.push(carried);
    let (body, meshes) = with_meshes(body, &bodies.join(&omni.arm.body));
    let build = build_jointed(design, &body, &meshes, catalog).map_err(|r| r.to_string())?;
    let wheel = build.motor(&design.joints[0]).0;
    let counts_per_rad = match catalog.parts[wheel].model {
        Model::Servo { counts_per_rev, .. } => counts_per_rev / TAU,
        _ => return Err("the wheels have to be on servos".into()),
    };
    let kiwi = Kiwi {
        arm,
        arm_base,
        omni: omni.clone(),
        turns,
        counts_per_rad,
        speed: Vec3::ZERO,
    };
    Ok((build, kiwi))
}

/// What a wheel of the base does when the robot moves ahead, to the right and turns right. Its rollers give
/// way along its axle, so only motion across it counts.
fn wheel_turns(body: &Link, joint: &str, catalog: &PartCatalog) -> Result<Vec3, String> {
    let mine = |l: &&Link| l.joint.as_ref().is_some_and(|j| j.name == joint);
    let wheel = body.children.iter().find(mine);
    let wheel = wheel.ok_or_else(|| format!("no wheel `{joint}` is on the base itself"))?;
    let radius = wheel
        .parts
        .iter()
        .find_map(|held| match catalog.parts.get(&held.part)?.model {
            Model::OmniWheel { diameter_m, .. } => Some(diameter_m / 2.0),
            _ => None,
        });
    let radius = radius.ok_or_else(|| format!("`{joint}` has no omni wheel"))?;
    let axis = wheel.joint.as_ref().expect("found by it").axis.normalize();
    let axis = wheel.rotation.normalize() * axis;
    let rolls = axis.cross(Vec3::Y);
    let turning_right = Vec3::NEG_Y.cross(wheel.position_m);
    Ok([Vec3::NEG_Z, Vec3::X, turning_right]
        .map(|motion| motion.dot(rolls) / radius)
        .into())
}

impl Kiwi {
    /// In the frame of the robot.
    pub fn arm_base_m(&self) -> Vec3 {
        self.omni.arm.at_m
    }

    pub fn action_size(&self) -> usize {
        MOVES + self.arm.action_size()
    }

    fn fastest(&self) -> Vec3 {
        let Omni {
            fastest_mps,
            fastest_rad_s,
            ..
        } = self.omni;
        Vec3::new(fastest_mps, fastest_mps, fastest_rad_s)
    }

    /// From -1..1 to speeds and the angles of the arm.
    pub fn command(&self, action: &[f32]) -> PolicyCommand {
        let mut command = PolicyCommand::default();
        let (moves, arm) = action.split_at(MOVES);
        let wanted = Vec3::from_slice(moves).clamp(Vec3::NEG_ONE, Vec3::ONE);
        (wanted * self.fastest()).write_to_slice(&mut command[..MOVES]);
        let angles = self.arm.command(arm);
        command[MOVES..action.len()].copy_from_slice(&angles[..arm.len()]);
        command
    }

    /// The action that keeps it where it is and as it starts.
    pub fn rest_action(&self) -> Vec<f32> {
        [vec![0.0; MOVES], self.arm.rest_action()].concat()
    }

    /// Where it believes it is, from how far its wheels have turned. They slip a little.
    pub fn track(&self, odometry: &mut Odometry, counts: [i64; 3]) {
        let turned = std::array::from_fn(|i| (counts[i] - odometry.counts[i]) as f32);
        odometry.counts = counts;
        let moved = self.turns.inverse() * (Vec3::from_array(turned) / self.counts_per_rad);
        // Along the middle of the turn.
        let ahead = forward(odometry.heading - moved.z / 2.0);
        let right = Vec2::new(-ahead.y, ahead.x);
        odometry.position += ahead * moved.x + right * moved.y;
        odometry.turn(-moved.z);
    }
}

impl Program for Kiwi {
    fn rate_hz(&self) -> f32 {
        RATE_HZ
    }

    fn reset(&mut self) {
        self.speed = Vec3::ZERO;
        self.arm.reset();
    }

    fn tick(&mut self, io: &ProgramIo) -> PolicyCommand {
        let wanted = Vec3::from_slice(&io.operator[..MOVES]);
        let most = self.fastest() / (self.omni.ramp_s * RATE_HZ);
        self.speed += (wanted - self.speed).clamp(-most, most);
        let wheels = self.turns * self.speed;
        // All slower together, so that it keeps its direction.
        let over = wheels.abs().max_element() / self.omni.wheel_rad_s;
        let mut command = PolicyCommand::default();
        (wheels / over.max(1.0)).write_to_slice(&mut command[..MOVES]);
        self.arm
            .follow(&io.operator[MOVES..], &mut command[MOVES..]);
        command
    }
}

const NEAR_M: f32 = 0.8;
const FAR_M: f32 = 3.0;
/// Between tries along the way.
const STEP_M: f32 = 0.05;

/// A place on the floor for a small thing, with a straight way from the start that is free for a robot, and
/// up to a quarter turn for it.
pub fn lies_on_floor(
    room: &RoomLayout,
    radius_m: f32,
    rng: &mut ChaCha8Rng,
) -> Option<(Vec3, f32)> {
    let inside = room.size_m / 2.0 - radius_m;
    let free = |at: Vec2| at.abs().max_element() < inside && room.is_free(at, radius_m);
    (0..200).find_map(|_| {
        let side = Vec2::from_angle(rng.random_range(0.0..TAU));
        let far = rng.random_range(NEAR_M..FAR_M);
        let turned = rng.random_range(0.0..FRAC_PI_2);
        let steps = (far / STEP_M).ceil() as usize;
        let way = (0..=steps).all(|i| free(room.start + side * far * i as f32 / steps as f32));
        let at = room.start + side * far;
        way.then_some((Vec3::new(at.x, 0.0, at.y), turned))
    })
}

/// A robot whose file has `omni` wheels. It carries an arm whose body is in a folder beside its own, and its looks
/// are in the folder of that arm in `bodies`.
pub const KIND: JointedKind = JointedKind {
    claims: |kind| kind.omni.is_some(),
    own_body: |kind, _, extras, bodies| {
        let arm = &kind.omni.as_ref().expect("claimed").arm;
        OwnBody {
            body: extras.join("body.ron"),
            looks: bodies.join(&arm.body),
            carried: Some((extras.with_file_name(&arm.body), arm.at_m)),
        }
    },
    load: |file| {
        let omni = file.kind.omni.as_ref().expect("claimed");
        let extras = file.extras();
        let (build, program) = load(
            file.design,
            omni,
            file.bodies,
            file.catalog,
            &extras,
            file.body,
        )?;
        Ok(Arc::new(Robot { build, program }))
    },
};

impl Machine for Robot<JointedBuild, Kiwi> {
    fn netlist(&self) -> &Netlist {
        &self.build.netlist
    }

    fn report(&self) -> &Report {
        &self.build.report
    }

    fn action_size(&self) -> usize {
        self.program.action_size()
    }

    fn command(&self, action: &[f32]) -> PolicyCommand {
        self.program.command(action)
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
        (1.1, 0.8)
    }

    fn jointed(&self) -> Option<&JointedBuild> {
        Some(&self.build)
    }

    fn rest_action(&self) -> Option<Vec<f32>> {
        Some(self.program.rest_action())
    }

    fn reckon(&self, odometry: &mut Odometry, circuit: &Circuit, layout: &RobotLayout) {
        let counts = |i: usize| {
            let drive = layout.wheel_drives[i];
            circuit.state.encoder_counts.get(&drive).copied()
        };
        if let (Some(a), Some(b), Some(c)) = (counts(0), counts(1), counts(2)) {
            self.program.track(odometry, [a, b, c]);
        }
    }

    fn arm(&self) -> Option<&Arm> {
        Some(&self.program.arm)
    }

    fn arm_base(&self) -> Option<(&str, Vec3)> {
        Some((&self.program.arm_base, self.program.arm_base_m()))
    }
}
