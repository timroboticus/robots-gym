//! An arm with a hand, bolted to its place: a policy or person says which angles its joints should
//! have, and the program on its computer turns them there at a speed that the servos can keep.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};

use bevy::prelude::*;
use engine::prelude::*;
use framework::prelude::*;
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::PyDict;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crate::body::{joint_limits, own_body, with_meshes};
use crate::config::Settings;
use crate::episode::{EpisodeConfig, Looking};
use crate::look::{Eye, Seen};
use crate::machine::{JointedKind, Machine, OwnBody, Robot};
use crate::table::Table;

pub const RATE_HZ: f32 = 50.0;

#[derive(Clone)]
struct ArmJoint {
    start: f32,
    ends: (f32, f32),
    speed_rad_s: f32,
}

/// A link between the base and the hand.
#[derive(Clone)]
struct ChainLink {
    /// On the link before it, with the joint at 0.
    pose: Transform,
    /// Place in the design, and axis.
    joint: Option<(usize, Vec3)>,
}

/// Where a hand is and how it is turned, in the frame of the base.
#[derive(Clone, Copy, Debug)]
pub struct Grip {
    pub at_m: Vec3,
    pub points: Vec3,
    /// From one finger to the other. `None` leaves joints alone that only roll the hand.
    pub across: Option<Vec3>,
}

#[derive(Clone)]
pub struct Arm {
    joints: Vec<ArmJoint>,
    chain: Vec<ChainLink>,
    hand: Hand,
    /// The links of each finger, with what is welded to them.
    pub fingers: [Vec<String>; 2],
    setpoint: Vec<f32>,
    /// Of the joints.
    drives: Vec<String>,
    eye: Option<Eye>,
    seen: Arc<Sight>,
    starts: Vec<Vec<f32>>,
}

/// How [`Arm::reach_with`] searches. The default is [`Arm::reach`].
#[derive(Clone, Debug, Default)]
pub struct Reach {
    /// How far to keep the joints from their ends, as long as the hand still gets to the place: a servo at its end
    /// can't be told more to hold up a load.
    pub margin_rad: f32,
    /// Whether the jaw may close against `across` too.
    pub either_way: bool,
    /// More angles to start the search from, after the given ones, for where those don't get there.
    pub starts: Vec<Vec<f32>>,
}

/// What the program on the arm's computer says about the thing on the table.
#[derive(Default)]
pub struct Sight(Mutex<Option<Seen>>);

impl Sight {
    pub fn get(&self) -> Option<Seen> {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn set(&self, seen: Option<Seen>) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = seen;
    }
}

/// Reads an arm whose body is in the folder `extras`, unless it is `body`. Its looks come from `bodies`, if they are
/// there.
pub fn load(
    design: &JointedDesign,
    bodies: &Path,
    catalog: &PartCatalog,
    extras: &Path,
    body: Option<&str>,
) -> Result<(JointedBuild, Arm), String> {
    let (body, meshes) = with_meshes(own_body(extras, body)?, &bodies.join(&design.body));
    let build = build_jointed(design, &body, &meshes, catalog).map_err(|r| r.to_string())?;
    let hand = design.roles.arms.first().and_then(|a| a.hand.clone());
    let mut arm = describe(
        design,
        &body,
        hand.ok_or("an arm needs a `hand` in its `roles`")?,
    )?;
    arm.eye = Eye::new(design, &body, &build.netlist);
    Ok((build, arm))
}

/// `body` starts with the link whose frame the arm works in.
pub fn describe(design: &JointedDesign, body: &Link, hand: Hand) -> Result<Arm, String> {
    let mut limits = BTreeMap::new();
    joint_limits(body, &mut limits);
    if let Some(joint) = design.joints.iter().find(|j| !limits.contains_key(&j.name)) {
        return Err(format!("joint `{}` of an arm needs limits", joint.name));
    }
    let joints = design.joints.iter().map(|j| ArmJoint {
        start: j.start_rad,
        ends: limits[&j.name],
        speed_rad_s: j.max_speed_rad_s.unwrap_or(f32::INFINITY),
    });
    let place = |name: &str| design.joints.iter().position(|j| j.name == name);
    let mut path = Vec::new();
    path_to(body, &hand.link, &mut path);
    let chain = path.iter().enumerate().map(|(i, link)| ChainLink {
        // The base is the frame of everything else.
        pose: if i == 0 {
            Transform::IDENTITY
        } else {
            Transform::from_translation(link.position_m).with_rotation(link.rotation.normalize())
        },
        joint: link
            .joint
            .as_ref()
            .and_then(|j| Some((place(&j.name)?, j.axis.normalize()))),
    });
    let fingers = hand.fingers.clone().map(|name| {
        let mut path = Vec::new();
        path_to(body, &name, &mut path);
        let mut names = Vec::new();
        welded(path.last().expect("validated"), &mut names);
        names
    });
    Ok(Arm {
        setpoint: design.joints.iter().map(|j| j.start_rad).collect(),
        joints: joints.collect(),
        chain: chain.collect(),
        hand,
        fingers,
        drives: design
            .joints
            .iter()
            .map(|j| JointedBuild::drive(&j.name))
            .collect(),
        eye: None,
        seen: Arc::default(),
        starts: Vec::new(),
    })
}

fn path_to<'a>(link: &'a Link, name: &str, path: &mut Vec<&'a Link>) -> bool {
    path.push(link);
    if link.name == name || link.children.iter().any(|c| path_to(c, name, path)) {
        return true;
    }
    path.pop();
    false
}

fn welded(link: &Link, names: &mut Vec<String>) {
    names.push(link.name.clone());
    for child in link.children.iter().filter(|c| c.joint.is_none()) {
        welded(child, names);
    }
}

impl Arm {
    /// One that shares nothing with others.
    pub fn launch(&self) -> (Self, Arc<Sight>) {
        let seen = Arc::<Sight>::default();
        let own = Self {
            seen: seen.clone(),
            ..self.clone()
        };
        (own, seen)
    }

    pub fn hand(&self) -> &Hand {
        &self.hand
    }

    /// Arms held out, to start a search for a way of reaching from, as the robot knows them.
    pub fn starts(&self) -> &[Vec<f32>] {
        &self.starts
    }

    pub fn with_starts(self, starts: Vec<Vec<f32>>) -> Self {
        Self { starts, ..self }
    }

    /// One tick closer to the `wanted` angles, no faster than the servos can.
    pub fn follow(&mut self, wanted: &[f32], command: &mut [f32]) {
        for (i, (setpoint, joint)) in self.setpoint.iter_mut().zip(&self.joints).enumerate() {
            let most = joint.speed_rad_s / RATE_HZ;
            let (low, high) = joint.ends;
            *setpoint += (wanted[i].clamp(low, high) - *setpoint).clamp(-most, most);
            command[i] = *setpoint;
        }
    }

    pub fn action_size(&self) -> usize {
        self.joints.len()
    }

    /// Lowest and highest angle of every joint.
    pub fn limits_rad(&self) -> Vec<(f32, f32)> {
        self.joints.iter().map(|j| j.ends).collect()
    }

    /// From -1..1 to the angles that the joints should have.
    pub fn command(&self, action: &[f32]) -> PolicyCommand {
        let mut command = PolicyCommand::default();
        for ((out, joint), action) in command.iter_mut().zip(&self.joints).zip(action) {
            let (low, high) = joint.ends;
            *out = low + (high - low) * (action.clamp(-1.0, 1.0) + 1.0) / 2.0;
        }
        command
    }

    pub fn action(&self, angles_rad: &[f32]) -> Vec<f32> {
        let joints = self.joints.iter().zip(angles_rad);
        joints
            .map(|(j, angle)| {
                let (low, high) = j.ends;
                ((angle - low) / (high - low) * 2.0 - 1.0).clamp(-1.0, 1.0)
            })
            .collect()
    }

    pub fn keep_to_limits(&self, angles_rad: &mut [f32]) {
        for (angle, joint) in angles_rad.iter_mut().zip(&self.joints) {
            *angle = angle.clamp(joint.ends.0, joint.ends.1);
        }
    }

    /// The action that keeps it as it starts.
    pub fn rest_action(&self) -> Vec<f32> {
        self.action(&self.joints.iter().map(|j| j.start).collect::<Vec<_>>())
    }

    /// Where its hand starts.
    pub fn rest_m(&self) -> Vec3 {
        let start: Vec<f32> = self.joints.iter().map(|j| j.start).collect();
        self.grip(&start).at_m
    }

    pub fn grip(&self, angles_rad: &[f32]) -> Grip {
        let (hand, _) = self.trace(angles_rad);
        Grip {
            at_m: hand.transform_point(self.hand.at_m),
            points: hand.rotation * self.hand.points.normalize(),
            across: Some(hand.rotation * self.hand.across.normalize()),
        }
    }

    /// The hand's link, and where every joint before it is and its axis.
    fn trace(&self, angles_rad: &[f32]) -> (Transform, Vec<(usize, Vec3, Vec3)>) {
        let mut at = Transform::IDENTITY;
        let mut axes = Vec::new();
        for link in &self.chain {
            at = at * link.pose;
            if let Some((joint, axis)) = link.joint {
                axes.push((joint, at.translation, at.rotation * axis));
                at.rotate_local(Quat::from_axis_angle(axis, angles_rad[joint]));
            }
        }
        (at, axes)
    }

    /// Angles that bring the hand to `goal`, starting the search from `angles_rad`. Where it can't have
    /// both, its place counts and its direction comes as close as it can.
    pub fn reach(&self, angles_rad: &[f32], goal: Grip) -> Vec<f32> {
        let ends: Vec<_> = self.joints.iter().map(|j| j.ends).collect();
        self.search(angles_rad, goal, &ends, false, false)
    }

    /// As [`Arm::reach`], with the settings of `how`, and how far from the place the hand stays.
    pub fn reach_with(&self, angles_rad: &[f32], goal: Grip, how: &Reach) -> (Vec<f32>, f32) {
        const THERE_M: f32 = 1e-3;
        const NEAR_M: f32 = 0.01;
        let ends: Vec<_> = self.joints.iter().map(|j| j.ends).collect();
        let m = how.margin_rad;
        let inside: Vec<_> = ends
            .iter()
            .map(|&(low, high)| {
                let middle = (low + high) / 2.0;
                ((low + m).min(middle), (high - m).max(middle))
            })
            .collect();
        let judge = |angles: &[f32]| {
            let now = self.grip(angles);
            let off = now.at_m.distance(goal.at_m);
            let mut miss = 1.0 - now.points.dot(goal.points.normalize());
            if let (Some(wanted), Some(is)) = (goal.across, now.across) {
                let along = is.dot(wanted.normalize());
                miss += 1.0 - if how.either_way { along.abs() } else { along };
            }
            if off.is_finite() {
                (off, miss)
            } else {
                (f32::INFINITY, f32::INFINITY)
            }
        };
        let tier = |off: f32| {
            if off < THERE_M {
                0
            } else if off < NEAR_M {
                1
            } else {
                2
            }
        };
        let mut best: Option<(Vec<f32>, f32, f32)> = None;
        let mut offer = |angles: Vec<f32>| {
            let (off, miss) = judge(&angles);
            let better = best.as_ref().is_none_or(|&(_, best_off, best_miss)| {
                match tier(off).cmp(&tier(best_off)) {
                    std::cmp::Ordering::Less => true,
                    std::cmp::Ordering::Greater => false,
                    std::cmp::Ordering::Equal if off < THERE_M => miss < best_miss,
                    std::cmp::Ordering::Equal => off < best_off,
                }
            });
            if better {
                best = Some((angles, off, miss));
            }
            off < THERE_M
        };
        let ew = how.either_way;
        let mut starts: Vec<&[f32]> = vec![angles_rad];
        starts.extend(how.starts.iter().map(Vec::as_slice));
        let finite = |mut angles: Vec<f32>, start: &[f32]| {
            if angles.iter().any(|a| !a.is_finite()) {
                angles = start.to_vec();
                self.keep_to_limits(&mut angles);
            }
            angles
        };
        let mut there = false;
        for &start in &starts {
            let mut angles = self.search(start, goal, &ends, ew, false);
            if m > 0.0 {
                let mut inner = start.to_vec();
                for (angle, (low, high)) in inner.iter_mut().zip(&inside) {
                    *angle = angle.clamp(*low, *high);
                }
                let inner = self.search(&inner, goal, &inside, ew, false);
                if judge(&inner).0 <= judge(&angles).0.max(THERE_M) {
                    angles = inner;
                }
            }
            if offer(finite(angles, start)) {
                there = true;
                break;
            }
        }
        // Where pointing the hand led every search astray, the place alone first, then the direction from there.
        // Only with more starts, so that the default stays `reach`.
        if !there && !how.starts.is_empty() {
            for &start in &starts {
                let placed = finite(self.search(start, goal, &ends, ew, true), start);
                let pointed = finite(self.search(&placed, goal, &ends, ew, false), &placed);
                offer(placed);
                if offer(pointed) {
                    break;
                }
            }
        }
        let (angles, off, _) = best.expect("at least the given angles");
        (angles, off)
    }

    /// The search of [`Arm::reach`] within `ends`, with `either_way` for the jaw, and with `place_only` not turning
    /// the hand.
    fn search(
        &self,
        angles_rad: &[f32],
        goal: Grip,
        ends: &[(f32, f32)],
        either_way: bool,
        place_only: bool,
    ) -> Vec<f32> {
        const DAMPING: f32 = 1e-4;
        let mut angles = angles_rad.to_vec();
        // Where direction and joint ends pull against each other, the last ones settle the place.
        for left in (0..200).rev() {
            let now = self.grip(&angles);
            let (_, axes) = self.trace(&angles);
            let off = (goal.at_m - now.at_m).clamp_length_max(0.05);
            let mut turn = now.points.cross(goal.points.normalize());
            if let (Some(wanted), Some(is)) = (goal.across, now.across) {
                let wanted = if either_way && is.dot(wanted) < 0.0 {
                    -wanted
                } else {
                    wanted
                };
                turn += is.cross(wanted.normalize());
            }
            turn = if left < 40 || place_only {
                Vec3::ZERO
            } else {
                turn.clamp_length_max(0.3)
            };
            if off.length() < 1e-5 && turn.length() < 1e-4 {
                break;
            }
            let only_rolls = |axis: Vec3, lever: Vec3| {
                axis.dot(now.points).abs() > 0.95 && axis.cross(lever).length() < 0.03
            };
            let mut columns: Vec<(usize, Vec3, Vec3)> = axes
                .into_iter()
                .map(|(joint, at, axis)| (joint, now.at_m - at, axis))
                .filter(|&(_, lever, axis)| goal.across.is_some() || !only_rolls(axis, lever))
                .map(|(joint, lever, axis)| (joint, axis.cross(lever), axis))
                .collect();
            // Joints that would have to pass their ends don't take part, so that the others make up for
            // them.
            let step = loop {
                let step = prioritised(&columns, off, turn, DAMPING);
                let stuck = columns.iter().zip(&step).position(|((joint, ..), by)| {
                    let (low, high) = ends[*joint];
                    let angle = angles[*joint];
                    (angle <= low && *by < -1e-7) || (angle >= high && *by > 1e-7)
                });
                match stuck {
                    Some(i) => columns.remove(i),
                    None => break step,
                };
            };
            // Shortened as a whole, or the joints would no longer make up for each other.
            let most = step.iter().fold(0.2f32, |most, by| most.max(by.abs()));
            for ((joint, ..), by) in columns.iter().zip(step) {
                angles[*joint] += by * 0.2 / most;
            }
            for (angle, (low, high)) in angles.iter_mut().zip(ends) {
                *angle = angle.clamp(*low, *high);
            }
        }
        angles
    }
}

/// Small turns of the joints that move the hand by `off`, and turn it by `turn` as far as that doesn't
/// move it. A column is a joint with what one radian of it does to the hand's place and direction.
fn prioritised(columns: &[(usize, Vec3, Vec3)], off: Vec3, turn: Vec3, damping: f32) -> Vec<f32> {
    let places: Vec<Vec3> = columns.iter().map(|c| c.1).collect();
    let turns: Vec<Vec3> = columns.iter().map(|c| c.2).collect();
    let solve = |rows: &[Vec3], error: Vec3, damping: f32| -> Vec<f32> {
        let mut square = Mat3::from_diagonal(Vec3::splat(damping));
        for row in rows {
            square += Mat3::from_cols(*row * row.x, *row * row.y, *row * row.z);
        }
        let error = square.inverse() * error;
        rows.iter().map(|row| row.dot(error)).collect()
    };
    let first = solve(&places, off, damping * 0.01);
    // What each joint can still turn once the others have undone how it moves the hand.
    let free: Vec<Vec<f32>> = (0..columns.len())
        .map(|i| {
            let mut free: Vec<f32> = solve(&places, places[i], damping * 0.01)
                .iter()
                .map(|x| -x)
                .collect();
            free[i] += 1.0;
            free
        })
        .collect();
    let left: Vec<Vec3> = free
        .iter()
        .map(|row| turns.iter().zip(row).map(|(t, x)| *t * *x).sum())
        .collect();
    let already: Vec3 = turns.iter().zip(&first).map(|(t, x)| *t * *x).sum();
    let second = solve(&left, turn - already, damping * 10.0);
    first.iter().zip(second).map(|(a, b)| a + b).collect()
}

impl Program for Arm {
    fn rate_hz(&self) -> f32 {
        RATE_HZ
    }

    fn reset(&mut self) {
        self.setpoint = self.joints.iter().map(|j| j.start).collect();
        self.seen.set(None);
        if let Some(eye) = &mut self.eye {
            eye.reset();
        }
    }

    fn tick(&mut self, io: &ProgramIo) -> PolicyCommand {
        let mut command = PolicyCommand::default();
        self.follow(&io.operator, &mut command);
        let angles = self.drives.iter().map(|d| Some(io.joint(d)?.angle_rad));
        if let (Some(eye), Some(angles)) = (&mut self.eye, angles.collect()) {
            let picture = io.depth(&eye.camera);
            if let Some(seen) = eye.look(io.time_s, angles, picture) {
                self.seen.set(Some(seen));
            }
        }
        command
    }
}

/// A robot whose design is `bolted` to its place.
pub const KIND: JointedKind = JointedKind {
    claims: |kind| kind.bolted,
    own_body: |_, name, extras, bodies| OwnBody::beside(name, extras, bodies),
    load: |file| {
        let extras = file.extras();
        let (build, program) = load(file.design, file.bodies, file.catalog, &extras, file.body)?;
        Ok(Arc::new(Robot { build, program }))
    },
};

impl Machine for Robot<JointedBuild, Arm> {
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
        let (arm, sight) = self.program.launch();
        let robot = spawn_jointed(commands, &self.build, at, arm);
        commands.entity(robot).insert(Looking(sight));
        robot
    }

    fn chase_camera(&self) -> (f32, f32) {
        (0.75, 0.55)
    }

    fn jointed(&self) -> Option<&JointedBuild> {
        Some(&self.build)
    }

    fn rest_action(&self) -> Option<Vec<f32>> {
        Some(self.program.rest_action())
    }

    fn arm(&self) -> Option<&Arm> {
        Some(&self.program)
    }

    fn at_table(&self) -> bool {
        true
    }

    fn practice_build(&self) -> Option<&JointedBuild> {
        Some(&self.build)
    }

    fn spawn_for_practice(
        &self,
        commands: &mut Commands,
        config: &EpisodeConfig,
    ) -> Option<(Entity, Option<Entity>)> {
        let mut rng = ChaCha8Rng::seed_from_u64(0);
        let rest_m = self.program.rest_m();
        let table = Table::sample(&config.world, config.thing.as_ref(), rest_m, &mut rng);
        let wood = config.arena.obstacle_material.as_ref();
        let thing = table.spawn(commands, wood.expect("set in SimConfig"));
        let computer = &config.layout.computer_name;
        Some((self.spawn(commands, table.base, None, computer), thing))
    }

    #[cfg(feature = "python")]
    fn describe(&self, robot: &Bound<PyDict>, world: &Settings) -> PyResult<()> {
        let hand = self.program.hand();
        let row = PyDict::new(robot.py());
        row.set_item("link", &hand.link)?;
        row.set_item("at_m", hand.at_m.to_array())?;
        row.set_item("points", hand.points.to_array())?;
        row.set_item("across", hand.across.to_array())?;
        row.set_item("fingers", hand.fingers.to_vec())?;
        robot.set_item("hand", row)?;
        robot.set_item("reach_m", world.reach_m)
    }
}
