//! What one step returns, as named columns of one row per environment.

use bevy::prelude::*;
use engine::health::Item;
use engine::prelude::*;
#[cfg(feature = "python")]
use numpy::IntoPyArray;
#[cfg(feature = "python")]
use numpy::ndarray::{Array2, Array4, s};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::PyDict;

use std::sync::atomic::Ordering;

use crate::arm::{Arm, Grip};
use crate::episode::{Doing, Episode, EpisodeConfig, Looking, heading_of, unusable};
use crate::look::{self, Seen};
use crate::walker::{DEPTH_PIXELS, HandJoint, smaller};

/// What signals are read from.
struct Robot<'a> {
    world: &'a World,
    config: &'a EpisodeConfig,
    episode: &'a Episode,
    circuit: &'a Circuit,
    state: &'a CircuitState,
    pose: &'a Transform,
}

impl Robot<'_> {
    fn imu(&self) -> ImuReading {
        let imu = self.config.layout.imu.filter(|&i| self.state.powered[i]);
        imu.and_then(|i| self.state.imus.get(&i).copied())
            .unwrap_or_default()
    }

    fn joints(&self, out: &mut [f32], read: fn(&JointReading) -> f32) {
        for (out, drive) in out.iter_mut().zip(&self.config.layout.drives) {
            *out = self.state.joints.get(drive).map_or(f32::NAN, read);
        }
    }

    fn health(&self, out: &mut [f32], read: fn(&Item) -> f32) {
        for (out, item) in out.iter_mut().zip(&self.circuit.health.items) {
            *out = read(item);
        }
    }

    /// The arm's joints as its encoders see them, unless one is off.
    fn arm(&self) -> Option<(&Arm, Vec<f32>)> {
        let arm = self.config.machine.arm()?;
        let drives = self.config.layout.drives.iter();
        let angles = drives.map(|d| self.state.joints.get(d).map(|j| j.angle_rad));
        Some((arm, angles.collect::<Option<_>>()?))
    }

    fn grip(&self, out: &mut [f32], read: fn(Grip) -> Vec3) {
        match self.arm() {
            Some((arm, angles)) => put(read(arm.grip(&angles)), out),
            None => out.fill(f32::NAN),
        }
    }

    /// Where the thing is, in the frame of the arm's base.
    fn thing(&self) -> Option<Transform> {
        let thing = *self.world.get::<Transform>(self.episode.thing?)?;
        let base = match self.config.machine.arm_base() {
            Some((link, _)) => {
                let bodies = &self.world.get::<TreeBodies>(self.episode.robot)?.0;
                *self.world.get::<Transform>(*bodies.get(link)?)?
            }
            None => self.episode.table.as_ref()?.base,
        };
        let middle = Transform::from_translation(self.config.thing.as_ref()?.middle());
        Some(Transform::from_matrix(
            base.to_matrix().inverse() * (thing * middle).to_matrix(),
        ))
    }

    /// Where the arm's own camera last saw all of the thing.
    fn seen(&self) -> Option<Seen> {
        self.world.get::<Looking>(self.episode.robot)?.0.get()
    }

    /// Both fingers touch the thing, and nothing else does.
    fn held(&self) -> Option<bool> {
        let (arm, thing) = (self.config.machine.arm()?, self.episode.thing?);
        let physics = self.world.resource::<Physics>();
        let touched = physics.bodies_touching(self.episode.robot);
        let bodies = &self.world.get::<TreeBodies>(self.episode.robot)?.0;
        let holds = |finger: &Vec<String>| {
            let links = finger.iter().filter_map(|name| bodies.get(name));
            links.copied().any(|link| touched.contains(&(link, thing)))
        };
        let others = physics.bodies_touching(thing);
        let alone = others.iter().all(|(_, other)| *other == self.episode.robot);
        Some(alone && arm.fingers.iter().all(holds))
    }

    fn hand_drive(&self, hand: &HandJoint) -> Option<usize> {
        Some(self.config.machine.netlist().part(&hand.drive)?.0)
    }

    /// The lane of a `ninja` world, and how far along and to the right of its middle the robot is.
    fn lane(&self) -> Option<(&crate::ninja::Ninja, f32, f32)> {
        let ninja = self.episode.ninja.as_deref()?;
        let (along, aside) = ninja.along_aside(self.pose.translation.xz());
        Some((ninja, along, aside))
    }

    fn computer(&self) -> &ComputerState {
        &self.state.computers[&self.config.layout.computer]
    }

    fn computer_on(&self) -> bool {
        self.state.powered[self.config.layout.computer]
    }
}

/// To a column that is 0 wide for other robots.
fn put(v: Vec3, out: &mut [f32]) {
    if !out.is_empty() {
        v.write_to_slice(out);
    }
}

fn ninja_only<const WIDTH: usize>(config: &EpisodeConfig) -> usize {
    if config.world.ninja.is_some() {
        WIDTH
    } else {
        0
    }
}

fn arm_only(config: &EpisodeConfig, width: usize) -> usize {
    config.machine.arm().map_or(0, |_| width)
}

fn table_only(config: &EpisodeConfig, width: usize) -> usize {
    if config.machine.at_table() { width } else { 0 }
}

/// How many wheels tell how far they have turned.
fn wheels(config: &EpisodeConfig) -> usize {
    match config.machine.wheel_base() {
        Some(_) => 2,
        None => config.layout.wheel_drives.len(),
    }
}

/// Of what an arm's own camera finds.
fn seen_only(config: &EpisodeConfig, width: usize) -> usize {
    if config.machine.at_table() {
        thing_only(config, width)
    } else {
        0
    }
}

fn thing_only(config: &EpisodeConfig, width: usize) -> usize {
    arm_only(config, config.world.thing.as_ref().map_or(0, |_| width))
}

fn health_items(config: &EpisodeConfig) -> usize {
    config.layout.health_names.len()
}

type Width = fn(&EpisodeConfig) -> usize;
type Write = fn(&Robot, &mut [f32]);

/// Every signal: its name, how many numbers it has, and how to read them.
const SIGNALS: &[(&str, Width, Write)] = &[
    // What the robot itself can measure.
    (
        "ranges_m",
        |config| config.layout.ranges.len(),
        |r, out| {
            for (out, &part) in out.iter_mut().zip(&r.config.layout.ranges) {
                let reading = r.state.ranges_m.get(&part).copied().flatten();
                *out = reading
                    .filter(|_| r.state.powered[part])
                    .unwrap_or(f32::NAN);
            }
        },
    ),
    (
        "gyro_rad_s",
        |_| 3,
        |r, out| r.imu().gyro_rad_s.write_to_slice(out),
    ),
    (
        "accel_mps2",
        |_| 3,
        |r, out| r.imu().accel_mps2.write_to_slice(out),
    ),
    ("wheel_counts", wheels, |r, out| {
        let encoders = r.config.machine.wheel_base().map(|b| b.encoders);
        let omni = r.config.layout.wheel_drives.iter().copied();
        let encoders = encoders.into_iter().flatten().chain(omni);
        for (out, encoder) in out.iter_mut().zip(encoders) {
            *out = r.state.encoder_counts.get(&encoder).copied().unwrap_or(0) as f32;
        }
    }),
    (
        "odometry",
        |config| if wheels(config) > 0 { 3 } else { 0 },
        |r, out| {
            if out.is_empty() {
                return;
            }
            let odometry = &r.episode.odometry;
            odometry
                .position
                .extend(odometry.heading)
                .write_to_slice(out);
        },
    ),
    (
        "joint_angles_rad",
        |config| config.layout.drives.len(),
        |r, out| r.joints(out, |j| j.angle_rad),
    ),
    (
        "joint_speeds_rad_s",
        |config| config.layout.drives.len(),
        |r, out| r.joints(out, |j| j.velocity_rad_s),
    ),
    // Under the left and the right foot: 1 while something presses on it.
    (
        "foot_switches",
        |config| config.layout.switches.len(),
        |r, out| {
            for (out, switch) in out.iter_mut().zip(&r.config.layout.switches) {
                *out = f32::from(r.state.switches.get(switch) == Some(&true));
            }
        },
    ),
    // Of the servos that tell, in the order of the joints.
    (
        "joint_temperatures_c",
        |config| config.layout.thermometers.len(),
        |r, out| {
            for (out, drive) in out.iter_mut().zip(&r.config.layout.thermometers) {
                let joint = r.state.joints.get(drive);
                *out = joint.and_then(|j| j.temperature_c).unwrap_or(f32::NAN);
            }
        },
    ),
    // What its motor draws, which rises with the load.
    (
        "joint_currents_a",
        |config| config.layout.drives.len(),
        |r, out| {
            let netlist = r.config.machine.netlist();
            for (out, drive) in out.iter_mut().zip(&r.config.layout.drives) {
                let motor = netlist.drives[drive].motor;
                let on = r.state.joints.contains_key(drive);
                let motor = r.state.motors.get(&motor).filter(|_| on);
                *out = motor.map_or(f32::NAN, |m| m.current_a);
            }
        },
    ),
    // Between the fingers of an arm, worked out from the angles of its joints, in the frame of its base:
    // x to the right, y up from the table, z back.
    (
        "hand_m",
        |config| arm_only(config, 3),
        |r, out| r.grip(out, |g| g.at_m),
    ),
    (
        "hand_points",
        |config| arm_only(config, 3),
        |r, out| r.grip(out, |g| g.points),
    ),
    // Of the grippers of a robot on legs with `hands=True`, left and right: between the middles of their pads, as
    // worked out from the angle of the moving jaw.
    (
        "hand_width_m",
        |config| config.machine.hands().len(),
        |r, out| {
            for (out, hand) in out.iter_mut().zip(r.config.machine.hands()) {
                let angle = r.hand_drive(hand).and_then(|d| r.state.joints.get(&d));
                *out = angle.map_or(f32::NAN, |j| hand.width.width_m(j.angle_rad));
            }
        },
    ),
    // What their servos tell of their load, in N·m: above 0 while they squeeze.
    (
        "hand_load_nm",
        |config| config.machine.hands().len(),
        |r, out| {
            let netlist = r.config.machine.netlist();
            for (out, hand) in out.iter_mut().zip(r.config.machine.hands()) {
                let drive = r
                    .hand_drive(hand)
                    .filter(|d| r.state.joints.contains_key(d));
                let motor = drive.and_then(|d| r.state.motors.get(&netlist.drives[&d].motor));
                *out = motor.map_or(f32::NAN, |m| -m.torque_nm);
            }
        },
    ),
    // Told to the robot.
    (
        "goal_m",
        |config| table_only(config, 3),
        |r, out| {
            if let Some(table) = &r.episode.table {
                put(table.goal_m, out);
            }
        },
    ),
    // Row by row from the top left, `NaN` where it sees nothing.
    (
        "depth_m",
        |config| match (config.layout.depth, config.machine.at_table()) {
            (None, _) => 0,
            (_, false) => DEPTH_PIXELS,
            _ => look::PIXELS,
        },
        |r, out| {
            let camera = r.config.layout.depth.and_then(|d| r.state.cameras.get(&d));
            match camera.and_then(|c| c.depth.as_ref()) {
                Some(depth) if depth.distances_m.len() == out.len() => {
                    out.copy_from_slice(&depth.distances_m);
                }
                Some(depth) => out.copy_from_slice(&smaller(&depth.distances_m)),
                None => out.fill(f32::NAN),
            }
        },
    ),
    // Where an arm's camera last saw all of the thing on its table: its middle, in the frame of the base,
    // and how long ago that was. `NaN` before the first time.
    (
        "thing_seen_m",
        |config| seen_only(config, 4),
        |r, out| {
            if out.is_empty() {
                return;
            }
            match r.seen() {
                Some(seen) => seen
                    .at_m
                    .extend(r.state.time_s - seen.taken_s)
                    .write_to_slice(out),
                None => out.fill(f32::NAN),
            }
        },
    ),
    // The box around it then: x and z of the direction across its narrower side, the length of that
    // side and of the other one, and its height.
    (
        "thing_seen_box",
        |config| seen_only(config, 5),
        |r, out| {
            if out.is_empty() {
                return;
            }
            match r.seen() {
                Some(seen) => {
                    seen.side.xz().write_to_slice(out);
                    seen.size_m.write_to_slice(&mut out[2..]);
                }
                None => out.fill(f32::NAN),
            }
        },
    ),
    // On legs: 0 walks, 1 has fallen, 2 gets up, 3 climbs.
    (
        "mode",
        |config| usize::from(config.machine.gets_up()),
        |r, out| {
            if let Some(out) = out.first_mut() {
                let doing = r.world.get::<Doing>(r.episode.robot);
                *out = doing.map_or(0.0, |d| f32::from(d.0.mode.load(Ordering::Relaxed)));
            }
        },
    ),
    // Where it believes that the post of a course is: to the right (rad), how far, and how long ago
    // it saw it. `NaN` before the first time.
    (
        "tag",
        |config| if config.world.course { 3 } else { 0 },
        |r, out| {
            if let Some(doing) = r.world.get::<Doing>(r.episode.robot) {
                for (out, value) in out.iter_mut().zip(&doing.0.post) {
                    *out = f32::from_bits(value.load(Ordering::Relaxed));
                }
            }
        },
    ),
    // The onboard computer.
    (
        "computer_c",
        |_| 1,
        |r, out| out[0] = r.computer().temperature_c,
    ),
    (
        "computer_utilisation",
        |_| 1,
        |r, out| out[0] = r.computer().utilisation,
    ),
    (
        "computer_latency_s",
        |_| 1,
        |r, out| out[0] = r.computer().latency_s,
    ),
    (
        "computer_speed",
        |_| 1,
        |r, out| {
            out[0] = if r.computer_on() {
                r.computer().speed
            } else {
                0.0
            }
        },
    ),
    // Number of the newest picture and when it was taken, of the one that the vision model is
    // working on, and of the last one it finished. 0 for none.
    (
        "picture",
        |_| 1,
        |r, out| out[0] = r.episode.picture.as_ref().map_or(0.0, |(n, _)| *n as f32),
    ),
    (
        "picture_s",
        |_| 1,
        |r, out| {
            out[0] = r
                .episode
                .picture
                .as_ref()
                .map_or(0.0, |(_, p)| p.taken_s as f32)
        },
    ),
    (
        "looking_at",
        |_| 1,
        |r, out| out[0] = r.computer().looking_at().unwrap_or(0) as f32,
    ),
    (
        "seen",
        |_| 1,
        |r, out| out[0] = r.computer().seen.map_or(0.0, |(n, _)| n as f32),
    ),
    // Truth the robot can't know: for rewards and evaluation only.
    (
        "true_position",
        |_| 3,
        |r, out| r.pose.translation.write_to_slice(out),
    ),
    // How high the floor or the step under its trunk is.
    (
        "true_ground_m",
        |_| 1,
        |r, out| {
            let at = r.pose.translation.xz();
            let step = r.episode.stairs.as_ref().map_or(0.0, |s| s.height_at(at));
            let terrain = r.episode.terrain.as_ref().map(|t| t.height_at(at));
            let ninja = r.episode.ninja.as_ref().map(|n| n.height_at(at));
            out[0] = if step > 0.0 {
                step
            } else {
                terrain.or(ninja).unwrap_or(0.0)
            };
        },
    ),
    ("true_heading", |_| 1, |r, out| out[0] = heading_of(r.pose)),
    // Of a robot on legs: for how long nothing of it has touched anything. 0 while something does.
    (
        "true_airborne_s",
        |config| usize::from(config.machine.walks()),
        |r, out| {
            if let Some(out) = out.first_mut() {
                *out = r.episode.airborne_s;
            }
        },
    ),
    // In a `ninja` world: the station at hand, as an index into `NINJA_STATIONS`. Each also has half of the flat
    // floor before and after it.
    ("true_station", ninja_only::<1>, |r, out| {
        if let Some((ninja, along, _)) = r.lane() {
            out[0] = ninja.station_at(along).0 as f32;
        }
    }),
    // Where that station begins and ends along the lane, from the start.
    ("true_station_m", ninja_only::<2>, |r, out| {
        if let Some((ninja, along, _)) = r.lane() {
            let (_, from, to) = ninja.station_at(along);
            out.copy_from_slice(&[from, to]);
        }
    }),
    // How far the robot is along the lane from its start, and to the right of the lane's middle.
    ("true_along_m", ninja_only::<1>, |r, out| {
        if let Some((_, along, _)) = r.lane() {
            out[0] = along;
        }
    }),
    ("true_aside_m", ninja_only::<1>, |r, out| {
        if let Some((_, _, aside)) = r.lane() {
            out[0] = aside;
        }
    }),
    // From the start to the goal, and the `true_heading` of a robot that faces along the lane.
    ("true_lane_m", ninja_only::<1>, |r, out| {
        if let Some(ninja) = &r.episode.ninja {
            out[0] = ninja.length_m;
        }
    }),
    ("true_lane_heading", ninja_only::<1>, |r, out| {
        if let Some(ninja) = &r.episode.ninja {
            out[0] = ninja.heading;
        }
    }),
    // Of a robot on legs with `hands=True`: between the middles of the pads of each gripper, left then right, in the
    // frame of `true_position`.
    (
        "true_hands_m",
        |config| 3 * config.machine.hands().len(),
        |r, out| {
            let bodies = r.world.get::<TreeBodies>(r.episode.robot).map(|b| &b.0);
            let at = |(link, at): &(String, Vec3)| {
                let link = bodies?.get(link)?;
                Some(r.world.get::<Transform>(*link)?.transform_point(*at))
            };
            for (out, hand) in out.chunks_mut(3).zip(r.config.machine.hands()) {
                let [fixed, moving] = &hand.pads;
                let middle = at(fixed).zip(at(moving)).map(|(a, b)| (a + b) / 2.0);
                middle.unwrap_or(Vec3::NAN).write_to_slice(out);
            }
        },
    ),
    // Of a humanoid: the middle of each sole, left then right, in the frame of `true_position`.
    (
        "true_feet_m",
        |config| 3 * config.machine.soles().len(),
        |r, out| {
            let bodies = r.world.get::<TreeBodies>(r.episode.robot).map(|b| &b.0);
            for (out, (link, at)) in out.chunks_mut(3).zip(r.config.machine.soles()) {
                let place = bodies
                    .and_then(|b| b.get(link))
                    .and_then(|link| r.world.get::<Transform>(*link))
                    .map(|t| t.transform_point(*at));
                place.unwrap_or(Vec3::NAN).write_to_slice(out);
            }
        },
    ),
    ("true_up", |_| 1, |r, out| out[0] = r.pose.up().y),
    // Of a humanoid: where its camera looks, a unit vector in the frame of `true_position`.
    (
        "true_view",
        |config| if config.machine.turns_head() { 3 } else { 0 },
        |r, out| {
            if out.is_empty() {
                return;
            }
            let build = r.config.machine.jointed();
            let head = build.and_then(|b| b.design.roles.head.as_ref());
            let camera = head.and_then(|h| h.camera.as_ref());
            let bodies = r.world.get::<TreeBodies>(r.episode.robot).map(|b| &b.0);
            let head = bodies
                .zip(camera)
                .and_then(|(b, camera)| b.get(camera))
                .and_then(|link| r.world.get::<Transform>(*link));
            head.map_or(Vec3::NAN, |t| t.forward().into())
                .write_to_slice(out);
        },
    ),
    // Along x and z, gusts included.
    (
        "true_wind_mps",
        |config| config.world.wind_mps.map_or(0, |_| 2),
        |r, out| {
            if !out.is_empty() {
                let air = r.world.resource::<Air>();
                air.wind_mps.xz().write_to_slice(out);
            }
        },
    ),
    ("goal", |_| 2, |r, out| r.episode.goal.write_to_slice(out)),
    // To the edge of the nearest object of the wanted class in a furnished room, or else to the
    // goal.
    (
        "true_distance_m",
        |_| 1,
        |r, out| {
            let at = r.pose.translation.xz();
            out[0] = match (&r.episode.room, &r.config.room) {
                (Some(room), Some(furnished)) if r.episode.way_m.is_none() => {
                    room.distance_to_target(at, &furnished.objects)
                }
                _ => at.distance(r.episode.goal),
            };
        },
    ),
    (
        "collided",
        |_| 1,
        |r, out| out[0] = f32::from(r.episode.collided),
    ),
    ("touching_s", |_| 1, |r, out| out[0] = r.episode.touching_s),
    // Shortest way to the post of a course, from the start.
    (
        "true_way_m",
        |_| 1,
        |r, out| out[0] = r.episode.way_m.unwrap_or(0.0),
    ),
    // The middle of the thing on an arm's table or on the floor, in the frame of the arm's base.
    (
        "true_thing_m",
        |config| thing_only(config, 3),
        |r, out| {
            if let Some(thing) = r.thing() {
                put(thing.translation, out);
            }
        },
    ),
    // Its rotation as a quaternion: x, y, z, w.
    (
        "true_thing_turn",
        |config| thing_only(config, 4),
        |r, out| {
            if let Some(thing) = r.thing().filter(|_| !out.is_empty()) {
                thing.rotation.write_to_slice(out);
            }
        },
    ),
    (
        "true_held",
        |config| thing_only(config, 1),
        |r, out| {
            if let Some(out) = out.first_mut() {
                *out = f32::from(r.held() == Some(true));
            }
        },
    ),
    // Of every part and link, named by `SimConfig.health_names`. Motors at their winding.
    ("true_temperatures_c", health_items, |r, out| {
        r.health(out, Item::hottest_c)
    }),
    // From 0 to 1, where it is broken.
    ("true_damage", health_items, |r, out| {
        r.health(out, Item::total)
    }),
    // Damage since the last action, which `true_damage` is too coarse to tell.
    ("true_harm", health_items, |r, out| {
        r.health(out, |i| i.harm as f32)
    }),
    // Highest since the last action, as a share of what breaks or burns it.
    ("true_load", health_items, |r, out| {
        r.health(out, |i| i.load)
    }),
    // Something is broken that it can't do without.
    (
        "true_broken",
        |_| 1,
        |r, out| out[0] = f32::from(unusable(r.circuit, &r.config.layout)),
    ),
    // Share of the floor that it can get to.
    (
        "true_explored",
        |_| 1,
        |r, out| out[0] = r.episode.explored.as_ref().map_or(0.0, |e| e.share()),
    ),
    (
        "powered",
        |_| 1,
        |r, out| {
            let mcu = r.circuit.netlist.controller;
            let mcu_on = mcu.is_none_or(|c| r.state.powered[c]);
            out[0] = f32::from(mcu_on && r.computer_on());
        },
    ),
    (
        "battery_soc",
        |_| 1,
        |r, out| {
            let battery = r.config.layout.battery;
            let soc = battery.and_then(|b| r.state.battery_soc.get(&b).copied());
            out[0] = soc.unwrap_or(0.0) as f32;
        },
    ),
    ("time_s", |_| 1, |r, out| out[0] = r.state.time_s),
    // Index into `LIGHTING`, or -1.
    (
        "lighting",
        |_| 1,
        |r, out| {
            let lit = r.config.room.is_some() || r.config.arena.lighting.is_some();
            let light = r.world.get_resource::<Lighting>().filter(|_| lit);
            let kind = light.and_then(|l| LightingKind::ALL.iter().position(|k| *k == l.kind));
            out[0] = kind.map_or(-1.0, |k| k as f32);
        },
    ),
];

/// Names and widths, in the order in which [`write`] fills them.
pub fn columns(config: &EpisodeConfig) -> Vec<(&'static str, usize)> {
    let columns = SIGNALS.iter();
    columns
        .map(|(name, width, _)| (*name, width(config)))
        .collect()
}

pub fn write(world: &World, config: &EpisodeConfig, mut out: &mut [f32]) {
    let episode = world.resource::<Episode>();
    let circuit = world
        .get::<Circuit>(episode.robot)
        .expect("robot has a circuit");
    let robot = Robot {
        world,
        config,
        episode,
        circuit,
        state: &circuit.state,
        pose: world
            .get::<Transform>(episode.robot)
            .expect("robot has a pose"),
    };
    for (_, width, write) in SIGNALS {
        let (column, rest) = out.split_at_mut(width(config));
        write(&robot, column);
        out = rest;
    }
}

#[cfg(feature = "python")]
/// The newest picture that each robot's computer has received, as `images`, and `wrist_images` if there is a
/// second camera: one row, height, width,
/// colour. Black before the first one and after the camera lost power.
pub fn add_images<'a>(
    dict: &Bound<'_, PyDict>,
    config: &EpisodeConfig,
    worlds: impl IntoIterator<Item = &'a World> + Clone,
) -> PyResult<()> {
    let Some((width, height)) = config.world.picture_px else {
        return Ok(());
    };
    let (width, height) = (width as usize, height as usize);
    let size = width * height * 3;
    let cameras = [
        ("images", config.layout.camera),
        ("wrist_images", config.layout.wrist_camera),
    ];
    for (name, camera) in cameras {
        let Some(camera) = camera else { continue };
        let mut pixels = Vec::new();
        let mut count = 0;
        for world in worlds.clone() {
            count += 1;
            let robot = world.resource::<Episode>().robot;
            let state = &world.get::<Circuit>(robot).expect("has a circuit").state;
            let seen = state.cameras.get(&camera).and_then(|c| c.picture.as_ref());
            match seen.filter(|_| state.powered[camera]) {
                Some(picture) => pixels.extend_from_slice(&picture.rgb),
                None => pixels.resize(pixels.len() + size, 0),
            }
        }
        let images = Array4::from_shape_vec((count, height, width, 3), pixels)
            .expect("one picture of this size per world");
        dict.set_item(name, images.into_pyarray(dict.py()))?;
    }
    Ok(())
}

#[cfg(feature = "python")]
pub fn to_dict<'py>(
    py: Python<'py>,
    rows: Array2<f32>,
    columns: &[(&'static str, usize)],
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    let mut at = 0;
    for &(name, width) in columns {
        let column = rows.slice(s![.., at..at + width]).to_owned();
        dict.set_item(name, column.into_pyarray(py))?;
        at += width;
    }
    Ok(dict)
}
