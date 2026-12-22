//! Where a robot with legs falls, and stairs to climb.

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use bevy::prelude::*;
use engine::prelude::*;
use framework::prelude::Posture;
use rand::Rng;
use rand_chacha::ChaCha8Rng;

use crate::walker::Walker;

/// Steps of a flight, with the landing.
const STEPS: usize = 4;
const WOOD: Color = Color::srgb(0.66, 0.5, 0.33);

/// What is around a robot that has fallen.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Place {
    Open,
    Wall,
    Corner,
    Gap,
    Table,
    Steps,
}

impl Place {
    pub const ALL: [Place; 6] = [
        Place::Open,
        Place::Wall,
        Place::Corner,
        Place::Gap,
        Place::Table,
        Place::Steps,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Place::Open => "open",
            Place::Wall => "wall",
            Place::Corner => "corner",
            Place::Gap => "gap",
            Place::Table => "table",
            Place::Steps => "steps",
        }
    }
}

/// Height of a robot's lowest point when it would have started in the floor.
pub const FALL_CLEAR_M: f32 = 0.01;
/// Postures to draw at most until the hands are clear of the rest of the robot.
pub const FALL_TRIES: usize = 50;

/// A robot in the air, and what it lands between.
pub struct Fall {
    pub posture: Posture,
    pub blocks: Vec<Block>,
    pub stairs: Option<Stairs>,
}

/// Lying along z with its head towards +z, the robot needs this much to each side of its trunk's
/// origin, and towards its head and feet.
const SIDE_M: f32 = 0.3;
const HEAD_M: f32 = 0.5;
const FEET_M: f32 = 0.6;

fn block(x: f32, z: f32, size: Vec3) -> Block {
    Block {
        center: Vec3::new(x, size.y / 2.0, z),
        size,
        yaw: 0.0,
    }
}

impl Fall {
    pub fn random(place: Place, walker: &Walker, at: Vec2, rng: &mut ChaCha8Rng) -> Self {
        if place == Place::Open {
            return Self {
                posture: tossed(walker, 0.6, at, rng),
                blocks: Vec::new(),
                stairs: None,
            };
        }
        let yaw = rng.random_range(-PI..PI);
        let side = if rng.random_bool(0.5) { 1.0 } else { -1.0 };
        let wall = |gap: f32| {
            let thick = 0.1;
            block(
                side * (SIDE_M + gap + thick / 2.0),
                0.0,
                Vec3::new(thick, 1.0, 3.0),
            )
        };
        let mut blocks = Vec::new();
        let mut stairs = None;
        let mut posture = None;
        match place {
            Place::Open => {}
            Place::Wall => blocks.push(wall(rng.random_range(0.02..0.2))),
            Place::Corner => {
                let wall_gap = rng.random_range(0.02..0.2);
                blocks.push(wall(wall_gap));
                let gap = rng.random_range(0.02..0.2);
                let end = if rng.random_bool(0.5) {
                    HEAD_M
                } else {
                    -FEET_M
                };
                let z = end + (gap + 0.05) * end.signum();
                // From 1.5 m on the other side up to the wall, which it meets.
                let inner = SIDE_M + wall_gap;
                let x = side * (inner - 1.5) / 2.0;
                blocks.push(block(x, z, Vec3::new(1.5 + inner, 1.0, 0.1)));
            }
            Place::Gap => {
                // Standing up needs 0.6 m at the height of its hands, less below them.
                let low = rng.random_bool(0.5);
                let (gap, height) = if low {
                    (rng.random_range(0.35..0.6), rng.random_range(0.15..0.35))
                } else {
                    (rng.random_range(0.62..0.8), rng.random_range(0.4..0.8))
                };
                for side in [-1.0, 1.0] {
                    let size = Vec3::new(rng.random_range(0.3..0.6), height, 1.4);
                    blocks.push(block(side * (gap + size.x) / 2.0, 0.0, size));
                }
                if low {
                    posture = Some(tossed(walker, 0.7, at, rng));
                }
            }
            Place::Table => {
                let half = Vec2::new(rng.random_range(0.5..0.7), rng.random_range(0.4..0.6));
                let height = rng.random_range(0.5..0.75);
                let x = rng.random_range(-0.1..0.1);
                let z = side * rng.random_range(0.0..0.4);
                let mut top = block(x, z, Vec3::new(2.0 * half.x, 0.03, 2.0 * half.y));
                top.center.y = height - 0.015;
                blocks.push(top);
                for (i, j) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
                    let leg = Vec3::new(0.05, height - 0.03, 0.05);
                    blocks.push(block(x + i * (half.x - 0.03), z + j * (half.y - 0.03), leg));
                }
            }
            Place::Steps => {
                let flight = Stairs {
                    at: Vec2::new(0.0, rng.random_range(-0.2..0.6)),
                    yaw: 0.0,
                    rise_m: rng.random_range(0.04..0.12),
                    tread_m: rng.random_range(0.25..0.32),
                    steps: STEPS,
                    width_m: 2.0,
                    landing_m: 1.0,
                    down_again: false,
                };
                posture = Some(tossed(walker, 0.6 + flight.height_at(Vec2::ZERO), at, rng));
                stairs = Some(flight);
            }
        }
        let turn = Quat::from_rotation_y(yaw);
        let placed = |x: f32, z: f32| {
            let off = turn * Vec3::new(x, 0.0, z);
            at + Vec2::new(off.x, off.z)
        };
        for block in &mut blocks {
            let to = placed(block.center.x, block.center.z);
            block.center = Vec3::new(to.x, block.center.y, to.y);
            block.yaw = yaw;
        }
        if let Some(stairs) = &mut stairs {
            stairs.at = placed(stairs.at.x, stairs.at.y);
            stairs.yaw = yaw;
        }
        let posture = posture.unwrap_or_else(|| {
            let roll = Quat::from_rotation_y(rng.random_range(0.0..TAU));
            Posture {
                trunk: Transform::from_xyz(at.x, 0.3, at.y)
                    .with_rotation(turn * Quat::from_rotation_x(FRAC_PI_2) * roll),
                angles_rad: walker.near_start(0.15, rng),
            }
        });
        Self {
            posture,
            blocks,
            stairs,
        }
    }

    pub fn spawn(&self, commands: &mut Commands, material: &MaterialSpec) {
        for block in &self.blocks {
            let geom = GeomDef::new("obstacle", Shape::Box(block.size), 0.0, material.clone());
            commands.spawn((
                Name::new("obstacle"),
                StaticGeom(geom.colored(Color::srgb(0.55, 0.6, 0.7))),
                block.pose(),
            ));
        }
        if let Some(stairs) = &self.stairs {
            stairs.spawn(commands, material, WOOD);
        }
    }
}

/// Any way round with its joints anywhere, so that it lies somehow once it has landed.
fn tossed(walker: &Walker, height_m: f32, at: Vec2, rng: &mut ChaCha8Rng) -> Posture {
    let mut normal = || rng.sample::<f32, _>(rand_distr::StandardNormal);
    let turn = Quat::from_xyzw(normal(), normal(), normal(), normal()).normalize();
    Posture {
        trunk: Transform::from_xyz(at.x, height_m, at.y).with_rotation(turn),
        angles_rad: walker.any_angles(rng),
    }
}

/// Up and down again, ahead of a robot at the origin.
pub fn stairs_ahead(rise_m: f32, heading: f32, rng: &mut ChaCha8Rng) -> Stairs {
    let ahead = Quat::from_rotation_y(heading) * Vec3::NEG_Z;
    Stairs {
        at: ahead.xz() * rng.random_range(0.8..1.2),
        yaw: heading,
        rise_m,
        tread_m: rng.random_range(0.26..0.32),
        steps: STEPS,
        width_m: 1.4,
        landing_m: 1.0,
        down_again: true,
    }
}

pub fn spawn_stairs(stairs: &Stairs, commands: &mut Commands, material: &MaterialSpec) {
    stairs.spawn(commands, material, WOOD);
}
