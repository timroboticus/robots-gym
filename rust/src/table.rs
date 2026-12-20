//! What an arm stands on and has to move: a table of ours, a wooden block and a place to bring it to.

use bevy::prelude::*;
use engine::prelude::*;
use rand::Rng;
use rand_chacha::ChaCha8Rng;

use crate::config::Settings;

pub const TOP_M: f32 = 0.75;
/// Side of the block.
pub const BLOCK_M: f32 = 0.04;
pub const THINGS: [&str; 1] = ["block"];

const SIZE_M: Vec2 = Vec2::new(1.0, 0.7);
const THICK_M: f32 = 0.025;
const LEG_M: f32 = 0.05;
/// From the back edge to the middle of the arm's base.
const BASE_IN_M: f32 = 0.1;
/// Furthest to either side.
const ASIDE_RAD: f32 = std::f32::consts::FRAC_PI_3;
const APART_M: f32 = 0.08;

#[derive(Clone)]
pub struct Table {
    /// Of the arm, whose front is −Z.
    pub base: Transform,
    pub thing: Option<Transform>,
    /// Where the middle of the thing should get, or the hand if there is none, in the frame of the base.
    pub goal_m: Vec3,
}

/// The table itself, which a thing may lie on.
#[derive(Component)]
pub struct Surface;

impl Table {
    pub fn sample(world: &Settings, rng: &mut ChaCha8Rng) -> Self {
        let (near, far) = world.reach_m;
        let mut place = |height_m: f32| {
            let side = rng.random_range(-ASIDE_RAD..ASIDE_RAD);
            let out = if near < far {
                rng.random_range(near..far)
            } else {
                near
            };
            Vec3::new(out * side.sin(), height_m, -out * side.cos())
        };
        let base = Transform::from_xyz(0.0, TOP_M, 0.0);
        if world.thing.is_none() {
            let mut goal_m = place(0.0);
            goal_m.y = rng.random_range(0.05..0.2);
            return Self {
                base,
                thing: None,
                goal_m,
            };
        }
        let at = place(BLOCK_M / 2.0);
        // Two places this close together are rare, as `reach_m` is checked to be wide enough.
        let goal_m = loop {
            let goal = place(BLOCK_M / 2.0);
            if goal.distance(at) >= APART_M {
                break goal;
            }
        };
        let turned =
            Quat::from_rotation_y(rng.random_range(-std::f32::consts::PI..std::f32::consts::PI));
        Self {
            base,
            thing: Some(base * Transform::from_translation(at).with_rotation(turned)),
            goal_m,
        }
    }

    /// Returns the thing.
    pub fn spawn(&self, commands: &mut Commands, wood: &MaterialSpec) -> Option<Entity> {
        let middle = Vec3::new(0.0, 0.0, BASE_IN_M - SIZE_M.y / 2.0);
        let mut part = |size: Vec3, at: Vec3| {
            let geom = GeomDef::solid("table", Shape::Box(size), wood.clone())
                .colored(Color::srgb(0.72, 0.6, 0.45));
            commands.spawn((
                Surface,
                StaticGeom(geom),
                Transform::from_translation(middle + at),
            ));
        };
        let under = TOP_M - THICK_M;
        part(
            Vec3::new(SIZE_M.x, THICK_M, SIZE_M.y),
            Vec3::Y * (TOP_M - THICK_M / 2.0),
        );
        for (x, z) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
            let corner = (SIZE_M - Vec2::splat(LEG_M)) / 2.0 * Vec2::new(x, z);
            part(
                Vec3::new(LEG_M, under, LEG_M),
                Vec3::new(corner.x, under / 2.0, corner.y),
            );
        }
        let pose = self.thing?;
        Some(commands.spawn(BodyTree(block(pose, wood))).id())
    }
}

pub fn block(pose: Transform, wood: &MaterialSpec) -> BodyDef {
    let mut block = BodyDef::new("block", JointDef::Free).at(pose);
    let shape = Shape::Box(Vec3::splat(BLOCK_M));
    block
        .geoms
        .push(GeomDef::solid("block", shape, wood.clone()).colored(Color::srgb(0.2, 0.45, 0.8)));
    block
}
