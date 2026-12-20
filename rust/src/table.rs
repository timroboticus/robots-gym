//! What an arm stands on and has to move: a table of ours, a wooden block and a place to bring it to.

use bevy::prelude::*;
use std::sync::Arc;

use engine::prelude::*;
use objects::Objects;
use rand::Rng;
use rand_chacha::ChaCha8Rng;

use crate::config::Settings;

pub const TOP_M: f32 = 0.75;
/// Side of the block.
pub const BLOCK_M: f32 = 0.04;
pub const BLOCK: &str = "block";
/// Between an object and the table when it is put there.
const GAP_M: f32 = 0.001;

const SIZE_M: Vec2 = Vec2::new(1.0, 0.7);
const THICK_M: f32 = 0.025;
const LEG_M: f32 = 0.05;
/// From the back edge to the middle of the arm's base.
const BASE_IN_M: f32 = 0.1;
/// Things as high as this would stand in the arm's hand if they were anywhere near where it starts.
const HIGH_M: f32 = 0.06;
const HAND_M: f32 = 0.1;
/// Furthest to either side.
const ASIDE_RAD: f32 = std::f32::consts::FRAC_PI_3;
const APART_M: f32 = 0.08;

/// What lies on the table.
#[derive(Clone)]
pub enum Thing {
    Block,
    /// One of the real objects.
    Object(Arc<Objects>, usize),
}

impl Thing {
    /// By its id, or else its class.
    pub fn object(objects: Arc<Objects>, name: &str) -> Result<Self, String> {
        let mut all = objects.all.iter();
        let found = all
            .position(|o| o.spec.id == name)
            .or_else(|| objects.all.iter().position(|o| o.spec.class == name));
        match found {
            Some(i) => Ok(Self::Object(objects, i)),
            None => {
                let ids: Vec<_> = objects.all.iter().map(|o| o.spec.id.as_str()).collect();
                let ids = ids.join(", ");
                Err(format!("unknown thing `{name}`; there is {BLOCK}, {ids}"))
            }
        }
    }

    /// Of the box around it, from its own origin.
    pub fn middle(&self) -> Vec3 {
        match self {
            Thing::Block => Vec3::ZERO,
            Thing::Object(objects, i) => {
                let (low, high) = objects.all[*i].mesh.bounds();
                (low + high) / 2.0
            }
        }
    }

    pub fn size(&self) -> Vec3 {
        match self {
            Thing::Block => Vec3::splat(BLOCK_M),
            Thing::Object(objects, i) => objects.all[*i].size(),
        }
    }

    fn half_width(&self) -> f32 {
        self.size().xz().max_element() / 2.0
    }

    /// How high its middle is when it stands on the table.
    fn half_height(&self) -> f32 {
        self.size().y / 2.0
    }

    /// Whether one of the room's objects, given by its place in the list, is of the same class.
    pub fn is_like(&self, other: usize) -> bool {
        match self {
            Thing::Block => false,
            Thing::Object(objects, i) => {
                objects.all[*i].spec.class == objects.all[other].spec.class
            }
        }
    }

    /// On the ground, `at` this place and turned.
    pub fn stands(&self, at: Vec3, turned: Quat) -> Transform {
        let gap_m = if matches!(self, Thing::Block) {
            0.0
        } else {
            GAP_M
        };
        let middle = at + Vec3::Y * (self.half_height() + gap_m);
        Transform::from_translation(middle - turned * self.middle()).with_rotation(turned)
    }

    pub fn body(&self, pose: Transform, wood: &MaterialSpec) -> BodyDef {
        let Thing::Object(objects, i) = self else {
            return block(pose, wood);
        };
        let object = &objects.all[*i];
        // As in furnished rooms.
        let material = MaterialSpec {
            id: object.spec.id.clone(),
            density_kg_m3: 0.0,
            friction: 0.5,
            restitution: 0.0,
            roughness: None,
            source: "estimate".into(),
            ..default()
        };
        let shape = Shape::Mesh(object.mesh.clone());
        let mut body = BodyDef::new(&object.spec.id, JointDef::Free).at(pose);
        let geom = GeomDef::new("object", shape, object.spec.mass_kg, material);
        body.geoms.push(geom);
        body
    }
}

#[derive(Clone)]
pub struct Table {
    /// Of the arm, whose front is −Z.
    pub base: Transform,
    pub thing: Option<(Thing, Transform)>,
    /// Where the middle of the thing should get, or the hand if there is none, in the frame of the base.
    pub goal_m: Vec3,
}

/// The table itself, which a thing may lie on.
#[derive(Component)]
pub struct Surface;

impl Table {
    pub fn sample(
        world: &Settings,
        thing: Option<&Thing>,
        hand_m: Vec3,
        rng: &mut ChaCha8Rng,
    ) -> Self {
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
        let Some(thing) = thing else {
            let mut goal_m = place(0.0);
            goal_m.y = rng.random_range(0.05..0.2);
            return Self {
                base,
                thing: None,
                goal_m,
            };
        };
        let height_m = thing.half_height();
        let free = |at: Vec3| {
            height_m < HIGH_M / 2.0 || at.xz().distance(hand_m.xz()) > HAND_M + thing.half_width()
        };
        // A narrow `reach_m` may have no such place.
        let mut at = place(height_m);
        for _ in 0..1000 {
            if free(at) {
                break;
            }
            at = place(height_m);
        }
        // Two places this close together are rare, as `reach_m` is checked to be wide enough.
        let goal_m = loop {
            let goal = place(height_m);
            if goal.distance(at) >= APART_M {
                break goal;
            }
        };
        let turned =
            Quat::from_rotation_y(rng.random_range(-std::f32::consts::PI..std::f32::consts::PI));
        let gap_m = if matches!(thing, Thing::Block) {
            0.0
        } else {
            GAP_M
        };
        let lies = Transform::from_translation(at - turned * thing.middle() + Vec3::Y * gap_m)
            .with_rotation(turned);
        Self {
            base,
            thing: Some((thing.clone(), base * lies)),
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
        let (thing, pose) = self.thing.as_ref()?;
        Some(commands.spawn(BodyTree(thing.body(*pose, wood))).id())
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
