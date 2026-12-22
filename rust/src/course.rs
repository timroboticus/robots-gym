//! Agility courses: a post with tags to get to, and what stands in the way.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::f32::consts::{FRAC_PI_2, PI};

use bevy::prelude::*;
use engine::prelude::*;
use objects::RoomLayout;
use rand::Rng;
use rand_chacha::ChaCha8Rng;

/// Half the width that the humanoid needs, with its arms.
const ROBOT_M: f32 = 0.32;
/// From the middle of the post. Nearer counts as being there.
pub const THERE_M: f32 = 0.6;
pub const POST_M: Vec3 = Vec3::new(0.2, 1.0, 0.2);
const TAG_M: f32 = 0.16;
const TAG_AT_M: f32 = 0.8;

const CELL_M: f32 = 0.1;
const LANE_M: f32 = 3.2;
const ROWS: usize = 3;
/// Standing straight it is 0.59 m wide.
const GAP_M: std::ops::Range<f32> = 0.8..1.2;
/// The least way to the post in a furnished room.
const FAR_M: f32 = 3.0;
pub const ARENA_M: f32 = 10.0;

pub struct Course {
    pub blocks: Vec<Block>,
    pub start: Vec2,
    pub heading: f32,
    pub post: Vec2,
    /// Length of the shortest way there.
    pub way_m: f32,
}

/// The points of a grid that a robot can get to, with the length of the way to each.
fn ways(start: Vec2, half_m: f32, free: impl Fn(Vec2) -> bool) -> Vec<(Vec2, f32)> {
    let n = (half_m / CELL_M) as i32;
    let side = (2 * n + 1) as usize;
    let point = |(x, z): (i32, i32)| Vec2::new(x as f32, z as f32) * CELL_M;
    let index = |(x, z): (i32, i32)| (x + n) as usize * side + (z + n) as usize;
    let first = (start / CELL_M)
        .round()
        .as_ivec2()
        .clamp(-IVec2::splat(n), IVec2::splat(n));
    let mut done = vec![false; side * side];
    let mut found = Vec::new();
    // In thousandths of a cell, as a heap needs whole numbers.
    let mut todo = BinaryHeap::from([(Reverse(0u32), (first.x, first.y))]);
    while let Some((Reverse(way), cell)) = todo.pop() {
        if std::mem::replace(&mut done[index(cell)], true) {
            continue;
        }
        found.push((point(cell), way as f32 / 1000.0 * CELL_M));
        for (dx, dz) in (-1..=1).flat_map(|dx| (-1..=1).map(move |dz| (dx, dz))) {
            let next = (cell.0 + dx, cell.1 + dz);
            if next.0.abs() > n || next.1.abs() > n || done[index(next)] || !free(point(next)) {
                continue;
            }
            let step = if dx != 0 && dz != 0 { 1414 } else { 1000 };
            todo.push((Reverse(way + step), next));
        }
    }
    found
}

fn way_to(post: Vec2, ways: &[(Vec2, f32)]) -> Option<f32> {
    let there = ways.iter().find(|(at, _)| at.distance(post) < THERE_M);
    there.map(|(_, way)| *way)
}

fn distance(block: &Block, point: Vec2) -> f32 {
    let off = (point - block.center.xz()).abs() - block.size.xz() / 2.0;
    off.max(Vec2::ZERO).length()
}

impl Course {
    /// A lane with rows across it, each with gaps, some high enough to hide the post.
    pub fn slalom(rng: &mut ChaCha8Rng) -> Result<Self, String> {
        for _ in 0..100 {
            if let Some(course) = Self::try_slalom(rng) {
                return Ok(course);
            }
        }
        Err("found no way through any slalom".into())
    }

    fn try_slalom(rng: &mut ChaCha8Rng) -> Option<Self> {
        let half = LANE_M / 2.0;
        let block = |x: f32, z: f32, size: Vec3| Block {
            center: Vec3::new(x, size.y / 2.0, z),
            size,
            yaw: 0.0,
        };
        let mut blocks = Vec::new();
        let mut z = -rng.random_range(1.3..1.6);
        for _ in 0..ROWS {
            let gap = rng.random_range(GAP_M);
            let height = rng.random_range(0.3..1.2);
            if rng.random_bool(0.6) {
                let middle = rng.random_range(-half + gap / 2.0..half - gap / 2.0);
                let deep = rng.random_range(0.1..0.4);
                for (from, to) in [(-half, middle - gap / 2.0), (middle + gap / 2.0, half)] {
                    if to - from > 0.05 {
                        let size = Vec3::new(to - from, height, deep);
                        blocks.push(block((from + to) / 2.0, z, size));
                    }
                }
            } else {
                let mut x = -half + rng.random_range(0.0..gap);
                while x < half {
                    let off = rng.random_range(-0.2..0.2);
                    // Never into the walls of the lane.
                    let at = x.clamp(-half + 0.05, half - 0.05);
                    blocks.push(block(at, z + off, Vec3::new(0.1, height, 0.1)));
                    x += gap + 0.1 + rng.random_range(0.0..0.3);
                }
            }
            z -= rng.random_range(1.5..1.8);
        }
        let aside = half - 0.5;
        let start = Vec2::new(rng.random_range(-aside..aside), 0.0);
        let post = Vec2::new(rng.random_range(-aside..aside), z + 0.3);
        let (back, end) = (0.7, post.y - 0.8);
        let long = back - end;
        for side in [-1.0, 1.0] {
            blocks.push(block(
                side * (half + 0.05),
                (back + end) / 2.0,
                Vec3::new(0.1, 0.5, long),
            ));
        }
        for z in [back + 0.05, end - 0.05] {
            blocks.push(block(0.0, z, Vec3::new(LANE_M + 0.2, 0.5, 0.1)));
        }

        let free = |at: Vec2| blocks.iter().all(|b| distance(b, at) > ROBOT_M);
        let way_m = way_to(post, &ways(start, 8.0, free))?;

        // Around the middle of the arena, any way round.
        let yaw = rng.random_range(-PI..PI);
        let middle = Vec2::new(0.0, (back + end) / 2.0);
        let placed = |at: Vec2| {
            let off = at - middle;
            (Quat::from_rotation_y(yaw) * Vec3::new(off.x, 0.0, off.y)).xz()
        };
        for block in &mut blocks {
            let at = placed(block.center.xz());
            block.center = Vec3::new(at.x, block.center.y, at.y);
            block.yaw = yaw;
        }
        Some(Self {
            blocks,
            start: placed(start),
            heading: rng.random_range(-PI..PI),
            post: placed(post),
            way_m,
        })
    }

    /// From a room's start to a free place. `None` if none is far enough.
    pub fn in_room(room: &RoomLayout, rng: &mut ChaCha8Rng) -> Option<Self> {
        let half = room.size_m / 2.0;
        let ways = ways(room.start, half - ROBOT_M, |at| room.is_free(at, ROBOT_M));
        let places: Vec<_> = ways
            .iter()
            .map(|(at, _)| *at)
            .filter(|at| at.abs().max_element() < half - 0.4 && room.is_free(*at, 0.4))
            .filter_map(|at| Some((at, way_to(at, &ways)?)))
            .filter(|(_, way_m)| *way_m >= FAR_M)
            .collect();
        if places.is_empty() {
            return None;
        }
        let (post, way_m) = places[rng.random_range(0..places.len())];
        Some(Self {
            blocks: Vec::new(),
            start: room.start,
            heading: room.heading,
            post,
            way_m,
        })
    }
}

/// One on each side of the post.
pub fn tags(post: Vec2) -> Vec<Tag> {
    (0..4)
        .map(|side| {
            let turn = Quat::from_rotation_y(side as f32 * FRAC_PI_2);
            let out = turn * Vec3::Z * (POST_M.z / 2.0 + 0.001);
            Tag {
                id: side,
                size_m: TAG_M,
                pose: Transform::from_translation(Vec3::new(post.x, TAG_AT_M, post.y) + out)
                    .with_rotation(turn),
            }
        })
        .collect()
}

/// The post. Its tags are only drawn as black squares.
pub fn spawn_post(post: Vec2, commands: &mut Commands, material: &MaterialSpec) {
    let geom = GeomDef::new("post", Shape::Box(POST_M), 0.0, material.clone());
    commands.spawn((
        crate::episode::Goal,
        Name::new("post"),
        StaticGeom(geom.colored(Color::srgb(0.95, 0.95, 0.92))),
        Transform::from_xyz(post.x, POST_M.y / 2.0, post.y),
    ));
    for tag in tags(post) {
        let square = Shape::Box(Vec3::new(TAG_M, TAG_M, 0.004));
        commands.spawn((
            crate::episode::Goal,
            ShapeVisual::new(square, Color::srgb(0.02, 0.02, 0.02)),
            tag.pose,
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    #[test]
    fn every_slalom_has_a_way_through_and_fits() {
        for seed in 0..200 {
            let course = Course::slalom(&mut ChaCha8Rng::seed_from_u64(seed)).unwrap();
            assert!(course.way_m >= course.start.distance(course.post) - THERE_M - 0.2);
            let far = course.blocks.iter().map(|b| b.center.xz().length());
            assert!(far.fold(0.0, f32::max) < ARENA_M / 2.0);
        }
    }
}
