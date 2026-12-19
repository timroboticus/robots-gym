//! How much of a furnished room's floor a robot has been to.

use std::collections::VecDeque;

use engine::bevy::prelude::*;
use objects::RoomLayout;

const CELL_M: f32 = 0.1;
/// A place counts as visited once the robot was this close.
const NEAR_M: f32 = 0.3;

/// The places that the robot can get to from its start without touching anything.
#[derive(Clone)]
pub struct Explored {
    left: Vec<Vec2>,
    all: usize,
}

impl Explored {
    pub fn new(room: &RoomLayout, radius_m: f32) -> Self {
        let n = ((room.size_m / 2.0 - radius_m) / CELL_M) as i32;
        let side = 2 * n + 1;
        let point = |x: i32, z: i32| Vec2::new((x - n) as f32, (z - n) as f32) * CELL_M;
        let first = (room.start / CELL_M).round().as_ivec2() + n;
        let mut seen = vec![false; (side * side) as usize];
        let mut left = Vec::new();
        let mut todo = VecDeque::from([(first.x, first.y)]);
        while let Some((x, z)) = todo.pop_front() {
            if !(0..side).contains(&x) || !(0..side).contains(&z) {
                continue;
            }
            let at = point(x, z);
            let been = std::mem::replace(&mut seen[(z * side + x) as usize], true);
            if been || room.pieces.iter().any(|p| p.distance(at) <= radius_m) {
                continue;
            }
            left.push(at);
            todo.extend([(x - 1, z), (x + 1, z), (x, z - 1), (x, z + 1)]);
        }
        Self {
            all: left.len(),
            left,
        }
    }

    pub fn visit(&mut self, at: Vec2) {
        self.left.retain(|p| p.distance(at) > NEAR_M);
    }

    pub fn share(&self) -> f32 {
        1.0 - self.left.len() as f32 / self.all.max(1) as f32
    }
}
