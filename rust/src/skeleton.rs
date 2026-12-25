//! The robot's body as a program sees it: where its parts are for given angles, where its centre of mass is, what
//! its joints have to give to hold it, and angles that put a foot where it should go.

use std::collections::BTreeMap;

use engine::bevy::math::{Quat, Vec3};
use engine::bevy::prelude::Transform;
use framework::jointed::{LinkShape, Solid};
use framework::prelude::*;

/// The robot's links, to work out where its parts are from its joints' angles, in the frame of its trunk: x right,
/// y up, z back.
#[derive(Clone)]
pub struct Skeleton {
    nodes: Vec<Node>,
    named: BTreeMap<String, usize>,
}

#[derive(Clone)]
struct Node {
    parent: Option<usize>,
    pose: Transform,
    /// Place among the joints that the program moves, and the axis.
    joint: Option<(usize, Vec3)>,
    mass_kg: f32,
    centre: Vec3,
    /// The middle of its first shape: of a sole, or of a knee pad.
    spot: Vec3,
    /// And that shape's corners; of a cylinder, points around both its ends.
    rim: Vec<Vec3>,
}

fn rim(shape: &LinkShape) -> Vec<Vec3> {
    let own: Vec<Vec3> = match shape.shape {
        Solid::Box(size) => (0..8)
            .map(|i| {
                let side = |axis: i32| if i >> axis & 1 == 0 { -0.5 } else { 0.5 };
                size * Vec3::new(side(0), side(1), side(2))
            })
            .collect(),
        Solid::Cylinder { radius_m, length_m } => (0..24)
            .map(|i| {
                let (sin, cos) = ((i / 2) as f32 / 12.0 * std::f32::consts::TAU).sin_cos();
                let y = if i % 2 == 0 { -0.5 } else { 0.5 } * length_m;
                Vec3::new(radius_m * cos, y, radius_m * sin)
            })
            .collect(),
    };
    let turn = shape.rotation.normalize();
    own.iter().map(|&c| shape.position_m + turn * c).collect()
}

impl Skeleton {
    pub fn new(body: &Link, additions: &[Addition], joints: &[String]) -> Self {
        let mut skeleton = Self {
            nodes: Vec::new(),
            named: BTreeMap::new(),
        };
        skeleton.add(body, None, joints);
        for addition in additions {
            let on = skeleton.named.get(&addition.on).copied();
            skeleton.add(&addition.link, on, joints);
        }
        skeleton
    }

    fn add(&mut self, link: &Link, parent: Option<usize>, joints: &[String]) {
        let at = self.nodes.len();
        let joint = link.joint.as_ref().and_then(|j| {
            let place = joints.iter().position(|n| *n == j.name)?;
            Some((place, j.axis.normalize()))
        });
        self.nodes.push(Node {
            parent,
            pose: Transform::from_translation(link.position_m)
                .with_rotation(link.rotation.normalize()),
            joint,
            mass_kg: link.inertial.map_or(0.0, |i| i.mass_kg),
            centre: link.inertial.map_or(Vec3::ZERO, |i| i.center_m),
            spot: link.shapes.first().map_or(Vec3::ZERO, |s| s.position_m),
            rim: link.shapes.first().map_or(vec![Vec3::ZERO], rim),
        });
        self.named.insert(link.name.clone(), at);
        for child in &link.children {
            self.add(child, Some(at), joints);
        }
    }

    /// Every link, for these angles.
    pub fn pose(&self, angles: &[f32]) -> Vec<Transform> {
        let mut out: Vec<Transform> = Vec::with_capacity(self.nodes.len());
        for node in &self.nodes {
            let mut at = node.parent.map_or(Transform::IDENTITY, |p| out[p]) * node.pose;
            if let Some((joint, axis)) = node.joint {
                at.rotate_local(Quat::from_axis_angle(axis, angles[joint]));
            }
            out.push(at);
        }
        out
    }

    pub fn mass_centre(&self, poses: &[Transform]) -> Vec3 {
        let mut sum = Vec3::ZERO;
        let mut mass = 0.0;
        for (node, pose) in self.nodes.iter().zip(poses) {
            sum += node.mass_kg * pose.transform_point(node.centre);
            mass += node.mass_kg;
        }
        sum / mass.max(1e-6)
    }

    /// The middle of a link's first shape, in its own frame.
    pub fn spot(&self, node: usize) -> Vec3 {
        self.nodes[node].spot
    }

    /// The corners of a link's first shape, in its own frame.
    pub fn rim(&self, node: usize) -> &[Vec3] {
        &self.nodes[node].rim
    }

    /// Whether `node` is `above` or among what hangs from it.
    fn under(&self, mut node: usize, above: usize) -> bool {
        loop {
            if node == above {
                return true;
            }
            match self.nodes[node].parent {
                Some(p) => node = p,
                None => return false,
            }
        }
    }

    /// The torque each joint needs to hold the body still in these poses, with `up` the way up and the floor
    /// pushing at `contacts` (nodes, at their spots) as much as their weights say, all in the trunk's frame.
    pub fn holding(
        &self,
        poses: &[Transform],
        up: Vec3,
        contacts: &[(usize, f32)],
        count: usize,
    ) -> Vec<f32> {
        let up = up.normalize();
        let total: f32 = self.nodes.iter().map(|n| n.mass_kg).sum();
        let centre = self.mass_centre(poses);
        let flat = |v: Vec3| v - up * up.dot(v);
        let mut spots: Vec<(usize, Vec3, f32)> = contacts
            .iter()
            .map(|&(n, w)| (n, poses[n].transform_point(self.nodes[n].spot), w))
            .collect();
        // Where the floor pushes, moved so that it holds the centre of mass up without turning it.
        let weight: f32 = spots.iter().map(|s| s.2).sum::<f32>().max(1e-6);
        let middle = spots.iter().map(|s| s.1 * s.2).sum::<Vec3>() / weight;
        let shift = flat(centre - middle);
        for spot in &mut spots {
            spot.1 += shift;
        }
        let gravity = -9.81 * up;
        let mut out = vec![0.0; count];
        for (at, node) in self.nodes.iter().enumerate() {
            let Some((joint, axis)) = node.joint else {
                continue;
            };
            let pivot = poses[at].translation;
            let axis = poses[at].rotation * axis;
            let mut moment = Vec3::ZERO;
            for (i, other) in self.nodes.iter().enumerate() {
                if self.under(i, at) {
                    let c = poses[i].transform_point(other.centre);
                    moment += (c - pivot).cross(other.mass_kg * gravity);
                }
            }
            for &(n, point, w) in &spots {
                if self.under(n, at) {
                    moment += (point - pivot).cross(-total * gravity * w / weight);
                }
            }
            out[joint] = -axis.dot(moment);
        }
        out
    }

    /// The axis of a joint, in the trunk's frame.
    pub fn axis(&self, poses: &[Transform], joint: usize) -> Option<Vec3> {
        let (at, node) = self
            .nodes
            .iter()
            .enumerate()
            .find(|(_, n)| n.joint.is_some_and(|(j, _)| j == joint))?;
        Some(poses[at].rotation * node.joint?.1)
    }

    pub fn link(&self, name: &str) -> Option<usize> {
        self.named.get(name).copied()
    }
}

impl Skeleton {
    /// The links with a joint that the program moves between the trunk and `link`: (link, joint).
    fn chain(&self, link: usize) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut at = Some(link);
        while let Some(node) = at {
            if let Some((joint, _)) = self.nodes[node].joint {
                out.push((node, joint));
            }
            at = self.nodes[node].parent;
        }
        out.reverse();
        out
    }

    /// Changes the angles of the joints between the trunk and `link` so that the link is at `goal`, in the trunk's
    /// frame, as near as the joints' `ends` let it.
    pub fn place(&self, angles: &mut [f32], link: usize, goal: Transform, ends: &[(f32, f32)]) {
        // A radian off counts as much as this many metres.
        const TURN_M: f32 = 0.1;
        let chain = self.chain(link);
        for _ in 0..30 {
            let poses = self.pose(angles);
            let now = poses[link];
            let off = goal.translation - now.translation;
            let (axis, angle) = (goal.rotation * now.rotation.inverse()).to_axis_angle();
            let angle = if angle > std::f32::consts::PI {
                angle - std::f32::consts::TAU
            } else {
                angle
            };
            let turn = axis * angle * TURN_M;
            if off.length() < 1e-4 && turn.length() < 1e-4 {
                break;
            }
            let error = [off.x, off.y, off.z, turn.x, turn.y, turn.z];
            let columns: Vec<[f32; 6]> = chain
                .iter()
                .map(|&(node, _)| {
                    let axis =
                        poses[node].rotation * self.nodes[node].joint.map_or(Vec3::ZERO, |j| j.1);
                    let moves = axis.cross(now.translation - poses[node].translation);
                    let turns = axis * TURN_M;
                    [moves.x, moves.y, moves.z, turns.x, turns.y, turns.z]
                })
                .collect();
            let n = columns.len();
            let mut square = vec![vec![0.0f32; n]; n];
            let mut right = vec![0.0f32; n];
            for a in 0..n {
                for b in 0..n {
                    square[a][b] = (0..6).map(|r| columns[a][r] * columns[b][r]).sum();
                }
                square[a][a] += 1e-5;
                right[a] = (0..6).map(|r| columns[a][r] * error[r]).sum();
            }
            let step = solve_square(square, right);
            for (&(_, joint), by) in chain.iter().zip(step) {
                let (low, high) = ends[joint];
                angles[joint] = (angles[joint] + by.clamp(-0.3, 0.3)).clamp(low, high);
            }
        }
    }
}

/// Gaussian elimination with partial pivoting.
pub fn solve_square(mut a: Vec<Vec<f32>>, mut b: Vec<f32>) -> Vec<f32> {
    let n = b.len();
    for col in 0..n {
        let pivot = (col..n)
            .max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))
            .unwrap_or(col);
        a.swap(col, pivot);
        b.swap(col, pivot);
        if a[col][col].abs() < 1e-12 {
            continue;
        }
        for row in col + 1..n {
            let f = a[row][col] / a[col][col];
            for k in col..n {
                a[row][k] -= f * a[col][k];
            }
            b[row] -= f * b[col];
        }
    }
    let mut x = vec![0.0f32; n];
    for row in (0..n).rev() {
        let rest: f32 = (row + 1..n).map(|k| a[row][k] * x[k]).sum();
        x[row] = if a[row][row].abs() < 1e-12 {
            0.0
        } else {
            (b[row] - rest) / a[row][row]
        };
    }
    x
}

pub fn smooth(share: f32) -> f32 {
    let s = share.clamp(0.0, 1.0);
    s * s * s * (10.0 - 15.0 * s + 6.0 * s * s)
}
