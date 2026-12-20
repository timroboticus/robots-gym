//! Finds the thing on an arm's table in the picture of a depth camera that stands there too.

use std::collections::VecDeque;

use bevy::prelude::*;
use engine::prelude::*;
use framework::jointed::Solid;
use framework::prelude::*;

pub const PX: (u32, u32) = (160, 90);
pub const PIXELS: usize = (PX.0 * PX.1) as usize;
/// The thing lies still most of the time, so a fine picture is worth more than many.
pub const RATE_HZ: f32 = 5.0;

/// Lower than this is the table: more than three times the camera's error from where it stands.
const TABLE_M: f32 = 0.012;
const TALLEST_M: f32 = 0.25;
/// From the first joint.
const FAR_M: f32 = 0.4;
/// Nearer than this to a shape of the arm is the arm.
const ARM_M: f32 = 0.012;
/// Fewer pixels next to each other are noise.
const LEAST_PIXELS: usize = 8;
/// How many pictures of a thing that lies still it puts together.
const PICTURES: usize = 5;
const STILL_M: f32 = 0.01;
/// About twice the standard deviation of a height that the camera measures.
const ERROR_M: f32 = 0.005;
/// Higher than this share of its height is the top of a thing.
const TOP: f32 = 0.9;
/// How long it remembers the angles of its joints, to know where they were when a picture was taken.
const REMEMBERS_S: f32 = 0.5;

/// A thing as a box on the table, in the frame of the base.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Seen {
    pub at_m: Vec3,
    /// Along the table, across its narrower side.
    pub side: Vec3,
    /// Its narrower and its wider side, and how high it is.
    pub size_m: Vec3,
    pub taken_s: f32,
}

#[derive(Clone)]
struct Limb {
    /// Place in the list of limbs.
    on: Option<usize>,
    pose: Transform,
    /// Place in the design, and axis.
    joint: Option<(usize, Vec3)>,
    /// Middle and half the size of boxes around its shapes.
    boxes: Vec<(Transform, Vec3)>,
}

#[derive(Clone)]
pub struct Eye {
    pub camera: String,
    /// On the base.
    pose: Transform,
    /// Half the angles of view, as tangents.
    span: Vec2,
    limbs: Vec<Limb>,
    angles: VecDeque<(f32, Vec<f32>)>,
    /// The points of the thing in the last clear pictures, all from where it lies now.
    pictures: VecDeque<Vec<Vec3>>,
    last_s: f32,
}

#[derive(Clone, Copy, PartialEq)]
enum Pixel {
    Nothing,
    Arm,
    Thing,
}

impl Eye {
    /// `None` if the design has no depth camera on its base.
    pub fn new(design: &JointedDesign, body: &Link, netlist: &Netlist) -> Option<Self> {
        let (camera, place, depth, thick_m) = design.mounts.iter().find_map(|mount| {
            let (part, _) = netlist.part(&mount.part)?;
            let product = &netlist.parts[part].1;
            let Model::Camera(spec) = &product.model else {
                return None;
            };
            let on_base = mount.link == body.name;
            Some((
                mount.part.clone(),
                mount.outside.filter(|_| on_base)?,
                spec.depth?,
                product.size_m.2,
            ))
        })?;
        let turn = Quat::from_euler(
            EulerRot::YXZ,
            place.yaw_deg.to_radians(),
            place.pitch_deg.to_radians(),
            0.0,
        );
        let half = |fov: f32| (fov.to_radians() / 2.0).tan();
        let mut limbs = Vec::new();
        collect(body, None, design, &mut limbs);
        limbs[0].pose = Transform::IDENTITY;
        Some(Self {
            camera,
            // Its lens is at its front.
            pose: Transform::from_translation(
                place.position_m + turn * Vec3::NEG_Z * thick_m / 2.0,
            )
            .with_rotation(turn),
            span: Vec2::new(half(depth.fov_deg.0), half(depth.fov_deg.1)),
            limbs,
            angles: VecDeque::new(),
            pictures: VecDeque::new(),
            last_s: f32::NEG_INFINITY,
        })
    }

    pub fn reset(&mut self) {
        self.angles.clear();
        self.pictures.clear();
        self.last_s = f32::NEG_INFINITY;
    }

    /// Call it often, with the present angles of the joints. Returns something when a new picture
    /// shows the whole thing.
    pub fn look(
        &mut self,
        now_s: f32,
        angles_rad: Vec<f32>,
        picture: Option<&DepthPicture>,
    ) -> Option<Seen> {
        self.angles.push_back((now_s, angles_rad));
        while self
            .angles
            .front()
            .is_some_and(|(t, _)| *t < now_s - REMEMBERS_S)
        {
            self.angles.pop_front();
        }
        let picture = picture.filter(|p| p.taken_s > self.last_s && (p.width, p.height) == PX)?;
        self.last_s = picture.taken_s;
        let off = |t: f32| (t - picture.taken_s).abs();
        let then = self
            .angles
            .iter()
            .min_by(|a, b| off(a.0).total_cmp(&off(b.0)));
        let points = self.find(&picture.distances_m, &then?.1)?;
        let middle = |points: &[Vec3]| points.iter().sum::<Vec3>() / points.len() as f32;
        let moved = |old: &Vec<Vec3>| middle(old).distance(middle(&points)) > STILL_M;
        if self.pictures.back().is_some_and(moved) {
            self.pictures.clear();
        }
        self.pictures.push_back(points);
        if self.pictures.len() > PICTURES {
            self.pictures.pop_front();
        }
        Some(around(
            &self.pictures.make_contiguous().concat(),
            picture.taken_s,
        ))
    }

    /// The points of the largest thing on the table, unless the arm may hide a part of it.
    fn find(&self, distances_m: &[f32], angles_rad: &[f32]) -> Option<Vec<Vec3>> {
        let (width, height) = (PX.0 as usize, PX.1 as usize);
        let boxes = self.boxes(angles_rad);
        let across = |i: usize, n: usize| (2 * i + 1) as f32 / n as f32 - 1.0;
        let (points, kinds): (Vec<Vec3>, Vec<Pixel>) = distances_m
            .iter()
            .enumerate()
            .map(|(i, &distance)| {
                let ray = Vec3::new(
                    across(i % width, width) * self.span.x,
                    -across(i / width, height) * self.span.y,
                    -1.0,
                );
                let at = self.pose.transform_point(ray * distance);
                (
                    at,
                    if distance.is_nan() {
                        Pixel::Nothing
                    } else {
                        kind(at, &boxes)
                    },
                )
            })
            .unzip();
        let mut seen = vec![false; points.len()];
        let mut largest = Vec::new();
        for first in 0..points.len() {
            if seen[first] || kinds[first] != Pixel::Thing {
                continue;
            }
            seen[first] = true;
            let mut group = vec![first];
            let mut next = 0;
            while let Some(&i) = group.get(next) {
                next += 1;
                for j in near(i, 1) {
                    if !seen[j] && kinds[j] == Pixel::Thing {
                        seen[j] = true;
                        group.push(j);
                    }
                }
            }
            if group.len() > largest.len() {
                largest = group;
            }
        }
        let cut_off = largest.iter().any(|&i| {
            let (column, row) = (i % width, i / width);
            let edge = column == 0 || row == 0 || column == width - 1 || row == height - 1;
            edge || near(i, 2).any(|j| kinds[j] == Pixel::Arm)
        });
        let clear = largest.len() >= LEAST_PIXELS && !cut_off;
        clear.then(|| largest.iter().map(|&i| points[i]).collect())
    }

    /// Where the boxes around the arm's shapes are: from the base to their own frame, and half their
    /// size.
    fn boxes(&self, angles_rad: &[f32]) -> Vec<(Transform, Vec3)> {
        let mut poses: Vec<Transform> = Vec::new();
        let mut boxes = Vec::new();
        for limb in &self.limbs {
            let mut at = limb.on.map_or(Transform::IDENTITY, |on| poses[on]) * limb.pose;
            if let Some((joint, axis)) = limb.joint {
                at.rotate_local(Quat::from_axis_angle(axis, angles_rad[joint]));
            }
            poses.push(at);
            boxes.extend(
                limb.boxes
                    .iter()
                    .map(|(middle, half)| (at * *middle, *half)),
            );
        }
        boxes
    }
}

fn collect(link: &Link, on: Option<usize>, design: &JointedDesign, limbs: &mut Vec<Limb>) {
    let place = |name: &str| design.joints.iter().position(|j| j.name == name);
    let boxes = link.shapes.iter().map(|shape| {
        let half = match shape.shape {
            Solid::Box(size) => size / 2.0,
            Solid::Cylinder { radius_m, length_m } => Vec3::new(radius_m, length_m / 2.0, radius_m),
        };
        let turn = shape.rotation.normalize();
        (
            Transform::from_translation(shape.position_m).with_rotation(turn),
            half,
        )
    });
    let own = limbs.len();
    limbs.push(Limb {
        on,
        pose: Transform::from_translation(link.position_m).with_rotation(link.rotation.normalize()),
        joint: link
            .joint
            .as_ref()
            .and_then(|j| Some((place(&j.name)?, j.axis.normalize()))),
        boxes: boxes.collect(),
    });
    for child in &link.children {
        collect(child, Some(own), design, limbs);
    }
}

fn kind(at: Vec3, arm: &[(Transform, Vec3)]) -> Pixel {
    let beyond = at.y > TALLEST_M || at.xz().length() > FAR_M;
    if at.y < TABLE_M || beyond {
        return Pixel::Nothing;
    }
    let of_arm = arm.iter().any(|(pose, half)| {
        let local = pose.rotation.inverse() * (at - pose.translation);
        (local.abs() - *half).max_element() < ARM_M
    });
    if of_arm { Pixel::Arm } else { Pixel::Thing }
}

/// Pixels up to `reach` rows and columns away from one.
fn near(i: usize, reach: isize) -> impl Iterator<Item = usize> {
    let (width, height) = (PX.0 as isize, PX.1 as isize);
    let (column, row) = (i as isize % width, i as isize / width);
    let rows = (row - reach).max(0)..=(row + reach).min(height - 1);
    rows.flat_map(move |r| {
        let columns = (column - reach).max(0)..=(column + reach).min(width - 1);
        columns.map(move |c| (r * width + c) as usize)
    })
}

/// The smallest upright box around the points. It leaves out the outermost few on every side, which
/// the camera's error put there.
fn around(points: &[Vec3], taken_s: f32) -> Seen {
    let share = |mut values: Vec<f32>, share: f32| {
        values.sort_by(f32::total_cmp);
        values[((values.len() - 1) as f32 * share).round() as usize]
    };
    let ends = |points: &[Vec3], along: Vec3| {
        let values: Vec<f32> = points.iter().map(|p| p.dot(along)).collect();
        (share(values.clone(), 0.02), share(values, 0.98))
    };
    let high = share(points.iter().map(|p| p.y).collect(), 0.98) - ERROR_M;
    // The camera doesn't see the far side of something round, but it sees all of its top.
    let top: Vec<Vec3> = points
        .iter()
        .copied()
        .filter(|p| p.y > TOP * high)
        .collect();
    let turned = |step: i32| {
        let (sin, cos) = (step as f32 * 3.0).to_radians().sin_cos();
        [Vec3::new(cos, 0.0, sin), Vec3::new(-sin, 0.0, cos)].map(|axis| {
            let (low, high) = ends(&top, axis);
            let middle = (low + high) / 2.0;
            let (low, high) = ends(points, axis);
            (axis, middle, 2.0 * (high - middle).max(middle - low))
        })
    };
    let boxes = (0..30).map(turned);
    let [mut narrow, mut wide] = boxes
        .min_by(|[a, b], [c, d]| (a.2 * b.2).total_cmp(&(c.2 * d.2)))
        .expect("there are some");
    if narrow.2 > wide.2 {
        (narrow, wide) = (wide, narrow);
    }
    Seen {
        at_m: narrow.0 * narrow.1 + wide.0 * wide.1 + Vec3::Y * high / 2.0,
        side: narrow.0 * if narrow.0.x < 0.0 { -1.0 } else { 1.0 },
        size_m: Vec3::new(narrow.2, wide.2, high),
        taken_s,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_box_is_found_from_points_on_its_top() {
        let turn = Quat::from_rotation_y(0.4);
        let mut points = Vec::new();
        for x in -10..=10 {
            for z in -10..=10 {
                let on_top = Vec3::new(x as f32 * 0.002, 0.04 + ERROR_M, z as f32 * 0.004);
                points.push(Vec3::new(0.1, 0.0, -0.2) + turn * on_top);
            }
        }
        let seen = around(&points, 0.0);
        assert!(seen.at_m.distance(Vec3::new(0.1, 0.02, -0.2)) < 0.002);
        assert!(seen.side.dot(turn * Vec3::X) > 0.998, "{seen:?}");
        assert!((seen.size_m - Vec3::new(0.04, 0.08, 0.04)).length() < 0.006);
    }
}
