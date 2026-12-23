use super::pilot::tallest;
use super::stairs::sees_step;
use super::*;

impl Walker {
    pub(super) fn look(&mut self, io: &ProgramIo, body: &Body) {
        let depth = self.camera.as_ref().and_then(|c| io.depth(c));
        let fine = (CAMERA_PX.0 * CAMERA_PX.1) as usize;
        let Some(depth) = depth.filter(|d| [DEPTH_PIXELS, fine].contains(&d.distances_m.len()))
        else {
            self.pictures.clear();
            return;
        };
        if self.pictures.back().is_some_and(|p| p.0 == depth.taken_s) {
            return;
        }
        let mut middle = Vec::new();
        if depth.distances_m.len() == fine {
            let then = self.moment(depth.taken_s);
            let view = then.map_or_else(|| body.view(), |m| m.view);
            self.tall = tallest(&depth.distances_m, view);
            middle = crate::contract::humanoid::middle(&depth.distances_m);
            middle.iter_mut().for_each(|d| *d = nearness(*d));
        }
        let distances_m = smaller(&depth.distances_m);
        let mut near: Vec<f32> = distances_m.iter().map(|d| nearness(*d)).collect();
        near.extend(body.head);
        self.pictures.push_back((depth.taken_s, near, middle));
        let old = depth.taken_s - STAIRS_AGO_S * (STAIRS_PICTURES - 1) as f32;
        while self.pictures.get(1).is_some_and(|p| p.0 <= old) {
            self.pictures.pop_front();
        }
        let step = sees_step(&distances_m, body);
        // One picture alone may be wrong.
        if step && self.step_in_last {
            self.step_seen_s = io.time_s;
        }
        self.step_in_last = step;
    }
}

/// The picture of `DEPTH_PX` in the camera's finer one.
pub fn smaller(picture: &[f32]) -> Vec<f32> {
    if picture.len() == DEPTH_PIXELS {
        return picture.to_vec();
    }
    let rows = picture.as_chunks::<{ CAMERA_PX.0 as usize }>().0.iter();
    rows.skip(FINER / 2)
        .step_by(FINER)
        .flat_map(|row| row.iter().skip(FINER / 2).step_by(FINER).copied())
        .collect()
}

impl Body {
    /// Turns what its camera sees to a frame that is level, with -Z ahead and x to the right.
    pub(super) fn view(&self) -> Quat {
        let [ahead, left, up] = self.up;
        let level = Quat::from_rotation_arc(Vec3::new(-left, up, -ahead).normalize(), Vec3::Y);
        level * Quat::from_rotation_y(self.head[0]) * Quat::from_rotation_x(self.head[1])
    }
}

/// 1 for what is right at the camera, 0 for what is too far to see. Nothing is seen too near.
pub(super) fn nearness(distance_m: f32) -> f32 {
    if distance_m.is_nan() {
        0.0
    } else {
        1.0 - distance_m / 3.0
    }
}
