use super::*;

impl Walker {
    /// The head's angles, left and up, for `head_aim` as the trunk is turned and tilted.
    pub(super) fn aimed(&self) -> [f32; 2] {
        // Positive angles turn it left.
        let aim = [-self.head_aim[0], self.head_aim[1]];
        std::array::from_fn(|i| {
            let joint = &self.head[i];
            let (low, high) = joint.ends;
            let way = if aim[i] < 0.0 {
                joint.start - low
            } else {
                high - joint.start
            };
            joint.start + aim[i] * way
        })
    }

    /// Takes a new place to look at when the operator tells one, as it is from where it stands now.
    pub(super) fn hold_gaze(&mut self, io: &ProgramIo) {
        if self.hands.is_empty() {
            return;
        }
        let at = self.look_at();
        let [on, ahead, left, up] = std::array::from_fn(|i| io.operator[at + i]);
        if on <= 0.0 {
            self.gaze = None;
            return;
        }
        let told = [ahead, left, up];
        if self.gaze.is_some_and(|(_, was)| was == told) {
            return;
        }
        let Some(here) = self.track.back() else {
            return;
        };
        let flat = here.at + Vec2::from_angle(here.left_rad).rotate(Vec2::new(ahead, left));
        self.gaze = Some((flat.extend(up), told));
    }

    /// The head's angles that keep the camera steady while it walks: level as told whatever the trunk's tilt, and
    /// turned from a heading without the trunk's sway, or on the place it looks at. `None` while another program aims
    /// it, or while it lies.
    pub(super) fn steadied(&mut self, body: &Body) -> Option<[f32; 2]> {
        let here = self.track.back()?.clone();
        let dt = 1.0 / RATE_HZ;
        self.steady_left_rad += self.asked_turn * dt;
        let sway = (here.left_rad - self.steady_left_rad + PI).rem_euclid(2.0 * PI) - PI;
        self.steady_left_rad += sway * (dt / STEADY_S).min(1.0);
        let others = self.roams || self.on_course;
        if others || !matches!(self.mode, Mode::Walking | Mode::Standing | Mode::Kneeling) {
            self.steady_left_rad = here.left_rad;
            return None;
        }
        let (turn, rise) = if let Some((place, _)) = self.gaze {
            let off = Vec2::from_angle(-here.left_rad).rotate(place.truncate() - here.at);
            let far = (off.length() - TILT_AHEAD_M).max(0.05);
            (off.y.atan2(off.x), (place.z - TILT_UP_M).atan2(far))
        } else {
            let [pan, tilt] = self.aimed();
            (pan - sway, tilt)
        };
        // How the trunk will be tilted by then, from how fast it turns.
        let up = Vec3::from(body.up);
        let up = up - Vec3::from(body.gyro).cross(up) * HEAD_AHEAD_S;
        Some(head_angles(up.into(), turn, rise))
    }
}

/// The pan and tilt that point the camera `turn` to the left of the trunk's heading and `rise` up from level, however
/// the trunk is tilted. `up` is which way is up as the trunk measures it, ahead, left and up.
pub(super) fn head_angles(up: [f32; 3], turn: f32, rise: f32) -> [f32; 2] {
    let up = Vec3::from(up).normalize_or(Vec3::Z);
    let ahead = (Vec3::X - up * up.x).normalize_or(Vec3::X);
    let left = up.cross(ahead);
    let way = (ahead * turn.cos() + left * turn.sin()) * rise.cos() + up * rise.sin();
    [way.y.atan2(way.x), way.z.atan2(way.truncate().length())]
}
