use super::*;

impl Walker {
    pub(super) fn steer(&mut self, io: &ProgramIo, body: &Body) -> [f32; 3] {
        let asked: [f32; 4] = std::array::from_fn(|i| self.told[i].clamp(-1.0, 1.0));
        self.roams = asked[3] > 0.0;
        if asked[3] != 0.0 {
            let on_course = asked[3] < 0.0;
            if on_course != self.on_course {
                self.pilot_frames.clear();
                self.tall_frames.clear();
            }
            self.on_course = on_course;
            if on_course {
                self.hear(asked, io.time_s);
            }
            return self.find_way(io, body);
        }
        self.on_course = false;
        self.pilot_frames.clear();
        self.tall_frames.clear();
        [asked[0], asked[1], asked[2]]
    }

    /// Somebody else saw where to go, such as a detector: the direction in half turns to the right,
    /// the distance, and how long ago.
    pub(super) fn hear(&mut self, [right, far, ago_s, _]: [f32; 4], now: f32) {
        let seen_s = now - ago_s.max(0.0);
        if far > 0.0
            && let Some(then) = self.moment(seen_s)
        {
            let off = Vec2::from_angle(-right * PI) * far * COURSE_FAR_M;
            let place = then.at + Vec2::from_angle(then.left_rad).rotate(off);
            self.post = Some((place, seen_s));
        }
    }

    pub(super) fn moment(&self, time_s: f32) -> Option<&Moment> {
        let away = |m: &&Moment| (m.time_s - time_s).abs();
        let track = self.track.iter();
        track.min_by(|a, b| away(a).total_cmp(&away(b)))
    }

    /// Keeps count of where it goes, and of where the post must be by now.
    pub(super) fn reckon(&mut self, io: &ProgramIo, body: &Body) {
        let now = io.time_s;
        let (mut at, mut left_rad) = (Vec2::ZERO, 0.0);
        if let Some(last) = self.track.back() {
            let dt = now - last.time_s;
            let spin: f32 = body.gyro.iter().zip(&body.up).map(|(g, u)| g * u).sum();
            left_rad = last.left_rad + spin * dt;
            at = last.at + Vec2::from_angle(left_rad).rotate(self.asked_mps) * dt;
        }
        let view = body.view();
        self.track.push_back(Moment {
            time_s: now,
            at,
            left_rad,
            view,
        });
        while self.track[0].time_s < now - TRACK_S {
            self.track.pop_front();
        }
        let tags = self.camera.as_ref().and_then(|c| io.tags(c));
        if let Some(tags) = tags.filter(|t| t.taken_s > self.tags_s) {
            self.tags_s = tags.taken_s;
            let then = self.moment(tags.taken_s).expect("has one by now");
            let nearest = tags.seen.iter().map(|t| t.position_m);
            if let Some(tag) = nearest.min_by(|a, b| a.length().total_cmp(&b.length())) {
                let level = then.view * (tag + Vec3::new(0.0, 0.0, -EYE_AHEAD_M));
                let off = Vec2::new(-level.z, -level.x);
                // The tag is on the post's surface.
                let off = off + off.normalize_or_zero() * crate::course::POST_M.x / 2.0;
                let post = then.at + Vec2::from_angle(then.left_rad).rotate(off);
                self.post = Some((post, tags.taken_s));
            }
        }
        let told = self.post_now(now).unwrap_or([f32::NAN; 3]);
        for (bits, value) in self.doing.post.iter().zip(told) {
            bits.store(value.to_bits(), Ordering::Relaxed);
        }
    }

    /// To the right (rad), how far, and how long ago it saw it.
    pub(super) fn post_now(&self, now: f32) -> Option<[f32; 3]> {
        let ((post, seen_s), here) = (self.post?, self.track.back()?);
        let off = Vec2::from_angle(-here.left_rad).rotate(post - here.at);
        Some([-off.to_angle(), off.length(), now - seen_s])
    }

    pub(super) fn find_way(&mut self, io: &ProgramIo, body: &Body) -> [f32; 3] {
        let post = self.on_course.then(|| self.post_now(io.time_s));
        if let Some(Some([_, far_m, _])) = post
            // Its reckoning may be off by a little.
            && far_m < crate::course::THERE_M - 0.1
        {
            return [0.0; 3];
        }
        let pilot = if self.on_course {
            &self.extras.course
        } else {
            &self.extras.pilot
        };
        let Some(pilot) = pilot else {
            return [0.0; 3];
        };
        if self.pilot_frames.is_empty() {
            self.pilot_next_s = io.time_s;
            self.pilot_wish = [0.0; 4];
        }
        if io.time_s + 1e-3 >= self.pilot_next_s {
            let Some((_, picture, _)) = self.pictures.back() else {
                return [0.0; 3];
            };
            self.pilot_next_s += 1.0 / PILOT_HZ;
            let mut row = for_pilot(&picture[..DEPTH_PIXELS]);
            row.extend(body.up);
            row.push(body.gyro[2]);
            row.extend(self.pilot_wish);
            row.extend(body.head);
            match post {
                None => {}
                Some(None) => row.extend([0.0, 0.0, 0.0, 1.0, 0.0]),
                Some(Some([right, far_m, ago_s])) => row.extend([
                    right.sin(),
                    right.cos(),
                    (far_m / COURSE_FAR_M).min(1.0),
                    (ago_s / COURSE_AGO_S).min(1.0),
                    1.0,
                ]),
            }
            let mut seen = remember(&mut self.pilot_frames, row, PILOT_FRAMES);
            if self.on_course {
                let mut tall = self.tall.clone();
                tall.resize(PILOT_PIXELS, 0.0);
                seen.extend(remember(&mut self.tall_frames, tall, PILOT_FRAMES));
            }
            let wish = pilot.run(seen);
            self.pilot_wish = std::array::from_fn(|i| wish[i].clamp(-1.0, 1.0));
            self.pilot_wish[0] = self.pilot_wish[0].max(-0.5);
        }
        self.head_aim = [self.pilot_wish[2], self.pilot_wish[3]];
        [self.pilot_wish[0], self.pilot_wish[1], 0.0]
    }
}

/// For each pixel that the pilot gets, the height of the tallest thing in that part of the picture.
/// It takes every other row and column, so that the pilot's own pixels are among them. `course.py`
/// in training does the same.
pub(super) fn tallest(distances_m: &[f32], view: Quat) -> Vec<f32> {
    let (width, height) = (CAMERA_PX.0 as usize, CAMERA_PX.1 as usize);
    let part = 2 * FINER;
    let across = |i: usize, n: usize| (2 * i + 1) as f32 / n as f32 - 1.0;
    let mut points = Vec::new();
    for row in (1..height).step_by(2) {
        for pair in 0..width / 2 {
            let column = 2 * pair + usize::from(pair < width / 4);
            let distance_m = distances_m[row * width + column];
            if distance_m.is_nan() {
                continue;
            }
            let (x, y) = (across(column, width), across(row, height));
            let ray = Vec3::new(x * DEPTH_SPAN.0, -y * DEPTH_SPAN.1, -1.0);
            let place = view * ray * distance_m;
            let cell = row / part * (width / part) + column / part;
            points.push((cell, Vec3::new(1.0, place.x, place.z), EYE_M + place.y));
        }
    }
    // It only knows roughly which way is up, so it looks for the floor in the picture.
    let mut floor = Vec3::ZERO;
    for near_m in FLOOR_M {
        // Without points, the floor is where it should be.
        let (mut square, mut sum) = (Mat3::IDENTITY, Vec3::ZERO);
        for &(_, at, high) in &points {
            if (high - floor.dot(at)).abs() < near_m {
                square += Mat3::from_cols(at * at.x, at * at.y, at * at.z);
                sum += at * high;
            }
        }
        floor = square.inverse() * sum;
    }
    let mut tallest = vec![f32::NEG_INFINITY; PILOT_PIXELS];
    for (cell, at, high) in points {
        tallest[cell] = tallest[cell].max(high - floor.dot(at));
    }
    let scaled = |high: f32| (high / TALL_M).clamp(-0.5, 1.0);
    let seen = tallest.into_iter();
    seen.map(|high| if high.is_finite() { scaled(high) } else { 0.0 })
        .collect()
}

/// Every other row and column, the same from the left as from the right.
pub(super) fn for_pilot(picture: &[f32]) -> Vec<f32> {
    let width = DEPTH_PX.0 as usize;
    let rows = picture.chunks_exact(width).step_by(2);
    rows.flat_map(|row| {
        let (left, right) = row.split_at(width / 2);
        let left = left.iter().step_by(2);
        left.chain(right.iter().skip(1).step_by(2)).copied()
    })
    .collect()
}
