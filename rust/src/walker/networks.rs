use super::*;

impl Walker {
    pub(super) fn walk(&mut self, wish: [f32; 3], body: &Body) {
        // The pilot that roams learned with the designers' policy alone.
        let legs = self.extras.legs.as_ref().filter(|_| !self.roams);
        let full = if legs.is_some() { LEGS_FULL } else { FULL };
        let [mut ahead, right_turn, right] = std::array::from_fn(|i| wish[i] * full[i]);
        if legs.is_none() && right_turn.abs() > 0.1 && ahead.abs() < TURNING_MPS {
            ahead = TURNING_MPS.copysign(ahead);
        }
        self.asked_mps = Vec2::new(ahead, -right);
        self.asked_turn = -right_turn;
        // It falls if asked for more than it knows.
        let known = ahead.clamp(-FULL[0], FULL[0]);
        let mut seen = vec![known, -right, -right_turn];
        seen.extend(body.gyro);
        seen.extend(body.up.map(|u| -u));
        seen.extend(&body.angles);
        seen.extend(&body.speeds);
        seen.extend(&self.last_action);
        let mut action = self.network.run(seen);
        if let Some(legs) = legs {
            let row = self.senses([ahead, -right, -right_turn], body);
            let more = legs.run(remember(&mut self.frames, row, FRAMES));
            action.iter_mut().zip(more).for_each(|(a, m)| *a += m);
        } else {
            self.frames.clear();
        }
        self.last_action = action;
    }

    /// A row of what the networks that climb and correct the walk remember.
    pub(super) fn senses(&self, wish: [f32; 3], body: &Body) -> Vec<f32> {
        let mut row = wish.to_vec();
        row.extend(body.gyro);
        row.extend(body.up.map(|u| -u));
        row.extend(&body.angles);
        row.extend(body.speeds.iter().map(|s| s * 0.05));
        // Walking leaves far larger ones behind.
        row.extend(self.last_action.iter().map(|a| a.clamp(-MOST, MOST)));
        row
    }

    /// As getting up the open way, and then where the hand should go and whether to be down.
    pub(super) fn kneel(&mut self, body: &Body, now: f32) {
        let Some(kneel) = &self.extras.kneel else {
            let Some(kneeler) = &mut self.kneeler else {
                return;
            };
            let angles: Vec<f32> = body
                .angles
                .iter()
                .zip(&self.joints)
                .map(|(a, j)| a + j.start)
                .collect();
            let trunk = |[ahead, left, up]: [f32; 3]| Vec3::new(-left, up, -ahead);
            let wanted = kneeler.angles(
                &angles,
                trunk(body.up),
                trunk(body.gyro),
                self.kneel_wish,
                now,
            );
            self.last_action = wanted
                .iter()
                .zip(&self.joints)
                .map(|(a, j)| (a - j.start) / GETUP_RAD)
                .collect();
            return;
        };
        let mut row = body.up.to_vec();
        row.extend(body.gyro.map(|w| w * 0.25));
        row.extend(&body.angles);
        row.extend(body.speeds.iter().map(|s| s * 0.05));
        row.extend(&self.last_action);
        let mut seen = remember(&mut self.frames, row, FRAMES);
        seen.extend((0..WAYS).map(|way| f32::from(way == 0)));
        let [down, ahead, left, up] = self.kneel_wish;
        seen.extend([ahead, left, up, f32::from(down > 0.0)]);
        self.last_action = kneel.run(seen);
        for action in &mut self.last_action {
            *action = action.clamp(-6.0, 6.0);
        }
    }

    pub(super) fn stand(&mut self, body: &Body, now: f32) {
        let Some(stance) = &mut self.stance else {
            return;
        };
        let [still, step] = self.stance_wish;
        let [_, ahead, left, up] = self.kneel_wish;
        // A network steps for as long as the operator holds the number up; the program starts anew after it.
        if let Some(network) = &self.extras.step {
            if step > 0.0 {
                // It begins as it practised, without what the program last did.
                if !self.stepped {
                    self.frames.clear();
                    self.last_action.iter_mut().for_each(|a| *a = 0.0);
                }
                self.stepped = true;
                stance.idle();
                let mut row = body.up.to_vec();
                row.extend(body.gyro.map(|w| w * 0.25));
                row.extend(&body.angles);
                row.extend(body.speeds.iter().map(|s| s * 0.05));
                row.extend(&self.last_action);
                let mut seen = remember(&mut self.frames, row, FRAMES);
                seen.extend((0..WAYS).map(|way| f32::from(way == 0)));
                seen.extend([ahead, left, up, 1.0]);
                self.last_action = network.run(seen);
                for action in &mut self.last_action {
                    *action = action.clamp(-6.0, 6.0);
                }
                return;
            }
            self.stepped = false;
        }
        let stepping = step > 0.0 && !self.stepped;
        self.stepped = step > 0.0;
        let wish = Wish {
            reach: (still > 0.5).then_some(Vec3::new(-left, up, -ahead)),
            lean: still >= 1.0,
            step: stepping.then_some((Vec2::new(-left, -ahead), up)),
        };
        let angles: Vec<f32> = body
            .angles
            .iter()
            .zip(&self.joints)
            .map(|(a, j)| a + j.start)
            .collect();
        let trunk = |[ahead, left, up]: [f32; 3]| Vec3::new(-left, up, -ahead);
        let mut wanted = stance.angles(&angles, trunk(body.up), trunk(body.gyro), &wish, now);
        if wanted.iter().any(|a| !a.is_finite()) {
            wanted = angles.clone();
        }
        self.last_action = wanted
            .iter()
            .zip(&self.joints)
            .map(|(a, j)| (a - j.start) / GETUP_RAD)
            .collect();
    }

    pub(super) fn get_up(&mut self, body: &Body) {
        let Some(getup) = &self.extras.getup else {
            return;
        };
        let mut row = body.up.to_vec();
        row.extend(body.gyro.map(|w| w * 0.25));
        row.extend(&body.angles);
        row.extend(body.speeds.iter().map(|s| s * 0.05));
        row.extend(&self.last_action);
        let mut seen = remember(&mut self.frames, row, FRAMES);
        seen.extend((0..WAYS).map(|way| f32::from(way == self.tries % WAYS)));
        self.last_action = getup.run(seen);
        for action in &mut self.last_action {
            *action = action.clamp(-6.0, 6.0);
        }
    }
}
