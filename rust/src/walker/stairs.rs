use super::*;

impl Walker {
    pub(super) fn climb(&mut self, wish: [f32; 3], body: &Body) {
        let Some(newest) = self.pictures.back().map(|p| p.0) else {
            return;
        };
        let agility = self.extras.agility.as_ref().filter(|_| self.agile);
        let Some(stairs) = agility.or(self.extras.stairs.as_ref()) else {
            return;
        };
        let full = if self.agile { NINJA_FULL } else { FULL };
        let [ahead, right_turn, right] = std::array::from_fn(|i| wish[i] * full[i]);
        let row = self.senses([ahead, -right, -right_turn], body);
        self.asked_mps = Vec2::new(ahead, -right);
        let mut seen = remember(&mut self.frames, row, FRAMES);
        for i in 0..STAIRS_PICTURES {
            let then = newest + 1e-3 - STAIRS_AGO_S * i as f32;
            let mut older = self.pictures.iter().rev();
            let picture = older.find(|p| p.0 <= then).unwrap_or(&self.pictures[0]);
            seen.extend(&picture.1);
        }
        self.last_action = stairs.run(seen);
        for action in &mut self.last_action {
            *action = action.clamp(-MOST, MOST);
        }
    }
}

/// Whether flat ground ahead of it lies a step higher or lower than flat ground nearer by. Heights
pub(super) fn sees_step(distances_m: &[f32], body: &Body) -> bool {
    let (width, height) = (DEPTH_PX.0 as usize, DEPTH_PX.1 as usize);
    let turn = body.view();
    let across = |i: usize, n: usize| (2 * i + 1) as f32 / n as f32 - 1.0;
    let place = |column: usize, row: usize| {
        let (x, y) = (across(column, width), across(row, height));
        let ray = Vec3::new(x * DEPTH_SPAN.0, -y * DEPTH_SPAN.1, -1.0);
        turn * (ray * distances_m[row * width + column] + Vec3::new(0.0, 0.0, -EYE_AHEAD_M))
    };
    // How far ahead, and how high.
    let mut flat = Vec::new();
    for column in 0..width {
        for row in 1..height {
            let (far, near) = (place(column, row - 1), place(column, row));
            let apart = near.z - far.z;
            if (near.y - far.y).abs() < 0.018
                && (0.02..0.2).contains(&apart)
                && near.x.abs() < 0.25
                && -near.z > STEP_FROM_M
                && -far.z < 0.9
            {
                flat.push((-(near.z + far.z) / 2.0, (near.y + far.y) / 2.0));
            }
        }
    }
    let middle = |from: f32, to: f32| {
        let inside = flat.iter().filter(|p| p.0 > from && p.0 <= to);
        let mut heights: Vec<f32> = inside.map(|p| p.1).collect();
        heights.sort_by(f32::total_cmp);
        (heights.len() >= 6).then(|| heights[heights.len() / 2])
    };
    (0..13).any(|i| {
        let edge = 0.25 + 0.05 * i as f32;
        let (near, far) = (middle(edge - 0.3, edge), middle(edge, edge + 0.3));
        near.zip(far).is_some_and(|(near, far)| {
            STEP_UP_M.contains(&(far - near)) || STEP_DOWN_M.contains(&(near - far))
        })
    })
}
