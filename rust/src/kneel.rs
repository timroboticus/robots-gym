//! Kneeling to pick a thing off the floor, by a fixed sequence instead of a network: the physicist's poses
//! (`docs/physics/cleaning-audit.md`, section 7, of the root repository), with the hand put where it should go by
//! working out the arm's angles from the body.

use engine::bevy::math::{Quat, Vec3};
use engine::bevy::prelude::Transform;
use framework::prelude::*;

use crate::skeleton::{Skeleton, smooth};

/// The weight over the front foot, the rear foot a step back onto its toes, the weight between the feet again, down
/// onto the knee and the arm out to the thing; the same backwards to stand up.
const SHIFT_S: f32 = 0.8;
const SWING_S: f32 = 0.5;
const SETTLE_S: f32 = 0.5;
const TO_KNEE_S: f32 = 1.5;
const REACH_S: f32 = 1.0;
/// Hip roll that puts the trunk over the front foot; the ankles roll back by most of it to keep the soles flat.
/// Extra bend of the rear knee in the middle of its step, to clear the floor.
const LIFT: f32 = 0.4;
/// The most that goes on a target for a load: about what the motors' peak torque bends them.
const BIAS_RAD: f32 = 0.6;
/// For a pick with the right hand, on the left knee; mirrored for the left. Front leg: hip pitch, knee, ankle
/// pitch; rear leg: knee, ankle pitch.
const TOP: ([f32; 3], [f32; 2]) = ([-0.4, 0.8, -0.3], [0.3, 0.5]);
const KNEE: ([f32; 3], [f32; 2]) = ([-1.898, 2.44, -0.39], [1.72, 0.5]);
/// Hip pitch, knee and ankle pitch of both legs when standing at least torque.
const STAND: [f32; 3] = [-0.4, 0.3, -0.05];
/// The rear hip's pitch that keeps its toes on the floor, from the top of the lunge to the knee
/// (`kneel_sequence.py` on our body).
const REAR_HIP: [f32; 11] = [
    0.699, 0.646, 0.596, 0.56, 0.522, 0.484, 0.443, 0.399, 0.351, 0.297, 0.242,
];
/// The right arm folded, and reaching to the floor from the knee: shoulder pitch, roll, yaw, elbow pitch, roll.
const FOLDED: [f32; 5] = [0.0, -0.15, 0.0, -1.2, 0.0];
const REACH: [f32; 5] = [-0.39, 0.26, 0.0, -0.94, 0.0];
/// How much a radian of the fingers off pointing down counts against a metre of the hand off its place.
const POINTING_M: f32 = 0.03;

/// What a side of the body is made of, by place among the joints.
#[derive(Clone)]
struct Side {
    /// Hip pitch, knee, ankle pitch, ankle roll and hip roll of the leg in front, then of the one behind.
    front: [usize; 5],
    rear: [usize; 5],
    /// Shoulder pitch, roll, yaw, elbow pitch and roll of the arm that picks, then of the other.
    arm: [usize; 5],
    other_arm: [usize; 5],
    /// Turns a right arm's angle into this one's.
    sign: f32,
    foot: usize,
    rear_foot: usize,
    /// The rear knee's pad.
    pad: usize,
    palm: usize,
    /// Between the pads, in the frame of the palm.
    grip: Vec3,
}

/// What is on the floor.
#[derive(Clone, Copy, PartialEq)]
enum Support {
    Feet,
    FrontFoot,
    /// The front foot and the rear toes.
    Lunge,
    /// The front foot and the rear knee.
    Knee,
}

#[derive(Clone, Copy, PartialEq)]
enum Stage {
    Idle,
    Down,
    Up,
}

/// The program that kneels.
#[derive(Clone)]
pub struct Kneeler {
    skeleton: Skeleton,
    sides: [Side; 2],
    start: Vec<f32>,
    ends: Vec<(f32, f32)>,
    /// Of the motors, N·m per radian.
    stiffness: Vec<f32>,
    stage: Stage,
    since_s: f32,
    left: bool,
    /// The thing, in the frame of the front foot.
    thing: Vec3,
    reach: [f32; 5],
    /// Where the joints were when the stage began.
    from: Vec<f32>,
    /// Up in the frame of the front foot, flat on the floor.
    foot_up: Vec3,
    bias: Vec<f32>,
    last_s: f32,
}

impl Kneeler {
    /// `joints` are the names of the joints that the program moves, `start` and `ends` their angles; `pads` the
    /// fixed and moving pad of the left and right gripper, as [`crate::walker::HandJoint::pads`] has them.
    pub fn new(
        body: &Link,
        additions: &[Addition],
        joints: &[String],
        start: Vec<f32>,
        ends: Vec<(f32, f32)>,
        stiffness: Vec<f32>,
        pads: [&[(String, Vec3); 2]; 2],
    ) -> Option<Self> {
        let skeleton = Skeleton::new(body, additions, joints);
        let place = |name: String| joints.iter().position(|j| *j == format!("{name}_joint"));
        let side = |hand: &str, front: &str, rear: &str, pads: &[(String, Vec3); 2]| {
            let leg = |side: &str| -> Option<[usize; 5]> {
                Some([
                    place(format!("leg_{side}_hip_pitch"))?,
                    place(format!("leg_{side}_knee_pitch"))?,
                    place(format!("leg_{side}_ankle_pitch"))?,
                    place(format!("leg_{side}_ankle_roll"))?,
                    place(format!("leg_{side}_hip_roll"))?,
                ])
            };
            let arm = |side: &str| -> Option<[usize; 5]> {
                let parts = [
                    "shoulder_pitch",
                    "shoulder_roll",
                    "shoulder_yaw",
                    "elbow_pitch",
                    "elbow_roll",
                ];
                let found: Vec<usize> = parts
                    .iter()
                    .map(|p| place(format!("arm_{side}_{p}")))
                    .collect::<Option<_>>()?;
                found.try_into().ok()
            };
            let other = if hand == "left" { "right" } else { "left" };
            Some(Side {
                front: leg(front)?,
                rear: leg(rear)?,
                arm: arm(hand)?,
                other_arm: arm(other)?,
                sign: if hand == "left" { -1.0 } else { 1.0 },
                foot: skeleton.link(&format!("leg_{front}_ankle_roll"))?,
                rear_foot: skeleton.link(&format!("leg_{rear}_ankle_roll"))?,
                pad: skeleton.link(&format!("knee_{rear}_pad"))?,
                palm: skeleton.link(&pads[0].0)?,
                // With the jaw at 0 its frame is the palm's.
                grip: (pads[0].1 + pads[1].1) / 2.0,
            })
        };
        let sides = [
            side("right", "right", "left", pads[1])?,
            side("left", "left", "right", pads[0])?,
        ];
        Some(Self {
            skeleton,
            sides,
            from: start.clone(),
            bias: vec![0.0; start.len()],
            start,
            ends,
            stiffness,
            stage: Stage::Idle,
            since_s: 0.0,
            left: false,
            thing: Vec3::ZERO,
            reach: REACH,
            foot_up: Vec3::Y,
            last_s: 0.0,
        })
    }

    pub fn idle(&mut self) {
        self.stage = Stage::Idle;
    }

    fn side(&self) -> &Side {
        &self.sides[usize::from(self.left)]
    }

    /// The angles of the joints for now. `up` is the direction up and `turn` the turning of the trunk as it measures
    /// them (x right, y up, z back), `wish` what the operator asks: whether to be down, and where the thing is from
    /// the trunk's origin, ahead, left and up as the trunk is turned.
    pub fn angles(
        &mut self,
        angles: &[f32],
        up: Vec3,
        turn: Vec3,
        wish: [f32; 4],
        now: f32,
    ) -> Vec<f32> {
        let [down, ahead, left, high] = wish;
        if self.stage == Stage::Idle {
            self.begin(angles, up, Vec3::new(-left, high, -ahead), now);
        }
        if self.stage == Stage::Down && down <= 0.0 {
            self.stage = Stage::Up;
            self.since_s = now;
            self.from = angles.to_vec();
        }
        let (mut wanted, support) = self.plan(now - self.since_s);
        let both_flat = support == Support::Feet;
        let planned = self.skeleton.pose(&wanted);
        let flat_up = planned[self.side().foot].rotation * self.foot_up;
        let side = self.side();
        let contacts: Vec<(usize, f32)> = match support {
            Support::Feet => vec![(side.foot, 1.0), (side.rear_foot, 1.0)],
            Support::FrontFoot => vec![(side.foot, 1.0)],
            Support::Lunge => vec![(side.foot, 0.6), (side.rear_foot, 0.4)],
            Support::Knee => vec![(side.foot, 0.4), (side.pad, 0.6)],
        };
        let holding = self
            .skeleton
            .holding(&planned, flat_up, &contacts, wanted.len());
        self.balance(&mut wanted, angles, both_flat, up, turn);
        for (j, want) in wanted.iter_mut().enumerate() {
            *want += (holding[j] / self.stiffness[j]).clamp(-BIAS_RAD, BIAS_RAD);
        }
        // The motors are soft springs: a load bends them a lot. What is still missing goes on the target, a little
        // at a time.
        let dt = (now - self.last_s).clamp(0.0, 0.1);
        self.last_s = now;
        let gain = 3.0;
        for ((bias, want), at) in self.bias.iter_mut().zip(&wanted).zip(angles) {
            *bias = (*bias + gain * dt * (want - at)).clamp(-BIAS_RAD, BIAS_RAD);
        }
        wanted.iter().zip(&self.bias).map(|(w, b)| w + b).collect()
    }

    /// The joints' angles a time into the stage, and whether both soles are flat on the floor.
    fn plan(&mut self, t: f32) -> (Vec<f32>, Support) {
        let ends = [SHIFT_S, SWING_S, SETTLE_S, TO_KNEE_S];
        let mut phase = 0;
        let mut u = t;
        let order: Vec<f32> = if self.stage == Stage::Up {
            std::iter::once(REACH_S)
                .chain(ends.iter().rev().copied())
                .collect()
        } else {
            ends.to_vec()
        };
        while phase < order.len() && u >= order[phase] {
            u -= order[phase];
            phase += 1;
        }
        let share = if phase < order.len() {
            u / order[phase]
        } else {
            1.0
        };
        if self.stage == Stage::Down {
            match phase {
                0 => (
                    self.blend(&self.from, &self.standing(1.0), share),
                    Support::Feet,
                ),
                1 => (self.swing(share), Support::FrontFoot),
                2 => (
                    self.blend(&self.lunge(1.0), &self.lunge(0.0), share),
                    Support::Lunge,
                ),
                3 => (self.kneeling(share, FOLDED), Support::Lunge),
                _ => {
                    let reach = smooth(u / REACH_S);
                    let mut wanted = self.kneeling(1.0, FOLDED);
                    self.reach = self.solve(&wanted);
                    let side = self.side();
                    for (i, &j) in side.arm.iter().enumerate() {
                        let folded = side.sign * FOLDED[i];
                        wanted[j] = folded + reach * (self.reach[i] - folded);
                    }
                    (wanted, Support::Knee)
                }
            }
        } else {
            match phase {
                0 => (
                    self.blend(&self.from, &self.kneeling(1.0, FOLDED), share),
                    Support::Knee,
                ),
                1 => (self.kneeling(1.0 - share, FOLDED), Support::Lunge),
                2 => (
                    self.blend(&self.lunge(0.0), &self.lunge(1.0), share),
                    Support::Lunge,
                ),
                3 => (self.swing(1.0 - share), Support::FrontFoot),
                4 => (
                    self.blend(&self.standing(1.0), &self.standing(0.0), share),
                    Support::Feet,
                ),
                _ => (self.standing(0.0), Support::Feet),
            }
        }
    }

    /// Nudges the ankles so that the trunk tilts as it would with the front sole flat.
    /// Nudges the ankles so that the centre of mass is where it would be, over the front foot, if the body had
    /// the planned angles and that foot were flat.
    fn balance(&self, wanted: &mut [f32], angles: &[f32], both_flat: bool, up: Vec3, turn: Vec3) {
        let side = self.side();
        let offset = |poses: &[Transform], up: Vec3| {
            let level = Quat::from_rotation_arc(up.normalize(), Vec3::Y);
            level * (self.skeleton.mass_centre(poses) - poses[side.foot].translation)
        };
        let planned = self.skeleton.pose(wanted);
        let flat_up = planned[side.foot].rotation * self.foot_up;
        let measured = self.skeleton.pose(angles);
        let level = Quat::from_rotation_arc(up.normalize(), Vec3::Y);
        let now = offset(&measured, up);
        let off = now - offset(&planned, flat_up);
        let off = Vec3::new(off.x, 0.0, off.z);
        // Turning the body by this about the foot takes the centre back to its place.
        let back = off.cross(Vec3::Y) / now.y.max(0.1);
        let mut joints = vec![side.front[2], side.front[3]];
        if both_flat {
            joints.extend([side.rear[2], side.rear[3]]);
        }
        for j in joints {
            let Some(axis) = self.skeleton.axis(&planned, j) else {
                continue;
            };
            let axis = level * axis;
            let nudge = -1.5 * axis.dot(back) + 0.3 * axis.dot(level * turn);
            let (low, high) = self.ends[j];
            wanted[j] = (wanted[j] + nudge).clamp(low, high);
        }
        // And the hips keep the trunk as upright as planned: it is tilted by minus this.
        let tilted = flat_up.normalize().cross(up.normalize());
        let mut hips = vec![side.front[0], side.front[4]];
        if both_flat {
            hips.extend([side.rear[0], side.rear[4]]);
        }
        for j in hips {
            let Some(axis) = self.skeleton.axis(&planned, j) else {
                continue;
            };
            let nudge = -axis.dot(tilted) + 0.1 * axis.dot(turn);
            let (low, high) = self.ends[j];
            wanted[j] = (wanted[j] + nudge).clamp(low, high);
        }
    }

    fn begin(&mut self, angles: &[f32], up: Vec3, thing: Vec3, now: f32) {
        self.left = thing.x < 0.0;
        // From the trunk as it is turned to the trunk as it is tilted.
        let level = Quat::from_rotation_arc(Vec3::Y, up.normalize());
        let foot = self.skeleton.pose(angles)[self.side().foot];
        self.thing = foot
            .compute_affine()
            .inverse()
            .transform_point3(level * thing);
        self.foot_up = foot.rotation.inverse() * up.normalize();
        self.reach = std::array::from_fn(|i| self.side().sign * REACH[i]);
        self.stage = Stage::Down;
        self.bias.fill(0.0);
        self.last_s = now;
        self.since_s = now;
        self.from = angles.to_vec();
    }

    /// Standing, arms folded, with a share of the lean over the front foot.
    fn standing(&self, over: f32) -> Vec<f32> {
        let mut out = self.kneeling(0.0, FOLDED);
        let side = self.side();
        for leg in [side.front, side.rear] {
            for i in 0..3 {
                out[leg[i]] = STAND[i];
            }
        }
        self.lean(&mut out, over);
        out
    }

    fn lean(&self, out: &mut [f32], over: f32) {
        let side = self.side();
        let toward = side.sign * 0.15 * over;
        for leg in [side.front, side.rear] {
            out[leg[4]] += toward;
            out[leg[3]] -= 0.8 * toward;
        }
    }

    /// At the top of the lunge, with a share of the lean over the front foot.
    fn lunge(&self, over: f32) -> Vec<f32> {
        let mut out = self.kneeling(0.0, FOLDED);
        self.lean(&mut out, over);
        out
    }

    /// The rear foot from beside the front one (0) to its place behind (1).
    fn swing(&self, share: f32) -> Vec<f32> {
        let mut out = self.blend(&self.standing(1.0), &self.lunge(1.0), share);
        let knee = self.side().rear[1];
        out[knee] += LIFT * (std::f32::consts::PI * share.clamp(0.0, 1.0)).sin();
        out
    }

    /// Along the physicist's way from the top of the lunge (0) onto the knee (1), with the arms as given.
    fn kneeling(&self, share: f32, arm: [f32; 5]) -> Vec<f32> {
        let s = smooth(share);
        let side = self.side();
        let mut out = self.start.clone();
        for i in 0..3 {
            out[side.front[i]] = TOP.0[i] + s * (KNEE.0[i] - TOP.0[i]);
        }
        out[side.rear[1]] = TOP.1[0] + s * (KNEE.1[0] - TOP.1[0]);
        out[side.rear[2]] = TOP.1[1] + s * (KNEE.1[1] - TOP.1[1]);
        let at = s * (REAR_HIP.len() - 1) as f32;
        let i = (at as usize).min(REAR_HIP.len() - 2);
        out[side.rear[0]] = REAR_HIP[i] + (at - i as f32) * (REAR_HIP[i + 1] - REAR_HIP[i]);
        for (k, (&j, &o)) in side.arm.iter().zip(&side.other_arm).enumerate() {
            out[j] = side.sign * arm[k];
            out[o] = -side.sign * FOLDED[k];
        }
        out
    }

    fn blend(&self, from: &[f32], to: &[f32], share: f32) -> Vec<f32> {
        let s = smooth(share);
        from.iter().zip(to).map(|(a, b)| a + s * (b - a)).collect()
    }

    /// The arm's angles that bring the hand to the thing, pointing down, for the rest of the body as in `angles`.
    fn solve(&self, angles: &[f32]) -> [f32; 5] {
        let side = self.side().clone();
        let mut q = angles.to_vec();
        for (i, &j) in side.arm.iter().enumerate() {
            q[j] = self.reach[i];
        }
        let miss = |q: &[f32]| -> [f32; 5] {
            let poses = self.skeleton.pose(q);
            let foot = poses[side.foot].compute_affine().inverse();
            let palm = poses[side.palm];
            let hand = foot.transform_point3(palm.transform_point(side.grip));
            let fingers = foot
                .transform_vector3(palm.rotation * Vec3::NEG_Y)
                .normalize();
            let off = hand - self.thing;
            let down = fingers.cross(Vec3::NEG_Y) * POINTING_M;
            [off.x, off.y, off.z, down.x, down.z]
        };
        for _ in 0..20 {
            let now = miss(&q);
            let columns: Vec<[f32; 5]> = side
                .arm
                .iter()
                .map(|&j| {
                    let mut moved = q.clone();
                    moved[j] += 1e-3;
                    let then = miss(&moved);
                    std::array::from_fn(|r| (then[r] - now[r]) / 1e-3)
                })
                .collect();
            // Damped least squares: (JᵀJ + λI) dq = -Jᵀ e.
            let mut square = [[0.0f32; 5]; 5];
            let mut right = [0.0f32; 5];
            for a in 0..5 {
                for b in 0..5 {
                    square[a][b] = (0..5).map(|r| columns[a][r] * columns[b][r]).sum();
                }
                square[a][a] += 1e-4;
                right[a] = -(0..5).map(|r| columns[a][r] * now[r]).sum::<f32>();
            }
            let step = solve5(square, right);
            for (i, &j) in side.arm.iter().enumerate() {
                let (low, high) = self.ends[j];
                q[j] = (q[j] + step[i].clamp(-0.2, 0.2)).clamp(low, high);
            }
        }
        std::array::from_fn(|i| q[side.arm[i]])
    }
}

/// Gaussian elimination with partial pivoting.
fn solve5(mut a: [[f32; 5]; 5], mut b: [f32; 5]) -> [f32; 5] {
    for col in 0..5 {
        let pivot = (col..5)
            .max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))
            .unwrap_or(col);
        a.swap(col, pivot);
        b.swap(col, pivot);
        if a[col][col].abs() < 1e-9 {
            continue;
        }
        for row in col + 1..5 {
            let f = a[row][col] / a[col][col];
            for k in col..5 {
                a[row][k] -= f * a[col][k];
            }
            b[row] -= f * b[col];
        }
    }
    let mut x = [0.0f32; 5];
    for row in (0..5).rev() {
        let rest: f32 = (row + 1..5).map(|k| a[row][k] * x[k]).sum();
        x[row] = if a[row][row].abs() < 1e-9 {
            0.0
        } else {
            (b[row] - rest) / a[row][row]
        };
    }
    x
}
