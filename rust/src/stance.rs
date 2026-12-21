//! Standing still with the feet in place, balanced by the ankles and hips: reaching with a hand, leaning and bending
//! the knees to reach further, and short steps of a set length.

use engine::bevy::math::{Quat, Vec2, Vec3};
use engine::bevy::prelude::Transform;

use crate::arm::{Arm, Grip};
use crate::skeleton::{Skeleton, smooth};

/// How long the trunk takes to lean, and an arm at most to turn a radian.
const MOVE_S: f32 = 1.5;
const ARM_RAD_S: f32 = 1.5;
/// How far the trunk may lean forward, the knees lower it and the centre of mass move toward the hand's target.
const LEANS: [f32; 5] = [0.0, 0.1, 0.2, 0.3, 0.4];
const DROPS_M: [f32; 3] = [0.0, 0.03, 0.06];
const SHIFTS_M: [f32; 2] = [0.0, 0.02];
/// Turns of the trunk at the hips, toward a hand target to the side.
const TURNS: [f32; 3] = [0.0, 0.1, 0.2];
/// The share of the motors' steady torque that a posture may ask of the legs.
const STRAIN: f32 = 0.7;
/// A target that jumps this far in a step is a new one.
const MOVED_M: f32 = 0.05;
/// Left arms held out, to start the search for a way of reaching from: shoulder pitch, roll, yaw, elbow pitch
/// and roll. Mirrored for the right.
const SEEDS: [[f32; 5]; 3] = [
    [-1.0, 0.3, 0.4, 1.2, 0.0],
    [-1.4, 0.2, 0.0, 0.6, 0.0],
    [-0.6, 0.0, 0.0, 1.5, 0.0],
];
/// Close enough to the target.
const NEAR_M: f32 = 0.01;
/// A step: the weight onto the foot that stays, the other foot up, across and down, the weight back between them.
const SHIFT_S: f32 = 1.0;
const SWING_S: f32 = 0.6;
const LIFT_M: f32 = 0.03;
const ROLL: f32 = 0.15;
const INWARD_M: f32 = 0.015;
/// The ankles' angle per radian that the body would have to turn about the feet to bring the centre of mass back,
/// and per radian a second that the trunk turns; the same for the hips and the trunk's tilt.
const ANKLE: (f32, f32) = (3.5, 0.6);
const HIP: (f32, f32) = (3.0, 0.3);
/// The motors' slow help with a load, a share a second, and at most that.
const HELP_GAIN: f32 = 0.3;
const HELP_RAD: f32 = 0.6;

/// How the trunk stands over the feet.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Posture {
    lean: f32,
    drop_m: f32,
    turn: f32,
    /// Of the centre of mass from the middle between the feet, in the ground's frame.
    shift_m: Vec2,
}

impl Posture {
    fn toward(self, other: Self, share: f32) -> Self {
        let s = smooth(share);
        Self {
            lean: self.lean + s * (other.lean - self.lean),
            drop_m: self.drop_m + s * (other.drop_m - self.drop_m),
            turn: self.turn + s * (other.turn - self.turn),
            shift_m: self.shift_m + s * (other.shift_m - self.shift_m),
        }
    }
}

/// A side of the body, by place among the joints: hip roll, yaw, pitch, knee, ankle pitch and roll; the arm's five.
#[derive(Clone)]
struct Limb {
    leg: [usize; 6],
    foot: usize,
    arm: [usize; 5],
}

#[derive(Clone, Copy)]
struct Step {
    /// Which foot goes first: 0 left, 1 right.
    first: usize,
    /// Where both feet end, in the ground's frame of now: across (x right, z back) and turned.
    by_m: Vec2,
    turn: f32,
    since_s: f32,
}

/// The program that stands.
#[derive(Clone)]
pub struct Stance {
    skeleton: Skeleton,
    sides: [Limb; 2],
    arms: Vec<Arm>,
    ends: Vec<(f32, f32)>,
    stiffness: Vec<f32>,
    torque_nm: Vec<f32>,
    active: bool,
    /// The ground's frame: on the floor between the feet, turned as the trunk was when it began. The feet and the
    /// trunk as they were then.
    feet: [Transform; 2],
    trunk: Transform,
    posture: Posture,
    from: Posture,
    goal: Posture,
    since_s: f32,
    /// The hand's target in the ground's frame, and the hand that reaches.
    target: Option<(Vec3, usize)>,
    reaching: Option<Vec<f32>>,
    wished: Option<Vec3>,
    arm_angles: Vec<f32>,
    held_arms: Vec<f32>,
    step: Option<Step>,
    help: Vec<f32>,
    last_s: f32,
    /// The legs' angles of the last plan, to start the next one from.
    seed: Vec<f32>,
}

/// What the operator asks.
pub struct Wish {
    /// From the trunk's origin, as the trunk is turned: x right, y up, z back.
    pub reach: Option<Vec3>,
    pub lean: bool,
    /// Across (x right, z back) and turned, for a step.
    pub step: Option<(Vec2, f32)>,
}

impl Stance {
    /// `joints` are the names of the joints that the program moves; `arms` as `describe` has them, left first.
    pub fn new(
        skeleton: Skeleton,
        joints: &[String],
        arms: Vec<Arm>,
        ends: Vec<(f32, f32)>,
        stiffness: Vec<f32>,
        torque_nm: Vec<f32>,
    ) -> Option<Self> {
        let place = |name: String| joints.iter().position(|j| *j == format!("{name}_joint"));
        let limb = |side: &str| -> Option<Limb> {
            let leg = [
                "hip_roll",
                "hip_yaw",
                "hip_pitch",
                "knee_pitch",
                "ankle_pitch",
                "ankle_roll",
            ]
            .map(|p| place(format!("leg_{side}_{p}")));
            let arm = [
                "shoulder_pitch",
                "shoulder_roll",
                "shoulder_yaw",
                "elbow_pitch",
                "elbow_roll",
            ]
            .map(|p| place(format!("arm_{side}_{p}")));
            Some(Limb {
                leg: leg
                    .into_iter()
                    .collect::<Option<Vec<_>>>()?
                    .try_into()
                    .ok()?,
                foot: skeleton.link(&format!("leg_{side}_ankle_roll"))?,
                arm: arm
                    .into_iter()
                    .collect::<Option<Vec<_>>>()?
                    .try_into()
                    .ok()?,
            })
        };
        let sides = [limb("left")?, limb("right")?];
        if arms.len() != 2 {
            return None;
        }
        let count = ends.len();
        Some(Self {
            skeleton,
            sides,
            arms,
            ends,
            stiffness,
            torque_nm,
            active: false,
            feet: [Transform::IDENTITY; 2],
            trunk: Transform::IDENTITY,
            posture: Posture::default(),
            from: Posture::default(),
            goal: Posture::default(),
            since_s: 0.0,
            target: None,
            reaching: None,
            wished: None,
            arm_angles: vec![0.0; 10],
            held_arms: vec![0.0; 10],
            step: None,
            help: vec![0.0; count],
            last_s: 0.0,
            seed: vec![0.0; count],
        })
    }

    pub fn idle(&mut self) {
        self.active = false;
    }

    /// Whether it stands as it began, with no step or lean under way.
    pub fn settled(&self, now: f32) -> bool {
        self.step.is_none()
            && self.goal == Posture::default()
            && now - self.since_s > MOVE_S
            && self.reaching.is_none()
    }

    /// The angles of the joints for now. `up` and `turn` as the trunk measures them (x right, y up, z back).
    /// `arms` are the angles the arms are told by the operator, if the program doesn't move them.
    pub fn angles(
        &mut self,
        angles: &[f32],
        up: Vec3,
        turn: Vec3,
        wish: &Wish,
        now: f32,
    ) -> Vec<f32> {
        if !self.active {
            self.begin(angles, up, now);
        }
        let measured = self.measured_trunk(angles);
        self.follow(wish, measured, now);
        self.posture = self.from.toward(self.goal, (now - self.since_s) / MOVE_S);
        let mut q = angles.to_vec();
        for (k, side) in self.sides.iter().enumerate() {
            for (i, &j) in side.arm.iter().enumerate() {
                q[j] = self.arm_angles[5 * k + i];
            }
        }
        for side in &self.sides {
            for &j in &side.leg {
                q[j] = self.seed[j];
            }
        }
        let (feet, weights) = self.feet_now(now);
        let trunk = self.posture(&mut q, self.posture, &feet, &weights);
        for side in &self.sides {
            for &j in &side.leg {
                self.seed[j] = q[j];
            }
        }
        if let Some(reaching) = self.reaching.clone() {
            let (target, hand) = self.target.expect("reaching has a target");
            let arm = &self.arms[hand];
            let side = &self.sides[hand];
            // Where the trunk is, not where it should be: the arm makes up for what the legs miss.
            let goal = self.grip_goal(measured, target);
            // From the last solution, so that it doesn't jump between ways of reaching.
            let mut solved = arm.reach(&reaching, goal);
            // The search can fail where the hand can't point down at all.
            let miss = |angles: &[f32]| arm.grip(angles).at_m.distance(goal.at_m);
            // Where the hand can't point down at the place, the search wanders: keep what is no worse.
            if solved.iter().any(|a| !a.is_finite()) || miss(&solved) > miss(&reaching) {
                solved = reaching;
            }
            let most = ARM_RAD_S * (now - self.last_s).clamp(0.0, 0.1);
            for (i, &j) in side.arm.iter().enumerate() {
                let by = (solved[i] - self.arm_angles[5 * hand + i]).clamp(-most, most);
                self.arm_angles[5 * hand + i] += by;
                q[j] = self.arm_angles[5 * hand + i];
            }
            self.reaching = Some(solved);
        } else {
            let most = ARM_RAD_S * (now - self.last_s).clamp(0.0, 0.1);
            for (k, side) in self.sides.iter().enumerate() {
                for (i, &j) in side.arm.iter().enumerate() {
                    let at = &mut self.arm_angles[5 * k + i];
                    *at += (self.held_arms[5 * k + i] - *at).clamp(-most, most);
                    q[j] = *at;
                }
            }
        }
        self.steady(&mut q, angles, trunk, &feet, &weights, up, turn, now);
        q
    }

    fn begin(&mut self, angles: &[f32], up: Vec3, now: f32) {
        let poses = self.skeleton.pose(angles);
        let level = Quat::from_rotation_arc(up.normalize(), Vec3::Y);
        let feet = self.sides.clone().map(|s| level_pose(level, poses[s.foot]));
        let middle = (feet[0].translation + feet[1].translation) / 2.0;
        let shift = Transform::from_translation(-middle);
        self.feet = feet.map(|f| shift * f);
        self.trunk = shift * Transform::from_rotation(level);
        self.posture = Posture::default();
        self.from = Posture::default();
        self.goal = Posture::default();
        self.since_s = now - MOVE_S;
        self.target = None;
        self.reaching = None;
        self.wished = None;
        self.step = None;
        for (k, side) in self.sides.iter().enumerate() {
            for (i, &j) in side.arm.iter().enumerate() {
                self.arm_angles[5 * k + i] = angles[j];
                self.held_arms[5 * k + i] = angles[j];
            }
        }
        self.seed = angles.to_vec();
        self.help.fill(0.0);
        self.last_s = now;
        self.active = true;
    }

    /// The trunk in the ground's frame, from the joints' angles and the feet.
    fn measured_trunk(&self, angles: &[f32]) -> Transform {
        let poses = self.skeleton.pose(angles);
        let foot = &self.sides[0];
        Transform::from_matrix(self.feet[0].to_matrix() * poses[foot.foot].to_matrix().inverse())
    }

    fn follow(&mut self, wish: &Wish, trunk: Transform, now: f32) {
        if let Some((by, turn)) = wish.step
            && self.step.is_none()
            && self.reaching.is_none()
        {
            self.step = Some(Step {
                // The foot on the side it goes leaves first.
                first: usize::from(by.x > 0.0 || (by.x == 0.0 && turn < 0.0)),
                by_m: by,
                turn,
                since_s: now,
            });
        }
        let Some(reach) = wish.reach else {
            self.wished = None;
            if self.reaching.take().is_some() || self.target.take().is_some() {
                self.set_goal(Posture::default(), now);
            }
            return;
        };
        if self.step.is_some() {
            return;
        }
        // The operator measures from the trunk as it is now; the target stays where it is on the floor.
        let heading = flat_turn(trunk.rotation);
        let target = trunk.translation + heading * reach;
        // The hand on the target's side of the feet, and a new plan only when the operator moves the target: the
        // place worked out from the joints drifts a little as the trunk moves.
        let hand = self.target.map_or(usize::from(target.x > 0.0), |(_, h)| h);
        // The operator works the place out again every step from where the trunk is, which drifts as the trunk
        // leans: only a jump is a new place.
        let jumped = self.wished.is_none_or(|old| old.distance(reach) > MOVED_M);
        self.wished = Some(reach);
        if self.target.is_none() || jumped {
            self.target = Some((target, hand));
            let best = self.choose(target, hand, wish.lean);
            self.reaching = Some(best.1);
            self.set_goal(best.0, now);
        }
    }

    fn set_goal(&mut self, goal: Posture, now: f32) {
        self.from = self.posture;
        self.goal = goal;
        self.since_s = now;
    }

    /// The posture, among those that hold the feet flat within the motors' steady torque, that brings the hand to
    /// the target with the least lean, or else nearest.
    fn choose(&self, target: Vec3, hand: usize, lean: bool) -> (Posture, Vec<f32>) {
        let toward = {
            let flat = Vec2::new(target.x, target.z);
            flat.normalize_or_zero()
        };
        let side = if hand == 0 { -1.0 } else { 1.0 };
        let mut best: Option<(f32, Posture, Vec<f32>)> = None;
        let mut q = self.seed.clone();
        for (k, limb) in self.sides.iter().enumerate() {
            for (i, &j) in limb.arm.iter().enumerate() {
                q[j] = self.arm_angles[5 * k + i];
            }
        }
        let options: Vec<Posture> = if lean {
            let mut all = Vec::new();
            for &lean in &LEANS {
                for &drop_m in &DROPS_M {
                    for &shift in &SHIFTS_M {
                        for &turn in &TURNS {
                            all.push(Posture {
                                lean,
                                drop_m,
                                // Toward the hand's side: the trunk turns that way about up.
                                turn: -side * turn,
                                shift_m: toward * shift,
                            });
                        }
                    }
                }
            }
            all
        } else {
            vec![Posture::default()]
        };
        let weights = [1.0, 1.0];
        for posture in options {
            let mut q = q.clone();
            let trunk = self.posture(&mut q, posture, &self.feet, &weights);
            let arm = &self.arms[hand];
            let limb = &self.sides[hand];
            let goal = self.grip_goal(trunk, target);
            // The search finds the nearest way of reaching: start it from the arm as it is and from arms held out.
            let mut seeds: Vec<Vec<f32>> = vec![limb.arm.iter().map(|&j| q[j]).collect()];
            let mirror = if hand == 0 { 1.0 } else { -1.0 };
            seeds.extend(SEEDS.iter().map(|s| s.iter().map(|a| a * mirror).collect()));
            let Some((miss, solved)) = seeds
                .iter()
                .map(|seed| arm.reach(seed, goal))
                .filter(|solved| solved.iter().all(|a| a.is_finite()))
                .map(|solved| (arm.grip(&solved).at_m.distance(goal.at_m), solved))
                .min_by(|a, b| a.0.total_cmp(&b.0))
            else {
                continue;
            };
            for (i, &j) in limb.arm.iter().enumerate() {
                q[j] = solved[i];
            }
            let poses = self.skeleton.pose(&q);
            let up = trunk.rotation.inverse() * Vec3::Y;
            let contacts = [(self.sides[0].foot, 1.0), (self.sides[1].foot, 1.0)];
            let torques = self.skeleton.holding(&poses, up, &contacts, q.len());
            let strained = self
                .sides
                .iter()
                .flat_map(|s| s.leg)
                .any(|j| torques[j].abs() > STRAIN * self.torque_nm[j]);
            if strained && posture != Posture::default() {
                continue;
            }
            let effort = posture.lean
                + 3.0 * posture.drop_m
                + 4.0 * posture.shift_m.length()
                + 0.5 * posture.turn.abs();
            let cost = if miss < NEAR_M { effort } else { 10.0 + miss };
            if best.as_ref().is_none_or(|b| cost < b.0) {
                best = Some((cost, posture, solved));
            }
        }
        let (_, posture, solved) = best.expect("standing upright is always an option");
        (posture, solved)
    }

    /// Where the grip should be, in the trunk's frame, with the fingers pointing down.
    fn grip_goal(&self, trunk: Transform, target: Vec3) -> Grip {
        let into = trunk.compute_affine().inverse();
        Grip {
            at_m: into.transform_point3(target),
            points: into.transform_vector3(Vec3::NEG_Y).normalize(),
            across: None,
        }
    }

    /// Sets the legs' angles in `q` for a posture over `feet`, and returns the trunk's place in the ground's frame.
    fn posture(
        &self,
        q: &mut [f32],
        posture: Posture,
        feet: &[Transform; 2],
        weights: &[f32; 2],
    ) -> Transform {
        let right = flat(self.trunk.rotation * Vec3::X).normalize_or_zero();
        let ahead = flat(self.trunk.rotation * Vec3::NEG_Z).normalize_or_zero();
        let sum = weights[0] + weights[1];
        // On one foot the trunk leans over it, as people do: the hip has little room to tilt the other way, and its
        // motor little strength to spare. Positive toward the right foot.
        let onto = (weights[1] - weights[0]) / sum;
        let rotation = Quat::from_rotation_y(posture.turn)
            * Quat::from_axis_angle(ahead, ROLL * onto)
            * Quat::from_axis_angle(right, -posture.lean)
            * self.trunk.rotation;
        let mut at = self.trunk.translation - Vec3::Y * posture.drop_m;
        let sole = |k: usize| feet[k].transform_point(self.skeleton.spot(self.sides[k].foot));
        let middle = (sole(0) + sole(1)) / 2.0;
        let mut support = (sole(0) * weights[0] + sole(1) * weights[1]) / sum;
        // Over the inner half of the foot it stands on.
        support += (middle - support).normalize_or_zero() * INWARD_M * onto.abs();
        let wanted = Vec2::new(support.x, support.z) + posture.shift_m;
        for _ in 0..4 {
            let trunk = Transform::from_translation(at).with_rotation(rotation);
            let into = trunk.to_matrix().inverse();
            for (side, foot) in self.sides.iter().zip(feet) {
                let goal = Transform::from_matrix(into * foot.to_matrix());
                self.skeleton.place(q, side.foot, goal, &self.ends);
            }
            let centre = trunk.transform_point(self.skeleton.mass_centre(&self.skeleton.pose(q)));
            at.x += wanted.x - centre.x;
            at.z += wanted.y - centre.z;
        }
        let trunk = Transform::from_translation(at).with_rotation(rotation);
        let into = trunk.to_matrix().inverse();
        for (side, foot) in self.sides.iter().zip(feet) {
            let goal = Transform::from_matrix(into * foot.to_matrix());
            self.skeleton.place(q, side.foot, goal, &self.ends);
        }
        trunk
    }

    /// The feet as a step has them now, and how much each carries.
    fn feet_now(&mut self, now: f32) -> ([Transform; 2], [f32; 2]) {
        let Some(step) = self.step else {
            return (self.feet, [1.0, 1.0]);
        };
        let t = now - step.since_s;
        let (shift_s, swing_s) = (SHIFT_S, SWING_S);
        let leg_s = 2.0 * shift_s + swing_s;
        let moved = |foot: Transform| {
            Transform::from_translation(Vec3::new(step.by_m.x, 0.0, step.by_m.y))
                * Transform::from_rotation(Quat::from_rotation_y(-step.turn))
                * foot
        };
        let mut feet = self.feet;
        let mut weights = [1.0, 1.0];
        for (k, which) in [step.first, 1 - step.first].into_iter().enumerate() {
            let u = t - k as f32 * leg_s;
            if u < 0.0 {
                break;
            }
            let other = 1 - which;
            if u < shift_s {
                let s = smooth(u / shift_s);
                weights[which] = 1.0 - s;
                weights[other] = 1.0 + s;
            } else if u < shift_s + swing_s {
                let s = (u - shift_s) / swing_s;
                weights[which] = 0.0;
                weights[other] = 1.0;
                let a = self.feet[which];
                let b = moved(a);
                let mut at = a.translation.lerp(b.translation, smooth(s));
                at.y += LIFT_M * (std::f32::consts::PI * s).sin();
                feet[which] = Transform::from_translation(at)
                    .with_rotation(a.rotation.slerp(b.rotation, smooth(s)));
            } else if u < leg_s {
                let s = smooth((u - shift_s - swing_s) / shift_s);
                feet[which] = moved(self.feet[which]);
                weights[which] = s;
                weights[other] = 2.0 - s;
            } else {
                feet[which] = moved(self.feet[which]);
            }
        }
        if t >= 2.0 * leg_s {
            // Done: the ground moves with the feet.
            let by = Transform::from_translation(Vec3::new(step.by_m.x, 0.0, step.by_m.y))
                * Transform::from_rotation(Quat::from_rotation_y(-step.turn));
            self.feet = self.feet.map(|f| by * f);
            self.trunk = by * self.trunk;
            let back = (self.feet[0].translation + self.feet[1].translation) / 2.0;
            let shift = Transform::from_translation(-Vec3::new(back.x, 0.0, back.z));
            self.feet = self.feet.map(|f| shift * f);
            self.trunk = shift * self.trunk;
            self.step = None;
            return (self.feet, [1.0, 1.0]);
        }
        let weights = weights.map(|w| w.max(1e-3));
        (feet, weights)
    }

    /// Feeds forward what the joints need to hold the plan, and turns the ankles and hips to keep the centre of mass
    /// and the trunk where the plan has them.
    #[allow(clippy::too_many_arguments)]
    fn steady(
        &mut self,
        q: &mut [f32],
        angles: &[f32],
        trunk: Transform,
        feet: &[Transform; 2],
        weights: &[f32; 2],
        up: Vec3,
        turn: Vec3,
        now: f32,
    ) {
        let planned = self.skeleton.pose(q);
        let planned_up = trunk.rotation.inverse() * Vec3::Y;
        let contacts: Vec<(usize, f32)> = self
            .sides
            .iter()
            .zip(weights)
            .filter(|(_, w)| **w > 0.01)
            .map(|(s, &w)| (s.foot, w))
            .collect();
        let holding = self
            .skeleton
            .holding(&planned, planned_up, &contacts, q.len());
        // The foot that carries most is where the centre of mass is measured from.
        let base = if weights[0] >= weights[1] { 0 } else { 1 };
        let measured = self.skeleton.pose(angles);
        let level = Quat::from_rotation_arc(up.normalize(), Vec3::Y);
        let now_off = level
            * (self.skeleton.mass_centre(&measured) - measured[self.sides[base].foot].translation);
        let plan_off =
            trunk.transform_point(self.skeleton.mass_centre(&planned)) - feet[base].translation;
        let off = now_off - plan_off;
        let off = Vec3::new(off.x, 0.0, off.z);
        let back = off.cross(Vec3::Y) / now_off.y.max(0.1);
        let tilted = planned_up.normalize().cross(up.normalize());
        let ((ankle_p, ankle_d), (hip_p, hip_d)) = (ANKLE, HIP);
        for (side, &w) in self.sides.iter().zip(weights) {
            if w < 0.05 {
                continue;
            }
            for &j in &side.leg[4..6] {
                if let Some(axis) = self.skeleton.axis(&planned, j) {
                    let axis = level * axis;
                    q[j] += -ankle_p * axis.dot(back) + ankle_d * axis.dot(level * turn);
                }
            }
            for &j in &[side.leg[0], side.leg[2]] {
                if let Some(axis) = self.skeleton.axis(&planned, j) {
                    q[j] += -hip_p * axis.dot(tilted) + hip_d * axis.dot(turn);
                }
            }
        }
        let dt = (now - self.last_s).clamp(0.0, 0.1);
        self.last_s = now;
        let gain = HELP_GAIN;
        for (j, want) in q.iter_mut().enumerate() {
            let (low, high) = self.ends[j];
            *want = want.clamp(low, high);
            self.help[j] =
                (self.help[j] + gain * dt * (*want - angles[j])).clamp(-HELP_RAD, HELP_RAD);
            *want += self.help[j] + (holding[j] / self.stiffness[j]).clamp(-HELP_RAD, HELP_RAD);
        }
    }
}

/// A foot's pose as measured, made flat: only its turn about up stays.
fn level_pose(level: Quat, pose: Transform) -> Transform {
    let at = level * pose.translation;
    let rotation = level * pose.rotation;
    Transform::from_translation(at).with_rotation(rotation)
}

fn flat(v: Vec3) -> Vec3 {
    Vec3::new(v.x, 0.0, v.z)
}

/// The turn about up of a rotation.
fn flat_turn(rotation: Quat) -> Quat {
    let ahead = flat(rotation * Vec3::NEG_Z).normalize_or_zero();
    Quat::from_rotation_arc(
        Vec3::NEG_Z,
        if ahead == Vec3::ZERO {
            Vec3::NEG_Z
        } else {
            ahead
        },
    )
}
