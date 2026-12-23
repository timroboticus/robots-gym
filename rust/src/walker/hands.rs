use super::*;

/// What a design adds for `hands=True`: grippers, with what turns, feeds and joins them.
#[derive(Clone, Debug, Deserialize)]
pub struct Hands {
    parts: Vec<PartInstance>,
    wires: Vec<(String, String)>,
    servos: BTreeMap<String, Servo>,
    /// Of the grippers, left first.
    joints: Vec<DrivenJoint>,
    /// Their roles, left first, for the arms in the design's `roles`.
    hands: Vec<Hand>,
    /// What the legs kneel on, left first.
    knees: Vec<String>,
    additions: Vec<Addition>,
}

/// A gripper's jaw angle for a width, which may be below 0 to press.
pub(super) fn jaw_angle_rad(gripper: &Width, width_m: f32, (low, high): (f32, f32)) -> f32 {
    let (mut low, mut high) = (low - 0.5, high);
    for _ in 0..30 {
        let middle = (low + high) / 2.0;
        if gripper.width_m(middle) < width_m {
            low = middle;
        } else {
            high = middle;
        }
    }
    (low + high) / 2.0
}

/// The middle of the first pad of `finger`, in the frame of the link it is on.
pub(super) fn pad_of(body: &Link, finger: &str) -> Option<(String, Vec3)> {
    let (link, index) = framework::roles::pads(body, finger).into_iter().next()?;
    let shape = body.find(&link)?.shapes.get(index)?;
    Some((link, shape.position_m))
}

impl Hands {
    /// The design with them.
    pub fn add_to(&self, design: &JointedDesign) -> Result<JointedDesign, String> {
        let names: Vec<_> = self.joints.iter().map(|j| &j.name).collect();
        let told: Vec<_> = self.hands.iter().map(|g| &g.joint).collect();
        if names.len() != 2 || names != told || self.knees.len() != 2 {
            return Err(
                "`hands` needs two `joints`, left and right, a hand for each and two `knees`"
                    .into(),
            );
        }
        let mut design = design.clone();
        let roles = &mut design.roles;
        if roles.arms.len() != 2 || roles.legs.len() != 2 {
            return Err("`hands` needs two arms and two legs in the design's `roles`".into());
        }
        for (arm, hand) in roles.arms.iter_mut().zip(&self.hands) {
            arm.hand = Some(hand.clone());
        }
        for (leg, knee) in roles.legs.iter_mut().zip(&self.knees) {
            leg.knee = Some(knee.clone());
        }
        design.electronics.parts.extend(self.parts.iter().cloned());
        design.electronics.wires.extend(self.wires.iter().cloned());
        design.servos.extend(self.servos.clone());
        design.joints.extend(self.joints.iter().cloned());
        design.additions.extend(self.additions.iter().cloned());
        Ok(design)
    }
}

#[derive(Clone)]
pub struct HandJoint {
    pub drive: String,
    pub width: Width,
    /// The middles of the fixed pad and of the moving one, each in the frame of the link it is on.
    pub pads: [(String, Vec3); 2],
    pub(super) ends: (f32, f32),
    pub(super) speed_rad_s: f32,
    pub(super) setpoint: f32,
    pub(super) start: f32,
}

impl HandJoint {
    /// Between the pads, for the lowest and the highest that it can be told.
    pub fn widths_m(&self) -> (f32, f32) {
        // Not quite open, where it would push against its stop.
        let widest = self.width.width_m(self.ends.1 - 0.03);
        (self.width.width_m(self.ends.0) - SQUEEZE_M, widest)
    }
}

/// Left arms held out, to start a search for a way of reaching from: shoulder pitch, roll, yaw, elbow pitch and
/// roll. Mirrored for the right.
const STARTS: [[f32; 5]; 3] = [
    [-1.0, 0.3, 0.4, 1.2, 0.0],
    [-1.4, 0.2, 0.0, 0.6, 0.0],
    [-0.6, 0.0, 0.0, 1.5, 0.0],
];

/// One arm, `side` 0 the left, as an arm on a base, the trunk: its joints, and the place between the pads of its gripper when they are
/// parallel, where the fingers point and the way they close.
pub(super) fn arm_of(
    design: &JointedDesign,
    body: &Link,
    role: &framework::roles::Arm,
    side: usize,
) -> Result<crate::arm::Arm, String> {
    let hand = role
        .hand
        .clone()
        .ok_or("each arm with hands needs a `hand`")?;
    let mut arm = design.clone();
    arm.joints.retain(|j| role.joints.contains(&j.name));
    let mirror = if side == 0 { 1.0 } else { -1.0 };
    let starts = STARTS
        .iter()
        .map(|s| s.iter().map(|a| a * mirror).collect());
    Ok(crate::arm::describe(&arm, body, hand)?.with_starts(starts.collect()))
}

impl Walker {
    /// Grippers and, if told so while it is on its feet, the arms, no faster than [`ARM_RAD_S`].
    pub(super) fn use_hands(&mut self, command: &mut PolicyCommand) {
        let first = self.joints.len() + self.head.len();
        let told = self.told;
        let told = &told[Self::ACTIONS..];
        let lying = matches!(self.mode, Mode::Fallen | Mode::GettingUp);
        for (i, hand) in self.hands.iter_mut().enumerate() {
            let (narrowest, widest) = hand.widths_m();
            let share = (told[i].clamp(-1.0, 1.0) + 1.0) / 2.0;
            let width = narrowest + share * (widest - narrowest);
            // On the floor the jaws are shut, tips together without pressing, as getting up was practised.
            let wanted = if lying {
                hand.ends.0
            } else {
                jaw_angle_rad(&hand.width, width, hand.ends)
            };
            let most = hand.speed_rad_s / RATE_HZ;
            hand.setpoint += (wanted - hand.setpoint).clamp(-most, most);
            command[first + i] = hand.setpoint;
        }
        let told = &told[self.hands.len()..];
        // Whatever network moves the legs, the arms are the operator's, except while getting up and kneeling, which
        // need them.
        let reaching = self.mode == Mode::Standing && self.stance_wish[0] > 0.5;
        let standing =
            !matches!(self.mode, Mode::Fallen | Mode::GettingUp | Mode::Kneeling) && !reaching;
        let walking: Vec<f32> = self.arm_joints.iter().map(|&j| command[j]).collect();
        if self.arms_peak && standing && told[0] > 0.0 {
            command[PEAK_CHANNEL] = 1.0;
        }
        let wanted: Vec<f32> = if standing && told[0] > 0.0 {
            let joints = self.arm_joints.iter().zip(&told[1..]);
            joints
                .map(|(&j, a)| {
                    let (low, high) = self.joints[j].ends;
                    low + (high - low) * (a.clamp(-1.0, 1.0) + 1.0) / 2.0
                })
                .collect()
        } else if standing && self.arm_setpoint.is_some() {
            walking.clone()
        } else {
            self.arm_setpoint = None;
            return;
        };
        let most = ARM_RAD_S / RATE_HZ;
        let setpoint = self.arm_setpoint.get_or_insert(walking);
        let mut there = true;
        for ((setpoint, wanted), &j) in setpoint.iter_mut().zip(&wanted).zip(&self.arm_joints) {
            let by = wanted - *setpoint;
            there &= by.abs() <= most;
            *setpoint += by.clamp(-most, most);
            command[j] = *setpoint;
        }
        if there && told[0] <= 0.0 {
            self.arm_setpoint = None;
        }
    }
}
