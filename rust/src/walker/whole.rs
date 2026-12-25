use super::*;

/// One decision of a whole-body network.
#[derive(Clone, Debug)]
pub struct Tick {
    pub time_s: f32,
    /// Everything that the network got, and what it answered, within the most that an action may be.
    pub inputs: Vec<f32>,
    pub actions: Vec<f32>,
    /// The angle that each joint is told after it, in the network's order.
    pub targets: Vec<f32>,
}

/// A foot this much higher than the other does not stand (m).
const STANDS_M: f32 = 0.015;
/// A foot stands less the more it would change how fast the trunk goes: to a third by this share of its speed,
/// and when it creeps by this much (m/s).
const STEADY: f32 = 0.3;
const STEADY_MPS: f32 = 0.08;
/// Over how long it takes the trunk's speed to be steady (s).
const STEADY_S: f32 = 0.1;

/// Where the trunk is by its own legs: a foot that stands stays where it is, and the trunk moves over it. It walks
/// with its feet close over the floor, so which foot stands is not seen from how low it is alone (that gave 5 cm too
/// little for each metre walked, and 15 cm for half a turn on the spot): a trunk keeps its speed, and the foot that
/// swings would have it change at once. With both feet down it is the middle of the two that stays. It turns as
/// the gyroscope says.
#[derive(Clone)]
pub(super) struct Reckoner {
    skeleton: Skeleton,
    feet: [usize; 2],
    /// From where it began: ahead and left (m), and how high over the foot that stands; and turned left (rad).
    pub at: Vec3,
    pub left_rad: f32,
    /// Where the middles of its soles were from the trunk a step ago, and how fast the trunk went (m/s).
    soles: Option<[Vec3; 2]>,
    speed: Vec2,
    time_s: Option<f32>,
}

/// The trunk's level frame in its own: ahead along its heading, left and straight up.
struct Level([Vec3; 3]);

impl Level {
    fn new(up: [f32; 3]) -> Self {
        let up = Vec3::from(up).normalize_or(Vec3::Z);
        let ahead = (Vec3::X - up * up.x).normalize_or(Vec3::X);
        Self([ahead, up.cross(ahead), up])
    }

    fn level(&self, own: Vec3) -> Vec3 {
        Vec3::from(self.0.map(|axis| axis.dot(own)))
    }
}

fn turned(v: Vec3, left_rad: f32) -> Vec3 {
    Vec2::from_angle(left_rad).rotate(v.truncate()).extend(v.z)
}

impl Reckoner {
    pub fn new(skeleton: Skeleton, feet: [usize; 2]) -> Self {
        Self {
            skeleton,
            feet,
            at: Vec3::ZERO,
            left_rad: 0.0,
            soles: None,
            speed: Vec2::ZERO,
            time_s: None,
        }
    }

    pub fn begin(&mut self) {
        (self.at, self.left_rad) = (Vec3::ZERO, 0.0);
        (self.soles, self.speed, self.time_s) = (None, Vec2::ZERO, None);
    }

    /// `angles` are the joints' own, not from their starts.
    fn step(&mut self, now: f32, angles: &[f32], body: &Body) {
        let dt = self.time_s.map_or(0.0, |before| now - before);
        self.time_s = Some(now);
        let spin: f32 = body.gyro.iter().zip(&body.up).map(|(g, u)| g * u).sum();
        self.left_rad += spin * dt;
        let (poses, level) = (self.skeleton.pose(angles), Level::new(body.up));
        let seen = |foot: usize, own: Vec3| {
            let own = poses[foot].transform_point(own);
            turned(level.level(Vec3::from(ahead_left_up(own))), self.left_rad)
        };
        let soles = self.feet.map(|foot| seen(foot, self.skeleton.spot(foot)));
        let lows = self.feet.map(|foot| {
            let corners = self.skeleton.rim(foot).iter();
            corners
                .map(|&c| seen(foot, c).z)
                .fold(f32::INFINITY, f32::min)
        });
        let low = lows[0].min(lows[1]);
        if let Some(before) = self.soles.replace(soles).filter(|_| dt > 0.0) {
            // How fast the trunk goes if this foot stands.
            let goes = [0, 1].map(|i| (before[i] - soles[i]).truncate() / dt);
            let steady = STEADY_MPS.max(STEADY * self.speed.length());
            let stands = [0, 1].map(|i| {
                let changes = goes[i].distance(self.speed) / steady;
                let near = f32::from(lows[i] - low < STANDS_M);
                near * (1e-3 + (-changes * changes).exp())
            });
            let goes = (goes[0] * stands[0] + goes[1] * stands[1]) / (stands[0] + stands[1]);
            self.speed += (goes - self.speed) * (dt / STEADY_S).min(1.0);
            self.at += (goes * dt).extend(0.0);
        }
        // Its height is the one over the lowest of its soles, which does not drift.
        self.at.z = -low;
    }

    /// A place told ahead, left and up from the trunk's origin as it stands now, in this reckoning.
    fn place(&self, told: Vec3) -> Vec3 {
        self.at + turned(told, self.left_rad)
    }

    /// And back.
    fn seen_from_trunk(&self, place: Vec3) -> [f32; 3] {
        turned(place - self.at, -self.left_rad).into()
    }
}

impl Walker {
    /// Keeps count of where it is by its legs, and of where the thing and its place must be by now. `goal` is what
    /// the operator says while a whole-body network is chosen: whether there is a thing, then where it is and where
    /// it should end, each ahead, left and up from the trunk's origin as it stands now (m).
    pub(super) fn reckon_by_legs(&mut self, now: f32, body: &Body, goal: Option<PolicyCommand>) {
        let Some(reckoner) = &mut self.reckoner else {
            return;
        };
        let angles = body.angles.iter().zip(&self.joints);
        let angles: Vec<f32> = angles.map(|(a, j)| a + j.start).collect();
        reckoner.step(now, &angles, body);
        if let Some(told) = goal.filter(|told| told[0] > 0.0) {
            let told: [f32; 6] = std::array::from_fn(|i| told[1 + i]);
            // Only a place that is told other numbers is taken anew: the other one stays where it was reckoned
            // to be, as when a camera sees the thing and not the mark.
            let (mut places, was) = self.goal.unwrap_or(([Vec3::ZERO; 2], [f32::NAN; 6]));
            for (i, place) in places.iter_mut().enumerate() {
                if was[3 * i..3 * i + 3] != told[3 * i..3 * i + 3] {
                    *place = reckoner.place(Vec3::from_slice(&told[3 * i..]));
                }
            }
            self.goal = Some((places, told));
        }
        let goal = self.goal.map(|(goal, _)| {
            let [thing, place] = goal.map(|g| reckoner.seen_from_trunk(g));
            std::array::from_fn(|i| if i < 3 { thing[i] } else { place[i - 3] })
        });
        self.goal_now = goal.unwrap_or_default();
        for (bits, value) in self.doing.goal.iter().zip(goal.unwrap_or([f32::NAN; 6])) {
            bits.store(value.to_bits(), Ordering::Relaxed);
        }
        let by_speeds = self.track.back();
        let by_speeds = by_speeds.map_or([f32::NAN; 3], |m| [m.at.x, m.at.y, m.left_rad]);
        let by_legs = reckoner.at.extend(reckoner.left_rad).to_array();
        let reckoned = by_legs.into_iter().chain(by_speeds);
        for (bits, value) in self.doing.reckoned.iter().zip(reckoned) {
            bits.store(value.to_bits(), Ordering::Relaxed);
        }
    }

    /// Lets the chosen whole-body network decide. What the joints are told begins where they are. Until the camera
    /// has delivered its first fine picture it waits.
    pub(super) fn whole(&mut self, now: f32, body: &Body) {
        let Choice::Whole(network) = &self.choice else {
            return;
        };
        let head = (0..self.head.len()).map(|i| body.head[i] - self.head[i].start);
        let angles = body.angles.iter().copied().chain(head);
        let angles: Vec<f32> = angles.chain(body.jaws.iter().map(|j| j[0])).collect();
        let joints = self.joints.iter().chain(&self.head).enumerate();
        let joints = joints.map(|(i, j)| {
            // An arm's motor pulls by how far its joint is from what it is told: to bear a load at an end of the
            // joint it must be told past that end.
            let press = if self.arm_joints.contains(&i) {
                WHOLE_ARM_PRESS_RAD
            } else {
                0.0
            };
            (j.start, (j.ends.0 - press, j.ends.1 + press), f32::INFINITY)
        });
        let jaws = self.hands.iter().map(|h| {
            let ends = (h.ends.0 - WHOLE_PRESS_RAD, h.ends.1);
            (h.start, ends, h.speed_rad_s / RATE_HZ)
        });
        let joints: Vec<_> = joints.chain(jaws).collect();
        if self.whole_told.is_empty() {
            let angles = angles.iter().zip(&joints);
            self.whole_told = angles.map(|(angle, joint)| angle + joint.0).collect();
        }
        let newest = self.pictures.back().filter(|p| !p.2.is_empty());
        let Some(newest) = newest.map(|p| p.0) else {
            return;
        };
        let goal = self.goal_now;
        let speeds = body.speeds.iter();
        let speeds = speeds.chain(&body.head_speeds[..self.head.len()]);
        let speeds: Vec<f32> = speeds
            .copied()
            .chain(body.jaws.iter().map(|j| j[1]))
            .collect();
        let told = self.whole_told.iter().zip(&joints);
        let told: Vec<f32> = told.map(|(told, joint)| told - joint.0).collect();
        let row = whole_row(
            std::array::from_fn(|i| goal[i]),
            std::array::from_fn(|i| goal[3 + i]),
            body.gyro,
            body.up,
            &angles,
            &speeds,
            &told,
            &self.whole_last,
        );
        let mut seen = remember(&mut self.frames, row, FRAMES);
        for i in 0..WHOLE_PICTURES {
            let then = newest + 1e-3 - STAIRS_AGO_S * i as f32;
            let mut older = self.pictures.iter().rev();
            let picture = older.find(|p| p.0 <= then).unwrap_or(&self.pictures[0]);
            seen.extend(&picture.1[..DEPTH_PIXELS]);
            seen.extend(&picture.2);
        }
        let ticks = &self.doing.ticks;
        let mut ticks = ticks.lock().unwrap_or_else(PoisonError::into_inner);
        let inputs = ticks.as_ref().map(|_| seen.clone());
        self.whole_last = network.run(seen);
        let legs = self.joints.len();
        let all = self.whole_last.iter_mut().zip(&mut self.whole_told);
        for (i, ((action, told), (start, (low, high), most))) in all.zip(joints).enumerate() {
            // The legs get angles as a walking network gives them: a walk does not fit through steps of a
            // limited size. Arms, head and jaws get steps from where they were told.
            if i < legs && !self.arm_joints.contains(&i) {
                *told = (start + ACTION_RAD * action.clamp(-MOST, MOST)).clamp(low, high);
                continue;
            }
            *action = action.clamp(-WHOLE_MOST, WHOLE_MOST);
            let step = (WHOLE_STEP_RAD * *action).clamp(-most, most);
            *told = (*told + step).clamp(low, high);
        }
        if let (Some(ticks), Some(inputs)) = (ticks.as_mut(), inputs) {
            ticks.push(Tick {
                time_s: now,
                inputs,
                actions: self.whole_last.clone(),
                targets: self.whole_told.clone(),
            });
        }
    }

    /// The network alone moves every joint, at peak torque.
    pub(super) fn whole_command(&mut self) -> PolicyCommand {
        let mut command = PolicyCommand::default();
        command[PEAK_CHANNEL] = 1.0;
        let first = self.joints.len() + self.head.len();
        // Before its first decision, as walking left them.
        if self.whole_told.is_empty() {
            let joints = self.joints.iter().chain(&self.head);
            let starts: Vec<f32> = joints.map(|j| j.start).collect();
            command[..first].copy_from_slice(&starts);
        } else {
            command[..self.whole_told.len()].copy_from_slice(&self.whole_told);
        }
        for (i, hand) in self.hands.iter_mut().enumerate() {
            hand.setpoint = self
                .whole_told
                .get(first + i)
                .copied()
                .unwrap_or(hand.setpoint);
            command[first + i] = hand.setpoint;
        }
        command
    }
}
