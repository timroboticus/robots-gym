//! The humanoid for Rust programs: load it, spawn it into any engine world, drive it, and choose the network that
//! moves its legs while it runs.

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, PoisonError};

use bevy::prelude::*;
use engine::prelude::*;
use framework::prelude::*;

use crate::machine::Kind;
use crate::network::{Live, Networks};
use crate::walker::{
    self, CAMERA_PX, Choice, DEPTH_PX, FULL, HandJoint, LEGS_FULL, Mode, NINJA_FULL, Shared, Tick,
    Walker,
};

const DEPTH_HZ: f32 = 15.0;

/// The folder of the robots that come with this crate, such as `humanoid.ron`: a path into this crate's source on
/// the computer that built the program. A program that goes to other computers takes the folder along.
pub fn robots() -> &'static Path {
    Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../src/robots_gym/robots"
    ))
}

/// Which network moves the legs while the robot is up. Fallen, it always gets up with its own.
#[derive(Clone, Debug, PartialEq)]
pub enum Legs {
    /// The robot decides: it walks, and climbs with `stairs.bin` where it sees steps.
    Own,
    /// Only the networks that walk.
    Walk,
    Stairs,
    Agility,
    /// A `policy.bin` that `agility.py` or `stairs.py` in the training module made, read again when it is chosen
    /// after it has changed.
    File(PathBuf),
    /// A `policy.bin` that moves every joint, the head's and the jaws' too, to bring a thing to a place
    /// ([`Orders::goal`]), read again like a [`Legs::File`]. Its camera has to take the finer picture: [`Legs::depth_format`].
    Whole(PathBuf),
}

impl Legs {
    /// What the robot's depth camera has to deliver for this network, for [`Circuit::set_depth_format`]. The finer
    /// picture, which only a whole-body network needs, takes longer to make.
    pub fn depth_format(&self) -> DepthFormat {
        let (width, height) = match self {
            Legs::Whole(_) => CAMERA_PX,
            _ => DEPTH_PX,
        };
        DepthFormat {
            width,
            height,
            rate_hz: DEPTH_HZ,
        }
    }
}

/// What a whole-body network is to do: where a thing is and where it should end, each ahead, left and up from the
/// trunk's origin (m), level, as the robot stands when it is told. From then on the robot reckons both by its
/// legs and its gyroscope, each until it is told other numbers for that one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Goal {
    pub thing_m: [f32; 3],
    pub place_m: [f32; 3],
}

impl Goal {
    /// A place in the world as a robot with its trunk at `trunk` is told it. This is the simulator's truth.
    pub fn from_trunk(trunk: &Transform, place: Vec3) -> [f32; 3] {
        let ahead = (trunk.rotation * Vec3::NEG_Z).with_y(0.0).normalize();
        let off = place - trunk.translation;
        [off.dot(ahead), off.dot(Vec3::Y.cross(ahead)), off.y]
    }
}

/// A robot on two legs as built, with its networks.
pub struct Legged {
    build: JointedBuild,
    walker: Walker,
}

impl Legged {
    /// `file` is its design, with its networks in the folder of the same name beside it. `bodies` is the folder that
    /// has its body.
    pub fn load(file: &Path, bodies: &Path) -> Result<Self, String> {
        let wrong = |e: String| format!("{}: {e}", file.display());
        let design = std::fs::read_to_string(file).map_err(|e| wrong(e.to_string()))?;
        let design = JointedDesign::from_ron(&design).map_err(|e| wrong(e.to_string()))?;
        let extras = file.with_extension("");
        let (build, walker) =
            walker::load(&design, bodies, &parts::catalog(), &extras, None, None)?;
        Ok(Self { build, walker })
    }

    /// The same with what the design's `hands` adds, as `hands=True` does in Python: grippers and knee pads. Its
    /// arms may give their peak torque while [`Orders::arms_rad`] holds them.
    pub fn with_hands(file: &Path, bodies: &Path) -> Result<Self, String> {
        let wrong = |e: String| format!("{}: {e}", file.display());
        let text = std::fs::read_to_string(file).map_err(|e| wrong(e.to_string()))?;
        let design = JointedDesign::from_ron(&text).map_err(|e| wrong(e.to_string()))?;
        let hands = Kind::of(&text).map_err(wrong)?.hands;
        let hands = hands.ok_or_else(|| wrong("this robot has no `hands`".into()))?;
        let extras = file.with_extension("");
        let catalog = parts::catalog();
        let (build, mut walker) =
            walker::load(&design, bodies, &catalog, &extras, Some(&hands), None)?;
        walker.with_arms_at_peak();
        Ok(Self { build, walker })
    }

    /// Its networks, which can be replaced while the robots that [`Legged::spawn`] made run.
    pub fn networks(&self) -> &Networks {
        &self.walker.networks
    }

    /// Stands it at `at`, with a [`Brain`]. Its depth camera works without a window or graphics card.
    pub fn spawn(&self, commands: &mut Commands, at: Transform) -> Entity {
        let (walker, shared) = self.walker.launch();
        let hands = walker.action_at().map(|at| {
            let (mut drives, mut starts, mut ends) = (Vec::new(), Vec::new(), Vec::new());
            for (drive, start, end) in walker.arm_joints() {
                drives.push(drive.to_string());
                starts.push(start);
                ends.push(end);
            }
            Arc::new(Hands {
                at: at.map(|(_, at)| at),
                arm_drives: drives,
                arm_start_rad: starts,
                arm_ends_rad: ends,
                grippers: walker.hands.clone(),
            })
        });
        let brain = Brain {
            hands,
            shared,
            size: walker.climber_size(),
            whole: walker.whole_size(),
            joints: walker.whole_joints(),
            networks: walker.networks.clone(),
            stairs: walker.stairs().cloned(),
            agility: walker.agility().cloned(),
        };
        let macs = walker.macs();
        let robot = spawn_jointed(commands, &self.build, at, walker);
        commands
            .entity(robot)
            .insert(brain)
            .queue(move |mut robot: EntityWorldMut| {
                let ambient = *robot.resource::<AmbientTemperature>();
                let mut circuit = robot.get_mut::<Circuit>().expect("just spawned");
                circuit.set_workload(Workload::macs(macs));
                circuit.warm_up(walker::RATE_HZ, ambient);
                circuit.set_filming(false);
                circuit.set_depth_format(Legs::Own.depth_format());
            });
        robot
    }
}

/// What a robot is told at once. The default stands for walking on the spot with the grippers shut. Without hands,
/// only `speeds` and `head` count; with a whole-body network, only `goal`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Orders {
    /// Ahead (m/s), turning right (rad/s) and to the right (m/s).
    pub speeds: [f32; 3],
    /// The head to the right and up, from where it rests to its ends at 1, unless `look_m` is set.
    pub head: [f32; 2],
    /// Between the pads of each gripper, left first. Below 0 presses.
    pub grippers_m: [f32; 2],
    /// An angle for each joint of the arms, left arm first, as [`Hands::arm_drives`] has them. They turn there at
    /// 2 rad/s. `None` leaves the arms to the network that walks.
    pub arms_rad: Option<Vec<f32>>,
    pub pose: Pose,
    /// Keeps the camera on a place: ahead, left and up from the trunk's origin (m), as it stands when first told.
    pub look_m: Option<[f32; 3]>,
    /// For a whole-body network. `None` leaves it with what it was last told.
    pub goal: Option<Goal>,
}

/// What the legs do. Places are ahead, left and up from the trunk's origin (m).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Pose {
    #[default]
    Walk,
    /// Stands still, balanced, once it is upright and calm: [`Mode::Standing`].
    Still,
    /// Standing still, brings the hand of that side to a place.
    Reach([f32; 3]),
    /// The same, and leans and bends its knees to get further.
    Lean([f32; 3]),
    /// Standing still, takes one step: ahead and left (m), and turned left (rad).
    Step([f32; 3]),
    /// Down on its knees with a hand at a place: [`Mode::Kneeling`].
    Kneel([f32; 3]),
}

/// The arms and grippers of a robot from [`Legged::with_hands`].
pub struct Hands {
    /// Where the grippers, arms, kneeling, standing and looking begin in what the operator says.
    at: [usize; 5],
    /// The drives of the arms' joints, left arm first.
    pub arm_drives: Vec<String>,
    /// Where walking holds those joints, and their ends.
    pub arm_start_rad: Vec<f32>,
    pub arm_ends_rad: Vec<(f32, f32)>,
    grippers: Vec<HandJoint>,
}

impl Hands {
    /// The drives of the grippers, left first.
    pub fn gripper_drives(&self) -> Vec<&str> {
        self.grippers.iter().map(|g| g.drive.as_str()).collect()
    }

    /// What the arms' joints measure, left arm first: angle, speed and temperature.
    pub fn arm_joints(&self, circuit: &Circuit) -> Option<Vec<JointReading>> {
        let drives = self.arm_drives.iter();
        drives.map(|d| reading(circuit, d)).collect()
    }

    /// The same of the grippers' jaws.
    pub fn gripper_joints(&self, circuit: &Circuit) -> Option<Vec<JointReading>> {
        let drives = self.grippers.iter();
        drives.map(|g| reading(circuit, &g.drive)).collect()
    }

    /// The least and most that gripper `side` (0 the left) can be told to be apart.
    pub fn widths_m(&self, side: usize) -> (f32, f32) {
        self.grippers[side].widths_m()
    }

    /// How far apart the pads of gripper `side` are with its joint at `angle_rad`.
    pub fn width_m(&self, side: usize, angle_rad: f32) -> f32 {
        self.grippers[side].width.width_m(angle_rad)
    }

    /// Whether the links of the fixed and of the moving pad of each gripper, left first, touch `thing` now. This
    /// is the simulator's truth.
    pub fn touching(&self, world: &World, robot: Entity, thing: Entity) -> Option<Vec<[bool; 2]>> {
        let bodies = &world.get::<TreeBodies>(robot)?.0;
        let touched = world.get_resource::<Physics>()?.bodies_touching(robot);
        let touches = |(link, _): &(String, Vec3)| {
            bodies
                .get(link)
                .is_some_and(|link| touched.contains(&(*link, thing)))
        };
        let grippers = self.grippers.iter();
        Some(
            grippers
                .map(|g| [touches(&g.pads[0]), touches(&g.pads[1])])
                .collect(),
        )
    }

    /// Where the middle between the pads of each gripper is in the world, left first. This is the simulator's
    /// truth: a real robot works it out from its joints.
    pub fn places(&self, world: &World, robot: Entity) -> Option<Vec<Vec3>> {
        let bodies = &world.get::<TreeBodies>(robot)?.0;
        let at = |(link, at): &(String, Vec3)| {
            Some(
                world
                    .get::<Transform>(*bodies.get(link)?)?
                    .transform_point(*at),
            )
        };
        let middle = |g: &HandJoint| Some((at(&g.pads[0])? + at(&g.pads[1])?) / 2.0);
        self.grippers.iter().map(middle).collect()
    }
}

fn reading(circuit: &Circuit, drive: &str) -> Option<JointReading> {
    let (part, _) = circuit.netlist.part(drive)?;
    circuit.state.joints.get(&part).copied()
}

/// On a robot that [`Legged::spawn`] made: chooses its network, and tells what it is doing.
#[derive(Component)]
pub struct Brain {
    hands: Option<Arc<Hands>>,
    shared: Arc<Shared>,
    size: (usize, usize),
    whole: (usize, usize),
    joints: Vec<(String, f32, (f32, f32))>,
    networks: Networks,
    stairs: Option<Live>,
    agility: Option<Live>,
}

impl Brain {
    /// Takes over at its next step, or once it is up again.
    pub fn choose(&self, legs: &Legs) -> Result<(), String> {
        let own = |network: &Option<Live>, name: &str| {
            let missing = || format!("this robot has no `{name}`");
            network.clone().ok_or_else(missing)
        };
        let choice = match legs {
            Legs::Own => Choice::Own,
            Legs::Walk => Choice::Walk,
            Legs::Stairs => Choice::Always(own(&self.stairs, "stairs.bin")?, FULL),
            Legs::Agility => Choice::Always(own(&self.agility, "agility.bin")?, NINJA_FULL),
            Legs::File(file) => {
                let wrong = |e: String| format!("{}: {e}", file.display());
                let network = self.networks.of(file, self.size.0, self.size.1);
                Choice::Always(network.map_err(wrong)?, NINJA_FULL)
            }
            Legs::Whole(file) => {
                let (inputs, outputs) = self.whole;
                let wrong = |e: String| {
                    let needs =
                        format!("a whole-body network has {inputs} inputs and {outputs} outputs");
                    format!("{}: {e}; {needs}", file.display())
                };
                Choice::Whole(self.networks.of(file, inputs, outputs).map_err(wrong)?)
            }
        };
        let choose = &self.shared.choose;
        *choose.lock().unwrap_or_else(PoisonError::into_inner) = Some(choice);
        Ok(())
    }

    /// Every network of the robot that this one was made from that came from a file, and those chosen from
    /// files: the same as [`Legged::networks`].
    pub fn networks(&self) -> &Networks {
        &self.networks
    }

    pub fn mode(&self) -> Mode {
        const MODES: [Mode; 7] = [
            Mode::Walking,
            Mode::Fallen,
            Mode::GettingUp,
            Mode::Climbing,
            Mode::Kneeling,
            Mode::Standing,
            Mode::Whole,
        ];
        MODES[self.shared.mode.load(Ordering::Relaxed) as usize]
    }

    /// `None` for a robot without hands.
    pub fn hands(&self) -> Option<&Hands> {
        self.hands.as_deref()
    }

    /// Numbers in and out of a whole-body network for this robot.
    pub fn whole_size(&self) -> (usize, usize) {
        self.whole
    }

    /// Of each joint in a whole-body network's order, the body's, the head's and then the jaws': its drive, the
    /// angle that actions count from, and its ends.
    pub fn whole_joints(&self) -> &[(String, f32, (f32, f32))] {
        &self.joints
    }

    /// Where the robot believes the thing and its place are now, as a whole-body network's row has them: ahead,
    /// left and up from the trunk's origin, as the trunk is turned and tilted (m). `None` before it is told any.
    pub fn goal(&self) -> Option<[[f32; 3]; 2]> {
        let goal = &self.shared.goal;
        let at = |i: usize| f32::from_bits(goal[i].load(Ordering::Relaxed));
        let goal = [0, 3].map(|from| std::array::from_fn(|i| at(from + i)));
        goal[0][0].is_finite().then_some(goal)
    }

    /// Where a robot with hands believes its trunk is from where it began. First by its legs, as it reckons a
    /// whole-body network's goal: ahead, left and up (m), and turned left (rad). Then by the speeds that it asked
    /// of its legs, as it keeps its eyes on a place: ahead, left, and turned left; a whole-body network asks none.
    pub fn reckoned(&self) -> Option<([f32; 4], [f32; 3])> {
        let reckoned = &self.shared.reckoned;
        let at = |i: usize| f32::from_bits(reckoned[i].load(Ordering::Relaxed));
        let by_legs: [f32; 4] = std::array::from_fn(at);
        by_legs[0]
            .is_finite()
            .then(|| (by_legs, std::array::from_fn(|i| at(4 + i))))
    }

    /// From now on keeps every decision of a whole-body network for [`Brain::ticks`], or stops that.
    pub fn keep_ticks(&self, on: bool) {
        let ticks = &self.shared.ticks;
        *ticks.lock().unwrap_or_else(PoisonError::into_inner) = on.then(Vec::new);
    }

    /// The decisions kept since they were last taken.
    pub fn ticks(&self) -> Vec<Tick> {
        let ticks = &self.shared.ticks;
        let mut ticks = ticks.lock().unwrap_or_else(PoisonError::into_inner);
        ticks.as_mut().map(std::mem::take).unwrap_or_default()
    }

    /// For [`Circuit::send_command`]: everything in `orders`, its speeds as in [`Brain::command`].
    pub fn orders(&self, legs: &Legs, orders: &Orders) -> PolicyCommand {
        if matches!(legs, Legs::Whole(_)) {
            let mut command = PolicyCommand::default();
            if let Some(goal) = orders.goal {
                command[0] = 1.0;
                command[1..4].copy_from_slice(&goal.thing_m);
                command[4..7].copy_from_slice(&goal.place_m);
            }
            return command;
        }
        let mut command = Self::command(legs, orders.speeds);
        for (out, aim) in command[4..6].iter_mut().zip(orders.head) {
            *out = aim.clamp(-1.0, 1.0);
        }
        let Some(hands) = &self.hands else {
            return command;
        };
        let [grippers, arms, kneel, stand, look] = hands.at;
        // What the operator says goes from -1 at the low end to 1 at the high one.
        let share = |value: f32, (low, high): (f32, f32)| {
            (2.0 * (value - low) / (high - low) - 1.0).clamp(-1.0, 1.0)
        };
        for (side, width) in orders.grippers_m.iter().enumerate() {
            command[grippers + side] = share(*width, hands.widths_m(side));
        }
        if let Some(angles) = &orders.arms_rad {
            command[arms] = 1.0;
            for (i, (angle, ends)) in angles.iter().zip(&hands.arm_ends_rad).enumerate() {
                command[arms + 1 + i] = share(*angle, *ends);
            }
        }
        let (down, still, step, place) = match orders.pose {
            Pose::Walk => (0.0, 0.0, 0.0, [0.0; 3]),
            Pose::Still => (0.0, 0.4, 0.0, [0.0; 3]),
            Pose::Reach(place) => (0.0, 0.6, 0.0, place),
            Pose::Lean(place) => (0.0, 1.0, 0.0, place),
            Pose::Step(by) => (0.0, 0.4, 1.0, by),
            Pose::Kneel(place) => (1.0, 0.0, 0.0, place),
        };
        command[kneel] = down;
        command[kneel + 1..kneel + 4].copy_from_slice(&place);
        command[stand] = still;
        command[stand + 1] = step;
        if let Some(place) = orders.look_m {
            command[look] = 1.0;
            command[look + 1..look + 4].copy_from_slice(&place);
        }
        command
    }

    /// For [`Circuit::send_command`]: speed ahead (m/s), turning right (rad/s) and speed to the right (m/s), each
    /// kept within what `legs` can.
    pub fn command(legs: &Legs, speeds: [f32; 3]) -> PolicyCommand {
        let full = match legs {
            Legs::Own | Legs::Walk => LEGS_FULL,
            Legs::Stairs => FULL,
            Legs::Agility | Legs::File(_) | Legs::Whole(_) => NINJA_FULL,
        };
        let mut command = PolicyCommand::default();
        for i in 0..3 {
            command[i] = (speeds[i] / full[i]).clamp(-1.0, 1.0);
        }
        command
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Needs the humanoid in `$ROBOTS_BODIES`: `python -m robots_gym.get humanoid`.
    #[test]
    fn it_does_what_its_hands_are_told() {
        let Some(bodies) = std::env::var_os("ROBOTS_BODIES") else {
            return eprintln!("skipped: no $ROBOTS_BODIES");
        };
        let humanoid = Legged::with_hands(&robots().join("humanoid.ron"), bodies.as_ref()).unwrap();
        let mut app = headless_app(1);
        app.finish();
        app.cleanup();
        let floor = ArenaConfig {
            obstacle_count: 0,
            ..default()
        }
        .with_materials(&parts::catalog(), "concrete", "plywood")
        .unwrap();
        let world = app.world_mut();
        let mut commands = world.commands();
        ArenaLayout::generate(0, &floor)
            .unwrap()
            .spawn(&mut commands, &floor);
        let robot = humanoid.spawn(&mut commands, Transform::IDENTITY);
        world.flush();

        let brain = world.get::<Brain>(robot).unwrap();
        let hands = brain.hands().unwrap();
        let mut arms = hands.arm_start_rad.clone();
        // The left elbow, bent further.
        arms[3] += 0.5;
        let orders = Orders {
            grippers_m: [0.05, 0.0],
            arms_rad: Some(arms.clone()),
            pose: Pose::Still,
            ..default()
        };
        let command = brain.orders(&Legs::Walk, &orders);
        for _ in 0..5 * TIMESTEP_HZ as usize {
            let mut circuit = app.world_mut().get_mut::<Circuit>(robot).unwrap();
            circuit.send_command(command);
            app.update();
        }
        let world = app.world();
        let brain = world.get::<Brain>(robot).unwrap();
        let hands = brain.hands().unwrap();
        assert_eq!(brain.mode(), Mode::Standing);
        let circuit = world.get::<Circuit>(robot).unwrap();
        let elbow = hands.arm_joints(circuit).unwrap()[3].angle_rad;
        assert!((elbow - arms[3]).abs() < 0.1, "{elbow}");
        let jaw = hands.gripper_joints(circuit).unwrap()[0].angle_rad;
        let width = hands.width_m(0, jaw);
        assert!((width - 0.05).abs() < 0.005, "{width}");
        let places = hands.places(world, robot).unwrap();
        let trunk = world.get::<Transform>(robot).unwrap().translation;
        assert!(places[0].distance(trunk) < 0.6 && places[0].x < places[1].x);

        // Out of stepping on the spot it stands too, whichever foot was in the air.
        for seconds in [1.3, 1.5, 1.7] {
            for (pose, seconds) in [(Pose::Walk, seconds), (Pose::Still, 2.0)] {
                let orders = Orders { pose, ..default() };
                let brain = app.world().get::<Brain>(robot).unwrap();
                let command = brain.orders(&Legs::Walk, &orders);
                for _ in 0..(seconds * TIMESTEP_HZ as f32) as usize {
                    let mut circuit = app.world_mut().get_mut::<Circuit>(robot).unwrap();
                    circuit.send_command(command);
                    app.update();
                }
            }
            let world = app.world();
            assert_eq!(world.get::<Brain>(robot).unwrap().mode(), Mode::Standing);
            assert!(world.get::<Transform>(robot).unwrap().up().y > 0.95);
        }
    }

    /// Needs the humanoid in `$ROBOTS_BODIES`.
    #[test]
    fn a_whole_body_network_is_chosen_from_a_file() {
        let Some(bodies) = std::env::var_os("ROBOTS_BODIES") else {
            return eprintln!("skipped: no $ROBOTS_BODIES");
        };
        let humanoid = Legged::with_hands(&robots().join("humanoid.ron"), bodies.as_ref()).unwrap();
        let mut app = headless_app(1);
        app.finish();
        app.cleanup();
        let floor = ArenaConfig {
            obstacle_count: 0,
            ..default()
        }
        .with_materials(&parts::catalog(), "concrete", "plywood")
        .unwrap();
        let world = app.world_mut();
        let mut commands = world.commands();
        ArenaLayout::generate(0, &floor)
            .unwrap()
            .spawn(&mut commands, &floor);
        let robot = humanoid.spawn(&mut commands, Transform::IDENTITY);
        world.flush();

        let brain = world.get::<Brain>(robot).unwrap();
        let (inputs, outputs) = brain.whole_size();
        let folder = std::env::temp_dir().join(format!("whole-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let file = folder.join("whole.bin");
        // Too small.
        let bytes = crate::walker::tests::fixed_network(inputs - 1, &vec![0.0; outputs], &[]);
        std::fs::write(&file, bytes).unwrap();
        let wrong = brain.choose(&Legs::Whole(file.clone())).unwrap_err();
        assert!(wrong.contains("2884 inputs and 26 outputs"), "{wrong}");
        let bytes = crate::walker::tests::fixed_network(inputs, &vec![0.0; outputs], &[]);
        std::fs::write(&file, bytes).unwrap();
        let legs = Legs::Whole(file);
        brain.choose(&legs).unwrap();
        brain.keep_ticks(true);
        let goal = Goal {
            thing_m: [0.5, 0.1, -0.2],
            place_m: [2.0, -0.3, 0.0],
        };
        let orders = Orders {
            goal: Some(goal),
            ..default()
        };
        let command = brain.orders(&legs, &orders);
        let mut circuit = world.get_mut::<Circuit>(robot).unwrap();
        circuit.set_depth_format(legs.depth_format());
        // It answers nothing, so every joint is held where it is. Like that it stands for a second, then topples
        // backwards.
        app.update();
        let began = app.world().get::<Transform>(robot).unwrap().translation;
        for _ in 0..TIMESTEP_HZ as usize / 2 {
            let mut circuit = app.world_mut().get_mut::<Circuit>(robot).unwrap();
            circuit.send_command(command);
            app.update();
        }
        std::fs::remove_dir_all(folder).unwrap();
        let world = app.world();
        let brain = world.get::<Brain>(robot).unwrap();
        assert_eq!(brain.mode(), Mode::Whole);
        assert!(world.get::<Transform>(robot).unwrap().up().y > 0.95);
        let ticks = brain.ticks();
        let last = ticks.last().unwrap();
        assert_eq!((last.inputs.len(), last.actions.len()), (inputs, outputs));
        // Where the thing is now from the trunk: it was told ahead along -Z.
        let trunk = world.get::<Transform>(robot).unwrap();
        let own = Goal::from_trunk(trunk, began + Vec3::new(-0.1, -0.2, -0.5));
        let [reckoned, _] = brain.goal().unwrap();
        let rows = inputs - crate::walker::WHOLE_PICTURES * crate::walker::WHOLE_PICTURE;
        let newest = rows - rows / crate::walker::FRAMES;
        for i in 0..3 {
            assert!((reckoned[i] - own[i]).abs() < 0.03, "{reckoned:?} {own:?}");
            assert!((last.inputs[newest + i] - own[i]).abs() < 0.03);
        }
    }

    /// Needs the humanoid in `$ROBOTS_BODIES`.
    #[test]
    fn a_network_is_replaced_while_the_robot_runs() {
        let Some(bodies) = std::env::var_os("ROBOTS_BODIES") else {
            return eprintln!("skipped: no $ROBOTS_BODIES");
        };
        let humanoid = Legged::with_hands(&robots().join("humanoid.ron"), bodies.as_ref()).unwrap();
        let (mut app, robot) = world_with(&humanoid);
        let brain = app.world().get::<Brain>(robot).unwrap();
        let (inputs, outputs) = brain.whole_size();
        let folder = std::env::temp_dir().join(format!("replaced-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let file = folder.join("whole.bin");
        let answers =
            |bias: f32| crate::walker::tests::fixed_network(inputs, &vec![bias; outputs], &[]);
        std::fs::write(&file, answers(0.0)).unwrap();
        let legs = Legs::Whole(file.clone());
        brain.choose(&legs).unwrap();
        brain.keep_ticks(true);
        let mut circuit = app.world_mut().get_mut::<Circuit>(robot).unwrap();
        circuit.set_depth_format(legs.depth_format());
        let run = |app: &mut App| {
            for _ in 0..TIMESTEP_HZ as usize / 4 {
                app.update();
            }
            let brain = app.world().get::<Brain>(robot).unwrap();
            assert_eq!(brain.mode(), Mode::Whole);
            brain.ticks().last().unwrap().actions.clone()
        };
        assert_eq!(run(&mut app), vec![0.0; outputs]);

        // A file of another robot's size is refused, and the robot goes on with what it has.
        std::fs::write(
            &file,
            crate::walker::tests::fixed_network(inputs - 1, &[0.1], &[]),
        )
        .unwrap();
        let reloads = humanoid.networks().reload();
        let refused = reloads.iter().find(|r| r.file == file).unwrap();
        assert!(refused.result.is_err());
        assert_eq!(reloads.iter().filter(|r| r.result.is_err()).count(), 1);
        assert_eq!(run(&mut app), vec![0.0; outputs]);

        std::fs::write(&file, answers(0.1)).unwrap();
        let reloads = app.world().get::<Brain>(robot).unwrap().networks().reload();
        assert!(reloads.iter().all(|r| r.result.is_ok()));
        assert_eq!(run(&mut app), vec![0.1; outputs]);
        std::fs::remove_dir_all(folder).unwrap();
    }

    /// Prints how far its reckoning is off after a walk of 4 m with turns:
    /// `cargo test --no-default-features reckons -- --ignored --nocapture`.
    #[test]
    #[ignore = "needs the humanoid's body, and only measures"]
    fn it_reckons_where_it_is() {
        let Some(bodies) = std::env::var_os("ROBOTS_BODIES") else {
            return eprintln!("skipped: no $ROBOTS_BODIES");
        };
        let humanoid = Legged::with_hands(&robots().join("humanoid.ron"), bodies.as_ref()).unwrap();
        // Ahead (m/s) and turning right (rad/s), for so many seconds: 4 m in all.
        let ways: [&[(f32, f32, f32)]; 3] = [
            &[(0.5, 0.0, 8.0)],
            &[
                (0.5, 0.0, 3.0),
                (0.3, 0.8, 2.0),
                (0.5, 0.0, 2.6),
                (0.3, -0.8, 2.0),
                (0.5, 0.0, 0.0),
            ],
            &[(0.4, 0.4, 4.0), (0.4, -0.5, 4.0), (0.3, 0.0, 2.7)],
        ];
        for legs in [Legs::Walk, Legs::Agility] {
            for (seed, way) in ways.iter().enumerate() {
                let mut app = headless_app(seed as u64);
                app.finish();
                app.cleanup();
                let floor = ArenaConfig {
                    size: 16.0,
                    obstacle_count: 0,
                    ..default()
                }
                .with_materials(&parts::catalog(), "concrete", "plywood")
                .unwrap();
                let world = app.world_mut();
                let mut commands = world.commands();
                ArenaLayout::generate(0, &floor)
                    .unwrap()
                    .spawn(&mut commands, &floor);
                let robot = humanoid.spawn(&mut commands, Transform::IDENTITY);
                world.flush();
                world.get::<Brain>(robot).unwrap().choose(&legs).unwrap();
                app.update();
                let began = *app.world().get::<Transform>(robot).unwrap();
                let mut walked = 0.0;
                let mut before = began.translation;
                // The last part again, standing, until it is still.
                let stand = [(0.0, 0.0, 1.5)];
                for (ahead, right, seconds) in way.iter().chain(&stand) {
                    let orders = Orders {
                        speeds: [*ahead, *right, 0.0],
                        ..default()
                    };
                    for _ in 0..(seconds * TIMESTEP_HZ as f32) as usize {
                        let world = app.world_mut();
                        let command = world.get::<Brain>(robot).unwrap().orders(&legs, &orders);
                        world
                            .get_mut::<Circuit>(robot)
                            .unwrap()
                            .send_command(command);
                        app.update();
                        let at = app.world().get::<Transform>(robot).unwrap().translation;
                        walked += at.distance(before);
                        before = at;
                    }
                }
                let world = app.world();
                let trunk = world.get::<Transform>(robot).unwrap();
                let brain = world.get::<Brain>(robot).unwrap();
                let (by_legs, by_speeds) = brain.reckoned().unwrap();
                let at = Goal::from_trunk(&began, trunk.translation);
                let ahead =
                    Goal::from_trunk(&began, trunk.translation + trunk.rotation * Vec3::NEG_Z);
                let turned = (ahead[1] - at[1]).atan2(ahead[0] - at[0]);
                // A thing 0.4 m ahead of where it ends, told when it began: how far off it now believes it.
                let thing = Vec2::new(at[0], at[1]) + Vec2::from_angle(turned) * 0.4;
                let off = |x: f32, y: f32, left_rad: f32| {
                    let believed = Vec2::from_angle(-left_rad).rotate(thing - Vec2::new(x, y));
                    believed.distance(Vec2::new(0.4, 0.0))
                };
                println!(
                    "{legs:?} way {seed}: walked {walked:.2} m, fell {}, is at {:.3} {:.3} up {:.3} turned {turned:.3}",
                    brain.mode() != Mode::Walking && brain.mode() != Mode::Climbing,
                    at[0],
                    at[1],
                    trunk.translation.y,
                );
                println!(
                    "  by legs   {:.3} {:.3} up {:.3} turned {:.3}: the thing is {:.3} m off",
                    by_legs[0],
                    by_legs[1],
                    by_legs[2],
                    by_legs[3],
                    off(by_legs[0], by_legs[1], by_legs[3]),
                );
                println!(
                    "  by speeds {:.3} {:.3} turned {:.3}: the thing is {:.3} m off",
                    by_speeds[0],
                    by_speeds[1],
                    by_speeds[2],
                    off(by_speeds[0], by_speeds[1], by_speeds[2]),
                );
            }
        }
    }

    fn world_with(humanoid: &Legged) -> (App, Entity) {
        let mut app = headless_app(1);
        app.finish();
        app.cleanup();
        let floor = ArenaConfig {
            obstacle_count: 0,
            ..default()
        }
        .with_materials(&parts::catalog(), "concrete", "plywood")
        .unwrap();
        let world = app.world_mut();
        let mut commands = world.commands();
        ArenaLayout::generate(0, &floor)
            .unwrap()
            .spawn(&mut commands, &floor);
        let robot = humanoid.spawn(&mut commands, Transform::IDENTITY);
        world.flush();
        (app, robot)
    }

    fn carton(name: &str, size: Vec3, kg: f32, pose: Transform) -> BodyTree {
        let cardboard = MaterialSpec {
            id: "cardboard".into(),
            density_kg_m3: 700.0,
            friction: 0.6,
            source: "estimate".into(),
            ..default()
        };
        let mut body = BodyDef::new(name, JointDef::Free).at(pose);
        let geom = GeomDef::new(name, Shape::Box(size), kg, cardboard);
        body.geoms.push(geom);
        BodyTree(body)
    }

    /// How far the hands are from where the angles told would put them, by the angles that the joints have (m).
    fn sag(world: &World, robot: Entity, humanoid: &Legged, told: &[f32]) -> [f32; 2] {
        let hands = world.get::<Brain>(robot).unwrap().hands().unwrap();
        let circuit = world.get::<Circuit>(robot).unwrap();
        let joints = hands.arm_joints(circuit).unwrap();
        let are: Vec<f32> = joints.iter().map(|j| j.angle_rad).collect();
        [0, 1].map(|side| {
            let arm = &humanoid.walker.arms[side];
            let of = |angles: &[f32]| arm.grip(&angles[5 * side..5 * side + 5]).at_m;
            of(&are).distance(of(told))
        })
    }

    /// Prints what it measures: `cargo test --no-default-features holds_a_block -- --ignored --nocapture`.
    #[test]
    #[ignore = "needs the humanoid's body, and only measures"]
    fn it_holds_a_block_out_in_front() {
        let Some(bodies) = std::env::var_os("ROBOTS_BODIES") else {
            return eprintln!("skipped: no $ROBOTS_BODIES");
        };
        let file = robots().join("humanoid.ron");
        // The left arm's shoulder pitch and elbow pitch: the forearm ahead beside the body, and the arm out.
        for (pose_name, pitch, elbow) in [("forearm ahead", -0.3, 1.5), ("arm out", -1.0, 0.5)] {
            for (how, peak, pose) in [
                ("standing, peak", true, Pose::Still),
                ("stepping, peak", true, Pose::Walk),
                ("stepping, normal", false, Pose::Walk),
            ] {
                for kg in [0.0, 0.15] {
                    let mut humanoid = Legged::with_hands(&file, bodies.as_ref()).unwrap();
                    humanoid.walker.arms_at_peak(peak);
                    let (mut app, robot) = world_with(&humanoid);
                    let brain = app.world().get::<Brain>(robot).unwrap();
                    let mut arms = brain.hands().unwrap().arm_start_rad.clone();
                    (arms[0], arms[3], arms[4]) = (pitch, elbow, -0.26);
                    let size = Vec3::new(0.05, 0.08, 0.05);
                    let run = |app: &mut App, width: f32, seconds: f32| {
                        let orders = Orders {
                            grippers_m: [width, 0.0],
                            arms_rad: Some(arms.clone()),
                            pose,
                            ..default()
                        };
                        for _ in 0..(seconds * TIMESTEP_HZ as f32) as usize {
                            let world = app.world_mut();
                            let command = world
                                .get::<Brain>(robot)
                                .unwrap()
                                .orders(&Legs::Walk, &orders);
                            world
                                .get_mut::<Circuit>(robot)
                                .unwrap()
                                .send_command(command);
                            app.update();
                        }
                    };
                    run(&mut app, size.z + 0.004, 3.0);
                    let palm = |world: &World| {
                        let hands = world.get::<Brain>(robot).unwrap().hands().unwrap();
                        let bodies = &world.get::<TreeBodies>(robot).unwrap().0;
                        *world
                            .get::<Transform>(bodies[&hands.grippers[0].pads[0].0])
                            .unwrap()
                    };
                    let mut block = None;
                    if kg > 0.0 {
                        let world = app.world_mut();
                        let hands = world.get::<Brain>(robot).unwrap().hands().unwrap();
                        let at = hands.places(world, robot).unwrap()[0];
                        let pose =
                            Transform::from_translation(at).with_rotation(palm(world).rotation);
                        // Its long side along the fingers' hinge, its 5 cm across the pads.
                        let turned = pose * Transform::from_rotation(Quat::from_rotation_z(0.0));
                        block = Some(world.spawn(carton("block", size, kg, turned)).id());
                    }
                    run(&mut app, size.z - 0.01, 1.0);
                    let in_hand = |world: &World| {
                        let at = world.get::<Transform>(block?)?.translation;
                        Some(palm(world).compute_affine().inverse().transform_point3(at))
                    };
                    let held = in_hand(app.world());
                    run(&mut app, size.z - 0.01, 3.0);
                    let world = app.world();
                    let brain = world.get::<Brain>(robot).unwrap();
                    let hands = brain.hands().unwrap();
                    let slipped = held.zip(in_hand(world)).map(|(a, b)| a.distance(b));
                    let touching = block.and_then(|b| hands.touching(world, robot, b));
                    let trunk = world.get::<Transform>(robot).unwrap();
                    let hand = Goal::from_trunk(trunk, hands.places(world, robot).unwrap()[0]);
                    println!(
                        "{pose_name}, {how}, block {kg} kg: hand at {hand:.2?} from the trunk, sags {:.3} m, \
                         block slipped {slipped:.3?} m, pads on it {:?}, mode {:?}",
                        sag(world, robot, &humanoid, &arms)[0],
                        touching.map(|t| t[0]),
                        brain.mode(),
                    );
                }
            }
        }
    }

    /// Prints what it measures: `cargo test --no-default-features holds_a_box -- --ignored --nocapture`. Half the
    /// box is a block in each hand, which loads the arms as a box between the hands does.
    #[test]
    #[ignore = "needs the humanoid's body, and only measures"]
    fn it_holds_a_box_with_both_arms() {
        let Some(bodies) = std::env::var_os("ROBOTS_BODIES") else {
            return eprintln!("skipped: no $ROBOTS_BODIES");
        };
        let humanoid = Legged::with_hands(&robots().join("humanoid.ron"), bodies.as_ref()).unwrap();
        for kg in [0.0, 0.1, 0.2, 0.3, 0.5, 1.0, 1.5, 2.0] {
            let (mut app, robot) = world_with(&humanoid);
            let brain = app.world().get::<Brain>(robot).unwrap();
            // The forearms ahead, as the contract's arms that hold something in front.
            let ends = &brain.hands().unwrap().arm_ends_rad;
            let holding = walker::HOLDING.iter().zip(ends);
            let arms: Vec<f32> = holding
                .map(|(a, (low, high))| low + (high - low) * (a + 1.0) / 2.0)
                .collect();
            let size = Vec3::new(0.05, 0.08, 0.05);
            let run = |app: &mut App, width: f32, seconds: f32| {
                let orders = Orders {
                    grippers_m: [width; 2],
                    arms_rad: Some(arms.clone()),
                    pose: Pose::Still,
                    ..default()
                };
                for _ in 0..(seconds * TIMESTEP_HZ as f32) as usize {
                    let world = app.world_mut();
                    let brain = world.get::<Brain>(robot).unwrap();
                    let command = brain.orders(&Legs::Walk, &orders);
                    let mut circuit = world.get_mut::<Circuit>(robot).unwrap();
                    circuit.send_command(command);
                    app.update();
                }
            };
            run(&mut app, size.z + 0.004, 3.0);
            let world = app.world_mut();
            let hands = world.get::<Brain>(robot).unwrap().hands().unwrap();
            let places = hands.places(world, robot).unwrap();
            let trunk = *world.get::<Transform>(robot).unwrap();
            let high = Goal::from_trunk(&trunk, places[0])[2] + trunk.translation.y;
            let before = sag(world, robot, &humanoid, &arms);
            let palms: Vec<Quat> = (0..2)
                .map(|side| {
                    let bodies = &world.get::<TreeBodies>(robot).unwrap().0;
                    let palm = bodies[&hands.grippers[side].pads[0].0];
                    world.get::<Transform>(palm).unwrap().rotation
                })
                .collect();
            let mut blocks = Vec::new();
            for side in 0..2 {
                if kg > 0.0 {
                    let pose = Transform::from_translation(places[side]).with_rotation(palms[side]);
                    blocks.push(world.spawn(carton("block", size, kg / 2.0, pose)).id());
                }
            }
            run(&mut app, size.z - 0.01, 4.0);
            let world = app.world();
            let hands = world.get::<Brain>(robot).unwrap().hands().unwrap();
            let now = sag(world, robot, &humanoid, &arms);
            let held: Vec<bool> = blocks
                .iter()
                .enumerate()
                .map(|(side, b)| hands.touching(world, robot, *b).unwrap()[side] == [true; 2])
                .collect();
            println!(
                "{kg} kg in all, hands {high:.2} m over the floor: they sag {:.3} and {:.3} m more than \
                 without, held {held:?}, up {:.2}, {:?}",
                now[0] - before[0],
                now[1] - before[1],
                world.get::<Transform>(robot).unwrap().up().y,
                world.get::<Brain>(robot).unwrap().mode(),
            );
        }
    }
}
