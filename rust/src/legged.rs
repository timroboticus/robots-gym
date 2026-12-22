//! The humanoid for Rust programs: load it, spawn it into any engine world, drive it, and choose the network that
//! moves its legs while it runs.

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, PoisonError};

use bevy::prelude::*;
use engine::prelude::*;
use framework::prelude::*;

use crate::network::Network;
use crate::walker::{self, Choice, DEPTH_PX, FULL, LEGS_FULL, Mode, NINJA_FULL, Shared, Walker};

const DEPTH_HZ: f32 = 15.0;

/// The folder of the robots that come with this crate, such as `humanoid.ron`.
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
    /// A `policy.bin` that `agility.py` or `stairs.py` in the training module made, read again each time.
    File(PathBuf),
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

    /// Stands it at `at`, with a [`Brain`]. Its depth camera works without a window or graphics card.
    pub fn spawn(&self, commands: &mut Commands, at: Transform) -> Entity {
        let (walker, shared) = self.walker.launch();
        let brain = Brain {
            shared,
            size: walker.climber_size(),
            stairs: walker.stairs().cloned().map(Arc::new),
            agility: walker.agility().cloned().map(Arc::new),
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
                circuit.set_depth_format(DepthFormat {
                    width: DEPTH_PX.0,
                    height: DEPTH_PX.1,
                    rate_hz: DEPTH_HZ,
                });
            });
        robot
    }
}

/// On a robot that [`Legged::spawn`] made: chooses its network, and tells what it is doing.
#[derive(Component)]
pub struct Brain {
    shared: Arc<Shared>,
    size: (usize, usize),
    stairs: Option<Arc<Network>>,
    agility: Option<Arc<Network>>,
}

impl Brain {
    /// Takes over at its next step, or once it is up again.
    pub fn choose(&self, legs: &Legs) -> Result<(), String> {
        let own = |network: &Option<Arc<Network>>, name: &str| {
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
                let bytes = std::fs::read(file).map_err(|e| wrong(e.to_string()))?;
                let network = Network::load(&bytes, self.size.0, self.size.1).map_err(wrong)?;
                Choice::Always(Arc::new(network), NINJA_FULL)
            }
        };
        let choose = &self.shared.choose;
        *choose.lock().unwrap_or_else(PoisonError::into_inner) = Some(choice);
        Ok(())
    }

    pub fn mode(&self) -> Mode {
        const MODES: [Mode; 6] = [
            Mode::Walking,
            Mode::Fallen,
            Mode::GettingUp,
            Mode::Climbing,
            Mode::Kneeling,
            Mode::Standing,
        ];
        MODES[self.shared.mode.load(Ordering::Relaxed) as usize]
    }

    /// For [`Circuit::send_command`]: speed ahead (m/s), turning right (rad/s) and speed to the right (m/s), each
    /// kept within what `legs` can.
    pub fn command(legs: &Legs, speeds: [f32; 3]) -> PolicyCommand {
        let full = match legs {
            Legs::Own | Legs::Walk => LEGS_FULL,
            Legs::Stairs => FULL,
            Legs::Agility | Legs::File(_) => NINJA_FULL,
        };
        let mut command = PolicyCommand::default();
        for i in 0..3 {
            command[i] = (speeds[i] / full[i]).clamp(-1.0, 1.0);
        }
        command
    }
}
