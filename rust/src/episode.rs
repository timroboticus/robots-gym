//! One robot in one random arena with a goal: everything that happens between two resets.

use std::collections::BTreeMap;
use std::f32::consts::{PI, TAU};

use bevy::app::Main;
use bevy::prelude::*;
use engine::arena::{ArenaConfig, ArenaLayout};
use engine::catalog::{Model, PartCatalog};
use engine::circuit::SimRng;
use engine::prelude::*;
use framework::prelude::*;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

const FLOOR: &str = "floor";
/// Time for the robot to settle on its wheels and for its electronics to start.
pub const SETTLE_UPDATES: usize = 12;

#[derive(Clone)]
pub struct EpisodeConfig {
    pub build: RobotBuild,
    pub pins: DrivePins,
    pub layout: RobotLayout,
    pub arena: ArenaConfig,
    /// Simulation updates (1/60 s) per action.
    pub updates_per_action: usize,
    pub macs: f64,
    pub max_steer: f32,
    pub goal_distance_m: (f32, f32),
    pub goal_clearance_m: f32,
    pub ambient_c: (f32, f32),
    pub battery_soc: (f32, f32),
}

/// Which parts of the robot are read, and what their readings mean.
#[derive(Clone)]
pub struct RobotLayout {
    pub ranges: Vec<usize>,
    pub range_max_m: Vec<f32>,
    pub imu: Option<usize>,
    /// Left and right wheel encoders.
    pub encoders: [usize; 2],
    pub counts_per_rad: [f32; 2],
    pub wheel_radius_m: f32,
    pub computer: usize,
    pub computer_name: String,
    pub battery: Option<usize>,
}

impl RobotLayout {
    pub fn new(build: &RobotBuild) -> Result<Self, String> {
        let parts = &build.netlist.parts;
        let find = |want: fn(&Model) -> bool| parts.iter().position(|(_, s)| want(&s.model));
        let mut encoders: BTreeMap<bool, (usize, f32)> = BTreeMap::new();
        for mount in &build.design.mounts {
            let Mount::Shaft { encoder, motor } = mount else {
                continue;
            };
            let left = build
                .design
                .mounts
                .iter()
                .any(|m| matches!(m, Mount::LeftWheel { motor: left } if left == motor));
            if let (Some((e, spec)), Some((_, motor))) =
                (build.netlist.part(encoder), build.netlist.part(motor))
                && let (
                    Model::Encoder {
                        counts_per_motor_rev,
                        ..
                    },
                    Model::DcMotor { gear_ratio, .. },
                ) = (&spec.model, &motor.model)
            {
                encoders.insert(left, (e, counts_per_motor_rev * gear_ratio / TAU));
            }
        }
        let (Some(left), Some(right)) = (encoders.get(&true), encoders.get(&false)) else {
            return Err("the robot needs an encoder on both wheel motors for odometry".into());
        };
        let computer = find(|m| matches!(m, Model::Computer { .. }))
            .ok_or("the robot has no onboard computer to run a policy")?;
        let (ranges, range_max_m) = parts
            .iter()
            .enumerate()
            .filter_map(|(i, (_, s))| match s.model {
                Model::RangeSensor { max_range_m, .. } => Some((i, max_range_m)),
                _ => None,
            })
            .unzip();
        Ok(Self {
            ranges,
            range_max_m,
            imu: find(|m| matches!(m, Model::Imu { .. })),
            encoders: [left.0, right.0],
            counts_per_rad: [left.1, right.1],
            wheel_radius_m: build.design.base.wheel_radius_m,
            computer,
            computer_name: parts[computer].0.clone(),
            battery: find(|m| matches!(m, Model::Battery { .. })),
        })
    }
}

pub fn load_robot(design: &str, parts_dirs: &[String]) -> Result<RobotBuild, String> {
    let mut catalog: PartCatalog = parts::catalog();
    for dir in parts_dirs {
        catalog
            .load_dir(dir.as_ref())
            .map_err(|e| format!("{dir}: {e}"))?;
    }
    build_robot(&RobotDesign::from_ron(design)?, &catalog).map_err(|r| r.to_string())
}

/// The running episode in a simulated world.
#[derive(Resource, Clone)]
pub struct Episode {
    pub robot: Entity,
    pub goal: Vec2,
    pub odometry: Odometry,
    pub collided: bool,
}

/// Where the robot believes it is: wheel encoders for distance, the gyro for heading. Starts at
/// the true pose and drifts from there.
#[derive(Clone, Copy, Debug, Default)]
pub struct Odometry {
    pub position: Vec2,
    pub heading: f32,
    counts: [i64; 2],
}

impl Odometry {
    fn update(&mut self, circuit: &Circuit, layout: &RobotLayout, dt: f32) {
        let state = &circuit.state;
        let counts = layout
            .encoders
            .map(|e| state.encoder_counts.get(&e).copied().unwrap_or(0));
        let turned =
            |side: usize| (counts[side] - self.counts[side]) as f32 / layout.counts_per_rad[side];
        // The motors are mirrored, so the right one counts backward when driving forward.
        let distance = (turned(0) - turned(1)) / 2.0 * layout.wheel_radius_m;
        self.counts = counts;
        if let Some(imu) = layout.imu.filter(|&i| state.powered[i])
            && let Some(reading) = state.imus.get(&imu)
        {
            self.heading = wrap(self.heading + reading.gyro_rad_s.y * dt);
        }
        self.position += forward(self.heading) * distance;
    }
}

/// Heading 0 looks along −Z; positive turns left. Positions are (x, z).
fn forward(heading: f32) -> Vec2 {
    Vec2::new(-heading.sin(), -heading.cos())
}

fn wrap(angle: f32) -> f32 {
    (angle + PI).rem_euclid(TAU) - PI
}

pub fn heading_of(pose: &Transform) -> f32 {
    let f = pose.forward();
    (-f.x).atan2(-f.z)
}

/// Replaces the world's arena, robot and goal with new ones drawn from `seed`.
pub fn start(world: &mut World, config: &EpisodeConfig, seed: u64) {
    let old: Vec<Entity> = world
        .query_filtered::<Entity, Or<(With<StaticGeom>, With<SimBody>, With<BodyTree>, With<Goal>)>>()
        .iter(world)
        .collect();
    for entity in old {
        world.despawn(entity);
    }
    world.insert_resource(SimRng(ChaCha8Rng::seed_from_u64(seed ^ 0x5EED)));

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let arena = ArenaLayout::generate(rng.random(), &config.arena);
    let heading = rng.random_range(-PI..PI);
    let goal = sample_goal(&arena, config, &mut rng);
    let ambient = AmbientTemperature(sample(&mut rng, config.ambient_c));
    let soc = sample(&mut rng, config.battery_soc);
    world.insert_resource(ambient);

    let firmware = PolicyDrive {
        pins: config.pins.clone(),
        computer: config.layout.computer_name.clone(),
        timeout_s: 0.5,
        max_steer: config.max_steer,
    };
    let pose = Transform::from_rotation(Quat::from_rotation_y(heading));
    let mut commands = world.commands();
    arena.spawn(&mut commands, &config.arena);
    let robot = spawn_robot(&mut commands, &config.build, pose, firmware);
    commands.spawn((
        Goal,
        ShapeVisual::new(
            VisualShape::Cylinder {
                radius: 0.2,
                height: 0.002,
            },
            Color::srgb(0.2, 0.8, 0.3),
        ),
        Transform::from_xyz(goal.x, 0.002, goal.y),
    ));
    world.flush();

    let mut circuit = world
        .get_mut::<Circuit>(robot)
        .expect("robot has a circuit");
    circuit.set_workload(Workload { macs: config.macs });
    circuit.warm_up(60.0 / config.updates_per_action as f32, ambient);
    if let Some(battery) = config.layout.battery {
        let name = config.build.netlist.name(battery).to_string();
        circuit.set_battery_soc(&name, soc);
    }
    world.insert_resource(Episode {
        robot,
        goal,
        odometry: Odometry {
            heading,
            ..default()
        },
        collided: false,
    });
}

/// Marks the goal's visual.
#[derive(Component)]
pub struct Goal;

fn sample(rng: &mut ChaCha8Rng, (low, high): (f32, f32)) -> f32 {
    if low < high {
        rng.random_range(low..high)
    } else {
        low
    }
}

fn sample_goal(arena: &ArenaLayout, config: &EpisodeConfig, rng: &mut ChaCha8Rng) -> Vec2 {
    let reach = arena.size / 2.0 - config.goal_clearance_m;
    loop {
        let p = Vec2::new(
            rng.random_range(-reach..reach),
            rng.random_range(-reach..reach),
        );
        let (near, far) = config.goal_distance_m;
        let free = arena.obstacles.iter().all(|b| {
            p.distance(b.center.xz()) > b.size.xz().length() / 2.0 + config.goal_clearance_m
        });
        if free && (near..=far).contains(&p.length()) {
            return p;
        }
    }
}

/// Call after every simulation update: integrates odometry and remembers collisions.
pub fn observe_update(world: &mut World, config: &EpisodeConfig) {
    let Some(mut episode) = world.get_resource::<Episode>().cloned() else {
        return;
    };
    let touched_something = world
        .resource::<Physics>()
        .touching(episode.robot)
        .any(|e| world.get::<Name>(e).is_none_or(|n| n.as_str() != FLOOR));
    episode.collided |= touched_something;
    if let Some(circuit) = world.get::<Circuit>(episode.robot) {
        episode
            .odometry
            .update(circuit, &config.layout, 1.0 / TIMESTEP_HZ as f32);
    }
    world.insert_resource(episode);
}

pub fn act(world: &mut World, action: [f32; 2]) {
    let robot = world.resource::<Episode>().robot;
    if let Some(mut circuit) = world.get_mut::<Circuit>(robot) {
        let mut command = PolicyCommand::default();
        command[THROTTLE] = action[0];
        command[STEER] = action[1];
        circuit.send_command(command);
    }
}

/// A headless world for one environment of a [`crate::VecSim`]. Can move between threads.
pub struct HeadlessSim {
    world: World,
}

impl HeadlessSim {
    pub fn new(config: &EpisodeConfig, seed: u64) -> Self {
        let mut app = headless_app(seed);
        app.finish();
        app.cleanup();
        let mut sim = Self {
            world: std::mem::take(app.world_mut()),
        };
        sim.reset(config, seed);
        sim
    }

    pub fn reset(&mut self, config: &EpisodeConfig, seed: u64) {
        start(&mut self.world, config, seed);
        self.advance(config, SETTLE_UPDATES);
    }

    pub fn step(&mut self, config: &EpisodeConfig, action: [f32; 2]) {
        act(&mut self.world, action);
        self.advance(config, config.updates_per_action);
    }

    fn advance(&mut self, config: &EpisodeConfig, updates: usize) {
        for _ in 0..updates {
            // What `App::update` does for an app without sub-apps.
            self.world.run_schedule(Main);
            self.world.clear_trackers();
            observe_update(&mut self.world, config);
        }
    }

    pub fn world(&self) -> &World {
        &self.world
    }
}
