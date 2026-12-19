//! One robot in one random arena with a goal: everything that happens between two resets.

use std::f32::consts::PI;
use std::path::Path;
use std::sync::Arc;

use bevy::app::Main;
use bevy::prelude::*;
use engine::prelude::*;
use framework::prelude::*;
use objects::{Objects, RoomConfig, RoomLayout};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::config::Settings;
use crate::wheeled::{Odometry, Wheeled};

/// Time for the robot to settle on its wheels and for its electronics to start.
pub const SETTLE_UPDATES: usize = 12;

#[derive(Clone)]
pub struct EpisodeConfig {
    pub build: RobotBuild,
    pub wheeled: Wheeled,
    pub layout: RobotLayout,
    pub arena: ArenaConfig,
    /// Used instead of the arena.
    pub room: Option<Furnished>,
    /// Simulation updates (1/60 s) per action.
    pub updates_per_action: usize,
    pub world: Settings,
}

/// A room with real objects.
#[derive(Clone)]
pub struct Furnished {
    pub objects: Arc<Objects>,
    pub config: RoomConfig,
}

/// Light paths per pixel of a picture that a policy sees.
const SAMPLES: u32 = 9;
const MARKER_RADIUS_M: f32 = 0.08;
const MARKER_HEIGHT_M: f32 = 0.3;

/// Which parts of the robot are read, and what their readings mean.
#[derive(Clone)]
pub struct RobotLayout {
    pub ranges: Vec<usize>,
    pub range_max_m: Vec<f32>,
    pub imu: Option<usize>,
    pub computer: usize,
    pub computer_name: String,
    pub battery: Option<usize>,
    pub camera: Option<usize>,
}

impl RobotLayout {
    pub fn new(build: &RobotBuild) -> Result<Self, String> {
        let parts = &build.netlist.parts;
        let find = |want: fn(&Model) -> bool| parts.iter().position(|(_, s)| want(&s.model));
        let computer = find(|m| matches!(m, Model::Computer { .. })).ok_or(
            "the robot has no onboard computer to run a policy: add one, such as \
                 `raspberry-pi-5`, with 5 V and its TX and RX wired to the microcontroller, as in \
                 robots_gym's rover_pi.ron",
        )?;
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
            computer,
            computer_name: parts[computer].0.clone(),
            battery: find(|m| matches!(m, Model::Battery { .. })),
            camera: find(|m| matches!(m, Model::Camera(_))),
        })
    }
}

/// `file` is only for messages about `design`, its contents.
pub fn load_robot(file: &Path, design: &str, parts_dirs: &[String]) -> Result<RobotBuild, String> {
    let mut catalog: PartCatalog = parts::catalog();
    for dir in parts_dirs {
        catalog
            .load_dir(dir.as_ref())
            .map_err(|e| format!("{dir}: {e}"))?;
    }
    let design = RobotDesign::from_ron(design).map_err(|e| format!("{}:{e}", file.display()))?;
    build_robot(&design, &catalog).map_err(|r| r.to_string())
}

/// The running episode in a simulated world.
#[derive(Resource, Clone)]
pub struct Episode {
    pub robot: Entity,
    pub goal: Vec2,
    pub odometry: Odometry,
    pub collided: bool,
    /// The room, if it is furnished.
    pub room: Option<Arc<RoomLayout>>,
    /// The newest picture and its number, counted from 1.
    pub picture: Option<(u64, Arc<Picture>)>,
}

pub fn heading_of(pose: &Transform) -> f32 {
    let f = pose.forward();
    (-f.x).atan2(-f.z)
}

/// What surrounds the robot, and where it starts.
struct Scene {
    arena: Option<ArenaLayout>,
    room: Option<Arc<RoomLayout>>,
    start: Vec2,
    heading: f32,
    goal: Vec2,
}

fn sample_scene(config: &EpisodeConfig, rng: &mut ChaCha8Rng) -> Result<Scene, String> {
    let Some(furnished) = &config.room else {
        let (arena, heading, goal) = sample_arena(config, rng)?;
        return Ok(Scene {
            arena: Some(arena),
            room: None,
            start: Vec2::ZERO,
            heading,
            goal,
        });
    };
    let room = RoomLayout::generate(rng.random(), &furnished.config, &furnished.objects)?;
    Ok(Scene {
        start: room.start,
        heading: room.heading,
        goal: room.pieces[room.target].at,
        arena: None,
        room: Some(Arc::new(room)),
    })
}

/// An arena, the robot's heading in it, and a goal.
fn sample_arena(
    config: &EpisodeConfig,
    rng: &mut ChaCha8Rng,
) -> Result<(ArenaLayout, f32, Vec2), String> {
    let reach = config.arena.size / 2.0 - config.world.goal_clearance_m;
    let (near, far) = config.world.goal_distance_m;
    if reach > 0.0 {
        for _ in 0..100 {
            let arena = ArenaLayout::generate(rng.random(), &config.arena)?;
            let heading = rng.random_range(-PI..PI);
            for _ in 0..1000 {
                let goal = Vec2::new(
                    rng.random_range(-reach..reach),
                    rng.random_range(-reach..reach),
                );
                if arena.is_free(goal, config.world.goal_clearance_m)
                    && (near..=far).contains(&goal.length())
                {
                    return Ok((arena, heading, goal));
                }
            }
        }
    }
    Err(format!(
        "found no room for a goal {near} to {far} m away in a {} m arena: use fewer or smaller \
         obstacles, or other goal settings",
        config.arena.size
    ))
}

/// Replaces the world's arena, robot and goal with new ones drawn from `seed`.
pub fn start(world: &mut World, config: &EpisodeConfig, seed: u64) -> Result<(), String> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let Scene {
        arena,
        room,
        start,
        heading,
        goal,
    } = sample_scene(config, &mut rng)?;
    let old: Vec<Entity> = world
        .query_filtered::<Entity, Or<(
            With<StaticGeom>,
            With<SimBody>,
            With<BodyTree>,
            With<Lamp>,
            With<Goal>,
        )>>()
        .iter(world)
        .collect();
    for entity in old {
        world.despawn(entity);
    }
    reseed(world, seed);

    let ambient = AmbientTemperature(sample(&mut rng, config.world.ambient_c));
    let soc = sample(&mut rng, config.world.battery_soc);
    world.insert_resource(ambient);

    let firmware = config.wheeled.firmware(&config.layout.computer_name);
    let pose =
        Transform::from_xyz(start.x, 0.0, start.y).with_rotation(Quat::from_rotation_y(heading));
    let mut commands = world.commands();
    if let Some(arena) = &arena {
        let lighting = config.arena.lighting.as_ref().map(|lighting| {
            let seed = rng.random();
            Lighting::generate(seed, arena.size, arena.obstacles.len(), lighting)
        });
        arena.spawn_lit(&mut commands, &config.arena, lighting.as_ref());
    }
    if let (Some(room), Some(furnished)) = (&room, &config.room) {
        let floor = config
            .arena
            .floor_material
            .as_ref()
            .expect("set in SimConfig");
        room.spawn(&mut commands, &furnished.objects, floor);
    }
    let robot = spawn_robot(&mut commands, &config.build, pose, firmware);
    if config.world.marker {
        let shape = Shape::Cylinder {
            radius: MARKER_RADIUS_M,
            length: MARKER_HEIGHT_M,
        };
        let material = config
            .arena
            .obstacle_material
            .clone()
            .expect("set in SimConfig");
        commands.spawn((
            Goal,
            StaticGeom(
                GeomDef::new("marker", shape, 0.0, material).colored(Color::srgb(0.9, 0.12, 0.05)),
            ),
            Transform::from_xyz(goal.x, MARKER_HEIGHT_M / 2.0, goal.y),
        ));
    } else if room.is_none() {
        commands.spawn((
            Goal,
            ShapeVisual::new(
                Shape::Cylinder {
                    radius: 0.2,
                    length: 0.002,
                },
                Color::srgb(0.2, 0.8, 0.3),
            ),
            Transform::from_xyz(goal.x, 0.002, goal.y),
        ));
    }
    world.flush();

    let mut circuit = world
        .get_mut::<Circuit>(robot)
        .expect("robot has a circuit");
    let rate_hz = TIMESTEP_HZ as f32 / config.updates_per_action as f32;
    circuit.set_workload(Workload::macs(config.world.macs));
    circuit.set_vision(config.world.vision_s.map(|seconds| Vision {
        workload: Workload::measured(seconds),
        rate_hz,
    }));
    circuit.warm_up(rate_hz, ambient);
    circuit.set_picture_format(PictureFormat {
        width: config.world.picture_px.0,
        height: config.world.picture_px.1,
        rate_hz,
        samples: SAMPLES,
    });
    if let Some(battery) = config.layout.battery {
        let name = config.build.netlist.name(battery).to_string();
        circuit.set_battery_soc(&name, soc);
    }
    world.insert_resource(Episode {
        robot,
        goal,
        odometry: Odometry::starting_at(heading),
        collided: false,
        room,
        picture: None,
    });
    Ok(())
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

/// Hands each new picture to the vision model.
fn notice_picture(circuit: &mut Circuit, episode: &mut Episode, config: &EpisodeConfig) {
    let cameras = &circuit.state.cameras;
    let camera = config.layout.camera.and_then(|c| cameras.get(&c));
    let Some(newest) = camera.and_then(|c| c.picture.clone()) else {
        return;
    };
    let number = match &episode.picture {
        Some((_, last)) if Arc::ptr_eq(last, &newest) => return,
        Some((number, _)) => number + 1,
        None => 1,
    };
    episode.picture = Some((number, newest));
    circuit.look_at(number);
}

/// Call after every simulation update: integrates odometry and remembers collisions.
pub fn observe_update(world: &mut World, config: &EpisodeConfig) {
    let Some(mut episode) = world.get_resource::<Episode>().cloned() else {
        return;
    };
    let touched_something = world
        .resource::<Physics>()
        .touching(episode.robot)
        .any(|e| world.get::<Floor>(e).is_none());
    episode.collided |= touched_something;
    if let Some(mut circuit) = world.get_mut::<Circuit>(episode.robot) {
        notice_picture(&mut circuit, &mut episode, config);
        episode.odometry.update(
            &circuit,
            &config.wheeled.base,
            config.layout.imu,
            1.0 / TIMESTEP_HZ as f32,
        );
    }
    world.insert_resource(episode);
}

pub fn act(world: &mut World, config: &EpisodeConfig, action: &[f32]) {
    let robot = world.resource::<Episode>().robot;
    if let Some(mut circuit) = world.get_mut::<Circuit>(robot) {
        let mut command = PolicyCommand::default();
        for (&channel, value) in config.wheeled.actions().iter().zip(action) {
            command[channel] = *value;
        }
        circuit.send_command(command);
    }
}

/// A headless world for one environment of a [`crate::VecSim`]. Can move between threads.
pub struct HeadlessSim {
    world: World,
}

impl HeadlessSim {
    pub fn new(config: &EpisodeConfig, seed: u64) -> Result<Self, String> {
        let mut app = headless_app(seed);
        app.finish();
        app.cleanup();
        let mut sim = Self {
            world: std::mem::take(app.world_mut()),
        };
        sim.reset(config, seed)?;
        Ok(sim)
    }

    pub fn reset(&mut self, config: &EpisodeConfig, seed: u64) -> Result<(), String> {
        start(&mut self.world, config, seed)?;
        self.advance(config, SETTLE_UPDATES);
        Ok(())
    }

    pub fn step(&mut self, config: &EpisodeConfig, action: &[f32]) {
        act(&mut self.world, config, action);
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

    pub fn world_mut(&mut self) -> &mut World {
        &mut self.world
    }
}
