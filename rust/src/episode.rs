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
use serde::Deserialize;

use crate::arm::{self, Arm, Sight};
use crate::config::Settings;
use crate::course::{Course, spawn_post, tags};
use crate::explored::Explored;
use crate::look;
use crate::places::{Fall, Place, spawn_stairs, stairs_ahead};
use crate::table::{Table, Thing};
use crate::walker::{self, CAMERA_PX, DEPTH_PX, Shared, Walker};
use crate::wheeled::{Odometry, Wheeled};

/// Time for the robot to settle on its wheels and for its electronics to start.
pub const SETTLE_UPDATES: usize = 12;

/// A robot and what moves it.
#[derive(Clone)]
pub enum Machine {
    Wheels(Box<RobotBuild>, Box<Wheeled>),
    Legs(Box<JointedBuild>, Box<Walker>),
    Arm(Box<JointedBuild>, Box<Arm>),
}

impl Machine {
    pub fn netlist(&self) -> &Netlist {
        match self {
            Machine::Wheels(build, _) => &build.netlist,
            Machine::Legs(build, _) | Machine::Arm(build, _) => &build.netlist,
        }
    }

    pub fn report(&self) -> &Report {
        match self {
            Machine::Wheels(build, _) => &build.report,
            Machine::Legs(build, _) | Machine::Arm(build, _) => &build.report,
        }
    }

    pub fn wheel_base(&self) -> Option<&WheelBase> {
        match self {
            Machine::Wheels(_, wheeled) => Some(&wheeled.base),
            Machine::Legs(..) | Machine::Arm(..) => None,
        }
    }

    /// Part indices of the joint drives, in the order of the design.
    pub fn drives(&self) -> Vec<usize> {
        let (Machine::Legs(build, _) | Machine::Arm(build, _)) = self else {
            return Vec::new();
        };
        let joints = build.design.joints.iter();
        let drive = |name: &str| build.netlist.part(&JointedBuild::drive(name));
        joints.filter_map(|j| Some(drive(&j.name)?.0)).collect()
    }

    pub fn arm(&self) -> Option<&Arm> {
        match self {
            Machine::Arm(_, arm) => Some(arm),
            _ => None,
        }
    }

    /// Numbers in one action.
    pub fn action_size(&self) -> usize {
        match self {
            Machine::Wheels(_, wheeled) => wheeled.actions().len(),
            Machine::Legs(..) => Walker::ACTIONS,
            Machine::Arm(_, arm) => arm.action_size(),
        }
    }

    fn command(&self, action: &[f32]) -> PolicyCommand {
        let mut command = PolicyCommand::default();
        match self {
            Machine::Wheels(_, wheeled) => {
                for (&channel, value) in wheeled.actions().iter().zip(action) {
                    command[channel] = *value;
                }
            }
            Machine::Legs(..) => command[..action.len()].copy_from_slice(action),
            Machine::Arm(_, arm) => return arm.command(action),
        }
        command
    }

    /// On its feet or wheels, unless there is a `posture` for a robot with legs.
    fn spawn(
        &self,
        commands: &mut Commands,
        at: Transform,
        posture: Option<&Posture>,
        computer: &str,
    ) -> Entity {
        match self {
            Machine::Wheels(build, wheeled) => {
                spawn_robot(commands, build, at, wheeled.firmware(computer))
            }
            Machine::Legs(build, walker) => {
                let (walker, doing) = walker.launch();
                let robot = match posture {
                    Some(posture) => spawn_posed(commands, build, posture, walker),
                    None => spawn_jointed(commands, build, at, walker),
                };
                commands.entity(robot).insert(Doing(doing));
                robot
            }
            Machine::Arm(build, arm) => {
                let (arm, sight) = arm.launch();
                let robot = spawn_jointed(commands, build, at, arm);
                commands.entity(robot).insert(Looking(sight));
                robot
            }
        }
    }
}

#[derive(Clone)]
pub struct EpisodeConfig {
    pub machine: Machine,
    pub layout: RobotLayout,
    pub arena: ArenaConfig,
    /// Used instead of the arena.
    pub room: Option<Furnished>,
    /// On the table of an arm.
    pub thing: Option<Thing>,
    /// Where a robot falls that starts fallen.
    pub place: Place,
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
const DEPTH_HZ: f32 = 15.0;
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
    /// A camera that measures distances.
    pub depth: Option<usize>,
    pub drives: Vec<usize>,
}

impl RobotLayout {
    pub fn new(machine: &Machine) -> Result<Self, String> {
        let parts = &machine.netlist().parts;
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
            depth: find(|m| matches!(m, Model::Camera(c) if c.depth.is_some())),
            drives: machine.drives(),
        })
    }
}

/// Only designs for a body from elsewhere name one.
#[derive(Deserialize)]
struct Kind {
    body: Option<String>,
}

/// `design` is the contents of `file`, whose folder may have one with the same name that holds
/// networks. `bodies` has a folder for every body.
pub fn load_robot(
    file: &Path,
    design: &str,
    settings: &Settings,
    bodies: &Path,
) -> Result<Machine, String> {
    let mut catalog: PartCatalog = parts::catalog();
    for dir in &settings.parts_dirs {
        catalog
            .load_dir(dir.as_ref())
            .map_err(|e| format!("{dir}: {e}"))?;
    }
    let wrong = |e: String| format!("{}:{e}", file.display());
    let options =
        ron::Options::default().with_default_extension(ron::extensions::Extensions::IMPLICIT_SOME);
    let kind: Kind = options.from_str(design).map_err(|e| wrong(e.to_string()))?;
    if kind.body.is_some() {
        let design = JointedDesign::from_ron(design).map_err(wrong)?;
        let extras = file.with_extension("");
        if design.bolted {
            let (build, arm) = arm::load(&design, bodies, &catalog, &extras)?;
            return Ok(Machine::Arm(Box::new(build), Box::new(arm)));
        }
        let (build, walker) = walker::load(&design, bodies, &catalog, &extras)?;
        return Ok(Machine::Legs(Box::new(build), Box::new(walker)));
    }
    let design = RobotDesign::from_ron(design).map_err(wrong)?;
    let build = build_robot(&design, &catalog).map_err(|r| r.to_string())?;
    let wheeled = Wheeled::new(&build, settings.max_steer)?;
    Ok(Machine::Wheels(Box::new(build), Box::new(wheeled)))
}

/// The running episode in a simulated world.
#[derive(Resource, Clone)]
pub struct Episode {
    pub robot: Entity,
    pub goal: Vec2,
    pub odometry: Odometry,
    pub collided: bool,
    /// Time spent touching anything but the floor.
    pub touching_s: f32,
    /// Of a furnished room.
    pub explored: Option<Explored>,
    /// The room, if it is furnished.
    pub room: Option<Arc<RoomLayout>>,
    pub stairs: Option<Stairs>,
    /// Shortest way to the post of a course.
    pub way_m: Option<f32>,
    /// The newest picture and its number, counted from 1.
    pub picture: Option<(u64, Arc<Picture>)>,
    pub table: Option<Table>,
    /// What lies on the table.
    pub thing: Option<Entity>,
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
    stairs: Option<Stairs>,
    way_m: Option<f32>,
    table: Option<Table>,
}

fn sample_scene(config: &EpisodeConfig, rng: &mut ChaCha8Rng) -> Result<Scene, String> {
    if let Some(arm) = config.machine.arm() {
        let table = Table::sample(&config.world, config.thing.as_ref(), arm.rest_m(), rng);
        let empty = ArenaConfig {
            obstacle_count: 0,
            ..config.arena.clone()
        };
        return Ok(Scene {
            arena: Some(ArenaLayout::generate(0, &empty)?),
            room: None,
            start: table.base.translation.xz(),
            heading: 0.0,
            goal: table.base.transform_point(table.goal_m).xz(),
            stairs: None,
            way_m: None,
            table: Some(table),
        });
    }
    if config.world.course {
        return sample_course(config, rng);
    }
    let Some(furnished) = &config.room else {
        let (mut arena, heading, mut goal) = sample_arena(config, rng)?;
        let stairs = config.world.stairs_m.map(|rise| {
            let rise_m = sample(rng, rise);
            stairs_ahead(rise_m, heading, rng)
        });
        if let Some(stairs) = &stairs {
            let ahead = stairs.at.normalize();
            goal = stairs.at + ahead * (stairs.length_m() + 0.8);
            if goal.abs().max_element() > arena.size / 2.0 - 0.5 {
                return Err("stairs need an arena of at least 12 m".into());
            }
            let start = Vec2::ZERO;
            arena.obstacles.retain(|block| {
                let middle = block.center.xz();
                let nearest = start + ahead * (middle - start).dot(ahead).clamp(0.0, goal.length());
                middle.distance(nearest) > stairs.width_m / 2.0 + block.size.xz().length() / 2.0
            });
        }
        return Ok(Scene {
            arena: Some(arena),
            room: None,
            start: Vec2::ZERO,
            heading,
            goal,
            stairs,
            way_m: None,
            table: None,
        });
    };
    let room = RoomLayout::generate(rng.random(), &furnished.config, &furnished.objects)?;
    Ok(Scene {
        start: room.start,
        heading: room.heading,
        goal: room.pieces[room.target].at,
        arena: None,
        stairs: room.platform.clone(),
        room: Some(Arc::new(room)),
        way_m: None,
        table: None,
    })
}

fn sample_course(config: &EpisodeConfig, rng: &mut ChaCha8Rng) -> Result<Scene, String> {
    let scene = |course: Course, arena, room| Scene {
        arena,
        room,
        start: course.start,
        heading: course.heading,
        goal: course.post,
        stairs: None,
        way_m: Some(course.way_m),
        table: None,
    };
    let Some(furnished) = &config.room else {
        let course = Course::slalom(rng)?;
        let empty = ArenaConfig {
            obstacle_count: 0,
            ..config.arena.clone()
        };
        let mut arena = ArenaLayout::generate(0, &empty)?;
        arena.obstacles = course.blocks.clone();
        return Ok(scene(course, Some(arena), None));
    };
    for _ in 0..20 {
        let room = RoomLayout::generate(rng.random(), &furnished.config, &furnished.objects)?;
        if let Some(course) = Course::in_room(&room, rng) {
            return Ok(scene(course, None, Some(Arc::new(room))));
        }
    }
    Err("found no room with a place far enough for the post: use larger rooms".into())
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
        mut stairs,
        way_m,
        table,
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

    let pose =
        Transform::from_xyz(start.x, 0.0, start.y).with_rotation(Quat::from_rotation_y(heading));
    let pose = table.as_ref().map_or(pose, |t| t.base);
    let fall = match &config.machine {
        Machine::Legs(_, walker) if config.world.fallen => {
            Some(Fall::random(config.place, walker, start, &mut rng))
        }
        _ => None,
    };
    let mut commands = world.commands();
    if let Some(arena) = &arena {
        let lighting = config.arena.lighting.as_ref().map(|lighting| {
            let seed = rng.random();
            Lighting::generate(seed, arena.size, arena.obstacles.len(), lighting)
        });
        arena.spawn_lit(&mut commands, &config.arena, lighting.as_ref());
        let wood = config.arena.obstacle_material.as_ref();
        let wood = wood.expect("set in SimConfig");
        if let Some(stairs) = &stairs {
            spawn_stairs(stairs, &mut commands, wood);
        }
        if let Some(fall) = &fall {
            fall.spawn(&mut commands, wood);
            stairs = fall.stairs.clone().or(stairs);
        }
    }
    if let (Some(room), Some(furnished)) = (&room, &config.room) {
        let floor = config
            .arena
            .floor_material
            .as_ref()
            .expect("set in SimConfig");
        room.spawn(&mut commands, &furnished.objects, floor);
    }
    let wood = config.arena.obstacle_material.as_ref();
    let wood = wood.expect("set in SimConfig");
    let thing = table.as_ref().and_then(|t| t.spawn(&mut commands, wood));
    let computer = &config.layout.computer_name;
    let robot = config.machine.spawn(
        &mut commands,
        pose,
        fall.as_ref().map(|f| &f.posture),
        computer,
    );
    if let Some(table) = &table {
        commands.spawn((
            Goal,
            ShapeVisual::new(Shape::Sphere(0.008), Color::srgb(0.2, 0.8, 0.3)),
            Transform::from_translation(table.base.transform_point(table.goal_m)),
        ));
    } else if way_m.is_some() {
        spawn_post(goal, &mut commands, wood);
    } else if config.world.marker {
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
    // Drawn last, so that a seed keeps its arena, light and battery with and without wind.
    let weather = draw_weather(&config.world, &mut rng);
    world.insert_resource(weather);

    let mut circuit = world
        .get_mut::<Circuit>(robot)
        .expect("robot has a circuit");
    let rate_hz = TIMESTEP_HZ as f32 / config.updates_per_action as f32;
    let macs = match &config.machine {
        Machine::Wheels(..) | Machine::Arm(..) => config.world.macs,
        Machine::Legs(_, walker) => walker.macs(),
    };
    circuit.set_workload(Workload::macs(macs));
    circuit.set_vision(config.world.vision_s.map(|seconds| Vision {
        workload: Workload::measured(seconds),
        rate_hz,
    }));
    circuit.expose(&weather);
    circuit.warm_up(rate_hz, ambient);
    if let Some(arm) = config.machine.arm() {
        circuit.send_command(arm.command(&arm.rest_action()));
    }
    match config.world.picture_px {
        Some((width, height)) => circuit.set_picture_format(PictureFormat {
            width,
            height,
            rate_hz,
            samples: SAMPLES,
        }),
        None => circuit.set_filming(false),
    }
    // Only the pilot for courses looks for things as small as a mug, and it takes three times as long.
    let (depth_px, depth_hz) = if config.machine.arm().is_some() {
        (look::PX, look::RATE_HZ)
    } else if way_m.is_some() || config.world.fine_depth {
        (CAMERA_PX, DEPTH_HZ)
    } else {
        (DEPTH_PX, DEPTH_HZ)
    };
    circuit.set_depth_format(DepthFormat {
        width: depth_px.0,
        height: depth_px.1,
        rate_hz: depth_hz,
    });
    if way_m.is_some() {
        circuit.look_for_tags(tags(goal), TagFormat::default());
    }
    if let Some(battery) = config.layout.battery {
        let name = config.machine.netlist().name(battery).to_string();
        circuit.set_battery_soc(&name, soc);
    }
    world.insert_resource(Episode {
        robot,
        goal,
        odometry: Odometry::starting_at(heading),
        collided: false,
        touching_s: 0.0,
        explored: room
            .as_ref()
            .map(|r| Explored::new(r, config.world.robot_radius_m)),
        room,
        stairs,
        way_m,
        picture: None,
        table,
        thing,
    });
    Ok(())
}

/// What the robot's program tells about itself.
#[derive(Component)]
pub struct Doing(pub Arc<Shared>);

/// What the program of an arm says that it sees.
#[derive(Component)]
pub struct Looking(pub Arc<Sight>);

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

fn draw_weather(settings: &Settings, rng: &mut ChaCha8Rng) -> Weather {
    let wind_mps = settings.wind_mps.map_or(Vec3::ZERO, |range| {
        let from = rng.random_range(-PI..PI);
        Quat::from_rotation_y(from) * Vec3::X * sample(rng, range)
    });
    Weather {
        wind_mps,
        gusts: settings.wind_gusts,
        visibility_m: settings.visibility_m.map(|range| sample(rng, range)),
        floor_friction: settings.floor_friction.map(|range| sample(rng, range)),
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
        .any(|e| world.get::<Floor>(e).is_none() && Some(e) != episode.thing);
    episode.collided |= touched_something;
    if touched_something {
        episode.touching_s += 1.0 / TIMESTEP_HZ as f32;
    }
    if let (Some(explored), Some(pose)) =
        (&mut episode.explored, world.get::<Transform>(episode.robot))
    {
        explored.visit(pose.translation.xz());
    }
    if let Some(mut circuit) = world.get_mut::<Circuit>(episode.robot) {
        notice_picture(&mut circuit, &mut episode, config);
        if let Some(base) = config.machine.wheel_base() {
            let dt = 1.0 / TIMESTEP_HZ as f32;
            let imu = config.layout.imu;
            episode.odometry.update(&circuit, base, imu, dt);
        }
    }
    world.insert_resource(episode);
}

pub fn act(world: &mut World, config: &EpisodeConfig, action: &[f32]) {
    let robot = world.resource::<Episode>().robot;
    if let Some(mut circuit) = world.get_mut::<Circuit>(robot) {
        circuit.send_command(config.machine.command(action));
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

/// A robot with joints, in MuJoCo's XML format: one with legs alone on its floor, an arm with its table
/// and what lies on it.
pub fn export(config: &EpisodeConfig) -> Result<String, String> {
    if config.machine.wheel_base().is_some() {
        return Err("only robots with joints can be exported".into());
    }
    let mut app = headless_app(0);
    app.finish();
    app.cleanup();
    let world = app.world_mut();
    let arena = ArenaConfig {
        obstacle_count: 0,
        ..config.arena.clone()
    };
    let layout = ArenaLayout::generate(0, &arena)?;
    layout.spawn_lit(&mut world.commands(), &arena, None);
    let mut commands = world.commands();
    let (robot, thing) = match &config.machine {
        Machine::Legs(_, walker) => {
            let program = (**walker).clone();
            let robot = spawn_jointed(&mut commands, &walker.plain, Transform::IDENTITY, program);
            (robot, None)
        }
        machine => {
            let mut rng = ChaCha8Rng::seed_from_u64(0);
            let arm = machine.arm().expect("not on wheels");
            let table = Table::sample(&config.world, config.thing.as_ref(), arm.rest_m(), &mut rng);
            let wood = config.arena.obstacle_material.as_ref();
            let thing = table.spawn(&mut commands, wood.expect("set in SimConfig"));
            let computer = &config.layout.computer_name;
            (
                machine.spawn(&mut commands, table.base, None, computer),
                thing,
            )
        }
    };
    world.flush();
    let mut text = export_mjcf(world)?;
    for tree in [Some(robot), thing].into_iter().flatten() {
        text = text.replace(&format!("{}/", tree.to_bits()), "");
    }
    Ok(text)
}
