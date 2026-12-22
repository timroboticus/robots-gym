//! One robot in one random arena with a goal: everything that happens between two resets.

use std::f32::consts::PI;
use std::path::Path;
use std::sync::Arc;

use bevy::app::Main;
use bevy::prelude::*;
use engine::prelude::*;
use framework::prelude::*;
use objects::{FurnishConfig, Objects, Recipe, RoomConfig, RoomLayout};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::Deserialize;

use crate::arm::{self, Arm, Sight};
use crate::config::Settings;
use crate::course::{Course, spawn_post, tags};
use crate::duck::{self, Duck, Gait};
use crate::explored::Explored;
use crate::kiwi::{self, Kiwi, Omni, lies_on_floor};
use crate::look;
use crate::places::{FALL_CLEAR_M, FALL_TRIES, Fall, Place, spawn_stairs, stairs_ahead};
use crate::table::{Table, Thing};
use crate::walker::{self, CAMERA_PX, DEPTH_PX, Shared, Walker};
use crate::wheeled::{Odometry, Wheeled};

/// Time for the robot to settle on its wheels and for its electronics to start.
pub const SETTLE_UPDATES: usize = 12;
/// A robot that starts fallen is dropped and lands before the episode begins: a link that hits the floor at 2 m/s
/// goes 3 mm into it for a few steps, as contacts stop it within their time constant. Landed is every body slower
/// than this for [`LANDED_UPDATES`], which ends before its firmware (calm for 0.3 s) starts to get up.
const LANDED_MPS: f32 = 0.15;
const LANDED_UPDATES: usize = 6;
/// At most, after settling.
const LAND_UPDATES: usize = 120;

/// A robot and what moves it.
#[derive(Clone)]
pub enum Machine {
    Wheels(Box<RobotBuild>, Box<Wheeled>),
    Legs(Box<JointedBuild>, Box<Walker>),
    Duck(Box<JointedBuild>, Box<Duck>),
    Arm(Box<JointedBuild>, Box<Arm>),
    Kiwi(Box<JointedBuild>, Box<Kiwi>),
}

impl Machine {
    pub fn netlist(&self) -> &Netlist {
        match self {
            Machine::Wheels(build, _) => &build.netlist,
            Machine::Legs(build, _)
            | Machine::Duck(build, _)
            | Machine::Arm(build, _)
            | Machine::Kiwi(build, _) => &build.netlist,
        }
    }

    pub fn report(&self) -> &Report {
        match self {
            Machine::Wheels(build, _) => &build.report,
            Machine::Legs(build, _)
            | Machine::Duck(build, _)
            | Machine::Arm(build, _)
            | Machine::Kiwi(build, _) => &build.report,
        }
    }

    pub fn wheel_base(&self) -> Option<&WheelBase> {
        match self {
            Machine::Wheels(_, wheeled) => Some(&wheeled.base),
            _ => None,
        }
    }

    /// Part indices of the joint drives, in the order of the design.
    pub fn drives(&self) -> Vec<usize> {
        self.drives_where(|joint| !joint.by_speed)
    }

    /// Those that turn omni wheels.
    pub fn wheel_drives(&self) -> Vec<usize> {
        self.drives_where(|joint| joint.by_speed)
    }

    fn drives_where(&self, want: impl Fn(&DrivenJoint) -> bool) -> Vec<usize> {
        let build = match self {
            Machine::Wheels(..) => return Vec::new(),
            Machine::Legs(build, _)
            | Machine::Duck(build, _)
            | Machine::Arm(build, _)
            | Machine::Kiwi(build, _) => build,
        };
        let joints = build.design.joints.iter().filter(|j| want(j));
        let drive = |name: &str| build.netlist.part(&JointedBuild::drive(name));
        joints.filter_map(|j| Some(drive(&j.name)?.0)).collect()
    }

    /// Of everything that has a temperature and damage.
    fn health_names(&self, computer: &str) -> Result<Vec<String>, String> {
        let mut world = World::new();
        let robot = self.spawn(&mut world.commands(), Transform::IDENTITY, None, computer);
        world.flush();
        let parts = (world.get::<Circuit>(robot), world.get::<BodyTree>(robot));
        let (Some(circuit), Some(body)) = parts else {
            return Err("the robot has no circuit or no body".into());
        };
        let driven = circuit.driven_bodies();
        Ok(health_names(self.netlist(), &body.0, &driven))
    }

    /// Bolted to a table.
    pub fn at_table(&self) -> bool {
        matches!(self, Machine::Arm(..))
    }

    /// Grippers of a robot on legs, with `hands=True`.
    pub fn hands(&self) -> &[walker::HandJoint] {
        match self {
            Machine::Legs(_, walker) => &walker.hands,
            _ => &[],
        }
    }

    pub fn kiwi(&self) -> Option<&Kiwi> {
        match self {
            Machine::Kiwi(_, kiwi) => Some(kiwi),
            _ => None,
        }
    }

    /// What a robot with an arm does until it gets its first action, which keeps it as it starts.
    pub fn rest_action(&self) -> Option<Vec<f32>> {
        match self {
            Machine::Arm(_, arm) => Some(arm.rest_action()),
            Machine::Kiwi(_, kiwi) => Some(kiwi.rest_action()),
            _ => None,
        }
    }

    pub fn arm(&self) -> Option<&Arm> {
        match self {
            Machine::Arm(_, arm) => Some(arm),
            Machine::Kiwi(_, kiwi) => Some(&kiwi.arm),
            _ => None,
        }
    }

    /// Numbers in one action.
    pub fn action_size(&self) -> usize {
        match self {
            Machine::Wheels(_, wheeled) => wheeled.actions().len(),
            Machine::Legs(_, walker) => walker.action_size(),
            Machine::Duck(..) => Duck::ACTIONS,
            Machine::Arm(_, arm) => arm.action_size(),
            Machine::Kiwi(_, kiwi) => kiwi.action_size(),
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
            Machine::Legs(..) | Machine::Duck(..) => {
                command[..action.len()].copy_from_slice(action)
            }
            Machine::Arm(_, arm) => return arm.command(action),
            Machine::Kiwi(_, kiwi) => return kiwi.command(action),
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
            Machine::Duck(build, duck) => spawn_jointed(commands, build, at, (**duck).clone()),
            Machine::Arm(build, arm) => {
                let (arm, sight) = arm.launch();
                let robot = spawn_jointed(commands, build, at, arm);
                commands.entity(robot).insert(Looking(sight));
                robot
            }
            Machine::Kiwi(build, kiwi) => spawn_jointed(commands, build, at, (**kiwi).clone()),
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
    /// Designs of the robot that episodes draw from, if `world.variants` names a file.
    pub variety: Option<Arc<crate::variety::Variety>>,
}

/// A room with real objects.
#[derive(Clone)]
pub struct Furnished {
    pub objects: Arc<Objects>,
    pub config: RoomConfig,
    /// Rooms from a recipe instead of `config`.
    pub recipe: Option<Arc<(Recipe, FurnishConfig)>>,
}

impl EpisodeConfig {
    /// Rooms from recipes have dirt, as specks.
    pub fn has_dirt(&self) -> bool {
        self.room.as_ref().is_some_and(|r| r.recipe.is_some())
    }
}

impl Furnished {
    pub fn make(&self, seed: u64) -> Result<RoomLayout, String> {
        match &self.recipe {
            Some(recipe) => RoomLayout::furnish(seed, &recipe.0, &recipe.1, &self.objects),
            None => RoomLayout::generate(seed, &self.config, &self.objects),
        }
    }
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
    /// A second one that only takes pictures, such as at the wrist.
    pub wrist_camera: Option<usize>,
    /// A camera that measures distances.
    pub depth: Option<usize>,
    pub switches: Vec<usize>,
    pub drives: Vec<usize>,
    /// Of omni wheels.
    pub wheel_drives: Vec<usize>,
    /// Drives that tell their temperature.
    pub thermometers: Vec<usize>,
    /// Parts that a robot can do without, if it has to.
    pub dispensable: Vec<usize>,
    pub health_names: Vec<String>,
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
            wrist_camera: parts
                .iter()
                .enumerate()
                .filter(|(_, (_, s))| matches!(&s.model, Model::Camera(_)))
                .nth(1)
                .map(|(i, _)| i),
            depth: find(|m| matches!(m, Model::Camera(c) if c.depth.is_some())),
            switches: parts
                .iter()
                .enumerate()
                .filter(|(_, (_, s))| matches!(s.model, Model::Switch { .. }))
                .map(|(i, _)| i)
                .collect(),
            thermometers: machine
                .drives()
                .into_iter()
                .filter(|&d| {
                    matches!(
                        parts[d].1.model,
                        Model::Servo {
                            thermometer: true,
                            ..
                        }
                    )
                })
                .collect(),
            dispensable: dispensable(machine),
            health_names: machine.health_names(&parts[computer].0)?,
            drives: machine.drives(),
            wheel_drives: machine.wheel_drives(),
        })
    }
}

/// Sensors, lamps and single joints.
fn dispensable(machine: &Machine) -> Vec<usize> {
    let netlist = machine.netlist();
    let joints = machine.drives();
    let of_joint = |part| joints.iter().any(|d| netlist.drives[d].motor == part);
    let parts = netlist.parts.iter().enumerate();
    let lost = parts.filter(|(i, (_, spec))| match spec.model {
        Model::RangeSensor { .. } | Model::Imu { .. } | Model::Switch { .. } => true,
        Model::Lamp { .. } => true,
        Model::Encoder { .. } => netlist.drives.values().all(|d| d.encoder != *i),
        _ => of_joint(*i),
    });
    lost.map(|(i, _)| i).collect()
}

/// Wear that a robot starts with, for `WorldConfig.wear` and `broken`.
fn draw_wear(config: &EpisodeConfig, rng: &mut ChaCha8Rng) -> Wear {
    let mut wear = Wear::default();
    let mut add = |name: &str, share: f32| {
        let mut damage = Damage::default();
        damage[Cause::Wear as usize] = f64::from(share);
        wear.0.insert(name.into(), damage);
    };
    if let Some(range) = config.world.wear {
        for name in &config.layout.health_names {
            add(name, sample(rng, range));
        }
    }
    for name in &config.world.broken_parts {
        add(name, 1.0);
    }
    let (few, many) = config.world.broken;
    if many > 0 {
        let count = rng.random_range(few..=many);
        let dispensable = &config.layout.dispensable;
        for i in rand::seq::index::sample(rng, dispensable.len(), count) {
            add(config.machine.netlist().name(dispensable[i]), 1.0);
        }
    }
    wear
}

/// Whether something is broken that the robot can't do without.
pub fn unusable(circuit: &Circuit, layout: &RobotLayout) -> bool {
    let mut items = circuit.health.items.iter().enumerate();
    items.any(|(i, item)| item.broken() && !layout.dispensable.contains(&i))
}

/// Only designs for a body from elsewhere name one.
#[derive(Deserialize)]
pub(crate) struct Kind {
    pub body: Option<String>,
    #[serde(default)]
    pub omni: Option<Omni>,
    #[serde(default)]
    pub gait: Option<Gait>,
    #[serde(default)]
    hands: Option<walker::Hands>,
    #[serde(default)]
    pub bolted: bool,
}

impl Kind {
    pub fn of(design: &str) -> Result<Self, String> {
        let options = ron::Options::default()
            .with_default_extension(ron::extensions::Extensions::IMPLICIT_SOME);
        options.from_str(design).map_err(|e| e.to_string())
    }
}

/// `design` is the contents of `file`, whose folder may have one with the same name that holds
/// networks. `bodies` has a folder for every body. `body` replaces the text of the robot's own body.
pub fn load_robot(
    file: &Path,
    design: &str,
    settings: &Settings,
    bodies: &Path,
    body: Option<&str>,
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
        let hands = match (&kind.hands, settings.hands) {
            (_, false) => None,
            (Some(hands), true) if kind.omni.is_none() && kind.gait.is_none() && !design.bolted => {
                Some(hands)
            }
            _ => return Err(format!("{}: this robot has no `hands`", file.display())),
        };
        let extras = file.with_extension("");
        if let Some(omni) = kind.omni {
            let (build, kiwi) = kiwi::load(&design, &omni, bodies, &catalog, &extras, body)?;
            return Ok(Machine::Kiwi(Box::new(build), Box::new(kiwi)));
        }
        if let Some(gait) = kind.gait {
            let (build, duck) = duck::load(&design, &gait, bodies, &catalog, &extras, body)?;
            return Ok(Machine::Duck(Box::new(build), Box::new(duck)));
        }
        if design.bolted {
            let (build, arm) = arm::load(&design, bodies, &catalog, &extras, body)?;
            return Ok(Machine::Arm(Box::new(build), Box::new(arm)));
        }
        let mut design = design;
        design.bolted = settings.rig.is_some();
        let (build, mut walker) = walker::load(&design, bodies, &catalog, &extras, hands, body)?;
        if settings.clean {
            walker.on_flat_floors();
            walker.with_arms_at_peak();
        }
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
    /// Uneven ground of the arena.
    pub terrain: Option<Arc<Terrain>>,
    /// Shortest way to the post of a course.
    pub way_m: Option<f32>,
    /// The newest picture and its number, counted from 1.
    pub picture: Option<(u64, Arc<Picture>)>,
    pub table: Option<Table>,
    /// What lies on the table, or on the floor for a robot that drives to it.
    pub thing: Option<Entity>,
    /// Of a room to clean.
    pub chores: Option<crate::clean::Chores>,
    pub objects: Option<Arc<Objects>>,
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
    /// A thing on the floor.
    thing: Option<Transform>,
    chores: Option<crate::clean::Plan>,
}

fn sample_scene(
    config: &EpisodeConfig,
    roughness: Option<f32>,
    rng: &mut ChaCha8Rng,
) -> Result<Scene, String> {
    if let Machine::Arm(_, arm) = &config.machine {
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
            thing: None,
            chores: None,
        });
    }
    if config.world.course {
        return sample_course(config, rng);
    }
    let Some(furnished) = &config.room else {
        let (mut arena, heading, mut goal) = sample_arena(config, roughness, rng)?;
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
            arena.keep_flat(&stairs.blocks());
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
            thing: None,
            chores: None,
        });
    };
    if config.machine.kiwi().is_some() && config.world.thing.is_some() {
        return sample_errand(config, furnished, rng);
    }
    if config.world.clean {
        return sample_chores(furnished, config.world.rig.as_deref(), rng);
    }
    let room = furnished.make(rng.random())?;
    Ok(Scene {
        start: room.start,
        heading: room.heading,
        goal: room.pieces[room.target].at,
        arena: None,
        stairs: room.platform.clone(),
        room: Some(Arc::new(room)),
        way_m: None,
        table: None,
        thing: None,
        chores: None,
    })
}

/// A room to clean.
fn sample_chores(
    furnished: &Furnished,
    rig: Option<&str>,
    rng: &mut ChaCha8Rng,
) -> Result<Scene, String> {
    for _ in 0..50 {
        let room = furnished.make(rng.random())?;
        let plan = match (furnished.recipe.as_ref(), rig) {
            (Some(_), _) => crate::clean::tool_plan(&room, rng),
            (None, Some(what)) => {
                crate::clean::Plan::rig(&room, room.objects(&furnished.objects), what, rng)?
            }
            (None, None) => crate::clean::Plan::draw(&room, room.objects(&furnished.objects), rng),
        };
        if let Some(plan) = plan {
            return Ok(Scene {
                start: plan.start,
                heading: plan.heading,
                goal: plan.start,
                arena: None,
                stairs: None,
                room: Some(Arc::new(room)),
                way_m: None,
                table: None,
                thing: None,
                chores: Some(plan),
            });
        }
    }
    Err("found no room with space for everything to clean: use rooms of 5 m or more".into())
}

/// A thing on the floor, to bring back to the start.
fn sample_errand(
    config: &EpisodeConfig,
    furnished: &Furnished,
    rng: &mut ChaCha8Rng,
) -> Result<Scene, String> {
    let thing = config.thing.as_ref().expect("checked by the caller");
    for _ in 0..100 {
        let room = furnished.make(rng.random())?;
        // Nobody could tell which one is meant.
        if room.pieces.iter().any(|p| thing.is_like(p.object)) {
            continue;
        }
        if let Some((at, turned)) = lies_on_floor(&room, config.world.robot_radius_m, rng) {
            let turned = match thing {
                Thing::Block => turned,
                // A block looks the same after a quarter turn.
                Thing::Object(..) => 4.0 * turned,
            };
            return Ok(Scene {
                arena: None,
                start: room.start,
                heading: room.heading,
                goal: room.start,
                stairs: None,
                room: Some(Arc::new(room)),
                way_m: None,
                table: None,
                thing: Some(thing.stands(at, Quat::from_rotation_y(turned))),
                chores: None,
            });
        }
    }
    Err("found no room with a free way to a thing on the floor: use larger rooms".into())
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
        thing: None,
        chores: None,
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
        let room = furnished.make(rng.random())?;
        if let Some(course) = Course::in_room(&room, rng) {
            return Ok(scene(course, None, Some(Arc::new(room))));
        }
    }
    Err("found no room with a place far enough for the post: use larger rooms".into())
}

/// An arena, the robot's heading in it, and a goal.
fn sample_arena(
    config: &EpisodeConfig,
    roughness: Option<f32>,
    rng: &mut ChaCha8Rng,
) -> Result<(ArenaLayout, f32, Vec2), String> {
    let terrain = ArenaConfig {
        terrain: roughness.map(TerrainConfig::rough),
        ..config.arena.clone()
    };
    let reach = config.arena.size / 2.0 - config.world.goal_clearance_m;
    let (near, far) = config.world.goal_distance_m;
    if reach > 0.0 {
        for _ in 0..100 {
            let arena = ArenaLayout::generate(rng.random(), &terrain)?;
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

/// Replaces the world's arena, robot and goal with new ones drawn from `seed`. With `keep`, the robot goes on as
/// worn as it is, unless it is unusable.
pub fn start(
    world: &mut World,
    config: &EpisodeConfig,
    seed: u64,
    keep: bool,
) -> Result<(), String> {
    let last = world.get_resource::<Episode>().map(|e| e.robot);
    let last = last.filter(|_| keep).and_then(|r| world.get::<Circuit>(r));
    let kept = last.filter(|c| !unusable(c, &config.layout));
    let kept = kept.map(|c| c.health.wear());
    // The same robot keeps how it was built.
    let built = match (&kept, world.get_resource::<Spread>()) {
        (Some(_), Some(spread)) => spread.seed,
        _ => seed,
    };
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let roughness = config.world.terrain.map(|range| {
        let mut own = ChaCha8Rng::seed_from_u64(seed ^ TERRAIN_SALT);
        sample(&mut own, range)
    });
    let Scene {
        arena,
        room,
        start,
        heading,
        goal,
        mut stairs,
        way_m,
        table,
        thing,
        chores,
    } = sample_scene(config, roughness, &mut rng)?;
    let ground = |at: Vec2| arena.as_ref().map_or(0.0, |a| a.height_at(at));
    let (start_y, goal_y) = (ground(start), ground(goal));
    let radius = config.world.robot_radius_m;
    let start_y = start_y + room.as_ref().map_or(0.0, |r| r.floor_height(start, radius));
    let terrain = arena.as_ref().and_then(|a| a.terrain.clone());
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
    if world.contains_resource::<Dirt>() {
        let specks: Vec<Entity> = world
            .query_filtered::<Entity, With<Speck>>()
            .iter(world)
            .collect();
        for entity in specks {
            world.despawn(entity);
        }
        world.insert_resource(Dirt::new(seed));
    }
    reseed(world, seed);

    let ambient = AmbientTemperature(sample(&mut rng, config.world.ambient_c));
    let soc = sample(&mut rng, config.world.battery_soc);
    world.insert_resource(ambient);

    let pose = Transform::from_xyz(start.x, start_y, start.y)
        .with_rotation(Quat::from_rotation_y(heading));
    let pose = table.as_ref().map_or(pose, |t| t.base);
    let fall = match &config.machine {
        Machine::Legs(build, walker) if config.world.fallen => {
            // A random posture can put a hand into the robot's legs or below the floor, which MuJoCo then pushes
            // out with hundreds of newtons before it has even fallen.
            let hands: Vec<&str> = walker
                .hands
                .iter()
                .flat_map(|h| h.pads.iter().map(|p| p.0.as_str()))
                .collect();
            let mut fall = Fall::random(config.place, walker, start, &mut rng);
            for _ in 0..FALL_TRIES {
                if hands.is_empty() || !build.overlaps(&fall.posture, &hands) {
                    break;
                }
                fall = Fall::random(config.place, walker, start, &mut rng);
            }
            let low = build.lowest(&fall.posture);
            if low < FALL_CLEAR_M {
                fall.posture.trunk.translation.y += FALL_CLEAR_M - low;
            }
            Some(fall)
        }
        _ => None,
    };
    let mut arena = arena;
    if let (Some(arena), Some(fall)) = (&mut arena, &fall) {
        let stairs = fall.stairs.iter().flat_map(Stairs::blocks);
        let around: Vec<Block> = fall.blocks.iter().cloned().chain(stairs).collect();
        arena
            .obstacles
            .retain(|o| around.iter().all(|b| !o.overlaps(b, 0.0)));
    }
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
    let chores = match (&chores, &config.room, &room) {
        (Some(plan), Some(furnished), Some(room)) => {
            Some(plan.spawn(&mut commands, room.objects(&furnished.objects)))
        }
        (Some(plan), Some(furnished), None) => Some(plan.spawn(&mut commands, &furnished.objects)),
        _ => None,
    };
    let wood = config.arena.obstacle_material.as_ref();
    let wood = wood.expect("set in SimConfig");
    let on_floor = thing.zip(config.thing.as_ref());
    let on_floor = on_floor.map(|(at, thing)| commands.spawn(BodyTree(thing.body(at, wood))).id());
    let thing = table
        .as_ref()
        .and_then(|t| t.spawn(&mut commands, wood))
        .or(on_floor);
    let computer = &config.layout.computer_name;
    // In a rig the trunk is bolted where it would stand.
    let rig = config.world.rig.as_ref().map(|_| Posture {
        trunk: pose * Transform::from_xyz(0.0, crate::clean::RIG_TRUNK_M, 0.0),
        angles_rad: match &config.machine {
            Machine::Legs(build, _) => build.design.joints.iter().map(|j| j.start_rad).collect(),
            _ => Vec::new(),
        },
    });
    let robot = config.machine.spawn(
        &mut commands,
        pose,
        fall.as_ref().map(|f| &f.posture).or(rig.as_ref()),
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
            Transform::from_xyz(goal.x, goal_y + MARKER_HEIGHT_M / 2.0, goal.y),
        ));
    } else if room.is_none() || on_floor.is_some() {
        commands.spawn((
            Goal,
            ShapeVisual::new(
                Shape::Cylinder {
                    radius: 0.2,
                    length: 0.002,
                },
                Color::srgb(0.2, 0.8, 0.3),
            ),
            Transform::from_xyz(goal.x, goal_y + 0.002, goal.y),
        ));
    }
    world.flush();
    let mut chores = chores;
    if let (Some(chores), Some(room), Some(furnished)) = (&mut chores, &room, &config.room) {
        if furnished.recipe.is_some() {
            crate::clean::adopt(world, chores, room, room.objects(&furnished.objects));
        } else {
            let mut dirt = world.resource_mut::<Dirt>();
            crate::clean::scatter(
                &mut dirt,
                &chores.fixtures,
                config.world.dirt_specks,
                &mut rng,
            );
        }
        crate::clean::mark_floor(chores, room);
    }
    // Drawn last, so that a seed keeps its arena, light and battery with and without wind.
    let weather = draw_weather(&config.world, &mut rng);
    world.insert_resource(weather);
    world.insert_resource(DamageEffects(config.world.damage));
    world.insert_resource(Spread {
        amount: config.world.spread,
        seed: built,
    });
    let world_config = &config.world;
    world.insert_resource(Imperfections {
        bounce: world_config.bounce,
        sensor_bias: world_config.sensor_bias,
        bus: world_config.bus_drop_rate,
        gear_play: world_config.gear_play,
        lens_dust: world_config.lens_dust,
    });
    let drawn = draw_wear(config, &mut rng);

    let mut circuit = world
        .get_mut::<Circuit>(robot)
        .expect("robot has a circuit");
    let rate_hz = TIMESTEP_HZ as f32 / config.updates_per_action as f32;
    let picture_hz = config.world.picture_hz.unwrap_or(rate_hz);
    let macs = match &config.machine {
        Machine::Wheels(..) | Machine::Arm(..) | Machine::Kiwi(..) => config.world.macs,
        Machine::Legs(_, walker) => walker.macs(),
        Machine::Duck(_, duck) => duck.macs(),
    };
    circuit.vary(config.world.spread, built);
    circuit.health.set_wear(kept.unwrap_or(drawn));
    circuit.set_workload(Workload::macs(macs));
    circuit.set_vision(config.world.vision_s.map(|seconds| Vision {
        workload: Workload::measured(seconds),
        rate_hz: picture_hz,
    }));
    circuit.expose(&weather);
    circuit.warm_up(rate_hz, ambient);
    if let Some(rest) = config.machine.rest_action() {
        circuit.send_command(config.machine.command(&rest));
    }
    match config.world.picture_px {
        Some((width, height)) => circuit.set_picture_format(PictureFormat {
            width,
            height,
            rate_hz: picture_hz,
            samples: SAMPLES,
        }),
        None => circuit.set_filming(false),
    }
    // Only the pilot for courses looks for things as small as a mug, and it takes three times as long.
    let (depth_px, depth_hz) = if config.machine.at_table() {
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
        terrain: terrain.map(Arc::new),
        way_m,
        picture: None,
        table,
        thing,
        chores,
        objects: config
            .room
            .as_ref()
            .map(|r| r.objects.clone())
            .filter(|_| config.world.clean),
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

/// Terrain draws its roughness apart from the rest, so a seed keeps its world without terrain.
const TERRAIN_SALT: u64 = 0x5eed_7e22_a1d5_0001;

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
        if let Some(kiwi) = config.machine.kiwi() {
            let counts = |i: usize| {
                let drive = config.layout.wheel_drives[i];
                circuit.state.encoder_counts.get(&drive).copied()
            };
            if let (Some(a), Some(b), Some(c)) = (counts(0), counts(1), counts(2)) {
                kiwi.track(&mut episode.odometry, [a, b, c]);
            }
        }
    }
    world.insert_resource(episode);
}

pub fn act(world: &mut World, config: &EpisodeConfig, action: &[f32]) {
    let robot = world.resource::<Episode>().robot;
    if let Some(mut circuit) = world.get_mut::<Circuit>(robot) {
        circuit.health.forget_loads();
        circuit.send_command(config.machine.command(action));
    }
}

/// A headless world for one environment of a [`crate::VecSim`]. Can move between threads.
pub struct HeadlessSim {
    world: World,
    /// Of the robot's designs, see [`EpisodeConfig::variant`].
    variant: usize,
}

impl HeadlessSim {
    pub fn new(config: &EpisodeConfig, seed: u64) -> Result<Self, String> {
        let mut app = headless_app(seed);
        if config.world.clean {
            app.add_plugins(crate::clean::CleanPlugin);
        } else if config.has_dirt() {
            app.add_plugins(DirtPlugin);
        }
        app.finish();
        app.cleanup();
        let mut sim = Self {
            world: std::mem::take(app.world_mut()),
            variant: 0,
        };
        sim.reset(config, seed, false)?;
        Ok(sim)
    }

    /// See [`start`] for `keep`. Without it, the episode draws a design of the robot.
    pub fn reset(&mut self, config: &EpisodeConfig, seed: u64, keep: bool) -> Result<(), String> {
        if !keep {
            self.variant = config.pick(seed);
        }
        let config = config.variant(self.variant);
        start(&mut self.world, config, seed, keep)?;
        self.advance(config, SETTLE_UPDATES);
        if config.world.fallen {
            self.land(config);
        }
        Ok(())
    }

    fn land(&mut self, config: &EpisodeConfig) {
        let mut calm = 0;
        for _ in 0..LAND_UPDATES {
            if calm == LANDED_UPDATES {
                return;
            }
            self.advance(config, 1);
            calm = if self.fastest_mps() < LANDED_MPS {
                calm + 1
            } else {
                0
            };
        }
    }

    fn fastest_mps(&self) -> f32 {
        let robot = self.world.resource::<Episode>().robot;
        let physics = self.world.resource::<Physics>();
        let bodies = self.world.get::<TreeBodies>(robot).into_iter();
        bodies
            .flat_map(|b| b.0.values())
            .filter_map(|&body| physics.body_velocity(body))
            .fold(0.0, |most, (linear, _)| most.max(linear.length()))
    }

    pub fn step(&mut self, config: &EpisodeConfig, action: &[f32]) {
        let config = config.variant(self.variant);
        act(&mut self.world, config, action);
        self.advance(config, config.updates_per_action);
    }

    /// That of the design of the robot in this episode.
    pub fn config<'a>(&self, config: &'a EpisodeConfig) -> &'a EpisodeConfig {
        config.variant(self.variant)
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
    let robot = &config.machine;
    if matches!(robot, Machine::Wheels(..) | Machine::Kiwi(..)) {
        return Err("only robots with legs and arms on a table can be exported".into());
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
        Machine::Duck(_, duck) => {
            let program = (**duck).clone();
            let robot = spawn_jointed(&mut commands, &duck.plain, Transform::IDENTITY, program);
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
