//! Turns the settings of a world into everything that its episodes need.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

use engine::prelude::{ArenaConfig, LightingConfig, LightingKind, TIMESTEP_HZ};
use objects::{FurnishConfig, Objects, Recipe, RoomConfig, Variation};
#[cfg(feature = "python")]
use pyo3::exceptions::PyValueError;
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyDict, PyList};

use crate::arm::{Arm, Grip};
use crate::course::ARENA_M;
use crate::episode::{EpisodeConfig, Furnished, RobotLayout, export, load_robot};
use crate::places::Place;
use crate::signals;
use crate::table::{BLOCK, Thing};

/// Read by name from Python's `WorldConfig`, which says what they mean.
#[derive(Clone)]
#[cfg_attr(feature = "python", derive(FromPyObject))]
pub struct Settings {
    pub robot: PathBuf,
    pub parts_dirs: Vec<String>,
    pub control_hz: u32,
    pub macs: f64,
    pub max_steer: f32,
    pub arena_size_m: f32,
    pub obstacles: usize,
    pub obstacle_size_m: (f32, f32),
    pub spawn_clearance_m: f32,
    pub goal_distance_m: (f32, f32),
    pub goal_clearance_m: f32,
    pub ambient_c: (f32, f32),
    pub battery_soc: (f32, f32),
    pub floor: String,
    pub wind_mps: Option<(f32, f32)>,
    pub wind_gusts: f32,
    pub visibility_m: Option<(f32, f32)>,
    pub floor_friction: Option<(f32, f32)>,
    pub marker: bool,
    pub picture_px: Option<(u32, u32)>,
    pub picture_hz: Option<f32>,
    pub fallen: bool,
    pub fallen_where: String,
    pub stairs_m: Option<(f32, f32)>,
    pub terrain: Option<(f32, f32)>,
    pub course: bool,
    pub ninja: Option<(f32, f32)>,
    pub ninja_stations: Option<Vec<String>>,
    pub fine_depth: bool,
    pub lighting: Option<Vec<String>>,
    pub furnished: bool,
    pub room_size_m: (f32, f32),
    pub robot_radius_m: f32,
    pub things: (usize, usize),
    pub target: Option<String>,
    pub room_type: Option<String>,
    pub mess: Option<u8>,
    pub object_variety: bool,
    pub vision_s: Option<f32>,
    pub thing: Option<String>,
    pub reach_m: (f32, f32),
    pub damage: bool,
    pub wear: Option<(f32, f32)>,
    pub broken: (usize, usize),
    pub broken_parts: Vec<String>,
    pub keep_wear: bool,
    pub spread: f32,
    pub hands: bool,
    pub clean: bool,
    pub dirt_specks: u32,
    pub rig: Option<String>,
    pub variants: Option<PathBuf>,
    pub bounce: bool,
    pub sensor_bias: bool,
    pub bus_drop_rate: Option<f32>,
    pub gear_play: bool,
    pub lens_dust: bool,
}

impl Settings {
    fn check_weather(&self) -> Result<(), String> {
        let within = |range: Option<(f32, f32)>, low: f32, high: f32| {
            range.is_none_or(|(from, to)| low <= from && from <= to && to <= high)
        };
        if !within(self.wind_mps, 0.0, 30.0) {
            return Err("`wind_mps` must be a range within 0 to 30 m/s".into());
        }
        if !(0.0..=0.5).contains(&self.wind_gusts) {
            return Err("`wind_gusts` must be from 0 to 0.5".into());
        }
        if !within(self.visibility_m, 1.0, f32::MAX) {
            return Err("`visibility_m` must be a range from 1 m".into());
        }
        if !within(self.floor_friction, 0.05, 1.5) {
            return Err("`floor_friction` must be a range within 0.05 to 1.5".into());
        }
        if !(0.0..=1.0).contains(&self.spread) {
            return Err("`spread` must be from 0 to 1".into());
        }
        if self.bus_drop_rate.is_some_and(|p| !(0.0..1.0).contains(&p)) {
            return Err("`bus_drop_rate` must be from 0 to below 1".into());
        }
        if self.course && self.visibility_m.is_some() {
            // Tags are found without pictures, so dust would not hide them.
            return Err("`course` doesn't go with `visibility_m`".into());
        }
        Ok(())
    }
}

impl Settings {
    fn check_health(&self, layout: &RobotLayout) -> Result<(), String> {
        let (few, many) = self.broken;
        let worn = self.wear.is_some() || many > 0 || !self.broken_parts.is_empty();
        if !self.damage && (worn || self.keep_wear) {
            return Err(
                "`wear`, `broken`, `broken_parts` and `keep_wear` need `damage=True`".into(),
            );
        }
        let wear = self.wear.unwrap_or_default();
        if !(0.0 <= wear.0 && wear.0 <= wear.1 && wear.1 < 1.0) {
            return Err("`wear` must be a range within 0 to 1, without 1".into());
        }
        let names = &layout.health_names;
        if let Some(name) = self.broken_parts.iter().find(|n| !names.contains(n)) {
            return Err(format!(
                "`broken_parts`: there is no `{name}`, only {}",
                names.join(", ")
            ));
        }
        let dispensable = layout.dispensable.len();
        if few > many || many > dispensable {
            return Err(format!(
                "`broken` must be a range within 0 to {dispensable}, the parts that this robot can do without"
            ));
        }
        Ok(())
    }
}

/// Every world shares one copy of the objects, which take a second to load.
fn load_objects(folder: PathBuf) -> Result<Arc<Objects>, String> {
    static LOADED: Mutex<Option<(PathBuf, Arc<Objects>)>> = Mutex::new(None);
    let mut loaded = LOADED.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some((from, objects)) = &*loaded
        && *from == folder
    {
        return Ok(objects.clone());
    }
    let objects = Arc::new(Objects::load(&folder)?);
    *loaded = Some((folder, objects.clone()));
    Ok(objects)
}

#[cfg(feature = "python")]
/// Everything about a simulation except its seed.
#[pyclass(frozen, from_py_object)]
#[derive(Clone)]
pub struct SimConfig {
    pub inner: EpisodeConfig,
}

#[cfg(feature = "python")]
impl SimConfig {
    /// Of the robot and of every variant of it.
    fn networks(&self) -> Vec<&crate::network::Networks> {
        let variants = self.inner.variety.iter().flat_map(|v| &v.kept);
        let machines = std::iter::once(&self.inner.machine).chain(variants.map(|k| &k.1.machine));
        machines.filter_map(|m| m.networks()).collect()
    }
}

#[cfg(feature = "python")]
#[pymethods]
impl SimConfig {
    /// `objects` is their folder, for a furnished room or a real thing on an arm's table. `bodies` has the folders that
    /// `robots_gym.get` makes.
    #[new]
    fn new(
        robot_ron: &str,
        world: Settings,
        objects: Option<PathBuf>,
        bodies: PathBuf,
    ) -> PyResult<Self> {
        let variants = world.variants.clone();
        let make = |robot_ron: &str, body: Option<&str>| {
            configure(robot_ron, body, world.clone(), objects.clone(), &bodies)
        };
        let mut inner = make(robot_ron, None).map_err(PyValueError::new_err)?;
        if let Some(file) = variants {
            let variety =
                crate::variety::Variety::new(&file, robot_ron, &world, &bodies, &inner, make);
            inner.variety = Some(Arc::new(variety.map_err(PyValueError::new_err)?));
        }
        Ok(Self { inner })
    }

    /// Labels of the designs of the robot that episodes draw from, if `variants` names a file.
    #[getter]
    fn variants(&self) -> Vec<String> {
        let variety = self.inner.variety.iter();
        variety
            .flat_map(|v| v.kept.iter().map(|k| k.0.clone()))
            .collect()
    }

    /// Designs that failed their checks: label and reason.
    #[getter]
    fn dropped_variants(&self) -> Vec<(String, String)> {
        let variety = self.inner.variety.iter();
        variety.flat_map(|v| v.dropped.clone()).collect()
    }

    /// Reads the files of the networks that the robot's program runs again, in every simulation made from this, at
    /// the robots' next decision: each file, and why it was refused if it was. With `changed`, only files that
    /// have changed and were then left alone for half a second.
    #[pyo3(signature = (changed = false))]
    fn reload_networks(&self, changed: bool) -> Vec<(PathBuf, Option<String>)> {
        let mut reloads = Vec::new();
        for networks in self.networks() {
            reloads.extend(if changed {
                networks.poll()
            } else {
                networks.reload()
            });
        }
        let reloads = reloads.into_iter();
        reloads.map(|r| (r.file, r.result.err())).collect()
    }

    /// Puts the network in `data` in the place of the one that was read from `file` (its path, or the end of it).
    fn replace_network(&self, file: PathBuf, data: &[u8]) -> PyResult<()> {
        let mut found = false;
        for networks in self.networks() {
            match networks.replace(&file, data) {
                Ok(()) => found = true,
                Err(e) if e.starts_with("no network") => {}
                Err(e) => return Err(PyValueError::new_err(format!("{}: {e}", file.display()))),
            }
        }
        if found {
            Ok(())
        } else {
            let wrong = format!("no network here is from `{}`", file.display());
            Err(PyValueError::new_err(wrong))
        }
    }

    /// Warnings from the wiring and mechanical checks.
    #[getter]
    fn report(&self) -> String {
        self.inner.machine.report().to_string()
    }

    #[getter]
    fn range_max_m(&self) -> Vec<f32> {
        self.inner.layout.range_max_m.clone()
    }

    /// Numbers in one action.
    #[getter]
    fn action_size(&self) -> usize {
        self.inner.machine.action_size()
    }

    /// Height and width of the pictures in `images`, or `None` without a camera.
    #[getter]
    fn picture_shape(&self) -> Option<(u32, u32)> {
        let (width, height) = self.inner.world.picture_px?;
        self.inner.layout.camera.map(|_| (height, width))
    }

    /// Whether the goal is marked by a red post.
    #[getter]
    fn marker(&self) -> bool {
        self.inner.world.marker
    }

    /// Whether the robot is in a room with real objects.
    #[getter]
    fn furnished(&self) -> bool {
        self.inner.room.is_some()
    }

    /// Left and right, per radian of driving forward: negative on a mirrored side. `None` without
    /// wheels.
    #[getter]
    fn wheel_counts_per_rad(&self) -> Option<[f32; 2]> {
        self.inner.machine.wheel_base().map(|b| b.counts_per_rad)
    }

    /// Of a robot with an arm: the action that keeps it as it starts. `None` for other robots.
    #[getter]
    fn rest_action(&self) -> Option<Vec<f32>> {
        self.inner.machine.rest_action()
    }

    /// Where the base of an arm is on the robot that carries it. `None` for other robots.
    #[getter]
    fn arm_base_m(&self) -> Option<[f32; 3]> {
        let base = self.inner.machine.arm_base();
        base.map(|(_, at_m)| at_m.to_array())
    }

    /// Width, height and depth of the `thing`, which the robot doesn't know. `None` without one.
    #[getter]
    fn true_thing_size_m(&self) -> Option<[f32; 3]> {
        self.inner.thing.as_ref().map(|t| t.size().to_array())
    }

    /// Of an arm, also one that a robot carries: the action that turns its joints to these angles.
    fn arm_action(&self, angles_rad: Vec<f32>) -> PyResult<Vec<f32>> {
        Ok(self.arm(&angles_rad)?.action(&angles_rad))
    }

    /// Of an arm: the angles that its joints get for an action.
    fn arm_angles(&self, action: Vec<f32>) -> PyResult<Vec<f32>> {
        let arm = self.arm(&action)?;
        Ok(arm.command(&action)[..arm.action_size()].to_vec())
    }

    /// Of an arm: where its hand is at these angles, which way it points, and the direction from one
    /// finger to the other, in the frame of its base.
    fn arm_hand(&self, angles_rad: Vec<f32>) -> PyResult<[[f32; 3]; 3]> {
        let grip = self.arm(&angles_rad)?.grip(&angles_rad);
        let across = grip.across.expect("always known");
        Ok([grip.at_m, grip.points, across].map(|v| v.to_array()))
    }

    /// Angles that bring a hand to a place, searched from `angles_rad`, and how far from it the hand stays. The place
    /// counts first; the hand points as near to `points` as it can there, and without `across` it doesn't roll.
    /// `side` is the humanoid's hand (0 left, 1 right) in the frame of its trunk; without one, the robot's arm. With a
    /// `margin_rad` the joints keep that far from their ends while the hand still gets there; `either_way` lets the
    /// jaw close against `across` too; `starts` are more angles to search from where the first don't get there.
    #[pyo3(signature = (angles_rad, at_m, points, across = None, *, side = None, margin_rad = 0.0, either_way = false, starts = None))]
    #[allow(clippy::too_many_arguments)]
    fn reach(
        &self,
        angles_rad: Vec<f32>,
        at_m: [f32; 3],
        points: [f32; 3],
        across: Option<[f32; 3]>,
        side: Option<usize>,
        margin_rad: f32,
        either_way: bool,
        starts: Option<Vec<Vec<f32>>>,
    ) -> PyResult<(Vec<f32>, f32)> {
        let arm = match side {
            None => self.arm(&angles_rad)?,
            Some(side) => self.hand_arms().get(side).ok_or_else(|| {
                PyValueError::new_err("needs the humanoid with hands, and side 0 or 1")
            })?,
        };
        let how = crate::arm::Reach {
            margin_rad,
            either_way,
            starts: starts.unwrap_or_default(),
        };
        let size = arm.action_size();
        if angles_rad.len() != size || how.starts.iter().any(|s| s.len() != size) {
            return Err(PyValueError::new_err(format!("expected {size} angles")));
        }
        let goal = Grip {
            at_m: at_m.into(),
            points: points.into(),
            across: across.map(Into::into),
        };
        Ok(arm.reach_with(&angles_rad, goal, &how))
    }

    /// Of the humanoid with hands: for each hand, left first, its arm's angles held out, to start `reach` from.
    #[getter]
    fn hand_starts_rad(&self) -> Vec<Vec<Vec<f32>>> {
        self.hand_arms()
            .iter()
            .map(|a| a.starts().to_vec())
            .collect()
    }

    /// Of the humanoid with hands: lowest and highest angle of the ten joints of its arms, left first, as its action
    /// spans them.
    #[getter]
    fn hand_limits_rad(&self) -> Vec<(f32, f32)> {
        self.hand_arms()
            .iter()
            .flat_map(|a| a.limits_rad())
            .collect()
    }

    /// Of the humanoid with hands, its arms at these ten angles (left first): for each hand, where the middle between
    /// its pads is, where the fingers point and the way the moving jaw closes, in the frame of the trunk (`base`).
    fn hand_grip(&self, angles_rad: Vec<f32>) -> PyResult<[[[f32; 3]; 3]; 2]> {
        let arms = self.hand_arms();
        if arms.len() != 2 || angles_rad.len() != 10 {
            return Err(PyValueError::new_err(
                "needs the humanoid with hands, and ten angles",
            ));
        }
        Ok([0, 1].map(|i| {
            let grip = arms[i].grip(&angles_rad[5 * i..5 * i + 5]);
            [grip.at_m, grip.points, grip.across.expect("always known")].map(|v| v.to_array())
        }))
    }

    /// A robot with joints for practice elsewhere, as a dictionary: `mjcf`, the robot alone on its
    /// floor, or an arm with its table and the block, in MuJoCo's XML format, and `joints`, a list of what
    /// each drive does. For the humanoid also `walking`, the file of the policy that walks, and for a small robot with legs
    /// `gait`, as in its file. For an arm `hand`, as in
    /// the robot's file, and `reach_m`.
    #[pyo3(signature = (variant = None))]
    fn practice<'py>(
        &self,
        py: Python<'py>,
        variant: Option<usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let inner = match variant {
            None => &self.inner,
            Some(i) if i < self.variants().len() => self.inner.variant(i),
            Some(i) => {
                let message = format!("there is no variant {i}");
                return Err(PyValueError::new_err(message));
            }
        };
        if matches!(inner.thing, Some(Thing::Object(..))) {
            let message = "only the block can be exported, not a real object";
            return Err(PyValueError::new_err(message));
        }
        let mjcf = export(inner).map_err(PyValueError::new_err)?;
        let build = inner.machine.practice_build().expect("exported");
        let mut joints = Vec::new();
        for joint in &build.design.joints {
            let (motor, gear_efficiency) = build.motor(joint);
            let row = PyDict::new(py);
            // A joint is called like the link that it turns.
            row.set_item("name", build.link(&joint.name))?;
            row.set_item("motor", motor)?;
            for (key, value) in [
                ("gear_efficiency", gear_efficiency),
                ("stiffness_nm_per_rad", joint.stiffness_nm_per_rad),
                ("damping_nm_s_per_rad", joint.damping_nm_s_per_rad),
                ("torque_limit_nm", joint.torque_limit_nm),
                (
                    "peak_torque_nm",
                    joint.peak_torque_nm.unwrap_or(joint.torque_limit_nm),
                ),
                ("start_rad", joint.start_rad),
            ] {
                // As written in the robot's file, not with the digits that `f32` adds.
                row.set_item(key, value.to_string().parse::<f64>()?)?;
            }
            joints.push(row);
        }
        let robot = PyDict::new(py);
        robot.set_item("mjcf", mjcf)?;
        robot.set_item("joints", joints)?;
        robot.set_item("roles", roles(py, build)?)?;
        robot.set_item("spread", spread(py, build)?)?;
        inner.machine.describe(&robot, &inner.world)?;
        Ok(robot)
    }

    /// The columns of `true_damage`, `true_harm`, `true_load` and `true_temperatures_c`: parts, then links as `link:NAME`.
    #[getter]
    fn health_names(&self) -> Vec<String> {
        self.inner.layout.health_names.clone()
    }

    /// Whether damage changes what the robot does.
    #[getter]
    fn damage(&self) -> bool {
        self.inner.world.damage
    }

    /// Name and width of every array that a step returns.
    #[getter]
    fn columns(&self) -> Vec<(&'static str, usize)> {
        signals::columns(&self.inner)
    }

    /// What the programs here and the practices that train their networks agree on, for `humanoid` and `duck`.
    #[classattr]
    #[allow(non_snake_case)]
    fn CONTRACT(py: Python<'_>) -> PyResult<Py<PyDict>> {
        Ok(crate::contract::table(py)?.unbind())
    }

    /// The row that a network of ours sees of a moment: `still`, `walk` or `duck`, from its parts.
    #[staticmethod]
    #[pyo3(signature = (network, **parts))]
    fn observation_row(network: &str, parts: Option<&Bound<'_, PyDict>>) -> PyResult<Vec<f32>> {
        crate::contract::observation_row(network, parts)
    }

    /// Of the humanoid with hands: where each part of the action begins. `None` for other robots.
    #[getter]
    fn action_at(&self) -> Option<std::collections::BTreeMap<&'static str, usize>> {
        self.inner
            .machine
            .action_at()
            .map(std::collections::BTreeMap::from)
    }
}

/// Everything that the episodes of a robot need. `body` replaces the text of the robot's own body.
pub(crate) fn configure(
    robot_ron: &str,
    body: Option<&str>,
    mut world: Settings,
    objects: Option<PathBuf>,
    bodies: &Path,
) -> Result<EpisodeConfig, String> {
    let update_hz = TIMESTEP_HZ as u32;
    let control_hz = world.control_hz;
    if control_hz == 0 || !update_hz.is_multiple_of(control_hz) {
        return Err(format!(
            "control_hz must divide {update_hz}, got {control_hz}"
        ));
    }
    world.check_weather()?;
    let machine = load_robot(&world.robot, robot_ron, &world, bodies, body)?;
    if machine.at_table() {
        // Its camera only measures distances, which takes no graphics card.
        world.picture_px = None;
    }
    let catalog = parts::catalog();
    let layout = RobotLayout::new(&*machine)?;
    world.check_health(&layout)?;
    let layout = RobotLayout {
        wrist_camera: layout.wrist_camera.filter(|_| world.picture_px.is_some()),
        camera: layout.camera.filter(|_| world.picture_px.is_some()),
        ..layout
    };
    if world
        .picture_px
        .is_some_and(|(width, height)| width < 32 || height < 18)
    {
        return Err("pictures must be at least 32 x 18".into());
    }
    let fastest_hz = control_hz as f32;
    if (world.picture_hz).is_some_and(|hz| !(hz > 0.0 && hz <= fastest_hz)) {
        let message = format!("`picture_hz` must be above 0 and at most {control_hz}");
        return Err(message);
    }
    if machine.carries_arm() {
        let problem = if world.course || world.fallen || world.stairs_m.is_some() {
            Some("`course`, `fallen` and `stairs_m` are for robots with legs".to_string())
        } else if world.thing.is_some() && !world.furnished {
            Some("a robot that drives gets its `thing` in a furnished room".to_string())
        } else {
            None
        };
        if let Some(problem) = problem {
            return Err(problem);
        }
    } else if machine.at_table() {
        let (near, far) = world.reach_m;
        let problem = if world.course || world.fallen || world.stairs_m.is_some() {
            Some("`course`, `fallen` and `stairs_m` are for robots with legs".to_string())
        } else if world.furnished {
            Some("an arm stands on a table of its own, not in a furnished room".to_string())
        } else if !(0.1..=far).contains(&near) || far > 0.45 {
            Some(format!(
                "`reach_m` has to be two distances between 0.1 and 0.45 m, got {near} and {far}"
            ))
        } else {
            None
        };
        if let Some(problem) = problem {
            return Err(problem);
        }
    } else if !machine.gets_up() && (world.course || world.fallen) {
        let message = "`course` and `fallen` are for robots that get up, such as the humanoid";
        return Err(message.into());
    } else if world.thing.is_some() {
        return Err("`thing` is for robot arms".into());
    }
    if world.terrain.is_some()
        && (world.furnished || world.course || world.fallen || machine.at_table())
    {
        let message =
            "`terrain` is for an arena: not with `furnished`, `course`, `fallen` or an arm";
        return Err(message.into());
    }
    if world
        .terrain
        .is_some_and(|(low, high)| !(0.0..=1.0).contains(&low) || !(low..=1.0).contains(&high))
    {
        return Err("`terrain` is a range within 0 to 1".into());
    }
    if world.clean
        && (machine.hands().is_empty() || !world.furnished || world.course || world.fallen)
    {
        let message = "`clean` needs a robot with `hands=True`, such as the humanoid, in a `furnished` room, without `course` or `fallen`";
        return Err(message.into());
    }
    if world.rig.is_some() && (!world.clean || world.room_type.is_some()) {
        let message = "`rig` needs `clean`, without `room_type`";
        return Err(message.into());
    }
    let thing = match (&world.thing, &objects) {
        (None, _) => None,
        (Some(name), _) if name == BLOCK => Some(Thing::Block),
        (Some(name), Some(folder)) => {
            let objects = load_objects(folder.clone())?;
            Some(Thing::object(objects, name)?)
        }
        (Some(name), None) => {
            let message = format!("`{name}` is a real object: give their folder");
            return Err(message);
        }
    };
    let objects = objects.filter(|_| world.furnished);
    if world.room_type.is_some() && !world.furnished {
        return Err("`room_type` needs `furnished`".into());
    }
    if world.object_variety && !world.furnished {
        return Err("`object_variety` needs `furnished`".into());
    }
    let variation = world.object_variety.then(Variation::default);
    if world.mess.is_some_and(|m| m > 3) {
        return Err("`mess` is 0 to 3".into());
    }
    if world.course {
        let problem = if world.stairs_m.is_some() || world.fallen {
            Some("`course` goes neither with `stairs_m` nor with `fallen`".to_string())
        } else if objects.is_none() && world.arena_size_m < ARENA_M {
            Some(format!("a course needs an arena of at least {ARENA_M} m"))
        } else {
            None
        };
        if let Some(problem) = problem {
            return Err(problem);
        }
    }
    if let Some((low, high)) = world.ninja {
        let stations = crate::ninja::stations(world.ninja_stations.as_deref())?;
        let needs = crate::ninja::arena_m(&stations);
        let alone = !(world.course
            || world.furnished
            || world.fallen
            || world.stairs_m.is_some()
            || world.terrain.is_some());
        let problem = if !machine.gets_up() {
            Some("`ninja` is for robots that get up, such as the humanoid".to_string())
        } else if !alone {
            Some(
                "`ninja` goes with none of `course`, `furnished`, `stairs_m`, `terrain` and `fallen`"
                    .to_string(),
            )
        } else if !(0.0..=1.0).contains(&low) || !(low..=1.0).contains(&high) {
            Some("`ninja` is a range within 0 to 1".to_string())
        } else if world.arena_size_m < needs {
            Some(format!(
                "this `ninja` course needs an arena of at least {needs:.1} m"
            ))
        } else {
            None
        };
        if let Some(problem) = problem {
            return Err(problem);
        }
    } else if world.ninja_stations.is_some() {
        return Err("`ninja_stations` needs `ninja`".into());
    }
    let place = Place::ALL
        .into_iter()
        .find(|p| p.name() == world.fallen_where)
        .ok_or_else(|| {
            let names = Place::ALL.map(Place::name).join(", ");
            let place = &world.fallen_where;
            format!("unknown place `{place}` to fall; there is {names}")
        })?;
    if objects.is_some() && place != Place::Open {
        let message = "`fallen_where` is for arenas, not furnished rooms";
        return Err(message.into());
    }
    let kind = |name: &String| {
        let names = || LightingKind::ALL.map(LightingKind::name).join(", ");
        LightingKind::from_name(name)
            .ok_or_else(|| format!("unknown lighting `{name}`; there is {}", names()))
    };
    let lighting = match &world.lighting {
        Some(names) => Some(names.iter().map(kind).collect::<Result<Vec<_>, String>>()?),
        None if layout.camera.is_some() => Some(LightingKind::ALL.to_vec()),
        None => None,
    };
    // Outdoors has no walls, and a room's floor ends there.
    let mut indoors = lighting.clone().unwrap_or(LightingKind::ALL.to_vec());
    indoors.retain(|kind| *kind != LightingKind::Outdoors);
    if objects.is_some() && indoors.is_empty() {
        let message = "a furnished room needs a kind of light other than `outdoors`";
        return Err(message.into());
    }
    let room = match objects {
        Some(folder) => Some(Furnished {
            objects: load_objects(folder)?,
            recipe: match &world.room_type {
                Some(name) => {
                    let recipe = Recipe::named(name)?;
                    let config = FurnishConfig {
                        robot_radius_m: world.robot_radius_m,
                        mess: world.mess,
                        target: world.target.clone(),
                        wall_space: world.clean.then(crate::clean::wall_space),
                        variation,
                        lighting: LightingConfig {
                            kinds: indoors.clone(),
                            margin_m: 0.0,
                            ..Default::default()
                        },
                        ..Default::default()
                    };
                    Some(Arc::new((recipe, config)))
                }
                None => None,
            },
            config: RoomConfig {
                size_m: world.room_size_m,
                robot_radius_m: world.robot_radius_m,
                reach_m: world.robot_radius_m + 0.1,
                things: world.things,
                target: world.target.clone(),
                platform_m: world.stairs_m,
                variation,
                lighting: LightingConfig {
                    kinds: indoors,
                    margin_m: 0.0,
                    ..Default::default()
                },
            },
        }),
        None => None,
    };
    let arena = ArenaConfig {
        size: world.arena_size_m,
        wall_height: 0.2,
        wall_thickness: 0.05,
        obstacle_count: world.obstacles,
        obstacle_min_size: world.obstacle_size_m.0,
        obstacle_max_size: world.obstacle_size_m.1,
        spawn_clearance: world.spawn_clearance_m,
        lighting: lighting.map(|kinds| LightingConfig {
            kinds,
            ..Default::default()
        }),
        ..Default::default()
    }
    .with_materials(&catalog, &world.floor, "plywood")?;
    Ok(EpisodeConfig {
        machine,
        layout,
        arena,
        room,
        place,
        thing,
        updates_per_action: (update_hz / control_hz) as usize,
        world,
        variety: None,
    })
}

#[cfg(feature = "python")]
/// The ranges within which robots of a build differ at a `spread` of 1 (framework's `BuildSpread`).
fn spread<'py>(
    py: Python<'py>,
    build: &framework::prelude::JointedBuild,
) -> PyResult<Bound<'py, PyDict>> {
    let spread = build.spread();
    let shapes = PyDict::new(py);
    for (name, shape) in &spread.shapes {
        let row = PyDict::new(py);
        row.set_item("friction", shape.friction)?;
        row.set_item("mass_kg", shape.mass_kg)?;
        shapes.set_item(name, row)?;
    }
    let joints = PyDict::new(py);
    for (name, joint) in &spread.joints {
        let row = PyDict::new(py);
        row.set_item("strength", joint.strength)?;
        row.set_item("friction", joint.friction)?;
        row.set_item("zero_offset_rad", joint.zero_offset_rad)?;
        joints.set_item(name, row)?;
    }
    let out = PyDict::new(py);
    out.set_item("shapes", shapes)?;
    let bodies = PyDict::new(py);
    for (name, range) in &spread.bodies {
        bodies.set_item(name, range)?;
    }
    out.set_item("bodies", bodies)?;
    out.set_item("joints", joints)?;
    Ok(out)
}

#[cfg(feature = "python")]
/// The roles of a robot's parts (framework's `roles`), with the names that its MJCF gives joints, bodies and
/// shapes.
fn roles<'py>(
    py: Python<'py>,
    build: &framework::prelude::JointedBuild,
) -> PyResult<Bound<'py, PyDict>> {
    use framework::roles::{ShapeRef, pads, shape_name, shapes};
    let body = build.links();
    let joint = |name: &String| build.link(name).to_string();
    let named = |refs: Vec<ShapeRef>| -> Vec<String> {
        refs.into_iter()
            .map(|(link, i)| format!("{link}/{}", shape_name(&link, i)))
            .collect()
    };
    let roles = &build.design.roles;
    let out = PyDict::new(py);
    let legs = PyList::empty(py);
    for leg in &roles.legs {
        let row = PyDict::new(py);
        row.set_item("joints", leg.joints.iter().map(joint).collect::<Vec<_>>())?;
        row.set_item("foot", named(shapes(body, &leg.foot)))?;
        row.set_item("knee", leg.knee.as_ref().map(|k| named(shapes(body, k))))?;
        let bends = leg.bends.as_ref().map(|b| b.each_ref().map(joint));
        row.set_item("bends", bends)?;
        legs.append(row)?;
    }
    out.set_item("legs", legs)?;
    let arms = PyList::empty(py);
    for arm in &roles.arms {
        let row = PyDict::new(py);
        row.set_item("joints", arm.joints.iter().map(joint).collect::<Vec<_>>())?;
        let hand = match &arm.hand {
            None => None,
            Some(hand) => {
                let h = PyDict::new(py);
                h.set_item("joint", joint(&hand.joint))?;
                h.set_item("link", &hand.link)?;
                h.set_item("at_m", hand.at_m.to_array())?;
                h.set_item("points", hand.points.to_array())?;
                h.set_item("across", hand.across.to_array())?;
                let fingers = hand.fingers.each_ref().map(|f| named(pads(body, f)));
                h.set_item("pads", fingers.to_vec())?;
                if let Some(width) = hand.width {
                    h.set_item("pad_m", width.pad_m)?;
                    h.set_item("face_m", width.face_m)?;
                }
                Some(h)
            }
        };
        row.set_item("hand", hand)?;
        arms.append(row)?;
    }
    out.set_item("arms", arms)?;
    let head = match &roles.head {
        None => None,
        Some(head) => {
            let h = PyDict::new(py);
            h.set_item("pan", head.pan.as_ref().map(joint))?;
            h.set_item("tilt", head.tilt.as_ref().map(joint))?;
            h.set_item("camera", &head.camera)?;
            Some(h)
        }
    };
    out.set_item("head", head)?;
    let mirrors: Vec<(String, String)> = roles
        .mirrors()
        .iter()
        .map(|(l, r)| (joint(l), joint(r)))
        .collect();
    out.set_item("mirrors", mirrors)?;
    Ok(out)
}

#[cfg(feature = "python")]
impl SimConfig {
    fn hand_arms(&self) -> &[Arm] {
        self.inner.machine.hand_arms()
    }

    /// The arm, if it has as many joints as there are `numbers`.
    fn arm(&self, numbers: &[f32]) -> PyResult<&Arm> {
        let arm = self.inner.machine.arm();
        let arm = arm.ok_or_else(|| PyValueError::new_err("this robot isn't an arm"))?;
        if numbers.len() != arm.action_size() {
            let (want, got) = (arm.action_size(), numbers.len());
            let message = format!("expected one number for each of {want} joints, got {got}");
            return Err(PyValueError::new_err(message));
        }
        Ok(arm)
    }
}
