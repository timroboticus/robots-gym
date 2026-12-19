//! What one step returns, as named columns of one row per environment.

use bevy::prelude::*;
use engine::prelude::*;
use numpy::IntoPyArray;
use numpy::ndarray::{Array2, Array4, s};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::episode::{Episode, EpisodeConfig, heading_of};

/// Column names and widths, in the order [`write`] fills them.
pub fn columns(config: &EpisodeConfig) -> Vec<(&'static str, usize)> {
    vec![
        // What the robot itself can measure.
        ("ranges_m", config.layout.ranges.len()),
        ("gyro_rad_s", 3),
        ("accel_mps2", 3),
        ("wheel_counts", 2),
        ("odometry", 3),
        // The onboard computer.
        ("computer_c", 1),
        ("computer_utilisation", 1),
        ("computer_latency_s", 1),
        ("computer_speed", 1),
        // Number of the newest picture and when it was taken, of the one that the vision model is
        // working on, and of the last one it finished. 0 for none.
        ("picture", 1),
        ("picture_s", 1),
        ("looking_at", 1),
        ("seen", 1),
        // Truth the robot can't know: for rewards and evaluation only.
        ("true_position", 3),
        ("true_heading", 1),
        ("true_up", 1),
        ("goal", 2),
        // To the edge of the nearest object of the wanted class in a furnished room, or else to the
        // goal.
        ("true_distance_m", 1),
        ("collided", 1),
        ("powered", 1),
        ("battery_soc", 1),
        ("time_s", 1),
        // Index into `LIGHTING`, or -1.
        ("lighting", 1),
    ]
}

pub fn write(world: &World, config: &EpisodeConfig, out: &mut [f32]) {
    let episode = world.resource::<Episode>();
    let layout = &config.layout;
    let circuit = world
        .get::<Circuit>(episode.robot)
        .expect("robot has a circuit");
    let pose = world
        .get::<Transform>(episode.robot)
        .expect("robot has a pose");
    let state = &circuit.state;
    let computer = &state.computers[&layout.computer];
    let mut out = out.iter_mut();
    let mut put = |v: f32| *out.next().expect("row is wide enough") = v;

    for &r in &layout.ranges {
        let reading = state.ranges_m.get(&r).copied().flatten();
        put(reading.filter(|_| state.powered[r]).unwrap_or(f32::NAN));
    }
    let imu = layout
        .imu
        .filter(|&i| state.powered[i])
        .and_then(|i| state.imus.get(&i).copied())
        .unwrap_or_default();
    imu.gyro_rad_s.to_array().into_iter().for_each(&mut put);
    imu.accel_mps2.to_array().into_iter().for_each(&mut put);
    for e in config.wheeled.base.encoders {
        put(state.encoder_counts.get(&e).copied().unwrap_or(0) as f32);
    }
    put(episode.odometry.position.x);
    put(episode.odometry.position.y);
    put(episode.odometry.heading);

    put(computer.temperature_c);
    put(computer.utilisation);
    put(computer.latency_s);
    put(if state.powered[layout.computer] {
        computer.speed
    } else {
        0.0
    });

    let picture = episode.picture.as_ref();
    put(picture.map_or(0.0, |(number, _)| *number as f32));
    put(picture.map_or(0.0, |(_, p)| p.taken_s as f32));
    put(computer.looking_at().unwrap_or(0) as f32);
    put(computer.seen.map_or(0.0, |(number, _)| number as f32));

    pose.translation.to_array().into_iter().for_each(&mut put);
    put(heading_of(pose));
    put(pose.up().y);
    put(episode.goal.x);
    put(episode.goal.y);
    let at = pose.translation.xz();
    put(match (&episode.room, &config.room) {
        (Some(room), Some(furnished)) => room.distance_to_target(at, &furnished.objects),
        _ => at.distance(episode.goal),
    });
    put(f32::from(episode.collided));
    let mcu_on = circuit.netlist.controller.is_some_and(|c| state.powered[c]);
    put(f32::from(mcu_on && state.powered[layout.computer]));
    put(layout
        .battery
        .and_then(|b| state.battery_soc.get(&b).copied())
        .unwrap_or(0.0) as f32);
    put(state.time_s);
    let lit = config.room.is_some() || config.arena.lighting.is_some();
    let kind = lit.then_some(()).and_then(|()| {
        let kind = world.get_resource::<Lighting>()?.kind;
        LightingKind::ALL.iter().position(|k| *k == kind)
    });
    put(kind.map_or(-1.0, |k| k as f32));
}

/// The newest picture that each robot's computer has received, as `images`: one row, height, width,
/// colour. Black before the first one and after the camera lost power.
pub fn add_images<'a>(
    dict: &Bound<'_, PyDict>,
    config: &EpisodeConfig,
    worlds: impl IntoIterator<Item = &'a World>,
) -> PyResult<()> {
    let Some(camera) = config.layout.camera else {
        return Ok(());
    };
    let (width, height) = (config.picture_px.0 as usize, config.picture_px.1 as usize);
    let size = width * height * 3;
    let mut pixels = Vec::new();
    let mut count = 0;
    for world in worlds {
        count += 1;
        let robot = world.resource::<Episode>().robot;
        let state = &world.get::<Circuit>(robot).expect("has a circuit").state;
        let seen = state.cameras.get(&camera).and_then(|c| c.picture.as_ref());
        match seen.filter(|_| state.powered[camera]) {
            Some(picture) => pixels.extend_from_slice(&picture.rgb),
            None => pixels.resize(pixels.len() + size, 0),
        }
    }
    let images = Array4::from_shape_vec((count, height, width, 3), pixels)
        .expect("one picture of this size per world");
    dict.set_item("images", images.into_pyarray(dict.py()))
}

pub fn to_dict<'py>(
    py: Python<'py>,
    rows: Array2<f32>,
    columns: &[(&'static str, usize)],
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    let mut at = 0;
    for &(name, width) in columns {
        let column = rows.slice(s![.., at..at + width]).to_owned();
        dict.set_item(name, column.into_pyarray(py))?;
        at += width;
    }
    Ok(dict)
}
