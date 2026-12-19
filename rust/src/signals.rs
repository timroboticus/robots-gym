//! What one step returns, as named columns of one row per environment.

use bevy::prelude::*;
use engine::prelude::*;
use numpy::IntoPyArray;
use numpy::ndarray::{Array2, s};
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
        // Truth the robot can't know: for rewards and evaluation only.
        ("true_position", 3),
        ("true_heading", 1),
        ("true_up", 1),
        ("goal", 2),
        ("collided", 1),
        ("powered", 1),
        ("battery_soc", 1),
        ("time_s", 1),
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

    pose.translation.to_array().into_iter().for_each(&mut put);
    put(heading_of(pose));
    put(pose.up().y);
    put(episode.goal.x);
    put(episode.goal.y);
    put(f32::from(episode.collided));
    let mcu_on = circuit.netlist.controller.is_some_and(|c| state.powered[c]);
    put(f32::from(mcu_on && state.powered[layout.computer]));
    put(layout
        .battery
        .and_then(|b| state.battery_soc.get(&b).copied())
        .unwrap_or(0.0));
    put(state.time_s);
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
