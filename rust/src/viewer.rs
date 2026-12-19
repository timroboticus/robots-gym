//! The engine's viewer with a Python policy in the loop.

use std::collections::VecDeque;

use bevy::prelude::*;
use engine::prelude::*;
use numpy::PyReadonlyArray2;
use numpy::ndarray::Array2;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::episode::{Episode, EpisodeConfig, act, observe_update, start};
use crate::signals;

#[derive(Resource)]
struct Session {
    config: EpisodeConfig,
    seeds: VecDeque<u64>,
    policy: Py<PyAny>,
    updates: usize,
}

pub fn run(config: EpisodeConfig, seeds: Vec<u64>, policy: Py<PyAny>) -> PyResult<()> {
    let mut app = App::new();
    let seed = seeds.first().copied().unwrap_or(0);
    app.add_plugins((DefaultPlugins, SimPlugin { seed }, ViewerPlugin))
        .add_plugins(CameraPlugin {
            preview: Some((640, 360)),
        })
        .insert_resource(Session {
            config,
            seeds: seeds.into(),
            policy,
            updates: 0,
        })
        .insert_resource(LastError::default())
        .add_systems(Startup, |world: &mut World| next_episode(world))
        .add_systems(FixedPostUpdate, update);
    let error = app.world().resource::<LastError>().0.clone();
    app.run();
    let error = error.lock().ok().and_then(|mut e| e.take());
    error.map_or(Ok(()), Err)
}

/// Outlives the app, which `run` consumes.
#[derive(Resource, Default, Clone)]
struct LastError(std::sync::Arc<std::sync::Mutex<Option<PyErr>>>);

fn fail(world: &mut World, error: PyErr) {
    if let Ok(mut last) = world.resource::<LastError>().0.lock() {
        *last = Some(error);
    }
    world.write_message(AppExit::error());
}

fn next_episode(world: &mut World) {
    world.resource_scope(|world, mut session: Mut<Session>| {
        session.updates = 0;
        let Some(seed) = session.seeds.pop_front() else {
            world.write_message(AppExit::Success);
            return;
        };
        if let Err(error) = start(world, &session.config, seed) {
            fail(world, PyValueError::new_err(error));
            return;
        }
        let robot = world.resource::<Episode>().robot;
        world.entity_mut(robot).insert((
            CameraTarget,
            ChaseCamera {
                distance_m: 0.9,
                height_m: 0.6,
            },
        ));
    });
}

fn update(world: &mut World) {
    let finished = world.resource_scope(|world, mut session: Mut<Session>| {
        if world.get_resource::<Episode>().is_none() {
            return Ok(false);
        }
        observe_update(world, &session.config);
        session.updates += 1;
        // Same settling time as a headless episode, then one decision per action period.
        let Some(since) = session.updates.checked_sub(crate::episode::SETTLE_UPDATES) else {
            return Ok(false);
        };
        if since % session.config.updates_per_action != 0 {
            return Ok(false);
        }
        Python::attach(|py| -> PyResult<bool> {
            let columns = signals::columns(&session.config);
            let width: usize = columns.iter().map(|c| c.1).sum();
            let mut rows = Array2::<f32>::zeros((1, width));
            signals::write(
                world,
                &session.config,
                rows.as_slice_mut().expect("rows are contiguous"),
            );
            let signals = signals::to_dict(py, rows, &columns)?;
            signals::add_images(&signals, &session.config, [&*world])?;
            let (action, done): (PyReadonlyArray2<f32>, bool) = session
                .policy
                .bind(py)
                .call1((signals, since == 0))?
                .extract()?;
            act(world, &session.config, action.as_slice()?);
            Ok(done)
        })
    });
    match finished {
        Ok(false) => {}
        Ok(true) => next_episode(world),
        Err(error) => fail(world, error),
    }
}
