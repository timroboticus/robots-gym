//! The engine's viewer with a Python policy in the loop.

use std::collections::VecDeque;

use bevy::prelude::*;
use engine::prelude::*;
use numpy::ndarray::Array2;
use numpy::{PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::episode::{Episode, EpisodeConfig, Machine, act, observe_update, start};
use crate::signals;

#[derive(Resource)]
struct Session {
    config: EpisodeConfig,
    seeds: VecDeque<u64>,
    policy: Py<PyAny>,
    updates: usize,
    /// Of the running episode.
    seed: u64,
    /// Whether a key that ends the episode was down in the last update.
    key_down: bool,
    shove_down: bool,
    shoves: u32,
}

enum Next {
    Continue,
    Again,
    Another,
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
            seed,
            key_down: false,
            shove_down: false,
            shoves: 0,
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
        let Some(seed) = session.seeds.pop_front() else {
            world.write_message(AppExit::Success);
            return;
        };
        session.seed = seed;
    });
    begin(world);
}

fn begin(world: &mut World) {
    world.resource_scope(|world, mut session: Mut<Session>| {
        session.updates = 0;
        let seed = session.seed;
        if let Err(error) = start(world, &session.config, seed) {
            fail(world, PyValueError::new_err(error));
            return;
        }
        let robot = world.resource::<Episode>().robot;
        let (distance_m, height_m) = match session.config.machine {
            Machine::Wheels(..) => (0.9, 0.6),
            Machine::Legs(..) => (1.6, 0.7),
        };
        let camera = ChaseCamera {
            distance_m,
            height_m,
        };
        world.entity_mut(robot).insert((CameraTarget, camera));
    });
}

/// How fast a shove makes a robot.
const SHOVE_MPS: f32 = 1.2;

/// Arrow keys or WASD take over from the policy while they are held. H lights a headlight, and Q and
/// E step sideways on legs, where I, J, K and L turn the head.
fn steer_by_hand(machine: &Machine, keys: &ButtonInput<KeyCode>, action: &mut [f32]) {
    let axis = |plus: [KeyCode; 2], minus: [KeyCode; 2]| {
        f32::from(keys.any_pressed(plus)) - f32::from(keys.any_pressed(minus))
    };
    use KeyCode::*;
    let drive = axis([ArrowUp, KeyW], [ArrowDown, KeyS]);
    let turn = axis([ArrowRight, KeyD], [ArrowLeft, KeyA]);
    if let Machine::Legs(..) = machine {
        let side = axis([KeyE; 2], [KeyQ; 2]);
        if [drive, turn, side] != [0.0; 3] {
            action[..4].copy_from_slice(&[drive, turn, side, 0.0]);
        }
        let head = [axis([KeyL; 2], [KeyJ; 2]), axis([KeyI; 2], [KeyK; 2])];
        if head != [0.0; 2] {
            action[4..].copy_from_slice(&head);
        }
        return;
    }
    if drive != 0.0 || turn != 0.0 {
        action[0] = 0.8 * drive;
        action[1] = 0.6 * turn;
    }
    if let Some(light) = action.get_mut(2)
        && keys.pressed(KeyH)
    {
        *light = 1.0;
    }
}

/// P pushes the robot over, from another side each time.
fn shove(world: &mut World, session: &mut Session) {
    let down = world
        .resource::<ButtonInput<KeyCode>>()
        .pressed(KeyCode::KeyP);
    if down && !std::mem::replace(&mut session.shove_down, down) {
        session.shoves += 1;
        // The golden angle, so that no side comes back soon.
        let side = Quat::from_rotation_y(session.shoves as f32 * 2.4) * Vec3::X;
        let robot = world.resource::<Episode>().robot;
        world
            .resource_mut::<Physics>()
            .shove(robot, side * SHOVE_MPS);
    }
    session.shove_down = down;
}

/// From (title, height × width × 3 picture, marks of (left, top, right, bottom, label, wanted)).
fn panel(from: &Bound<PyAny>) -> PyResult<Panel> {
    type Marks = Vec<(f32, f32, f32, f32, String, bool)>;
    let (title, picture, marks): (String, PyReadonlyArray3<u8>, Marks) = from.extract()?;
    let picture = picture.as_array();
    let marks = marks.into_iter().map(|(l, t, r, b, label, wanted)| Mark {
        area: [l, t, r, b],
        label,
        color: if wanted {
            Color::srgb(0.3, 1.0, 0.4)
        } else {
            Color::srgb(1.0, 0.8, 0.3)
        },
    });
    Ok(Panel {
        title,
        height: picture.dim().0 as u32,
        width: picture.dim().1 as u32,
        rgb: picture.iter().copied().collect(),
        marks: marks.collect(),
    })
}

fn update(world: &mut World) {
    let finished = world.resource_scope(|world, mut session: Mut<Session>| {
        if world.get_resource::<Episode>().is_none() {
            return Ok(Next::Continue);
        }
        let keys = world.resource::<ButtonInput<KeyCode>>();
        let (again, another) = (keys.pressed(KeyCode::KeyR), keys.pressed(KeyCode::KeyN));
        let was_down = std::mem::replace(&mut session.key_down, again || another);
        if !was_down && again {
            return Ok(Next::Again);
        }
        if !was_down && another {
            return Ok(Next::Another);
        }
        shove(world, &mut session);
        observe_update(world, &session.config);
        session.updates += 1;
        // Same settling time as a headless episode, then one decision per action period.
        let Some(since) = session.updates.checked_sub(crate::episode::SETTLE_UPDATES) else {
            return Ok(Next::Continue);
        };
        if since % session.config.updates_per_action != 0 {
            return Ok(Next::Continue);
        }
        Python::attach(|py| -> PyResult<Next> {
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
            let (action, done, panels): (PyReadonlyArray2<f32>, bool, Option<Vec<Bound<PyAny>>>) =
                session
                    .policy
                    .bind(py)
                    .call1((signals, since == 0))?
                    .extract()?;
            let mut action = action.as_slice()?.to_vec();
            let keys = world.resource::<ButtonInput<KeyCode>>();
            steer_by_hand(&session.config.machine, keys, &mut action);
            act(world, &session.config, &action);
            if let Some(panels) = panels {
                let panels = panels.iter().map(panel).collect::<PyResult<_>>()?;
                world.resource_mut::<Panels>().0 = panels;
            }
            Ok(if done { Next::Another } else { Next::Continue })
        })
    });
    match finished {
        Ok(Next::Continue) => {}
        Ok(Next::Again) => begin(world),
        Ok(Next::Another) => next_episode(world),
        Err(error) => fail(world, error),
    }
}
