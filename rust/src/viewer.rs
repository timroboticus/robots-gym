//! The engine's viewer with a Python policy in the loop.

use std::collections::VecDeque;

use bevy::prelude::*;
use engine::prelude::*;
use numpy::ndarray::Array2;
use numpy::{PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::arm::{Arm, Grip};
use crate::episode::{Episode, EpisodeConfig, act, observe_update, start};
use crate::kiwi::MOVES;
use crate::machine::Machine;
use crate::signals;
use crate::walker::Walker;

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
    by_hand: ByHand,
}

enum Next {
    Continue,
    Again,
    Another,
}

pub fn run(config: EpisodeConfig, seeds: Vec<u64>, policy: Py<PyAny>) -> PyResult<()> {
    let mut app = App::new();
    let seed = seeds.first().copied().unwrap_or(0);
    let dirt = config.has_dirt() && !config.world.clean;
    // Filming: every picture shows one update of the simulation, however fast the window draws.
    let filming = std::env::var("ROBOTS_SHOTS").is_ok() && shots_every_s().fract() != 0.0;
    let window = if filming {
        bevy::window::Window {
            present_mode: bevy::window::PresentMode::AutoNoVsync,
            resolution: bevy::window::WindowResolution::new(1280, 720),
            resizable: false,
            ..default()
        }
    } else {
        default()
    };
    let windows = WindowPlugin {
        primary_window: Some(window),
        ..default()
    };
    if filming {
        let update = std::time::Duration::from_secs_f64(1.0 / TIMESTEP_HZ);
        app.insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(update));
    }
    app.add_plugins((
        DefaultPlugins.set(windows),
        SimPlugin { seed },
        ViewerPlugin,
    ))
    .add_plugins(CameraPlugin {
        preview: Some((640, 360)),
    })
    .add_plugins(ClearIf(config.world.clean))
    .insert_resource(Session {
        config,
        seeds: seeds.into(),
        policy,
        updates: 0,
        seed,
        key_down: false,
        shove_down: false,
        shoves: 0,
        by_hand: ByHand::default(),
    })
    .insert_resource(LastError::default())
    .add_systems(
        Startup,
        (spawn_caption, |world: &mut World| next_episode(world)),
    )
    .add_systems(FixedPostUpdate, update)
    .add_systems(Update, (take_screenshots, follow_lane));
    if dirt {
        app.add_plugins(DirtPlugin);
    }
    let error = app.world().resource::<LastError>().0.clone();
    app.run();
    let error = error.lock().ok().and_then(|mut e| e.take());
    error.map_or(Ok(()), Err)
}

/// The room to clean, if it is one.
struct ClearIf(bool);

impl Plugin for ClearIf {
    fn build(&self, app: &mut App) {
        if self.0 {
            app.add_plugins(crate::clean::CleanPlugin);
        }
    }
}

/// A line of text that the policy sets, at the bottom of the window.
#[derive(Component)]
struct Caption;

fn spawn_caption(mut commands: Commands) {
    commands.spawn((
        Caption,
        Text::new(""),
        TextFont {
            font_size: FontSize::Px(16.0),
            ..default()
        },
        TextColor(Color::WHITE),
        BackgroundColor(Color::srgba(0.0, 0.0, 0.0, 0.6)),
        Node {
            position_type: PositionType::Absolute,
            bottom: Val::Px(8.0),
            left: Val::Px(8.0),
            padding: UiRect::all(Val::Px(8.0)),
            ..default()
        },
    ));
}

fn set_caption(world: &mut World, caption: String) {
    let mut captions = world.query_filtered::<&mut Text, With<Caption>>();
    for mut text in captions.iter_mut(world) {
        if text.0 != caption {
            text.0.clone_from(&caption);
        }
    }
}

fn shots_every_s() -> f64 {
    let every = std::env::var("ROBOTS_SHOTS_EVERY").ok();
    let every = every.and_then(|v| v.parse().ok());
    every.filter(|s| *s > 0.0).unwrap_or(2.0)
}

/// With `$ROBOTS_SHOTS` a folder: saves the window every 2 simulated seconds as `t0042.png`, or every
/// `$ROBOTS_SHOTS_EVERY` seconds, with the caption at that moment in `captions.txt`, and closes after
/// `$ROBOTS_SHOTS_S` simulated seconds. An interval that isn't whole seconds is for films: it counts the shots instead
/// (`s000042.png`), and the simulation then runs one update per drawn picture instead of in real time.
fn take_screenshots(world: &mut World, mut shots: Local<u64>) {
    let Ok(folder) = std::env::var("ROBOTS_SHOTS") else {
        return;
    };
    let every_s = shots_every_s();
    let now = world.resource::<Physics>().time_s();
    // Counted, so that an interval like 0.04 s doesn't drift.
    if now < *shots as f64 * every_s {
        return;
    }
    let name = if every_s.fract() == 0.0 {
        format!("t{:04}", now.round() as u64)
    } else {
        format!("s{:06}", *shots)
    };
    *shots += 1;
    let last_s: f64 = std::env::var("ROBOTS_SHOTS_S")
        .map_or(f64::INFINITY, |v| v.parse().unwrap_or(f64::INFINITY));
    if now > last_s {
        world.write_message(AppExit::Success);
        return;
    }
    let path = format!("{folder}/{name}.png");
    let caption: Vec<String> = world
        .query_filtered::<&Text, With<Caption>>()
        .iter(world)
        .map(|t| t.0.replace('\n', " / "))
        .collect();
    let line = format!("{name} {}\n", caption.join(" "));
    let log = format!("{folder}/captions.txt");
    let _ = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log)
        .and_then(|mut f| std::io::Write::write_all(&mut f, line.as_bytes()));
    world
        .spawn(bevy::render::view::screenshot::Screenshot::primary_window())
        .observe(bevy::render::view::screenshot::save_to_disk(path));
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
        session.by_hand.aim = None;
        session.by_hand.holds = None;
        let seed = session.seed;
        if let Err(error) = start(world, &session.config, seed, session.config.world.keep_wear) {
            fail(world, PyValueError::new_err(error));
            return;
        }
        let robot = world.resource::<Episode>().robot;
        let (distance_m, height_m) = session.config.machine.chase_camera();
        let camera = ChaseCamera {
            distance_m,
            height_m,
        };
        let Some(ninja) = world.resource::<Episode>().ninja.clone() else {
            world.entity_mut(robot).insert((CameraTarget, camera));
            return;
        };
        // From the side and a little behind, turned with the lane and not with the robot, so that one sees the
        // obstacles under its feet.
        let camera = ChaseCamera {
            distance_m: 3.2,
            height_m: 0.9,
        };
        let turn = Quat::from_rotation_y(ninja.heading - LANE_VIEW_RAD);
        let at = Transform::from_rotation(turn);
        world.spawn((crate::episode::Goal, LaneCamera, CameraTarget, camera, at));
    });
}

/// How far the camera on a `ninja` course is turned from looking along the lane.
const LANE_VIEW_RAD: f32 = 1.1;

/// What the camera follows on a `ninja` course instead of the robot.
#[derive(Component)]
struct LaneCamera;

fn follow_lane(
    episode: Option<Res<Episode>>,
    robots: Query<&Transform, Without<LaneCamera>>,
    mut targets: Query<&mut Transform, With<LaneCamera>>,
) {
    let robot = episode.and_then(|e| robots.get(e.robot).ok().copied());
    if let (Some(robot), Ok(mut target)) = (robot, targets.single_mut()) {
        // A little ahead of the robot, to see what comes.
        let ahead = target.rotation * Quat::from_rotation_y(LANE_VIEW_RAD) * Vec3::NEG_Z;
        target.translation = robot.translation.with_y(0.45) + 0.5 * ahead;
    }
}

/// How fast a shove makes a robot.
const SHOVE_MPS: f32 = 1.2;

/// Arrow keys or WASD take over from the policy while they are held. H lights a headlight, and Q and
/// E step sideways on legs, where I, J, K and L turn the head. With hands, Z and X close and open the left
/// and the right gripper, and F holds both arms out in front or lets them go.
fn steer_by_hand(
    machine: &dyn Machine,
    keys: &ButtonInput<KeyCode>,
    by_hand: &mut ByHand,
    action: &mut [f32],
) {
    let axis = |plus: [KeyCode; 2], minus: [KeyCode; 2]| {
        f32::from(keys.any_pressed(plus)) - f32::from(keys.any_pressed(minus))
    };
    use KeyCode::*;
    let drive = axis([ArrowUp, KeyW], [ArrowDown, KeyS]);
    let turn = axis([ArrowRight, KeyD], [ArrowLeft, KeyA]);
    if machine.walks() {
        let side = axis([KeyE; 2], [KeyQ; 2]);
        if [drive, turn, side] != [0.0; 3] {
            action.fill(0.0);
            action[..3].copy_from_slice(&[drive, turn, side]);
        }
        if !machine.turns_head() {
            return;
        }
        let head = [axis([KeyL; 2], [KeyJ; 2]), axis([KeyI; 2], [KeyK; 2])];
        if head != [0.0; 2] {
            action[4..6].copy_from_slice(&head);
        }
        if action.len() > Walker::ACTIONS {
            hold_by_hand(keys, by_hand, &mut action[Walker::ACTIONS..]);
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

/// Each key toggles once while it is down. The first one takes over from the policy until the episode restarts.
fn hold_by_hand(keys: &ButtonInput<KeyCode>, by_hand: &mut ByHand, action: &mut [f32]) {
    use KeyCode::*;
    let down = [KeyZ, KeyX, KeyF].map(|key| keys.pressed(key));
    let was = std::mem::replace(&mut by_hand.holds_down, down);
    let keys: [bool; 3] = std::array::from_fn(|i| down[i] && !was[i]);
    if by_hand.holds.is_none() && !keys.contains(&true) {
        return;
    }
    let held = by_hand.holds.get_or_insert([true, true, false]);
    for (held, pressed) in held.iter_mut().zip(keys) {
        *held ^= pressed;
    }
    let [left, right, arms] = *held;
    let open = |is: bool| if is { 1.0 } else { -1.0 };
    action[..3].copy_from_slice(&[open(left), open(right), open(arms)]);
    // Upper arms down and forearms ahead, with the jaws closing across, as if carrying something.
    if arms {
        let holding = &crate::walker::HOLDING;
        action[3..3 + holding.len()].copy_from_slice(holding);
    }
}

/// What a person makes an arm do.
#[derive(Default)]
struct ByHand {
    /// Of a robot on legs with hands: whether its left and right gripper are open, and whether it holds its arms out.
    holds: Option<[bool; 3]>,
    holds_down: [bool; 3],
    /// Keys turn joints instead of moving the hand. On a robot that drives, they move the hand instead of driving.
    joints: bool,
    tab_down: bool,
    /// Angles and where the hand points, once a person has taken over.
    aim: Option<(Vec<f32>, Vec3)>,
}

const HAND_MPS: f32 = 0.15;
const HAND_RAD_S: f32 = 1.0;
const FINGERS_RAD_S: f32 = 1.5;

/// The first key takes an arm over from the policy, until the episode restarts. It stays where it is
/// while no key is held.
fn move_by_hand(
    arm: &Arm,
    by_hand: &mut ByHand,
    keys: &ButtonInput<KeyCode>,
    dt: f32,
    action: &mut [f32],
) {
    use KeyCode::*;
    let axis = |plus: KeyCode, minus: KeyCode| {
        (f32::from(keys.pressed(plus)) - f32::from(keys.pressed(minus))) * dt
    };
    let [right, ahead, up] = [axis(KeyD, KeyA), axis(KeyW, KeyS), axis(KeyI, KeyK)];
    let [tilt, roll] = [axis(ArrowUp, ArrowDown), axis(ArrowRight, ArrowLeft)];
    let (side, open) = (axis(KeyL, KeyJ), axis(KeyQ, KeyE));
    if by_hand.aim.is_none() {
        if [right, ahead, up, tilt, roll, side, open] == [0.0; 7] {
            return;
        }
        let angles = arm.command(action)[..action.len()].to_vec();
        let points = arm.grip(&angles).points;
        by_hand.aim = Some((angles, points));
    }
    let Some((angles, points)) = &mut by_hand.aim else {
        return;
    };
    let fingers = angles.len() - 1;
    angles[fingers] += open * FINGERS_RAD_S;
    if by_hand.joints {
        let turns = [right, ahead, up, tilt, roll, side];
        for (angle, turn) in angles[..fingers].iter_mut().zip(turns) {
            *angle += turn * HAND_RAD_S;
        }
        arm.keep_to_limits(angles);
        *points = arm.grip(angles).points;
    } else if [right, ahead, up, tilt, roll] != [0.0; 5] {
        let from = arm.grip(angles).at_m;
        let to = from + Vec3::new(right, up, -ahead) * HAND_MPS;
        let side_of = |at: Vec3| (-at.x).atan2(-at.z);
        // The whole arm turns to the side, so the hand can't keep pointing the same way.
        *points = Quat::from_rotation_y(side_of(to) - side_of(from)) * *points;
        let level = Quat::from_rotation_y(side_of(to)) * Vec3::X;
        *points = Quat::from_axis_angle(level, tilt * HAND_RAD_S) * *points;
        angles[fingers - 1] += roll * HAND_RAD_S;
        arm.keep_to_limits(angles);
        let goal = Grip {
            at_m: to,
            points: *points,
            across: None,
        };
        *angles = arm.reach(angles, goal);
    }
    arm.keep_to_limits(angles);
    action.copy_from_slice(&arm.action(angles));
}

/// Keys drive as they do a robot on legs, or move the arm after Tab, while the robot stands. The arm stays as it
/// was left while it drives.
fn drive_or_move(
    arm: &Arm,
    by_hand: &mut ByHand,
    keys: &ButtonInput<KeyCode>,
    dt: f32,
    action: &mut [f32],
) {
    use KeyCode::*;
    let (moves, angles) = action.split_at_mut(MOVES);
    let moving_arm = std::mem::take(&mut by_hand.joints);
    if moving_arm {
        move_by_hand(arm, by_hand, keys, dt, angles);
        moves.fill(0.0);
    } else {
        move_by_hand(arm, by_hand, &ButtonInput::default(), dt, angles);
        let axis = |plus: [KeyCode; 2], minus: [KeyCode; 2]| {
            f32::from(keys.any_pressed(plus)) - f32::from(keys.any_pressed(minus))
        };
        let wanted = [
            axis([ArrowUp, KeyW], [ArrowDown, KeyS]),
            axis([KeyE; 2], [KeyQ; 2]),
            axis([ArrowRight, KeyD], [ArrowLeft, KeyA]),
        ];
        if wanted != [0.0; MOVES] {
            moves.copy_from_slice(&wanted);
        }
    }
    by_hand.joints = moving_arm;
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
        let keys = world.resource::<ButtonInput<KeyCode>>();
        let tab = keys.pressed(KeyCode::Tab);
        if tab && !std::mem::replace(&mut session.by_hand.tab_down, tab) {
            session.by_hand.joints ^= true;
            if session.config.machine.carries_arm() {
                let what = if session.by_hand.joints {
                    "move the arm"
                } else {
                    "drive"
                };
                println!("The keys {what}.");
            }
        }
        session.by_hand.tab_down = tab;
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
            crate::clean::add_room(&signals, &session.config, [&*world])?;
            type Decided<'py> = (
                PyReadonlyArray2<'py, f32>,
                bool,
                Option<Vec<Bound<'py, PyAny>>>,
                Option<String>,
            );
            let (action, done, panels, caption): Decided = session
                .policy
                .bind(py)
                .call1((signals, since == 0))?
                .extract()?;
            let mut action = action.as_slice()?.to_vec();
            let keys = world.resource::<ButtonInput<KeyCode>>();
            let Session {
                config, by_hand, ..
            } = &mut *session;
            let dt = config.updates_per_action as f32 / TIMESTEP_HZ as f32;
            let machine = &*config.machine;
            match machine.arm() {
                Some(arm) if machine.at_table() => {
                    move_by_hand(arm, by_hand, keys, dt, &mut action)
                }
                Some(arm) => drive_or_move(arm, by_hand, keys, dt, &mut action),
                None => steer_by_hand(machine, keys, by_hand, &mut action),
            }
            act(world, &session.config, &action);
            if let Some(panels) = panels {
                let panels = panels.iter().map(panel).collect::<PyResult<_>>()?;
                world.resource_mut::<Panels>().0 = panels;
            }
            if let Some(caption) = caption {
                set_caption(world, caption);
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

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;

    #[test]
    fn keys_move_the_hand_of_an_arm() {
        let robots = Path::new(env!("CARGO_MANIFEST_DIR")).join("../src/robots_gym/robots");
        let design = std::fs::read_to_string(robots.join("so101.ron")).unwrap();
        let design = framework::prelude::JointedDesign::from_ron(&design).unwrap();
        let extras = robots.join("so101");
        let (_, arm) =
            crate::arm::load(&design, Path::new("none"), &parts::catalog(), &extras, None).unwrap();
        let mut by_hand = ByHand::default();
        let mut hold = |keys: &[KeyCode], joints: bool| {
            by_hand.joints = joints;
            let mut pressed = ButtonInput::default();
            keys.iter().for_each(|k| pressed.press(*k));
            // What the policy wants, which no longer counts after the first key.
            let mut action = arm.rest_action();
            for _ in 0..10 {
                move_by_hand(&arm, &mut by_hand, &pressed, 0.05, &mut action);
            }
            arm.command(&action)[..6].to_vec()
        };
        let near = |a: Vec3, b: Vec3| assert!(a.abs_diff_eq(b, 2e-3), "{a} {b}");
        let start = arm.grip(&hold(&[], false)).at_m;
        let moved = hold(&[KeyCode::KeyD, KeyCode::KeyI], false);
        let there = start + Vec3::new(0.075, 0.075, 0.0);
        near(arm.grip(&moved).at_m, there);
        assert_eq!(hold(&[], false), moved);
        let closed = hold(&[KeyCode::KeyE], false);
        assert!(closed[5] < moved[5] - 0.5);
        near(arm.grip(&closed).at_m, there);
        let turned = hold(&[KeyCode::KeyA], true);
        assert!((turned[0] - closed[0] + 0.5).abs() < 1e-2);
        assert!((turned[1] - closed[1]).abs() < 1e-2);
    }

    #[test]
    fn keys_drive_or_move_the_arm() {
        let robots = Path::new(env!("CARGO_MANIFEST_DIR")).join("../src/robots_gym/robots");
        let design = std::fs::read_to_string(robots.join("so101.ron")).unwrap();
        let design = framework::prelude::JointedDesign::from_ron(&design).unwrap();
        let extras = robots.join("so101");
        let (_, arm) =
            crate::arm::load(&design, Path::new("none"), &parts::catalog(), &extras, None).unwrap();
        let mut by_hand = ByHand::default();
        let mut hold = |keys: &[KeyCode], moves_arm: bool| {
            by_hand.joints = moves_arm;
            let mut pressed = ButtonInput::default();
            keys.iter().for_each(|k| pressed.press(*k));
            let mut action = [vec![0.0; MOVES], arm.rest_action()].concat();
            drive_or_move(&arm, &mut by_hand, &pressed, 0.05, &mut action);
            assert_eq!(by_hand.joints, moves_arm);
            action
        };
        let drives = hold(&[KeyCode::KeyW, KeyCode::KeyQ], false);
        assert_eq!(drives[..MOVES], [1.0, -1.0, 0.0]);
        assert_eq!(drives[MOVES..], arm.rest_action());
        let moves = hold(&[KeyCode::KeyW], true);
        assert_eq!(moves[..MOVES], [0.0; MOVES]);
        assert_ne!(moves[MOVES..], arm.rest_action());
        let drives = hold(&[KeyCode::KeyD], false);
        assert_eq!(drives[..MOVES], [0.0, 0.0, 1.0]);
        for (is, left) in drives.iter().zip(&moves).skip(MOVES) {
            assert!((is - left).abs() < 1e-5, "the arm stays where it was left");
        }
    }
}
