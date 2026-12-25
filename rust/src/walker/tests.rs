use super::pilot::tallest;
use super::*;
use crate::config::Settings;
use crate::episode::{Episode, EpisodeConfig, HeadlessSim, RobotLayout, load_robot};
use crate::network::Network;
use crate::places::Place;
use engine::prelude::{BodyDef, BodyTree, GeomDef, JointDef, Shape, TreeBodies};

fn settings(hands: bool) -> Settings {
    let robots = Path::new(env!("CARGO_MANIFEST_DIR")).join("../src/robots_gym/robots");
    Settings {
        robot: robots.join("humanoid.ron"),
        parts_dirs: Vec::new(),
        control_hz: 20,
        macs: 10_000.0,
        max_steer: 0.3,
        arena_size_m: 4.0,
        obstacles: 0,
        obstacle_size_m: (0.1, 0.4),
        spawn_clearance_m: 0.4,
        goal_distance_m: (1.0, 2.5),
        goal_clearance_m: 0.25,
        ambient_c: (25.0, 25.0),
        battery_soc: (1.0, 1.0),
        floor: "concrete".into(),
        wind_mps: None,
        wind_gusts: 0.2,
        visibility_m: None,
        floor_friction: None,
        marker: false,
        picture_px: None,
        picture_hz: None,
        fallen: false,
        fallen_where: "open".into(),
        stairs_m: None,
        terrain: None,
        course: false,
        ninja: None,
        ninja_stations: None,
        fine_depth: false,
        lighting: None,
        furnished: false,
        room_size_m: (4.0, 6.0),
        robot_radius_m: 0.3,
        things: (0, 0),
        target: None,
        vision_s: None,
        thing: None,
        reach_m: (0.15, 0.26),
        damage: false,
        wear: None,
        broken: (0, 0),
        broken_parts: Vec::new(),
        keep_wear: false,
        spread: 0.0,
        hands,
        clean: false,
        room_type: None,
        mess: None,
        object_variety: false,
        dirt_specks: 0,
        rig: None,
        variants: None,
        bounce: false,
        sensor_bias: false,
        bus_drop_rate: None,
        gear_play: false,
        lens_dust: false,
    }
}

/// Needs the humanoid in `$ROBOTS_BODIES`: `python -m robots_gym.get humanoid`.
fn humanoid(hands: bool) -> Option<EpisodeConfig> {
    let bodies = PathBuf::from(std::env::var("ROBOTS_BODIES").ok()?);
    let world = settings(hands);
    let text = std::fs::read_to_string(&world.robot).unwrap();
    let machine = load_robot(&world.robot, &text, &world, &bodies, None).unwrap();
    let layout = RobotLayout::new(&*machine).unwrap();
    let arena = engine::prelude::ArenaConfig {
        obstacle_count: 0,
        ..Default::default()
    };
    let arena = arena
        .with_materials(&parts::catalog(), "concrete", "plywood")
        .unwrap();
    Some(EpisodeConfig {
        machine,
        layout,
        arena,
        room: None,
        thing: None,
        place: Place::Open,
        updates_per_action: 3,
        world,
        variety: None,
    })
}

/// Carries a mug of `kg` in the left gripper for 10 s at 0.4 m/s, then stands for 3 minutes. The arms hang, or
/// with `ahead` the elbows are bent by 45° and it doesn't stop. Returns how far it slipped while walking.
fn carry(config: &EpisodeConfig, kg: f32, ahead: bool) -> f32 {
    let mut sim = HeadlessSim::new(config, 1).unwrap();
    let mut action = vec![0.0; config.machine.action_size()];
    // The left gripper just touches the mug.
    action[6..8].copy_from_slice(&[0.535, 1.0]);
    if ahead {
        action[8] = 1.0;
        let elbow = 0.8 / 1.57;
        action[9..19].copy_from_slice(&[
            0.333,
            -0.667,
            0.0,
            2.0 * elbow - 1.0,
            -0.331,
            -0.333,
            0.667,
            0.0,
            1.0 - 2.0 * elbow,
            0.331,
        ]);
    }
    let run = |sim: &mut HeadlessSim, action: &[f32], steps: usize| {
        (0..steps).for_each(|_| sim.step(config, action));
    };
    run(&mut sim, &action, 40);
    let palm = |sim: &HeadlessSim| {
        let world = sim.world();
        let robot = world.resource::<Episode>().robot;
        let palm = world.get::<TreeBodies>(robot).unwrap().0["hand_left_palm"];
        *world.get::<Transform>(palm).unwrap()
    };
    // 8 cm wide and 10 cm high, against the fixed pad, and as upright as it can be between the pads. What it is
    // made of doesn't matter, as the pads' friction counts alone.
    let at = palm(&sim);
    let middle = at.transform_point(Vec3::new(0.0, -0.09, -0.011 + 0.04));
    let up = at.rotation.inverse() * Vec3::Y;
    let upright = at.rotation * Quat::from_rotation_z((-up.x).atan2(up.y));
    let mut mug = BodyDef::new("mug", JointDef::Free)
        .at(Transform::from_translation(middle).with_rotation(upright));
    let shape = Shape::Cylinder {
        radius: 0.04,
        length: 0.1,
    };
    mug.geoms.push(GeomDef::new(
        "mug",
        shape,
        kg,
        parts::catalog().materials["abs"].clone(),
    ));
    let mug = sim.world_mut().spawn(BodyTree(mug)).id();
    let in_hand = |sim: &HeadlessSim| {
        let at = sim.world().get::<Transform>(mug).unwrap().translation;
        palm(sim).compute_affine().inverse().transform_point3(at)
    };
    let signal = |sim: &HeadlessSim, name: &str| {
        let columns = crate::signals::columns(config);
        let mut row = vec![0.0; columns.iter().map(|c| c.1).sum()];
        crate::signals::write(sim.world(), config, &mut row);
        let at: usize = columns
            .iter()
            .take_while(|c| c.0 != name)
            .map(|c| c.1)
            .sum();
        row[at..].to_vec()
    };
    action[6] = -1.0;
    run(&mut sim, &action, 20);
    let held = in_hand(&sim);
    action[0] = 0.4;
    let mut slipped = 0.0f32;
    for _ in 0..200 {
        sim.step(config, &action);
        slipped = slipped.max(in_hand(&sim).distance(held));
    }
    let up = signal(&sim, "true_up")[0];
    println!("{kg} kg, ahead {ahead}: walking 10 s, slipped {slipped:.4} m, up {up:.2}");
    if ahead {
        // The designers' policy falls when it stops with its elbows bent.
        return slipped;
    }
    action[0] = 0.0;
    let drive = config
        .layout
        .health_names
        .iter()
        .position(|n| n == "hand_left_joint drive");
    let before = in_hand(&sim);
    run(&mut sim, &action, 3600);
    let hot = signal(&sim, "true_temperatures_c")[drive.unwrap()];
    println!(
        "  standing 3 minutes: slipped {:.4} m, servo at {hot:.1} C",
        in_hand(&sim).distance(before)
    );
    slipped
}

/// Prints what it measures: `cargo test --release holds_a_mug -- --ignored --nocapture`.
#[test]
#[ignore = "needs the humanoid's body"]
fn holds_a_mug_while_it_walks() {
    let Some(config) = humanoid(true) else {
        return;
    };
    // With 0.5 kg and the elbows bent the designers' policy falls.
    let slipped: Vec<f32> = [(0.3, false), (0.5, false), (0.3, true)]
        .into_iter()
        .map(|(kg, ahead)| carry(&config, kg, ahead))
        .collect();
    assert!(slipped.iter().all(|s| *s < 0.05), "{slipped:?}");
}

#[test]
fn a_mug_stands_out_from_the_floor() {
    let view = Quat::from_rotation_x(-0.5);
    let (width, height) = CAMERA_PX;
    let across = |i: u32, n: u32| (2 * i + 1) as f32 / n as f32 - 1.0;
    let mut picture = Vec::new();
    for (row, column) in (0..height).flat_map(|r| (0..width).map(move |c| (r, c))) {
        let (x, y) = (across(column, width), across(row, height));
        let ray = view * Vec3::new(x * DEPTH_SPAN.0, -y * DEPTH_SPAN.1, -1.0);
        let floor = -EYE_M / ray.y;
        // 8 cm wide and 10 cm high, 1.5 m away.
        let front = -1.5 / ray.z;
        let on_mug = (ray.x * front).abs() < 0.04 && (0.0..0.1).contains(&(EYE_M + ray.y * front));
        picture.push(if on_mug { front } else { floor });
    }
    // It is wrong about which way is up.
    let tall = tallest(
        &picture,
        Quat::from_rotation_z(0.02) * Quat::from_rotation_x(-0.52),
    );
    let highest = tall.iter().copied().fold(0.0, f32::max) * TALL_M;
    assert!((0.05..0.1).contains(&highest), "{highest}");
    assert!(tall.iter().filter(|t| t.abs() > 0.05).count() <= 4);
    assert_eq!(smaller(&picture).len(), DEPTH_PIXELS);
}

/// A network of one layer without weights, but for `weights`: (output, input, weight).
pub(crate) fn fixed_network(
    inputs: usize,
    biases: &[f32],
    weights: &[(usize, usize, f32)],
) -> Vec<u8> {
    let mut all = vec![0.0f32; biases.len() * inputs];
    for (output, input, weight) in weights {
        all[output * inputs + input] = *weight;
    }
    let sizes = [1, biases.len() as u32, inputs as u32];
    let mut bytes: Vec<u8> = sizes.iter().flat_map(|n| n.to_le_bytes()).collect();
    bytes.extend(all.iter().chain(biases).flat_map(|v| v.to_le_bytes()));
    bytes
}

#[test]
fn a_whole_body_network_moves_every_joint() {
    let Some(bodies) = std::env::var_os("ROBOTS_BODIES") else {
        return eprintln!("skipped: no $ROBOTS_BODIES");
    };
    let file = settings(true).robot;
    let text = std::fs::read_to_string(&file).unwrap();
    let design = JointedDesign::from_ron(&text).unwrap();
    let hands = crate::machine::Kind::of(&text).unwrap().hands.unwrap();
    let (catalog, extras) = (parts::catalog(), file.with_extension(""));
    let (_, mut walker) = load(
        &design,
        bodies.as_ref(),
        &catalog,
        &extras,
        Some(&hands),
        None,
    )
    .unwrap();
    let (inputs, outputs) = walker.whole_size();
    assert_eq!((inputs, outputs), (2884, 26));

    // Far past what an action may be, an ordinary one, and for the first joint where the thing is ahead.
    let mut biases: Vec<f32> = (0..outputs).map(|i| [20.0, -1.0, 0.5][i % 3]).collect();
    biases[0] = 0.0;
    let row = WHOLE_REST + 4 * outputs;
    let newest = (FRAMES - 1) * row;
    let bytes = fixed_network(inputs, &biases, &[(0, newest, 2.0)]);
    assert!(Network::load(&bytes, inputs - 1, outputs).is_err());
    let network = Network::load(&bytes, inputs, outputs).unwrap();
    walker.choice = Choice::Whole(Live::fixed(network, inputs, outputs));
    walker.goal_now = [0.4, 0.0, 0.0, 1.0, 0.0, 0.0];
    let picture = (0.0, vec![0.0; DEPTH_PIXELS + 2], vec![0.0; DEPTH_PIXELS]);
    walker.pictures.push_back(picture);
    // Every joint is where it starts.
    let body = Body {
        gyro: [0.0; 3],
        up: [0.0, 0.0, 1.0],
        angles: vec![0.0; walker.joints.len()],
        speeds: vec![0.0; walker.joints.len()],
        head: [0, 1].map(|i| walker.head[i].start),
        head_speeds: [0.0; 2],
        jaws: vec![[0.0; 2]; 2],
    };
    biases[0] = 0.8;
    // Its actions move what the arms and the head are told, twice as far in two decisions. The legs get angles.
    for decisions in [1.0, 2.0] {
        walker.whole(0.0, &body);
        let command = walker.whole_command();
        let joints = walker.joints.iter().chain(&walker.head);
        for (i, joint) in joints.enumerate() {
            let step = WHOLE_STEP_RAD * biases[i].clamp(-WHOLE_MOST, WHOLE_MOST);
            let leg = i < walker.joints.len() && !walker.arm_joints.contains(&i);
            let wanted = if leg {
                joint.start + ACTION_RAD * biases[i].clamp(-MOST, MOST)
            } else {
                joint.start + decisions * step
            };
            // An arm may be told past its ends, to bear a load there.
            let press = if walker.arm_joints.contains(&i) {
                WHOLE_ARM_PRESS_RAD
            } else {
                0.0
            };
            let wanted = wanted.clamp(joint.ends.0 - press, joint.ends.1 + press);
            assert!((command[i] - wanted).abs() < 1e-5, "{i}: {}", command[i]);
        }
        // A jaw goes no faster than its servo turns, and a little past its closed end.
        for (i, hand) in walker.hands.iter().enumerate() {
            let most = hand.speed_rad_s / RATE_HZ;
            let step = (WHOLE_STEP_RAD * biases[24 + i].min(WHOLE_MOST)).clamp(-most, most);
            let wanted = hand.start + decisions * step;
            let wanted = wanted.clamp(hand.ends.0 - WHOLE_PRESS_RAD, hand.ends.1);
            assert!(
                (command[24 + i] - wanted).abs() < 1e-5,
                "{i}: {}",
                command[24 + i]
            );
        }
    }
    let command = walker.whole_command();
    assert_eq!(command[PEAK_CHANNEL], 1.0);
}
