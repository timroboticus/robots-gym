use framework::check::read_meshes;

use super::hands::{arm_of, pad_of};
use super::*;
use crate::body::joint_limits;

/// Reads a robot whose body is in a folder of `bodies`, and the networks in the folder `extras`.
pub fn load(
    design: &JointedDesign,
    bodies: &Path,
    catalog: &PartCatalog,
    extras: &Path,
    hands: Option<&Hands>,
    body: Option<&str>,
) -> Result<(JointedBuild, Walker), String> {
    let with_hands = hands.map(|h| h.add_to(design)).transpose()?;
    let design = with_hands.as_ref().unwrap_or(design);
    let folder = bodies.join(&design.body);
    let read = |name: &str| {
        std::fs::read(folder.join(name)).map_err(|e| {
            format!(
                "{}: {e}; get it with: python -m robots_gym.get {}",
                folder.join(name).display(),
                design.body
            )
        })
    };
    let body = match body {
        Some(text) => text.to_string(),
        None => String::from_utf8(read("body.ron")?).map_err(|e| e.to_string())?,
    };
    let body = Link::from_ron(&body).map_err(|e| format!("body.ron:{e}"))?;
    let mut meshes = Meshes::new();
    read_meshes(&body, &folder, &mut meshes)
        .map_err(|e| format!("{e}; get it with: python -m robots_gym.get {}", design.body))?;
    let build = build_jointed(design, &body, &meshes, catalog).map_err(|r| r.to_string())?;
    let plain_body = body.without_looks();
    let plain = build_plain(design, &plain_body, catalog);
    let plain = Arc::new(plain.map_err(|r| r.to_string())?);

    let mut limits = BTreeMap::new();
    joint_limits(&plain_body, &mut limits);
    for addition in &design.additions {
        joint_limits(&addition.link, &mut limits);
    }
    let mut joints: Vec<_> = design
        .joints
        .iter()
        .map(|j| {
            let past = j.peak_torque_nm.unwrap_or(j.torque_limit_nm) / j.stiffness_nm_per_rad;
            let (low, high) = limits[&j.name];
            Joint {
                drive: JointedBuild::drive(&j.name),
                start: j.start_rad,
                ends: (low, high),
                reach: (low - past, high + past),
            }
        })
        .collect();
    let whole = plain_body.with_additions(&design.additions, &mut Vec::new());
    let roles = &design.roles;
    let grippers: Vec<&Hand> = roles.arms.iter().filter_map(|a| a.hand.as_ref()).collect();
    let gripping = joints.split_off(joints.len() - grippers.len());
    let own = &design.joints[design.joints.len() - grippers.len()..];
    if own.iter().zip(&grippers).any(|(j, g)| j.name != g.joint) {
        return Err("the joints of the hands have to be the last, left first".into());
    }
    let hands: Vec<_> = gripping
        .into_iter()
        .zip(own)
        .zip(&grippers)
        .map(|((joint, own), gripper)| HandJoint {
            pads: gripper
                .fingers
                .clone()
                .map(|f| pad_of(&whole, &f).unwrap_or_default()),
            drive: joint.drive,
            width: gripper.width.unwrap_or(Width {
                pad_m: (0.0, 0.0),
                face_m: 0.0,
            }),
            ends: joint.ends,
            speed_rad_s: own.max_speed_rad_s.unwrap_or(f32::INFINITY),
            setpoint: joint.start,
            start: joint.start,
        })
        .collect();
    let head_joints: Vec<&String> = roles
        .head
        .iter()
        .flat_map(|h| h.pan.iter().chain(&h.tilt))
        .collect();
    let is_head = |j: &DrivenJoint| head_joints.contains(&&j.name);
    let first = design.joints.iter().position(is_head);
    let first = first.unwrap_or(joints.len());
    if !matches!(joints.len() - first, 0 | 2)
        || !design.joints[first..joints.len()].iter().all(is_head)
    {
        return Err("the last two joints have to be the ones that turn and tilt the head".into());
    }
    let head = joints.split_off(first);
    let arm_joints = if hands.is_empty() {
        Vec::new()
    } else {
        let arms = design.joints[..first].iter().enumerate();
        let ours = |name: &String| roles.arms.iter().any(|a| a.joints.contains(name));
        arms.filter(|(_, j)| ours(&j.name))
            .map(|(i, _)| i)
            .collect()
    };
    let camera = build
        .netlist
        .parts
        .iter()
        .find(|(_, s)| matches!(&s.model, Model::Camera(c) if c.depth.is_some()));
    let camera = camera.map(|(name, _)| name.clone());
    let imu = build
        .netlist
        .parts
        .iter()
        .find(|(_, s)| matches!(s.model, Model::Imu { .. }))
        .ok_or("a robot that walks needs an IMU")?;
    let imu = imu.0.clone();
    read("policy.bin")?;
    let networks = Networks::default();
    let from = |file: PathBuf, inputs: usize, outputs: usize| {
        let live = Live::read(&file, inputs, outputs);
        let live = live.map_err(|e| format!("{}: {e}", file.display()))?;
        networks.add(&live);
        Ok::<_, String>(live)
    };
    let network = from(
        folder.join("policy.bin"),
        9 + 3 * joints.len(),
        joints.len(),
    )?;
    let count = joints.len();
    let trained = |name: &str, inputs: usize, outputs: usize| {
        let file = extras.join(name);
        if file.exists() {
            from(file, inputs, outputs).map(Some)
        } else {
            Ok(None)
        }
    };
    let arms = if hands.is_empty() {
        Vec::new()
    } else {
        roles
            .arms
            .iter()
            .enumerate()
            .map(|(side, arm)| arm_of(design, &whole, arm, side))
            .collect::<Result<_, _>>()?
    };
    let kneeler = match &hands[..] {
        [left, right] => {
            let names: Vec<String> = design.joints[..first]
                .iter()
                .map(|j| j.name.clone())
                .collect();
            Kneeler::new(
                &plain_body,
                &design.additions,
                roles,
                &names,
                joints.iter().map(|j| j.start).collect(),
                joints.iter().map(|j| j.ends).collect(),
                design.joints[..first]
                    .iter()
                    .map(|j| j.stiffness_nm_per_rad)
                    .collect(),
                [&left.pads, &right.pads],
            )
        }
        _ => None,
    };
    let stance = if arms.len() == 2 {
        let names: Vec<String> = design.joints[..first]
            .iter()
            .map(|j| j.name.clone())
            .collect();
        let skeleton = Skeleton::new(&plain_body, &design.additions, &names);
        let own = &design.joints[..first];
        Stance::new(
            skeleton,
            roles,
            &names,
            arms.clone(),
            joints.iter().map(|j| j.ends).collect(),
            own.iter().map(|j| j.stiffness_nm_per_rad).collect(),
            own.iter().map(|j| j.torque_limit_nm).collect(),
        )
    } else {
        None
    };
    let reckoner = (!hands.is_empty())
        .then(|| {
            let names: Vec<String> = design.joints[..first]
                .iter()
                .map(|j| j.name.clone())
                .collect();
            let skeleton = Skeleton::new(&plain_body, &design.additions, &names);
            let feet: Vec<usize> = roles
                .legs
                .iter()
                .filter_map(|leg| skeleton.link(&leg.foot))
                .collect();
            Some(Reckoner::new(skeleton, feet.try_into().ok()?))
        })
        .flatten();
    let soles = roles
        .legs
        .iter()
        .filter_map(|leg| {
            let link = plain_body.find(&leg.foot)?;
            Some((link.name.clone(), link.shapes.first()?.position_m))
        })
        .collect();
    let every = count + head.len() + hands.len();
    let walker = Walker {
        arms,
        soles,
        network,
        networks: networks.clone(),
        extras: Extras {
            // The grippers and knee pads change how it gets up, so it has a network of its own for that.
            getup: trained(
                if hands.is_empty() {
                    "getup.bin"
                } else {
                    "getup-hands.bin"
                },
                FRAMES * (6 + 3 * count) + WAYS,
                count,
            )?,
            stairs: trained(
                "stairs.bin",
                FRAMES * (9 + 3 * count) + STAIRS_PICTURES * (DEPTH_PIXELS + 2),
                count,
            )?,
            agility: trained(
                "agility.bin",
                FRAMES * (9 + 3 * count) + STAIRS_PICTURES * (DEPTH_PIXELS + 2),
                count,
            )?,
            pilot: trained("pilot.bin", PILOT_FRAMES * PILOT_ROW, 4)?,
            course: trained("course.bin", COURSE_INPUTS, 4)?,
            legs: trained("legs.bin", FRAMES * (9 + 3 * count), count)?,
            kneel: if hands.is_empty() {
                None
            } else {
                trained(
                    "kneel.bin",
                    FRAMES * (6 + 3 * count) + WAYS + KNEEL_ACTIONS,
                    count,
                )?
            },
            step: if hands.is_empty() {
                None
            } else {
                trained(
                    "step.bin",
                    FRAMES * (6 + 3 * count) + WAYS + KNEEL_ACTIONS,
                    count,
                )?
            },
        },
        joints,
        head,
        hands,
        arm_joints,
        arm_setpoint: None,
        arms_peak: false,
        choice: Choice::Own,
        kneel_wish: [0.0; KNEEL_ACTIONS],
        stance_wish: [0.0; STANCE_ACTIONS],
        stepped: false,
        stance,
        kneel_up_s: None,
        kneeler,
        head_aim: [0.0; 2],
        gaze: None,
        steady_left_rad: 0.0,
        asked_turn: 0.0,
        imu,
        camera,
        last_action: vec![0.0; count],
        told: PolicyCommand::default(),
        whole_last: vec![0.0; every],
        whole_told: Vec::new(),
        goal: None,
        goal_now: [0.0; 6],
        reckoner,
        mode: Mode::Walking,
        since_s: 0.0,
        calm_s: None,
        tries: 0,
        frames: VecDeque::new(),
        pictures: VecDeque::new(),
        step_seen_s: 0.0,
        step_in_last: false,
        pilot_frames: VecDeque::new(),
        tall: Vec::new(),
        tall_frames: VecDeque::new(),
        pilot_wish: [0.0; 4],
        pilot_next_s: 0.0,
        on_course: false,
        roams: false,
        track: VecDeque::new(),
        asked_mps: Vec2::ZERO,
        post: None,
        tags_s: -1.0,
        doing: Arc::default(),
        walking: folder.join("policy.bin"),
        plain,
    };
    Ok((build, walker))
}
