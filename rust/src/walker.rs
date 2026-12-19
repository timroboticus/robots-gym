//! Everything specific to robots that walk: their files, actions and the policy that others trained.

use std::path::Path;

use engine::prelude::*;
use framework::prelude::*;

/// What the actions ask for at 1, within what the policy manages: speed ahead (m/s), turning right
/// (rad/s) and speed to the right (m/s).
const FULL: [f32; 3] = [0.5, 1.5, 0.5];
/// The policy hardly turns on the spot, so it walks at least this fast while turning.
const TURNING_MPS: f32 = 0.35;
/// How the policy was trained.
const RATE_HZ: f32 = 25.0;
const ACTION_RAD: f32 = 0.25;

/// Little-endian numbers, as `robots_gym.get` writes them.
struct Numbers<'a>(&'a [u8]);

impl Numbers<'_> {
    fn u32(&mut self) -> Result<u32, String> {
        let (head, rest) = self.0.split_first_chunk().ok_or("the file is cut off")?;
        self.0 = rest;
        Ok(u32::from_le_bytes(*head))
    }

    fn f32s(&mut self, count: usize) -> Result<Vec<f32>, String> {
        let read = |_| self.u32().map(f32::from_bits);
        (0..count).map(read).collect()
    }
}

#[derive(Clone)]
struct Layer {
    /// One row per output.
    weights: Vec<f32>,
    biases: Vec<f32>,
}

/// A fully connected network with ELU between its layers.
#[derive(Clone)]
pub struct Network(Vec<Layer>);

impl Network {
    fn load(file: &[u8], inputs: usize, outputs: usize) -> Result<Self, String> {
        let mut numbers = Numbers(file);
        let mut width = inputs;
        let mut layers = Vec::new();
        for _ in 0..numbers.u32()? {
            let (rows, columns) = (numbers.u32()? as usize, numbers.u32()? as usize);
            if columns != width {
                return Err(format!("a layer has {columns} inputs instead of {width}"));
            }
            layers.push(Layer {
                weights: numbers.f32s(rows * columns)?,
                biases: numbers.f32s(rows)?,
            });
            width = rows;
        }
        if width != outputs {
            return Err(format!("it has {width} outputs, for {outputs} joints"));
        }
        Ok(Self(layers))
    }

    fn run(&self, mut values: Vec<f32>) -> Vec<f32> {
        for (i, layer) in self.0.iter().enumerate() {
            if i > 0 {
                values.iter_mut().for_each(|v| {
                    if *v < 0.0 {
                        *v = v.exp_m1();
                    }
                });
            }
            let rows = layer.weights.chunks_exact(values.len());
            values = rows
                .zip(&layer.biases)
                .map(|(row, bias)| bias + row.iter().zip(&values).map(|(w, v)| w * v).sum::<f32>())
                .collect();
        }
        values
    }

    fn macs(&self) -> f64 {
        self.0.iter().map(|l| l.weights.len() as f64).sum()
    }
}

#[derive(Clone)]
pub struct Walker {
    network: Network,
    /// Name of each joint's drive and the angle that its actions count from.
    joints: Vec<(String, f32)>,
    imu: String,
    last_action: Vec<f32>,
}

impl Walker {
    pub const ACTIONS: usize = 3;

    pub fn macs(&self) -> f64 {
        self.network.macs()
    }
}

/// Reads a robot whose body is in a folder of `bodies`.
pub fn load(
    design: &JointedDesign,
    bodies: &Path,
    catalog: &PartCatalog,
) -> Result<(JointedBuild, Walker), String> {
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
    let body = String::from_utf8(read("body.ron")?).map_err(|e| e.to_string())?;
    let body = Link::from_ron(&body).map_err(|e| format!("body.ron:{e}"))?;
    let mut meshes = Meshes::new();
    load_meshes(&body, &read, &mut meshes)?;
    let build = build_jointed(design, &body, &meshes, catalog).map_err(|r| r.to_string())?;

    let joints: Vec<_> = design
        .joints
        .iter()
        .map(|j| (JointedBuild::drive(&j.name), j.start_rad))
        .collect();
    let imu = build
        .netlist
        .parts
        .iter()
        .find(|(_, s)| matches!(s.model, Model::Imu { .. }))
        .ok_or("a robot that walks needs an IMU")?;
    let imu = imu.0.clone();
    let network = Network::load(&read("policy.bin")?, 9 + 3 * joints.len(), joints.len())
        .map_err(|e| format!("policy.bin: {e}"))?;
    let last_action = vec![0.0; joints.len()];
    let walker = Walker {
        network,
        joints,
        imu,
        last_action,
    };
    Ok((build, walker))
}

fn load_meshes(
    link: &Link,
    read: &impl Fn(&str) -> Result<Vec<u8>, String>,
    meshes: &mut Meshes,
) -> Result<(), String> {
    for look in &link.looks {
        let file = read(&format!("meshes/{}.mesh", look.mesh))?;
        let mut numbers = Numbers(&file);
        let (corners, triangles) = (numbers.u32()?, numbers.u32()?);
        let corners = (0..corners).map(|_| {
            let xyz = [numbers.u32()?, numbers.u32()?, numbers.u32()?];
            Ok(xyz.map(f32::from_bits).into())
        });
        let corners = corners.collect::<Result<_, String>>()?;
        let triangles = (0..triangles)
            .map(|_| Ok([numbers.u32()?, numbers.u32()?, numbers.u32()?]))
            .collect::<Result<_, String>>()?;
        meshes.insert(look.mesh.clone(), (corners, triangles));
    }
    for child in &link.children {
        load_meshes(child, read, meshes)?;
    }
    Ok(())
}

/// From x right, y up, z back to the policy's x ahead, y left, z up.
fn ahead_left_up(v: bevy::math::Vec3) -> [f32; 3] {
    [-v.z, -v.x, v.y]
}

impl Program for Walker {
    fn rate_hz(&self) -> f32 {
        RATE_HZ
    }

    fn reset(&mut self) {
        self.last_action.fill(0.0);
    }

    fn tick(&mut self, io: &ProgramIo) -> PolicyCommand {
        let [mut ahead, right_turn, right] =
            std::array::from_fn(|i| io.operator[i].clamp(-1.0, 1.0) * FULL[i]);
        if right_turn.abs() > 0.1 && ahead.abs() < TURNING_MPS {
            ahead = TURNING_MPS.copysign(ahead);
        }
        let joints: Option<Vec<_>> = self.joints.iter().map(|(d, _)| io.joint(d)).collect();
        let imu = io.imu(&self.imu).and_then(|i| Some((i.gyro_rad_s, i.up?)));
        if let (Some(joints), Some((gyro, up))) = (joints, imu) {
            let mut seen = vec![ahead, -right, -right_turn];
            seen.extend(ahead_left_up(gyro));
            seen.extend(ahead_left_up(-up));
            let angles = joints.iter().zip(&self.joints);
            seen.extend(angles.map(|(j, (_, start))| j.angle_rad - start));
            seen.extend(joints.iter().map(|j| j.velocity_rad_s));
            seen.extend(&self.last_action);
            self.last_action = self.network.run(seen);
        }
        let mut command = PolicyCommand::default();
        for ((out, action), (_, start)) in
            command.iter_mut().zip(&self.last_action).zip(&self.joints)
        {
            *out = action * ACTION_RAD + start;
        }
        command
    }
}
