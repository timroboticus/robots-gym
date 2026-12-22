//! Everything specific to robots on two driven wheels: their actions, firmware and odometry.

use std::f32::consts::{PI, TAU};

use bevy::prelude::*;
use engine::prelude::*;
use framework::prelude::*;

use crate::episode::RobotLayout;
use crate::machine::{Machine, Robot};

/// Command channels that a policy's actions fill, in order. The last one only exists on robots with a
/// headlight.
const ACTIONS: [usize; 3] = [THROTTLE, STEER, HEADLIGHT];

#[derive(Clone)]
pub struct Wheeled {
    pub base: WheelBase,
    pins: DrivePins,
    max_steer: f32,
    headlight: Option<LightPin>,
}

impl Wheeled {
    pub fn new(build: &RobotBuild, max_steer: f32) -> Result<Self, String> {
        Ok(Self {
            base: build
                .wheel_base()
                .ok_or("the robot needs an encoder on both wheel motors for odometry")?,
            pins: build
                .design
                .drive_pins
                .clone()
                .ok_or("the robot design has no drive_pins")?,
            max_steer,
            headlight: build.design.headlight.clone(),
        })
    }

    pub fn actions(&self) -> &'static [usize] {
        &ACTIONS[..if self.headlight.is_some() { 3 } else { 2 }]
    }

    pub fn firmware(&self, computer: &str) -> PolicyDrive {
        PolicyDrive {
            pins: self.pins.clone(),
            computer: computer.into(),
            timeout_s: 0.5,
            max_steer: self.max_steer,
            headlight: self.headlight.clone(),
        }
    }
}

impl Machine for Robot<RobotBuild, Wheeled> {
    fn netlist(&self) -> &Netlist {
        &self.build.netlist
    }

    fn report(&self) -> &Report {
        &self.build.report
    }

    fn action_size(&self) -> usize {
        self.program.actions().len()
    }

    fn command(&self, action: &[f32]) -> PolicyCommand {
        let mut command = PolicyCommand::default();
        for (&channel, value) in self.program.actions().iter().zip(action) {
            command[channel] = *value;
        }
        command
    }

    fn spawn(
        &self,
        commands: &mut Commands,
        at: Transform,
        _posture: Option<&Posture>,
        computer: &str,
    ) -> Entity {
        spawn_robot(commands, &self.build, at, self.program.firmware(computer))
    }

    fn chase_camera(&self) -> (f32, f32) {
        (0.9, 0.6)
    }

    fn wheel_base(&self) -> Option<&WheelBase> {
        Some(&self.program.base)
    }

    fn reckon(&self, odometry: &mut Odometry, circuit: &Circuit, layout: &RobotLayout) {
        let dt = 1.0 / TIMESTEP_HZ as f32;
        odometry.update(circuit, &self.program.base, layout.imu, dt);
    }
}

/// Where the robot believes it is: wheel encoders for distance, the gyro for heading. Starts at
/// the true pose and drifts from there.
#[derive(Clone, Copy, Debug, Default)]
pub struct Odometry {
    pub position: Vec2,
    pub heading: f32,
    /// Of its wheels, the first two or all three.
    pub counts: [i64; 3],
}

impl Odometry {
    pub fn starting_at(heading: f32) -> Self {
        Self {
            heading,
            ..default()
        }
    }

    /// Positive turns left.
    pub fn turn(&mut self, by: f32) {
        self.heading = wrap(self.heading + by);
    }

    pub fn update(&mut self, circuit: &Circuit, base: &WheelBase, imu: Option<usize>, dt: f32) {
        let state = &circuit.state;
        let counts = base
            .encoders
            .map(|e| state.encoder_counts.get(&e).copied().unwrap_or(0));
        let turned =
            |side: usize| (counts[side] - self.counts[side]) as f32 / base.counts_per_rad[side];
        let distance = (turned(0) + turned(1)) / 2.0 * base.wheel_radius_m;
        self.counts[..2].copy_from_slice(&counts);
        if let Some(imu) = imu.filter(|&i| state.powered[i])
            && let Some(reading) = state.imus.get(&imu)
        {
            self.heading = wrap(self.heading + reading.gyro_rad_s.y * dt);
        }
        self.position += forward(self.heading) * distance;
    }
}

/// Heading 0 looks along −Z; positive turns left. Positions are (x, z).
pub fn forward(heading: f32) -> Vec2 {
    Vec2::new(-heading.sin(), -heading.cos())
}

/// `angle` in radians, from -π to π.
pub(crate) fn wrap(angle: f32) -> f32 {
    (angle + PI).rem_euclid(TAU) - PI
}
