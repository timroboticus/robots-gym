//! A lane of stations to run, jump and balance over: sprint, hurdles, tilted slabs, boxes, gaps, ramps and a beam.

use std::f32::consts::PI;

use bevy::prelude::*;
use engine::prelude::*;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// In the order of a whole course. `true_station` counts in it.
pub const STATIONS: [&str; 7] = [
    "sprint", "hurdles", "slabs", "boxes", "gaps", "ramps", "beam",
];
pub const LANE_M: f32 = 1.6;
/// Flat floor before the first station, between two, and from the last to the goal.
const LEAD_M: std::ops::Range<f32> = 1.0..1.4;
const BETWEEN_M: f32 = 1.0;
const GOAL_M: f32 = 1.2;
/// From either end of the lane to the walls of the arena, at least.
const MARGIN_M: f32 = 0.5;
/// The longest that each station gets.
const LONGEST_M: [f32; 7] = [5.0, 2.64, 2.0, 3.4, 5.6, 3.0, 3.0];
const COLORS: [Color; 7] = [
    Color::srgb(0.95, 0.95, 0.95),
    Color::srgb(0.9, 0.2, 0.15),
    Color::srgb(0.55, 0.6, 0.65),
    Color::srgb(0.2, 0.45, 0.85),
    Color::srgb(0.2, 0.65, 0.3),
    Color::srgb(0.95, 0.6, 0.1),
    Color::srgb(0.6, 0.3, 0.75),
];

/// A box, placed in the world.
#[derive(Clone)]
pub struct Piece {
    pub pose: Transform,
    pub size: Vec3,
    /// Index into [`STATIONS`].
    pub station: usize,
    /// Only painted on the floor.
    pub paint: bool,
}

#[derive(Clone)]
pub struct Ninja {
    pub pieces: Vec<Piece>,
    pub start: Vec2,
    pub heading: f32,
    pub goal: Vec2,
    /// Index into [`STATIONS`], and where it begins and ends along the lane, from the start.
    pub stations: Vec<(usize, f32, f32)>,
    /// From the start to the goal.
    pub length_m: f32,
}

/// Places boxes by the middle of their top, in the frame of the lane: x to the right, z back.
struct Builder<'a> {
    rng: &'a mut ChaCha8Rng,
    level: f32,
    pieces: Vec<Piece>,
    station: usize,
    /// Where the station begins.
    from: f32,
}

impl Builder<'_> {
    fn lerp(&self, easy: f32, hard: f32) -> f32 {
        easy + (hard - easy) * self.level
    }

    /// Always one draw, so that a seed keeps its course at every level.
    fn uniform(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * self.rng.random::<f32>()
    }

    fn tilted(&mut self, along: f32, aside: f32, top: f32, size: Vec3, turn: Quat) {
        let top = Vec3::new(aside, top, -(self.from + along));
        self.pieces.push(Piece {
            pose: Transform::from_translation(top - turn * Vec3::Y * size.y / 2.0)
                .with_rotation(turn),
            size,
            station: self.station,
            paint: false,
        });
    }

    /// Standing on the floor, across the lane unless `wide` says otherwise, from `along` on.
    fn level(&mut self, along: f32, long: f32, high: f32, wide: f32) {
        let size = Vec3::new(wide, high, long);
        self.tilted(along + long / 2.0, 0.0, high, size, Quat::IDENTITY);
    }

    fn line(&mut self, along: f32) {
        self.level(along - 0.04, 0.08, 0.002, LANE_M);
        self.pieces.last_mut().expect("just added").paint = true;
    }

    /// Adds the station and returns its length.
    fn build(&mut self, station: usize) -> f32 {
        self.station = station;
        match STATIONS[station] {
            "sprint" => {
                self.line(0.04);
                self.line(4.96);
                5.0
            }
            "hurdles" => {
                let high = self.lerp(0.02, 0.12);
                let mut along = 0.0;
                for bar in 0..3 {
                    if bar > 0 {
                        along += self.uniform(0.9, 1.3);
                    }
                    self.level(along, 0.04, high, LANE_M);
                }
                along + 0.04
            }
            "slabs" => {
                let (wide, deep) = (LANE_M / 3.0, 0.4);
                let (rise, tilt) = (self.lerp(0.0, 0.06), self.lerp(0.0, 8.0f32.to_radians()));
                for row in 0..5 {
                    for column in 0..3 {
                        let top = 0.02 + self.uniform(0.0, rise);
                        let turn = Quat::from_rotation_x(self.uniform(-tilt, tilt))
                            * Quat::from_rotation_z(self.uniform(-tilt, tilt));
                        let along = (row as f32 + 0.5) * deep;
                        let aside = (column as f32 - 1.0) * wide;
                        self.tilted(along, aside, top, Vec3::new(wide, 0.1, deep), turn);
                    }
                }
                5.0 * deep
            }
            "boxes" => {
                let high = self.lerp(0.04, 0.16);
                let first = self.uniform(0.8, 1.2);
                let second = self.uniform(0.8, 1.2);
                self.level(0.0, first, high, LANE_M);
                self.level(first + 1.0, second, high, LANE_M);
                first + 1.0 + second
            }
            "gaps" => {
                let gap = self.lerp(0.05, 0.30);
                self.level(0.0, 0.35, 0.1, LANE_M);
                let mut along = 0.35;
                for platform in 0..4 {
                    if platform > 0 {
                        along += gap;
                    }
                    let long = self.uniform(0.7, 1.0);
                    self.level(along, long, 0.2, LANE_M);
                    along += long;
                }
                self.level(along, 0.35, 0.1, LANE_M);
                along + 0.35
            }
            "ramps" => {
                let slope = self.lerp(3.0f32.to_radians(), 15.0f32.to_radians());
                let (long, flat, thick) = (1.2, 0.6, 0.1);
                let (run, rise) = (long * slope.cos(), long * slope.sin());
                let size = Vec3::new(LANE_M, thick, long);
                self.tilted(
                    run / 2.0,
                    0.0,
                    rise / 2.0,
                    size,
                    Quat::from_rotation_x(slope),
                );
                self.level(run, flat, rise, LANE_M);
                let down = Quat::from_rotation_x(-slope);
                self.tilted(run + flat + run / 2.0, 0.0, rise / 2.0, size, down);
                // Only for the eye: columns under the slopes, which would look hollow from the side.
                const COLUMNS: usize = 16;
                for column in 1..COLUMNS {
                    let (long, high) =
                        (run / COLUMNS as f32, rise * column as f32 / COLUMNS as f32);
                    let up = column as f32 * long;
                    for along in [up, 2.0 * run + flat - up - long] {
                        self.level(along, long, high, LANE_M - 0.004);
                        self.pieces.last_mut().expect("just added").paint = true;
                    }
                }
                2.0 * run + flat
            }
            "beam" => {
                let wide = self.lerp(0.50, 0.22);
                self.level(0.0, 0.5, 0.1, LANE_M);
                self.level(0.5, 2.0, 0.1, wide);
                self.level(2.5, 0.5, 0.1, LANE_M);
                3.0
            }
            _ => unreachable!("one arm for each of STATIONS"),
        }
    }
}

/// Indices into [`STATIONS`] for the names in `WorldConfig.ninja_stations`.
pub fn stations(names: Option<&[String]>) -> Result<Vec<usize>, String> {
    let Some(names) = names else {
        return Ok((0..STATIONS.len()).collect());
    };
    if names.is_empty() {
        return Err("`ninja_stations` needs at least one station".into());
    }
    let index = |name: &String| {
        let at = STATIONS.iter().position(|s| s == name);
        at.ok_or_else(|| format!("unknown station `{name}`; there is {}", STATIONS.join(", ")))
    };
    names.iter().map(index).collect()
}

/// Side of the smallest arena that holds any lane of these stations, however it is turned.
pub fn arena_m(stations: &[usize]) -> f32 {
    let longest: f32 = stations.iter().map(|s| LONGEST_M[*s]).sum();
    let between = BETWEEN_M * (stations.len() - 1) as f32;
    let lane = LEAD_M.end + longest + between + GOAL_M + 2.0 * MARGIN_M;
    lane.hypot(LANE_M) + 0.1
}

impl Ninja {
    /// A course for a seed: `level` is how hard it is, 0 to 1, and `stations` which of [`STATIONS`], or all.
    /// Also the side of an arena that holds it.
    pub fn course(seed: u64, level: f32, names: Option<&[String]>) -> Result<(Self, f32), String> {
        let stations = stations(names)?;
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let course = Self::generate(&stations, level, &mut rng);
        Ok((course, arena_m(&stations)))
    }

    /// Where a robot starts, facing along the lane.
    pub fn start_pose(&self) -> Transform {
        Transform::from_xyz(self.start.x, 0.0, self.start.y)
            .with_rotation(Quat::from_rotation_y(self.heading))
    }

    /// The lane goes through the middle of the arena, any way round.
    pub fn generate(stations: &[usize], level: f32, rng: &mut ChaCha8Rng) -> Self {
        let mut builder = Builder {
            rng,
            level: level.clamp(0.0, 1.0),
            pieces: Vec::new(),
            station: 0,
            from: 0.0,
        };
        let mut along = builder.uniform(LEAD_M.start, LEAD_M.end);
        let mut spans = Vec::new();
        for (i, station) in stations.iter().enumerate() {
            if i > 0 {
                along += BETWEEN_M;
            }
            builder.from = along;
            along += builder.build(*station);
            spans.push((*station, builder.from, along));
        }
        let length_m = along + GOAL_M;
        let heading = builder.uniform(-PI, PI);
        let turn = Quat::from_rotation_y(heading);
        let ahead = (turn * Vec3::NEG_Z).xz();
        let start = -ahead * length_m / 2.0;
        let lane = Transform::from_xyz(start.x, 0.0, start.y).with_rotation(turn);
        let mut pieces = builder.pieces;
        for piece in &mut pieces {
            piece.pose = lane * piece.pose;
        }
        Self {
            pieces,
            start,
            heading,
            goal: start + ahead * length_m,
            stations: spans,
            length_m,
        }
    }

    /// How far a place is along the lane from the start, and to the right of its middle.
    pub fn along_aside(&self, at: Vec2) -> (f32, f32) {
        let turn = Quat::from_rotation_y(self.heading);
        let off = at - self.start;
        (
            off.dot((turn * Vec3::NEG_Z).xz()),
            off.dot((turn * Vec3::X).xz()),
        )
    }

    /// The station at hand: each also has half of the flat floor before and after it.
    pub fn station_at(&self, along: f32) -> (usize, f32, f32) {
        let passed = |s: &&(usize, f32, f32)| along >= s.2 + BETWEEN_M / 2.0;
        let at = self.stations.iter().take_while(passed).count();
        self.stations[at.min(self.stations.len() - 1)]
    }

    /// Height of the highest top below a place, or of the floor.
    pub fn height_at(&self, at: Vec2) -> f32 {
        let from = Vec3::new(at.x, 10.0, at.y);
        let tops = self.pieces.iter().filter(|p| !p.paint);
        tops.filter_map(|piece| {
            // The ray straight down, in the frame of the box.
            let back = piece.pose.rotation.inverse();
            let (origin, down) = (back * (from - piece.pose.translation), back * Vec3::NEG_Y);
            let (mut enter, mut leave) = (f32::NEG_INFINITY, f32::INFINITY);
            for axis in 0..3 {
                let half = piece.size[axis] / 2.0;
                if down[axis].abs() < 1e-6 {
                    if origin[axis].abs() > half {
                        return None;
                    }
                    continue;
                }
                let (a, b) = (
                    (-half - origin[axis]) / down[axis],
                    (half - origin[axis]) / down[axis],
                );
                enter = enter.max(a.min(b));
                leave = leave.min(a.max(b));
            }
            (enter <= leave).then_some(from.y - enter)
        })
        .fold(0.0, f32::max)
    }

    pub fn spawn(&self, commands: &mut Commands, material: &MaterialSpec) {
        for piece in &self.pieces {
            let (shape, color) = (Shape::Box(piece.size), COLORS[piece.station]);
            if piece.paint {
                let paint = ShapeVisual::new(shape, color);
                commands.spawn((crate::episode::Goal, paint, piece.pose));
                continue;
            }
            let name = STATIONS[piece.station];
            let geom = GeomDef::new(name, shape, 0.0, material.clone()).colored(color);
            // Like the floor: stepping on them is no collision.
            commands.spawn((Floor, Name::new(name), StaticGeom(geom), piece.pose));
        }
        let post = Shape::Box(Vec3::new(0.06, 1.0, 0.06));
        let aside = Quat::from_rotation_y(self.heading) * Vec3::X * (LANE_M / 2.0 + 0.1);
        for side in [-1.0, 1.0] {
            let at = Vec3::new(self.goal.x, 0.5, self.goal.y) + side * aside;
            commands.spawn((
                crate::episode::Goal,
                ShapeVisual::new(post.clone(), Color::srgb(0.95, 0.8, 0.1)),
                Transform::from_translation(at),
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_course_builds_and_fits() {
        let all: Vec<usize> = (0..STATIONS.len()).collect();
        let half = arena_m(&all) / 2.0;
        for seed in 0..200 {
            let level = seed as f32 / 199.0;
            let rng = &mut ChaCha8Rng::seed_from_u64(seed);
            let course = Ninja::generate(&all, level, rng);
            assert_eq!(course.stations.len(), STATIONS.len());
            for (station, from, to) in &course.stations {
                assert!(to - from <= LONGEST_M[*station] + 1e-3, "{station}");
            }
            for piece in &course.pieces {
                let reach = piece.pose.translation.xz().abs().max_element() + LANE_M / 2.0;
                assert!(reach < half, "seed {seed}");
                let (along, aside) = course.along_aside(piece.pose.translation.xz());
                assert!(along > 0.9 && along < course.length_m - 1.1 && aside.abs() < 0.6);
            }
            assert_eq!(course.height_at(course.start), 0.0);
            assert_eq!(course.height_at(course.goal), 0.0);
            let same = Ninja::generate(&all, level, &mut ChaCha8Rng::seed_from_u64(seed));
            assert_eq!(same.goal, course.goal);
        }
    }

    #[test]
    fn tops_are_where_the_stations_say() {
        let course = |name: &str, level| {
            let station = STATIONS.iter().position(|s| *s == name).unwrap();
            Ninja::generate(&[station], level, &mut ChaCha8Rng::seed_from_u64(3))
        };
        let top = |course: &Ninja, along: f32, aside: f32| {
            let turn = Quat::from_rotation_y(course.heading);
            let at = course.start + (turn * Vec3::new(aside, 0.0, -along)).xz();
            course.height_at(at)
        };
        let near = |a: f32, b: f32| assert!((a - b).abs() < 1e-3, "{a} {b}");
        let beam = course("beam", 1.0);
        let from = beam.stations[0].1;
        near(top(&beam, from + 0.25, 0.7), 0.1);
        near(top(&beam, from + 1.5, 0.0), 0.1);
        near(top(&beam, from + 1.5, 0.2), 0.0);
        let ramps = course("ramps", 1.0);
        let (_, from, to) = ramps.stations[0];
        let rise = 1.2 * 15.0f32.to_radians().sin();
        near(top(&ramps, (from + to) / 2.0, 0.0), rise);
        let run = 1.2 * 15.0f32.to_radians().cos();
        near(top(&ramps, from + run / 2.0, 0.3), rise / 2.0);
        near(top(&ramps, to - run / 4.0, -0.3), rise / 4.0);
        let gaps = course("gaps", 1.0);
        let from = gaps.stations[0].1;
        near(top(&gaps, from + 0.2, 0.0), 0.1);
        near(top(&gaps, from + 0.5, 0.0), 0.2);
        assert_eq!(gaps.station_at(from).0, 4);
    }
}
