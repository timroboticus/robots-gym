//! A room to clean, for the humanoid with hands: tables with things on them, places where they belong (a shelf,
//! a toy box, a bin), a cupboard with a door and a chest of drawers on real joints, a bench with a cordless stick
//! vacuum and a microfibre cloth, and dirt on the floor and the tables. What is where goes to Python as
//! `signals["true_room"]`, for scripted rules and judging only.

use bevy::prelude::*;
use engine::prelude::*;
use std::collections::HashMap;
use std::f32::consts::{FRAC_PI_2, PI};

use objects::{Listed, Motion, Objects, Rect, RoomLayout};
#[cfg(feature = "python")]
use pyo3::prelude::*;
#[cfg(feature = "python")]
use pyo3::types::{PyBytes, PyDict, PyList};
use rand::Rng;
use rand::seq::IndexedRandom;
use rand_chacha::ChaCha8Rng;

use crate::episode::Episode;

/// Free floor in front of furniture, for the robot to stand.
const FRONT_M: f32 = 0.65;
const BOARD_M: f32 = 0.018;
/// Things that the grippers can hold, where they belong, and their class.
const THINGS: [(&str, &str); 6] = [
    ("mug_ace", "shelf"),
    ("mug_bead", "shelf"),
    ("clock_alarm", "shelf"),
    ("scissors", "shelf"),
    ("apple", "bin"),
    ("baseball", "toy box"),
];
/// Wider than this between the jaws, it can't be held.
const WIDEST_M: f32 = 0.097;

/// A cordless stick vacuum: Dyson Micro 1.5kg (dyson.ie product page: 1.5 kg, 50 air watts, up to 20 min, 0.2 l
/// bin, 1103 mm high with its wand). Masses of its pieces, the airflow and the battery are estimates: about
/// 10 l/s at 5 kPa makes 50 W of suction, and a 6-cell 18650 pack of 2.5 Ah holds 54 Wh.
pub mod vacuum {
    pub const WAND_M: f32 = 0.6;
    pub const WAND_RADIUS_M: f32 = 0.016;
    pub const WAND_KG: f32 = 0.2;
    /// Motor, cyclone, bin and battery, as one box below the grip.
    pub const UNIT_M: [f32; 3] = [0.07, 0.24, 0.09];
    pub const UNIT_KG: f32 = 0.8;
    pub const GRIP_M: f32 = 0.1;
    pub const GRIP_KG: f32 = 0.12;
    pub const HEAD_M: [f32; 3] = [0.18, 0.045, 0.09];
    pub const HEAD_KG: f32 = 0.38;
    /// Nozzle under the head, between the glides.
    pub const NOZZLE_M: [f32; 2] = [0.16, 0.03];
    pub const AIRFLOW_M3_S: f32 = 0.010;
    pub const POWER_W: f32 = 120.0;
    pub const BATTERY_WH: f32 = 54.0;
    /// Felt glides under the head on a hard floor (estimate).
    pub const GLIDE_FRICTION: f32 = 0.25;
    /// Along the stick, from the neck: where the middle of the grip is, and where a hand should hold it, just above
    /// the unit, which then rests on the jaws.
    pub fn grip_middle_m() -> f32 {
        WAND_M + 0.01 + UNIT_M[1] + GRIP_M / 2.0
    }
    pub fn hold_m() -> f32 {
        WAND_M + 0.01 + UNIT_M[1] + 0.022
    }
}

/// A microfibre cloth of 40 x 30 cm (300 g/m², 36 g), folded twice each way into a pad of 10 x 7.5 cm, 16 layers
/// thick, clipped under a printed ABS holder: a 3 mm plate with a rib on top, 6 cm long along the pad, 4 cm high and
/// 2.5 cm thick, for a jaw to close across (hollow, 20 g with the plate). It holds what it wipes up until it is full:
/// 5 g of dry dust (estimate).
pub mod cloth {
    pub const PAD_M: [f32; 3] = [0.10, 0.025, 0.075];
    pub const KG: f32 = 0.036;
    pub const RIB_M: [f32; 3] = [0.06, 0.04, 0.025];
    pub const HOLDER_KG: f32 = 0.02;
    pub const CAPACITY_KG: f32 = 0.005;
    pub const FRICTION: f32 = 0.5;
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Build {
    Table,
    Shelf,
    Container,
    Cupboard {
        hinge_right: bool,
        open_rad: f32,
    },
    Chest {
        open_m: [f32; 2],
    },
    Bench,
    /// Furniture of a room made from a recipe, spawned by the objects module.
    Recipe,
}

/// A piece of furniture of ours. Its front faces its local +Z, and its origin is on the floor in its middle.
#[derive(Clone, Debug)]
pub struct Fixture {
    pub id: String,
    pub cls: String,
    pub at: Vec2,
    pub yaw: f32,
    /// Width (local X), height, depth (local Z).
    pub size: Vec3,
    /// Height of the surface that things stand on, or of a container's rim.
    pub top_m: f32,
    build: Build,
    /// Its body tree, if it has joints.
    pub tree: Option<Entity>,
}

impl Fixture {
    fn pose(&self) -> Transform {
        Transform::from_xyz(self.at.x, 0.0, self.at.y)
            .with_rotation(Quat::from_rotation_y(self.yaw))
    }

    /// Half its footprint along x and z of the room, turned by a multiple of a quarter.
    fn half(&self) -> Vec2 {
        let quarter = (self.yaw / FRAC_PI_2).round() as i32;
        if quarter % 2 == 0 {
            self.size.xz() / 2.0
        } else {
            Vec2::new(self.size.z, self.size.x) / 2.0
        }
    }

    fn front(&self) -> Vec2 {
        Vec2::new(self.yaw.sin(), self.yaw.cos())
    }

    pub fn container(&self) -> bool {
        self.build == Build::Container
    }
}

/// A door or a drawer.
#[derive(Clone, Debug)]
pub struct Moving {
    pub id: String,
    pub cls: String,
    /// The fixture it belongs to.
    pub on: String,
    pub tree: Entity,
    pub body: String,
    pub slides: bool,
    /// Middle of the handle's bar, in the body's frame, and the bar's direction.
    pub handle: Vec3,
    pub bar: Vec3,
    /// Open from here on (rad or m), and as far as it goes.
    pub open_from: f32,
    pub most: f32,
    /// To open it at the handle, latches and seals included.
    pub force_n: f32,
}

#[derive(Clone, Debug)]
pub struct Placed {
    pub id: String,
    pub cls: String,
    pub belongs: String,
    pub entity: Entity,
    /// Width, height, depth of the object, and where its lowest point is below its origin.
    pub size: Vec3,
    pub low_m: f32,
    pub mass_kg: f32,
    pub home: Option<Spot>,
}

/// Where a thing belongs: a surface or a container's opening, in the room.
#[derive(Clone, Debug)]
pub struct Spot {
    /// The fixture it is on.
    pub on: Option<String>,
    pub at: Vec3,
    pub half: Vec2,
    pub yaw: f32,
    pub container: bool,
    pub reachable: bool,
}

/// Which cells of the floor are clear of furniture, row by row along x.
#[derive(Clone, Debug, Default)]
pub struct FreeFloor {
    pub cell_m: f32,
    pub low: Vec2,
    pub n: UVec2,
    pub free: Vec<u8>,
}

impl FreeFloor {
    fn of(half: Vec2, free: impl Fn(Vec2) -> bool) -> Self {
        let cell_m = 0.05;
        let n = (half * 2.0 / cell_m).ceil().as_uvec2();
        let low = -half;
        let mut cells = Vec::with_capacity((n.x * n.y) as usize);
        for j in 0..n.y {
            for i in 0..n.x {
                let p = low + (Vec2::new(i as f32, j as f32) + 0.5) * cell_m;
                cells.push(free(p) as u8);
            }
        }
        Self {
            cell_m,
            low,
            n,
            free: cells,
        }
    }
}

/// Everything of a room to clean.
#[derive(Clone, Debug)]
pub struct Chores {
    pub fixtures: Vec<Fixture>,
    pub moving: Vec<Moving>,
    pub things: Vec<Placed>,
    pub vacuum: Entity,
    pub cloth: Entity,
    pub floor: FreeFloor,
}

/// Before anything is spawned.
#[derive(Clone, Debug)]
pub struct Plan {
    fixtures: Vec<Fixture>,
    /// Object, fixture it stands on, its place on that fixture's top (local x, z) and turn.
    things: Vec<(usize, usize, Vec2, f32)>,
    pub start: Vec2,
    pub heading: f32,
}

fn rect_free(at: Vec2, half: Vec2, taken: &[(Vec2, Vec2)], room: &RoomLayout) -> bool {
    let edge = room.size_m / 2.0 - 0.01;
    if (at.abs() + half).max_element() > edge {
        return false;
    }
    if taken
        .iter()
        .any(|(c, h)| (at - *c).abs().cmplt(half + *h).all())
    {
        return false;
    }
    let steps = (half * 2.0 / 0.05).ceil().as_ivec2() + 1;
    (0..steps.x).all(|i| {
        (0..steps.y).all(|j| {
            let p = at - half
                + Vec2::new(i as f32, j as f32)
                    * (half * 2.0 / (steps - 1).max(IVec2::ONE).as_vec2());
            room.is_free(p, 0.0)
        })
    })
}

impl Plan {
    /// Our furniture in free places of a furnished room, with free floor in front of each, and things on the tables.
    /// `None` if it doesn't fit.
    pub fn draw(room: &RoomLayout, objects: &Objects, rng: &mut ChaCha8Rng) -> Option<Self> {
        let half_room = room.size_m / 2.0;
        let mut fixtures: Vec<Fixture> = Vec::new();
        let mut bodies: Vec<(Vec2, Vec2)> = Vec::new();
        let mut fronts: Vec<(Vec2, Vec2)> = Vec::new();
        let mut kinds: Vec<(&str, Build, Vec3, f32, bool)> = Vec::new();
        let table = |rng: &mut ChaCha8Rng| -> (&'static str, Vec3) {
            match rng.random_range(0..3) {
                0 => (
                    "coffee table",
                    Vec3::new(
                        rng.random_range(0.8..1.1),
                        rng.random_range(0.4..0.47),
                        rng.random_range(0.5..0.6),
                    ),
                ),
                1 => (
                    "side table",
                    Vec3::new(
                        rng.random_range(0.5..0.6),
                        rng.random_range(0.5..0.62),
                        rng.random_range(0.45..0.55),
                    ),
                ),
                _ => (
                    "dining table",
                    Vec3::new(
                        rng.random_range(0.9..1.2),
                        rng.random_range(0.72..0.76),
                        rng.random_range(0.7..0.8),
                    ),
                ),
            }
        };
        let (cls, size) = table(rng);
        kinds.push((cls, Build::Table, size, size.y, false));
        if rng.random_bool(0.5) {
            let (cls, size) = table(rng);
            kinds.push((cls, Build::Table, size, size.y, false));
        }
        // The bench for the tools before the rest, which may be left out where there is no space.
        kinds.push((
            "bench",
            Build::Bench,
            Vec3::new(1.1, 0.38, 0.35),
            0.38,
            true,
        ));
        let h = rng.random_range(0.55..0.75);
        kinds.push((
            "shelf",
            Build::Shelf,
            Vec3::new(rng.random_range(0.6..0.8), h, 0.3),
            h,
            true,
        ));
        let h = rng.random_range(0.3..0.4);
        kinds.push((
            "toy box",
            Build::Container,
            Vec3::new(0.45, h, 0.35),
            h,
            true,
        ));
        let h = rng.random_range(0.28..0.35);
        kinds.push(("bin", Build::Container, Vec3::new(0.28, h, 0.28), h, true));
        let open = if rng.random_bool(0.4) {
            rng.random_range(0.5..1.6)
        } else {
            0.0
        };
        let h = rng.random_range(0.75..0.9);
        let cupboard = Build::Cupboard {
            hinge_right: rng.random_bool(0.5),
            open_rad: open,
        };
        kinds.push((
            "cupboard",
            cupboard,
            Vec3::new(rng.random_range(0.42..0.5), h, 0.38),
            h,
            true,
        ));
        let mut open_m = [0.0; 2];
        for o in &mut open_m {
            if rng.random_bool(0.35) {
                *o = rng.random_range(0.1..0.25);
            }
        }
        let h = rng.random_range(0.55..0.75);
        kinds.push((
            "dresser",
            Build::Chest { open_m },
            Vec3::new(0.6, h, 0.4),
            h,
            true,
        ));

        for (n, (cls, build, size, top_m, against_wall)) in kinds.into_iter().enumerate() {
            let mut placed = None;
            // A table that has no space all around it goes against a wall, reached from its front.
            for tries in 0..120 {
                let against_wall = against_wall || tries >= 60;
                if tries >= 60 && build != Build::Table {
                    break;
                }
                let (at, yaw) = if against_wall {
                    let yaw = rng.random_range(0..4) as f32 * FRAC_PI_2;
                    let inward = Vec2::new(yaw.sin(), yaw.cos());
                    let along = Vec2::new(inward.y, -inward.x);
                    let gap = 0.02;
                    let at = inward * (size.z / 2.0 + gap - half_room)
                        + along * rng.random_range(-half_room..half_room);
                    (at, yaw)
                } else {
                    let reach = half_room - 1.0;
                    let at = Vec2::new(
                        rng.random_range(-reach..reach),
                        rng.random_range(-reach..reach),
                    );
                    (at, rng.random_range(0..4) as f32 * FRAC_PI_2)
                };
                let piece = Fixture {
                    id: format!("{}{n}", cls.replace(' ', "_")),
                    cls: cls.into(),
                    at,
                    yaw,
                    size,
                    top_m,
                    build,
                    tree: None,
                };
                let half = piece.half();
                // A table can be reached all around, other furniture from its front.
                let front_half = if against_wall {
                    (piece.front().perp().abs() * size.x / 2.0)
                        + piece.front().abs() * FRONT_M / 2.0
                } else {
                    half + FRONT_M
                };
                let front_at = if against_wall {
                    at + piece.front() * (size.z / 2.0 + FRONT_M / 2.0)
                } else {
                    at
                };
                let clear = rect_free(at, half, &bodies, room)
                    && rect_free(front_at, front_half, &bodies, room)
                    && !fronts
                        .iter()
                        .any(|(c, h)| (at - *c).abs().cmplt(half + *h).all());
                if clear {
                    placed = Some((piece, (front_at, front_half)));
                    break;
                }
            }
            // Only the first table and the bench for the tools must be there; a room without space for
            // the rest has less to tidy.
            let needed = n == 0 || build == Build::Bench;
            let Some((piece, front)) = placed else {
                if needed {
                    return None;
                }
                continue;
            };
            bodies.push((piece.at, piece.half()));
            fronts.push(front);
            fixtures.push(piece);
        }

        let things = place_things(&fixtures, objects, rng);
        let start = find_start(room, &bodies, rng)?;
        Some(Self {
            fixtures,
            things,
            start,
            heading: rng.random_range(-PI..PI),
        })
    }
}

fn place_things(
    fixtures: &[Fixture],
    objects: &Objects,
    rng: &mut ChaCha8Rng,
) -> Vec<(usize, usize, Vec2, f32)> {
    let mut out: Vec<(usize, usize, Vec2, f32)> = Vec::new();
    let usable: Vec<(usize, &str)> = THINGS
        .iter()
        .filter_map(|(id, home)| {
            let i = objects.all.iter().position(|o| o.spec.id == *id)?;
            let size = objects.all[i].size();
            (size.x.min(size.z) <= WIDEST_M && size.y < 0.25).then_some((i, *home))
        })
        .collect();
    let tables: Vec<usize> = (0..fixtures.len())
        .filter(|&i| fixtures[i].build == Build::Table)
        .collect();
    if usable.is_empty() || tables.is_empty() {
        return out;
    }
    let count = rng.random_range(3..=5);
    for _ in 0..count {
        let &(object, home) = usable.choose(rng).expect("not empty");
        let at_home = rng.random_bool(0.25);
        let on = if at_home {
            match fixtures.iter().position(|f| f.cls == home) {
                Some(i) => i,
                None => continue,
            }
        } else {
            *tables.choose(rng).expect("not empty")
        };
        let piece = &fixtures[on];
        let inner = piece.size.xz() / 2.0 - if piece.container() { 0.08 } else { 0.07 };
        for _ in 0..30 {
            let mut local = Vec2::new(
                rng.random_range(-inner.x..inner.x),
                rng.random_range(-inner.y..inner.y),
            );
            // Most within reach of an edge.
            if piece.build == Build::Table && rng.random_bool(0.8) {
                let edge = rng.random_range(0..4);
                let from_edge = rng.random_range(0.08..0.2);
                match edge {
                    0 => local.x = piece.size.x / 2.0 - from_edge,
                    1 => local.x = -piece.size.x / 2.0 + from_edge,
                    2 => local.y = piece.size.z / 2.0 - from_edge,
                    _ => local.y = -piece.size.z / 2.0 + from_edge,
                }
            } else if piece.build != Build::Table {
                // On the front half of a shelf.
                local.y = local.y.abs().min(inner.y);
            }
            if local.abs().cmple(inner).all()
                && out.iter().all(|t| t.1 != on || t.2.distance(local) > 0.14)
            {
                out.push((object, on, local, rng.random_range(-PI..PI)));
                break;
            }
        }
    }
    out
}

fn find_start(room: &RoomLayout, bodies: &[(Vec2, Vec2)], rng: &mut ChaCha8Rng) -> Option<Vec2> {
    let half = room.size_m / 2.0 - 0.4;
    for _ in 0..300 {
        let p = Vec2::new(rng.random_range(-half..half), rng.random_range(-half..half));
        let clear = bodies
            .iter()
            .all(|(c, h)| ((p - *c).abs() - *h).max(Vec2::ZERO).length() > 0.4);
        if clear && room.is_free(p, 0.35) {
            return Some(p);
        }
    }
    None
}

fn wood() -> MaterialSpec {
    parts::catalog().materials["plywood"].clone()
}

fn board(name: &str, size: Vec3, at: Vec3, color: Color) -> GeomDef {
    GeomDef::solid(name, Shape::Box(size), wood())
        .at(Transform::from_translation(at))
        .colored(color)
}

fn bar(name: &str, at: Vec3, along: Vec3, length: f32) -> GeomDef {
    let turn = Quat::from_rotation_arc(Vec3::Y, along);
    let shape = Shape::Cylinder {
        radius: 0.006,
        length,
    };
    GeomDef::solid(name, shape, parts::catalog().materials["steel"].clone())
        .at(Transform::from_translation(at).with_rotation(turn))
        .colored(Color::srgb(0.75, 0.75, 0.78))
}

/// A D-shaped handle on a face that looks along `out`: a bar along `along`, 3 cm off the face.
fn handle(geoms: &mut Vec<GeomDef>, name: &str, face: Vec3, out: Vec3, along: Vec3) -> Vec3 {
    let length = 0.12;
    let middle = face + out * 0.03;
    geoms.push(bar(&format!("{name} bar"), middle, along, length));
    for end in [-1.0, 1.0] {
        let post = face + out * 0.015 + along * end * (length / 2.0 - 0.006);
        geoms.push(bar(&format!("{name} post{end}"), post, out, 0.03));
    }
    middle
}

const LIGHT: Color = Color::srgb(0.82, 0.74, 0.6);
const DARK: Color = Color::srgb(0.45, 0.32, 0.22);
const WHITE: Color = Color::srgb(0.9, 0.9, 0.88);

/// Static boxes in the fixture's frame.
fn carcass(size: Vec3, open_front: bool) -> Vec<(Vec3, Vec3)> {
    let (w, h, d, t) = (size.x, size.y, size.z, BOARD_M);
    let mut boxes = vec![
        (
            Vec3::new(t, h, d),
            Vec3::new(-w / 2.0 + t / 2.0, h / 2.0, 0.0),
        ),
        (
            Vec3::new(t, h, d),
            Vec3::new(w / 2.0 - t / 2.0, h / 2.0, 0.0),
        ),
        (Vec3::new(w, t, d), Vec3::new(0.0, h - t / 2.0, 0.0)),
        (Vec3::new(w - 2.0 * t, t, d), Vec3::new(0.0, 0.06, 0.0)),
        (
            Vec3::new(w - 2.0 * t, h - t, t),
            Vec3::new(0.0, (h - t) / 2.0, -d / 2.0 + t / 2.0),
        ),
    ];
    if !open_front {
        boxes.push((
            Vec3::new(w - 2.0 * t, 0.05, t),
            Vec3::new(0.0, 0.025, d / 2.0 - t / 2.0),
        ));
    }
    boxes
}

impl Plan {
    /// Spawns our furniture, tools and things.
    pub fn spawn(&self, commands: &mut Commands, objects: &Objects) -> Chores {
        let mut fixtures = self.fixtures.clone();
        let mut moving = Vec::new();
        let mut vacuum = None;
        let mut cloth = None;
        for piece in &mut fixtures {
            let pose = piece.pose();
            let (w, h, d, t) = (piece.size.x, piece.size.y, piece.size.z, BOARD_M);
            let mut statics: Vec<GeomDef> = Vec::new();
            match piece.build {
                Build::Recipe => {}
                Build::Table | Build::Bench => {
                    let top = if piece.build == Build::Bench {
                        0.03
                    } else {
                        0.025
                    };
                    let color = if piece.build == Build::Bench {
                        DARK
                    } else {
                        LIGHT
                    };
                    statics.push(board(
                        "top",
                        Vec3::new(w, top, d),
                        Vec3::new(0.0, h - top / 2.0, 0.0),
                        color,
                    ));
                    for (x, z) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
                        let at =
                            Vec3::new(x * (w / 2.0 - 0.04), (h - top) / 2.0, z * (d / 2.0 - 0.04));
                        statics.push(board("leg", Vec3::new(0.04, h - top, 0.04), at, DARK));
                    }
                }
                Build::Shelf => {
                    for (size, at) in carcass(piece.size, true) {
                        statics.push(board("board", size, at, WHITE));
                    }
                    statics.push(board(
                        "shelf",
                        Vec3::new(w - 2.0 * t, t, d - t),
                        Vec3::new(0.0, h / 2.0, t / 2.0),
                        WHITE,
                    ));
                }
                Build::Container => {
                    let color = if piece.cls == "bin" {
                        Color::srgb(0.3, 0.3, 0.32)
                    } else {
                        Color::srgb(0.85, 0.3, 0.25)
                    };
                    statics.push(board(
                        "bottom",
                        Vec3::new(w, t, d),
                        Vec3::new(0.0, t / 2.0, 0.0),
                        color,
                    ));
                    for (size, at) in [
                        (
                            Vec3::new(t, h, d),
                            Vec3::new(-w / 2.0 + t / 2.0, h / 2.0, 0.0),
                        ),
                        (
                            Vec3::new(t, h, d),
                            Vec3::new(w / 2.0 - t / 2.0, h / 2.0, 0.0),
                        ),
                        (
                            Vec3::new(w - 2.0 * t, h, t),
                            Vec3::new(0.0, h / 2.0, -d / 2.0 + t / 2.0),
                        ),
                        (
                            Vec3::new(w - 2.0 * t, h, t),
                            Vec3::new(0.0, h / 2.0, d / 2.0 - t / 2.0),
                        ),
                    ] {
                        statics.push(board("wall", size, at, color));
                    }
                }
                Build::Cupboard {
                    hinge_right,
                    open_rad,
                } => {
                    let mut root = BodyDef::new(&piece.id, JointDef::Fixed).at(pose);
                    for (k, (size, at)) in carcass(piece.size, false).into_iter().enumerate() {
                        root.geoms
                            .push(board(&format!("board{k}"), size, at, WHITE));
                    }
                    let side = if hinge_right { 1.0 } else { -1.0 };
                    let door_w = w - 0.004;
                    let door_h = h - 0.06;
                    // On 110° hinges, MDF of 18 mm: 0.05 to 0.1 N·m of friction (physics audit, section 5).
                    let joint = JointDef::Hinge {
                        axis: Vec3::Y * side,
                        armature: 0.0,
                        damping: 0.05,
                        frictionloss: 0.08,
                        limits_rad: Some((0.0, 1.92)),
                        start_rad: open_rad,
                    };
                    let mut door = BodyDef::new("door", joint).at(Transform::from_xyz(
                        side * (w / 2.0 - 0.002),
                        0.05,
                        d / 2.0 + t / 2.0,
                    ));
                    door.geoms.push(board(
                        "door",
                        Vec3::new(door_w, door_h, t),
                        Vec3::new(-side * door_w / 2.0, door_h / 2.0, 0.0),
                        WHITE,
                    ));
                    let handle_y = (h * 0.6).clamp(0.4, 0.55) - 0.05;
                    let face = Vec3::new(-side * (door_w - 0.045), handle_y, t / 2.0);
                    let middle = handle(&mut door.geoms, "handle", face, Vec3::Z, Vec3::Y);
                    root.children.push(door);
                    let tree = commands
                        .spawn((Name::new(piece.id.clone()), BodyTree(root)))
                        .id();
                    piece.tree = Some(tree);
                    moving.push(Moving {
                        id: format!("{}_door", piece.id),
                        cls: "cupboard".into(),
                        on: piece.id.clone(),
                        tree,
                        body: "door".into(),
                        slides: false,
                        handle: middle,
                        bar: Vec3::Y,
                        open_from: 0.1,
                        most: 1.92,
                        force_n: 1.0,
                    });
                }
                Build::Chest { open_m } => {
                    let mut root = BodyDef::new(&piece.id, JointDef::Fixed).at(pose);
                    for (k, (size, at)) in carcass(piece.size, true).into_iter().enumerate() {
                        root.geoms
                            .push(board(&format!("board{k}"), size, at, LIGHT));
                    }
                    let drawer_h = (h - 0.08) / 2.0;
                    let travel = d - 0.08;
                    for (k, open) in open_m.into_iter().enumerate() {
                        let low = 0.07 + k as f32 * drawer_h;
                        // Ball-bearing runners: μ 0.06 of a drawer of 3 kg (physics audit, section 5).
                        let joint = JointDef::Slide {
                            axis: Vec3::Z,
                            damping: 3.0,
                            frictionloss: 1.8,
                            spring_n_per_m: 0.0,
                            limits_m: Some((0.0, travel)),
                            start_m: open,
                        };
                        let name = format!("drawer{k}");
                        let mut drawer =
                            BodyDef::new(&name, joint).at(Transform::from_xyz(0.0, low, 0.0));
                        let inner = Vec3::new(w - 2.0 * t - 0.03, drawer_h - 0.03, d - 0.04);
                        drawer.geoms.push(board(
                            "front",
                            Vec3::new(w - 2.0 * t - 0.004, drawer_h - 0.006, t),
                            Vec3::new(0.0, drawer_h / 2.0, d / 2.0 - t / 2.0),
                            LIGHT,
                        ));
                        drawer.geoms.push(board(
                            "bottom",
                            Vec3::new(inner.x, 0.01, inner.z),
                            Vec3::new(0.0, 0.01, 0.0),
                            LIGHT,
                        ));
                        for x in [-1.0, 1.0] {
                            drawer.geoms.push(board(
                                &format!("side{x}"),
                                Vec3::new(0.012, inner.y, inner.z),
                                Vec3::new(x * inner.x / 2.0, inner.y / 2.0, 0.0),
                                LIGHT,
                            ));
                        }
                        drawer.geoms.push(board(
                            "back",
                            Vec3::new(inner.x, inner.y, 0.012),
                            Vec3::new(0.0, inner.y / 2.0, -inner.z / 2.0),
                            LIGHT,
                        ));
                        let face = Vec3::new(0.0, drawer_h * 0.55, d / 2.0);
                        let middle = handle(&mut drawer.geoms, "handle", face, Vec3::Z, Vec3::X);
                        root.children.push(drawer);
                        moving.push(Moving {
                            id: format!("{}_drawer{k}", piece.id),
                            cls: "drawer".into(),
                            on: piece.id.clone(),
                            tree: Entity::PLACEHOLDER,
                            body: name,
                            slides: true,
                            handle: middle,
                            bar: Vec3::X,
                            open_from: 0.03,
                            most: travel,
                            force_n: 2.0,
                        });
                    }
                    let tree = commands
                        .spawn((Name::new(piece.id.clone()), BodyTree(root)))
                        .id();
                    piece.tree = Some(tree);
                    for m in moving.iter_mut().filter(|m| m.on == piece.id) {
                        m.tree = tree;
                    }
                }
            }
            for geom in statics {
                let at = pose * geom.pose;
                commands.spawn((
                    Name::new(piece.id.clone()),
                    StaticGeom(GeomDef {
                        pose: Transform::IDENTITY,
                        ..geom
                    }),
                    at,
                ));
            }
            if piece.build == Build::Bench {
                let (stick, pad) = spawn_tools(commands, piece);
                vacuum = Some(stick);
                cloth = Some(pad);
            }
        }

        let mut things = Vec::new();
        for (n, &(object, on, local, turn)) in self.things.iter().enumerate() {
            let piece = &fixtures[on];
            let spec = &objects.all[object];
            let (low, _) = spec.mesh.bounds();
            let floor = if piece.container() {
                BOARD_M
            } else {
                piece.top_m
            };
            let at =
                piece
                    .pose()
                    .transform_point(Vec3::new(local.x, floor - low.y + 0.003, local.y));
            let pose = Transform::from_translation(at).with_rotation(Quat::from_rotation_y(turn));
            let material = MaterialSpec {
                id: spec.spec.id.clone(),
                density_kg_m3: 0.0,
                friction: 0.5,
                source: "estimate".into(),
                ..default()
            };
            let geom = GeomDef::new(
                "object",
                Shape::Mesh(spec.mesh.clone()),
                spec.spec.mass_kg,
                material,
            );
            let id = format!("{}{n}", spec.spec.id);
            let mut body = BodyDef::new(&id, JointDef::Free).at(pose);
            body.geoms.push(geom);
            let entity = commands.spawn((Name::new(id.clone()), BodyTree(body))).id();
            let belongs = THINGS
                .iter()
                .find(|t| t.0 == spec.spec.id)
                .map_or("", |t| t.1);
            let home = fixtures.iter().find(|f| f.cls == belongs).map(|f| Spot {
                on: Some(f.id.clone()),
                at: Vec3::new(f.at.x, f.top_m, f.at.y),
                half: f.size.xz() / 2.0 - 0.06,
                yaw: f.yaw,
                container: f.container(),
                reachable: true,
            });
            things.push(Placed {
                id,
                cls: spec.spec.class.clone(),
                belongs: belongs.into(),
                entity,
                size: spec.size(),
                low_m: -low.y,
                mass_kg: spec.spec.mass_kg,
                home,
            });
        }
        Chores {
            fixtures,
            moving,
            things,
            vacuum: vacuum.expect("there is a bench"),
            cloth: cloth.expect("there is a bench"),
            floor: FreeFloor::default(),
        }
    }
}

const BENCH_M: Vec3 = Vec3::new(1.0, 0.38, 0.35);

/// From the robot's middle to the edge of what is before it in a rig.
pub const RIG_EDGE_M: f32 = 0.31;
/// The humanoid's trunk above the floor where it stands.
pub const RIG_TRUNK_M: f32 = 0.512;

impl Plan {
    /// A rig, where the robot is bolted: a table 0.55 m wide and 0.4 to 0.78 m high before it, narrow enough for the
    /// hands to rise beside it, with `what` (an object's id) on it 10 to 20 cm in from the edge, and the bench to its
    /// side; for `"vacuum"` and `"cloth"` the bench before it; for `"door"` a cupboard with its door open, for
    /// `"drawer"` a dresser with a drawer out. `None` if it doesn't fit.
    pub fn rig(
        room: &RoomLayout,
        objects: &Objects,
        what: &str,
        rng: &mut ChaCha8Rng,
    ) -> Result<Option<Self>, String> {
        let tools = matches!(what, "vacuum" | "cloth");
        let fronts = matches!(what, "door" | "drawer");
        let object = if tools || fronts {
            None
        } else {
            let found = objects.all.iter().position(|o| o.spec.id == what);
            Some(found.ok_or_else(|| format!("no object `{what}` for the rig"))?)
        };
        let half_room = room.size_m / 2.0 - 0.8;
        for _ in 0..200 {
            let start = Vec2::new(
                rng.random_range(-half_room..half_room),
                rng.random_range(-half_room..half_room),
            );
            let heading = rng.random_range(0..4) as f32 * FRAC_PI_2;
            let ahead = Vec2::new(-heading.sin(), -heading.cos());
            let right = Vec2::new(heading.cos(), -heading.sin());
            let piece = |cls: &str, build: Build, size: Vec3, at: Vec2| Fixture {
                id: cls.replace(' ', "_"),
                cls: cls.into(),
                at,
                yaw: heading,
                size,
                top_m: size.y,
                build,
                tree: None,
            };
            let mut fixtures = Vec::new();
            if fronts {
                // Open, with a cupboard's front 0.55 m ahead of the robot (its door's leaf sweeps 0.46 m), and the
                // front of a dresser 0.42 m, its drawer out toward the robot.
                let (cls, build, size, front) = if what == "door" {
                    let build = Build::Cupboard {
                        hinge_right: rng.random_bool(0.5),
                        open_rad: rng.random_range(0.5..1.4),
                    };
                    (
                        "cupboard",
                        build,
                        Vec3::new(0.46, rng.random_range(0.75..0.9), 0.38),
                        0.55,
                    )
                } else {
                    let mut open_m = [0.0; 2];
                    open_m[rng.random_range(0..2)] = rng.random_range(0.1..0.25);
                    (
                        "dresser",
                        Build::Chest { open_m },
                        Vec3::new(0.6, rng.random_range(0.55..0.75), 0.4),
                        0.42,
                    )
                };
                let at = start + ahead * (front + size.z / 2.0);
                fixtures.push(piece(cls, build, size, at));
                fixtures.push(piece(
                    "bench",
                    Build::Bench,
                    BENCH_M,
                    start - ahead * 0.6 + right * 1.2,
                ));
            } else if tools {
                // The vacuum leans at the bench's left end, the cloth lies at its right end: the robot stands before
                // either.
                let aside = if what == "vacuum" { 0.2 } else { -0.15 };
                let at = start + ahead * (RIG_EDGE_M + BENCH_M.z / 2.0) + right * aside;
                fixtures.push(piece("bench", Build::Bench, BENCH_M, at));
            } else {
                let size = Vec3::new(0.55, rng.random_range(0.4..0.78), 0.7);
                let at = start + ahead * (RIG_EDGE_M + size.z / 2.0);
                fixtures.push(piece("table", Build::Table, size, at));
                let bench = start - ahead * 0.6 + right * 1.2;
                fixtures.push(piece("bench", Build::Bench, BENCH_M, bench));
            }
            let robot = (start, Vec2::splat(0.3));
            let mut taken = vec![robot];
            let fits = fixtures.iter().all(|f| {
                let ok = rect_free(f.at, f.half(), &taken, room);
                taken.push((f.at, f.half()));
                ok
            }) && room.is_free(start, 0.35);
            if !fits {
                continue;
            }
            let things = object.map_or_else(Vec::new, |i| {
                let table = &fixtures[0];
                let local = Vec2::new(
                    rng.random_range(-0.1..0.1),
                    table.size.z / 2.0 - rng.random_range(0.1..0.2),
                );
                vec![(i, 0, local, rng.random_range(-PI..PI))]
            });
            return Ok(Some(Self {
                fixtures,
                things,
                start,
                heading,
            }));
        }
        Ok(None)
    }
}

/// For a room made from a recipe: a bench for the tools against a wall, with free floor in front, away from the
/// room's doors and the robot. `None` if there is no such place.
/// Where a room made from a recipe keeps a wall free for the bench and the robot before it.
pub fn wall_space() -> Vec2 {
    Vec2::new(BENCH_M.x + 0.4, BENCH_M.z + 0.02 + FRONT_M)
}

pub fn tool_plan(room: &RoomLayout, rng: &mut ChaCha8Rng) -> Option<Plan> {
    let interior = room.interior.as_ref()?;
    if let Some(space) = interior.wall_space {
        let inward = Vec2::new(space.yaw.sin(), space.yaw.cos());
        let at = space.at + inward * (BENCH_M.z / 2.0 + 0.02 - space.half.y);
        return Some(bench_plan(room, at, space.yaw));
    }
    let walls = &interior.walls;
    let mut tries = Vec::new();
    for (w, wall) in walls.iter().enumerate() {
        let mut s = BENCH_M.x / 2.0 + 0.05;
        while s < wall.length() - BENCH_M.x / 2.0 - 0.05 {
            tries.push((w, s));
            s += 0.1;
        }
    }
    use rand::seq::SliceRandom;
    tries.shuffle(rng);
    let clear = |rect: &Rect| {
        rect.samples(0.05).iter().all(|&p| interior.is_free(p, 0.0))
            && interior
                .radiators
                .iter()
                .all(|(r, _, _)| !r.meets(rect, 0.02))
            && interior.doors.iter().all(|d| {
                !d.front(walls).meets(rect, 0.05)
                    && d.sweep(walls).is_none_or(|sweep| !sweep.meets(rect))
            })
    };
    for (w, s) in tries {
        let inward = walls[w].inward();
        let at = walls[w].at(s) + inward * (BENCH_M.z / 2.0 + 0.02);
        let yaw = inward.x.atan2(inward.y);
        let body = Rect::new(at, yaw, BENCH_M.xz() / 2.0);
        let front_at = at + inward * (BENCH_M.z / 2.0 + FRONT_M / 2.0);
        let front = Rect::new(
            front_at,
            yaw,
            Vec2::new(BENCH_M.x / 2.0 + 0.2, FRONT_M / 2.0),
        );
        if body.distance(room.start) > 0.6 && clear(&body) && clear(&front) {
            return Some(bench_plan(room, at, yaw));
        }
    }
    None
}

fn bench_plan(room: &RoomLayout, at: Vec2, yaw: f32) -> Plan {
    let bench = Fixture {
        id: "bench".into(),
        cls: "bench".into(),
        at,
        yaw,
        size: BENCH_M,
        top_m: BENCH_M.y,
        build: Build::Bench,
        tree: None,
    };
    Plan {
        fixtures: vec![bench],
        things: Vec::new(),
        start: room.start,
        heading: room.heading,
    }
}

/// Adds the furniture, doors, drawers and things of a room made from a recipe, once spawned, to the bench and tools.
pub fn adopt(world: &mut World, chores: &mut Chores, room: &RoomLayout, objects: &Objects) {
    let Some(interior) = &room.interior else {
        return;
    };
    let listed: HashMap<String, Entity> = world
        .query::<(Entity, &Listed)>()
        .iter(world)
        .map(|(e, l)| (l.0.clone(), e))
        .collect();
    for (i, f) in interior.furniture.iter().enumerate() {
        if f.is_mat() {
            continue;
        }
        let id = format!("f{i}");
        let top_m = f
            .surfaces
            .iter()
            .filter(|s| s.behind.is_none())
            .map(|s| f.base_m + s.at.y)
            .fold(0.0, f32::max);
        let container = interior
            .homes
            .iter()
            .any(|h| h.on.is_some_and(|(k, _)| k == i) && h.volume_m3.is_some());
        let tree = listed.get(&id).copied();
        chores.fixtures.push(Fixture {
            id: id.clone(),
            cls: f.class.clone(),
            at: f.rect.at,
            yaw: f.rect.yaw,
            size: Vec3::new(
                f.rect.half.x * 2.0,
                f.base_m + f.height_m,
                f.rect.half.y * 2.0,
            ),
            top_m,
            build: if container {
                Build::Container
            } else {
                Build::Recipe
            },
            tree,
        });
        let (Some(built), Some(tree)) = (f.built(), tree) else {
            continue;
        };
        for (k, m) in built.moving.iter().enumerate() {
            if !m.reachable {
                continue;
            }
            let (slides, cls) = match m.motion {
                Motion::Slide { .. } => (true, "drawer"),
                Motion::Hinge { axis } if axis.y.abs() > 0.5 => (false, "door"),
                Motion::Hinge { .. } => (false, "lid"),
            };
            chores.moving.push(Moving {
                id: format!("{id}.{k}"),
                cls: cls.into(),
                on: id.clone(),
                tree,
                body: m.name.clone(),
                slides,
                handle: m.handle,
                bar: if slides { Vec3::X } else { Vec3::Y },
                open_from: if slides {
                    0.05
                } else {
                    0.17f32.min(m.limits.1 / 2.0)
                },
                most: m.limits.1,
                force_n: m.force_n,
            });
        }
    }
    for (i, t) in interior.things.iter().enumerate() {
        let id = format!("t{i}");
        let Some(&entity) = listed.get(&id) else {
            continue;
        };
        let object = &objects.all[t.object];
        let home = &interior.homes[t.belongs];
        let belongs = match home.on {
            Some((f, _)) => interior.furniture[f].class.clone(),
            None => home.name.clone(),
        };
        let (low, _) = object.mesh.bounds();
        chores.things.push(Placed {
            id,
            cls: object.spec.class.clone(),
            belongs,
            entity,
            size: object.size(),
            low_m: -low.y,
            mass_kg: object.spec.mass_kg,
            home: Some(Spot {
                on: home.on.map(|(f, _)| format!("f{f}")),
                at: home.at,
                half: home.half,
                yaw: home.yaw,
                container: home.volume_m3.is_some(),
                reachable: home.reachable,
            }),
        });
    }
}

/// Marks the floor that furniture, ours included, leaves free.
pub fn mark_floor(chores: &mut Chores, room: &RoomLayout) {
    let half = room
        .interior
        .as_ref()
        .map_or(Vec2::splat(room.size_m / 2.0), |i| i.floor.size / 2.0);
    let ours: Vec<Rect> = chores
        .fixtures
        .iter()
        .filter(|f| f.build != Build::Recipe)
        .map(|f| Rect::new(f.at, f.yaw, f.size.xz() / 2.0))
        .collect();
    chores.floor = FreeFloor::of(half, |p| {
        let room_free = match &room.interior {
            Some(interior) => {
                interior.floor.holds(p, 0.0)
                    && interior.clear_of_furniture(p, 0.0)
                    && interior.radiators.iter().all(|(r, _, _)| !r.contains(p))
            }
            None => room.is_free(p, 0.0),
        };
        room_free && ours.iter().all(|r| !r.contains(p))
    });
}

/// Dust, sand, hair and fluff over the floor and in a few dirtier patches, crumbs on the tables.
pub fn scatter(dirt: &mut Dirt, fixtures: &[Fixture], specks: u32, rng: &mut ChaCha8Rng) {
    dirt.drop_from_m = 2.0;
    let kind = |name: &str| dirt.kind(name).expect("a preset");
    let (dust, sand, crumb, hair, fluff) = (
        kind("dust"),
        kind("sand"),
        kind("crumb"),
        kind("hair"),
        kind("fluff"),
    );
    // Crumbs on the tables; in a rig for the tools, which has only the bench, on the bench.
    let mut tables: Vec<&Fixture> = fixtures
        .iter()
        .filter(|f| f.build == Build::Table)
        .collect();
    if fixtures.len() == 1 {
        tables = fixtures.iter().collect();
    }
    let on_tables = specks / 10;
    for table in &tables {
        let half = table.half() - 0.03;
        dirt.scatter(
            crumb,
            on_tables / tables.len() as u32,
            table.at - half,
            table.at + half,
        );
    }
    let floor = specks - on_tables;
    let half_room = fixtures
        .iter()
        .map(|f| (f.at.abs() + f.half()).max_element())
        .fold(1.5f32, f32::max);
    let everywhere = floor * 4 / 10;
    dirt.scatter(
        dust,
        everywhere,
        Vec2::splat(-half_room),
        Vec2::splat(half_room),
    );
    let patches = rng.random_range(2..=3);
    for _ in 0..patches {
        let side = rng.random_range(0.6..1.0);
        let middle = Vec2::new(
            rng.random_range(-half_room + 0.8..half_room - 0.8),
            rng.random_range(-half_room + 0.8..half_room - 0.8),
        );
        let (low, high) = (middle - side / 2.0, middle + side / 2.0);
        let share = (floor - everywhere) / patches;
        dirt.scatter(dust, share * 6 / 10, low, high);
        dirt.scatter(sand, share * 25 / 100, low, high);
        dirt.scatter(hair, share * 10 / 100, low, high);
        dirt.scatter(fluff, share * 5 / 100, low, high);
    }
}

/// The vacuum leans on the front edge of the bench with its head on a rubber mat on the floor and its grip above the
/// bench; the cloth lies folded on the bench.
fn spawn_tools(commands: &mut Commands, bench: &Fixture) -> (Entity, Entity) {
    use vacuum::*;
    let pose = bench.pose();
    let rubber = parts::catalog().materials["rubber"].clone();
    let x = -bench.size.x / 2.0 + 0.2;
    let lean = 75f32.to_radians();
    let rests_at = (bench.size.y - HEAD_M[1] - 0.015) / lean.sin();
    let neck = Vec3::new(
        x,
        HEAD_M[1] + 0.015,
        bench.size.z / 2.0 + rests_at * lean.cos() + 0.01,
    );
    let mat = GeomDef::new(
        "mat",
        Shape::Box(Vec3::new(0.26, 0.004, 0.18)),
        0.1,
        rubber.clone(),
    )
    .colored(Color::srgb(0.1, 0.1, 0.1));
    commands.spawn((
        Name::new("vacuum mat"),
        StaticGeom(mat),
        pose * Transform::from_xyz(x, 0.002, neck.z + 0.02),
    ));

    let aluminium = parts::catalog().materials["aluminium-6061"].clone();
    let abs = parts::catalog().materials["abs"].clone();
    let tilt = Quat::from_rotation_x(-(FRAC_PI_2 - lean));
    let mut stick = BodyDef::new("vacuum", JointDef::Free)
        .at(pose * Transform::from_translation(neck + Vec3::Y * 0.004).with_rotation(tilt));
    let wand = Shape::Cylinder {
        radius: WAND_RADIUS_M,
        length: WAND_M,
    };
    stick.geoms.push(
        GeomDef::new("wand", wand, WAND_KG, aluminium)
            .at(Transform::from_xyz(0.0, WAND_M / 2.0 + 0.01, 0.0))
            .colored(Color::srgb(0.8, 0.3, 0.6)),
    );
    let unit_y = WAND_M + 0.01 + UNIT_M[1] / 2.0;
    stick.geoms.push(
        GeomDef::new("unit", Shape::Box(Vec3::from(UNIT_M)), UNIT_KG, abs.clone())
            .at(Transform::from_xyz(0.0, unit_y, 0.0))
            .colored(Color::srgb(0.6, 0.6, 0.65)),
    );
    let grip = Shape::Cylinder {
        radius: WAND_RADIUS_M,
        length: GRIP_M,
    };
    stick.geoms.push(
        GeomDef::new("grip", grip, GRIP_KG, abs.clone())
            .at(Transform::from_xyz(0.0, grip_middle_m(), 0.0))
            .colored(Color::srgb(0.25, 0.25, 0.28)),
    );
    // The head turns on its neck to lie flat whatever the angle of the wand.
    let neck_joint = JointDef::Hinge {
        axis: Vec3::X,
        armature: 0.0,
        damping: 0.005,
        frictionloss: 0.02,
        limits_rad: Some((-1.0, 1.2)),
        start_rad: 0.0,
    };
    let mut head = BodyDef::new("head", neck_joint).at(Transform::from_rotation(tilt.inverse()));
    let housing_y = -0.012 - HEAD_M[1] / 2.0;
    head.geoms.push(
        GeomDef::new(
            "housing",
            Shape::Box(Vec3::from(HEAD_M)),
            HEAD_KG - 0.02,
            abs.clone(),
        )
        .at(Transform::from_xyz(0.0, housing_y, 0.02))
        .colored(Color::srgb(0.8, 0.3, 0.6)),
    );
    let felt = MaterialSpec {
        id: "felt".into(),
        density_kg_m3: 300.0,
        friction: GLIDE_FRICTION,
        source: "felt glides on a hard floor, estimate".into(),
        ..default()
    };
    let bottom = housing_y - HEAD_M[1] / 2.0;
    for (k, (gx, gz)) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)]
        .into_iter()
        .enumerate()
    {
        let at = Vec3::new(
            gx * (HEAD_M[0] / 2.0 - 0.012),
            bottom - 0.0015,
            0.02 + gz * (HEAD_M[2] / 2.0 - 0.01),
        );
        head.geoms.push(
            GeomDef::new(
                format!("glide{k}"),
                Shape::Box(Vec3::new(0.016, 0.003, 0.012)),
                0.005,
                felt.clone(),
            )
            .at(Transform::from_translation(at)),
        );
    }
    stick.children.push(head);
    let nozzle = Nozzle {
        at: Transform::from_xyz(0.0, bottom, 0.02),
        airflow_m3_s: 0.0,
        width_m: NOZZLE_M[0],
        depth_m: NOZZLE_M[1],
        collected_kg: 0.0,
    };
    let stick = commands
        .spawn((
            Name::new("vacuum"),
            BodyTree(stick),
            Mount {
                body: "head".into(),
                nozzle: Some(nozzle),
            },
            Vacuum {
                left_j: BATTERY_WH * 3600.0,
                on: false,
                head: None,
            },
        ))
        .id();

    let cloth_material = MaterialSpec {
        id: "microfibre".into(),
        density_kg_m3: 0.0,
        friction: cloth::FRICTION,
        source: "polyester microfibre on wood or laminate, estimate".into(),
        ..default()
    };
    let size = Vec3::from(cloth::PAD_M);
    // Its long side and its rib out from the bench, 2 cm in from the front edge.
    let at = Vec3::new(
        bench.size.x / 2.0 - 0.2,
        bench.size.y + size.y / 2.0 + 0.002,
        bench.size.z / 2.0 - size.x / 2.0 - 0.02,
    );
    let mut pad = BodyDef::new("cloth", JointDef::Free)
        .at(pose * Transform::from_translation(at).with_rotation(Quat::from_rotation_y(FRAC_PI_2)));
    pad.geoms.push(
        GeomDef::new("cloth", Shape::Box(size), cloth::KG, cloth_material)
            .colored(Color::srgb(0.2, 0.55, 0.85)),
    );
    let rib = Vec3::from(cloth::RIB_M);
    pad.geoms.push(
        GeomDef::new(
            "cloth holder",
            Shape::Box(rib),
            cloth::HOLDER_KG,
            parts::catalog().materials["abs"].clone(),
        )
        .at(Transform::from_xyz(0.0, (size.y + rib.y) / 2.0, 0.0))
        .colored(Color::srgb(0.9, 0.9, 0.88)),
    );
    let wiper = Wiper::new(
        Transform::from_xyz(0.0, -size.y / 2.0, 0.0),
        size.x,
        size.z,
        cloth::CAPACITY_KG,
    );
    let pad = commands
        .spawn((Name::new("cloth"), BodyTree(pad), wiper))
        .id();
    (stick, pad)
}

/// Puts a tool on a body of a tree once it is compiled.
#[derive(Component)]
pub struct Mount {
    body: String,
    nozzle: Option<Nozzle>,
}

/// Runs while the robot holds it, as long as its battery lasts.
#[derive(Component, Clone, Debug)]
pub struct Vacuum {
    pub left_j: f32,
    pub on: bool,
    pub head: Option<Entity>,
}

pub struct CleanPlugin;

impl Plugin for CleanPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(DirtPlugin)
            .add_systems(FixedUpdate, (mount, run_vacuum).chain());
    }
}

fn mount(
    mut commands: Commands,
    mut trees: Query<(Entity, &TreeBodies, &mut Mount, Option<&mut Vacuum>)>,
) {
    for (entity, bodies, mut mount, vacuum) in &mut trees {
        let Some(&body) = bodies.0.get(&mount.body) else {
            continue;
        };
        if let Some(nozzle) = mount.nozzle.take() {
            commands.entity(body).insert(nozzle);
        }
        if let Some(mut vacuum) = vacuum {
            vacuum.head = Some(body);
        }
        commands.entity(entity).remove::<Mount>();
    }
}

fn run_vacuum(
    episode: Option<Res<Episode>>,
    physics: Res<Physics>,
    mut vacuums: Query<(Entity, &mut Vacuum)>,
    mut nozzles: Query<&mut Nozzle>,
) {
    let Some(episode) = episode else { return };
    for (entity, mut vacuum) in &mut vacuums {
        let held = physics.touching(episode.robot).any(|e| e == entity);
        vacuum.on = held && vacuum.left_j > 0.0;
        if vacuum.on {
            vacuum.left_j -= vacuum::POWER_W / TIMESTEP_HZ as f32;
        }
        if let Some(mut nozzle) = vacuum.head.and_then(|h| nozzles.get_mut(h).ok()) {
            nozzle.airflow_m3_s = if vacuum.on { vacuum::AIRFLOW_M3_S } else { 0.0 };
        }
    }
}

fn v3(v: Vec3) -> [f32; 3] {
    v.to_array()
}

#[cfg(feature = "python")]
/// What is where in a room to clean, for scripted rules and judging: `None` in other worlds.
pub fn describe<'py>(py: Python<'py>, world: &World) -> PyResult<Option<Bound<'py, PyDict>>> {
    let Some(episode) = world.get_resource::<Episode>() else {
        return Ok(None);
    };
    let Some(chores) = &episode.chores else {
        return Ok(None);
    };
    let physics = world.resource::<Physics>();
    let pose = |e: Entity| world.get::<Transform>(e).copied().unwrap_or_default();
    let out = PyDict::new(py);
    let robot = pose(episode.robot);
    out.set_item("robot_at", v3(robot.translation))?;
    out.set_item("robot_turn", robot.rotation.to_array())?;
    let touches: Vec<String> = physics
        .touching(episode.robot)
        .filter_map(|e| world.get::<Name>(e).map(|n| n.to_string()))
        .collect();
    out.set_item("touches", touches)?;
    out.set_item("size_m", episode.room.as_ref().map_or(0.0, |r| r.size_m))?;
    let fixtures = PyList::empty(py);
    for f in &chores.fixtures {
        let d = PyDict::new(py);
        d.set_item("id", &f.id)?;
        d.set_item("cls", &f.cls)?;
        d.set_item("at", f.at.to_array())?;
        d.set_item("yaw", f.yaw)?;
        d.set_item("size", v3(f.size))?;
        d.set_item("top_m", f.top_m)?;
        d.set_item("container", f.container())?;
        fixtures.append(d)?;
    }
    // Furniture of the furnished room, as obstacles.
    let others = PyList::empty(py);
    if let (Some(room), Some(objects)) = (&episode.room, &episode.objects) {
        let objects = room.objects(objects);
        for (i, piece) in room.pieces.iter().enumerate() {
            let object = &objects.all[piece.object];
            let d = PyDict::new(py);
            d.set_item("id", format!("{}{i}", object.spec.id))?;
            d.set_item("cls", &object.spec.class)?;
            d.set_item("at", piece.at.to_array())?;
            d.set_item("yaw", piece.yaw)?;
            d.set_item("size", v3(object.size()))?;
            others.append(d)?;
        }
    }
    out.set_item("fixtures", fixtures)?;
    let free = PyDict::new(py);
    free.set_item("cell_m", chores.floor.cell_m)?;
    free.set_item("low", chores.floor.low.to_array())?;
    free.set_item("n", chores.floor.n.to_array())?;
    free.set_item("free", PyBytes::new(py, &chores.floor.free))?;
    out.set_item("free", free)?;
    out.set_item("furniture", others)?;
    let things = PyList::empty(py);
    for t in &chores.things {
        let at = pose(t.entity);
        let d = PyDict::new(py);
        d.set_item("id", &t.id)?;
        d.set_item("cls", &t.cls)?;
        d.set_item("belongs", &t.belongs)?;
        d.set_item("at", v3(at.translation))?;
        d.set_item("turn", at.rotation.to_array())?;
        d.set_item("size", v3(t.size))?;
        d.set_item("low_m", t.low_m)?;
        d.set_item("mass_kg", t.mass_kg)?;
        let home = match &t.home {
            Some(h) => {
                let spot = PyDict::new(py);
                spot.set_item("on", &h.on)?;
                spot.set_item("at", v3(h.at))?;
                spot.set_item("half", h.half.to_array())?;
                spot.set_item("yaw", h.yaw)?;
                spot.set_item("container", h.container)?;
                spot.set_item("reachable", h.reachable)?;
                Some(spot)
            }
            None => None,
        };
        d.set_item("home", home)?;
        d.set_item(
            "held",
            physics.touching(episode.robot).any(|e| e == t.entity),
        )?;
        things.append(d)?;
    }
    out.set_item("things", things)?;
    let moving = PyList::empty(py);
    for m in &chores.moving {
        let d = PyDict::new(py);
        let state = if m.slides {
            physics.slide(m.tree, &m.body).map_or(0.0, |s| s.0)
        } else {
            physics.hinge(m.tree, &m.body).map_or(0.0, |s| s.0)
        };
        let body = world
            .get::<TreeBodies>(m.tree)
            .and_then(|b| b.0.get(&m.body).copied());
        let frame = body.map(pose).unwrap_or_default();
        d.set_item("id", &m.id)?;
        d.set_item("cls", &m.cls)?;
        d.set_item("on", &m.on)?;
        d.set_item("slides", m.slides)?;
        d.set_item("state", state)?;
        d.set_item("open", state > m.open_from)?;
        d.set_item("most", m.most)?;
        d.set_item("force_n", m.force_n)?;
        d.set_item("handle", v3(frame.transform_point(m.handle)))?;
        d.set_item("bar", v3(frame.rotation * m.bar))?;
        // Out of the face the handle is on.
        d.set_item("out", v3(frame.rotation * Vec3::Z))?;
        d.set_item("hinge", v3(frame.translation))?;
        moving.append(d)?;
    }
    out.set_item("moving", moving)?;
    let stick = pose(chores.vacuum);
    let v = PyDict::new(py);
    v.set_item("at", v3(stick.translation))?;
    v.set_item("turn", stick.rotation.to_array())?;
    v.set_item(
        "hold",
        v3(stick.transform_point(Vec3::Y * vacuum::hold_m())),
    )?;
    v.set_item("axis", v3(stick.rotation * Vec3::Y))?;
    if let Some(state) = world.get::<Vacuum>(chores.vacuum) {
        v.set_item("on", state.on)?;
        v.set_item("battery_wh", state.left_j / 3600.0)?;
        if let Some(head) = state.head {
            let head_pose = pose(head);
            v.set_item(
                "nozzle",
                v3(head_pose.transform_point(Vec3::new(0.0, -0.06, 0.02))),
            )?;
            v.set_item(
                "collected_kg",
                world.get::<Nozzle>(head).map_or(0.0, |n| n.collected_kg),
            )?;
        }
    }
    v.set_item(
        "held",
        physics.touching(episode.robot).any(|e| e == chores.vacuum),
    )?;
    out.set_item("vacuum", v)?;
    let pad = pose(chores.cloth);
    let c = PyDict::new(py);
    c.set_item("at", v3(pad.translation))?;
    c.set_item("turn", pad.rotation.to_array())?;
    c.set_item("size", cloth::PAD_M)?;
    c.set_item("rib_m", cloth::RIB_M)?;
    let area = cloth::PAD_M[0] * cloth::PAD_M[2];
    c.set_item("pressure_pa", physics.push_on(chores.cloth) / area)?;
    c.set_item(
        "held_kg",
        world.get::<Wiper>(chores.cloth).map_or(0.0, |w| w.held_kg),
    )?;
    c.set_item(
        "held",
        physics.touching(episode.robot).any(|e| e == chores.cloth),
    )?;
    out.set_item("cloth", c)?;

    // Specks on the floor in cells, and on each table's top.
    const CELL_M: f32 = 0.25;
    let size = episode.room.as_ref().map_or(6.0, |r| r.size_m);
    let n = (size / CELL_M).ceil() as usize;
    let mut floor = vec![0u32; n * n];
    let mut tops = vec![0u32; chores.fixtures.len()];
    let mut total = 0u32;
    if let Some(mut specks) = world.try_query::<&Speck>() {
        for speck in specks.iter(world) {
            total += 1;
            if speck.at.y < 0.01 {
                let cell = ((speck.at.xz() + size / 2.0) / CELL_M).floor().as_ivec2();
                if cell.cmpge(IVec2::ZERO).all() && cell.cmplt(IVec2::splat(n as i32)).all() {
                    floor[cell.y as usize * n + cell.x as usize] += 1;
                }
                continue;
            }
            for (i, f) in chores.fixtures.iter().enumerate() {
                if (speck.at.y - f.top_m).abs() < 0.02
                    && (speck.at.xz() - f.at).abs().cmple(f.half()).all()
                {
                    tops[i] += 1;
                }
            }
        }
    }
    let dirt = PyDict::new(py);
    dirt.set_item("cell_m", CELL_M)?;
    dirt.set_item("cells", n)?;
    dirt.set_item("floor", floor)?;
    let on = PyDict::new(py);
    for (f, count) in chores.fixtures.iter().zip(tops) {
        on.set_item(&f.id, count)?;
    }
    dirt.set_item("on", on)?;
    dirt.set_item("total", total)?;
    out.set_item("dirt", dirt)?;
    Ok(Some(out))
}

#[cfg(feature = "python")]
/// Adds `true_room`, one dictionary per world, to the signals of rooms to clean.
pub fn add_room<'a>(
    signals: &Bound<'_, PyDict>,
    config: &crate::episode::EpisodeConfig,
    worlds: impl IntoIterator<Item = &'a World>,
) -> PyResult<()> {
    if !config.world.clean {
        return Ok(());
    }
    let py = signals.py();
    let rooms = PyList::empty(py);
    for world in worlds {
        let room = describe(py, world)?;
        // As the operator sees a room from a recipe, so that a window's policy can have one too.
        if let (Some(room), Some(furnished)) = (&room, &config.room) {
            room.set_item(
                "view",
                crate::room_view::room(py, world, &furnished.objects)?,
            )?;
        }
        rooms.append(room)?;
    }
    signals.set_item("true_room", rooms)
}
