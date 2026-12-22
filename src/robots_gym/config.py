"""Settings of a simulated world."""

import os
import warnings
from dataclasses import dataclass, replace
from pathlib import Path

from robots_gym._sim import SimConfig
from robots_gym.objects import objects_folder

ROBOTS = Path(__file__).parent / "robots"
ROVER_PI = ROBOTS / "rover_pi.ron"
ROVER_CAM = ROBOTS / "rover_cam.ron"
"""Sees with a camera only, and has a headlight."""
ROVER_VISION = ROBOTS / "rover_vision.ron"
"""Has a camera, a headlight and the distance sensors of `ROVER_PI`."""
HUMANOID = ROBOTS / "humanoid.ron"
"""Berkeley Humanoid Lite, which walks with its designers' policy. Needs `python -m robots_gym.get
humanoid` once. Its actions are walking ahead, turning right and stepping to the right."""

SO101 = ROBOTS / "so101.ron"
"""An arm with a gripper on a table, made of 12 V servos and printed parts. An action is one angle
per joint, where -1 to 1 spans what the joint can do, and the last one opens the gripper."""

LEKIWI = ROBOTS / "lekiwi.ron"
"""The arm of `SO101` on a base that drives in any direction on three omni wheels. The first three
numbers of an action are its speed ahead, to the right, and turning to the right, where 1 is 0.2 m/s
or 1.05 rad/s. The others are the arm's. In a furnished room it needs `robot_radius_m=0.3`."""

OPEN_DUCK_MINI = ROBOTS / "open-duck-mini.ron"
"""Open Duck Mini v2, a printed robot of 2 kg with two legs. The three numbers of an action are
walking ahead, turning right and stepping to the right, where 1 is 0.25 m/s, 1 rad/s and
0.15 m/s."""


def bodies_folder() -> Path:
    """Where `robots_gym.get` puts its robots, unless `$ROBOTS_BODIES` says otherwise."""
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return Path(os.environ.get("ROBOTS_BODIES", cache / "robots"))


HARD_WIND_MPS = 12.0
HARD_VISIBILITY_M = (3.0, 50.0)
HARD_FRICTION = (0.3, 0.5)
CALM_FRICTION = 0.7
HARD_STAIRS_M = 0.18
HARD_WEAR = 0.3
DARK = ("dim", "flickering", "dark")


def _lerp(calm: float, hard: float, level: float) -> float:
    return calm + (hard - calm) * level


@dataclass(frozen=True)
class WorldConfig:
    """A robot, the arenas it meets and the conditions it runs in.

    Ranges are drawn anew for every episode. The simulator reads the settings by name, as listed in
    `Settings` in `rust/src/config.rs`.
    """

    robot: str | Path = ROVER_PI
    parts_dirs: tuple[str, ...] = ()
    """Folders with your own parts, added to the standard catalog."""
    control_hz: int = 20
    macs: float = 10_000
    """Multiply-accumulates of one policy inference: sets the onboard computer's load and heat."""
    max_steer: float = 0.3
    """Wheel command at full steer. Above about 0.3 the rover spins faster than its tires hold."""
    arena_size_m: float = 4.0
    obstacles: int = 10
    obstacle_size_m: tuple[float, float] = (0.1, 0.4)
    spawn_clearance_m: float = 0.4
    goal_distance_m: tuple[float, float] = (1.0, 2.5)
    goal_clearance_m: float = 0.25
    ambient_c: tuple[float, float] = (15.0, 35.0)
    battery_soc: tuple[float, float] = (0.4, 1.0)
    floor: str = "concrete"
    """Material. `vinyl-floor` reflects lamps into a camera."""
    wind_mps: tuple[float, float] | None = None
    """Range of the mean wind at the robot, up to 30 m/s, from a random side. It pushes the robot
    and light things, and cools the computer. Near the ground, wind is well below what weather
    reports say for a height of 10 m."""
    wind_gusts: float = 0.2
    """Standard deviation of gusts, as a share of the wind."""
    visibility_m: tuple[float, float] | None = None
    """Dust in the air: how far one sees, at least 1 m. Shortens the reach of optical distance
    sensors and depth cameras, and veils pictures."""
    floor_friction: tuple[float, float] | None = None
    """A dusty floor: its friction with anything, whatever `floor` is made of. About (0.3, 0.5)."""
    marker: bool = False
    """Puts a red post at the goal, for a robot that has to see it."""
    picture_px: tuple[int, int] | None = (64, 36)
    """Width and height of the pictures that a camera delivers. `None` takes none, which is faster;
    a depth camera still measures. The camera of an arm never takes any."""
    picture_hz: float | None = None
    """Pictures per second. By default one for every action. Fewer are faster to simulate."""
    fallen: bool = False
    """Drops a robot with legs, so that it starts lying somehow."""
    fallen_where: str = "open"
    """What is around it then: `open` (nothing), `wall`, `corner`, `gap` (between two objects),
    `table` (under it) or `steps`."""
    stairs_m: tuple[float, float] | None = None
    """Range of the height of steps, for a flight of stairs ahead of the robot, up and down again,
    with the goal behind it. Needs an arena of at least 12 m. In a furnished room, the steps lead to
    a platform against a wall."""
    terrain: tuple[float, float] | None = None
    """Range of roughness, from 0 (flat) to 1, of uneven ground in an arena: slopes, rolling ground,
    rough patches, ramps, kerbs and gravel. `None` is a flat floor."""
    fine_depth: bool = False
    """Lets the humanoid see small things on the floor when it goes to a place, as it always does on
    a course. Takes three times as long to simulate."""
    course: bool = False
    """An agility course for a robot with legs: a post with printed tags that it has to find and get
    to. In an arena (at least 10 m), behind rows of obstacles with gaps of 0.8 to 1.2 m. In a
    furnished room, at least 3 m away. `signals["tag"]` says where the robot believes it is."""
    ninja: tuple[float, float] | None = None
    """Range of difficulty, 0 to 1, of a lane of stations to run, jump and balance over, straight
    ahead of a robot that gets up: `NINJA_STATIONS`. The goal is 1.2 m behind the last one. All of
    them need an arena of 34.4 m. Not with `course`, `furnished`, `stairs_m`, `terrain` or
    `fallen`."""
    ninja_stations: tuple[str, ...] | None = None
    """The stations of a `ninja` lane, in this order. By default all of them, in the order of
    `NINJA_STATIONS`."""
    lighting: tuple[str, ...] | None = None
    """Kinds of light to draw from, out of `LIGHTING`. By default all of them for a robot with a
    camera; without one, light makes no difference."""
    furnished: bool = False
    """A room with real furniture and things instead of an arena of boxes. Needs the folder of the
    objects module in `$ROBOTS_OBJECTS`. The `arena_*`, `obstacle*` and `goal_*` settings don't
    apply."""
    room_size_m: tuple[float, float] = (4.0, 6.0)
    robot_radius_m: float = 0.2
    """Half the width of the passages that a furnished room keeps free. 0.3 for `HUMANOID`."""
    things: tuple[int, int] = (5, 12)
    """Small things on the floor of a furnished room."""
    target: str | None = None
    """What has to be in a furnished room, such as `chair`. Any object if `None`."""
    room_type: str | None = None
    """A furnished room made from one of the objects module's recipes instead: `living`,
    `kitchen`, `bedroom`, `child`, `hall` or `office`, with doors, drawers, things out of place and
    dirt. `room_size_m` and `things` don't apply."""
    mess: int | None = None
    """How messy a room from a recipe is, 0 (tidy) to 3; drawn for each room if `None`."""
    object_variety: bool = False
    """The objects of a furnished room differ from room to room: one of eight variants of each in
    size, proportions and colour, with density and friction drawn anew."""
    vision_s: float | None = None
    """Time that a vision model takes per picture on the onboard computer, if it runs one: sets how
    late its results come, and the computer's load and heat. See `signals["seen"]`."""
    thing: str | None = None
    """What lies on the table of a robot arm, to move to `goal_m`: `block`, a wooden one of 4 cm, or
    an object of the objects module in `$ROBOTS_OBJECTS`, such as `baseball`. Without one, the goal
    is in the air, for the hand. For `LEKIWI` it lies on the floor of a furnished room, 0.8 to 3 m
    from the start and with a straight way to it that is free, and belongs at the start, which is
    then `goal`. A real object is the only one of its class there."""
    reach_m: tuple[float, float] = (0.15, 0.26)
    """How far from the first joint of an arm the thing and the goal are, up to 60 degrees to either
    side. `SO101` can point its hand straight down on the table from 0.08 to 0.28 m."""

    damage: bool = False
    """Lets heat and damage change what the robot does: hot motors get weaker, worn gears rub, and
    what breaks stops working. Without it, both are only measured (`signals["true_damage"]`)."""
    wear: tuple[float, float] | None = None
    """Range of the damage that each part and link starts with, below 1. Needs `damage`."""
    broken: tuple[int, int] = (0, 0)
    """How many parts are broken from the start, out of those that a robot can do without: sensors,
    lamps and motors of single joints, whose signals are NaN. Needs `damage`."""
    broken_parts: tuple[str, ...] = ()
    """Parts that are broken from the start in every episode, by their names in
    `SimConfig.health_names`. Needs `damage`."""
    keep_wear: bool = False
    """The next episode goes on with the same robot, until something breaks that it can't do
    without. Then, and after `reset()`, it is a new one. Needs `damage`."""
    spread: float = 0.0
    """How much each robot is built differently from the next, drawn anew for every episode: 0 not
    at all, 1 by the full tolerance of its parts and materials (ADR 0039). Motors, drives and
    batteries differ by their datasheets' tolerances, servos are off their zero, shapes differ in
    friction and mass by their material's. `SimConfig.practice()["spread"]` gives the ranges."""
    hands: bool = False
    """Grippers on the arms of `HUMANOID`, arms that a policy can move, and knee pads to kneel
    on. Its action then has 25 numbers: the 6 of walking, the width of the left and the right
    gripper (-1 squeezes, 1 opens them 10 cm), whether the arms do as told (above 0) or as the
    legs' network wants, the angles of the 10 joints of the arms, left first, where -1 to 1
    spans what each can do, and 4 for kneeling: whether to kneel (above 0) and where the hand
    should go, from the trunk's origin ahead, left and up (m), and 2 for standing: still on both
    feet (above 0; above 0.5 its hand goes to that place, at 1 leaning too) and a step (going
    above 0: ahead, left and a turn to the right from the same 3 numbers). Getting up and
    kneeling take the arms back. Signals add `hand_width_m` and `hand_load_nm`, and the joint
    signals two columns at their end."""
    clean: bool = False
    """A room to clean, for `HUMANOID` with `hands` in a `furnished` room: tables with things on
    them, a shelf, a toy box and a bin where things belong, a cupboard with a door, a chest of
    drawers, a bench with a cordless stick vacuum and a microfibre cloth, and dirt. What is where
    comes in `signals["true_room"]`."""
    dirt_specks: int = 100_000
    """Specks of dirt in a room to clean, on its floor and tables."""
    bounce: bool = False
    """Things bounce as their materials say, instead of hardly at all."""
    sensor_bias: bool = False
    """IMUs, distance sensors and encoders have the offsets of their datasheets, drift with
    temperature, and the bias of IMUs wanders."""
    bus_drop_rate: float | None = None
    """Commands and readings take the time that their bytes need on servo and CAN buses, and this
    share of them is lost (0 for none). A lost one leaves the last in place."""
    gear_play: bool = False
    """Servos' gears have the play of their datasheets, which grows as they wear."""
    lens_dust: bool = False
    """Lenses and the windows of optical distance sensors start with a smudge, and gather dust
    from the air in the wind."""
    rig: str | None = None
    """With `clean`, without `room_type`: the humanoid's trunk bolted where it would stand, to try
    its hands without its walk. Before it a table with this thing (an object's id, such as
    `"mug_ace"`) on it, the bench with the tools (`"vacuum"`, `"cloth"`), a cupboard with its door
    open (`"door"`) or a dresser with a drawer out (`"drawer"`)."""

    variants: str | Path | None = None
    """A file of framework's `Variants`: designs of the robot made by changing fields of its file
    and body, as options or within ranges. Each is built and checked first, and those that fail
    are dropped (`SimConfig.dropped_variants`); every episode draws one of the others
    (`SimConfig.variants`) from its seed. They have to keep the robot's signals. With
    `keep_wear`, a robot keeps its design until it is new."""

    def at(self, level: float) -> "WorldConfig":
        """This world made harder, from itself at `level` 0 to the hard bounds at 1: wind up to
        12 m/s (not indoors), dust down to 3 m of sight (not on a course), a dusty floor of friction
        0.3 to 0.5, the messiest rooms from recipes, steps up to 18 cm (if it has stairs), wear up
        to 0.3 (with `damage`) and, above 0.5, dim, flickering and dark light (if `lighting` is
        set)."""
        level = min(max(float(level), 0.0), 1.0)
        if level == 0.0:
            return self
        changes: dict = {}
        if not self.furnished:
            lo, hi = self.wind_mps or (0.0, 0.0)
            changes["wind_mps"] = (lo, max(hi, HARD_WIND_MPS * level))
        if not self.course:
            far = _lerp(HARD_VISIBILITY_M[1], HARD_VISIBILITY_M[0], level)
            lo, hi = self.visibility_m or (HARD_VISIBILITY_M[1], HARD_VISIBILITY_M[1])
            changes["visibility_m"] = (min(lo, far), hi)
        lo, hi = self.floor_friction or (CALM_FRICTION, CALM_FRICTION)
        changes["floor_friction"] = (
            min(lo, _lerp(CALM_FRICTION, HARD_FRICTION[0], level)),
            min(hi, _lerp(CALM_FRICTION, HARD_FRICTION[1], level)),
        )
        if self.room_type is not None:
            changes["mess"] = max(self.mess or 0, round(3 * level))
        if self.stairs_m is not None:
            lo, hi = self.stairs_m
            changes["stairs_m"] = (lo, max(hi, _lerp(hi, HARD_STAIRS_M, level)))
        if self.damage:
            lo, hi = self.wear or (0.0, 0.0)
            changes["wear"] = (lo, max(hi, HARD_WEAR * level))
        if self.lighting is not None and level > 0.5:
            changes["lighting"] = self.lighting + tuple(k for k in DARK if k not in self.lighting)
        return replace(self, **changes)

    def build(self) -> SimConfig:
        """Loads and validates the robot. Raises `ValueError` listing every wiring problem,
        and warns about what works but is risky."""
        real = self.furnished or self.thing not in (None, "block")
        objects = objects_folder() if real else None
        config = SimConfig(Path(self.robot).read_text(), self, objects, bodies_folder())
        if config.report:
            warnings.warn(f"{self.robot}:\n{config.report}", stacklevel=2)
        return config
