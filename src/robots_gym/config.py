"""Settings of a simulated world."""

import warnings
from dataclasses import dataclass
from pathlib import Path

from robots_gym._sim import UPDATE_HZ, SimConfig
from robots_gym.objects import objects_folder

ROBOTS = Path(__file__).parent / "robots"
ROVER_PI = ROBOTS / "rover_pi.ron"
ROVER_CAM = ROBOTS / "rover_cam.ron"
"""Sees with a camera only, and has a headlight."""
ROVER_VISION = ROBOTS / "rover_vision.ron"
"""Has a camera, a headlight and the distance sensors of `ROVER_PI`."""


@dataclass(frozen=True)
class WorldConfig:
    """A robot, the arenas it meets and the conditions it runs in.

    Ranges are drawn anew for every episode.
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
    marker: bool = False
    """Puts a red post at the goal, for a robot that has to see it."""
    picture_px: tuple[int, int] = (64, 36)
    """Width and height of the pictures that a camera delivers."""
    lighting: tuple[str, ...] | None = None
    """Kinds of light to draw from, out of `LIGHTING`. By default all of them for a robot with a
    camera; without one, light makes no difference."""
    furnished: bool = False
    """A room with real furniture and things instead of an arena of boxes. Needs the folder of the
    objects module in `$ROBOTS_OBJECTS`. The `arena_*`, `obstacle*` and `goal_*` settings don't
    apply."""
    room_size_m: tuple[float, float] = (4.0, 6.0)
    things: tuple[int, int] = (5, 12)
    """Small things on the floor of a furnished room."""
    target: str | None = None
    """What has to be in a furnished room, such as `chair`. Any object if `None`."""
    vision_s: float | None = None
    """Time that a vision model takes per picture on the onboard computer, if it runs one: sets how
    late its results come, and the computer's load and heat. See `signals["seen"]`."""

    def build(self) -> SimConfig:
        """Loads and validates the robot. Raises `ValueError` listing every wiring problem,
        and warns about what works but is risky."""
        if UPDATE_HZ % self.control_hz:
            raise ValueError(f"control_hz must divide {UPDATE_HZ}, got {self.control_hz}")
        config = SimConfig(
            Path(self.robot).read_text(),
            list(self.parts_dirs),
            updates_per_action=UPDATE_HZ // self.control_hz,
            macs=self.macs,
            max_steer=self.max_steer,
            arena_size_m=self.arena_size_m,
            obstacles=self.obstacles,
            obstacle_size_m=self.obstacle_size_m,
            spawn_clearance_m=self.spawn_clearance_m,
            goal_distance_m=self.goal_distance_m,
            goal_clearance_m=self.goal_clearance_m,
            ambient_c=self.ambient_c,
            battery_soc=self.battery_soc,
            floor=self.floor,
            picture_px=self.picture_px,
            lighting=self.lighting,
            marker=self.marker,
            vision_s=self.vision_s,
            objects=objects_folder() if self.furnished else None,
            room_size_m=self.room_size_m,
            things=self.things,
            target=self.target,
        )
        if config.report:
            warnings.warn(f"{self.robot}:\n{config.report}", stacklevel=2)
        return config
