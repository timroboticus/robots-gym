"""Settings of a simulated world."""

import warnings
from dataclasses import dataclass
from pathlib import Path

from robots_gym._sim import UPDATE_HZ, SimConfig

ROBOTS = Path(__file__).parent / "robots"
ROVER_PI = ROBOTS / "rover_pi.ron"
ROVER_CAM = ROBOTS / "rover_cam.ron"
"""Sees with a camera only, and has a headlight."""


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
        )
        if config.report:
            warnings.warn(f"{self.robot}:\n{config.report}", stacklevel=2)
        return config
