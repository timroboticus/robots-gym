"""Steering along the lane of a `ninja` world."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from robots_gym._sim import NINJA_STATIONS, SimConfig
from robots_gym.config import HUMANOID
from robots_gym.task import Array, Signals

SPRINT = NINJA_STATIONS.index("sprint")


def full_speeds(robot: str | Path = HUMANOID) -> list[float]:
    """What the first three numbers of the humanoid's action mean at 1 in a `ninja` world: m/s
    ahead, rad/s turning right and m/s to the right. It depends on the networks beside its file."""
    extras, contract = Path(robot).with_suffix(""), SimConfig.CONTRACT["humanoid"]
    if (extras / "agility.bin").exists():
        return contract["ninja_full"]
    return contract["legs_full" if (extras / "legs.bin").exists() else "full"]


class LaneRule:
    """Keeps a robot on legs in the middle of the lane and heading along it, at `sprint_mps` on the
    sprint and `mps` elsewhere, and stops it at the goal.

    It reads where the robot is from `true_along_m`, `true_aside_m`, `true_heading` and the other
    `true_*` signals of the lane, which no robot knows: it is for showing and examining what the
    legs can do, not a policy for a real robot.
    """

    def __init__(
        self, full: Sequence[float], mps: float = 0.8, sprint_mps: float = 1.5, action_size: int = 6
    ) -> None:
        self.full, self.mps, self.sprint_mps = np.asarray(full, np.float32), mps, sprint_mps
        self.action_size = action_size

    def __call__(self, signals: Signals) -> Array:
        along, aside = signals["true_along_m"][:, 0], signals["true_aside_m"][:, 0]
        from_m, to_m = signals["true_station_m"].T
        # The sprint's own 5 m, not the flat floor around it.
        sprints = (
            (signals["true_station"][:, 0] == SPRINT) & (along > from_m - 0.3) & (along < to_m)
        )
        mps = np.where(sprints, self.sprint_mps, self.mps)
        mps = np.where(along < signals["true_lane_m"][:, 0], mps, 0.0)
        # Headings count to the left. Off the middle it heads back to it, by up to 0.4 rad. It turns
        # as the practice of `agility.bin` does, and never steps sideways.
        wanted = signals["true_lane_heading"][:, 0] + np.clip(1.0 * aside, -0.4, 0.4)
        off = (wanted - signals["true_heading"][:, 0] + np.pi) % (2 * np.pi) - np.pi
        left_rad_s = np.clip(1.5 * off, -0.75, 0.75)
        action = np.zeros((len(along), self.action_size), np.float32)
        action[:, 0] = mps / self.full[0]
        action[:, 1] = -left_rad_s / self.full[1]
        return action.clip(-1.0, 1.0)
