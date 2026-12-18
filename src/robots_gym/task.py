"""What a robot should learn: observations, rewards and when an episode ends.

Tasks work on whole batches: every array has one row per environment.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from robots_gym._sim import SimConfig

Array = NDArray[Any]
Mask = NDArray[np.bool_]
Signals = dict[str, Array]


@dataclass
class StepResult:
    reward: Array
    terminated: Mask
    truncated: Mask
    outcome: dict[str, Mask]
    """Why episodes ended, by name."""


class Task(ABC):
    """Subclass this to define your own task.

    `observe` must only use what the robot can know: the sensor signals and `odometry`. The
    `true_*` signals, `collided` and `goal` relative to the true pose are for `step`.
    """

    observation_size: int
    """Set by `bind`."""

    @abstractmethod
    def bind(self, config: SimConfig, num_envs: int) -> None:
        """Called once, before the first episode."""

    @abstractmethod
    def reset(self, signals: Signals, mask: Mask) -> None:
        """New episodes started where `mask` is true."""

    @abstractmethod
    def observe(self, signals: Signals) -> Array:
        """Policy inputs, scaled to about [-1, 1]."""

    @abstractmethod
    def step(self, signals: Signals, actions: Array) -> StepResult:
        """Judges the state that `actions` led to."""


class GoalTask(Task):
    """Drive to a point without touching anything.

    The robot is told where the goal is relative to where it starts, and finds its way by odometry
    and range sensors.
    """

    def __init__(
        self,
        goal_radius_m: float = 0.2,
        time_limit_s: float = 30.0,
        range_cap_m: float = 2.0,
        progress_reward: float = 5.0,
        success_reward: float = 10.0,
        failure_penalty: float = 5.0,
        time_penalty: float = 0.02,
        jerk_penalty: float = 0.02,
    ) -> None:
        self.goal_radius_m = goal_radius_m
        self.time_limit_s = time_limit_s
        self.range_cap_m = range_cap_m
        self.progress_reward = progress_reward
        self.success_reward = success_reward
        self.failure_penalty = failure_penalty
        self.time_penalty = time_penalty
        self.jerk_penalty = jerk_penalty

    def bind(self, config: SimConfig, num_envs: int) -> None:
        self.observation_size = len(config.range_max_m) + 8
        self._counts_per_rad = np.array(config.wheel_counts_per_rad, np.float32)
        self._last_action = np.zeros((num_envs, 2), np.float32)
        self._start_s = np.zeros(num_envs, np.float32)
        self._distance = np.zeros(num_envs, np.float32)
        self._counts = np.zeros((num_envs, 2), np.float32)
        self._wheel_speed = np.zeros((num_envs, 2), np.float32)
        self._time_s = np.zeros(num_envs, np.float32)

    def reset(self, signals: Signals, mask: Mask) -> None:
        self._last_action[mask] = 0.0
        self._wheel_speed[mask] = 0.0
        self._counts[mask] = signals["wheel_counts"][mask]
        self._distance[mask] = true_goal_distance(signals)[mask]
        self._start_s[mask] = signals["time_s"][mask, 0]
        self._time_s[mask] = signals["time_s"][mask, 0]

    def observe(self, signals: Signals) -> Array:
        ranges = np.nan_to_num(signals["ranges_m"], nan=self.range_cap_m)
        distance, bearing = estimated_goal(signals)
        return np.column_stack(
            [
                np.minimum(ranges / self.range_cap_m, 1.0),
                np.minimum(distance / 2.0, 2.0),
                np.sin(bearing),
                np.cos(bearing),
                np.clip(signals["gyro_rad_s"][:, 1] / 4.0, -1.0, 1.0),
                np.clip(self._wheel_speed / 30.0, -1.0, 1.0),
                self._last_action,
            ]
        ).astype(np.float32)

    def step(self, signals: Signals, actions: Array) -> StepResult:
        time_s = signals["time_s"][:, 0]
        turned = (signals["wheel_counts"] - self._counts) / self._counts_per_rad
        # The motors are mirrored: the right one counts backward when driving forward.
        dt = np.maximum(time_s - self._time_s, 1e-3)[:, None]
        self._wheel_speed = turned * np.array([1.0, -1.0], np.float32) / dt
        self._counts = signals["wheel_counts"]
        self._time_s = time_s

        distance = true_goal_distance(signals)
        success = distance < self.goal_radius_m
        collision = (signals["collided"][:, 0] > 0) & ~success
        tipped = signals["true_up"][:, 0] < 0.7
        power_lost = signals["powered"][:, 0] == 0
        failed = (collision | tipped | power_lost) & ~success
        timeout = (time_s - self._start_s >= self.time_limit_s) & ~failed & ~success

        reward = (
            self.progress_reward * (self._distance - distance)
            + self.success_reward * success
            - self.failure_penalty * failed
            - self.time_penalty
            - self.jerk_penalty * np.square(actions - self._last_action).sum(axis=1)
        )
        self._distance = distance
        self._last_action = actions.copy()
        return StepResult(
            reward=reward.astype(np.float32),
            terminated=success | failed,
            truncated=timeout,
            outcome={
                "success": success,
                "collision": collision,
                "tipped": tipped & ~success,
                "power_lost": power_lost & ~success,
                "timeout": timeout,
            },
        )


def true_goal_distance(signals: Signals) -> Array:
    return np.linalg.norm(signals["goal"] - signals["true_position"][:, [0, 2]], axis=1)


def estimated_goal(signals: Signals) -> tuple[Array, Array]:
    """Distance and bearing (positive = left) of the goal, from odometry."""
    offset = signals["goal"] - signals["odometry"][:, :2]
    bearing = np.arctan2(-offset[:, 0], -offset[:, 1]) - signals["odometry"][:, 2]
    return np.linalg.norm(offset, axis=1), np.arctan2(np.sin(bearing), np.cos(bearing))
