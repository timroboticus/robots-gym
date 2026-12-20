"""What a robot should learn: observations, rewards and when an episode ends.

Tasks work on whole batches: every array has one row per environment.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from robots_gym._sim import SimConfig

Array = NDArray[Any]
Observation = Array | dict[str, Array]
Mask = NDArray[np.bool_]
Signals = dict[str, Array]


@dataclass
class StepResult:
    """What `Task.step` returns: arrays with one number per environment, of shape (N,)."""

    reward: Array
    terminated: Mask
    truncated: Mask
    outcome: dict[str, Mask]
    """Why episodes ended, by name."""


class Task(ABC):
    """Subclass this to define your own task.

    Every signal is an array of shape (N, width), also those with a single number per environment:
    `signals["time_s"][:, 0]` has shape (N,).

    `observe` must only use what the robot can know: the sensor signals and `odometry`. The
    `true_*` signals, `collided` and `goal` relative to the true pose are for `step`.
    """

    observation_size: int
    """How many numbers `observe` returns per environment. Set it in `bind`."""

    @property
    def observation_space(self) -> gym.spaces.Space:
        """Of one environment. Override it when `observe` returns more than one row of numbers."""
        if not hasattr(self, "observation_size"):
            raise TypeError(f"{type(self).__name__}.bind must set self.observation_size")
        return gym.spaces.Box(-np.inf, np.inf, (self.observation_size,), np.float32)

    @abstractmethod
    def bind(self, config: SimConfig, num_envs: int) -> None:
        """Called once, before the first episode."""

    @abstractmethod
    def reset(self, signals: Signals, mask: Mask) -> None:
        """New episodes started where `mask` is true."""

    @abstractmethod
    def observe(self, signals: Signals) -> Observation:
        """Policy inputs, scaled to about [-1, 1]."""

    @abstractmethod
    def step(self, signals: Signals, actions: Array) -> StepResult:
        """Judges the state that `actions` led to."""


class GoalTask(Task):
    """Drive to a point without touching anything.

    The robot is told where the goal is relative to where it starts, and finds its way by odometry
    and range sensors.

    `damage_penalty` is the price of one whole part or link, so half of it for damage of 0.5. With
    `end_on_collision=False` an episode goes on after touching something.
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
        damage_penalty: float = 0.0,
        end_on_collision: bool = True,
    ) -> None:
        self.damage_penalty = damage_penalty
        self.end_on_collision = end_on_collision
        self.goal_radius_m = goal_radius_m
        self.time_limit_s = time_limit_s
        self.range_cap_m = range_cap_m
        self.progress_reward = progress_reward
        self.success_reward = success_reward
        self.failure_penalty = failure_penalty
        self.time_penalty = time_penalty
        self.jerk_penalty = jerk_penalty

    def bind(self, config: SimConfig, num_envs: int) -> None:
        if config.wheel_counts_per_rad is None:
            raise ValueError("this task needs a robot on wheels")
        self.observation_size = len(config.range_max_m) + 6 + config.action_size
        self._counts_per_rad = np.array(config.wheel_counts_per_rad, np.float32)
        self._can_break = config.damage
        self._last_action = np.zeros((num_envs, config.action_size), np.float32)
        self._start_s = np.zeros(num_envs, np.float32)
        self._distance = np.zeros(num_envs, np.float32)
        self._counts = np.zeros((num_envs, 2), np.float32)
        self._wheel_speed = np.zeros((num_envs, 2), np.float32)
        self._time_s = np.zeros(num_envs, np.float32)

    def _true_distance(self, signals: Signals) -> Array:
        return true_goal_distance(signals)

    def reset(self, signals: Signals, mask: Mask) -> None:
        self._last_action[mask] = 0.0
        self._wheel_speed[mask] = 0.0
        self._counts[mask] = signals["wheel_counts"][mask]
        self._distance[mask] = self._true_distance(signals)[mask]
        self._start_s[mask] = signals["time_s"][mask, 0]
        self._time_s[mask] = signals["time_s"][mask, 0]

    def observe(self, signals: Signals) -> Observation:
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
        dt = np.maximum(time_s - self._time_s, 1e-3)[:, None]
        self._wheel_speed = turned / dt
        self._counts = signals["wheel_counts"]
        self._time_s = time_s

        distance = self._true_distance(signals)
        success = distance < self.goal_radius_m
        collision = (signals["collided"][:, 0] > 0) & ~success
        tipped = signals["true_up"][:, 0] < 0.7
        power_lost = signals["powered"][:, 0] == 0
        broken = (signals["true_broken"][:, 0] > 0) & self._can_break & ~success
        ends = collision if self.end_on_collision else np.zeros_like(collision)
        failed = (ends | tipped | power_lost | broken) & ~success
        timeout = (time_s - self._start_s >= self.time_limit_s) & ~failed & ~success

        reward = (
            self.progress_reward * (self._distance - distance)
            + self.success_reward * success
            - self.failure_penalty * failed
            - self.time_penalty
            - self.jerk_penalty * np.square(actions - self._last_action).sum(axis=1)
        )
        if self.damage_penalty:
            reward -= self.damage_penalty * signals["true_harm"].sum(axis=1)
        self._distance = distance
        self._last_action = actions.copy()
        return StepResult(
            reward=reward.astype(np.float32),
            terminated=success | failed,
            truncated=timeout,
            outcome={
                "success": success,
                "collision": ends,
                "tipped": tipped & ~success,
                "power_lost": power_lost & ~success,
                "timeout": timeout,
            }
            | ({"broken": broken} if self._can_break else {}),
        )


def judge(task: Task, signals: Signals, actions: Array) -> StepResult:
    """`task.step`, checked: an array of shape (N, 1) would silently broadcast to (N, N)."""
    result = task.step(signals, actions)
    arrays = {"reward": result.reward, "terminated": result.terminated}
    arrays |= {"truncated": result.truncated}
    arrays |= {f"outcome[{name!r}]": mask for name, mask in result.outcome.items()}
    for name, array in arrays.items():
        if np.shape(array) != (len(actions),):
            raise ValueError(
                f"{type(task).__name__}.step returned {name} with shape {np.shape(array)} instead "
                f"of ({len(actions)},); signals have a column axis, so use signals[...][:, 0]"
            )
    return result


def true_goal_distance(signals: Signals) -> Array:
    return np.linalg.norm(signals["goal"] - signals["true_position"][:, [0, 2]], axis=1)


class FindTask(GoalTask):
    """Find the red post at the goal by sight and drive up to it without touching anything else.

    The robot gets its camera's newest picture, how fast it turns and its last action. Nothing
    tells it where the post is. Needs a robot with a camera, and `WorldConfig(marker=True)`.
    """

    def __init__(
        self, goal_radius_m: float = 0.35, time_limit_s: float = 40.0, **rewards: Any
    ) -> None:
        super().__init__(goal_radius_m=goal_radius_m, time_limit_s=time_limit_s, **rewards)

    def bind(self, config: SimConfig, num_envs: int) -> None:
        super().bind(config, num_envs)
        if config.picture_shape is None:
            raise ValueError("FindTask needs a robot with a camera, such as ROVER_CAM")
        if not config.marker:
            raise ValueError("FindTask needs WorldConfig(marker=True)")
        self._picture_shape = config.picture_shape
        self.observation_size = 3 + config.action_size

    @property
    def observation_space(self) -> gym.spaces.Space:
        return gym.spaces.Dict(
            {
                "image": gym.spaces.Box(0, 255, (*self._picture_shape, 3), np.uint8),
                "state": gym.spaces.Box(-1.0, 1.0, (self.observation_size,), np.float32),
            }
        )

    def observe(self, signals: Signals) -> Observation:
        state = [
            np.clip(signals["gyro_rad_s"][:, 1] / 4.0, -1.0, 1.0),
            np.clip(self._wheel_speed / 30.0, -1.0, 1.0),
            self._last_action,
        ]
        return {
            "image": signals["images"],
            "state": np.column_stack(state).astype(np.float32),
        }


class ObjectTask(GoalTask):
    """Find an object of the kind `WorldConfig.target` in a furnished room and drive up to it
    without touching anything else.

    The robot gets its newest picture, and the numbers of the pictures that its vision model is
    working on and has finished: a detector may use what it saw in a picture only once that
    picture is `seen`.
    """

    _CLOCKS = ("time_s", "picture", "picture_s", "looking_at", "seen")

    def __init__(
        self, goal_radius_m: float = 0.4, time_limit_s: float = 90.0, **rewards: Any
    ) -> None:
        super().__init__(goal_radius_m=goal_radius_m, time_limit_s=time_limit_s, **rewards)

    def bind(self, config: SimConfig, num_envs: int) -> None:
        super().bind(config, num_envs)
        if config.picture_shape is None or not config.furnished:
            raise ValueError("ObjectTask needs a camera and WorldConfig(furnished=True)")
        self._picture_shape = config.picture_shape
        self._ranges = len(config.range_max_m)

    @property
    def observation_space(self) -> gym.spaces.Space:
        def numbers(count: int) -> gym.spaces.Box:
            return gym.spaces.Box(-np.inf, np.inf, (count,), np.float32)

        return gym.spaces.Dict(
            {
                "image": gym.spaces.Box(0, 255, (*self._picture_shape, 3), np.uint8),
                "ranges_m": numbers(self._ranges),
                **{name: numbers(3) for name in ("gyro_rad_s", "accel_mps2", "odometry")},
                **{name: numbers(1) for name in self._CLOCKS},
            }
        )

    def _true_distance(self, signals: Signals) -> Array:
        return signals["true_distance_m"][:, 0]

    def observe(self, signals: Signals) -> Observation:
        names = ("gyro_rad_s", "accel_mps2", "odometry", *self._CLOCKS)
        return {
            "image": signals["images"],
            # Nothing within reach counts as infinitely far.
            "ranges_m": np.nan_to_num(signals["ranges_m"], nan=np.inf),
            **{name: signals[name] for name in names},
        }


def estimated_goal(signals: Signals) -> tuple[Array, Array]:
    """Distance and bearing (positive = left) of the goal, from odometry."""
    offset = signals["goal"] - signals["odometry"][:, :2]
    bearing = np.arctan2(-offset[:, 0], -offset[:, 1]) - signals["odometry"][:, 2]
    return np.linalg.norm(offset, axis=1), np.arctan2(np.sin(bearing), np.cos(bearing))
