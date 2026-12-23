"""Gymnasium environments over the simulator."""

import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium.vector import AutoresetMode, VectorEnv
from gymnasium.vector.utils import batch_space

from robots_gym import _sim
from robots_gym.capacity import cpu_share, cpu_threads
from robots_gym.config import WorldConfig
from robots_gym.rooms import GeneratedRoom
from robots_gym.scenarios import train_seed
from robots_gym.task import Array, GoalTask, Observation, Signals, Task, judge


def _action_space(config: _sim.SimConfig) -> gym.spaces.Box:
    return gym.spaces.Box(-1.0, 1.0, (config.action_size,), np.float32)


def _replace(old: Observation, new: Observation, mask: Array) -> Observation:
    """`new` where `mask` is true."""
    if isinstance(old, dict) and isinstance(new, dict):
        return {key: _replace_rows(old[key], new[key], mask) for key in old}
    assert not isinstance(old, dict) and not isinstance(new, dict)
    return _replace_rows(old, new, mask)


def _replace_rows(old: Array, new: Array, mask: Array) -> Array:
    return np.where(mask.reshape(-1, *[1] * (old.ndim - 1)), new, old)


def _first(observation: Observation) -> Observation:
    if isinstance(observation, dict):
        return {key: rows[0] for key, rows in observation.items()}
    return observation[0]


def _actions(actions: Any) -> Array:
    array = np.clip(np.asarray(actions, np.float32), -1.0, 1.0)
    if not np.isfinite(array).all():
        raise ValueError("an action is NaN")
    return array


class RobotVectorEnv(VectorEnv):
    """Many independent simulations, stepped in parallel.

    Finished environments restart within the same step; their last observation is in
    `info["final_obs"]` and why they ended in `info["outcome"]`.
    """

    metadata = {"autoreset_mode": AutoresetMode.SAME_STEP}

    def __init__(
        self,
        num_envs: int,
        world: WorldConfig | None = None,
        task: Task | None = None,
        threads: int = 0,
        train_only: bool = False,
    ) -> None:
        self.num_envs = num_envs
        self.train_only = train_only
        self.world = world or WorldConfig()
        self.task = task or GoalTask()
        self.sim_config = self.world.build()
        self.task.bind(self.sim_config, num_envs)
        self.single_observation_space = self.task.observation_space
        self.single_action_space = _action_space(self.sim_config)
        self.observation_space = batch_space(self.single_observation_space, num_envs)
        self.action_space = batch_space(self.single_action_space, num_envs)
        self._threads = threads or (cpu_threads() if cpu_share() < 1 else 0)
        self._sim: _sim.VecSim | None = None
        self._seeds = [np.random.default_rng(i) for i in range(num_envs)]
        self.episode_seeds: list[int] = []
        """The seed of the episode that each simulation is in now."""

    def _next_seed(self, env: int) -> int:
        if self.train_only:
            return train_seed(self._seeds[env])
        return int(self._seeds[env].integers(2**63))

    def reset(
        self, *, seed: int | Sequence[int | None] | None = None, options: dict | None = None
    ) -> tuple[Observation, dict[str, Any]]:
        """`options={"episode_seeds": [...]}` picks the exact arenas of the first episodes."""
        if isinstance(seed, int):
            children = np.random.SeedSequence(seed).spawn(self.num_envs)
            self._seeds = [np.random.default_rng(s) for s in children]
        elif seed is not None:
            for i, s in enumerate(seed):
                if s is not None:
                    self._seeds[i] = np.random.default_rng(s)
        episodes = (options or {}).get("episode_seeds")
        if episodes is None:
            episodes = [self._next_seed(i) for i in range(self.num_envs)]
        self.episode_seeds = [int(seed) for seed in episodes]
        if self._sim is None:
            self._sim = _sim.VecSim(self.sim_config, episodes, self._threads)
        else:
            self._sim.reset(list(enumerate(episodes)))
        signals = self._sim.signals()
        self.task.reset(signals, np.ones(self.num_envs, np.bool_))
        return self.task.observe(signals), {"signals": signals}

    def step(self, actions: Any) -> tuple[Observation, Array, Any, Any, dict[str, Any]]:
        if self._sim is None:
            raise RuntimeError("call reset() first")
        actions = _actions(actions)
        self._sim.step(actions)
        signals = self._sim.signals()
        result = judge(self.task, signals, actions)
        observation = self.task.observe(signals)
        info: dict[str, Any] = {"signals": signals, "outcome": result.outcome}
        done = result.terminated | result.truncated
        if done.any():
            info["final_obs"] = observation
            info["_final_obs"] = done
            episodes = [(int(i), self._next_seed(int(i))) for i in np.flatnonzero(done)]
            self._sim.reset(episodes, self.world.keep_wear)
            for i, episode in episodes:
                self.episode_seeds[i] = episode
            fresh = self._sim.signals()
            self.task.reset(fresh, done)
            observation = _replace(observation, self.task.observe(fresh), done)
        return observation, result.reward, result.terminated, result.truncated, info

    def reload_networks(self, changed: bool = False) -> list[tuple[Path, str | None]]:
        """See `SimConfig.reload_networks`."""
        return self.sim_config.reload_networks(changed)

    def room(self, index: int = 0) -> GeneratedRoom:
        """What is in the room of simulation `index` now, with `WorldConfig.room_type`."""
        if self._sim is None:
            raise RuntimeError("call reset() first")
        return GeneratedRoom(self._sim, index)

    def overlaps(
        self, index: int = 0, depth_m: float = 0.005
    ) -> list[tuple[str, str, float, bool]]:
        """Solid shapes of simulation `index` inside each other by more than `depth_m`."""
        if self._sim is None:
            raise RuntimeError("call reset() first")
        return self._sim.overlaps(index, depth_m)

    def penetrations(
        self, index: int = 0, tolerance_m: float = 0.001
    ) -> list[tuple[str, str, float, bool]]:
        """Like `overlaps`, and also the walls, steps and furniture that stand still."""
        if self._sim is None:
            raise RuntimeError("call reset() first")
        return self._sim.penetrations(index, tolerance_m)


class RobotEnv(gym.Env[Observation, Array]):
    """One simulation with the standard Gymnasium interface."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        world: WorldConfig | None = None,
        task: Task | None = None,
        render_mode: str | None = None,
    ) -> None:
        self.render_mode = render_mode
        self.world = world or WorldConfig()
        self.task = task or GoalTask()
        self._config = self.world.build()
        self.task.bind(self._config, 1)
        self.observation_space = self.task.observation_space
        self.action_space = _action_space(self._config)
        self._sim: _sim.VecSim | None = None

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Observation, dict[str, Any]]:
        super().reset(seed=seed)
        episode = int(self.np_random.integers(2**63))
        if self._sim is None:
            self._sim = _sim.VecSim(self._config, [episode], 1)
        else:
            self._sim.reset([(0, episode)], self.world.keep_wear and seed is None)
        signals = self._sim.signals()
        self.task.reset(signals, np.ones(1, np.bool_))
        return _first(self.task.observe(signals)), {}

    def step(self, action: Array) -> tuple[Observation, float, bool, bool, dict[str, Any]]:
        if self._sim is None:
            raise RuntimeError("call reset() first")
        actions = _actions(action)[None]
        self._sim.step(actions)
        signals = self._sim.signals()
        result = judge(self.task, signals, actions)
        outcome = {name: bool(mask[0]) for name, mask in result.outcome.items()}
        return (
            _first(self.task.observe(signals)),
            float(result.reward[0]),
            bool(result.terminated[0]),
            bool(result.truncated[0]),
            outcome,
        )

    def reload_networks(self, changed: bool = False) -> list[tuple[Path, str | None]]:
        """See `SimConfig.reload_networks`."""
        return self._config.reload_networks(changed)

    def room(self) -> GeneratedRoom:
        """What is in the room now, with `WorldConfig.room_type`."""
        if self._sim is None:
            raise RuntimeError("call reset() first")
        return GeneratedRoom(self._sim)

    def overlaps(self, depth_m: float = 0.005) -> list[tuple[str, str, float, bool]]:
        """Solid shapes inside each other by more than `depth_m`."""
        if self._sim is None:
            raise RuntimeError("call reset() first")
        return self._sim.overlaps(0, depth_m)

    def penetrations(self, tolerance_m: float = 0.001) -> list[tuple[str, str, float, bool]]:
        """Like `overlaps`, and also the walls, steps and furniture that stand still."""
        if self._sim is None:
            raise RuntimeError("call reset() first")
        return self._sim.penetrations(0, tolerance_m)


def view(
    policy: Callable[[Observation, bool], Array],
    world: WorldConfig | None = None,
    task: Task | None = None,
    seeds: Sequence[int] = (0,),
    reload_s: float | None = None,
) -> None:
    """Opens a window and runs one episode per seed.

    `policy(observations, is_first_step)` gets a batch of one. If it has a method `panels()`, the
    window shows what that returns: `None` for no change, or a list of (title, height × width × 3
    picture, marks), with marks of (left, top, right, bottom, label, wanted) as shares of it. A
    method `caption()` sets the text at the bottom of the window, or leaves it with `None`.

    With `reload_s`, the networks that the robot's own program runs are looked at that often, and
    read again when their files have changed.
    """
    world, task = world or WorldConfig(), task or GoalTask()
    config = world.build()
    task.bind(config, 1)
    action = np.zeros((1, config.action_size), np.float32)
    panels = getattr(policy, "panels", None)
    caption = getattr(policy, "caption", None)

    looked = time.monotonic()

    def decide(signals: Signals, first: bool) -> tuple[Array, bool, list | None, str | None]:
        nonlocal action, looked
        if reload_s is not None and time.monotonic() - looked >= reload_s:
            looked = time.monotonic()
            for file, refused in config.reload_networks(changed=True):
                print(
                    f"{file}: {refused}; kept the one before" if refused else f"{file}: read again"
                )
        done = False
        if first:
            task.reset(signals, np.ones(1, np.bool_))
        else:
            result = judge(task, signals, action)
            done = bool((result.terminated | result.truncated)[0])
        action = _actions(policy(task.observe(signals), first))
        return action, done, panels() if panels else None, caption() if caption else None

    _sim.view(config, list(seeds), decide)
