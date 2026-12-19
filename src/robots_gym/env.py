"""Gymnasium environments over the simulator."""

from collections.abc import Callable, Sequence
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium.vector import AutoresetMode, VectorEnv
from gymnasium.vector.utils import batch_space

from robots_gym import _sim
from robots_gym.config import WorldConfig
from robots_gym.task import Array, GoalTask, Signals, Task


def _spaces(task: Task, config: _sim.SimConfig) -> tuple[gym.spaces.Box, gym.spaces.Box]:
    observation = gym.spaces.Box(-np.inf, np.inf, (task.observation_size,), np.float32)
    return observation, gym.spaces.Box(-1.0, 1.0, (config.action_size,), np.float32)


def _actions(actions: Any) -> Array:
    return np.clip(np.asarray(actions, np.float32), -1.0, 1.0)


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
    ) -> None:
        self.num_envs = num_envs
        self.world = world or WorldConfig()
        self.task = task or GoalTask()
        self.sim_config = self.world.build()
        self.task.bind(self.sim_config, num_envs)
        self.single_observation_space, self.single_action_space = _spaces(
            self.task, self.sim_config
        )
        self.observation_space = batch_space(self.single_observation_space, num_envs)
        self.action_space = batch_space(self.single_action_space, num_envs)
        self._threads = threads
        self._sim: _sim.VecSim | None = None
        self._seeds = [np.random.default_rng(i) for i in range(num_envs)]

    def _next_seed(self, env: int) -> int:
        return int(self._seeds[env].integers(2**63))

    def reset(
        self, *, seed: int | Sequence[int | None] | None = None, options: dict | None = None
    ) -> tuple[Array, dict[str, Any]]:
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
        if self._sim is None:
            self._sim = _sim.VecSim(self.sim_config, episodes, self._threads)
        else:
            self._sim.reset(list(enumerate(episodes)))
        signals = self._sim.signals()
        self.task.reset(signals, np.ones(self.num_envs, np.bool_))
        return self.task.observe(signals), {"signals": signals}

    def step(self, actions: Any) -> tuple[Array, Array, Any, Any, dict[str, Any]]:
        if self._sim is None:
            raise RuntimeError("call reset() first")
        actions = _actions(actions)
        self._sim.step(actions)
        signals = self._sim.signals()
        result = self.task.step(signals, actions)
        observation = self.task.observe(signals)
        info: dict[str, Any] = {"signals": signals, "outcome": result.outcome}
        done = result.terminated | result.truncated
        if done.any():
            info["final_obs"] = observation
            info["_final_obs"] = done
            self._sim.reset([(int(i), self._next_seed(int(i))) for i in np.flatnonzero(done)])
            fresh = self._sim.signals()
            self.task.reset(fresh, done)
            observation = np.where(done[:, None], self.task.observe(fresh), observation)
        return observation, result.reward, result.terminated, result.truncated, info


class RobotEnv(gym.Env[Array, Array]):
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
        self.observation_space, self.action_space = _spaces(self.task, self._config)
        self._sim: _sim.VecSim | None = None

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Array, dict[str, Any]]:
        super().reset(seed=seed)
        episode = int(self.np_random.integers(2**63))
        if self._sim is None:
            self._sim = _sim.VecSim(self._config, [episode], 1)
        else:
            self._sim.reset([(0, episode)])
        signals = self._sim.signals()
        self.task.reset(signals, np.ones(1, np.bool_))
        return self.task.observe(signals)[0], {}

    def step(self, action: Array) -> tuple[Array, float, bool, bool, dict[str, Any]]:
        if self._sim is None:
            raise RuntimeError("call reset() first")
        actions = _actions(action)[None]
        self._sim.step(actions)
        signals = self._sim.signals()
        result = self.task.step(signals, actions)
        outcome = {name: bool(mask[0]) for name, mask in result.outcome.items()}
        return (
            self.task.observe(signals)[0],
            float(result.reward[0]),
            bool(result.terminated[0]),
            bool(result.truncated[0]),
            outcome,
        )


def view(
    policy: Callable[[Array, bool], Array],
    world: WorldConfig | None = None,
    task: Task | None = None,
    seeds: Sequence[int] = (0,),
) -> None:
    """Opens a window and runs one episode per seed.

    `policy(observations, is_first_step)` gets a batch of one.
    """
    world, task = world or WorldConfig(), task or GoalTask()
    config = world.build()
    task.bind(config, 1)
    action = np.zeros((1, config.action_size), np.float32)

    def decide(signals: Signals, first: bool) -> tuple[Array, bool]:
        nonlocal action
        done = False
        if first:
            task.reset(signals, np.ones(1, np.bool_))
        else:
            result = task.step(signals, action)
            done = bool((result.terminated | result.truncated)[0])
        action = _actions(policy(task.observe(signals), first))
        return action, done

    _sim.view(config, list(seeds), decide)
