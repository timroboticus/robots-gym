"""Episodes saved to files, loaded, and run again."""

import dataclasses
import json
from collections.abc import Sequence
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
from gymnasium.vector import VectorWrapper

from robots_gym import _sim
from robots_gym.config import ROBOTS, WorldConfig
from robots_gym.env import RobotVectorEnv
from robots_gym.task import Array, Observation


@dataclass(frozen=True)
class Episode:
    """One episode of one simulation, of T actions."""

    world: dict[str, Any]
    """The settings of `WorldConfig`, by name."""
    task: str
    """The name of the task's class."""
    seed: int
    observations: Observation
    """T + 1 rows: what the policy saw before each action, and at the end."""
    actions: Array
    rewards: Array
    signals: dict[str, Array]
    """The signals that the recorder was told to keep, after each action: T rows."""
    outcome: tuple[str, ...]
    """Why it ended, as in `info["outcome"]`."""
    replayable: bool
    """False if the robot came worn from the episode before (`keep_wear`)."""
    version: str
    """Of robots-gym. Another version may simulate differently."""


class Recorder(VectorWrapper):
    """A `RobotVectorEnv` that writes every finished episode to `folder`, as `<seed>.npz`.

    `signals` names the signals to keep, which `replay` compares. `only` keeps the episodes with
    that outcome, such as `"success"`. `saved` lists the files written.
    """

    def __init__(
        self,
        env: RobotVectorEnv,
        folder: str | Path,
        signals: Sequence[str] = ("true_position", "joint_angles_rad"),
        only: str | None = None,
    ) -> None:
        super().__init__(env)
        self._env = env
        self.sim_config = env.sim_config
        self._folder = Path(folder)
        self._folder.mkdir(parents=True, exist_ok=True)
        self._names = tuple(signals)
        self._only = only
        self._world = json.dumps(dataclasses.asdict(env.world), default=str)
        self._seeds: list[int] = []
        self._fresh: list[bool] = []
        self._rows: list[list[tuple]] = []
        self._first: list[Any] = []
        self.saved: list[Path] = []

    def reset(
        self, *, seed: int | Sequence[int | None] | None = None, options: dict | None = None
    ) -> tuple[Observation, dict[str, Any]]:
        observation, info = self._env.reset(seed=seed, options=options)
        count = self._env.num_envs
        self._seeds = list(self._env.episode_seeds)
        self._fresh = [True] * count
        self._rows = [[] for _ in range(count)]
        self._first = [_row(observation, i) for i in range(count)]
        return observation, info

    def step(self, actions: Any) -> tuple[Observation, Array, Any, Any, dict[str, Any]]:
        observation, reward, terminated, truncated, info = self._env.step(actions)
        actions = np.clip(np.asarray(actions, np.float32), -1.0, 1.0)
        kept = [info["signals"][name] for name in self._names]
        done = terminated | truncated
        for i in range(self._env.num_envs):
            seen = _row(info["final_obs"] if done[i] else observation, i)
            row = (actions[i].copy(), reward[i], seen, [signal[i].copy() for signal in kept])
            self._rows[i].append(row)
            if done[i]:
                outcome = [name for name, mask in info["outcome"].items() if mask[i]]
                if self._only is None or self._only in outcome:
                    self._save(i, outcome)
                self._seeds[i] = self._env.episode_seeds[i]
                self._fresh[i] = not self._env.world.keep_wear
                self._rows[i] = []
                self._first[i] = _row(observation, i)
        return observation, reward, terminated, truncated, info

    def _save(self, i: int, outcome: list[str]) -> None:
        rows = self._rows[i]
        seen = [self._first[i]] + [row[2] for row in rows]
        arrays: dict[str, Any] = {
            "actions": np.array([row[0] for row in rows]),
            "rewards": np.array([row[1] for row in rows]),
        }
        if isinstance(seen[0], dict):
            for key in seen[0]:
                arrays[f"observations/{key}"] = np.array([one[key] for one in seen])
        else:
            arrays["observations"] = np.array(seen)
        for at, name in enumerate(self._names):
            arrays[f"signals/{name}"] = np.array([row[3][at] for row in rows])
        about = {
            "world": json.loads(self._world),
            "task": type(self._env.task).__name__,
            "seed": self._seeds[i],
            "outcome": outcome,
            "replayable": self._fresh[i],
            "version": version("robots-gym"),
        }
        path = self._folder / f"{self._seeds[i]}.npz"
        again = 1
        while path.exists():
            again += 1
            path = self._folder / f"{self._seeds[i]}-{again}.npz"
        np.savez_compressed(path, about=np.array(json.dumps(about)), **arrays)
        self.saved.append(path)


def _row(observation: Observation, i: int) -> Any:
    if isinstance(observation, dict):
        return {key: rows[i].copy() for key, rows in observation.items()}
    return observation[i].copy()


def load_episode(path: str | Path) -> Episode:
    """One file of a `Recorder`."""
    with np.load(path) as file:
        about = json.loads(str(file["about"]))
        signals = {key[8:]: file[key] for key in file.files if key.startswith("signals/")}
        seen = {key[13:]: file[key] for key in file.files if key.startswith("observations/")}
        observations = seen or file["observations"]
        return Episode(
            world=about["world"],
            task=about["task"],
            seed=about["seed"],
            observations=observations,
            actions=file["actions"],
            rewards=file["rewards"],
            signals=signals,
            outcome=tuple(about["outcome"]),
            replayable=about["replayable"],
            version=about["version"],
        )


def load(folder: str | Path) -> list[Episode]:
    """Every episode in a folder, in the order of the files' names."""
    return [load_episode(path) for path in sorted(Path(folder).glob("*.npz"))]


def world_of(episode: Episode) -> WorldConfig:
    """The world that an episode was recorded in. A robot file that is not where it was is looked
    for among the robots that come with robots-gym."""
    settings: dict[str, Any] = {
        name: tuple(value) if isinstance(value, list) else value
        for name, value in episode.world.items()
    }
    robot = Path(settings["robot"])
    settings["robot"] = robot if robot.exists() else ROBOTS / robot.name
    return WorldConfig(**settings)


def replay(episode: Episode, world: WorldConfig | None = None, threads: int = 1) -> int | None:
    """Runs the actions of an episode again on its seed, in its own world or in `world`.

    Returns the first step after which a recorded signal differs, or `None` if all are the same,
    bit for bit.
    """
    if not episode.replayable:
        raise ValueError("the robot of this episode came worn from the one before (keep_wear)")
    if not episode.signals:
        raise ValueError("this episode was recorded without signals to compare")
    sim = _sim.VecSim((world or world_of(episode)).build(), [episode.seed], threads)
    for step, action in enumerate(episode.actions):
        sim.step(action[None])
        now = sim.signals()
        for name, rows in episode.signals.items():
            if not np.array_equal(now[name][0], rows[step], equal_nan=rows.dtype.kind == "f"):
                return step
    return None


class Replayed:
    """A policy that gives the actions of an episode again, for
    `view(Replayed(episode), world_of(episode), task, [episode.seed])`. After the last one it
    repeats it."""

    def __init__(self, episode: Episode) -> None:
        self._actions = episode.actions
        self._step = 0

    def __call__(self, observation: Observation, first: bool) -> Array:
        if first:
            self._step = 0
        action = self._actions[min(self._step, len(self._actions) - 1)]
        self._step += 1
        return action[None]
