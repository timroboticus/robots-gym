from pathlib import Path

import numpy as np
import pytest

from robots_gym import SO101, PickRule, PickTask, Recorder, RobotVectorEnv, WorldConfig
from robots_gym.record import Episode, load, replay, world_of


def drive(folder: Path, threads: int = 1) -> list[Episode]:
    env = Recorder(RobotVectorEnv(4, threads=threads), folder)
    env.reset(seed=1)
    rng = np.random.default_rng(0)
    while len(env.saved) < 6:
        env.step(rng.uniform(-1, 1, (4, 2)))
    return load(folder)


def test_an_episode_comes_back_as_it_was_saved(tmp_path: Path) -> None:
    episodes = drive(tmp_path)
    assert len(episodes) == 6
    for episode in episodes:
        steps = len(episode.actions)
        assert steps > 0 and episode.outcome and episode.replayable
        assert len(episode.rewards) == len(episode.signals["true_position"]) == steps
        assert isinstance(episode.observations, np.ndarray)
        assert len(episode.observations) == steps + 1
        assert world_of(episode) == WorldConfig()


def test_recording_changes_nothing(tmp_path: Path) -> None:
    def rollout(env: RobotVectorEnv | Recorder) -> list:
        seen = [env.reset(seed=1)[0]]
        rng = np.random.default_rng(0)
        return seen + [env.step(rng.uniform(-1, 1, (4, 2)))[0] for _ in range(60)]

    plain = rollout(RobotVectorEnv(4))
    np.testing.assert_array_equal(plain, rollout(Recorder(RobotVectorEnv(4), tmp_path)))


@pytest.mark.parametrize("threads", [1, 4])
def test_a_replay_is_the_same_bit_for_bit(tmp_path: Path, threads: int) -> None:
    for episode in drive(tmp_path, threads=4):
        assert replay(episode, threads=threads) is None


def test_a_replay_finds_a_changed_action(tmp_path: Path) -> None:
    episode = max(drive(tmp_path), key=lambda episode: len(episode.actions))
    episode.actions[3] = -episode.actions[3]
    step = replay(episode)
    assert step is not None and 3 <= step < 6


def test_an_arm_that_picks_is_replayed(tmp_path: Path) -> None:
    world = WorldConfig(robot=SO101, thing="block")
    env = Recorder(RobotVectorEnv(2, world, PickTask()), tmp_path, signals=("true_thing_m",))
    _, info = env.reset(options={"episode_seeds": [3, 4]})
    rule = PickRule(env.sim_config)
    first = np.ones(2, np.bool_)
    while len(env.saved) < 2:
        _, _, terminated, truncated, info = env.step(rule(info["signals"], first))
        first = terminated | truncated
    episodes = load(tmp_path)
    assert {episode.seed for episode in episodes} >= {3, 4}
    for episode in episodes:
        assert episode.task == "PickTask"
        assert replay(episode) is None
