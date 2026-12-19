import gymnasium
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from robots_gym import RobotVectorEnv, WorldConfig, estimated_goal


def rollout(threads: int, steps: int = 60) -> list[np.ndarray]:
    env = RobotVectorEnv(4, threads=threads)
    observations = [env.reset(seed=1)[0]]
    rng = np.random.default_rng(0)
    for _ in range(steps):
        observations.append(env.step(rng.uniform(-1, 1, (4, 2)))[0])
    return observations


def test_follows_the_gymnasium_api() -> None:
    check_env(gymnasium.make("robots/Goal-v0").unwrapped, skip_render_check=True)


def test_same_seed_same_rollout_on_any_number_of_threads() -> None:
    np.testing.assert_array_equal(rollout(1), rollout(4))


def test_reused_world_matches_a_fresh_one() -> None:
    def episode(env: RobotVectorEnv) -> list[np.ndarray]:
        observations = [env.reset(seed=1, options={"episode_seeds": [7]})[0]]
        return observations + [env.step([[0.5, 0.2]])[0] for _ in range(40)]

    reused = RobotVectorEnv(1)
    reused.reset(seed=3)
    reused.step([[1.0, -0.5]])
    np.testing.assert_array_equal(episode(RobotVectorEnv(1)), episode(reused))


def test_impossible_goal_is_an_error() -> None:
    with pytest.raises(ValueError, match="no room for a goal"):
        RobotVectorEnv(1, WorldConfig(goal_distance_m=(9.0, 10.0))).reset(seed=0)


def test_drives_straight_and_knows_where_it_is() -> None:
    env = RobotVectorEnv(8, WorldConfig(obstacles=0, arena_size_m=8.0))
    start = env.reset(seed=0)[1]["signals"]["true_position"]
    signals = {}
    for _ in range(40):
        signals = env.step(np.tile([0.6, 0.0], (8, 1)))[4]["signals"]
    moved = np.linalg.norm(signals["true_position"] - start, axis=1)
    assert (moved > 0.6).all(), moved
    error = signals["odometry"][:, :2] - signals["true_position"][:, [0, 2]]
    assert np.abs(error).max() < 0.1


def test_steering_towards_the_goal_reaches_it() -> None:
    env = RobotVectorEnv(16, WorldConfig(obstacles=0))
    signals = env.reset(seed=0)[1]["signals"]
    reached = np.zeros(16, bool)
    for _ in range(400):
        _, bearing = estimated_goal(signals)
        throttle = np.where(np.abs(bearing) < 0.5, 0.6, 0.0)
        info = env.step(np.column_stack([throttle, np.clip(-2 * bearing, -1, 1)]))[4]
        signals = info["signals"]
        reached |= info["outcome"]["success"]
    assert reached.mean() > 0.9


def test_bigger_model_runs_hotter_and_slower() -> None:
    def computer(macs: float) -> tuple[float, float]:
        env = RobotVectorEnv(1, WorldConfig(macs=macs, ambient_c=(25, 25)))
        env.reset(seed=0)
        signals = env.step(np.zeros((1, 2)))[4]["signals"]
        return float(signals["computer_c"][0, 0]), float(signals["computer_latency_s"][0, 0])

    small, large = computer(1e4), computer(1e9)
    assert large[0] > small[0] + 10
    assert large[1] > 0.1 > 0.01 > small[1]
