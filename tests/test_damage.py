from typing import Any

import numpy as np
import pytest

from robots_gym import SO101, GoalTask, LifeMeter, RobotVectorEnv, WorldConfig
from robots_gym._sim import VecSim
from robots_gym.arm import ReachTask


def rollout(world: WorldConfig, threads: int, task: GoalTask | None = None) -> list[Any]:
    env = RobotVectorEnv(4, world, task or GoalTask(time_limit_s=1.0), threads)
    rows = [env.reset(seed=1)[1]["signals"]["true_damage"]]
    rng = np.random.default_rng(0)
    for _ in range(50):
        rows.append(env.step(rng.uniform(-1, 1, (4, 2)))[4]["signals"]["true_damage"])
    return rows


def test_wear_carries_over_and_repeats_on_any_number_of_threads() -> None:
    world = WorldConfig(damage=True, wear=(0.1, 0.5), keep_wear=True)
    rows = rollout(world, 1)
    np.testing.assert_array_equal(rows, rollout(world, 4))
    assert (np.diff(rows, axis=0) >= 0).all()
    assert rows[0].min() >= 0.1

    renewed = rollout(WorldConfig(damage=True, wear=(0.1, 0.5)), 1)
    assert (np.diff(renewed, axis=0) < 0).any()


def test_broken_parts_stay_dark() -> None:
    config = WorldConfig(damage=True, broken=(1, 3)).build()
    signals = VecSim(config, list(range(6))).signals()
    broken = (signals["true_damage"] >= 1).sum(axis=1)
    assert broken.min() >= 1 and broken.max() <= 3
    assert not signals["true_broken"].any()
    front = config.health_names.index("front_tof")
    dark = signals["true_damage"][:, front] >= 1
    assert dark.any() and np.isnan(signals["ranges_m"][dark, 0]).all()


def test_wear_needs_damage() -> None:
    with pytest.raises(ValueError, match="damage=True"):
        WorldConfig(wear=(0.1, 0.2)).build()


def test_damage_costs_reward() -> None:
    def reward(penalty: float) -> Any:
        env = RobotVectorEnv(1, task=GoalTask(damage_penalty=penalty))
        env.reset(seed=1)
        return sum(env.step([[1.0, 0.0]])[1][0] for _ in range(10))

    assert reward(1e6) < reward(0.0)


def test_a_servo_tells_its_temperature() -> None:
    config = WorldConfig(SO101).build()
    assert dict(config.columns)["joint_temperatures_c"] == config.action_size
    assert dict(WorldConfig().build().columns)["joint_temperatures_c"] == 0


@pytest.mark.parametrize("robot", [WorldConfig().robot, SO101])
def test_the_weakest_part_comes_first(robot: Any) -> None:
    config = WorldConfig(robot).build()
    sim = VecSim(config, [0, 1])
    meter = LifeMeter(config, control_hz=20)
    for _ in range(40):
        sim.step(np.full((2, config.action_size), 0.5, np.float32))
        meter.add(sim.signals())
    parts = meter.parts()
    assert len(parts) == len(config.health_names)
    assert 0 < parts[0].hours <= parts[-1].hours
    assert meter.hours == pytest.approx(4 / 3600, rel=0.01)


def test_named_parts_are_broken() -> None:
    world = WorldConfig(damage=True, broken_parts=("left_sonar",))
    damage = VecSim(world.build(), [0, 1]).signals()["true_damage"]
    broken = [name == "left_sonar" for name in world.build().health_names]
    np.testing.assert_array_equal(damage >= 1, [broken, broken])
    with pytest.raises(ValueError, match="there is no `x`"):
        WorldConfig(damage=True, broken_parts=("x",)).build()


def test_reaching_ends_when_a_joint_goes_silent() -> None:
    world = WorldConfig(SO101, damage=True, broken_parts=("elbow_flex drive",))
    env = RobotVectorEnv(2, world, ReachTask())
    env.reset(seed=0)
    _, reward, terminated, _, info = env.step(np.zeros((2, 6), np.float32))
    assert np.isfinite(reward).all() and terminated.all() and info["outcome"]["broken"].all()
