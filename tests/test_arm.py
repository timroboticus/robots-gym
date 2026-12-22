import os
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from robots_gym import SO101, ArmPolicy, PickRule, PickTask, ReachTask, RobotVectorEnv, WorldConfig
from robots_gym._sim import SimConfig, VecSim

REACH = WorldConfig(robot=SO101)
PICK = WorldConfig(robot=SO101, thing="block")


@pytest.fixture(scope="module")
def arm() -> SimConfig:
    return PICK.build()


def actions(config: SimConfig, angles: Any) -> Any:
    return np.array([config.arm_action(row) for row in angles], np.float32)


def test_rests_at_its_start_and_nothing_moves(arm: SimConfig) -> None:
    sim = VecSim(arm, [1, 2])
    before = sim.signals()
    rest = arm.rest_action
    assert rest is not None
    for _ in range(40):
        sim.step(np.array([rest, rest], np.float32))
    after = sim.signals()
    off = after["joint_angles_rad"] - arm.arm_angles(rest)
    assert np.abs(off).max() < np.deg2rad(2)
    np.testing.assert_allclose(after["true_thing_m"], before["true_thing_m"], atol=1e-4)
    assert (after["collided"] == 0).all() and (after["powered"] == 1).all()


def test_every_joint_goes_where_it_is_told(arm: SimConfig) -> None:
    rest = arm.rest_action
    assert rest is not None
    wanted = np.tile(arm.arm_angles(rest), (6, 1))
    wanted[np.arange(6), np.arange(6)] += [0.5, 0.3, -0.5, -0.5, 1.0, 0.5]
    sim = VecSim(arm, [1] * 6)
    for _ in range(40):
        sim.step(actions(arm, wanted))
    np.testing.assert_allclose(sim.signals()["joint_angles_rad"], wanted, atol=0.06)


def test_the_hand_reaches_a_place_and_points_as_told(arm: SimConfig) -> None:
    rest = arm.rest_action
    assert rest is not None
    down, across = [0.0, -1.0, 0.0], [0.6, 0.0, -0.8]
    for at in ([0.1, 0.03, -0.15], [-0.15, 0.03, -0.1], [0.0, 0.05, -0.25]):
        hand = arm.arm_hand(arm.reach(arm.arm_angles(rest), at, down, across)[0])
        np.testing.assert_allclose(hand[0], at, atol=1e-3)
        np.testing.assert_allclose(hand[1:], [down, across], atol=5e-3)
    # Too high to still point down: its place counts.
    at = [0.0, 0.2, -0.2]
    hand = arm.arm_hand(arm.reach(arm.arm_angles(rest), at, down)[0])
    np.testing.assert_allclose(hand[0], at, atol=1e-3)
    # Around the base without rolling the hand.
    angles = arm.arm_angles(rest)
    for side in np.linspace(-1, 1, 20):
        at = [0.2 * np.sin(side), 0.03, -0.2 * np.cos(side)]
        angles = arm.reach(angles, at, down)[0]
        np.testing.assert_allclose(arm.arm_hand(angles)[0], at, atol=1e-3)
    assert angles[4] == arm.arm_angles(rest)[4]


def test_reach_keeps_off_the_ends_tries_more_starts_and_may_close_either_way(
    arm: SimConfig,
) -> None:
    low, high = (np.array(arm.arm_angles([end] * 6)) for end in (-1.0, 1.0))
    wanted = low + (high - low) * np.array([0.3, 0.6, 0.4, 0.7, 0.5, 0.5])
    at, points, across = arm.arm_hand(wanted.tolist())
    rest = arm.arm_angles(arm.rest_action or [])
    angles, off = arm.reach(
        rest, at, points, (-np.array(across)).tolist(), margin_rad=0.2, either_way=True
    )
    assert off < 1e-3
    assert np.minimum(angles - low, high - angles)[:5].min() > 0.2 - 1e-4
    assert abs(np.dot(arm.arm_hand(angles)[2], across)) > 0.99
    stuck = low.tolist()
    _, alone = arm.reach(stuck, [0.0, 0.05, -0.25], [0.0, -1.0, 0.0])
    _, helped = arm.reach(stuck, [0.0, 0.05, -0.25], [0.0, -1.0, 0.0], starts=[rest])
    assert helped < 1e-3 < 0.01 < alone


def test_same_seed_same_rollout_on_any_number_of_threads() -> None:
    def rollout(threads: int) -> list[Any]:
        env = RobotVectorEnv(4, REACH, ReachTask(), threads)
        observations = [env.reset(seed=1)[0]]
        rng = np.random.default_rng(0)
        for _ in range(40):
            observations.append(env.step(rng.uniform(-1, 1, (4, 6)))[0])
        return observations

    np.testing.assert_array_equal(rollout(1), rollout(4))


def test_the_goal_of_reaching_can_be_reached() -> None:
    env = RobotVectorEnv(8, REACH, ReachTask())
    _, info = env.reset(options={"episode_seeds": list(range(8))})
    config = env.sim_config
    angles = np.tile(config.arm_angles(config.rest_action or []), (8, 1))
    aim = info["signals"]["goal_m"].astype(float)
    outcome, done = {}, np.zeros(8, np.bool_)
    for _ in range(8 * 20):
        signals = info["signals"]
        # It gives way under its own weight, so it aims further.
        aim += 0.1 * np.clip(signals["goal_m"] - signals["hand_m"], -0.02, 0.02)
        for i in np.flatnonzero(~done):
            angles[i] = config.reach(angles[i], aim[i], signals["hand_points"][i])[0]
        _, _, terminated, truncated, info = env.step(actions(config, angles))
        for i in np.flatnonzero((terminated | truncated) & ~done):
            outcome[i] = next(name for name, mask in info["outcome"].items() if mask[i])
        done |= terminated | truncated
        if done.all():
            break
    assert set(outcome.values()) == {"success"}, outcome


def test_sees_where_the_block_is(arm: SimConfig) -> None:
    sim = VecSim(arm, list(range(12)))
    start = sim.signals()["thing_seen_m"]
    assert np.isnan(start).all(axis=1).any()
    # Out of its camera's way.
    aside = arm.arm_angles(arm.rest_action or [])
    aside[0] = 1.8
    for _ in range(50):
        sim.step(actions(arm, [aside] * 12))
    signals = sim.signals()
    at, box = signals["thing_seen_m"], signals["thing_seen_box"]
    seen = np.isfinite(at[:, 3]) & (at[:, 3] < 0.5)
    assert seen.sum() >= 10
    np.testing.assert_allclose(at[seen, :3], signals["true_thing_m"][seen], atol=0.01)
    np.testing.assert_allclose(box[seen, 2:], 0.04, atol=0.012)


def test_a_covered_block_keeps_its_place(arm: SimConfig) -> None:
    """The hand above it hides it, so the robot goes by what it saw before."""
    rule, sim = PickRule(arm, place=False), VecSim(arm, [1])
    for step in range(20 * 10):
        sim.step(rule(sim.signals(), np.array([step == 0])))
    signals = sim.signals()
    assert signals["true_held"][0, 0] == 1
    assert signals["thing_seen_m"][0, 3] > 3 and signals["thing_seen_m"][0, 1] < 0.03


def test_the_rule_never_reads_the_truth(arm: SimConfig) -> None:
    sim = VecSim(arm, [1])
    rule = PickRule(arm)
    for step in range(60):
        measured = {k: v for k, v in sim.signals().items() if not k.startswith("true_")}
        sim.step(rule(measured, np.array([step == 0])))
    assert rule.steps() != ["look"]


@pytest.mark.skipif("ROBOTS_OBJECTS" not in os.environ, reason="needs the real objects")
def test_picks_up_a_real_thing() -> None:
    config = WorldConfig(robot=SO101, thing="baseball").build()
    rule, sim = PickRule(config, place=False), VecSim(config, [3])
    for step in range(20 * 10):
        sim.step(rule(sim.signals(), np.array([step == 0])))
    assert sim.signals()["true_held"][0, 0] == 1


def test_a_policy_changes_its_last_target(arm: SimConfig, tmp_path: Path) -> None:
    """One whose only layer always says 1 for the first joint and -1 for the second."""
    weights, biases = np.zeros((6, 43), "<f4"), np.array([1, -1, 0, 0, 0, 0], "<f4")
    file = tmp_path / "policy.bin"
    file.write_bytes(struct.pack("<III", 1, 6, 43) + weights.tobytes() + biases.tobytes())
    policy = ArmPolicy(arm, file)
    env = RobotVectorEnv(1, PICK, PickTask())
    observation, _ = env.reset(seed=0)
    assert isinstance(observation, np.ndarray) and observation.shape == (1, 43)
    action = policy(observation)
    change = np.subtract(arm.arm_angles(action[0]), arm.arm_angles(arm.rest_action or []))
    np.testing.assert_allclose(change, [0.08, -0.08, 0, 0, 0, 0], atol=1e-5)
    assert policy.macs == 6 * 43


def test_practice_gets_the_arm_its_table_and_the_block(arm: SimConfig) -> None:
    robot = arm.practice()
    assert [j["name"] for j in robot["joints"]][-1] == "moving_jaw"
    for name in ('name="block"', 'name="gripper"', 'name="static/'):
        assert name in robot["mjcf"]


def test_lifts_the_block_and_holds_it(arm: SimConfig) -> None:
    rule = PickRule(arm, place=False)
    sim = VecSim(arm, [1, 2, 3])
    start = sim.signals()["true_thing_m"]
    held, at = [], []
    for step in range(20 * 18):
        signals = sim.signals()
        if rule_holds(rule, step):
            held.append(signals["true_held"][:, 0])
            at.append(in_hand(arm, signals))
        sim.step(rule(signals, np.full(3, step == 0)))
    assert len(held) >= 200 and np.min(held) == 1
    np.testing.assert_allclose(sim.signals()["true_thing_m"][:, 1] - start[:, 1], 0.1, atol=0.01)
    slip = np.linalg.norm(np.mean(at[-20:], axis=0) - np.mean(at[:20], axis=0), axis=1)
    assert slip.max() < 0.002, slip


def rule_holds(rule: PickRule, step: int) -> bool:
    return step > 0 and set(rule.steps()) == {"hold"}


def in_hand(arm: SimConfig, signals: Any) -> Any:
    """Where the block is, in directions of the hand."""
    rows = []
    for angles, thing in zip(signals["joint_angles_rad"], signals["true_thing_m"], strict=True):
        at, points, across = np.array(arm.arm_hand(angles))
        rows.append(np.array([points, across, np.cross(points, across)]) @ (thing - at))
    return np.array(rows)


def test_picks_and_places() -> None:
    env = RobotVectorEnv(4, PICK, PickTask())
    _, info = env.reset(options={"episode_seeds": [1, 2, 3, 4]})
    rule, first = PickRule(env.sim_config), np.ones(4, np.bool_)
    done = np.zeros(4, np.bool_)
    success = np.zeros(4, np.bool_)
    while not done.all():
        _, _, terminated, truncated, info = env.step(rule(info["signals"], first))
        first = terminated | truncated
        success |= info["outcome"]["success"] & ~done
        done |= first
    assert success.all()


def test_what_does_not_go_with_an_arm_is_an_error() -> None:
    with pytest.raises(ValueError, match="not in a furnished room"):
        SimConfig(SO101.read_text(), WorldConfig(robot=SO101, furnished=True), None, Path())
    with pytest.raises(ValueError, match="for robots with legs"):
        WorldConfig(robot=SO101, fallen=True).build()
    with pytest.raises(ValueError, match="for robot arms"):
        WorldConfig(thing="block").build()
