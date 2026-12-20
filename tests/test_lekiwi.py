from typing import Any

import numpy as np
import pytest

from robots_gym import LEKIWI, WorldConfig
from robots_gym._sim import SimConfig, VecSim

EMPTY = WorldConfig(
    robot=LEKIWI, obstacles=0, arena_size_m=12.0, picture_px=None, battery_soc=(1.0, 1.0)
)


@pytest.fixture(scope="module")
def lekiwi() -> SimConfig:
    return EMPTY.build()


def test_drives_every_way_as_fast_as_told(lekiwi: SimConfig) -> None:
    moves = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.5, -0.5, 0], [0, 0, 0]], np.float32)
    rest = lekiwi.rest_action
    assert rest is not None
    actions = np.tile(np.array(rest, np.float32), (len(moves), 1))
    actions[:, :3] = moves
    sim = VecSim(lekiwi, range(len(moves)))
    for _ in range(20):
        sim.step(actions)
    before = sim.signals()
    for _ in range(40):
        sim.step(actions)
    after = sim.signals()

    def moved(place: Any, heading: Any) -> Any:
        """Ahead, to the right and turned to the right, per second."""
        (x, z), turned = place.T, heading[1] - heading[0]
        turned = (turned + np.pi) % (2 * np.pi) - np.pi
        sin, cos = np.sin(heading[0]), np.cos(heading[0])
        return np.column_stack([-sin * x - cos * z, cos * x - sin * z, -turned]) / 2

    place = (after["true_position"] - before["true_position"])[:, [0, 2]]
    true = moved(place, (before["true_heading"][:, 0], after["true_heading"][:, 0]))
    np.testing.assert_allclose(true, moves * [0.2, 0.2, 1.05], atol=0.01)
    place = (after["odometry"] - before["odometry"])[:, :2]
    believed = moved(place, (before["odometry"][:, 2], after["odometry"][:, 2]))
    np.testing.assert_allclose(believed, true, atol=0.01)
    assert (after["collided"] == 0).all() and (after["powered"] == 1).all()


def test_the_arm_moves_while_it_drives(lekiwi: SimConfig) -> None:
    wanted = [0.3, -1.0, 1.0, 0.8, 1.2, 1.0]
    sim = VecSim(lekiwi, [1])
    for _ in range(60):
        sim.step(np.array([[0.5, 0, 0, *lekiwi.arm_action(wanted)]], np.float32))
    signals = sim.signals()
    np.testing.assert_allclose(signals["joint_angles_rad"][0], wanted, atol=0.08)
    np.testing.assert_allclose(signals["hand_m"][0], lekiwi.arm_hand(wanted)[0], atol=0.02)


def test_a_thing_needs_a_room() -> None:
    with pytest.raises(ValueError, match="furnished room"):
        WorldConfig(robot=LEKIWI, thing="block").build()
