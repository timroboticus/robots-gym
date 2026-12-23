import struct
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from robots_gym import OPEN_DUCK_MINI, WorldConfig
from robots_gym._sim import VecSim

EMPTY = WorldConfig(
    robot=OPEN_DUCK_MINI, obstacles=0, picture_px=None, battery_soc=(0.5, 1.0), control_hz=20
)
pytestmark = pytest.mark.filterwarnings("ignore:.*max discharge current")


def with_network(folder: Path, biases: list[float]) -> Path:
    """The robot beside a network that always answers the same."""
    robot = folder / "duck.ron"
    robot.write_text(OPEN_DUCK_MINI.read_text())
    extras = folder / "duck"
    extras.mkdir()
    body = OPEN_DUCK_MINI.with_suffix("") / "body.ron"
    (extras / "body.ron").write_text(body.read_text())
    weights = np.zeros((10, 5 * 43), "<f4")
    network = struct.pack("<III", 1, *weights.shape)
    network += weights.tobytes() + np.array(biases, "<f4").tobytes()
    (extras / "walk.bin").write_bytes(network)
    return robot


def test_stands_by_itself_without_a_network(tmp_path: Path) -> None:
    robot = with_network(tmp_path, [0.0] * 10)
    (tmp_path / "duck" / "walk.bin").unlink()
    sim = VecSim(WorldConfig(**{**EMPTY.__dict__, "robot": robot}).build(), range(8))
    for _ in range(100):
        sim.step(np.ones((8, 3), np.float32))
    signals = sim.signals()
    assert (signals["true_up"] > 0.99).all() and (signals["powered"] == 1).all()
    assert (signals["foot_switches"] == 1).all()
    assert np.abs(signals["true_position"][:, [0, 2]]).max() < 0.03


def test_the_network_moves_the_legs(tmp_path: Path) -> None:
    """Both feet turn up by 0.1 rad, and nothing else changes."""
    biases = [0.0, 0, 0, 0, 0.4] * 2
    robot = with_network(tmp_path, biases)
    config = WorldConfig(**{**EMPTY.__dict__, "robot": robot}).build()
    sim, still = VecSim(config, [1]), VecSim(EMPTY.build(), [1])
    for _ in range(2):
        sim.step(np.zeros((1, 3), np.float32))
        still.step(np.zeros((1, 3), np.float32))
    ankles = [4, 9]
    moved = sim.signals()["joint_angles_rad"][0, ankles]
    assert (moved > still.signals()["joint_angles_rad"][0, ankles] + 0.02).all()


def test_a_network_of_another_shape_is_refused(tmp_path: Path) -> None:
    robot = with_network(tmp_path, [0.0] * 10)
    file = tmp_path / "duck" / "walk.bin"
    file.write_bytes(struct.pack("<III", 1, 10, 9) + bytes(400))
    with pytest.raises(ValueError, match=r"walk.bin: a layer has 9 inputs instead of 215"):
        WorldConfig(**{**EMPTY.__dict__, "robot": robot}).build()


def test_falls_and_courses_are_for_the_humanoid() -> None:
    with pytest.raises(ValueError, match="humanoid"):
        WorldConfig(robot=OPEN_DUCK_MINI, fallen=True).build()


def test_walks_without_what_it_can_do_without() -> None:
    def walked_m(broken: str) -> float:
        world = replace(EMPTY, arena_size_m=8, damage=True, broken_parts=(broken,))
        sim = VecSim(world.build(), [0])
        start = sim.signals()["true_position"][0]
        for _ in range(5 * EMPTY.control_hz):
            sim.step(np.array([[0.6, 0.0, 0.0]], np.float32))
        signals = sim.signals()
        assert signals["true_up"][0, 0] > 0.9
        return float(np.linalg.norm(signals["true_position"][0] - start))

    assert walked_m("left_hip_yaw drive") > 0.4
    assert walked_m("left_knee drive") < 0.1


def test_its_network_is_replaced_while_it_runs(tmp_path: Path) -> None:
    robot = with_network(tmp_path, [0.0] * 10)
    config = WorldConfig(**{**EMPTY.__dict__, "robot": robot}).build()
    sim = VecSim(config, range(2))
    stand = np.zeros((2, 3), np.float32)

    def knees() -> np.ndarray:
        for _ in range(20):
            sim.step(stand)
        return sim.signals()["joint_angles_rad"][:, [3, 8]]

    still = knees()
    file = tmp_path / "duck" / "walk.bin"
    good = file.read_bytes()
    file.write_bytes(good[:100])
    [(read, refused)] = config.reload_networks()
    assert read == file and refused == "the file is cut off"
    np.testing.assert_allclose(knees(), still, atol=0.02)
    with pytest.raises(ValueError, match="walk.bin: the file is cut off"):
        config.replace_network("walk.bin", good[:100])

    bent = good[: -4 * 10] + np.array([0, 0, 0, 0.4, 0] * 2, "<f4").tobytes()
    file.write_bytes(bent)
    assert config.reload_networks() == [(file, None)]
    assert (np.abs(knees() - still) > 0.02).all()
    config.replace_network("walk.bin", good)
    np.testing.assert_allclose(knees(), still, atol=0.02)
