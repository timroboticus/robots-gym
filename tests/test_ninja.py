import shutil
from pathlib import Path

import numpy as np
import pytest

from robots_gym import HUMANOID, NINJA_STATIONS, ROVER_PI, LaneRule, WorldConfig, full_speeds
from robots_gym._sim import VecSim
from robots_gym.config import bodies_folder

needs_humanoid = pytest.mark.skipif(
    not (bodies_folder() / "humanoid").exists(), reason="needs the humanoid's body"
)
pytestmark = pytest.mark.filterwarnings("ignore")
NINJA = WorldConfig(
    robot=HUMANOID, ninja=(0.0, 1.0), arena_size_m=36.0, obstacles=0, picture_px=None
)


@needs_humanoid
def test_a_seed_gives_its_course_and_the_robot_starts_clear_of_it() -> None:
    sims = [VecSim(NINJA.build(), [3, 4], 2) for _ in range(2)]
    first, again = (sim.signals() for sim in sims)
    assert (first["goal"] == again["goal"]).all() and (first["goal"][0] != first["goal"][1]).any()
    assert (first["true_station"] == NINJA_STATIONS.index("sprint")).all()
    assert (np.abs(first["true_along_m"]) < 0.02).all() and (first["collided"] == 0).all()
    assert (first["true_ground_m"] == 0).all() and (first["true_airborne_s"] == 0).all()
    assert (first["true_lane_m"] > 25).all()
    assert all(sims[0].overlaps(i, 0.005) == [] for i in range(2))


@needs_humanoid
def test_a_script_steers_it_onto_the_one_station_asked_for() -> None:
    world = WorldConfig(**{**NINJA.__dict__, "ninja": (0.2, 0.2), "ninja_stations": ("boxes",)})
    config = world.build()
    sim, rule = VecSim(config, [1, 2], 2), LaneRule(full_speeds(), mps=0.5)
    highest = np.zeros(2)
    for _ in range(100):
        sim.step(rule(sim.signals()))
        highest = np.maximum(highest, sim.signals()["true_ground_m"][:, 0])
    signals = sim.signals()
    assert (signals["true_station"] == NINJA_STATIONS.index("boxes")).all()
    assert (signals["true_along_m"] > 1.5).all() and (np.abs(signals["true_aside_m"]) < 0.3).all()
    assert np.allclose(highest, 0.04 + 0.2 * 0.12, atol=1e-3)
    assert (signals["collided"] == 0).all()


@needs_humanoid
def test_agility_takes_over_when_its_network_is_there(tmp_path: Path) -> None:
    robot = tmp_path / "humanoid.ron"
    robot.write_text(HUMANOID.read_text())
    shutil.copytree(HUMANOID.with_suffix(""), tmp_path / "humanoid")
    # As large as the network that climbs, which stands in here.
    shutil.copy(tmp_path / "humanoid" / "stairs.bin", tmp_path / "humanoid" / "agility.bin")
    sim = VecSim(WorldConfig(**{**NINJA.__dict__, "robot": robot}).build(), [1])
    sim.step(np.zeros((1, 6), np.float32))
    assert sim.signals()["mode"][0, 0] == 3
    assert full_speeds(robot) == [1.5, 1.5, 0.5]


def test_what_a_ninja_course_refuses() -> None:
    def build(**changes: object) -> None:
        WorldConfig(**{**NINJA.__dict__, **changes}).build()

    with pytest.raises(ValueError, match="get up"):
        build(robot=ROVER_PI)
    if (bodies_folder() / "humanoid").exists():
        with pytest.raises(ValueError, match=r"at least 34\.4 m"):
            build(arena_size_m=30.0)
        with pytest.raises(ValueError, match="unknown station"):
            build(ninja_stations=("moat",))
        with pytest.raises(ValueError, match="goes with none"):
            build(stairs_m=(0.04, 0.1))
        build(ninja_stations=("beam",), arena_size_m=8.0)
