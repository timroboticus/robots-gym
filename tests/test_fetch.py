from dataclasses import dataclass

import numpy as np

from robots_gym import LEKIWI, FetchSeenRule, View, WorldConfig
from robots_gym._sim import VecSim
from robots_gym.fetch import FloorMap, Pose


@dataclass
class Ball:
    at: np.ndarray
    name: str = "sports ball"
    score: float = 0.9
    wide_m: float = 0.07
    high_m: float = 0.07
    error_m: float = 0.003


def test_the_map_finds_a_way_around() -> None:
    floor = FloorMap(np.zeros(2))
    floor.free[:] = 1.0
    x, z = floor.cell(np.array([0.0, -1.0]))
    floor.blocked[x - 10 : x + 11, z] = 5.0
    ways = floor.ways(np.zeros(2), floor.open(0.25))
    path = floor.path(ways, floor.cell(np.array([0.0, -2.0])))
    assert 2.2 < ways[tuple(floor.cell(np.array([0.0, -2.0])))] < 3.0
    assert np.abs(path[:, 0]).max() > 0.7


def test_places_turn_with_the_robot() -> None:
    pose = Pose(np.array([1.0, 2.0]), np.pi / 2)
    ahead = np.array([0.0, -1.0])
    np.testing.assert_allclose(pose.out(ahead), [0.0, 2.0], atol=1e-9)
    np.testing.assert_allclose(pose.own(pose.out(ahead)), ahead, atol=1e-9)


def test_it_drives_to_what_it_is_told_to_see() -> None:
    world = WorldConfig(
        robot=LEKIWI, obstacles=0, arena_size_m=12.0, picture_px=None, battery_soc=(1.0, 1.0)
    )
    config = world.build()
    sim, rule = VecSim(config, [3]), FetchSeenRule(config, "sports ball")
    signals = sim.signals()
    start = Pose(signals["odometry"][0, :2].astype(float), float(signals["odometry"][0, 2]))
    ball = start.out(np.array([0.3, -1.2]))
    own = np.zeros(2)
    for _ in range(400):
        x, z, heading = signals["odometry"][0].astype(float)
        own = Pose(np.array([x, z]), heading).own(ball)
        ends = np.array([[side, -2.0] for side in np.linspace(-2.0, 2.0, 41)])
        sees = [Ball(own)] if abs(np.arctan2(own[0], -own[1])) < 0.7 else []
        view = View(float(signals["time_s"][0, 0]), sees, ends, np.zeros(41, np.bool_))
        sim.step(rule(signals, view))
        signals = sim.signals()
        if rule.step == "pick":
            break
    assert rule.step == "pick"
    assert abs(own[0]) < 0.015 and abs(own[1] + 0.267) < 0.015
