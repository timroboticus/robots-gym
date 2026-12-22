import numpy as np

from robots_gym import SO101, WorldConfig
from robots_gym._sim import VecSim


def angles(spread: float, seeds: list[int]) -> np.ndarray:
    config = WorldConfig(robot=SO101, spread=spread).build()
    sim = VecSim(config, seeds)
    rest = config.rest_action
    assert rest is not None
    for _ in range(60):
        sim.step(np.array([rest] * len(seeds), np.float32))
    return sim.signals()["joint_angles_rad"]


def test_each_arm_is_built_differently_from_its_seed() -> None:
    plain, varied = angles(0.0, [1, 2]), angles(1.0, [1, 2])
    assert (plain != varied).any(axis=1).all()
    np.testing.assert_array_equal(varied, angles(1.0, [1, 2]))
