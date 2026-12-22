import hashlib
from dataclasses import replace

import numpy as np

from robots_gym import RobotVectorEnv, WorldConfig, scenarios
from robots_gym.config import HUMANOID
from robots_gym.scenarios import SCENARIOS, is_test, likely_range, train_seed


def test_wilson_range_on_known_values():
    low, high = likely_range(5, 10)
    assert round(low, 4) == 0.2366 and round(high, 4) == 0.7634
    low, high = likely_range(0, 10)
    assert abs(low) < 1e-12 and round(high, 4) == 0.2775
    assert likely_range(0, 0) == (0.0, 1.0)


def test_one_seed_in_16_is_for_tests_and_training_never_draws_one():
    share = np.mean([is_test(s) for s in range(100_000)])
    assert 0.055 < share < 0.07
    rng = np.random.default_rng(0)
    assert not any(is_test(train_seed(rng)) for _ in range(10_000))
    env = RobotVectorEnv(2, WorldConfig(), train_only=True)
    assert not any(is_test(env._next_seed(0)) for _ in range(2_000))


def test_scenarios_examine_on_test_seeds_of_their_own():
    seen: set[int] = set()
    for scenario in SCENARIOS.values():
        seeds = scenario.episode_seeds
        assert len(seeds) == scenario.count and all(is_test(s) for s in seeds)
        assert seeds[0] == next(scenarios.test_seeds(scenario.base))
        assert not seen & set(seeds)
        seen |= set(seeds)


def first_look(name: str) -> str:
    scenario = SCENARIOS[name]
    seeds = scenario.episode_seeds[:4]
    env = RobotVectorEnv(len(seeds), scenario.world)
    observation, _ = env.reset(options={"episode_seeds": list(seeds)})
    return hashlib.sha256(np.ascontiguousarray(observation).tobytes()).hexdigest()


def test_a_scenario_starts_the_same_every_time():
    assert first_look("rover-goal") == first_look("rover-goal")


def test_level_zero_is_the_world_itself():
    for world in (WorldConfig(), WorldConfig(robot=HUMANOID, stairs_m=(0.04, 0.12), damage=True)):
        assert world.at(0) is world
        assert world.at(-1) is world


def test_level_one_is_the_hard_bounds_and_it_grows_with_level():
    world = WorldConfig(
        stairs_m=(0.04, 0.12),
        damage=True,
        room_type="living",
        furnished=True,
        lighting=("office",),
    )
    hard = world.at(1)
    assert hard.wind_mps is None
    assert replace(world, furnished=False).at(1).wind_mps == (0.0, 12.0)
    assert hard.visibility_m == (3.0, 50.0)
    assert hard.floor_friction == (0.3, 0.5)
    assert hard.mess == 3
    assert hard.stairs_m == (0.04, 0.18)
    assert hard.wear == (0.0, 0.3)
    assert hard.lighting == ("office", "dim", "flickering", "dark")
    levels = [replace(world, furnished=False).at(x) for x in np.linspace(0.1, 1, 10)]
    for easy, harder in zip(levels, levels[1:], strict=False):
        assert easy.wind_mps and harder.wind_mps and easy.wind_mps[1] <= harder.wind_mps[1]
        assert easy.visibility_m and harder.visibility_m
        assert easy.visibility_m[0] >= harder.visibility_m[0]
        assert easy.floor_friction and harder.floor_friction
        assert easy.floor_friction[0] >= harder.floor_friction[0]
        assert easy.stairs_m and harder.stairs_m and easy.stairs_m[1] <= harder.stairs_m[1]
    assert WorldConfig(course=True).at(1).visibility_m is None
    assert WorldConfig().at(1).stairs_m is None and WorldConfig().at(1).wear is None
