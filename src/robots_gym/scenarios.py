"""Named worlds with the seeds that examine them, kept apart from those that train.

A seed is a test seed when its hash falls in one of 16 buckets. Exams take test seeds; training
that wants to stay off them draws with `train_seed`.
"""

import hashlib
from collections.abc import Iterator
from dataclasses import dataclass, replace

import numpy as np

from robots_gym.config import HUMANOID, LEKIWI, ROVER_PI, SO101, WorldConfig

TEST_SHARE = 16
"""One seed in this many is a test seed."""


def likely_range(hits: int, total: int) -> tuple[float, float]:
    """Where the share is, 95 % sure (Wilson's interval)."""
    if total == 0:
        return 0.0, 1.0
    z2 = 1.96**2
    middle = (hits + z2 / 2) / (total + z2)
    margin = (z2 * (hits * (total - hits) / total + z2 / 4)) ** 0.5 / (total + z2)
    return middle - margin, middle + margin


def is_test(seed: int) -> bool:
    digest = hashlib.blake2b(int(seed).to_bytes(8, "little", signed=False), digest_size=8)
    return int.from_bytes(digest.digest(), "little") % TEST_SHARE == 0


def test_seeds(base: int = 0) -> Iterator[int]:
    """The test seeds from `base` up, in order."""
    seed = base
    while True:
        if is_test(seed):
            yield seed
        seed += 1


def train_seed(rng: np.random.Generator) -> int:
    """A 63-bit seed that is no test seed."""
    while True:
        seed = int(rng.integers(2**63))
        if not is_test(seed):
            return seed


@dataclass(frozen=True)
class Scenario:
    """A named world and the test seeds that examine it: the first `count` from `base` up."""

    name: str
    world: WorldConfig
    count: int = 50
    base: int = 0

    @property
    def episode_seeds(self) -> tuple[int, ...]:
        return self.seeds(self.count)

    def seeds(self, count: int) -> tuple[int, ...]:
        found = test_seeds(self.base)
        return tuple(next(found) for _ in range(count))

    def reset_options(self) -> dict:
        """For `RobotVectorEnv(len(scenario.episode_seeds), scenario.world).reset(options=...)`."""
        return {"episode_seeds": list(self.episode_seeds)}

    def at(self, level: float) -> "Scenario":
        """The same seeds in `WorldConfig.at(level)`."""
        return replace(self, world=self.world.at(level))


_HUMANOID = WorldConfig(robot=HUMANOID, obstacles=0, arena_size_m=30.0, picture_px=None)
_FURNISHED = replace(_HUMANOID, furnished=True, room_size_m=(5.0, 7.0), robot_radius_m=0.3)

SCENARIOS: dict[str, Scenario] = {
    s.name: s
    for s in (
        Scenario("humanoid-getup", replace(_HUMANOID, fallen=True), base=10_000),
        Scenario("humanoid-walk", replace(_HUMANOID, arena_size_m=40.0), base=20_000),
        Scenario("humanoid-kneel", replace(_HUMANOID, hands=True), base=30_000),
        Scenario("humanoid-step", replace(_HUMANOID, hands=True), base=40_000),
        Scenario(
            "humanoid-stairs",
            replace(_HUMANOID, arena_size_m=14.0, stairs_m=(0.04, 0.18)),
            base=50_000,
        ),
        Scenario("humanoid-rooms", _FURNISHED, base=60_000),
        Scenario(
            "humanoid-living-room", replace(_FURNISHED, room_type="living"), count=20, base=65_000
        ),
        Scenario(
            "humanoid-course", replace(_HUMANOID, course=True, arena_size_m=10.0), base=70_000
        ),
        Scenario(
            "humanoid-ninja", replace(_HUMANOID, ninja=(0.5, 0.5), arena_size_m=36.0), base=75_000
        ),
        Scenario("rover-goal", WorldConfig(robot=ROVER_PI), base=80_000),
        Scenario("arm-pick", WorldConfig(robot=SO101, thing="block"), base=90_000),
        Scenario(
            "lekiwi-fetch",
            WorldConfig(
                robot=LEKIWI, furnished=True, thing="baseball", robot_radius_m=0.3, picture_px=None
            ),
            count=30,
            base=100_000,
        ),
    )
}
"""Worlds of every robot here, from the humanoid's exams to the arm's table."""
