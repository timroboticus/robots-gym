import os

import numpy as np
import pytest

from robots_gym import HUMANOID, WorldConfig
from robots_gym.clean import clean_room
from robots_gym.config import bodies_folder
from robots_gym.language import Said
from robots_gym.reach import Floor

needs_room = pytest.mark.skipif(
    not (bodies_folder() / "humanoid").exists() or "ROBOTS_OBJECTS" not in os.environ,
    reason="needs the humanoid and the objects with their rooms in $ROBOTS_OBJECTS",
)


def test_a_path_goes_around_what_is_in_the_way() -> None:
    free = np.ones((40, 40), np.uint8)
    free[20, 10:30] = 0
    floor = Floor({"cell_m": 0.1, "low": [0.0, 0.0], "n": [40, 40], "free": free.T.tobytes()})
    path = floor.path(np.array([1.0, 2.0]), np.array([3.0, 2.0]), 0.0)
    assert path is not None
    assert all(floor.free(p, 0.0) for p in path)
    assert max(p[1] for p in path) > 2.9 or min(p[1] for p in path) < 1.1


@needs_room
def test_the_humanoid_answers_every_task_of_the_operator() -> None:
    world = WorldConfig(
        robot=HUMANOID,
        hands=True,
        furnished=True,
        clean=True,
        room_type="bedroom",
        mess=2,
        robot_radius_m=0.3,
        picture_px=None,
    )
    outcome = clean_room(world, 2, most_s=120.0)
    assert outcome.records
    assert all(r.said is not Said.ON_IT for r in outcome.records)
    assert outcome.overlap is None, outcome.overlap
