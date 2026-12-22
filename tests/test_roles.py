import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from robots_gym import WorldConfig
from robots_gym.config import HUMANOID, ROBOTS, bodies_folder

SOURCES = Path(__file__).parents[1]
PART_NAMES = re.compile(
    r'"[^"\n]*(shape \d+|_ankle_|_knee_|_hip_|_shoulder_|_elbow_|_palm|_jaw\b|'
    r'(arm|leg|hand|knee)_(left|right|\{)|head_(pan|tilt))[^"\n]*"'
)
"""Names of the parts of our robots. Code finds parts by their roles (ADR 0035)."""


NEEDS_HUMANOID = pytest.mark.skipif(
    not (bodies_folder() / "humanoid").exists(),
    reason="needs python -m robots_gym.get humanoid",
)


@pytest.mark.parametrize(
    ("robot", "hands"),
    [pytest.param(HUMANOID, False, marks=NEEDS_HUMANOID),
     pytest.param(HUMANOID, True, marks=NEEDS_HUMANOID),
     (ROBOTS / "so101.ron", False), (ROBOTS / "open-duck-mini.ron", False)],
)  # fmt: skip
def test_the_roles_name_what_the_exported_robot_has(robot: Path, hands: bool) -> None:
    config = WorldConfig(robot=robot, obstacles=0, picture_px=None, hands=hands).build()
    if config.rest_action is not None:
        config = WorldConfig(robot=robot, obstacles=0, thing="block").build()
    robot_ = config.practice()
    mjcf = ET.fromstring(robot_["mjcf"])
    named = {tag: {e.get("name") for e in mjcf.iter(tag)} for tag in ("geom", "joint", "body")}
    roles = robot_["roles"]
    for leg in roles["legs"]:
        assert set(leg["joints"]) <= named["joint"]
        assert leg["foot"] and set(leg["foot"] + (leg["knee"] or [])) <= named["geom"]
        assert set(leg["bends"] or []) <= set(leg["joints"])
    for arm in roles["arms"]:
        assert set(arm["joints"]) <= named["joint"]
        if arm["hand"]:
            assert arm["hand"]["joint"] in named["joint"]
            assert all(pads and set(pads) <= named["geom"] for pads in arm["hand"]["pads"])
    if roles["head"]:
        assert {roles["head"]["pan"], roles["head"]["tilt"]} <= named["joint"]
        assert roles["head"]["camera"] in named["body"]
    for left, right in roles["mirrors"]:
        assert {left, right} <= named["joint"]


def test_no_code_names_the_parts_of_a_robot() -> None:
    found = []
    for file in [*SOURCES.glob("src/robots_gym/*.py"), *SOURCES.glob("rust/src/*.rs")]:
        # It names the files of a body to fetch.
        if file.name == "get.py":
            continue
        text = file.read_text()
        # Tests of our robots may name their parts.
        text = text.split("#[cfg(test)]")[0]
        found += [f"{file.name}: {m.group()}" for m in PART_NAMES.finditer(text)]
    assert not found


def test_practice_gives_how_much_robots_differ() -> None:
    duck = WorldConfig(robot=ROBOTS / "open-duck-mini.ron", obstacles=0, picture_px=None).build()
    duck = duck.practice()
    shapes = duck["spread"]["shapes"]
    soles = {
        tuple(round(x, 3) for x in shapes[s]["friction"]) for s in duck["roles"]["legs"][0]["foot"]
    }
    assert (0.45, 0.8) in soles, "printed in TPU"
    assert set(duck["spread"]["joints"]) == {j["name"] for j in duck["joints"]}
    assert all(j["zero_offset_rad"] > 0 for j in duck["spread"]["joints"].values())
    arm = WorldConfig(robot=ROBOTS / "so101.ron", obstacles=0, thing="block").build().practice()
    post = arm["spread"]["shapes"]["camera_post/camera_post shape 1"]
    assert tuple(round(x, 3) for x in post["friction"]) == (0.4, 0.65), "aluminium"
    low, high = arm["spread"]["bodies"]["camera_post"]
    assert 0 < low < high
