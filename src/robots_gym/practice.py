"""Writes a robot with joints to a file, for practice in another simulator.

python -m robots_gym.practice OUT.json [--robot so101|ROBOT.ron] [--hands]

An arm comes with its table and a block on it.
"""

import argparse
import json
import re
from pathlib import Path

from robots_gym.config import HUMANOID, ROBOTS, WorldConfig

PART_NAMES = re.compile(
    r'"[^"\n]*(shape \d+|_ankle|_knee|hip_|_shoulder_|_elbow_|_palm|_jaw\b|'
    r'(arm|leg|hand|knee)_(left|right|\{)|head_(pan|tilt))[^"\n]*"'
)
"""Quoted names of the parts of the robots here. Code that works for every robot finds parts by
their roles (ADR 0035), so its tests can require that nothing in it matches."""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--robot", type=Path, default=HUMANOID)
    parser.add_argument("--hands", action="store_true", help="with grippers and knee pads")
    args = parser.parse_args()
    ours = ROBOTS / f"{args.robot}.ron"
    robot = ours if ours.exists() else args.robot
    config = WorldConfig(robot=robot, obstacles=0, picture_px=None, hands=args.hands).build()
    if config.rest_action is not None:
        config = WorldConfig(robot=robot, obstacles=0, thing="block").build()
    args.out.write_text(json.dumps(config.practice()))


if __name__ == "__main__":
    main()
