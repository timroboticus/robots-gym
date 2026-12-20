"""Writes a robot with joints to a file, for practice in another simulator.

python -m robots_gym.practice OUT.json [--robot so101|ROBOT.ron]

An arm comes with its table and a block on it.
"""

import argparse
import json
from pathlib import Path

from robots_gym.config import HUMANOID, ROBOTS, WorldConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--robot", type=Path, default=HUMANOID)
    args = parser.parse_args()
    ours = ROBOTS / f"{args.robot}.ron"
    robot = ours if ours.exists() else args.robot
    config = WorldConfig(robot=robot, obstacles=0, picture_px=None).build()
    if config.rest_action is not None:
        config = WorldConfig(robot=robot, obstacles=0, thing="block").build()
    args.out.write_text(json.dumps(config.practice()))


if __name__ == "__main__":
    main()
