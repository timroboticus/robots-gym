"""Writes a robot with joints to a file, for practice in another simulator.

python -m robots_gym.practice OUT.json [--robot ROBOT.ron]
"""

import argparse
import json
from pathlib import Path

from robots_gym.config import HUMANOID, WorldConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--robot", type=Path, default=HUMANOID)
    args = parser.parse_args()
    world = WorldConfig(robot=args.robot, obstacles=0, picture_px=None)
    args.out.write_text(json.dumps(world.build().practice()))


if __name__ == "__main__":
    main()
