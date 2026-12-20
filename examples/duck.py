"""The Open Duck Mini in furnished rooms, which you steer. Needs $ROBOTS_OBJECTS.

python examples/duck.py 5                # in room 5
python examples/duck.py 5 --by-itself    # it walks and turns without you
"""

import argparse
import warnings

import numpy as np

import robots_gym as gym


class Walk(gym.Task):
    """Nothing ends it. Also the policy, which lets the robot stand until a key is pressed."""

    observation_size = 1

    def __init__(self, *, by_itself: bool) -> None:
        self.by_itself = by_itself

    def bind(self, config, num_envs):
        pass

    def reset(self, signals, mask):
        self.steps = 0
        print("W/S ahead and back, A/D turn, Q/E sideways.")
        print("P shoves it, R restarts this room, N goes to another one.", flush=True)

    def observe(self, signals):
        return np.zeros((1, 1), np.float32)

    def step(self, signals, actions):
        never = np.zeros(1, np.bool_)
        return gym.StepResult(np.zeros(1, np.float32), never, never, {})

    def __call__(self, observation, first):
        action = np.zeros((1, 3), np.float32)
        if self.by_itself:
            self.steps += 1
            # 4 s ahead, then a quarter turn.
            action[0, :2] = (0.8, 0.0) if self.steps % 112 < 80 else (0.0, 1.0)
        return action


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("room", nargs="?", type=int, default=1, help="number of the first room")
parser.add_argument("--by-itself", action="store_true", help="walk and turn without a key")
args = parser.parse_args()
warnings.filterwarnings("ignore", module="robots_gym")
if not (gym.OPEN_DUCK_MINI.with_suffix("") / "walk.bin").exists():
    print("It has no network yet (walk.bin), so it only stands.")
world = gym.WorldConfig(
    robot=gym.OPEN_DUCK_MINI,
    furnished=True,
    picture_px=None,
    battery_soc=(1.0, 1.0),
    lighting=("office", "home"),
)
task = Walk(by_itself=args.by_itself)
gym.view(task, world, task, seeds=range(args.room, args.room + 100))
