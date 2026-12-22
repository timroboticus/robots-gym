"""An operator tells the robot how to clean a room: the script, or you.

This tries the talk alone: the robot is `StubRobot`, which does each task at once in a generated
room of lists and reports it done. The viewer shows the humanoid standing in a furnished room, with
what is said. `examples/clean_room.py` has the humanoid do the tasks.

python examples/clean.py --operator script --seed 3       # a scripted exam, in the terminal
python examples/clean.py --operator script --exams 100    # how well 100 rooms go
python examples/clean.py --operator human --seed 3        # you type
python examples/clean.py --operator human --view          # beside the viewer (needs
                                                           # $ROBOTS_OBJECTS and $ROBOTS_BODIES)
"""

import argparse
import warnings

import numpy as np

import robots_gym as gym
from robots_gym.chat import Typed, chat, describe_room
from robots_gym.operator import Conversation, ScriptedOperator, StubRobot, exam, random_room


class Standing(gym.Task):
    """Nothing ends it; the policy lets the robot stand and the two of them talk."""

    observation_size = 1

    def __init__(self, talk: Conversation, every_s: float) -> None:
        self.talk = talk
        self.every_s = every_s
        self.next_s = 0.0

    def bind(self, config, num_envs):
        self.action_size = config.action_size

    def reset(self, signals, mask):
        pass

    def observe(self, signals):
        return np.zeros((1, 1), np.float32)

    def step(self, signals, actions):
        if signals["time_s"][0, 0] >= self.next_s:
            self.next_s = signals["time_s"][0, 0] + self.every_s
            for who, words in self.talk.step():
                print(f"{who}> {words}", flush=True)
        never = np.zeros(1, np.bool_)
        return gym.StepResult(np.zeros(1, np.float32), never, never, {})

    def __call__(self, observation, first):
        return np.zeros((1, self.action_size), np.float32)

    def caption(self):
        return self.talk.caption()


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("--operator", choices=("script", "human"), default="script")
parser.add_argument("--seed", type=int, default=0, help="which room")
parser.add_argument("--exams", type=int, default=0, help="score this many rooms, from --seed on")
parser.add_argument("--view", action="store_true", help="open the viewer beside the terminal")
args = parser.parse_args()

if args.exams:
    results = [exam(seed) for seed in range(args.seed, args.seed + args.exams)]
    clean = sum(r.score.total == 1.0 for r in results)
    print(f"{clean} of {len(results)} rooms clean.")
    raise SystemExit

room = random_room(args.seed)
robot = StubRobot(room)
print(describe_room(room))
if args.operator == "script":
    operator = ScriptedOperator(room, args.seed)
else:
    print("Tell the robot what to do. /room shows the room, quit ends.")
    operator = Typed(wait=not args.view, commands={"/room": lambda: describe_room(room)})

if not args.view:
    if isinstance(operator, Typed):
        chat(robot, operator)
    else:
        talk = Conversation(operator, robot)
        while not talk.over:
            for who, words in talk.step():
                print(f"{who}> {words}")
        print(operator.score())
    raise SystemExit

warnings.filterwarnings("ignore", module="robots_gym")
world = gym.WorldConfig(
    robot=gym.HUMANOID,
    furnished=True,
    robot_radius_m=0.3,
    picture_px=None,
    battery_soc=(1.0, 1.0),
    lighting=("office", "home"),
)
talk = Conversation(operator, robot)
task = Standing(talk, every_s=2.0 if args.operator == "script" else 0.1)
gym.view(task, world, task, seeds=range(args.seed, args.seed + 100))
