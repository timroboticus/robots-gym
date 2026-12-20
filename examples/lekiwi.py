"""LeKiwi, an arm that drives, in furnished rooms. Needs $ROBOTS_OBJECTS.

python examples/lekiwi.py play 5       # you drive it and move its arm, in room 5
python examples/lekiwi.py watch 5      # a script fetches a block, knowing where everything is
python examples/lekiwi.py eval         # the same in 20 rooms, without a window
"""

import argparse
import warnings
from collections import Counter

import numpy as np

import robots_gym as gym

EVAL_SEEDS = range(30_000, 30_020)


class Play(gym.Task):
    """Nothing ends it. Also the policy, which leaves the robot as it is or to the rule."""

    observation_size = 1

    def __init__(self, *, by_itself: bool) -> None:
        self.by_itself = by_itself

    def bind(self, config, num_envs):
        self.rest = np.array([config.rest_action], np.float32)
        self.rule = gym.FetchRule(config) if self.by_itself else None

    def reset(self, signals, mask):
        self.signals = signals
        if self.by_itself:
            print("A script brings the blue block to the green spot. It knows where everything is.")
        print("W/S ahead and back, A/D turn, Q/E sideways. Tab: the keys move the arm, and back.")
        print("The arm: W/S ahead and back, A/D left and right, I/K up and down, up/down tilt the")
        print("hand, left/right roll it, E closes and Q opens the gripper.")
        print("P shoves it, R restarts this room, N goes to another one.", flush=True)

    def observe(self, signals):
        self.signals = signals
        return np.zeros((1, 1), np.float32)

    def step(self, signals, actions):
        never = np.zeros(1, np.bool_)
        return gym.StepResult(np.zeros(1, np.float32), never, never, {})

    def __call__(self, observation, first):
        return self.rule(self.signals, np.array([first])) if self.rule else self.rest

    def panels(self):
        doing = f" ({self.rule.steps()[0]})" if self.rule else ""
        return [
            (f"Front camera{doing}", self.signals["images"][0], []),
            ("Wrist camera", self.signals["wrist_images"][0], []),
        ]


def room(**settings) -> gym.WorldConfig:
    return gym.WorldConfig(
        robot=gym.LEKIWI,
        furnished=True,
        room_size_m=(5.0, 7.0),
        robot_radius_m=0.3,
        thing="block",
        **settings,
    )


def evaluate() -> None:
    """One try in every room. Says how each ended, and where the rule was then."""
    count = len(EVAL_SEEDS)
    env = gym.RobotVectorEnv(count, room(picture_px=None), gym.FetchTask())
    _, info = env.reset(options={"episode_seeds": list(EVAL_SEEDS)})
    signals, first = info["signals"], np.ones(count, np.bool_)
    rule = gym.FetchRule(env.sim_config)
    start_s = signals["time_s"][:, 0].copy()
    last_s = start_s
    ended: dict[int, tuple[str, str, float, float]] = {}
    while len(ended) < count:
        actions = rule(signals, first)
        steps = rule.steps()
        touching_s = signals["touching_s"][:, 0].copy()
        _, _, terminated, truncated, info = env.step(actions)
        signals, first = info["signals"], terminated | truncated
        for i in np.flatnonzero(first):
            how = next(name for name, mask in info["outcome"].items() if mask[i])
            # The clock of an episode that ended has started again.
            ended.setdefault(int(i), (how, steps[i], last_s[i] - start_s[i], touching_s[i]))
        last_s = signals["time_s"][:, 0].copy()
    print(dict(Counter(how for how, *_ in ended.values())))
    took = [s for how, _, s, _ in ended.values() if how == "success"]
    if took:
        print(f"{np.median(took):.0f} s in the middle, {max(took):.0f} s at most")
    for i, (how, step, took_s, touching_s) in sorted(ended.items()):
        if how != "success" or touching_s > 0:
            print(
                f"room {EVAL_SEEDS[i]}: {how} at '{step}' after {took_s:.0f} s, "
                f"touched something for {touching_s:.1f} s"
            )


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("mode", choices=("play", "watch", "eval"))
parser.add_argument("room", nargs="?", type=int, default=1, help="number of the first room")
args = parser.parse_args()
warnings.filterwarnings("ignore", module="robots_gym")
if args.mode == "eval":
    evaluate()
else:
    task = Play(by_itself=args.mode == "watch")
    light = {"battery_soc": (1.0, 1.0), "lighting": ("office", "home")}
    gym.view(
        task, room(picture_px=(320, 240), **light), task, seeds=range(args.room, args.room + 100)
    )
