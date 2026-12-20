"""A robot arm on a table.

python examples/arm.py play            # you move it
python examples/arm.py watch 5         # a scripted rule picks up the block, on table 5
python examples/arm.py eval            # the same rule on 50 tables, without a window
python examples/arm.py play --thing none
"""

import argparse
from collections import Counter

import numpy as np

import robots_gym as gym

EVAL_SEEDS = range(20_000, 20_050)


class Play(gym.PickTask):
    """Nothing ends it. Also the policy, which leaves the arm as it is or to the rule."""

    observation_size = 1

    def __init__(self, *, by_itself: bool) -> None:
        super().__init__()
        self.by_itself = by_itself

    def bind(self, config, num_envs):
        self.rest = np.array([config.rest_action], np.float32)
        self.rule = gym.PickRule(config) if self.by_itself else None

    def reset(self, signals, mask):
        self.signals = signals
        if self.by_itself:
            print("It brings the block to the green dot. Move it yourself with the keys.")
        print("W/S ahead and back, A/D left and right, I/K up and down, up/down tilt the hand,")
        print("left/right roll it, E closes and Q opens the gripper.")
        print("Tab: keys turn joints instead (A/D, W/S, I/K, up/down, left/right), and back.")
        print("R starts again, N goes to another table.", flush=True)

    def observe(self, signals):
        self.signals = signals
        return np.zeros((1, 1), np.float32)

    def step(self, signals, actions):
        never = np.zeros(1, np.bool_)
        return gym.StepResult(np.zeros(1, np.float32), never, never, {})

    def __call__(self, observation, first):
        return self.rule(self.signals, np.array([first])) if self.rule else self.rest


def evaluate(world: gym.WorldConfig) -> None:
    """One try on every table. Says how each ended and where the rule was then."""
    count = len(EVAL_SEEDS)
    env = gym.RobotVectorEnv(count, world, gym.PickTask())
    _, info = env.reset(options={"episode_seeds": list(EVAL_SEEDS)})
    signals, first = info["signals"], np.ones(count, np.bool_)
    rule = gym.PickRule(env.sim_config)
    ended: dict[int, tuple[str, str, float]] = {}
    start_s = signals["time_s"][:, 0].copy()
    while len(ended) < count:
        actions = rule(signals, first)
        steps = rule.steps()
        _, _, terminated, truncated, info = env.step(actions)
        signals, first = info["signals"], terminated | truncated
        for i in np.flatnonzero(first):
            how = next(name for name, mask in info["outcome"].items() if mask[i])
            took_s = float(signals["time_s"][i, 0] - start_s[i])
            ended.setdefault(int(i), (how, steps[i], took_s))
    print(dict(Counter(how for how, _, _ in ended.values())))
    took = [s for how, _, s in ended.values() if how == "success"]
    if took:
        print(f"{np.median(took):.1f} s in the middle, {max(took):.1f} s at most")
    for i, (how, step, took_s) in sorted(ended.items()):
        if how != "success":
            print(f"table {EVAL_SEEDS[i]}: {how} at '{step}' after {took_s:.1f} s")


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("mode", choices=("play", "watch", "eval"))
parser.add_argument("table", nargs="?", type=int, default=0, help="number of the first table")
parser.add_argument("--thing", default="block", help="`none` for an empty table")
args = parser.parse_args()
if args.thing == "none" and args.mode != "play":
    parser.error("the rule needs a thing")
world = gym.WorldConfig(robot=gym.SO101, thing=None if args.thing == "none" else args.thing)
if args.mode == "eval":
    evaluate(world)
else:
    task = Play(by_itself=args.mode == "watch")
    gym.view(task, world, task, seeds=range(args.table, args.table + 1000))
