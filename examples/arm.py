"""A robot arm on a table.

python examples/arm.py play            # you move it
python examples/arm.py watch 5         # a scripted rule picks up the block, on table 5
python examples/arm.py eval            # the same rule on 50 tables, without a window
python examples/arm.py eval --thing baseball   # a real thing, see $ROBOTS_OBJECTS
python examples/arm.py play --thing none
python examples/arm.py watch 5 --learned   # our trained network instead of the rule
python examples/arm.py eval --policy policy.bin   # another network
"""

import argparse
from collections import Counter

import numpy as np

import robots_gym as gym

EVAL_SEEDS = range(30_000, 30_050)


class Play(gym.PickTask):
    """Nothing ends it. Also the policy: leaves the arm as it is, or to a network or the rule."""

    def __init__(self, *, by_itself: bool, network: str | None) -> None:
        super().__init__()
        self.by_itself, self.network = by_itself, network

    def bind(self, config, num_envs):
        self.observation_size = 1
        self.rest = np.array([config.rest_action], np.float32)
        self.rule = gym.PickRule(config) if self.by_itself else None
        self.policy = gym.ArmPolicy(config, self.network) if self.network else None
        if self.policy:
            super().bind(config, num_envs)

    def reset(self, signals, mask):
        self.signals = signals
        if self.policy:
            super().reset(signals, mask)
        if self.by_itself:
            print("It brings the thing to the green dot. Move it yourself with the keys.")
        print("W/S ahead and back, A/D left and right, I/K up and down, up/down tilt the hand,")
        print("left/right roll it, E closes and Q opens the gripper.")
        print("Tab: keys turn joints instead (A/D, W/S, I/K, up/down, left/right), and back.")
        print("R starts again, N goes to another table.", flush=True)

    def observe(self, signals):
        self.signals = signals
        return super().observe(signals) if self.policy else np.zeros((1, 1), np.float32)

    def step(self, signals, actions):
        self._last_action = actions.copy()
        never = np.zeros(1, np.bool_)
        return gym.StepResult(np.zeros(1, np.float32), never, never, {})

    def __call__(self, observation, first):
        if self.policy:
            return self.policy(observation)
        return self.rule(self.signals, np.array([first])) if self.rule else self.rest


def evaluate(world: gym.WorldConfig, seeds: range, policy_file: str | None) -> None:
    """One try on every table. Says how each ended and where the rule was then."""
    count = len(seeds)
    env = gym.RobotVectorEnv(count, world, gym.PickTask())
    observations, info = env.reset(options={"episode_seeds": list(seeds)})
    signals, first = info["signals"], np.ones(count, np.bool_)
    rule = gym.PickRule(env.sim_config)
    policy = gym.ArmPolicy(env.sim_config, policy_file) if policy_file else None
    ended: dict[int, tuple[str, str, float]] = {}
    start_s = signals["time_s"][:, 0].copy()
    while len(ended) < count:
        actions = policy(observations) if policy else rule(signals, first)
        steps = [""] * count if policy else rule.steps()
        observations, _, terminated, truncated, info = env.step(actions)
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
            print(f"table {seeds[i]}: {how} at '{step}' after {took_s:.1f} s")


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("mode", choices=("play", "watch", "eval"))
parser.add_argument("table", nargs="?", type=int, default=0, help="number of the first table")
parser.add_argument("--tables", type=int, help="for eval: another first table")
parser.add_argument("--policy", help="a trained network")
parser.add_argument("--learned", action="store_true", help="the trained network that comes with it")
parser.add_argument(
    "--thing", default="block", help="`block`, a real object, or `none` for an empty table"
)
args = parser.parse_args()
if args.learned:
    args.policy = str(gym.SO101.with_suffix("") / "pick.bin")
if args.thing == "none" and args.mode != "play":
    parser.error("the rule needs a thing")
world = gym.WorldConfig(robot=gym.SO101, thing=None if args.thing == "none" else args.thing)
if args.mode == "eval":
    first = EVAL_SEEDS.start if args.tables is None else args.tables
    evaluate(world, range(first, first + len(EVAL_SEEDS)), args.policy)
else:
    watch = args.mode == "watch"
    task = Play(by_itself=watch, network=args.policy if watch else None)
    gym.view(task, world, task, seeds=range(args.table, args.table + 1000))
