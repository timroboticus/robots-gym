"""Episodes of a robot arm saved to files, checked and watched again.

python examples/record.py record            # a scripted rule picks up the block on 20 tables
python examples/record.py record --only timeout   # keeps only the tries that ran out of time
python examples/record.py replay            # runs every file again: the same, bit for bit?
python examples/record.py watch episodes/30003.npz   # one of them in a window
"""

import argparse
from collections import Counter

import numpy as np

import robots_gym as gym
from robots_gym import record

SEEDS = range(30_000, 30_020)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("mode", choices=("record", "replay", "watch"))
parser.add_argument("file", nargs="?", help="for watch: one episode")
parser.add_argument("--folder", default="episodes")
parser.add_argument("--only", help="for record: the outcome to keep, such as `success`")
args = parser.parse_args()

if args.mode == "record":
    world = gym.WorldConfig(robot=gym.SO101, thing="block")
    env = gym.Recorder(
        gym.RobotVectorEnv(len(SEEDS), world, gym.PickTask()),
        args.folder,
        signals=("true_thing_m", "joint_angles_rad"),
        only=args.only,
    )
    _, info = env.reset(options={"episode_seeds": list(SEEDS)})
    rule = gym.PickRule(env.sim_config)
    first = np.ones(len(SEEDS), np.bool_)
    ended = np.zeros(len(SEEDS), np.bool_)
    while not ended.all():
        _, _, terminated, truncated, info = env.step(rule(info["signals"], first))
        first = terminated | truncated
        ended |= first
    print(f"{len(env.saved)} episodes in {args.folder}")
elif args.mode == "replay":
    episodes = record.load(args.folder)
    print(dict(Counter(name for episode in episodes for name in episode.outcome)))
    for episode in episodes:
        step = record.replay(episode)
        if step is not None:
            print(f"table {episode.seed} differs after action {step}")
    print(f"{len(episodes)} episodes run again")
else:
    if args.file is None:
        parser.error("watch needs a file")
    episode = record.load_episode(args.file)
    print(
        f"table {episode.seed}: {', '.join(episode.outcome)} after {len(episode.actions)} actions"
    )
    world = record.world_of(episode)
    gym.view(record.Replayed(episode), world, gym.PickTask(), seeds=[episode.seed])
