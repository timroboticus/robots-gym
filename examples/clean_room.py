"""The humanoid cleans a room from a recipe as an operator asks: the script, or you.

python examples/clean_room.py kitchen 3                     # watch, the scripted operator talks
python examples/clean_room.py kitchen 3 --operator human    # you type the tasks
python examples/clean_room.py --exam 20                     # 20 rooms without a window

Needs $ROBOTS_OBJECTS and $ROBOTS_BODIES.
"""

import argparse
import collections
import resource
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import robots_gym as gym
from robots_gym.chat import Typed
from robots_gym.clean import Cleaning, clean_room
from robots_gym.language import Said
from robots_gym.rooms import ROOM_TYPES

WITH_TABLES = ("living", "kitchen", "bedroom", "child", "office")


def world(kind: str) -> gym.WorldConfig:
    return gym.WorldConfig(
        robot=gym.HUMANOID,
        hands=True,
        furnished=True,
        clean=True,
        room_type=kind,
        mess=2,
        robot_radius_m=0.3,
        picture_px=None,
        battery_soc=(1.0, 1.0),
        lighting=("office", "home"),
    )


def one(args: tuple[str, int, float]):
    kind, seed, most_s = args
    return clean_room(world(kind), seed, most_s=most_s)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("kind", nargs="?", default="living", choices=ROOM_TYPES)
    parser.add_argument("seed", nargs="?", type=int, default=0, help="which room")
    parser.add_argument("--operator", choices=("script", "human"), default="script")
    parser.add_argument("--exam", type=int, default=0, help="clean this many rooms, no window")
    parser.add_argument("--most-s", type=float, default=900.0, help="most simulated s per room")
    parser.add_argument("--jobs", type=int, default=8, help="rooms at once in an exam")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", module="robots_gym")

    if args.exam:
        types = [WITH_TABLES[i % len(WITH_TABLES)] for i in range(args.exam)]
        rooms = [(kind, args.seed + i, args.most_s) for i, kind in enumerate(types)]
        start = time.time()
        with ProcessPoolExecutor(args.jobs) as pool:
            outcomes = list(pool.map(one, rooms))
        kinds: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
        for o in outcomes:
            score = o.score
            print(
                f"{o.kind:8} {o.seed:3}  tidy {score.tidy:.2f} dirt {score.dirt:.2f}"
                f" doors {score.doors:.2f}  fell {o.fell!s:5} {o.fell_doing:22}"
                f" damage {o.damage:.2f}"
                f"  {o.seconds:5.0f} s simulated, {o.wall_s:5.0f} s"
            )
            if o.overlap:
                a, b, depth = o.overlap
                print(f"    {depth * 1000:.0f} mm inside each other: {a} | {b}")
            for r in o.records:
                kinds[r.task.kind.value][r.said.value] += 1
        print("\nTasks by kind and how they ended:")
        for kind, ends in sorted(kinds.items()):
            done = ends[Said.DONE.value]
            print(
                f"  {kind:9} {done:3} of {sum(ends.values()):3} done   "
                + ", ".join(f"{k} {n}" for k, n in ends.most_common())
            )
        total = [o.score.total for o in outcomes]
        falls = sum(o.fell for o in outcomes)
        damage = max(o.damage for o in outcomes)
        simulated = sum(o.seconds for o in outcomes)
        used = resource.getrusage(resource.RUSAGE_CHILDREN)
        cpu_s = used.ru_utime + used.ru_stime
        print(
            f"\nScore {sum(total) / len(total):.2f}, falls {falls} of {len(outcomes)},"
            f" damage {damage:.2f} at most, {simulated:.0f} s simulated"
            f" in {time.time() - start:.0f} s,"
            f" {cpu_s / simulated:.2f} s of processor time per simulated second"
        )
        return

    if args.operator == "human":
        print("Tell the robot what to do; quit ends.")
        task = Cleaning(lambda room, seed: Typed(wait=False), args.seed, most_s=1e9, show=True)
    else:
        task = Cleaning(seed=args.seed, most_s=args.most_s, show=True)
    gym.view(task, world(args.kind), task, seeds=range(args.seed, args.seed + 100))


if __name__ == "__main__":
    main()
