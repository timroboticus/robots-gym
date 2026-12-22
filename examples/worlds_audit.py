"""Builds every kind of world with every robot and lists what passes through something else.

python examples/worlds_audit.py                 # 100 seeds of each
python examples/worlds_audit.py --seeds 10 --robots duck --worlds rooms stairs

Needs $ROBOTS_OBJECTS and $ROBOTS_BODIES. Prints, for each robot and world, how many seeds had
solids inside each other by more than --tolerance-mm right after the start, how many could not be
built (such as a course that found no room for its post), and the CPU seconds that one simulated
second takes on one thread. Run it under `taskset -c 0-3` to see a computer of 4 threads. Exits
with 1 if anything overlapped.
"""

import argparse
import time
import warnings
from collections.abc import Iterator

import numpy as np

import robots_gym as gym

ROBOTS = {
    "rover": dict(robot=gym.ROVER_PI),
    "duck": dict(robot=gym.OPEN_DUCK_MINI, robot_radius_m=0.2),
    "humanoid": dict(robot=gym.HUMANOID, robot_radius_m=0.3),
    "so101": dict(robot=gym.SO101),
    "lekiwi": dict(robot=gym.LEKIWI, robot_radius_m=0.3),
}
PLACES = ("open", "wall", "corner", "gap", "table", "steps")
ON_LEGS = ("duck", "humanoid")
FALLEN = ("humanoid",)
FIXED = ("floor", *gym.NINJA_STATIONS)


def worlds(robot: str) -> Iterator[tuple[str, list[dict]]]:
    """Each kind of world, as the settings of its variants. Seeds are shared out among them."""
    if robot == "so101":
        yield "table", [dict(), dict(thing="block")]
        return
    yield "arena", [dict(), dict(arena_size_m=8.0, obstacles=40, obstacle_size_m=(0.2, 1.0))]
    yield "terrain", [dict(terrain=(0.0, 1.0)), dict(terrain=(1.0, 1.0), obstacles=25)]
    if robot in ON_LEGS:
        yield "stairs", [dict(arena_size_m=12.0, stairs_m=(0.04, 0.12))]
        yield "terrain+stairs", [dict(arena_size_m=12.0, stairs_m=(0.04, 0.12), terrain=(0.5, 1.0))]
    if robot in FALLEN:
        yield "course", [dict(course=True, arena_size_m=10.0), dict(course=True, furnished=True)]
        ninja = dict(ninja=(0.0, 1.0), arena_size_m=36.0, obstacles=0)
        yield "ninja", [ninja] + [dict(ninja, ninja_stations=(s,)) for s in gym.NINJA_STATIONS]
        yield "fallen", [dict(fallen=True, fallen_where=p, arena_size_m=6.0) for p in PLACES]
    yield (
        "rooms",
        [dict(furnished=True)] + [dict(furnished=True, room_type=kind) for kind in gym.ROOM_TYPES],
    )


class Still(gym.Task):
    observation_size = 1

    def bind(self, config, num_envs):
        self.action_size = config.action_size

    def reset(self, signals, mask):
        pass

    def observe(self, signals):
        return np.zeros((len(signals["time_s"]), 1), np.float32)

    def step(self, signals, actions):
        never = np.zeros(len(actions), np.bool_)
        return gym.StepResult(np.zeros(len(actions), np.float32), never, never, {})


def audit(
    world: gym.WorldConfig, seeds: list[int], tolerance_m: float, batch: int
) -> tuple[list[str], set[int], list[int]]:
    """What passes through something, where it did, and the seeds that can't be built."""
    found, bad, unbuilt = [], set(), []
    for start in range(0, len(seeds), batch):
        chunk = seeds[start : start + batch]
        try:
            env = gym.RobotVectorEnv(len(chunk), world, Still(), threads=min(4, len(chunk)))
            env.reset(options={"episode_seeds": chunk})
        except ValueError:
            if len(chunk) == 1:
                unbuilt += chunk
                continue
            for seed in chunk:
                more, worse, never = audit(world, [seed], tolerance_m, 1)
                found, bad, unbuilt = found + more, bad | worse, unbuilt + never
            continue
        for i, seed in enumerate(chunk):
            for a, b, depth_m, _ in env.penetrations(i, tolerance_m):
                # The boxes of a ninja lane are fixed, and reach into the floor and each other.
                if all(name.split("/")[:2][-1] in FIXED for name in (a, b)):
                    continue
                found.append(f"seed {seed}: {a} in {b} by {depth_m * 1e3:.1f} mm")
                bad.add(seed)
        env.close()
    return found, bad, unbuilt


def cost(world: gym.WorldConfig, seconds: float, seed: int) -> float:
    """CPU seconds per simulated second, on one thread."""
    task = Still()
    env = gym.RobotVectorEnv(1, world, task, threads=1)
    env.reset(options={"episode_seeds": [seed]})
    actions = np.zeros((1, task.action_size), np.float32)
    steps = round(seconds * world.control_hz)
    began = time.process_time()
    for _ in range(steps):
        env.step(actions)
    spent = time.process_time() - began
    env.close()
    return spent / seconds


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--seeds", type=int, default=100, help="of each robot and world")
    parser.add_argument("--robots", nargs="*", default=list(ROBOTS), choices=list(ROBOTS))
    parser.add_argument("--worlds", nargs="*", default=None, help="kinds of world, all by default")
    parser.add_argument("--tolerance-mm", type=float, default=1.0)
    parser.add_argument("--seconds", type=float, default=5.0, help="simulated, to measure the cost")
    parser.add_argument("--batch", type=int, default=4, help="simulations at once")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", module="robots_gym")
    overlapping = 0
    head = f"{'robot':<9} {'world':<14} {'seeds':>5} {'overlap':>7} {'unbuilt':>7}"
    print(f"{head} {'cpu s/sim s':>11}", flush=True)
    for robot in args.robots:
        for kind, variants in worlds(robot):
            if args.worlds and kind not in args.worlds:
                continue
            found, bad, unbuilt, costs = [], set(), [], []
            for i, settings in enumerate(variants):
                seeds = list(range(args.seeds))[i :: len(variants)]
                world = gym.WorldConfig(**ROBOTS[robot], picture_px=None, **settings)
                more, worse, never = audit(world, seeds, args.tolerance_mm / 1e3, args.batch)
                found, bad, unbuilt = found + more, bad | worse, unbuilt + never
                if len(never) < len(seeds):
                    costs.append(cost(world, args.seconds, sorted(set(seeds) - set(never))[0]))
            overlapping += len(bad)
            spent = f"{max(costs):.2f}" if costs else "-"
            line = (
                f"{robot:<9} {kind:<14} {args.seeds:>5} {len(bad):>7} {len(unbuilt):>7} {spent:>11}"
            )
            print(line, flush=True)
            for line in found[:10]:
                print("   ", line, flush=True)
    return 1 if overlapping else 0


if __name__ == "__main__":
    raise SystemExit(main())
