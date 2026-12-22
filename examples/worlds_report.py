"""What the worlds of each scenario are like: their settings, and text histograms of what the
simulator drew for their test seeds. Scenarios whose robot or objects are missing are skipped.

python examples/worlds_report.py                       # every scenario, 20 worlds each
python examples/worlds_report.py rover-goal --worlds 50 --level 0.5
python examples/worlds_report.py --check               # also: the same seeds give the same worlds
"""

import argparse
import hashlib
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

import robots_gym as gym
from robots_gym import LIGHTING, RobotVectorEnv
from robots_gym.scenarios import SCENARIOS, Scenario


class Look(gym.Task):
    """Nothing ends it and nothing is observed: for any robot."""

    observation_size = 1

    def bind(self, config, num_envs):
        pass

    def reset(self, signals, mask):
        pass

    def observe(self, signals):
        return np.zeros((len(signals["time_s"]), 1), np.float32)

    def step(self, signals, actions):
        never = np.zeros(len(actions), np.bool_)
        return gym.StepResult(np.zeros(len(actions), np.float32), never, never, {})


def histogram(name: str, values: np.ndarray, unit: str, bins: int = 6) -> None:
    values = values[np.isfinite(values)]
    if not len(values):
        return
    print(f"  {name} ({unit}), {len(values)} worlds:")
    if values.min() == values.max():
        print(f"    all {values.min():.2f}")
        return
    counts, edges = np.histogram(values, bins)
    for count, low, high in zip(counts, edges, edges[1:], strict=False):
        print(f"    {low:7.2f} to {high:7.2f} {'#' * count}")


def counts(name: str, values: list[str]) -> None:
    print(f"  {name}:")
    for value, count in Counter(values).most_common(12):
        print(f"    {value:24} {'#' * count}")


def settings(scenario: Scenario) -> None:
    world = scenario.world
    print(f"{scenario.name}: {Path(world.robot).stem}")
    shown = {
        "room type": world.room_type or ("furnished" if world.furnished else "arena"),
        "mess": world.mess,
        "wind (m/s)": world.wind_mps,
        "visibility (m)": world.visibility_m,
        "floor": world.floor,
        "floor friction": world.floor_friction,
        "steps (m)": world.stairs_m,
        "wear": world.wear,
    }
    print("  " + ", ".join(f"{k} {v}" for k, v in shown.items() if v is not None))


def first_look(scenario: Scenario, seeds: list[int]) -> str:
    env = RobotVectorEnv(len(seeds), scenario.world, Look())
    signals = env.reset(options={"episode_seeds": seeds})[1]["signals"]
    digest = hashlib.sha256()
    for name in sorted(signals):
        if isinstance(signals[name], np.ndarray):
            digest.update(np.ascontiguousarray(signals[name]).tobytes())
    return digest.hexdigest()


def report(scenario: Scenario, worlds: int, check: bool) -> None:
    seeds = list(scenario.seeds(worlds))
    env = RobotVectorEnv(worlds, scenario.world, Look())
    signals = env.reset(options={"episode_seeds": seeds})[1]["signals"]
    settings(scenario)
    histogram("way to the goal", signals["true_distance_m"][:, 0], "m")
    if signals["true_wind_mps"].shape[1]:
        histogram("wind", np.linalg.norm(signals["true_wind_mps"], axis=1), "m/s")
    lit = signals["lighting"][:, 0].astype(int)
    if (lit >= 0).any():
        counts("light", [LIGHTING[i] if i >= 0 else "none" for i in lit])
    histogram("battery", signals["battery_soc"][:, 0], "charge")
    if scenario.world.room_type:
        classes = [item.cls for i in range(worlds) for item in env.room(i).items()]
        counts("objects", classes)
    if check:
        same = first_look(scenario, seeds[:4]) == first_look(scenario, seeds[:4])
        print(f"  same seeds, same worlds: {'yes' if same else 'NO'}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("scenarios", nargs="*", metavar="SCENARIO", help=", ".join(SCENARIOS))
    parser.add_argument("--worlds", type=int, default=20)
    parser.add_argument("--level", type=float, default=0.0, help="WorldConfig.at(level)")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    warnings.filterwarnings("ignore", module="robots_gym")
    for name in args.scenarios or SCENARIOS:
        scenario = SCENARIOS[name].at(args.level)
        try:
            report(scenario, args.worlds, args.check)
        except (OSError, ValueError) as e:
            print(f"{name}: skipped ({str(e).splitlines()[0]})")


if __name__ == "__main__":
    main()
