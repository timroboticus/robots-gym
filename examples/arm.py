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
# The depth camera on its post, as in so101.ron: where its lens is, from the base, and half its
# angles of view as tangents.
CAMERA_M = np.array([0.0, 0.5, -0.55]) + 0.0125 * np.array(
    [0.0, -np.sin(np.radians(52)), -np.cos(np.radians(52))]
)
PITCH = np.radians(-52)
SPAN = np.tan(np.radians([87.0 / 2, 58.0 / 2]))
PX = (160, 90)


def in_picture(points: np.ndarray) -> np.ndarray:
    """Places in the frame of the base, as shares of the camera's picture from its top left."""
    x, y, z = _turned(points - CAMERA_M, back=True).T
    return np.stack([(x / -z / SPAN[0] + 1) / 2, (1 - y / -z / SPAN[1]) / 2], 1)


def _turned(v: np.ndarray, back: bool = False) -> np.ndarray:
    """From the camera's frame to the base's: tilted down, then turned by 180 degrees about the
    vertical. Or `back`."""
    cos, sin = np.cos(PITCH), np.sin(PITCH) * (-1 if back else 1)
    if back:
        v = v * [-1, 1, -1]
    x, y, z = v.T
    v = np.stack([x, cos * y - sin * z, sin * y + cos * z], 1)
    return v if back else v * [-1, 1, -1]


def camera_panel(signals: dict) -> list:
    """What the camera sees, brighter where higher, with a box where it last saw the whole thing."""
    w, h = PX
    across = lambda n: (2 * np.arange(n) + 1) / n - 1  # noqa: E731
    rays = np.stack(
        np.broadcast_arrays(across(w) * SPAN[0], -across(h)[:, None] * SPAN[1], -1.0), -1
    )
    points = CAMERA_M + _turned(rays.reshape(-1, 3)) * signals["depth_m"][0][:, None]
    # Brighter is higher above the table, on which the arm stands.
    high = np.clip(np.nan_to_num(points[:, 1], nan=-1) / 0.06, -0.2, 1).reshape(h, w)
    picture = np.stack([90 + 160 * high, 95 + 140 * high, 110 + 60 * high], -1)
    picture = np.where(np.isnan(signals["depth_m"][0]).reshape(h, w, 1), 30, picture)
    picture = picture.clip(0, 255).astype(np.uint8).repeat(3, 0).repeat(3, 1)
    seen, box = signals["thing_seen_m"][0], signals["thing_seen_box"][0]
    if not np.isfinite(seen).all():
        return [("Camera: hasn't seen the whole thing yet", picture, [])]
    side = np.array([box[0], 0, box[1]])
    along = np.array([-box[1], 0, box[0]])
    corners = [seen[:3] + a * side * box[2] / 2 + b * along * box[3] / 2 + [0, c * box[4] / 2, 0]
               for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]  # fmt: skip
    (left, top), (right, bottom) = (f(in_picture(np.array(corners)), 0) for f in (np.min, np.max))
    age = seen[3]
    fresh = age < 0.5
    label = "the thing, now" if fresh else f"where it last saw it, {age:.1f} s ago"
    title = "Camera" if fresh else "Camera: the arm is in the way, or it moved"
    return [(title, picture, [(left, top, right, bottom, label, fresh)])]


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

    def panels(self):
        return camera_panel(self.signals)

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
