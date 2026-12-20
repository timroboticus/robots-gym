"""Tasks for a robot arm on a table, and a scripted rule to compare with."""

import struct
from pathlib import Path

import numpy as np

from robots_gym._sim import SimConfig
from robots_gym.task import Array, Mask, Observation, Signals, StepResult, Task


class ReachTask(Task):
    """Bring the hand to `goal_m` and keep it there, without touching the table.

    `progress_reward` is for coming 2.7 times nearer, counted from 1 cm off the goal, so that the
    last centimetres pay as much as the first decimetres.

    `damage_penalty` is the price of one whole part or link, of which a step costs `failure_penalty`
    at most. With `end_on_collision=False` an episode goes on after touching something.
    """

    def __init__(
        self,
        goal_radius_m: float = 0.015,
        hold_s: float = 0.5,
        time_limit_s: float = 8.0,
        progress_reward: float = 5.0,
        near_reward: float = 0.1,
        success_reward: float = 20.0,
        failure_penalty: float = 5.0,
        jerk_penalty: float = 0.02,
        damage_penalty: float = 0.0,
        end_on_collision: bool = True,
    ) -> None:
        self.damage_penalty = damage_penalty
        self.end_on_collision = end_on_collision
        self.goal_radius_m = goal_radius_m
        self.hold_s = hold_s
        self.time_limit_s = time_limit_s
        self.progress_reward = progress_reward
        self.near_reward = near_reward
        self.success_reward = success_reward
        self.failure_penalty = failure_penalty
        self.jerk_penalty = jerk_penalty

    def bind(self, config: SimConfig, num_envs: int) -> None:
        _needs_arm(config, thing=False)
        self.observation_size = 4 * config.action_size + 9
        self._last_action = np.zeros((num_envs, config.action_size), np.float32)
        self._can_break = config.damage
        self._rest = np.array(config.rest_action, np.float32)
        self._distance = np.zeros(num_envs, np.float32)
        self._start_s = np.zeros(num_envs, np.float32)
        self._since_s = np.zeros(num_envs, np.float32)

    def reset(self, signals: Signals, mask: Mask) -> None:
        self._last_action[mask] = self._rest
        self._distance[mask] = _distance(signals)[mask]
        self._start_s[mask] = self._since_s[mask] = signals["time_s"][mask, 0]

    def observe(self, signals: Signals) -> Observation:
        return _measured(signals, self._last_action, (signals["goal_m"] - signals["hand_m"]) * 5)

    def step(self, signals: Signals, actions: Array) -> StepResult:
        time_s = signals["time_s"][:, 0]
        distance = _distance(signals)
        # With a silent joint, nobody knows where the hand is.
        lost = np.isnan(distance)
        near = distance < self.goal_radius_m
        self._since_s = np.where(near, self._since_s, time_s)
        success = near & (time_s - self._since_s >= self.hold_s)
        collision = (signals["collided"][:, 0] > 0) & ~success & self.end_on_collision
        power_lost = (signals["powered"][:, 0] == 0) & ~success
        broken = (signals["true_broken"][:, 0] > 0) | (lost & (signals["powered"][:, 0] > 0))
        broken &= ~success & self._can_break
        failed = collision | power_lost | broken
        timeout = (time_s - self._start_s >= self.time_limit_s) & ~failed & ~success
        reward = (
            self.progress_reward
            * np.nan_to_num(np.log((self._distance + 0.01) / (distance + 0.01)))
            + self.near_reward * near
            + self.success_reward * success
            - self.failure_penalty * failed
            - self.jerk_penalty * np.square(actions - self._last_action).sum(axis=1)
        )
        if self.damage_penalty:
            cost = self.damage_penalty * signals["true_harm"].sum(axis=1)
            reward -= np.minimum(cost, self.failure_penalty)
        self._distance = distance
        self._last_action = actions.copy()
        outcome = {"success": success, "collision": collision, "power_lost": power_lost}
        if self._can_break:
            outcome["broken"] = broken
        return StepResult(
            reward.astype(np.float32), success | failed, timeout, outcome | {"timeout": timeout}
        )


class PickTask(Task):
    """Pick up the thing on the table, bring it to `goal_m` and let go of it there.

    `observe` has what the robot measures of itself, where its camera last saw the thing, and the
    goal.
    """

    def __init__(
        self, goal_radius_m: float = 0.03, still_s: float = 0.5, time_limit_s: float = 30.0
    ) -> None:
        self.goal_radius_m = goal_radius_m
        self.still_s = still_s
        self.time_limit_s = time_limit_s

    def bind(self, config: SimConfig, num_envs: int) -> None:
        _needs_arm(config, thing=True)
        self.observation_size = 4 * config.action_size + 19
        self._last_action = np.zeros((num_envs, config.action_size), np.float32)
        self._rest = np.array(config.rest_action, np.float32)
        self._lies_m = np.zeros(num_envs, np.float32)
        self._at = np.zeros((num_envs, 3), np.float32)
        self._start_s = np.zeros(num_envs, np.float32)
        self._since_s = np.zeros(num_envs, np.float32)

    def reset(self, signals: Signals, mask: Mask) -> None:
        self._last_action[mask] = self._rest
        self._at[mask] = signals["true_thing_m"][mask]
        self._lies_m[mask] = signals["true_thing_m"][mask, 1]
        self._start_s[mask] = self._since_s[mask] = signals["time_s"][mask, 0]

    def observe(self, signals: Signals) -> Observation:
        to_goal = (signals["goal_m"] - signals["hand_m"]) * 5
        return np.column_stack([_measured(signals, self._last_action, to_goal), _seen(signals)])

    def step(self, signals: Signals, actions: Array) -> StepResult:
        time_s, at = signals["time_s"][:, 0], signals["true_thing_m"]
        off = np.linalg.norm((at - signals["goal_m"])[:, [0, 2]], axis=1)
        lies = np.abs(at[:, 1] - self._lies_m) < 0.005
        still = np.linalg.norm(at - self._at, axis=1) < 0.002
        there = (off < self.goal_radius_m) & lies & (signals["true_held"][:, 0] == 0)
        self._at = np.where((there & still)[:, None], self._at, at)
        self._since_s = np.where(there & still, self._since_s, time_s)
        success = time_s - self._since_s >= self.still_s
        dropped = at[:, 1] < -0.05
        power_lost = (signals["powered"][:, 0] == 0) & ~success & ~dropped
        failed = dropped | power_lost
        timeout = (time_s - self._start_s >= self.time_limit_s) & ~failed & ~success
        self._last_action = actions.copy()
        return StepResult(
            success.astype(np.float32),
            success | failed,
            timeout,
            {"success": success, "dropped": dropped, "power_lost": power_lost, "timeout": timeout},
        )


def _needs_arm(config: SimConfig, thing: bool) -> None:
    if config.rest_action is None:
        raise ValueError("this task needs a robot arm, such as SO101")
    if (dict(config.columns)["true_thing_m"] > 0) != thing:
        raise ValueError(f"this task needs WorldConfig(thing={'...' if thing else None})")


def _distance(signals: Signals) -> Array:
    return np.linalg.norm(signals["goal_m"] - signals["hand_m"], axis=1)


def _measured(signals: Signals, last_action: Array, to_goal: Array) -> Array:
    columns = [
        signals["joint_angles_rad"] / 2,
        signals["joint_speeds_rad_s"] / 3,
        signals["joint_currents_a"],
        signals["hand_m"] * 4,
        signals["hand_points"],
        to_goal,
        last_action,
    ]
    return np.nan_to_num(np.column_stack(columns)).astype(np.float32)


def _seen(signals: Signals) -> Array:
    """From the hand to the thing, how long ago it was seen, and the box around it. Only 0 before
    that."""
    at, age_s = signals["thing_seen_m"][:, :3], signals["thing_seen_m"][:, 3:]
    box = signals["thing_seen_box"] * [1, 1, 10, 10, 10]
    columns = [(at - signals["hand_m"]) * 5, np.isfinite(age_s), np.clip(age_s / 5, 0, 1), box]
    return np.nan_to_num(np.column_stack(columns)).astype(np.float32)


SHUT_RAD = -0.17
# Faster, the finger hits the thing so hard that it breaks 20 times sooner.
SHUT_RAD_S = 1.5
# The fingers only close this far without anything between them.
EMPTY_RAD = -0.1
# The gripper opens this far for things up to `SMALL_M` wide, and else as far as it can be of use.
OPEN_RAD = 1.0
WIDE_OPEN_RAD = 1.5
SMALL_M = 0.055
# The fixed finger keeps this far from the thing on the way down.
CLEAR_M = 0.008
# From the fixed finger to the place in the hand that `hand_m` means.
HALF_M = 0.02
# How far the place between the fingers can be below the top of a thing before the palm touches it.
DEEP_M = 0.045
LOWEST_M = 0.016
# A ball rolls: the camera has to see a thing further away than this before the rule plans again.
MOVED_M = 0.008
# Further from the goal than this, it tries again.
MISPLACED_M = 0.025
# For looking, the arm turns this far to the side.
ASIDE_RAD = 1.6
DOWN = np.array([0.0, -1.0, 0.0])


class PickRule:
    """Picks up the thing from above, brings it to the goal and lets go. With `place=False` it keeps
    holding it `lift_m` above where it was.

    It knows where the thing is from its camera (`thing_seen_m` and `thing_seen_box`), and where its
    own hand is from its joints. If the arm hides the thing, it turns aside first, and it
    tries again if it sees the thing in the wrong place. Call it with the signals and a mask of the
    new episodes.
    """

    def __init__(self, config: SimConfig, place: bool = True, lift_m: float = 0.1) -> None:
        self._config = config
        self._place = place
        self._lift_m = lift_m
        self._arms: dict[int, _Pick] = {}

    def __call__(self, signals: Signals, first: Mask) -> Array:
        rows = []
        for i in range(len(first)):
            mine = {name: column[i] for name, column in signals.items()}
            if first[i] or i not in self._arms:
                self._arms[i] = _Pick(self._config, mine, self._place, self._lift_m)
            rows.append(self._arms[i].act(mine))
        return np.array(rows, np.float32)

    def steps(self) -> list[str]:
        """What every arm is doing."""
        return [self._arms[i].step for i in sorted(self._arms)]


class _Pick:
    SPEED_MPS = 0.15
    # Long enough for several pictures.
    LOOK_S = 0.8

    def __init__(self, config: SimConfig, signals: Signals, place: bool, lift_m: float) -> None:
        self.config = config
        self.place = place
        self.lift_m = lift_m
        self.time_s = self.since_s = float(signals["time_s"][0])
        rest = config.rest_action
        assert rest is not None
        self.angles = config.arm_angles(rest)
        self.aim = np.array(config.arm_hand(self.angles)[0])
        self.correction = np.zeros(3)
        self.fingers = OPEN_RAD
        self.step = "look"

    def act(self, signals: Signals) -> list[float]:
        now_s = float(signals["time_s"][0])
        if self.step == "look":
            if now_s - self.since_s < self.LOOK_S:
                return self.config.arm_action(self.angles)
            if signals["thing_seen_m"][3] < 0.5:
                self._plan(signals)
                self.aim = np.array(self.config.arm_hand(self.angles)[0])
                self.correction = np.zeros(3)
                self.step, self.since_s = "above", now_s
            else:
                # Away from the side that the arm is on now.
                self.angles[0] = -ASIDE_RAD if self.angles[0] > 0 else ASIDE_RAD
                self.since_s = now_s + 1.0
                return self.config.arm_action(self.angles)
        return self._move(signals, now_s)

    def _plan(self, signals: Signals) -> None:
        self.thing = signals["thing_seen_m"][:3].astype(float)
        x, z, narrow, wide, high = signals["thing_seen_box"].astype(float)
        small = narrow < SMALL_M
        self.open = OPEN_RAD if small else WIDE_OPEN_RAD
        # Higher up, the hand can't point down.
        self.carry_m = float(np.clip(0.15 - (high - DEEP_M), 0.03, self.lift_m))
        # The thing touches the fixed finger, so its middle is elsewhere in a hand that holds more.
        self.beside_m = narrow / 2 - HALF_M
        # The tip of the moving finger ends up higher, the wider it is open.
        middle = high / 2 + 0.006 - 0.4 * max(narrow - 2 * HALF_M, 0.0)
        stands_m = self.thing[1] - high / 2
        self.height = stands_m + max(middle, high - DEEP_M, LOWEST_M)
        self.across = self._best_side(np.array([x, 0.0, z]), wide < SMALL_M)

    def _best_side(self, side: Array, also_other: bool) -> Array:
        """The way to close the fingers that takes the least rolling of the hand."""
        sides = [side, -side]
        if also_other:
            sides += [np.array([side[2], 0, -side[0]]), np.array([-side[2], 0, side[0]])]
        place = [self.thing[0], self.height, self.thing[2]]
        rolls = [abs(self.config.arm_reach(self.angles, place, DOWN, s)[-2]) for s in sides]
        return sides[int(np.argmin(rolls))]

    def _move(self, signals: Signals, now_s: float) -> list[float]:
        dt, self.time_s = now_s - self.time_s, now_s
        goal, hand = signals["goal_m"].astype(float), signals["hand_m"].astype(float)
        if not np.isfinite(hand).all():
            return self.config.arm_action(self.angles)
        seen = signals["thing_seen_m"].astype(float)
        fresh = seen[3] < 0.3
        if self.step == "above" and fresh and np.linalg.norm(seen[:3] - self.thing) > MOVED_M:
            self._plan(signals)
        clear = self.across * CLEAR_M
        over, up = np.array([0.0, 0.06, 0.0]), np.array([0.0, self.carry_m, 0.0])
        grasp = np.array([self.thing[0], self.height, self.thing[2]]) - self.across * self.beside_m
        # The hand has turned on the way.
        across = np.array(self.config.arm_hand(signals["joint_angles_rad"])[2])
        drop = np.array([goal[0], self.height + 0.003, goal[2]])
        drop -= across * [1, 0, 1] * self.beside_m
        wanted, following = {
            "above": (grasp - clear + over, "down"),
            "down": (grasp - clear, "close"),
            "close": (grasp, "lift"),
            "lift": (grasp + up, "carry" if self.place else "hold"),
            "hold": (grasp + up, "hold"),
            "carry": (drop + up, "lower"),
            "lower": (drop, "open"),
            "open": (drop, "leave"),
            "leave": (drop + over, "leave"),
        }[self.step]
        arrived = self._approach(wanted, dt)
        waited_s = now_s - self.since_s
        if arrived:
            # Its joints give way under load, so it aims further.
            self.correction = np.clip(self.correction + 0.15 * (wanted - hand), -0.04, 0.04)
        held = self.step in ("close", "lift", "hold", "carry", "lower")
        self.fingers = max(SHUT_RAD, self.fingers - SHUT_RAD_S * dt) if held else self.open
        near = np.linalg.norm(wanted - hand) < 0.004
        if self.step == "above":
            # Rolled and open before it goes down around the thing.
            off = signals["joint_angles_rad"] - [*self.angles[:-1], self.fingers]
            near &= np.abs(off).max() < 0.15
        ready = waited_s > 0.8 if self.step in ("close", "open") else near or waited_s > 5.0
        ready &= self.step != "close" or self.fingers == SHUT_RAD
        if arrived and ready and following != self.step:
            missed = self.step == "lift" and signals["joint_angles_rad"][-1] < EMPTY_RAD
            self.step, self.since_s = "look" if missed else following, now_s
        misplaced = fresh and np.linalg.norm((seen[:3] - goal)[[0, 2]]) > MISPLACED_M
        if arrived and self.step == "leave" and misplaced:
            # It fell over, rolled away or was never in the hand.
            self.step, self.since_s = "look", now_s
        keep = None if self.step in ("carry", "lower", "open", "leave") else self.across
        target = self.aim + self.correction
        self.angles = self.config.arm_reach(self.angles, target, DOWN, keep)
        return self.config.arm_action([*self.angles[:-1], self.fingers])

    def _approach(self, wanted: Array, dt: float) -> bool:
        """Moves the aim around the base, not across it. True once it is there."""
        most = self.SPEED_MPS * dt
        out, to = np.hypot(self.aim[0], self.aim[2]), np.hypot(wanted[0], wanted[2])
        side, towards = (np.arctan2(p[0], -p[2]) for p in (self.aim, wanted))
        left = np.array([to - out, (towards - side) * to, wanted[1] - self.aim[1]])
        share = min(1.0, most / max(float(np.linalg.norm(left)), 1e-9))
        out, side = out + share * (to - out), side + share * (towards - side)
        height = self.aim[1] + share * (wanted[1] - self.aim[1])
        self.aim = np.array([out * np.sin(side), height, -out * np.cos(side)])
        return share == 1.0


class ArmPolicy:
    """A network that practised `PickTask` on the graphics card (`policy.bin` of `go-task arm:train`
    in training). Call it with the observations of `PickTask`. With a joint that tells nothing it
    holds still, or it would hit things."""

    # Most that a decision changes the last target, the gripper's last.
    STEP_RAD = (0.08, 0.08, 0.08, 0.08, 0.08, 0.15)

    def __init__(self, config: SimConfig, file: str | Path) -> None:
        low, high = (np.array(config.arm_angles([end] * config.action_size)) for end in (-1.0, 1.0))
        self._step = 2 * np.array(self.STEP_RAD) / (high - low)
        data, at = Path(file).read_bytes(), 4
        self._layers = []
        for _ in range(struct.unpack_from("<I", data)[0]):
            rows, columns = struct.unpack_from("<II", data, at)
            values = np.frombuffer(data, "<f4", rows * (columns + 1), at + 8)
            self._layers.append((values[: rows * columns].reshape(rows, columns), values[-rows:]))
            at += 8 + 4 * len(values)

    @property
    def macs(self) -> int:
        """For `WorldConfig.macs`."""
        return sum(weights.size for weights, _ in self._layers)

    def __call__(self, observation: Observation, first: Mask | None = None) -> Array:
        assert isinstance(observation, np.ndarray)
        x = observation
        for i, (weights, biases) in enumerate(self._layers):
            if i:
                x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
            x = x @ weights.T + biases
        size = len(self._step)
        # The last action, which is the target that its joints go for, is in what it observes.
        last = observation[:, 3 * size + 9 : 4 * size + 9]
        # Angle, speed and current of a joint are only all 0 where its servo is dead or off.
        silent = (observation[:, : 3 * size].reshape(-1, 3, size) == 0).all(axis=1).any(axis=1)
        step = np.where(silent[:, None], 0, self._step * np.clip(x, -1, 1))
        return np.clip(last + step, -1, 1).astype(np.float32)
