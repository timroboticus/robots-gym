"""Tasks for a robot arm on a table, and a scripted rule to compare with."""

import numpy as np

from robots_gym._sim import SimConfig
from robots_gym.task import Array, Mask, Observation, Signals, StepResult, Task


class ReachTask(Task):
    """Bring the hand to `goal_m` and keep it there, without touching the table."""

    def __init__(
        self,
        goal_radius_m: float = 0.015,
        hold_s: float = 0.5,
        time_limit_s: float = 8.0,
        progress_reward: float = 10.0,
        near_reward: float = 0.1,
        success_reward: float = 10.0,
        failure_penalty: float = 5.0,
        jerk_penalty: float = 0.02,
    ) -> None:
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
        near = distance < self.goal_radius_m
        self._since_s = np.where(near, self._since_s, time_s)
        success = near & (time_s - self._since_s >= self.hold_s)
        collision = (signals["collided"][:, 0] > 0) & ~success
        power_lost = (signals["powered"][:, 0] == 0) & ~success
        failed = collision | power_lost
        timeout = (time_s - self._start_s >= self.time_limit_s) & ~failed & ~success
        reward = (
            self.progress_reward * (self._distance - distance)
            + self.near_reward * near
            + self.success_reward * success
            - self.failure_penalty * failed
            - self.jerk_penalty * np.square(actions - self._last_action).sum(axis=1)
        )
        self._distance = distance
        self._last_action = actions.copy()
        outcome = {"success": success, "collision": collision, "power_lost": power_lost}
        return StepResult(
            reward.astype(np.float32), success | failed, timeout, outcome | {"timeout": timeout}
        )


class PickTask(Task):
    """Pick up the thing on the table, bring it to `goal_m` and let go of it there.

    The robot can't see the thing yet, so `observe` has only what it measures of itself: this judges
    `PickRule`, which knows where the thing is.
    """

    def __init__(
        self, goal_radius_m: float = 0.03, still_s: float = 0.5, time_limit_s: float = 30.0
    ) -> None:
        self.goal_radius_m = goal_radius_m
        self.still_s = still_s
        self.time_limit_s = time_limit_s

    def bind(self, config: SimConfig, num_envs: int) -> None:
        _needs_arm(config, thing=True)
        self.observation_size = 4 * config.action_size + 9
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
        return _measured(signals, self._last_action, (signals["goal_m"] - signals["hand_m"]) * 5)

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


OPEN_RAD = 1.0
SHUT_RAD = -0.17
# The fixed finger keeps this far from the thing on the way down.
CLEAR_M = 0.008
DOWN = np.array([0.0, -1.0, 0.0])


class PickRule:
    """Picks up the thing from above, brings it to the goal and lets go. With `place=False` it keeps
    holding it `lift_m` above where it was.

    It knows where the thing is from the `true_*` signals, as if from a perfect camera. Where its
    own hand is, it knows from its joints only. Call it with the signals and a mask of the new
    episodes.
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
        self.thing = signals["true_thing_m"].astype(float)
        # Above where it lies: the tips then hold the middle of the block.
        self.height = self.thing[1] + 0.006
        self.across = self._best_side(signals["true_thing_turn"])
        self.fingers = OPEN_RAD
        self.step = "above"

    def _best_side(self, turn: Array) -> Array:
        """The side of the block that takes the least rolling of the hand."""
        x, y, z, w = (float(v) for v in turn)
        side = np.array([1 - 2 * (y * y + z * z), 0.0, 2 * (x * z - w * y)])
        side /= np.linalg.norm(side)
        sides = [side, -side, np.array([side[2], 0, -side[0]]), np.array([-side[2], 0, side[0]])]
        place = [self.thing[0], self.height, self.thing[2]]
        rolls = [abs(self.config.arm_reach(self.angles, place, DOWN, s)[-2]) for s in sides]
        return sides[int(np.argmin(rolls))]

    def act(self, signals: Signals) -> list[float]:
        now_s = float(signals["time_s"][0])
        dt, self.time_s = now_s - self.time_s, now_s
        goal, hand = signals["goal_m"].astype(float), signals["hand_m"].astype(float)
        if not np.isfinite(hand).all():
            return self.config.arm_action(self.angles)
        beside = self.across * CLEAR_M
        up = np.array([0.0, self.lift_m, 0.0])
        grasp = np.array([self.thing[0], self.height, self.thing[2]])
        drop = np.array([goal[0], self.height + 0.003, goal[2]])
        wanted, following = {
            "above": (grasp - beside + up * 0.6, "down"),
            "down": (grasp - beside, "close"),
            "close": (grasp, "lift"),
            "lift": (grasp + up, "carry" if self.place else "hold"),
            "hold": (grasp + up, "hold"),
            "carry": (drop + up, "lower"),
            "lower": (drop, "open"),
            "open": (drop, "leave"),
            "leave": (drop + up * 0.6, "leave"),
        }[self.step]
        arrived = self._approach(wanted, dt)
        waited_s = now_s - self.since_s
        if arrived:
            # Its joints give way under load, so it aims further.
            self.correction = np.clip(self.correction + 0.15 * (wanted - hand), -0.04, 0.04)
        held = self.step in ("close", "lift", "hold", "carry", "lower")
        self.fingers = SHUT_RAD if held else OPEN_RAD
        near = np.linalg.norm(wanted - hand) < 0.004
        ready = waited_s > 0.8 if self.step in ("close", "open") else near or waited_s > 5.0
        if arrived and ready and following != self.step:
            self.step, self.since_s = following, now_s
        across = None if self.step in ("carry", "lower", "open", "leave") else self.across
        target = self.aim + self.correction
        self.angles = self.config.arm_reach(self.angles, target, DOWN, across)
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
