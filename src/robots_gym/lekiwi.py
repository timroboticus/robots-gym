"""An errand for a robot arm that drives, and a scripted rule that does it."""

import numpy as np

from robots_gym._sim import SimConfig
from robots_gym.arm import OPEN_RAD, SHUT_RAD, PickRule
from robots_gym.task import Array, Mask, Observation, Signals, StepResult, Task

MOVES = 3
DOWN = [0.0, -1.0, 0.0]


class FetchTask(Task):
    """Bring the thing on the floor back to where the robot started, and let go of it there.

    The robot isn't told where the thing is, so `observe` has only what it measures of itself: this
    judges `FetchRule`, which knows it.
    """

    def __init__(
        self, goal_radius_m: float = 0.1, still_s: float = 0.5, time_limit_s: float = 90.0
    ) -> None:
        self.goal_radius_m = goal_radius_m
        self.still_s = still_s
        self.time_limit_s = time_limit_s

    def bind(self, config: SimConfig, num_envs: int) -> None:
        self._base_m = _needs_thing(config)
        self.observation_size = 3 * (config.action_size - MOVES) + 3 + config.action_size
        self._last_action = np.zeros((num_envs, config.action_size), np.float32)
        self._lies_m = np.zeros(num_envs, np.float32)
        self._start_s = np.zeros(num_envs, np.float32)
        self._since_s = np.zeros(num_envs, np.float32)

    def reset(self, signals: Signals, mask: Mask) -> None:
        self._last_action[mask] = 0.0
        self._lies_m[mask] = signals["true_thing_m"][mask, 1]
        self._start_s[mask] = self._since_s[mask] = signals["time_s"][mask, 0]

    def observe(self, signals: Signals) -> Observation:
        columns = [
            signals["joint_angles_rad"] / 2,
            signals["joint_speeds_rad_s"] / 3,
            signals["joint_currents_a"],
            signals["odometry"],
            self._last_action,
        ]
        return np.nan_to_num(np.column_stack(columns)).astype(np.float32)

    def step(self, signals: Signals, actions: Array) -> StepResult:
        time_s = signals["time_s"][:, 0]
        at = _on_floor(signals, signals["true_thing_m"] + self._base_m)
        off = np.linalg.norm(at - signals["goal"], axis=1)
        lies = np.abs(signals["true_thing_m"][:, 1] - self._lies_m) < 0.005
        there = (off < self.goal_radius_m) & lies & (signals["true_held"][:, 0] == 0)
        self._since_s = np.where(there, self._since_s, time_s)
        success = time_s - self._since_s >= self.still_s
        tipped = (signals["true_up"][:, 0] < 0.7) & ~success
        power_lost = (signals["powered"][:, 0] == 0) & ~success & ~tipped
        timeout = (time_s - self._start_s >= self.time_limit_s) & ~tipped & ~power_lost & ~success
        self._last_action = actions.copy()
        outcome = {"success": success, "tipped": tipped, "power_lost": power_lost}
        return StepResult(
            success.astype(np.float32),
            success | tipped | power_lost,
            timeout,
            outcome | {"timeout": timeout},
        )


def _needs_thing(config: SimConfig) -> Array:
    """Where the arm's base is on the robot."""
    if config.arm_base_m is None or dict(config.columns)["true_thing_m"] == 0:
        raise ValueError("this needs a robot that drives an arm, such as LEKIWI, and `thing`")
    return np.array(config.arm_base_m)


def _on_floor(signals: Signals, place: Array) -> Array:
    """A place in the frame of the robot, as x and z in the room."""
    heading = signals["true_heading"][:, 0]
    sin, cos = np.sin(heading), np.cos(heading)
    x, z = place[:, 0], place[:, 2]
    turned = np.column_stack([cos * x + sin * z, cos * z - sin * x])
    return signals["true_position"][:, [0, 2]] + turned


class ArmAlone:
    """What `PickRule` needs to know of the arm."""

    def __init__(self, config: SimConfig) -> None:
        rest = config.rest_action
        assert rest is not None
        self.rest_action = rest[MOVES:]
        self.arm_action = config.arm_action
        self.arm_angles = config.arm_angles
        self.arm_hand = config.arm_hand
        self.arm_reach = config.arm_reach


class FetchRule:
    """Drives to the thing, picks it up, drives back with it and puts it down.

    It knows where the thing, the start and the robot itself are from the `true_*` signals, as if
    from a perfect map. Call it with the signals and a mask of the new episodes.
    """

    def __init__(self, config: SimConfig) -> None:
        self._base_m = _needs_thing(config)
        self._config = config
        self._robots: dict[int, _Fetch] = {}

    def __call__(self, signals: Signals, first: Mask) -> Array:
        rows = []
        for i in range(len(first)):
            mine = {name: column[i : i + 1] for name, column in signals.items()}
            if first[i] or i not in self._robots:
                self._robots[i] = _Fetch(self._config, self._base_m)
            rows.append(self._robots[i].act(mine))
        return np.array(rows, np.float32)

    def steps(self) -> list[str]:
        """What every robot is doing."""
        return [self._robots[i].step for i in sorted(self._robots)]


class _Fetch:
    # Ahead of the arm's first axis: where it picks things up and puts them down.
    REACH_M = 0.2
    LOWER_MPS = 0.08

    def __init__(self, config: SimConfig, base_m: Array) -> None:
        self.config = config
        self.base_m = base_m
        rest = config.rest_action
        assert rest is not None
        self.arm = rest[MOVES:]
        self.pick = PickRule(ArmAlone(config), place=False)  # type: ignore[arg-type]
        self.picking = False
        self.step = "go"
        self.since_s = 0.0
        self.time_s: float | None = None
        self.aim = np.zeros(3)
        self.angles: list[float] = []

    def act(self, signals: Signals) -> list[float]:
        now_s = float(signals["time_s"][0, 0])
        dt = now_s - self.time_s if self.time_s is not None else 0.0
        self.time_s = now_s
        moves = [0.0] * MOVES
        step = self.step
        if step == "go":
            moves, there = self._drive(signals["true_thing_m"][0], dt)
            step = "pick" if there else step
        elif step == "pick":
            self._hold(signals)
            step = "home" if self.pick.steps() == ["hold"] else step
            if now_s - self.since_s > 15.0:
                step = "again"
        elif step == "again":
            # Lost it: back to how it started, and another try.
            rest = self.config.rest_action
            assert rest is not None
            self.arm, self.picking = rest[MOVES:], False
            step = "go" if now_s - self.since_s > 2.0 else step
        elif step == "home":
            self._hold(signals)
            if signals["true_held"][0, 0] == 0 and now_s - self.since_s > 0.5:
                step = "again"
            else:
                moves, there = self._drive(self._start(signals), dt)
                step = "lower" if there else step
            if step == "lower":
                self.angles = self.config.arm_angles(self.arm)
                self.aim = np.array(self.config.arm_hand(self.angles)[0])
        elif step == "lower":
            self._lift(-dt)
            down = signals["true_thing_m"][0, 1] < self.lies_m + 0.003
            step = "open" if down or now_s - self.since_s > 4.0 else step
        elif step == "open":
            self.arm = self.config.arm_action([*self.angles[:-1], OPEN_RAD])
            step = "leave" if now_s - self.since_s > 0.8 else step
        elif step == "leave" and now_s - self.since_s < 1.0:
            self._lift(dt, OPEN_RAD)
        if step != self.step:
            self.step, self.since_s = step, now_s
        return [*moves, *self.arm]

    def _start(self, signals: Signals) -> Array:
        """Where it started, in the frame of the arm's base."""
        away = (signals["goal"] - signals["true_position"][:, [0, 2]])[0]
        heading = signals["true_heading"][0, 0]
        sin, cos = np.sin(heading), np.cos(heading)
        own = np.array([cos * away[0] - sin * away[1], 0.0, sin * away[0] + cos * away[1]])
        return own - self.base_m

    def _drive(self, place: Array, dt: float) -> tuple[list[float], bool]:
        """Brings a place, in the frame of the arm's base, to where the arm works."""
        ahead, right = -place[2] - self.REACH_M, place[0]
        bearing = np.arctan2(place[0], -place[2] - self.base_m[2])
        turn = np.clip(2.0 * bearing, -1.0, 1.0)
        away = np.hypot(ahead, right)
        if abs(bearing) > 0.3 and away > 0.1:
            return [0.0, 0.0, float(turn)], False
        speed = min(1.0, 10.0 * away) / max(away, 1e-6)
        return [float(ahead * speed), float(right * speed), float(turn)], bool(away < 0.008)

    def _hold(self, signals: Signals) -> None:
        if not self.picking:
            self.lies_m = float(signals["true_thing_m"][0, 1])
        x, y, z, w = signals["true_thing_turn"][0]
        side = [1 - 2 * (y * y + z * z), 2 * (x * z - w * y)]
        signals = signals | {
            "goal_m": np.zeros((1, 3)),
            # It has no camera that measures distances.
            "thing_seen_m": np.array([[*signals["true_thing_m"][0], 0.0]]),
            "thing_seen_box": np.array([self._box(side)]),
        }
        self.arm = self.pick(signals, np.array([not self.picking]))[0].tolist()
        self.picking = True

    def _box(self, side: list[float]) -> list[float]:
        size = self.config.true_thing_size_m
        assert size is not None
        wide, high, deep = size
        if wide <= deep:
            return [*side, wide, deep, high]
        return [side[1], -side[0], deep, wide, high]

    def _lift(self, dt: float, fingers: float = SHUT_RAD) -> None:
        self.aim[1] += self.LOWER_MPS * dt
        angles = self.config.arm_reach(self.angles, self.aim.tolist(), DOWN)
        self.angles = [*angles[:-1], fingers]
        self.arm = self.config.arm_action(self.angles)
