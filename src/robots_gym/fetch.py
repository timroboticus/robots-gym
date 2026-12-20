"""A rule for an arm that drives, which fetches what it sees, with what the robot measures."""

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from robots_gym._sim import SimConfig
from robots_gym.arm import DOWN, EMPTY_RAD, OPEN_RAD, SHUT_RAD, PickRule
from robots_gym.lekiwi import MOVES, ArmAlone
from robots_gym.task import Array, Signals

BASE_HIGH_M = 0.036
"""From the floor to the robot's own frame."""
LOOK_RAD = (0.0, -0.3, -0.4, 1.6, -1.57, 0.6)
"""The arm raised, so that its camera looks ahead and a little down from 0.3 m above the floor."""
CLOSER_RAD = (0.0, -0.3, 0.0, 1.6, -1.57, 0.6)
"""The same, looking further down, at something right in front of the robot."""


class Thing(Protocol):
    """Something on the floor, in the frame of the robot: x to the right, z back."""

    @property
    def name(self) -> str: ...
    @property
    def score(self) -> float: ...
    @property
    def at(self) -> Array: ...
    @property
    def wide_m(self) -> float: ...
    @property
    def high_m(self) -> float: ...
    @property
    def error_m(self) -> float: ...


@dataclass(frozen=True)
class View:
    """What a program made of the pictures of one moment."""

    taken_s: float
    things: Sequence[Thing]
    floor_m: Array
    """x and z in the frame of the robot: how far the floor is free, in some directions."""
    blocked: Array
    """For each of them, whether something is there."""


def lekiwi_cameras(config: SimConfig, angles_rad: Sequence[float]) -> list[tuple[Array, Array]]:
    """Where the front and the wrist camera of `LEKIWI` are, above the floor below the middle of the
    robot, and the matrices from their frames (x right, y up, z back) to the robot's. Their places
    are those in `lekiwi.ron`."""
    at, points, across = (np.array(v) for v in config.arm_hand(list(angles_rad)))
    hand = np.column_stack([across, -points, np.cross(across, -points)])
    link = at - hand @ [0.012, -0.098, 0.0002] + np.array(config.arm_base_m)
    wrist = link + hand @ [0.0, -0.042, 0.065]
    up = np.array([0.0, BASE_HIGH_M, 0.0])
    front = np.array([0.0, 0.025, -0.113])
    return [(front + up, _pitched(10.0)), (wrist + up, hand @ _pitched(-55.0))]


def _pitched(degrees: float) -> Array:
    sin, cos = np.sin(np.radians(degrees)), np.cos(np.radians(degrees))
    return np.array([[1, 0, 0], [0, cos, -sin], [0, sin, cos]])


def _wrap(angle: float) -> float:
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


@dataclass
class Pose:
    """In the frame of odometry."""

    at: Array
    heading: float

    def out(self, place: Array) -> Array:
        """From the robot's frame, for one place or rows of them."""
        sin, cos = np.sin(self.heading), np.cos(self.heading)
        return self.at + place @ np.array([[cos, -sin], [sin, cos]])

    def own(self, place: Array) -> Array:
        """Into the robot's frame."""
        sin, cos = np.sin(self.heading), np.cos(self.heading)
        return (place - self.at) @ np.array([[cos, sin], [-sin, cos]])


class FloorMap:
    """What the robot has seen of the floor, in squares of `CELL_M`."""

    CELL_M = 0.05
    SIZE = 200
    HAND_M = 0.1
    LOOKED_M = 1.1
    """Up to this far it would have recognised a small thing."""

    def __init__(self, start: Array) -> None:
        self.corner = start - self.SIZE * self.CELL_M / 2
        shape = (self.SIZE, self.SIZE)
        self.free, self.blocked = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
        self.looked = np.zeros(shape, np.bool_)
        self._mark(self._disc(start, 0.3), self.free, 5.0)
        x, z = np.indices(shape)
        self._cells = np.stack([x, z], -1)
        self.from_start_m = self.distance(start)

    def cell(self, place: Array) -> Array:
        return np.clip(((place - self.corner) / self.CELL_M).astype(int), 0, self.SIZE - 1)

    def place(self, cell: Array) -> Array:
        return self.corner + (np.asarray(cell) + 0.5) * self.CELL_M

    def distance(self, place: Array) -> Array:
        return np.hypot(*np.moveaxis(self.place(self._cells) - place, -1, 0))

    @classmethod
    def _disc(cls, middle: Array, radius_m: float) -> Array:
        steps = np.arange(-radius_m, radius_m + 1e-6, cls.CELL_M)
        x, z = (v.ravel() for v in np.meshgrid(steps, steps))
        return middle + np.column_stack([x, z])[np.hypot(x, z) <= radius_m]

    def _mark(self, places: Array, layer: Array, by: float) -> None:
        cells = np.unique(self.cell(places), axis=0)
        layer[cells[:, 0], cells[:, 1]] += by

    def add(self, view: View, pose: Pose, eye: Array) -> None:
        """`eye` is where the camera was, in the frame of the robot."""
        ways = view.floor_m - eye
        far = np.hypot(*ways.T)
        seen = far > 0.2
        ways, far, blocked = ways[seen], far[seen], view.blocked[seen]
        steps = np.arange(0.2, 2.1, self.CELL_M)
        along = eye + steps[:, None, None] * (ways / far[:, None])
        within = steps[:, None] <= far
        self._mark(pose.out(along[within]), self.free, 1.0)
        ends = view.floor_m[seen] + ways / far[:, None] * self.CELL_M / 2
        self._mark(pose.out(ends[blocked]), self.blocked, 1.0)
        near = within & (steps[:, None] < self.LOOKED_M)
        cells = self.cell(pose.out(along[near]))
        self.looked[cells[:, 0], cells[:, 1]] = True

    def stands(self, place: Array, radius_m: float) -> None:
        self._mark(self._disc(place, radius_m), self.blocked, 1.0)

    def around(self, layer: Array, radius_m: float) -> Array:
        """For every square, the sum of a layer within `radius_m`."""
        x, z = np.indices(layer.shape) - self.SIZE // 2
        near = np.hypot(x, z) <= radius_m / self.CELL_M
        turned = np.fft.rfft2(np.fft.ifftshift(near.astype(np.float32)))
        return np.fft.irfft2(np.fft.rfft2(layer) * turned, layer.shape)

    def open(self, radius_m: float, but: Array | None = None, hand: Array | None = None) -> Array:
        """Where a robot of this size can be, as far as it knows, even close to `but`. Its `hand`,
        so far from its middle, needs some room too."""
        solid = (self.blocked >= 2) & (self.blocked > 0.35 * self.free)
        if but is not None:
            solid &= self.distance(but) > 0.15
        open_ = (self.free > 0) & (self.around(solid.astype(np.float32), radius_m) < 0.5)
        if hand is not None:
            clear = self.around(solid.astype(np.float32), self.HAND_M) < 0.5
            x, z = np.rint(hand / self.CELL_M).astype(int)
            open_ &= np.roll(clear, (-x, -z), (0, 1))
        return open_

    def ways(self, start: Array, open_: Array) -> Array:
        """How far it is from `start` to every square, around what is in the way."""
        far = np.full(open_.shape, np.inf, np.float32)
        x, z = self.cell(start)
        # It may already be closer to something than it should.
        open_ = open_ | (self.distance(start) < 0.2)
        far[x, z] = 0.0
        for _ in range(4 * self.SIZE):
            new = far.copy()
            for dx, dz in ((1, 0), (0, 1), (1, 1), (1, -1)):
                step = self.CELL_M * np.hypot(dx, dz)
                for sx, sz in ((dx, dz), (-dx, -dz)):
                    new = np.minimum(new, np.roll(far, (sx, sz), (0, 1)) + step)
            new[~open_] = np.inf
            new[x, z] = 0.0
            if np.array_equal(new, far):
                break
            far = new
        return far

    def path(self, far: Array, end: Array) -> Array:
        """From where `far` was measured to a square that it reaches."""
        cells = [np.asarray(end)]
        while far[tuple(cells[-1])] > 0:
            x, z = cells[-1]
            around = [(x + i, z + k) for i in (-1, 0, 1) for k in (-1, 0, 1) if i or k]
            around = [c for c in around if min(c) >= 0 and max(c) < self.SIZE]
            cells.append(np.array(min(around, key=lambda c: far[c])))
        return self.place(np.array(cells[::-1]))


@dataclass
class Sighting:
    """What may be the thing."""

    at: Array
    worth: float
    wide_m: float
    high_m: float
    error_m: float
    seen_s: float
    times: int = 1
    nearest_m: float = field(default=np.inf)


class FetchSeenRule:
    """Looks for a thing, drives to it, picks it up, brings it back to where it started and lets go.

    For one `LEKIWI`. It knows where it is from its odometry alone, and where anything else is from
    what a program sees in its pictures: give it a `View` whenever there is a new one. If it doesn't
    hold the thing, it tries again.
    """

    LOOKING = ("look", "explore", "approach", "check", "verify")
    REACH_M = 0.2
    TUCK_M = 0.11
    """From the arm's first axis: where it picks things up, and where it carries them."""
    RADII_M = (0.26, 0.21, 0.16)
    """Of the robot, with some space around it, and with less if there is no other way."""
    FAR_M = 3.4
    """It doesn't look any farther from where it started."""
    LOOK_TURN = 0.45
    CARRY_TURN = 0.2
    STOP_M = 0.42
    """It stops this far before a thing to look at it closely."""
    LOWER_MPS = 0.08
    WIDEST_M = 0.12
    THERE_M = 0.08
    """So far from the start at most, it has brought the thing back."""

    def __init__(self, config: SimConfig, name: str) -> None:
        if config.arm_base_m is None:
            raise ValueError("this needs a robot that drives an arm, such as LEKIWI")
        self._config = config
        self._base_m = np.array(config.arm_base_m)
        self._reach_m = self.REACH_M - self._base_m[2]
        self.name = name
        self.reset()

    def reset(self) -> None:
        self.step = "look"
        self.sightings: list[Sighting] = []
        self._wrong: list[Array] = []
        self._past: deque[tuple[float, Pose, list[float]]] = deque(maxlen=200)
        self._map: FloorMap | None = None
        self._time_s = self._since_s = 0.0
        self._turned = 0.0
        self._path: Array | None = None
        self._arm = self._config.arm_action(list(LOOK_RAD))
        self._angles: list[float] = []
        self._aim = np.zeros(3)
        self.tries = 0
        self._stand: Pose | None = None

    @property
    def watching(self) -> bool:
        """Whether its arm is up, so that the wrist camera sees the floor ahead."""
        if not self._past or self.step not in self.LOOKING:
            return False
        raised = CLOSER_RAD if self.step in ("check", "verify") else LOOK_RAD
        return bool(np.abs(np.subtract(self._past[-1][2], raised))[:5].max() < 0.15)

    @property
    def target(self) -> Sighting | None:
        return max(self.sightings, key=lambda s: s.worth, default=None)

    def cameras(self, taken_s: float) -> list[tuple[Array, Array]]:
        """Where its two cameras were then, see `lekiwi_cameras`."""
        return lekiwi_cameras(self._config, self._then(taken_s)[1])

    def _then(self, time_s: float) -> tuple[Pose, list[float]]:
        _, pose, angles = min(self._past, key=lambda p: abs(p[0] - time_s))
        return pose, angles

    def __call__(self, signals: Signals, view: View | None = None) -> Array:
        now_s = float(signals["time_s"][0, 0])
        x, z, heading = (float(v) for v in signals["odometry"][0])
        pose = Pose(np.array([x, z]), heading)
        if self._map is None:
            self._map, self._start = FloorMap(pose.at), pose.at
            self._time_s = self._since_s = now_s
            self._heading = heading
        angles = signals["joint_angles_rad"][0].astype(float)
        if np.isfinite(angles).all():
            self._past.append((now_s, pose, angles.tolist()))
        dt, self._time_s = now_s - self._time_s, now_s
        self._turned += abs(_wrap(heading - self._heading))
        self._heading = heading
        self._pose = pose
        if view is not None and self._past:
            self._notice(view)
        moves, step = getattr(self, f"_{self.step}")(signals, now_s - self._since_s, dt)
        if step != self.step:
            self.step, self._since_s, self._path, self._turned = step, now_s, None, 0.0
        return np.array([[*moves, *self._arm]], np.float32)

    # What it sees.

    def _notice(self, view: View) -> None:
        assert self._map is not None
        pose, angles = self._then(view.taken_s)
        front, wrist = lekiwi_cameras(self._config, angles)
        if len(view.floor_m):
            self._map.add(view, pose, wrist[0][[0, 2]])
        if self.step not in self.LOOKING:
            # The raised camera has measured it better than the one near the floor can.
            return
        seen = []
        for thing in view.things:
            far = float(np.hypot(*(thing.at - front[0][[0, 2]])))
            fits = 0.025 < thing.wide_m < self.WIDEST_M + 0.03 * far and thing.high_m < 0.3
            at = pose.out(thing.at)
            if thing.name != self.name:
                # Some low things have the colour of the floor.
                if thing.score > 0.4 and thing.wide_m < 0.5 and far < 1.5:
                    self._map.stands(at, thing.wide_m / 2)
                continue
            if not fits or far > 2.5:
                continue
            if thing.score < 0.6 and any(np.hypot(*(at - w)) < 0.2 for w in self._wrong):
                continue
            seen.append(self._merge(at, far, thing, view.taken_s))
        for sighting in self.sightings:
            x, z = pose.own(sighting.at)
            in_sight = -z > 0.3 and abs(np.arctan2(x, -z)) < 0.6 and np.hypot(x, z) < 0.6
            if in_sight and not any(s is sighting for s in seen):
                sighting.worth -= 0.15
                if sighting.worth <= 0:
                    self._wrong.append(sighting.at)
        self.sightings = [s for s in self.sightings if s.worth > 0]

    def _merge(self, at: Array, far: float, thing: Thing, taken_s: float) -> Sighting:
        for s in self.sightings:
            if np.hypot(*(at - s.at)) < 0.12 + 0.2 * far:
                # What it saw from farther away and long ago counts less.
                share = max(s.error_m**2 / (s.error_m**2 + thing.error_m**2), 0.02)
                s.at = s.at + share * (at - s.at)
                s.wide_m += share * (thing.wide_m - s.wide_m)
                s.high_m += share * (thing.high_m - s.high_m)
                s.error_m *= float(np.sqrt(1 - share))
                s.worth, s.times = min(s.worth + thing.score, 3.0), s.times + 1
                s.seen_s, s.nearest_m = taken_s, min(s.nearest_m, far)
                return s
        new = Sighting(at, thing.score, thing.wide_m, thing.high_m, thing.error_m, taken_s, 1, far)
        self.sightings.append(new)
        return new

    # What it does. Each returns its three speeds and what comes next.

    def _sure(self) -> bool:
        return self.target is not None and self.target.worth > 1.2 and self.target.times > 2

    def _look(self, signals: Signals, waited_s: float, dt: float) -> tuple[list[float], str]:
        """Turns around once."""
        self._arm = self._config.arm_action(list(LOOK_RAD))
        if waited_s < 1.5 and not self.watching:
            return [0.0] * MOVES, "look"
        if self._sure():
            return [0.0] * MOVES, "approach"
        if self._turned > 2 * np.pi:
            return [0.0] * MOVES, "approach" if self.sightings else "explore"
        return [0.0, 0.0, self.LOOK_TURN], "look"

    def _explore(self, signals: Signals, waited_s: float, dt: float) -> tuple[list[float], str]:
        """Goes to where it can look at the most floor that it hasn't looked at."""
        assert self._map is not None
        if self._sure():
            return [0.0] * MOVES, "approach"
        if self._path is None:
            for radius in self.RADII_M[:2]:
                open_ = self._map.open(radius)
                far = self._map.ways(self._pose.at, open_)
                new = (self._map.free > 0) & ~self._map.looked
                new &= self._map.from_start_m < self.FAR_M
                gain = self._map.around(new.astype(np.float32), 0.9) / (far + 1.5)
                gain[~np.isfinite(far) | (far < 0.3)] = 0.0
                best = np.unravel_index(int(np.argmax(gain)), gain.shape)
                if gain[best] > 20:
                    self._path = self._map.path(far, np.array(best))
                    break
            else:
                # It has looked everywhere, perhaps not closely enough.
                self._map.looked[:] = False
                self._wrong.clear()
                return [0.0] * MOVES, "look"
        end = self._path[-1]
        if np.hypot(*(end - self._pose.at)) < 0.06 or waited_s > 40.0:
            return [0.0] * MOVES, "look"
        return self._go(end), "explore"

    def _approach(self, signals: Signals, waited_s: float, dt: float) -> tuple[list[float], str]:
        target = self.target
        if target is None or waited_s > 60.0:
            return [0.0] * MOVES, "look"
        self._arm = self._config.arm_action(list(LOOK_RAD))
        away = self._pose.at - target.at
        far = float(np.hypot(*away))
        if far < self.STOP_M + 0.03:
            return self._face(target.at), "check"
        return self._go(
            target.at + away * self.STOP_M / far, but=target.at, near=target.at
        ), "approach"

    def _check(self, signals: Signals, waited_s: float, dt: float) -> tuple[list[float], str]:
        """Looks at it from close by, until it is sure enough to grab."""
        target = self.target
        if target is None:
            return [0.0] * MOVES, "look"
        self._arm = self._config.arm_action(list(CLOSER_RAD))
        moves = self._face(target.at)
        fresh = self._time_s - target.seen_s < 1.0 and target.nearest_m < 0.5
        if waited_s > 2.5 and abs(moves[2]) < 0.1 and fresh and self._sure():
            return [0.0] * MOVES, "fold"
        if waited_s > 8.0:
            self._wrong.append(target.at)
            self.sightings = [s for s in self.sightings if s is not target]
            return [0.0] * MOVES, "look"
        return moves, "check"

    def _fold(self, signals: Signals, waited_s: float, dt: float) -> tuple[list[float], str]:
        rest = self._config.rest_action
        assert rest is not None
        self._arm = rest[MOVES:]
        return [0.0] * MOVES, "fold" if waited_s < 1.5 else "close"

    def _close(self, signals: Signals, waited_s: float, dt: float) -> tuple[list[float], str]:
        """Sideways and ahead until it is where the arm picks things up."""
        target = self.target
        if target is None or waited_s > 15.0:
            return [0.0] * MOVES, "look"
        moves, there = self._bring(target.at)
        if there:
            self._thing = target
            self._pick_rule = PickRule(ArmAlone(self._config), place=False)  # type: ignore[arg-type]
            self._tried = False
            self.tries += 1
            self._stand, self._angles = None, []
            return [0.0] * MOVES, "pick"
        return moves, "close"

    def _pick(self, signals: Signals, waited_s: float, dt: float) -> tuple[list[float], str]:
        at, thing = self._pose.own(self._thing.at), self._thing
        lies_m = -BASE_HIGH_M - self._base_m[1]
        # Lower than `PickRule` would, up to the palm: so nothing creeps out on the way.
        high = float(np.clip(thing.high_m - 0.016, 0.02, 0.2))
        place = [at[0] - self._base_m[0], lies_m + high / 2, at[1] - self._base_m[2], 0.0]
        told = {
            "goal_m": np.zeros((1, 3)),
            "thing_seen_m": np.array([place]),
            "thing_seen_box": np.array([[1.0, 0.0, thing.wide_m, thing.wide_m, high]]),
        }
        self._arm = self._pick_rule(dict(signals) | told, np.array([not self._tried]))[0].tolist()
        self._tried = True
        doing = self._pick_rule.steps()[0]
        self._lifting = doing in ("lift", "hold")
        if doing == "hold":
            return [0.0] * MOVES, "tuck" if self.holds(signals) else "missed"
        # It starts to look again when its fingers met.
        missed = waited_s > 2.0 and doing == "look"
        return [0.0] * MOVES, "missed" if missed or waited_s > 20.0 else "pick"

    def holds(self, signals: Signals) -> bool:
        """Something keeps the fingers apart, and the gripper's motor pushes against it."""
        angle = signals["joint_angles_rad"][0, -1]
        return bool(angle > EMPTY_RAD and abs(signals["joint_currents_a"][0, -1]) > 0.05)

    def _missed(self, signals: Signals, waited_s: float, dt: float) -> tuple[list[float], str]:
        """Backs off, forgets where it thought the thing was, and looks again."""
        self._arm = self._config.arm_action(list(LOOK_RAD))
        if waited_s > 3.0:
            self.sightings.clear()
            return [0.0] * MOVES, "look"
        return [-0.5 if waited_s > 1.0 else 0.0, 0.0, 0.0], "missed"

    def _tuck(self, signals: Signals, waited_s: float, dt: float) -> tuple[list[float], str]:
        """Pulls the thing in. With its arm out and a load, the robot tips until its back wheel no
        longer touches the floor, and then neither its steering nor its odometry is right."""
        if not self._angles:
            self._start_moving_hand()
        there = self._move_hand(self.TUCK_M, dt)
        if not self.holds(signals):
            return [0.0] * MOVES, "missed"
        return [0.0] * MOVES, "home" if there and waited_s > 1.0 else "tuck"

    def _home(self, signals: Signals, waited_s: float, dt: float) -> tuple[list[float], str]:
        """Brings it back, without turning if it can."""
        if not self.holds(signals):
            return [0.0] * MOVES, "missed"
        if self._stand is None:
            self._stand = self._where_to_stand()
        stand = self._stand
        if np.hypot(*(stand.at - self._pose.at)) > 0.1 and waited_s < 60.0:
            hand = self._pose.out(np.array([0.0, self._base_m[2] - self.TUCK_M])) - self._pose.at
            ahead, right, _ = self._go(stand.at, hand=hand)
            return [ahead, right, 0.0], "home"
        left = _wrap(self._pose.heading - stand.heading)
        if abs(left) > 0.03:
            turn = np.clip(2 * left, -self.CARRY_TURN, self.CARRY_TURN)
            return [0.0, 0.0, float(turn)], "home"
        x, z = self._pose.own(self._start)
        ahead, away = -z - self._reach_m, float(np.hypot(-z - self._reach_m, x))
        if away < 0.008:
            return [0.0] * MOVES, "reach"
        speed = min(0.8, 8.0 * away) / away
        return [ahead * speed, x * speed, 0.0], "home"

    def _reach(self, signals: Signals, waited_s: float, dt: float) -> tuple[list[float], str]:
        there = self._move_hand(self.REACH_M, dt)
        return [0.0] * MOVES, "lower" if there and waited_s > 1.0 else "reach"

    def _start_moving_hand(self) -> None:
        self._angles = self._config.arm_angles(self._arm)
        self._aim = np.array(self._config.arm_hand(self._angles)[0])

    def _move_hand(self, ahead_m: float, dt: float) -> bool:
        """Closer to the arm's first axis or away from it, at the same height."""
        most = self.LOWER_MPS * dt
        left = -ahead_m - self._aim[2]
        self._aim[2] += np.clip(left, -most, most)
        self._lift(0.0, SHUT_RAD)
        return abs(left) < most

    def _where_to_stand(self) -> Pose:
        """From where its hand is above the start, with the least turning."""
        assert self._map is not None
        # The thing isn't there any more.
        self._map.blocked[self._map.distance(self._thing.at) < 0.15] = 0.0
        ahead = np.array([0.0, -self._reach_m])
        for radius in self.RADII_M:
            hand = self._pose.out(np.array([0.0, self._base_m[2] - self.TUCK_M])) - self._pose.at
            ways = self._map.ways(self._pose.at, self._map.open(radius, hand=hand))
            for turn in sorted(np.radians(range(-180, 180, 15)), key=abs):
                heading = self._pose.heading + float(turn)
                at = self._start - Pose(np.zeros(2), heading).out(ahead)
                if np.isfinite(ways[tuple(self._map.cell(at))]):
                    return Pose(at, heading)
        return Pose(self._start - self._pose.out(ahead) + self._pose.at, self._pose.heading)

    def _lower(self, signals: Signals, waited_s: float, dt: float) -> tuple[list[float], str]:
        self._lift(-dt, SHUT_RAD)
        return [0.0] * MOVES, "lower" if waited_s < 0.1 / self.LOWER_MPS + 0.3 else "open"

    def _open(self, signals: Signals, waited_s: float, dt: float) -> tuple[list[float], str]:
        self._arm = self._config.arm_action([*self._angles[:-1], OPEN_RAD])
        return [0.0] * MOVES, "open" if waited_s < 0.8 else "leave"

    def _leave(self, signals: Signals, waited_s: float, dt: float) -> tuple[list[float], str]:
        if waited_s < 1.0:
            self._lift(dt, OPEN_RAD)
            return [0.0] * MOVES, "leave"
        self.sightings.clear()
        self._arm = self._config.arm_action(list(CLOSER_RAD))
        far = float(np.hypot(*(self._pose.at - self._start)))
        assert self._map is not None
        behind = self._map.cell(self._pose.out(np.array([0.0, 0.1])))
        free = self._map.open(self.RADII_M[1])[tuple(behind)]
        if far < self.STOP_M and waited_s < 5.0 and free:
            return [-0.6, 0.0, 0.0], "leave"
        return [0.0] * MOVES, "verify"

    def _verify(self, signals: Signals, waited_s: float, dt: float) -> tuple[list[float], str]:
        """Looks whether it lies where it belongs. A ball may have rolled away."""
        self._arm = self._config.arm_action(list(CLOSER_RAD))
        if self._sure() and waited_s > 2.0:
            assert self.target is not None
            off = np.hypot(*(self.target.at - self._start))
            return [0.0] * MOVES, "done" if off < self.THERE_M else "approach"
        return [0.0] * MOVES, "verify" if waited_s < 5.0 else "look"

    def _done(self, signals: Signals, waited_s: float, dt: float) -> tuple[list[float], str]:
        return [0.0] * MOVES, "done"

    # How it moves.

    def _lift(self, dt: float, fingers: float) -> None:
        self._aim[1] += self.LOWER_MPS * dt
        angles = self._config.arm_reach(self._angles, self._aim.tolist(), DOWN.tolist())
        self._angles = [*angles[:-1], fingers]
        self._arm = self._config.arm_action(self._angles)

    def _face(self, place: Array) -> list[float]:
        x, z = self._pose.own(place)
        return [0.0, 0.0, float(np.clip(1.5 * np.arctan2(x, -z), -0.6, 0.6))]

    def _bring(self, place: Array) -> tuple[list[float], bool]:
        """Brings a place to where the arm works, in a straight line."""
        x, z = self._pose.own(place)
        ahead, right = -z + self._base_m[2] - self.REACH_M, x
        bearing = float(np.arctan2(x, -z))
        turn = float(np.clip(2 * bearing, -0.8, 0.8))
        away = float(np.hypot(ahead, right))
        if abs(bearing) > 0.3 and away > 0.1:
            return [0.0, 0.0, turn], False
        speed = min(0.8, 8.0 * away) / max(away, 1e-6)
        return [ahead * speed, right * speed, turn], away < 0.008

    def _go(
        self,
        end: Array,
        but: Array | None = None,
        near: Array | None = None,
        hand: Array | None = None,
    ) -> list[float]:
        """Drives around what is in the way, looking where it goes, or without turning if it carries
        something in its `hand`."""
        assert self._map is not None
        far = float(np.hypot(*(end - self._pose.at)))
        toward = end
        for radius in self.RADII_M:
            ways = self._map.ways(self._pose.at, self._map.open(radius, but, hand))
            # As close to it as it can get.
            left = self._map.distance(end) + 0.1 * ways
            cell = np.array(np.unravel_index(int(np.argmin(left)), left.shape))
            if np.hypot(*(self._map.place(cell) - end)) < 0.2:
                path = self._map.path(ways, cell)
                along = np.hypot(*(path - self._pose.at).T)
                toward = path[min(int(np.argmax(along > 0.25)) or len(path) - 1, len(path) - 1)]
                break
        if far < 0.25:
            toward = end
        x, z = self._pose.own(toward)
        look = self._pose.own(near) if near is not None and far < 0.5 else np.array([x, z])
        bearing = float(np.arctan2(look[0], -look[1]))
        turn = float(np.clip(1.8 * bearing, -0.8, 0.8))
        if hand is None and abs(bearing) > 0.5 and far > 0.12:
            return [0.0, 0.0, turn]
        speed = min(1.0, 5.0 * far) / max(float(np.hypot(x, z)), 1e-6)
        return [-z * speed, x * speed, turn if far > 0.12 or near is not None else 0.0]
