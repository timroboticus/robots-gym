"""Cleaning on spoken tasks: a rule that does what an operator asks in a room to clean
(`WorldConfig.clean`), with the humanoid's hands, its arms' kinematics and a planner for its feet,
without training.

It reads the room as it truly is (`signals["true_room"]`): where things, furniture, handles and its
own trunk are. A robot would need to see the same with its camera; see ADR 0032. It checks its grip
with what the gripper measures (`hand_width_m`, `hand_load_nm`)."""

import math
from collections.abc import Generator, Sequence
from dataclasses import dataclass, replace
from typing import Any, cast

import numpy as np

from robots_gym._sim import SimConfig
from robots_gym.grasp import PAD_HALF_M, UP, Box, Grasp, Grip, box, grasps
from robots_gym.language import Dialogue, Reply, Said
from robots_gym.operator import Conversation, ScriptedOperator
from robots_gym.reach import Floor, Vec, ahead_of, heading, rotate, wrap
from robots_gym.rooms import GeneratedRoom
from robots_gym.task import Array, Observation, StepResult
from robots_gym.task import Task as Task_
from robots_gym.tasks import Kind, Relation, RoomView, Task, candidates, phrase
from robots_gym.vocabulary import WORDS, Vocabulary

RIGHT, LEFT = 1, 0
MARGIN_RAD = 0.2
"""How far its kinematics keep the arms' joints from their limits, where they can."""
END_RAD = 0.02
"""A joint nearer its limit than this is at its end."""
WALK_M = 0.42
"""Free floor around its middle while it walks: its hands hang 0.35 m to each side."""
STAND_M = 0.56
"""From the edge of furniture to the middle of the robot standing at it, at least: its hands get to
table height only 0.38 to 0.41 m ahead of it or more and its fingers are 5 cm long, so they rise in
front of the edge, and it steps in."""
REACH_M = 0.43
"""How far ahead of its middle it reaches best at table height: its arms reach 0.53 m there."""
STEP_IN_M = 0.25
"""How far it steps in with its hands up over a table, to get what is further from the edge."""
LIFT_M = 0.47
"""How far ahead a hand rises to table height."""
HIGHEST_M = 0.9
KNEELING, STANDING = 4, 5
STEP_M = 0.2
"""The longest step it asks of `step.bin`."""
LOWEST_M = 0.12
HEAVIEST_KG = 0.9
"""What a gripper holds by friction: about 10 N between pads of rubber."""
SECONDS = {
    Kind.PICK_UP: 90.0,
    Kind.PUT: 120.0,
    Kind.PUT_AWAY: 120.0,
    Kind.TIDY: 120.0,
    Kind.WIPE: 150.0,
    Kind.VACUUM: 180.0,
    Kind.OPEN: 90.0,
    Kind.CLOSE: 90.0,
    Kind.COME_HERE: 60.0,
}
"""Time limits per task, and for tidying per thing."""

Step = Generator[Array, None, Any]


class Failed(Exception):
    def __init__(self, said: Said, what: str = "") -> None:
        super().__init__(what)
        self.said = said
        self.what = what


@dataclass
class Record:
    """How a task went."""

    task: Task
    said: Said
    seconds: float
    what: str = ""


class CleanRule:
    """Does the tasks that it hears, one at a time, and acts for one simulation of a `VecSim` (its
    first).

    It is a `Robot` for `operator.Conversation`: call `hear` and `work` only when `ready`, and call
    the rule with the signals at every step for its action."""

    def __init__(self, config: SimConfig, words: Vocabulary = WORDS) -> None:
        self.config = config
        self.words = words
        self.either_way = True
        """Whether the jaw may close against `across` too. `across` points from the fixed jaw to
        the one that moves."""
        self._starts = config.hand_starts_rad
        self._limits = np.array(config.hand_limits_rad)
        at = config.action_at
        if at is None:
            raise ValueError("this needs the humanoid with hands")
        self.at = at
        """Where each part of the action begins: kneeling, then the place for the hand (ahead, left,
        up from the trunk), then standing still, then where the camera stays."""
        self.view: RoomView | None = None
        self.dialogue: Dialogue | None = None
        self.queue: list[Task] = []
        self.doing: Task | None = None
        self.pending: Reply | None = None
        self.records: list[Record] = []
        self._job: Step | None = None
        self._started = 0.0
        self._limit = 0.0
        self.room: dict = {}
        self.signals: dict = {}
        self.time_s = 0.0
        self.angles = np.zeros(10)
        """Where the arms should be."""
        self.bias = np.zeros(10)
        """Added to what the arms are told, against what gravity and loads bend them by."""
        self.open = [1.0, 1.0]
        self.floor: Floor | None = None
        self._grips: dict[int, Array] = {}
        self.carrying: str | None = None
        self.edge: Array | None = None
        self.phase = ""
        """What it is doing now, in a few words."""
        self.grasp = ""
        """How it holds what it carries."""
        self.kneel_at: Array | None = None
        """Where the hand should go while it kneels (`kneel.bin`)."""
        self.stand_at: Array | None = None
        """Where the hand should go, pointing down, while it stands still (mode 5)."""
        self.focus: Array | None = None
        """What it works on, where its camera stays."""
        self.step_to: Array | None = None
        """Where the middle of its soles should go in a step (`step.bin`), on the floor plan."""
        self.stepping = False
        """Whether to step in to furniture with `step.bin` rather than its walk. Off: asked for
        steps of up to 20 cm in the rooms, it fell stepping in 4 of 11."""
        self.from_above = False
        """Whether to try standing still with the hand pointing down when a grasp is out of reach.
        Off: in 20 rooms it got nothing so and fell in 3."""

    def bind(self, view: RoomView) -> None:
        """The room as the operator and the robot's understanding of words see it."""
        self.view = view
        self.dialogue = Dialogue(view, self.words)

    @property
    def ready(self) -> bool:
        """It may talk now: not busy with a task, or with a report to give."""
        return self._job is None and (self.pending is not None or not self.queue)

    def hear(self, sentence: str) -> Reply:
        assert self.dialogue is not None, "bind a room first"
        heard = self.dialogue.hear(sentence)
        if heard.drop_all or any(t.kind is Kind.STOP for t in heard.tasks):
            self.queue.clear()
            if self._job is not None:
                self._job.close()
                self._job = None
        at = None
        for task in heard.drop:
            if task in self.queue:
                at = self.queue.index(task) if at is None else min(at, self.queue.index(task))
                self.queue.remove(task)
        tasks = [t for t in heard.tasks if t.kind is not Kind.STOP]
        at = len(self.queue) if at is None else at
        self.queue[at:at] = tasks
        if heard.question:
            return Reply(Said.QUESTION, question=heard.question)
        if tasks:
            return Reply(Said.ON_IT, tuple(tasks))
        if len(heard.tasks) > len(tasks):
            return Reply(Said.OK, what="Stopping.")
        return Reply(Said.OK)

    def work(self) -> Reply | None:
        reply, self.pending = self.pending, None
        return reply

    def __call__(self, signals: dict) -> Array:
        """The action of the first simulation."""
        self.signals = {k: v[0] for k, v in signals.items() if k != "true_room"}
        self.room = signals["true_room"][0]
        self.time_s = float(self.signals["time_s"][0])
        if self.floor is None:
            self.floor = Floor(self.room["free"])
        if self._job is None and self.pending is None and self.queue:
            self.doing = self.queue.pop(0)
            self._job = self._do(self.doing)
            self._started = self.time_s
            self._limit = SECONDS.get(self.doing.kind, 90.0) * max(1, self._count(self.doing))
        if self._job is not None:
            assert self.doing is not None
            doing = self.doing
            try:
                if self.time_s - self._started > self._limit:
                    self._job.close()
                    raise Failed(Said.NEED_HELP, "it takes me too long")
                return next(self._job)
            except StopIteration as done:
                self._finish(done.value or Reply(Said.DONE, (doing,)))
            except Failed as failed:
                self._job.close()
                self._finish(Reply(failed.said, (doing,), failed.what))
        return self.rest()

    def _finish(self, reply: Reply) -> None:
        assert self.doing is not None
        self.records.append(Record(self.doing, reply.kind, self.time_s - self._started, reply.what))
        self.pending = reply
        self._job = None
        self.carrying = None
        self.either_way = True
        self.edge = None
        self.focus = None

    def _count(self, task: Task) -> int:
        if task.kind is not Kind.TIDY:
            return 1
        return max(1, len(self._out_of_place(task)))

    # What it does

    def _do(self, task: Task) -> Step:
        what = phrase(task.target, self.words) if task.target else ""
        ids = self._ids(task)
        match task.kind:
            case Kind.PICK_UP | Kind.PUT | Kind.PUT_AWAY:
                if not ids:
                    raise Failed(Said.CANT_FIND, what)
                if len(ids) == 1:
                    yield from self._fetch(ids[0], task.kind, task.destination, what)
                else:
                    yield from self._each(task, ids, task.kind, task.destination)
            case Kind.TIDY:
                yield from self._each(task, self._out_of_place(task), Kind.PUT_AWAY, None)
            case Kind.OPEN | Kind.CLOSE:
                if not ids:
                    raise Failed(Said.CANT_FIND, what)
                for i in ids:
                    yield from self._door(i, task.kind is Kind.OPEN, what)
            case Kind.WIPE:
                if not ids:
                    raise Failed(Said.CANT_FIND, what)
                for i in ids:
                    yield from self._wipe(i, what)
            case Kind.VACUUM:
                yield from self._vacuum(task)
            case Kind.COME_HERE:
                start = np.array(self.room["robot_at"])[[0, 2]]
                yield from self._walk_to(start, None)
        yield from self._settle(0.5)
        return Reply(Said.DONE, (task,))

    def _each(self, task: Task, ids: list[str], kind: Kind, where: Relation | None) -> Step:
        """One after another; if some fail, it says why for the first of them."""
        failed: list[Failed] = []
        for i in ids:
            try:
                yield from self._fetch(i, kind, where, self._name(i))
            except Failed as f:
                failed.append(f)
                yield from self._hang_arms()
        if failed:
            raise Failed(
                failed[0].said, failed[0].what if len(failed) == 1 else f"{failed[0].what} and more"
            )

    def _name(self, id: str) -> str:
        item = next((i for i in self.view.items() if i.id == id), None) if self.view else None
        return f"the {self.words.name(item.cls)}" if item else id

    def _ids(self, task: Task) -> list[str]:
        target = task.target
        if target is not None and target.ids:
            return list(target.ids)
        if target is None or self.view is None:
            return []
        found = [i.id for i in candidates(target, self.view, task.kind, words=self.words)]
        return found if target.every else found[:1]

    def _out_of_place(self, task: Task) -> list[str]:
        if self.view is None:
            return []
        from robots_gym.tasks import at_place, in_place

        items = self.view.items()
        by_id = {i.id: i for i in items}
        return [
            i.id
            for i in items
            if i.belongs is not None
            and not in_place(i, by_id)
            and (task.area is None or at_place(i, task.area, items, self.words))
        ]

    # Things

    def _thing(self, id: str) -> dict:
        for t in self.room["things"]:
            if t["id"] == id:
                return t
        raise Failed(Said.CANT_FIND, id)

    def _fixture(self, id: str) -> dict | None:
        return next((f for f in self.room["fixtures"] if f["id"] == id), None)

    def _fetch(self, id: str, kind: Kind, where: Relation | None, what: str) -> Step:
        if id.startswith("g"):
            raise Failed(Said.NEED_HELP, "clothes need two hands")
        thing = self._thing(id)
        if thing["mass_kg"] > HEAVIEST_KG:
            raise Failed(Said.TOO_HEAVY, what)
        if kind is Kind.PUT_AWAY:
            home = thing["home"]
            if home is None:
                raise Failed(Said.NEED_HELP, f"where does {what} go?")
            if not home["reachable"] or home["at"][1] > HIGHEST_M:
                raise Failed(Said.CANT_REACH, what)
        self.focus = np.array(thing["at"], dtype=float)
        side = yield from self._pick(id, what)
        if kind is Kind.PICK_UP:
            return
        if kind is Kind.PUT_AWAY:
            spot = thing["home"]
        else:
            assert where is not None
            spot = self._spot_of(where, what)
        yield from self._place(id, side, spot, what)

    def _spot_of(self, where: Relation, what: str) -> dict:
        if self.view is None:
            raise Failed(Said.CANT_FIND, where.place)
        if where.place == "floor":
            raise Failed(Said.CANT_REACH, "the floor")
        items = self.view.items()
        pieces = [i for i in items if i.belongs is None and self.words.covers(where.place, i.cls)]
        here = np.array(self.room["robot_at"])[[0, 2]]
        for piece in sorted(pieces, key=lambda p: float(np.hypot(*(np.array(p.at) - here)))):
            f = self._fixture(piece.id)
            if f is None or not 0.2 < f["top_m"] <= HIGHEST_M:
                continue
            half = np.array(f["size"])[[0, 2]] / 2 - 0.08
            return {
                "on": f["id"],
                "at": [f["at"][0], f["top_m"], f["at"][1]],
                "half": list(np.maximum(half, 0.02)),
                "yaw": f["yaw"],
                "container": f["container"],
                "reachable": True,
            }
        raise Failed(Said.CANT_FIND, f"the {where.place}")

    def _pick(self, id: str, what: str) -> Generator[Array, None, int]:
        """Picks it off the furniture that it is on, or off the floor kneeling; returns the hand
        that holds it."""
        thing = self._thing(id)
        at = np.array(thing["at"])
        if at[1] - thing["low_m"] < LOWEST_M - 0.05:
            return (yield from self._kneel_pick(id, what))
        if at[1] > HIGHEST_M:
            raise Failed(Said.CANT_REACH, what)
        under = self._under(at)
        failed = Failed(Said.CANT_REACH, what)
        for attempt in range(2):
            yield from self._hang_arms()
            if attempt:
                yield from self._back_off()
            yield from self._approach(at[[0, 2]], under, what)
            at = np.array(self._thing(id)["at"])
            yield from self._step_in(at)
            try:
                side = yield from self._take(id, what, two_hands=False)
                assert side is not None
                return side
            except Failed as f:
                failed = f
            if self.from_above and self.config.action_size > self.at["stand"]:
                side = yield from self._from_above(id)
                if side is not None:
                    return side
        raise failed

    def _from_above(self, id: str) -> Generator[Array, None, int | None]:
        """Standing still (mode 5), the hand pointing down over it, lowered onto it and closed: the
        standing program leans and bends its knees to get there. Which way the jaw closes is the
        program's, so it may not fit."""
        b = box(self._thing(id))
        lateral = float((b.middle - np.array(self.room["robot_at"]))[[0, 2]] @ self._right())
        side = RIGHT if lateral >= 0 else LEFT
        # The pads reach 3.25 cm below the middle of the grip.
        grip = b.middle.copy()
        grip[1] = b.bottom + max(0.036, 0.5 * b.height)
        self.phase = "reaching from above"
        for s in (LEFT, RIGHT):
            yield from self._lower(s)
        self.open[side] = 1.0
        ok = yield from self._stand_to(side, grip + UP * 0.08, 5.0)
        if ok:
            ok = yield from self._stand_to(side, grip, 3.0)
        held = False
        if ok:
            self.open[side] = -1.0
            yield from self._settle(1.0)
            low = box(self._thing(id)).bottom
            yield from self._stand_to(side, grip + UP * 0.1, 3.0)
            held = self._holding(side) and box(self._thing(id)).bottom > low + 0.05
        if not held:
            self.open[side] = 1.0
            yield from self._settle(0.5)
        yield from self._stand_down()
        if held:
            self.carrying = id
            self.grasp = "from above"
            return side
        return None

    def _stand_to(self, side: int, at: Array, seconds: float) -> Generator[Array, None, bool]:
        """Standing still, the hand of `side` to `at`: whether it gets within 2 cm."""
        self.stand_at = at
        t0 = self.time_s
        while self.time_s - t0 < seconds:
            yield self.rest()
            if self._mode() != STANDING and self.time_s - t0 > 1.0:
                return False
            if np.linalg.norm(self._hand(side) - at) < 0.02 and self.time_s - t0 > 0.5:
                return True
        return False

    def _stand_down(self) -> Step:
        """Back to walking with its arms as they are now."""
        self.stand_at = None
        t0 = self.time_s
        while self.time_s - t0 < 4.0 and self._mode() == STANDING:
            yield self.rest()
        self.angles[:] = self._arm_now_all()
        self.bias[:] = 0.0

    def _kneel_pick(self, id: str, what: str) -> Generator[Array, None, int]:
        """Walks up beside it, kneels with the hand on its side at it (`kneel.bin`), closes and
        stands up again."""
        if self.config.action_size <= self.at["stand"]:
            raise Failed(Said.CANT_REACH, f"{what} on the floor")
        for attempt in range(2):
            b = box(self._thing(id))
            at = b.middle[[0, 2]]
            facing = math.atan2(-(at - self._here())[0], -(at - self._here())[1])
            side = (RIGHT, LEFT)[attempt]
            # Trained with things 0 to 20 cm ahead of the trunk and 15 to 30 cm to the side.
            aside = right_of(facing) * (0.22 if side == RIGHT else -0.22)
            stand = at - ahead_of(facing) * 0.08 - aside
            if not (yield from self._walk_to(stand - ahead_of(facing) * 0.3, facing)):
                continue
            yield from self._creep(stand, facing)
            self.phase = "kneeling"
            self.open[side] = 0.53
            # Its hand stops some 6 cm above where it is told: told the floor, the pads get as low
            # as they can.
            grip = b.middle.copy()
            grip[1] = b.bottom
            self.kneel_at = grip
            t0 = near_t = self.time_s
            while self.time_s - t0 < 6.0 and self.time_s - near_t < 0.5:
                yield self.rest()
                if np.linalg.norm(self._hand(side) - grip) > 0.03 + 0.4 * b.height:
                    near_t = self.time_s
            self.open[side] = -1.0
            yield from self._settle(1.0)
            self.kneel_at = None
            t0 = self.time_s
            while self.time_s - t0 < 8.0 and self._mode() != 0:
                yield self.rest()
            yield from self._settle(1.0)
            self.angles[:] = self._arm_now_all()
            self.bias[:] = 0.0
            if self._holding(side) and box(self._thing(id)).bottom > b.bottom + 0.1:
                self.carrying = id
                self.grasp = "kneeling"
                return side
            self.open[side] = 1.0
            yield from self._settle(0.5)
        raise Failed(Said.NEED_HELP, f"I can't get {what} off the floor")

    def _mode(self) -> int:
        return int(self.signals["mode"][0])

    def _hand(self, side: int) -> Array:
        return np.array(self.signals["true_hands_m"][3 * side : 3 * side + 3])

    def _plan_reach(
        self, at: Array, points: Array, before: Sequence[Array], step_in: float = 0.0
    ) -> tuple[int, Array] | None:
        """Which hand can get to `at`, the nearest first, and a point from which to go there."""
        lateral = float((at - np.array(self.room["robot_at"]))[[0, 2]] @ self._right())
        for side in (RIGHT, LEFT) if lateral >= 0 else (LEFT, RIGHT):
            if self._off(side, at, points, step_in) > 0.02:
                continue
            for b in before:
                if self._off(side, b, points, step_in) < 0.035:
                    return side, b
        return None

    def _off(
        self,
        side: int,
        at: Array,
        points: Array,
        step_in: float = 0.0,
        across: Array | None = None,
    ) -> float:
        """How near a hand gets there, after stepping `step_in` ahead. Where that takes a joint to
        its end, never: a servo at its end can't hold the arm up, and the robot falls reaching."""
        local_at, local_points, local_across = self._to_trunk(at, points, across)
        local_at[2] += step_in
        q, off = self._solve(side, local_at, local_points, local_across, None, MARGIN_RAD)
        low, high = self._limits[5 * side : 5 * side + 5].T
        return math.inf if np.minimum(q - low, high - q).min() < END_RAD else off

    def _take(
        self, id: str, what: str, two_hands: bool = True
    ) -> Generator[Array, None, int | None]:
        """Takes hold of it where it stands, by its shape (`grasp.grasps`), without walking; returns
        the hand that holds it, or `None` for both."""
        thing = self._thing(id)
        tried = []
        for level in grasps(thing, self.room["robot_at"], self._ahead()):
            if len(level.grips) > 1 and not two_hands:
                continue
            way = self._tilted(level, box(thing))
            if way is None:
                tried.append(f"{level.how}: too high to hold so low")
                continue
            # Under a lip the fixed jaw goes below and the moving one presses from above.
            self.either_way = way.how != "lip"
            hands = self._hands_for(way)
            if hands is None:
                tried.append(f"{way.how}: out of reach")
                continue
            bottom = box(self._thing(id)).bottom
            ok = yield from self._grip(way, hands)
            if ok:
                # Up and a little in toward the body.
                lift = way.lift - self._ahead() * 0.03
                for side, grip in zip(hands, way.grips, strict=True):
                    yield from self._reach(
                        side, grip.at + lift, grip.points, 1.5, across=grip.across, near=0.05
                    )
                yield from self._settle(1.0)
                if box(self._thing(id)).bottom > bottom + 0.5 * float(way.lift[1]):
                    self.carrying = id
                    self.grasp = way.how
                    return hands[0] if len(hands) == 1 else None
                tried.append(f"{way.how}: slipped")
            else:
                tried.append(f"{way.how}: missed")
            for side in hands:
                self.open[side] = 1.0
            yield from self._settle(0.5)
            for side in hands:
                yield from self._up_and_away(side)
            thing = self._thing(id)
        if not tried:
            raise Failed(Said.NEED_HELP, f"I can't hold {what}")
        raise Failed(Said.NEED_HELP, f"I can't hold {what} ({'; '.join(tried)})")

    def _tilted(self, way: Grasp, b: Box) -> Grasp | None:
        """With its fingers tilted up as high hands need them, 25° at 0.3 m above the trunk's
        origin: then its palm hangs lower than the grip and the grip must be higher."""
        grips = []
        for g in way.grips:
            if abs(float(g.points[1])) > 0.5:
                grips.append(g)
                continue
            local_at, _, _ = self._to_trunk(g.at, g.points)
            tilt = math.radians(25.0) * float(np.clip((local_at[1] - 0.1) / 0.2, 0.0, 1.0))
            level = g.points * np.array([1.0, 0.0, 1.0])
            level /= max(float(np.linalg.norm(level)), 1e-6)
            points = level * math.cos(tilt) + UP * math.sin(tilt)
            lowest = b.bottom + PAD_HALF_M + 0.09 * math.sin(tilt)
            if way.how == "lip" or lowest <= g.at[1]:
                grips.append(replace(g, points=points))
                continue
            if lowest > b.bottom + b.height - 0.01:
                return None
            lift = UP * (lowest - g.at[1])
            grips.append(replace(g, at=g.at + lift, points=points, before=g.before + lift))
        return replace(way, grips=grips)

    def _hands_for(self, way: Grasp) -> list[int] | None:
        """Which hand does each grip, if they can get there and to the points before."""
        if len(way.grips) == 2:
            right = self._right()
            rightmost = max((0, 1), key=lambda i: float(way.grips[i].at[[0, 2]] @ right))
            hands = [RIGHT if i == rightmost else LEFT for i in range(2)]
            options = [hands]
        else:
            g = way.grips[0]
            lateral = float((g.at - np.array(self.room["robot_at"]))[[0, 2]] @ self._right())
            near = [RIGHT, LEFT] if lateral >= 0 else [LEFT, RIGHT]
            options = [[s] for s in (near if way.side is None else [way.side])]
        for hands in options:
            if all(
                self._off(s, g.at, g.points, across=g.across) < 0.015
                and self._off(s, g.before, g.points, across=g.across) < 0.03
                for s, g in zip(hands, way.grips, strict=True)
            ):
                return hands
        return None

    def _grip(self, way: Grasp, hands: list[int]) -> Generator[Array, None, bool]:
        """Brings the hands to the points before, then onto the grip, and closes them."""
        for side in (LEFT, RIGHT):
            if side not in hands:
                yield from self._lower(side)
        for side, g in zip(hands, way.grips, strict=True):
            self.open[side] = -1.0 if way.how == "two hands" else 1.0
            if self._hanging(side):
                yield from self._over(side, g)
            ok = yield from self._reach(
                side, g.before, g.points, 2.5, near=0.04, across=g.across, servo=True
            )
            if not ok:
                return False
        for side, g in zip(hands, way.grips, strict=True):
            ok = yield from self._reach(side, g.at, g.points, 2.0, across=g.across, servo=True)
            if not ok and way.how != "two hands":
                return False
        if way.how == "two hands":
            # Squeezed: each hand told 2.5 cm further in than the side it meets.
            middle = (way.grips[0].at + way.grips[1].at) / 2
            for side, g in zip(hands, way.grips, strict=True):
                inward = middle - g.at
                inward[1] = 0.0
                inward /= max(float(np.linalg.norm(inward)), 1e-6)
                yield from self._reach(
                    side, g.at + inward * 0.025, g.points, 0.6, settle=False, across=g.across
                )
            yield from self._settle(0.6)
            return True
        for side in hands:
            self.open[side] = -1.0
        yield from self._settle(0.8)
        return all(self._holding(s, thin=g.thin) for s, g in zip(hands, way.grips, strict=True))

    def _over(self, side: int, grip: Grip) -> Step:
        """Raises a hanging arm beside the furniture to the height of the point before: its hands
        reach table height only 0.4 m ahead or more, beyond the edge when it stands close. It comes
        down on the point before from 20 cm above: the arm sags on the way."""
        local_at, local_points, local_across = self._to_trunk(grip.before, grip.points, grip.across)
        outside = 0.37 if side == RIGHT else -0.37
        beside = np.array([outside, local_at[1] + 0.12, -0.4])
        q, _ = self._solve(side, beside, local_points, local_across, None, MARGIN_RAD)
        yield from self._move(side, q)
        yield from self._settle(0.5)
        yield from self._reach(side, grip.before + UP * 0.2, grip.points, 1.0, across=grip.across)

    def _up_and_away(self, side: int) -> Step:
        """Opens, rises and comes back toward the body, then hangs."""
        if self._hanging(side):
            return
        at = self._grip_world(side, told=True)
        yield from self._reach(
            side, at + UP * 0.08 - self._ahead() * 0.05, self._ahead(), 1.0, settle=False
        )
        yield from self._lower(side)

    def _right(self) -> Array:
        h = self._heading()
        return np.array([math.cos(h), -math.sin(h)])

    def _place(self, id: str, side: int, spot: dict, what: str) -> Step:
        """Sets it down on a surface, or drops it into a container from just above its rim."""
        yield from self._carry_pose(side)
        near = self._spot_point(spot)
        self.focus = np.array([near[0], spot["at"][1], near[1]])
        yield from self._approach(near, spot["on"], what, side)
        if not self._holding(side):
            raise Failed(Said.NEED_HELP, f"I dropped {what}")
        thing = self._thing(id)
        grip = self._grip_world(side)
        above_bottom = grip[1] - (thing["at"][1] - thing["low_m"])
        height = spot["at"][1] + (0.04 if spot["container"] else 0.012) + above_bottom
        ahead = self._ahead()
        up = np.array([0.0, 1.0, 0.0])
        goal = None
        for p in self._spot_points(spot):
            at = np.array([p[0], height, p[1]])
            if self._off(side, at, ahead) < 0.025 and self._off(side, at + up * 0.05, ahead) < 0.03:
                goal = at
                break
        if goal is None:
            raise Failed(Said.CANT_REACH, f"the place for {what}")
        yield from self._reach(side, goal + up * 0.05, ahead, 2.0)
        yield from self._reach(side, goal, ahead, 1.0)
        yield from self._let_go(side)

    def _spot_point(self, spot: dict) -> Array:
        """The point of a home nearest to the robot, on the floor plan."""
        return self._spot_points(spot)[0]

    def _spot_points(self, spot: dict) -> list[Array]:
        """Points of a home's surface or opening, 5 cm in from its edges, the nearest to the robot
        first."""
        at = np.array(spot["at"], dtype=float)[[0, 2]]
        yaw = spot["yaw"]
        s, c = math.sin(yaw), math.cos(yaw)
        ax, az = np.array([c, -s]), np.array([s, c])
        half = np.maximum(np.array(spot["half"]) - 0.05, 0.0)
        points = [
            at + ax * x + az * z
            for x in np.linspace(-half[0], half[0], max(2, int(half[0] / 0.04) + 1))
            for z in np.linspace(-half[1], half[1], max(2, int(half[1] / 0.04) + 1))
        ]
        here = self._here()
        return sorted(points, key=lambda p: float(np.hypot(*(p - here))))

    def _under(self, at: Array) -> str | None:
        """The fixture below a point."""
        for f in self.room["fixtures"]:
            if _inside(f, at[[0, 2]], 0.02) and f["top_m"] - 0.05 < at[1]:
                return f["id"]
        return None

    # Doors and drawers

    def _door(self, id: str, open_it: bool, what: str) -> Step:
        parts = [m for m in self.room["moving"] if m["on"] == id]
        if not parts:
            raise Failed(Said.CANT_REACH if self._fixture(id) is None else Said.NEED_HELP, what)
        todo = [m for m in parts if m["open"] != open_it]
        if open_it and len(todo) == len(parts):
            todo = sorted(todo, key=lambda m: abs(m["handle"][1] - 0.5))[:1]
        for part in todo:
            if part["handle"][1] > HIGHEST_M or part["handle"][1] < LOWEST_M:
                raise Failed(Said.CANT_REACH, what)
            self.focus = np.array(part["handle"], dtype=float)
            yield from (self._pull(part, what) if open_it else self._push(part, what))
            now = self._moving(part["id"])
            if now["open"] != open_it:
                raise Failed(Said.NEED_HELP, f"{what} won't {'open' if open_it else 'close'}")

    def _moving(self, id: str) -> dict:
        return next(m for m in self.room["moving"] if m["id"] == id)

    def _pull(self, part: dict, what: str) -> Step:
        """Grips the handle and pulls it out along the way the front faces, following the handle as
        it swings."""
        handle = np.array(part["handle"])
        out = np.array(part["out"])
        side = yield from self._approach(handle[[0, 2]], part["on"], what, reach_m=REACH_M + 0.04)
        for _ in range(2):
            part = self._moving(part["id"])
            handle = np.array(part["handle"])
            out = np.array(part["out"])
            self.open[side] = 1.0
            ok = yield from self._reach(side, handle + out * 0.06, -out, 2.0)
            if not ok:
                raise Failed(Said.CANT_REACH, what)
            yield from self._reach(side, handle - out * 0.005, -out, 1.0)
            self.open[side] = -1.0
            yield from self._settle(0.6)
            if self._holding(side, thin=True):
                break
            yield from self._let_go(side)
        else:
            raise Failed(Said.NEED_HELP, f"I can't hold the handle of {what}")
        want = 0.12 if part["slides"] else 0.5
        for _ in range(int(4.0 / 0.25)):
            part = self._moving(part["id"])
            if part["state"] >= want:
                break
            handle = np.array(part["handle"])
            out = np.array(part["out"])
            ok = yield from self._reach(side, handle + out * 0.04, -out, 0.25, settle=False)
            if not ok:
                break
        yield from self._let_go(side)
        yield from self._back_off()

    def _push(self, part: dict, what: str) -> Step:
        """Walks up and pushes the front shut."""
        handle = np.array(part["handle"])
        side = yield from self._approach(
            handle[[0, 2]], part["on"], what, reach_m=REACH_M, outer=part
        )
        side = self._push_side(part, side)
        yield from self._shut(part, side)
        yield from self._back_off()

    def _shut(self, part: dict, side: int) -> Step:
        """Pushes a front shut with the closed hand: a drawer's front with the fingertips, a door's
        leaf near its free edge with the side of the hand. Below the handle, so that the hand
        doesn't hook it."""
        self.open[side] = -1.0
        last, still = math.inf, 0
        switched = False
        for _ in range(int(12.0 / 0.25)):
            part = self._moving(part["id"])
            if not part["open"] and part["state"] < 0.02:
                break
            at, points, across = self._push_pose(part)
            if self._hanging(side):
                # In front of the face first, outside the wedge that a door's leaf sweeps.
                out = np.array(part["out"])
                before = at + out * 0.14
                yield from self._over(side, Grip(at, points, across, before))
                yield from self._reach(side, before, points, 1.0, across=across)
            ok = yield from self._reach(side, at, points, 0.25, settle=False, across=across)
            if not ok and not switched:
                # Its arm got as far as it goes: the other one goes on, from the front.
                yield from self._lower(side)
                side, switched = 1 - side, True
                self.open[side] = -1.0
                continue
            if not ok:
                break
            # Its arm alone is weak; when the front doesn't give, the robot leans in with a small
            # step.
            still = still + 1 if part["state"] > last - 0.005 else 0
            last = min(last, part["state"])
            if still >= 4:
                for _ in range(3):
                    yield self.rest(0.3)
                yield from self._settle(1.0)
                still = 0
        # Down, then back: the hand comes away below the handle instead of hooking it.
        part = self._moving(part["id"])
        out = np.array(part["out"])
        at = self._grip_world(side, told=True)
        yield from self._reach(side, at - UP * 0.06, -out, 0.6, settle=False)
        yield from self._reach(side, at - UP * 0.06 + out * 0.1, -out, 0.8, settle=False)
        self.open[side] = 1.0
        yield from self._lower(side)

    def _push_side(self, part: dict, nearer: int) -> int:
        """A door's leaf is pushed from the side its face looks to, with the hand of that side."""
        if part["slides"]:
            return nearer
        across = float(np.array(part["out"])[[0, 2]] @ self._right())
        if abs(across) < 0.2:
            return nearer
        return RIGHT if across > 0 else LEFT

    def _push_pose(self, part: dict) -> tuple[Array, Array, Array | None]:
        """Where the hand goes to push it, where its fingers point, and the way its jaw closes."""
        handle = np.array(part["handle"])
        out = np.array(part["out"])
        low = handle - (0.0, 0.05, 0.0)
        if part["slides"]:
            # The fingertips stand 5 cm past the middle of the grip: aim 4 cm beyond the front.
            return low - out * 0.09, -out, None
        hinge = np.array(part["hinge"])
        leaf = (handle - hinge) * np.array([1.0, 0.0, 1.0])
        length = float(np.linalg.norm(leaf))
        leaf /= max(length, 1e-6)
        near_edge = hinge + leaf * (length - 0.02)
        near_edge[1] = low[1]
        points = -leaf + self._ahead()
        points /= max(float(np.linalg.norm(points)), 1e-6)
        return near_edge - out * 0.04, points, out

    # Wiping and vacuuming

    def _wipe(self, id: str, what: str) -> Step:
        """Takes the cloth from the bench, wipes the top in strokes, and puts the cloth back."""
        f = self._fixture(id)
        if f is None or not 0.2 < f["top_m"] <= HIGHEST_M:
            raise Failed(Said.CANT_REACH, what)
        if not self.room["cloth"]["held"]:
            cloth = np.array(self.room["cloth"]["at"])
            self.focus = cloth
            yield from self._approach(cloth[[0, 2]], self._bench()["id"], "the cloth")
            yield from self._step_in(cloth)
            side = yield from self._take_cloth()
        else:
            side = RIGHT if self._holding(RIGHT, thin=True) else LEFT
        yield from self._carry_pose(side)
        middle = np.array([f["at"][0], f["top_m"], f["at"][1]])
        self.focus = middle
        side = yield from self._approach(middle[[0, 2]], id, what, side)
        yield from self._step_in(middle)
        yield from self._wipe_strokes(side, f)
        yield from self._let_go(side)

    def _bench(self) -> dict:
        return next(f for f in self.room["fixtures"] if f["cls"] == "bench")

    def _take_cloth(self) -> Generator[Array, None, int]:
        """Takes the cloth by the rib of its holder, from above, the jaw closing across the rib and
        the fingers along it, away from the body."""
        cloth = self.room["cloth"]
        at = np.array(cloth["at"])
        size, rib = np.array(cloth["size"]), np.array(cloth["rib_m"])
        along = rotate(cloth["turn"], (1.0, 0.0, 0.0))
        if float(along @ self._ahead()) < 0:
            along = -along
        middle = at + UP * (size[1] / 2 + rib[1] / 2 - 0.005)
        across = rotate(cloth["turn"], (0.0, 0.0, 1.0))
        grip = Grip(middle, along, across, middle + UP * 0.07, thin=True)
        way = Grasp("rib", [grip], lift=UP * 0.06)
        hands = self._hands_for(way)
        if hands is None:
            raise Failed(Said.CANT_REACH, "the cloth")
        low = float(at[1])
        for _ in range(2):
            ok = yield from self._grip(way, hands)
            if ok:
                yield from self._reach(hands[0], middle + way.lift, along, 1.0, across=across)
                if float(self.room["cloth"]["at"][1]) > low + 0.015:
                    return hands[0]
            self.open[hands[0]] = 1.0
            yield from self._up_and_away(hands[0])
        raise Failed(Said.NEED_HELP, "the cloth slips from my hand")

    def _wipe_strokes(self, side: int, f: dict) -> Step:
        """Side to side over the part of the top in reach, in rows 5 cm apart (the pad is 7.5 cm
        deep), pressing about 1 kPa: lower when the cloth presses less, higher when more."""
        self.phase = "wiping"
        ahead = self._ahead()
        right = np.array([-ahead[2], 0.0, ahead[0]])
        here = np.array(self.room["robot_at"])
        top = float(f["top_m"])
        cloth = self.room["cloth"]
        # The middle of the grip, on the rib, above the cloth's face.
        above = float(cloth["size"][1] + cloth["rib_m"][1] / 2 - 0.005)
        press = 0.004
        lateral = 0.15 if side == RIGHT else -0.15
        for row, depth in enumerate((0.42, 0.47, 0.52, 0.57)):
            for k in range(9):
                across = (k / 8 - 0.5) * 0.24 * (1 if row % 2 == 0 else -1)
                p = here + ahead * depth + right * (lateral + across)
                if not _inside(f, p[[0, 2]], -0.05):
                    continue
                p[1] = top + above - press
                yield from self._reach(side, p, ahead, 0.3, settle=False, across=right)
                pressure = float(self.room["cloth"]["pressure_pa"])
                press = float(
                    np.clip(
                        press + (0.002 if pressure < 600 else -0.002 if pressure > 1500 else 0),
                        -0.01,
                        0.03,
                    )
                )
            yield from self._reach(
                side,
                self._grip_world(side, told=True) + UP * 0.03,
                ahead,
                0.3,
                settle=False,
                across=right,
            )

    def _vacuum(self, task: Task) -> Step:
        raise Failed(Said.NEED_HELP, "I can't vacuum yet")
        yield self.rest()

    def _take_vacuum(self, side: int) -> Generator[Array, None, int]:
        """Takes the vacuum leaning on the bench by its wand above the unit: fingers ahead, the jaw
        closing across, the wand lying in the gap between the jaws."""
        v = self.room["vacuum"]
        hold = np.array(v["hold"])
        ahead = self._ahead()
        right = np.array([-ahead[2], 0.0, ahead[0]])
        grip = Grip(hold, ahead.copy(), right, hold - ahead * 0.1, thin=True)
        way = Grasp("wand", [grip], side=side)
        hands = self._hands_for(way)
        if hands is None:
            raise Failed(Said.CANT_REACH, "the vacuum")
        ok = yield from self._grip(way, hands)
        if not ok:
            self.open[hands[0]] = 1.0
            yield from self._up_and_away(hands[0])
            raise Failed(Said.NEED_HELP, "the vacuum slips from my hand")
        return hands[0]

    def _vacuum_strokes(self, side: int, strokes: int = 6) -> Step:
        """Pulls the vacuum's top back so that it stands on its head, then pushes and pulls it: the
        head glides 15 to 25 cm each way."""
        self.phase = "vacuuming"
        ahead = self._ahead()
        start = self._grip_world(side, told=True)
        back = start - ahead * 0.12 - UP * 0.05
        yield from self._reach(side, back, ahead, 1.5, across=self._right3())
        for k in range(strokes):
            to = back + ahead * (0.1 if k % 2 == 0 else -0.04)
            yield from self._reach(side, to, ahead, 0.8, settle=False, across=self._right3())

    def _right3(self) -> Array:
        r = self._right()
        return np.array([r[0], 0.0, r[1]])

    # Moving about

    def _approach(
        self,
        point: Array,
        under: str | None,
        what: str,
        side: int | None = None,
        reach_m: float = REACH_M,
        outer: dict | None = None,
    ) -> Generator[Array, None, int]:
        """Walks to stand at the furniture `under` facing it, with `point` in front of one shoulder;
        returns which."""
        f = self._fixture(under) if under else None
        assert self.floor is not None
        options = []
        for face, normal, edge in _faces(f, point) if f else [(0, None, point)]:
            if normal is None:
                continue
            depth = float(np.dot(edge - point, normal))
            if depth > reach_m + 0.05 + STEP_IN_M - STAND_M:
                continue
            stand_m = max(STAND_M, reach_m - depth)
            for s in (RIGHT, LEFT) if side is None else (side,):
                # Facing -normal, its right is the normal turned a quarter to the left.
                right = np.array([normal[1], -normal[0]])
                shoulder = 0.12 if s == RIGHT else -0.12
                stand = edge + normal * stand_m - right * shoulder
                lanes = [
                    stand + normal * d + right * x
                    for d in np.linspace(0.0, 0.7, 8)
                    for x in (-0.36, 0.0, 0.36)
                ]
                if not all(
                    self.floor.free(p, 0.18 if x == 0 else 0.05)
                    for p, x in zip(lanes, [-1, 0, 1] * 8, strict=True)
                ):
                    continue
                cost = depth + 0.1 * face
                options.append((cost, s, stand, normal, edge))
        if not options:
            raise Failed(Said.CANT_REACH, what)
        options.sort(key=lambda o: o[0])
        for _, s, stand, normal, edge in options[:3]:
            facing = math.atan2(normal[0], normal[1])
            reached = yield from self._walk_to(stand + normal * 0.7, facing)
            if not reached:
                continue
            yield from self._creep(stand, facing)
            self.edge = edge
            yield from self._keep_from_edge()
            return s
        raise Failed(Said.CANT_REACH, what)

    def _walk_to(self, goal: Array, facing: float | None = None) -> Generator[Array, None, bool]:
        """Along a path clear of furniture, then turns to `facing` on a small arc; False if there is
        no path or it gets stuck. Its walk hardly turns on the spot or steps aside, so it always
        walks on a little while it turns."""
        assert self.floor is not None
        goal = self.floor.nearest_free(goal, WALK_M)
        path = self.floor.path(self._here(), goal, WALK_M)
        if path is None:
            return False
        self.phase = "walking"
        yield from self._carry_pose()
        k = 0
        stuck_t, best = self.time_s, math.inf
        while True:
            here = self._here()
            left = float(np.hypot(*(goal - here)))
            if left < 0.12:
                break
            if left < best - 0.05:
                best, stuck_t = left, self.time_s
            if self.time_s - stuck_t > 10.0:
                return False
            while k < len(path) - 1 and float(np.hypot(*(path[k] - here))) < 0.3:
                k += 1
            gap = path[k] - here
            err = wrap(math.atan2(-gap[0], -gap[1]) - self._heading())
            if abs(err) > 1.2:
                yield self.walk(0.2, -0.5 * math.copysign(1.0, err))
            else:
                yield self.walk(
                    float(np.clip(0.2 + 0.5 * left, 0.25, 0.6)),
                    -float(np.clip(1.2 * err, -0.5, 0.5)),
                )
        if facing is not None:
            yield from self._turn_to(facing)
        return True

    def _creep(self, stand: Array, facing: float) -> Step:
        """Walks slowly up to a standing place along `facing`, steering onto the line through it,
        and stops."""
        self.phase = "stepping up"
        t0 = self.time_s
        ahead = ahead_of(facing)
        side = np.array([math.cos(facing), -math.sin(facing)])
        stepping = self.stepping and self.config.action_size > self.at["stand"] + 1
        while self.time_s - t0 < 8.0:
            gap = stand - self._here()
            along = float(gap @ ahead)
            if along < 0.06 or (stepping and along < 0.25):
                break
            across = float(gap @ side)
            want = facing - math.atan2(across, max(along, 0.15))
            err = wrap(want - self._heading())
            yield self.walk(0.25, -float(np.clip(1.5 * err, -0.4, 0.4)))
        yield from self._settle(1.0)
        if stepping:
            # The last of the way in measured steps (`step.bin`).
            for _ in range(2):
                gap = stand - self._here()
                if np.linalg.norm(gap) < 0.04:
                    break
                yield from self._step(gap * min(1.0, STEP_M / float(np.linalg.norm(gap))))

    def _step_in(self, at: Array) -> Step:
        """With its hands up over the edge, it steps closer to what is further in: in short pushes,
        since its walk goes on for a step after it is told to stop."""
        for _ in range(8):
            far = (
                float((np.asarray(at)[[0, 2]] - self._here()) @ ahead_of(self._heading())) - REACH_M
            )
            if self.edge is not None:
                far = min(far, self._edge_ahead() - (STAND_M - STEP_IN_M))
            if -0.05 < far < 0.1:
                return
            if self.stepping and self.config.action_size > self.at["stand"] + 1:
                yield from self._step(ahead_of(self._heading()) * far)
                return
            for _ in range(1 if far > 0 else 3):
                yield self.rest(0.25 if far > 0 else -0.5)
            yield from self._settle(1.5)

    def _step(self, by: Array) -> Step:
        """Stands still, then a measured step by `by` on the floor plan (`step.bin`): within 2 cm,
        where its walk moves it 2 to 16 cm."""
        self.phase = "stepping"
        t0 = self.time_s
        while self.time_s - t0 < 4.0 and (self._mode() != STANDING or self.time_s - t0 < 0.5):
            action = self.rest()
            action[self.at["stand"]] = 0.4
            yield action
        if self._mode() != STANDING:
            return
        goal = self._feet() + by
        self.step_to = goal
        t0 = self.time_s
        while self.time_s - t0 < 4.0 and np.linalg.norm(self._feet() - goal) > 0.02:
            yield self.rest()
        self.step_to = None
        t0 = self.time_s
        while self.time_s - t0 < 1.0:
            action = self.rest()
            action[self.at["stand"]] = 0.4
            yield action
        yield from self._settle(0.5)

    def _feet(self) -> Array:
        return np.array(self.signals["true_feet_m"]).reshape(2, 3).mean(0)[[0, 2]]

    def _keep_from_edge(self) -> Step:
        """A small step back if its hands would rise into the edge in front."""
        for _ in range(3):
            if self.edge is None or self._edge_ahead() > LIFT_M + 0.08:
                return
            t0 = self.time_s
            while self.time_s - t0 < 0.4:
                yield self.walk(-0.3, 0.0)
            yield from self._settle(0.8)

    def _edge_ahead(self) -> float:
        assert self.edge is not None
        return float((self.edge - self._here()) @ ahead_of(self._heading()))

    def _turn_to(self, facing: float) -> Step:
        """On a small arc: it walks ahead slowly while it turns."""
        t0 = self.time_s
        while self.time_s - t0 < 8.0:
            err = wrap(facing - self._heading())
            if abs(err) < 0.1:
                break
            yield self.walk(0.2, -0.5 * math.copysign(1.0, err) if abs(err) > 0.3 else -1.5 * err)

    def _back_off(self) -> Step:
        self.phase = "stepping back"
        yield from self._carry_pose()
        t0 = self.time_s
        while self.time_s - t0 < 1.5:
            yield self.walk(-0.3, 0.0)

    def _settle(self, seconds: float) -> Step:
        t0 = self.time_s
        while self.time_s - t0 < seconds:
            yield self.rest()

    # Arms

    def _reach(
        self,
        side: int,
        at: Array,
        points: Array,
        seconds: float,
        settle: bool = True,
        near: float = 0.03,
        across: Array | None = None,
        servo: bool = False,
    ) -> Generator[Array, None, bool]:
        """Moves a hand there, pointing its fingers as near to `points` as it can with the jaw
        closing level; False if it can't get within `near`."""
        self.phase = f"reaching with the {'right' if side else 'left'} hand"
        self.focus = np.asarray(at, dtype=float)
        sl = slice(5 * side, 5 * side + 5)
        if self._hanging(side):
            raised = yield from self._raise(side, at)
            if not raised:
                return False
        t0 = self.time_s
        arrived = None
        best = math.inf
        while True:
            # Straight toward it, a few centimetres at a time, so that the hand goes over the edge
            # and not into it.
            told = self._grip_world(side, told=True)
            gap = np.asarray(at) - told
            far = float(np.linalg.norm(gap))
            goal = told + gap * min(1.0, 0.03 / max(far, 1e-6))
            miss = np.asarray(at) - self._grip_world(side)
            if servo and far <= 0.03:
                # Where it is, measured, against where it should be: what the arm's sag and the
                # kinematics miss, as far as 3 cm.
                goal = told + np.clip(0.3 * miss, -0.004, 0.004)
                goal = at + (goal - at) * min(
                    1.0, 0.03 / max(float(np.linalg.norm(goal - at)), 1e-6)
                )
            local_at, local_points, local_across = self._to_trunk(goal, points, across)
            start = self.angles[sl].copy()
            q, off = self._solve(side, local_at, local_points, local_across, start, MARGIN_RAD)
            if off > 0.05 or self.time_s - t0 > seconds + 6.0:
                return False
            step = np.clip(q - start, -0.08, 0.08)
            for k in range(1, 5):
                self.angles[sl] = start + step * k / 4
                self._hold_up(side)
                yield self.rest()
            if far > 0.03:
                continue
            best = min(best, off)
            arrived = arrived or self.time_s
            if off > near and self.time_s - arrived > 1.0:
                return False
            if self.time_s - arrived > seconds or not settle:
                break
            if servo and float(np.linalg.norm(miss)) < 0.006:
                break
            if np.max(np.abs(self._arm_now(side) - q)) < 0.025 and self.time_s - arrived > 0.3:
                break
        return best <= near

    def _raise(self, side: int, at: Array, step: bool = True) -> Generator[Array, None, bool]:
        """Raises a hanging arm to the height of `at` in front of the edge, then steps in."""
        self.phase = f"reaching with the {'right' if side else 'left'} hand"
        local_at, _, local_across = self._to_trunk(at, self._ahead())
        ahead = LIFT_M if self.edge is None else min(self._edge_ahead() - 0.09, 0.5)
        for over in (0.03, 0.01, 0.0):
            lift = np.array([local_at[0], local_at[1] + over, -ahead])
            q, off = self._solve(
                side, lift, np.array([0.0, 0.0, -1.0]), local_across, None, MARGIN_RAD
            )
            if off < 0.03:
                break
        else:
            return False
        yield from self._move(side, q)
        yield from self._settle(0.8)
        if step:
            yield from self._step_in(at)
        return True

    def _move(self, side: int, q: Vec, rad_s: float = 0.6) -> Step:
        """Turns an arm's joints there no faster than `rad_s`: fast arms make its legs step."""
        sl = slice(5 * side, 5 * side + 5)
        start = self.angles[sl].copy()
        q = np.asarray(q, dtype=float)
        steps = max(1, int(float(np.abs(q - start).max()) / rad_s / 0.05))
        for k in range(1, steps + 1):
            self.angles[sl] = start + (q - start) * k / steps
            self._hold_up(side)
            yield self.rest()

    def _solve(
        self,
        side: int,
        at: Array,
        points: Array,
        across: Array,
        start: Array | None = None,
        margin: float = 0.0,
    ) -> tuple[Array, float]:
        """`SimConfig.reach` for one hand, from `start` or else hanging, then from the arm held
        out."""
        q, off = self.config.reach(
            [0.0] * 5 if start is None else [float(a) for a in start],
            [float(a) for a in at],
            [float(a) for a in points],
            [float(a) for a in across],
            side=side,
            margin_rad=margin,
            either_way=self.either_way,
            starts=self._starts[side],
        )
        return np.array(q), off

    def _hand_grips(self, angles: Vec) -> Array:
        """(2, 3, 3): per hand, the middle between its pads, where its fingers point, and the way
        its jaw closes."""
        return np.array(self.config.hand_grip([float(a) for a in angles]))

    def _hold_up(self, side: int) -> None:
        """The arms' servos give way under load: tell them more, as far as 0.9 rad (9 N·m of their
        peak)."""
        sl = slice(5 * side, 5 * side + 5)
        self.bias[sl] = np.clip(
            self.bias[sl] + 0.15 * (self.angles[sl] - self._arm_now(side)), -0.9, 0.9
        )

    def _hanging(self, side: int) -> bool:
        return float(np.abs(self.angles[5 * side : 5 * side + 5]).max()) < 0.05

    def _lower(self, side: int) -> Step:
        """Back the way it came: up a little, back in front of the edge, down."""
        if self._hanging(side):
            return
        sl = slice(5 * side, 5 * side + 5)
        here = self._hand_grips(self.angles)[side]
        backs = [here[0] + (0.0, 0.04, 0.0)]
        if self.edge is not None and self._edge_ahead() < LIFT_M + 0.08:
            # Too near the edge to come down in front of it: out beside it first.
            outside = 0.37 if side == RIGHT else -0.37
            backs.append(np.array([outside, here[0][1] + 0.04, -0.4]))
        else:
            backs.append(np.array([here[0][0], here[0][1] + 0.04, -LIFT_M + 0.02]))
        for back in backs:
            q, _ = self._solve(side, back, here[1], here[2], self.angles[sl].copy())
            yield from self._move(side, q)
        yield from self._move(side, np.zeros(5))
        self.bias[sl] = 0.0

    def _carry_pose(self, side: int | None = None) -> Step:
        """Arms down by its sides: its walk is steadiest so. Without anything to carry they swing as
        it walks."""
        for s in (LEFT, RIGHT):
            yield from self._lower(s)
        self.angles[:] = 0.0
        self.bias[:] = 0.0
        yield from self._settle(0.6)

    def _hang_arms(self) -> Step:
        """Arms down by its sides, out of the way of furniture."""
        for s in (LEFT, RIGHT):
            yield from self._lower(s)
        yield from self._settle(0.4)

    def _let_go(self, side: int | None = None) -> Step:
        for s in (LEFT, RIGHT) if side is None else (side,):
            self.open[s] = 1.0
        self.carrying = None
        yield from self._settle(0.5)
        if side is not None:
            at = self._grip_world(side)
            yield from self._reach(
                side, at + np.array([0, 0.06, 0]) - self._ahead() * 0.08, self._ahead(), 1.0
            )

    def _holding(self, side: int, thin: bool = False) -> bool:
        width = float(self.signals["hand_width_m"][side])
        load = float(self.signals["hand_load_nm"][side])
        return width > (0.019 if thin else 0.025) and load > 0.05

    # Where it is

    def _here(self) -> Array:
        return np.array(self.room["robot_at"])[[0, 2]]

    def _heading(self) -> float:
        return heading(self.room["robot_turn"])

    def _ahead(self) -> Array:
        a = ahead_of(self._heading())
        return np.array([a[0], 0.0, a[1]])

    def _to_trunk(
        self, at: Array, points: Array, across: Array | None = None
    ) -> tuple[Array, Array, Array]:
        """In the trunk's frame; the jaw closes level unless `across` says otherwise."""
        turn = np.array(self.room["robot_turn"])
        back = turn * np.array([-1, -1, -1, 1])
        local_at = rotate(back, np.asarray(at) - np.array(self.room["robot_at"]))
        local_points = rotate(back, points)
        if across is not None:
            return local_at, local_points, rotate(back, across)
        up = rotate(back, (0.0, 1.0, 0.0))
        across = np.cross(local_points, up)
        if np.linalg.norm(across) < 1e-3:
            across = np.array([1.0, 0.0, 0.0])
        return local_at, local_points, across / np.linalg.norm(across)

    def _grip_world(self, side: int, told: bool = False) -> Array:
        grip = self._hand_grips(self.angles if told else self._arm_now_all())[side][0]
        return np.array(self.room["robot_at"]) + rotate(self.room["robot_turn"], grip)

    def _arm_now_all(self) -> Array:
        return np.array(self.signals["joint_angles_rad"][:10])

    def _arm_now(self, side: int) -> Array:
        return self._arm_now_all()[5 * side : 5 * side + 5]

    def rest(self, ahead: float = 0.0, turn: float = 0.0, right: float = 0.0) -> Array:
        """An action that keeps the arms and grippers as told."""
        action = np.zeros(self.config.action_size, dtype=np.float32)
        action[0], action[1], action[2] = ahead, turn, right
        hands, arms, kneel = self.at["hands"], self.at["arms"], self.at["kneel"]
        action[hands:arms] = self.open
        action[arms] = 1.0
        low, high = self._limits.T
        action[arms + 1 : kneel] = np.clip(
            (self.angles + self.bias - low) / (high - low) * 2 - 1, -1, 1
        )
        if self.step_to is not None:
            action[self.at["stand"]] = 0.4
            action[self.at["stand"] + 1] = 1.0
            off = self.step_to - self._here()
            action[self.at["kneel"] + 1] = float(off @ ahead_of(self._heading()))
            action[self.at["kneel"] + 2] = float(off @ -right_of(self._heading()))
        held = self.kneel_at if self.kneel_at is not None else self.stand_at
        if held is not None:
            heading = self._heading()
            off = held - np.array(self.room["robot_at"])
            action[self.at["kneel"] + 1] = float(off[[0, 2]] @ ahead_of(heading))
            action[self.at["kneel"] + 2] = float(off[[0, 2]] @ -right_of(heading))
            action[self.at["kneel"] + 3] = off[1]
            action[self.at["kneel"] if self.kneel_at is not None else self.at["stand"]] = 1.0
        look = held if held is not None else self.focus
        if look is not None and len(action) > self.at["look"]:
            heading = self._heading()
            off = np.asarray(look) - np.array(self.room["robot_at"])
            action[self.at["look"]] = 1.0
            action[self.at["look"] + 1] = float(off[[0, 2]] @ ahead_of(heading))
            action[self.at["look"] + 2] = float(off[[0, 2]] @ -right_of(heading))
            action[self.at["look"] + 3] = off[1]
        return action

    def walk(self, ahead: float, turn: float) -> Array:
        """Arms as walking wants them, unless it carries something; then they hang."""
        action = self.rest(ahead, turn)
        if self.carrying is None:
            action[self.at["arms"]] = -1.0
        return action


def right_of(angle: float) -> Array:
    return np.array([math.cos(angle), -math.sin(angle)])


def _inside(f: dict, p: Array, margin: float = 0.0) -> bool:
    yaw = f["yaw"]
    s, c = math.sin(yaw), math.cos(yaw)
    d = p - np.array(f["at"])
    lx, lz = c * d[0] - s * d[1], s * d[0] + c * d[1]
    return abs(lx) <= f["size"][0] / 2 + margin and abs(lz) <= f["size"][2] / 2 + margin


def _faces(f: dict, point: Array) -> list[tuple[int, Array, Array]]:
    """Each side of a piece: its rank (the front first), its outward normal and the point of its
    edge nearest `point`, on the floor plan."""
    yaw = f["yaw"]
    s, c = math.sin(yaw), math.cos(yaw)
    ax = np.array([c, -s])
    az = np.array([s, c])
    at = np.array(f["at"])
    half = np.array(f["size"])[[0, 2]] / 2
    d = point - at
    lx, lz = float(d @ ax), float(d @ az)
    out = []
    for rank, (axis, sign, h, other, ol) in enumerate(
        [
            (az, 1, half[1], ax, lx),
            (ax, 1, half[0], az, lz),
            (ax, -1, half[0], az, lz),
            (az, -1, half[1], ax, lx),
        ]
    ):
        normal = axis * sign
        oh = half[0] if other is ax else half[1]
        edge = at + normal * h + other * float(np.clip(ol, -oh + 0.05, oh - 0.05))
        out.append((rank, normal, edge))
    return out


def replace_ids(task: Task, ids: Sequence[str]) -> Task:
    assert task.target is not None
    return replace(task, target=replace(task.target, ids=tuple(ids)))


class _Latest:
    """What `GeneratedRoom` reads from: the operator's view in the last signals."""

    def __init__(self) -> None:
        self.view: dict | None = None

    def room(self, index: int = 0) -> dict | None:
        return self.view


@dataclass
class Outcome:
    """One room cleaned on spoken tasks."""

    seed: int
    kind: str
    score: Any
    records: list[Record]
    log: list[tuple[str, str]]
    fell: bool
    damage: float
    seconds: float
    wall_s: float
    fell_doing: str = ""
    """What it was doing when it first fell."""
    overlap: tuple[str, str, float] | None = None
    """The deepest two solid shapes were inside each other, over 5 mm, sampled each 0.5 s."""


class Cleaning(Task_):
    """The humanoid cleans a room from a recipe as an operator asks: `operator(room, seed)` makes
    the operator, the scripted one by default. A task and a policy at once, for `robots_gym.view`:
    it talks whenever the robot is free and shows the conversation in the caption."""

    observation_size = 1

    def __init__(
        self, operator: Any = None, seed: int = 0, most_s: float = 1200.0, show: bool = False
    ) -> None:
        self.make_operator = operator or (lambda room, seed: ScriptedOperator(room, seed))
        self.show = show
        self.seed = seed
        self.most_s = most_s
        self.signals: dict = {}

    def bind(self, config: SimConfig, num_envs: int) -> None:
        self.config = config
        self.action_size = config.action_size

    def reset(self, signals: dict, mask: Array) -> None:
        self.latest = _Latest()
        self.latest.view = signals["true_room"][0]["view"]
        self.room = GeneratedRoom(self.latest)
        self.rule = CleanRule(self.config)
        self.rule.bind(cast(RoomView, self.room))
        self.operator = self.make_operator(self.room, self.seed)
        self.talk = Conversation(self.operator, self.rule)
        self.lines: list[tuple[str, str]] = []
        self.seed += 1

    def observe(self, signals: dict) -> Array:
        self.signals = signals
        return np.zeros((1, 1), np.float32)

    def step(self, signals: dict, actions: Array) -> StepResult:
        self.latest.view = signals["true_room"][0]["view"]
        if self.rule.ready:
            self.room.refresh()
            for who, words in self.talk.step():
                self.lines.append((who, words))
                if self.show:
                    print(f"{who}> {words}", flush=True)
            # A person who types hasn't finished while they haven't said so.
            if self.talk.over and not getattr(self.operator, "closed", True):
                self.talk.over = False
        over = self.talk.over or float(signals["time_s"][0, 0]) > self.most_s
        return StepResult(np.zeros(1, np.float32), np.array([over]), np.zeros(1, np.bool_), {})

    def __call__(self, observation: Observation, first: bool) -> Array:
        return self.rule(self.signals)[None]

    def caption(self) -> str:
        return self.talk.caption() + (f"\nDoing: {self.rule.phase}" if self.rule.phase else "")


def clean_room(
    world: Any, seed: int, operator: Any = None, most_s: float = 1200.0, threads: int = 1
) -> Outcome:
    """Cleans the room of `seed` without a window, as `Cleaning` does in one."""
    import time

    from robots_gym._sim import VecSim

    config = world.build()
    sim = VecSim(config, [seed], threads)
    task = Cleaning(operator, seed, most_s)
    task.bind(config, 1)
    signals = sim.signals()
    task.reset(signals, np.ones(1, np.bool_))
    fell, damage, start, doing = False, 0.0, time.time(), ""
    overlap: tuple[str, str, float] | None = None
    steps = 0
    while True:
        action = task(task.observe(signals), False)
        sim.step(action)
        signals = sim.signals()
        steps += 1
        if steps % 30 == 0:
            for a, b, depth, _ in sim.overlaps(0, 0.005)[:1]:
                if overlap is None or depth > overlap[2]:
                    overlap = (a, b, depth)
        if not fell and signals["true_up"][0, 0] < 0.7:
            fell, doing = True, task.rule.phase
        if "true_damage" in signals:
            damage = max(damage, float(np.max(signals["true_damage"][0])))
        if task.step(signals, action).terminated[0]:
            break
    task.room.refresh()
    return Outcome(
        seed,
        task.room.kind,
        task.operator.score(),
        task.rule.records,
        task.lines,
        fell,
        damage,
        float(signals["time_s"][0, 0]),
        time.time() - start,
        doing,
        overlap,
    )
