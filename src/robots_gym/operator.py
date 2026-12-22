"""A person who tells a robot how to clean a room: scripted, for practice and exams.

`ScriptedOperator` sees the room as someone standing in it does, decides what to ask and in what
order, says it in many ways, answers the robot's questions and judges the result. `StubRobot`
does every task at once in a `Room`, until the robot has skills. `converse` lets them talk.
"""

import random
import re
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Protocol

from robots_gym.language import Dialogue, Reply, Said
from robots_gym.language.words import _ing
from robots_gym.tasks import (
    HAND,
    MOVE,
    NEAR_M,
    Dirt,
    Item,
    Kind,
    Question,
    Relation,
    Room,
    RoomView,
    Target,
    Task,
    TaskSampler,
    at_place,
    candidates,
    describe,
    dirt_at,
    distance,
    in_place,
    is_dirty,
    phrase,
)
from robots_gym.vocabulary import WORDS, Vocabulary, plural


class Robot(Protocol):
    def hear(self, sentence: str) -> Reply:
        """Answers at once: on it, a question, or okay."""
        ...

    def work(self) -> Reply | None:
        """Reports when a task is done or failed; None when it has nothing to do."""
        ...


class Operator(Protocol):
    def respond(self, reply: Reply | None) -> str | None:
        """What to say after `reply`, or None to say nothing. `reply` is None when the robot
        has nothing to do."""
        ...


class Conversation:
    """An operator and a robot talking, one turn at a time, as `converse` does at once.

    `log` has (who, words) for everything said, `said` the operator's last words and `reply`
    the robot's last reply. A viewer can call `step` now and then and show `caption()`.
    """

    def __init__(self, operator: Operator, robot: Robot) -> None:
        self.operator = operator
        self.robot = robot
        self.log: list[tuple[str, str]] = []
        self.said = ""
        self.last_reply: Reply | None = None
        self._reply: Reply | None = None
        self.over = False

    def step(self) -> list[tuple[str, str]]:
        """One turn: the operator speaks, or else the robot works on. Returns what was said."""
        if self.over:
            return []
        said = self.operator.respond(self._reply)
        if said is not None:
            self.said = said
            self._reply = self.robot.hear(said)
            new = [("operator", said), ("robot", self._reply.words)]
        elif self._reply is None:
            self.over = True
            return []
        else:
            self._reply = self.robot.work()
            new = [("robot", self._reply.words)] if self._reply else []
        self.last_reply = self._reply or self.last_reply
        self.log += new
        return new

    def caption(self) -> str:
        doing = getattr(self.robot, "doing", None)
        task = doing.words() if doing else "-"
        reply = self.last_reply.words if self.last_reply else "-"
        return f"Operator: {self.said or '-'}\nTask: {task}\nRobot: {reply}"


def converse(operator: Operator, robot: Robot, turns: int = 400) -> list[tuple[str, str]]:
    """Lets them talk until both are quiet: (who, words) for everything said."""
    talk = Conversation(operator, robot)
    for _ in range(turns):
        talk.step()
        if talk.over:
            break
    return talk.log


@dataclass(frozen=True)
class Score:
    tidy: float
    """Share of things with a place that are in it."""
    dirt: float
    """Share of the dirt at the start that is gone."""
    doors: float
    """Share of doors, windows and drawers that are open or closed as the operator wants."""

    @property
    def total(self) -> float:
        return (self.tidy + self.dirt + self.doors) / 3


def judge(room: RoomView, dirt_before: float, wanted_open: dict[str, bool]) -> Score:
    items = room.items()
    by_id = {i.id: i for i in items}
    homed = [i for i in items if i.belongs is not None]
    tidy = sum(in_place(i, by_id) for i in homed) / len(homed) if homed else 1.0
    left = sum(d.amount for d in room.dirt())
    dirt = 1.0 - left / dirt_before if dirt_before > 0 else 1.0
    doors = [by_id[i].open == want for i, want in wanted_open.items() if i in by_id]
    return Score(tidy, max(0.0, dirt), sum(doors) / len(doors) if doors else 1.0)


# What a stub robot or a generated room can hold: class, colours and where it belongs.
THINGS = (
    ("cup", ("red", "blue", "white", "green", "yellow"), "sink"),
    ("bowl", ("white", "blue", "red"), "sink"),
    ("plate", ("white", "blue"), "sink"),
    ("glass", (None,), "sink"),
    ("spoon", (None,), "sink"),
    ("book", ("red", "blue", "green", "black"), "shelf"),
    ("magazine", (None,), "shelf"),
    ("teddy bear", ("brown", "white", "pink"), "toy box"),
    ("sports ball", ("red", "blue", "yellow", "orange"), "toy box"),
    ("toy car", ("red", "blue", "yellow"), "toy box"),
    ("block", ("red", "blue", "green", "yellow"), "toy box"),
    ("doll", (None,), "toy box"),
    ("sock", ("white", "black", "grey"), "laundry basket"),
    ("shirt", ("white", "blue", "red"), "laundry basket"),
    ("towel", ("white", "blue"), "laundry basket"),
    ("sweater", ("grey", "green"), "wardrobe"),
    ("jacket", ("black", "blue"), "coat rack"),
    ("shoe", ("black", "white"), "shoe rack"),
    ("remote", ("black",), "coffee table"),
    ("cushion", ("red", "blue", "grey"), "couch"),
    ("blanket", ("grey",), "couch"),
    ("banana", (None,), "bin"),
    ("wrapper", (None,), "bin"),
    ("paper", (None,), "bin"),
    ("drink can", ("red", "silver"), "bin"),
    ("laptop", ("grey", "black"), "desk"),
    ("pen", (None,), "desk"),
    ("bottle", ("green", "blue"), "counter"),
)
SURFACES = (
    "dining table",
    "coffee table",
    "side table",
    "desk",
    "counter",
    "nightstand",
    "dresser",
    "shelf",
)
KITCHEN = {"sink", "counter", "fridge", "dishwasher", "dining table", "bin"}
EXTRA = ("dining table", "side table", "bed", "nightstand", "dresser", "cupboard", "fridge", "rug")
WITH_DRAWERS = {"desk", "dresser", "nightstand"}
DOORS = {"wardrobe", "cupboard", "fridge", "dishwasher"}


def random_room(seed: int, size_m: tuple[float, float] = (6.0, 5.0)) -> Room:
    """A plausible room as lists, for tests and the stub robot: furniture along the walls, things
    in and out of place, dirt, and doors and drawers open or shut."""
    rng = random.Random(seed)
    width, depth = size_m
    room = Room({})
    if rng.random() < 0.5:
        room.areas = {
            "living room": (0, 0, width * 0.55, depth),
            "kitchen": (width * 0.55, 0, width, depth),
        }
    kinds = [rng.choice(THINGS) for _ in range(rng.randint(4, 11))]
    if rng.random() < 0.7:
        kinds += [rng.choice(kinds)]
    needed = list(dict.fromkeys(k[2] for k in kinds))
    furniture = needed + [c for c in rng.sample(EXTRA, rng.randint(1, 4)) if c not in needed]
    if not any(c in SURFACES for c in furniture):
        furniture.append("coffee table")
    placed: list[tuple[float, float]] = []

    def free_spot(cls: str | None = None) -> tuple[float, float]:
        at = (width / 2, depth / 2)
        for _ in range(200):
            at = (round(rng.uniform(0.4, width - 0.4), 2), round(rng.uniform(0.4, depth - 0.8), 2))
            if room.areas and cls is not None:
                area = room.area_of(at)
                if (cls in KITCHEN) != (area == "kitchen"):
                    continue
            if all(distance(at, p) > 1.0 for p in placed):
                return at
        return at

    def add(item: Item) -> Item:
        item = replace(item, area=room.area_of(item.at))
        room.things[item.id] = item
        return item

    pieces: list[Item] = []
    for n, cls in enumerate(furniture):
        at = free_spot(cls)
        placed.append(at)
        opening = rng.random() < 0.3 if cls in DOORS else None
        piece = add(Item(f"{cls.replace(' ', '_')}{n}", cls, at, open=opening))
        pieces.append(piece)
        if cls in WITH_DRAWERS:
            add(Item(f"drawer{n}", "drawer", at, on=piece.id, open=rng.random() < 0.4))
    add(Item("door", "door", (rng.uniform(1, width - 1), depth), open=rng.random() < 0.5))
    if rng.random() < 0.5:
        add(Item("window", "window", (0.0, rng.uniform(1, depth - 1)), open=rng.random() < 0.4))
    surfaces = [p for p in pieces if p.cls in SURFACES or p.cls in ("couch", "bed")]
    for n, (cls, colours, belongs) in enumerate(kinds):
        home = next(p for p in pieces if p.cls == belongs)
        colour = rng.choice(colours)
        roll = rng.random()
        if roll < 0.3:
            on, at = home.id, home.at
        elif roll < 0.65 or not surfaces:
            on, at = None, free_spot()
        else:
            piece = rng.choice([p for p in surfaces if p.cls != belongs] or surfaces)
            on, at = piece.id, piece.at
        add(Item(f"{cls.replace(' ', '_')}{n}", cls, at, colour, on, belongs))
    for n in range(rng.randint(0, 3)):
        at = free_spot()
        room.stains[f"floor_dirt{n}"] = Dirt(
            f"floor_dirt{n}",
            at,
            rng.uniform(0.2, 0.5),
            rng.uniform(0.3, 1.0),
            area=room.area_of(at),
        )
    wipeable = [p for p in pieces if p.cls in SURFACES]
    for n, piece in enumerate(rng.sample(wipeable, min(len(wipeable), rng.randint(0, 2)))):
        room.stains[f"surface_dirt{n}"] = Dirt(
            f"surface_dirt{n}", piece.at, 0.2, rng.uniform(0.3, 1.0), on=piece.id
        )
    room.robot = free_spot()
    return room


FIND = (Kind.PICK_UP, Kind.PUT, Kind.PUT_AWAY, Kind.WIPE, Kind.OPEN, Kind.CLOSE)


class StubRobot:
    """Understands with a `Dialogue` and does each task at once in `room`, as if it had every
    skill. `person_at` is where "come here" goes."""

    def __init__(
        self, room: Room, person_at: tuple[float, float] = (0.0, 0.0), words: Vocabulary = WORDS
    ) -> None:
        self.room = room
        self.person_at = person_at
        self.words = words
        self.dialogue = Dialogue(room, words)
        self.queue: list[Task] = []
        self.heard = None
        self.doing: Task | None = None

    def hear(self, sentence: str) -> Reply:
        heard = self.dialogue.hear(sentence)
        self.heard = heard
        if heard.drop_all or any(t.kind is Kind.STOP for t in heard.tasks):
            self.queue.clear()
        at = None
        for task in heard.drop:
            if task in self.queue:
                at = self.queue.index(task) if at is None else min(at, self.queue.index(task))
                self.queue.remove(task)
        tasks = [t for t in heard.tasks if t.kind is not Kind.STOP]
        missing = [t for t in tasks if t.target and not t.target.ids and t.kind in FIND]
        tasks = [t for t in tasks if t not in missing]
        at = len(self.queue) if at is None else at
        self.queue[at:at] = tasks
        if heard.question:
            return Reply(Said.QUESTION, question=heard.question)
        if missing and not tasks:
            target = missing[0].target
            assert target is not None
            return Reply(Said.CANT_FIND, tuple(missing), phrase(replace(target, every=False)))
        if tasks:
            return Reply(Said.ON_IT, tuple(tasks))
        if len(heard.tasks) > len(tasks):
            return Reply(Said.OK, what="Stopping.")
        return Reply(Said.OK)

    def work(self) -> Reply | None:
        if not self.queue:
            return None
        self.doing = self.queue.pop(0)
        return self.do(self.doing)

    def do(self, task: Task) -> Reply:
        room, words = self.room, self.words
        target = task.target
        ids = list(target.ids) if target else []
        if target is not None and not ids and task.kind not in (Kind.TIDY, Kind.VACUUM):
            ids = [i.id for i in candidates(target, room, task.kind, words=words)]
            if not target.every:
                ids = ids[:1]
        what = phrase(target, words) if target else ""
        match task.kind:
            case Kind.COME_HERE:
                room.robot = self.person_at
            case Kind.PICK_UP | Kind.PUT | Kind.PUT_AWAY:
                if not ids:
                    return Reply(Said.CANT_FIND, (task,), what)
                for i in ids:
                    item = room.things[i]
                    if item.cls not in words.things:
                        return Reply(Said.TOO_HEAVY, (task,), what)
                    if task.kind is Kind.PICK_UP:
                        room.things[i] = replace(item, on="robot", at=room.robot)
                        continue
                    if task.kind is Kind.PUT:
                        assert task.destination is not None
                        failed = self.place(item, task.destination)
                    else:
                        if item.belongs is None:
                            return Reply(Said.NEED_HELP, (task,), f"where does {what} go?")
                        failed = self.place(item, Relation("in", item.belongs))
                    if failed:
                        return Reply(Said.CANT_FIND, (task,), failed)
            case Kind.TIDY:
                by_id = room.things
                for item in list(by_id.values()):
                    inside = task.area is None or at_place(item, task.area, room.items(), words)
                    if item.belongs is not None and not in_place(item, by_id) and inside:
                        self.place(item, Relation("in", item.belongs))
            case Kind.WIPE:
                if not ids:
                    return Reply(Said.CANT_FIND, (task,), what)
                for d in room.dirt():
                    if d.on in ids:
                        del room.stains[d.id]
            case Kind.VACUUM:
                area = task.area
                items = room.items()
                place = area.place if area else "floor"
                named = place != "floor" and not words.is_area(place)
                if named and not any(words.covers(place, i.cls) for i in items):
                    return Reply(Said.CANT_FIND, (task,), f"the {words.name(place)}")
                for d in room.dirt():
                    if dirt_at(d, area, items, words):
                        del room.stains[d.id]
            case Kind.OPEN | Kind.CLOSE:
                if not ids:
                    return Reply(Said.CANT_FIND, (task,), what)
                for i in ids:
                    item = room.things[i]
                    if item.open is None:
                        return Reply(Said.NEED_HELP, (task,), f"I can't {task.kind} {what}")
                    room.things[i] = replace(item, open=task.kind is Kind.OPEN)
        return Reply(Said.DONE, (task,))

    def place(self, item: Item, where: Relation) -> str | None:
        """Puts `item` there, or says what it can't find."""
        room, words = self.room, self.words
        if where.place == "floor":
            room.things[item.id] = replace(
                item, on=None, at=room.robot, area=room.area_of(room.robot)
            )
            return None
        if words.is_area(where.place):
            box = room.areas.get(where.place)
            if box is None:
                return f"the {where.place}"
            at = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
            room.things[item.id] = replace(item, on=None, at=at, area=where.place)
            return None
        pieces = [i for i in room.items() if words.covers(where.place, i.cls) and i.id != item.id]
        if not pieces:
            return f"the {words.name(where.place)}"
        piece = min(pieces, key=lambda p: distance(p.at, item.at))
        room.things[item.id] = replace(item, on=piece.id, at=piece.at, area=piece.area)
        return None


@dataclass
class Goal:
    kind: str
    """`put` (where it belongs), `open`, `close`, `wipe` or `vacuum`."""
    ids: tuple[str, ...]


@dataclass
class Part:
    """One instruction of an utterance: its words and what it should achieve."""

    text: str
    goals: list[Goal]
    verb_first: bool = True
    plural: bool = False


VERB_FIRST_PREFIXES = (
    "{v}.",
    "{v}.",
    "{v}.",
    "Please {v}.",
    "{v}, please.",
    "{v} please.",
    "Hey, {v}.",
    "Okay, {v}.",
    "Right, {v}.",
    "Alright, {v}.",
    "Now {v}.",
    "Go ahead and {v}.",
    "I'd like you to {v}.",
    "I need you to {v}.",
    "Let's {v}.",
    "Robot, {v}.",
    "Um, {v}.",
    "Okay so, {v}.",
    "Next, {v}.",
    "{v} for me.",
    "{v}, thanks.",
    "{v}, thank you.",
    "{v} when you get a chance.",
    "{v} if you can.",
    "Kindly {v}.",
    "{v} now.",
    "Time to {v}.",
    "{v}!",
    "Can you {v}?",
    "Could you {v}?",
    "Could you please {v}?",
    "Would you {v}, please?",
    "Will you {v}?",
    "Would you be able to {v}?",
    "Do you think you could {v}?",
    "Can you {v} for me?",
    "Would you mind {ving}?",
    "Mind {ving}?",
)
OTHER_PREFIXES = ("{v}.", "{v}.", "Hey, {v}.", "Okay, {v}.", "Um, {v}.", "So, {v}.", "Right, {v}.")
JOINS = (
    ", then ",
    " and then ",
    ", and ",
    ". Then ",
    ". After that, ",
    " and after that ",
    ", and also ",
    ". Also, ",
    " and ",
    "; then ",
)
THANKS = ("Thanks!", "Great, thanks.", "Perfect.", "Good job.", "Nice one.", "Lovely, thank you.")
ENDINGS = (
    "That's all, thanks!",
    "That's it for now, thank you.",
    "All done, thanks.",
    "Great, that's everything.",
)
ACKS = ("Okay.", "No worries.", "Fine.", "Okay, thanks anyway.", "No problem.")


class ScriptedOperator:
    """A person in the room who asks a robot to clean it up.

    `room` is what the person sees: true places of things, dirt, and what is open. It decides what
    it wants open or closed, then asks for the biggest visible mess first: things out of place,
    then doors and drawers, then wiping and last vacuuming. Seeded, so an exam repeats.
    `vague`, `several` and `changes` are the chances of leaving out what tells things apart, of
    asking for several things at once, and of a correction or change of mind.
    """

    def __init__(
        self,
        room: RoomView,
        seed: int = 0,
        words: Vocabulary = WORDS,
        vague: float = 0.12,
        several: float = 0.35,
        changes: float = 0.12,
        most_sentences: int = 40,
        sampler: TaskSampler | None = None,
    ) -> None:
        self.room = room
        self.rng = random.Random(seed)
        self.words = words
        self.vague, self.several, self.changes = vague, several, changes
        self.most_sentences = most_sentences
        self.wanted_open: dict[str, bool] = {}
        for item in room.items():
            if item.open is None:
                continue
            if item.cls in ("door", "window"):
                flip = self.rng.random() < 0.3
                self.wanted_open[item.id] = item.open != flip
            else:
                self.wanted_open[item.id] = False
        self.dirt_before = sum(d.amount for d in room.dirt())
        self.said: list[str] = []
        self.intent: list[Goal] | None = None
        self.correction: tuple[str, list[Goal] | None] | None = None
        self.expect_question = False
        self.given_up: set[str] = set()
        self.postponed: set[str] = set()
        self.changed = 0
        self.finished = False
        self.misunderstood: list[str] = []
        self.unexpected: list[tuple[str, str]] = []
        self._answer_where: Relation | None = None
        self.chain = sampler.sample(self.rng) if sampler else None
        self._told = 0
        self.done: list[bool] = []
        """Of each task of the chain, whether it was done when the robot fell quiet."""

    def score(self) -> Score:
        return judge(self.room, self.dirt_before, self.wanted_open)

    def respond(self, reply: Reply | None) -> str | None:
        if reply is None and self.chain is not None:
            return self._next_of_chain()
        if reply is None:
            self._check()
            return self._next()
        match reply.kind:
            case Said.QUESTION:
                if not self.expect_question:
                    self.unexpected.append((self.said[-1] if self.said else "", reply.words))
                self.expect_question = False
                return self._say(self._answer(reply.question))
            case Said.ON_IT:
                if self.correction is not None:
                    text, intent = self.correction
                    self.correction = None
                    self.intent = intent
                    return self._say(text)
                return None
            case Said.DONE:
                return self._say(self.rng.choice(THANKS)) if self.rng.random() < 0.08 else None
            case Said.CANT_FIND | Said.CANT_REACH | Said.TOO_HEAVY | Said.NEED_HELP:
                for task in reply.tasks:
                    if task.target:
                        self.given_up.update(task.target.ids)
                    if task.kind is Kind.VACUUM:
                        self.given_up.update(d.id for d in self.room.dirt())
                return self._say(self.rng.choice(ACKS)) if self.rng.random() < 0.3 else None
        return None

    def _next_of_chain(self) -> str | None:
        assert self.chain is not None
        if self._told:
            self.done.append(achieved(self.chain[self._told - 1], self.room))
            if not self.done[-1]:
                self.misunderstood.append(self.said[-1])
        if self._told == len(self.chain):
            self.finished = True
            return None
        self._told += 1
        return self._say(self.chain[self._told - 1].words(self.words))

    def _say(self, text: str) -> str:
        self.said.append(text)
        return text

    def _check(self) -> None:
        if self.intent is None:
            return
        for goal in self.intent:
            if not self._achieved(goal) and not set(goal.ids) & self.given_up:
                self.misunderstood.append(self.said[-1] if self.said else "")
                self.given_up.update(goal.ids)
                break
        self.intent = None

    def _achieved(self, goal: Goal) -> bool:
        items = {i.id: i for i in self.room.items()}
        if goal.kind == "put":
            return all(i in items and in_place(items[i], items) for i in goal.ids)
        if goal.kind in ("open", "close"):
            return all(items[i].open == (goal.kind == "open") for i in goal.ids)
        if goal.kind == "wipe":
            return not any(is_dirty(items[i], self.room) for i in goal.ids)
        dirt = {d.id: d for d in self.room.dirt()}
        return all(i not in dirt or dirt[i].amount < 0.05 for i in goal.ids)

    def goals(self) -> list[Goal]:
        """What is still to do, in the order a person would ask for it."""
        items = self.room.items()
        by_id = {i.id: i for i in items}
        out = [
            i for i in items if i.belongs and not in_place(i, by_id) and i.id not in self.given_up
        ]
        out.sort(key=lambda i: (i.on is not None, i.id in self.postponed))
        puts = [Goal("put", (i.id,)) for i in out]
        doors = [
            Goal("open" if want else "close", (i,))
            for i, want in self.wanted_open.items()
            if by_id[i].open != want and i not in self.given_up
        ]
        wipes = [
            Goal("wipe", (i.id,))
            for i in items
            if is_dirty(i, self.room) and i.id not in self.given_up
        ]
        vacuums = [
            Goal("vacuum", (d.id,))
            for d in self.room.dirt()
            if d.on is None and d.amount >= 0.05 and d.id not in self.given_up
        ]
        if self.rng.random() < 0.25:
            return doors + puts + wipes + vacuums
        return puts + doors + wipes + vacuums

    def _next(self) -> str | None:
        if self.finished:
            return None
        self.correction = None
        self.expect_question = False
        goals = self.goals()
        if not goals or len(self.said) >= self.most_sentences:
            self.finished = True
            return self._say(self.rng.choice(ENDINGS)) if self.rng.random() < 0.5 else None
        first = self._part(goals)
        if first is None:
            self.given_up.update(goals[0].ids)
            return self._next()
        parts = [first]
        used = {i for g in first.goals for i in g.ids}
        kinds = {g.kind for g in first.goals}
        while self.correction is None and self.rng.random() < self.several and len(parts) < 3:
            rest = [g for g in goals if not set(g.ids) & used and g.kind not in kinds]
            part = self._part(rest, plain=True) if rest else None
            if part is None:
                break
            parts.append(part)
            used |= {i for g in part.goals for i in g.ids}
            kinds |= {g.kind for g in part.goals}
        self.intent = [g for p in parts for g in p.goals]
        if self.correction is None:
            self._maybe_change(parts)
        return self._say(self._join(parts))

    def _join(self, parts: list[Part]) -> str:
        rng = self.rng
        text = parts[0].text
        for part in parts[1:]:
            join = rng.choice(JOINS)
            if not part.verb_first and not join.startswith(". "):
                join = ". "
            if text.endswith("?"):
                join = " " + (
                    join[2:] if join.startswith(". ") else rng.choice(("Then ", "Also, "))
                )
            text += join + part.text
        text = text[:1].lower() + text[1:]
        prefixes = VERB_FIRST_PREFIXES if parts[0].verb_first else OTHER_PREFIXES
        if "?" in text or ". " in text:
            prefixes = tuple(f for f in prefixes if not f.endswith("?") and "{ving}" not in f)
        if text.endswith("?"):
            prefixes = ("{v}", "Hey, {v}", "Okay, {v}", "Um, {v}", "So, {v}")
        form = rng.choice(prefixes)
        if "{ving}" in form:
            head, _, tail = text.partition(" ")
            text = form.format(ving=f"{_ing(head)} {tail}".strip())
        else:
            text = form.format(v=text)
        for end in "?!":
            text = text.replace(end + ".", end)
        return " ".join(s[:1].upper() + s[1:] for s in re.split(r"(?<=[.?!]) ", text))

    def _maybe_change(self, parts: list[Part]) -> None:
        self.correction = None
        if self.changed >= 2 or self.rng.random() >= self.changes:
            return
        self.changed += 1
        kind = self.rng.choice(("cancel", "stop", "dont") if len(parts) > 1 else ("cancel",))
        if kind == "cancel":
            text = self.rng.choice(
                (
                    "Never mind.",
                    "Actually, forget it.",
                    "Cancel that.",
                    "Scratch that.",
                    "Oh, never mind, leave it.",
                    "Hmm, don't bother.",
                    "No, forget that, please.",
                )
            )
            for g in self.intent or ():
                self.postponed.update(g.ids)
            self.correction = (text, [])
        elif kind == "stop":
            text = self.rng.choice(("Stop!", "Wait, stop.", "Hold on.", "Stop, stop.", "Freeze!"))
            self.correction = (text, [])
        else:
            vacuums = [p for p in parts if p.goals[0].kind == "vacuum"]
            if not vacuums:
                self.changed -= 1
                return
            text = self.rng.choice(
                (
                    "Actually, don't vacuum.",
                    "Don't vacuum yet.",
                    "On second thought, don't vacuum.",
                    "Wait, don't do the vacuuming.",
                )
            )
            keep = [g for p in parts if p not in vacuums for g in p.goals]
            self.correction = (text, keep)

    def _name(self, cls: str, many: bool = False) -> str:
        if cls in self.words.groups:
            singular, plural_words, _ = self.words.groups[cls]
            return self.rng.choice((plural_words if many else singular) or (cls,))
        table = self.words.things if cls in self.words.things else self.words.furniture
        synonyms = [w for w in table.get(cls, (cls,)) if " of " not in w or many]
        word = self.rng.choice(synonyms or [cls])
        return plural(word) if many else word

    def _np(self, target: Target, article: str = "the") -> str:
        """Says `target` with synonyms, such as "the red mug on the table"."""
        noun = target.noun or "thing"
        many = target.every
        name = self._name(noun, many)
        colour = f"{target.colour} " if target.colour else ""
        where = f" {self._where(target.where)}" if target.where else ""
        if article == "a":
            article = "some" if many else ("an" if (colour or name)[0] in "aeiou" else "a")
        if many and self.rng.random() < 0.4 and article == "the":
            return f"all the {colour}{name}{where}"
        return f"{article} {colour}{name}{where}"

    def _where(self, relation: Relation | None) -> str:
        if relation is None:
            return ""
        if relation.place == "floor":
            return self.rng.choice(("on the floor", "on the floor", "on the ground"))
        if self.words.is_area(relation.place):
            return f"in the {self.rng.choice(self.words.areas[relation.place])}"
        prep = relation.prep
        if prep == "by":
            prep = self.rng.choice(("by", "near", "next to", "beside"))
        elif prep == "under":
            prep = self.rng.choice(("under", "underneath"))
        return f"{prep} the {self._place(relation.place)}"

    def _place(self, cls: str) -> str:
        if cls in self.words.kinds_of:
            return cls
        return self._name(cls)

    def _dest(self, cls: str) -> tuple[str, str]:
        """(in the sink, to the sink) for a class of furniture."""
        place = self._place(cls)
        prep = self.words.prep_for(cls)
        towards = (
            self.rng.choice(("into", "to")) if prep == "in" else self.rng.choice(("onto", "to"))
        )
        return f"{prep} the {place}", f"{towards} the {place}"

    def _part(self, goals: list[Goal], plain: bool = False) -> Part | None:
        goal = goals[0]
        if goal.kind == "put":
            return self._tidy(goals, plain)
        if goal.kind in ("open", "close"):
            return self._door(goals)
        if goal.kind == "wipe":
            return self._wipe(goal)
        return self._vacuum([g for g in goals if g.kind == "vacuum"])

    def _tidy(self, goals: list[Goal], plain: bool) -> Part | None:
        room, rng = self.room, self.rng
        items = {i.id: i for i in room.items()}
        puts = [g for g in goals if g.kind == "put"]
        first = items[puts[0].ids[0]]
        if not plain and len(puts) >= 4 and rng.random() < 0.12:
            text = rng.choice(
                (
                    "tidy up the room",
                    "tidy up",
                    "tidy the room",
                    "clean up this mess",
                    "clean up in here",
                    "tidy up a bit",
                    "put everything away",
                    "put everything back where it belongs",
                    "straighten up the room",
                    "declutter the room",
                    "sort out this room",
                    "clear up the mess",
                    "pick up all the stuff and put it away",
                )
            )
            return Part(text, puts)
        group = self._group(first, puts)
        if group is not None and rng.random() < 0.6:
            noun, members = group
            target = Target(noun=noun, every=True)
            homes = {items[i].belongs for i in members}
            dest = homes.pop() if len(homes) == 1 else None
            return self._put(target, dest, [Goal("put", (i,)) for i in members], many=True)
        if (self.correction is None and not plain) and rng.random() < self.changes:
            changed = self._wrong(first, puts[0])
            if changed is not None:
                return changed
        target = describe(first, room, Kind.PUT_AWAY, self.words)
        if target is None:
            alike = Target(noun=first.cls, colour=first.colour, every=True)
            found = candidates(alike, room, Kind.PUT_AWAY, words=self.words)
            return self._put(alike, first.belongs, [Goal("put", (i.id,)) for i in found], many=True)
        plainly = Target(noun=first.cls)
        if rng.random() < self.vague and not plain:
            found = candidates(plainly, room, Kind.PUT_AWAY, words=self.words)
            if len(found) > 1:
                self.expect_question = True
                return self._put(plainly, first.belongs, [puts[0]])
            if rng.random() < 0.5 and target.where is None:
                self.expect_question = True
                self._answer_where = Relation(
                    self.words.prep_for(first.belongs or ""), first.belongs or ""
                )
                text = rng.choice(("move {np}", "pick up {np} and move it", "can you shift {np}"))
                np = self._np(target)
                return Part(text.format(np=np), [puts[0]], verb_first=not text.startswith("can"))
        return self._put(target, first.belongs, [puts[0]])

    def _group(self, first: Item, puts: list[Goal]) -> tuple[str, list[str]] | None:
        """A group or class that names exactly the things out of place like `first`."""
        out = {g.ids[0] for g in puts}
        for noun in [n for n, g in self.words.groups.items() if first.cls in g[2]] + [first.cls]:
            found = candidates(
                Target(noun=noun, every=True), self.room, Kind.PUT_AWAY, words=self.words
            )
            ids = [i.id for i in found]
            if len(ids) >= 2 and set(ids) <= out:
                return noun, ids
        return None

    def _wrong(self, item: Item, goal: Goal) -> Part | None:
        """Asks for something slightly wrong, to correct it after the robot said "on it"."""
        rng, room = self.rng, self.room
        siblings = candidates(Target(noun=item.cls), room, Kind.PUT_AWAY, words=self.words)
        if len(siblings) == 2 and rng.random() < 0.5:
            other = next(s for s in siblings if s.id != item.id)
            said = describe(other, room, Kind.PUT_AWAY, self.words)
            if said is None or item.belongs != other.belongs:
                return None
            name = self._name(item.cls)
            text = rng.choice(
                (
                    f"No, the other {name}.",
                    "No, the other one.",
                    f"Sorry, I meant the other {name}.",
                    "Not that one, the other one.",
                    f"Wait, the other {name}.",
                    "Oops, the other one, please.",
                    f"No no, the other {name}.",
                )
            )
            self.correction = (text, [goal])
            return self._put(said, item.belongs, [Goal("put", (other.id,))])
        said = describe(item, room, Kind.PUT_AWAY, self.words)
        present = {i.cls for i in room.items()}
        wrong = [
            c for c in ("shelf", "coffee table", "couch", "desk", "counter", "bed") if c in present
        ]
        wrong = [c for c in wrong if c != item.belongs]
        if said is None or not wrong or item.belongs is None:
            return None
        bad = rng.choice(wrong)
        right, _ = self._dest(item.belongs)
        place = self._place(item.belongs)
        text = rng.choice(
            (
                f"Actually, put it {right}.",
                f"No, {right}.",
                f"Sorry, I meant the {place}.",
                f"Wait, not the {self._place(bad)}, the {place}.",
                f"Actually, {right} instead.",
                f"No, put it {right} instead.",
                f"Oops, {right}, please.",
            )
        )
        self.correction = (text, [goal])
        dest, _ = self._dest(bad)
        return Part(f"put {self._np(said)} {dest}", [])

    def _put(self, target: Target, dest: str | None, goals: list[Goal], many: bool = False) -> Part:
        rng = self.rng
        np = self._np(target)
        it, its, they = ("them", "their", "they") if many else ("it", "its", "it")
        belong = "belong" if many else "belongs"
        goes, is_ = ("go", "are") if many else ("goes", "is")
        if dest is None:
            options = [
                "put {np} away",
                "put away {np}",
                "put {np} back",
                "put {np} back where {they} {belong}",
                "put {np} where {they} {belong}",
                "tidy {np} away",
                "tidy away {np}",
                "tidy up {np}",
                "clean up {np}",
                "pack away {np}",
                "pick up {np} and put {it} away",
                "grab {np} and put {it} back",
                "put {np} back in {its} place",
                "return {np} to {its} place",
                "sort out {np}",
                "clear {np} away",
            ]
            other = [
                "{Np} {is_} out of place, could you put {it} back?",
                "There {is_} {a_np}, can you put {it} away?",
                "{Np} {is_} lying around. Put {it} away",
            ]
        else:
            options = [
                "put {np} {dest}",
                "place {np} {dest}",
                "pop {np} {dest}",
                "stick {np} {dest}",
                "move {np} {to}",
                "take {np} {to}",
                "get {np} {to}",
                "carry {np} {to}",
                "bring {np} over {to}",
                "pick up {np} and put {it} {dest}",
                "grab {np} and put {it} {dest}",
                "pick {np} up and put {it} {dest}",
                "put {np} back {dest}",
                "put {np} away",
                "put {np} back where {they} {belong}",
                "tidy away {np}",
                "pick up {np} and put {it} back {dest}",
            ]
            other = [
                "{Np} {goes} {dest}",
                "{Np} {belong} {dest}",
                "There {is_} {a_np}. Put {it} {dest}",
                "There {is_} {a_np}, could you put {it} {dest}?",
                "{Np} should go {dest}",
                "{Np} need{s} to go {dest}",
                "See {np}? Put {it} {dest}",
            ]
            if dest == "bin":
                options += [
                    "throw {np} away",
                    "throw {np} in the bin",
                    "bin {np}",
                    "get rid of {np}",
                    "chuck {np} out",
                ]
            if dest == "coat rack":
                options += ["hang {np} {dest}", "hang up {np}"]
        a_np = None
        if target.where is not None or many:
            a_np = self._np(target, "a")
        if a_np is None:
            other = [o for o in other if "{a_np}" not in o]
        verb_first = rng.random() < 0.75
        text = rng.choice(options if verb_first else other)
        dest_words, to = self._dest(dest) if dest else ("", "")
        filled = text.format(
            np=np,
            Np=np[:1].upper() + np[1:],
            a_np=a_np,
            dest=dest_words,
            to=to,
            it=it,
            its=its,
            they=they,
            belong=belong,
            goes=goes,
            is_=is_,
            s="" if many else "s",
        )
        return Part(filled, goals, verb_first=verb_first)

    def _door(self, goals: list[Goal]) -> Part | None:
        rng, room = self.rng, self.room
        goal = goals[0]
        items = {i.id: i for i in room.items()}
        item = items[goal.ids[0]]
        kind = Kind.OPEN if goal.kind == "open" else Kind.CLOSE
        same = [g for g in goals if g.kind == goal.kind and items[g.ids[0]].cls == item.cls]
        found = candidates(Target(noun=item.cls, every=True), room, kind, words=self.words)
        if (
            len(same) >= 2
            and {i.id for i in found} == {g.ids[0] for g in same}
            and rng.random() < 0.6
        ):
            np = self._np(Target(noun=item.cls, every=True))
            verb = "close" if kind is Kind.CLOSE else "open"
            return Part(f"{rng.choice((verb, 'shut') if verb == 'close' else (verb,))} {np}", same)
        target = describe(item, room, kind, self.words)
        if target is None:
            return None
        np = self._np(target)
        Np = np[:1].upper() + np[1:]
        if kind is Kind.CLOSE:
            options = ["close {np}", "shut {np}", "close {np}, please", "push {np} shut"]
            if item.cls == "drawer":
                options += ["push {np} in", "push in {np}"]
            other = [
                "{Np} is open, close it",
                "{Np} is still open. Could you shut it?",
                "{Np} is open. Shut it",
            ]
        else:
            options = ["open {np}", "open up {np}", "open {np} for me"]
            other = ["{Np} should be open, could you open it?", "{Np} is closed. Open it"]
            if item.cls == "window":
                options += ["let some air in and open {np}"]
        verb_first = rng.random() < 0.8
        text = rng.choice(options if verb_first else other)
        return Part(text.format(np=np, Np=Np), [goal], verb_first=verb_first)

    def _wipe(self, goal: Goal) -> Part | None:
        rng = self.rng
        item = next(i for i in self.room.items() if i.id == goal.ids[0])
        target = describe(item, self.room, Kind.WIPE, self.words)
        if target is None:
            return None
        np = self._np(target)
        Np = np[:1].upper() + np[1:]
        options = [
            "wipe {np}",
            "wipe down {np}",
            "wipe {np} down",
            "give {np} a wipe",
            "give {np} a quick wipe",
            "clean {np}",
            "wipe the crumbs off {np}",
            "wipe up the spill on {np}",
            "dust {np}",
            "clean off {np}",
            "polish {np}",
        ]
        other = [
            "{Np} is dirty, could you wipe it?",
            "{Np} is sticky. Wipe it down",
            "{Np} needs a wipe",
            "{Np} could do with a clean",
            "There are crumbs on {np}, can you wipe it?",
        ]
        verb_first = rng.random() < 0.75
        text = rng.choice(options if verb_first else other)
        return Part(text.format(np=np, Np=Np), [goal], verb_first=verb_first)

    def _vacuum(self, goals: list[Goal]) -> Part | None:
        rng, room = self.rng, self.room
        items = room.items()
        dirt = {d.id: d for d in room.dirt()}
        patch = dirt[goals[0].ids[0]]
        everything = rng.random() < 0.4 or len(goals) == 1 and rng.random() < 0.3
        area = None if everything else self._area(patch, items)
        if area is None:
            covered = goals
            where = rng.choice(("the floor", "the room", "everywhere", "the whole floor"))
            options = [
                f"vacuum {where}",
                f"hoover {where}",
                "do the vacuuming",
                "give the floor a vacuum",
                "give the floor a hoover",
                f"run the vacuum around {rng.choice(('the room', 'the place'))}",
                "sweep the floor",
            ]
            return Part(rng.choice(options), covered)
        covered = [g for g in goals if dirt_at(dirt[g.ids[0]], area, items, self.words)]
        at = self._where(area)
        options = [
            f"vacuum {at}",
            f"hoover {at}",
            f"vacuum up the crumbs {at}",
            f"run the vacuum {at}",
            f"sweep {at}",
            f"suck up the dust {at}",
            f"give the floor {at} a vacuum",
            f"hoover up the dirt {at}",
        ]
        other = [
            f"There are crumbs {at}, can you vacuum them up?",
            f"The floor {at} is dirty, could you vacuum it?",
            f"There's dust {at}. Hoover it up",
            f"The floor {at} needs vacuuming",
        ]
        if area.place in self.words.areas:
            options += [f"vacuum the {self.rng.choice(self.words.areas[area.place])}"]
        if area.place == "rug":
            options += [f"vacuum the {self._name('rug')}", f"hoover the {self._name('rug')}"]
        verb_first = rng.random() < 0.75
        return Part(rng.choice(options if verb_first else other), covered, verb_first=verb_first)

    def _area(self, patch: Dirt, items: Sequence[Item]) -> Relation | None:
        near = [
            i
            for i in items
            if i.cls in self.words.furniture
            and i.on is None
            and distance(i.at, patch.at) <= NEAR_M + patch.radius_m
        ]
        if near:
            piece = min(near, key=lambda i: distance(i.at, patch.at))
            if piece.cls == "rug":
                return Relation("on", "rug")
            return Relation(
                self.rng.choice(("by", "by", "under"))
                if piece.cls in ("dining table", "coffee table", "bed", "desk")
                else "by",
                piece.cls,
            )
        if patch.area:
            return Relation("in", patch.area)
        return None

    def _answer(self, question: Question | None) -> str:
        rng = self.rng
        intent = {i for g in self.intent or () for i in g.ids}
        if question is not None and question.slot == "which":
            for option in question.options:
                if set(option.ids) <= intent:
                    return self._option(option.target, question)
            if intent and all(set(o.ids) <= intent for o in question.options):
                return rng.choice(("Both.", "All of them.", "Both of them, please."))
        if question is not None and question.slot == "where" and self._answer_where:
            where = self._answer_where
            self._answer_where = None
            dest, _ = self._dest(where.place)
            return rng.choice(
                (
                    f"{dest}.",
                    f"Put it {dest}.",
                    f"It goes {dest}.",
                    f"{dest}, please.",
                    f"Back {dest}.",
                    "Where it belongs.",
                    "Put it away, please.",
                    f"Um, {dest}.",
                )
            ).capitalize()
        self.given_up.update(intent)
        self.intent = []
        return rng.choice(("Never mind.", "Forget it.", "Never mind, leave it."))

    def _option(self, t: Target, question: Question) -> str:
        rng = self.rng
        noun = re.split(r":| do you mean", question.text.removeprefix("Which "))[0].strip()
        colour = t.colour
        where = self._where(t.where) if t.where else ""
        forms = []
        if colour and not where:
            forms = [
                f"the {colour} one",
                colour,
                f"the {colour} {noun}",
                f"the {colour} one, please",
            ]
        elif where and not colour:
            forms = [f"the one {where}", where, f"the {noun} {where}", f"that one {where}"]
        else:
            forms = [f"the {colour} one {where}", f"the {colour} {noun} {where}"]
        answer = rng.choice(forms)
        wrap = rng.choice(
            (
                "{a}.",
                "{a}, please.",
                "Um, {a}.",
                "Oh, {a}.",
                "{a}, I think.",
                "I mean {a}.",
                "Sorry, {a}.",
            )
        )
        text = wrap.format(a=answer)
        return text[:1].upper() + text[1:]


def achieved(task: Task, room: RoomView) -> bool:
    """Whether `room` is as a resolved `task` wants it. Stopping and coming here always are."""
    items = room.items()
    by_id = {i.id: i for i in items}
    chosen = [by_id[i] for i in (task.target.ids if task.target else ()) if i in by_id]
    match task.kind:
        case Kind.PICK_UP:
            return all(i.on == "robot" for i in chosen)
        case Kind.PUT:
            assert task.destination is not None
            return all(at_place(i, task.destination, items) for i in chosen)
        case Kind.PUT_AWAY:
            return all(in_place(i, by_id) for i in chosen)
        case Kind.WIPE:
            return not any(is_dirty(i, room) for i in chosen)
        case Kind.OPEN | Kind.CLOSE:
            return all(i.open == (task.kind is Kind.OPEN) for i in chosen)
        case Kind.TIDY:
            area = task.area
            return all(
                in_place(i, by_id) or (area is not None and not at_place(i, area, items))
                for i in items
            )
        case Kind.VACUUM:
            return not any(d.amount >= 0.05 and dirt_at(d, task.area, items) for d in room.dirt())
    return True


@dataclass
class Exam:
    """The result of one room."""

    seed: int
    score: Score
    log: list[tuple[str, str]] = field(default_factory=list)
    misunderstood: list[str] = field(default_factory=list)
    unexpected: list[tuple[str, str]] = field(default_factory=list)
    chain: list[Task] = field(default_factory=list)
    """The sampled tasks, with a `TaskSampler`."""
    chain_done: int = 0


def exam(
    seed: int,
    difficulty: float | None = None,
    capabilities: frozenset[str] = frozenset({HAND, MOVE}),
    **operator,
) -> Exam:
    """A generated room, cleaned by the stub robot as the scripted operator asks. With a
    `difficulty`, the operator asks for a chain from a `TaskSampler` instead, one task at a time."""
    room = random_room(seed)
    robot = StubRobot(room)
    sampler = None if difficulty is None else TaskSampler(room, capabilities, difficulty)
    person = ScriptedOperator(room, seed, sampler=sampler, **operator)
    log = converse(person, robot)
    return Exam(
        seed,
        person.score(),
        log,
        person.misunderstood,
        person.unexpected,
        person.chain or [],
        sum(person.done),
    )
