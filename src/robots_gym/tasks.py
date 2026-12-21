"""What a person asks a robot to do in a room.

A task names classes of things and places, not objects of a particular room. `resolve` matches it
against what the robot knows of a room: anything that satisfies `RoomView`.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Protocol

from robots_gym.vocabulary import WORDS, Vocabulary

NEAR_M = 1.2
"""How far "by the door" reaches."""


class Kind(StrEnum):
    PICK_UP = "pick_up"
    PUT_AWAY = "put_away"
    """To where it belongs."""
    PUT = "put"
    """To a named place."""
    TIDY = "tidy"
    """Put away everything out of place in an area, or the whole room."""
    WIPE = "wipe"
    VACUUM = "vacuum"
    OPEN = "open"
    CLOSE = "close"
    STOP = "stop"
    COME_HERE = "come_here"


@dataclass(frozen=True)
class Relation:
    """Such as on the table: `prep` is `on`, `in`, `by` or `under`; `place` a class of furniture,
    a kind of it (`table`), an area (`kitchen`) or `floor`."""

    prep: str
    place: str


@dataclass(frozen=True)
class Target:
    """What a task is about, as a person says it."""

    noun: str | None = None
    """A class, a group (`toys`) or a kind of furniture (`table`). None: anything."""
    colour: str | None = None
    where: Relation | None = None
    nearest: bool = False
    other: bool = False
    """Not the one meant before."""
    every: bool = False
    ids: tuple[str, ...] = ()
    """What it was resolved to, if anything."""


@dataclass(frozen=True)
class Task:
    kind: Kind
    target: Target | None = None
    destination: Relation | None = None
    """For `put`."""
    area: Relation | None = None
    """For `tidy` and `vacuum`. None: the whole room."""

    def words(self, words: Vocabulary = WORDS) -> str:
        """In English, such as "put the red cup in the sink"."""
        np = phrase(self.target, words) if self.target else "it"
        match self.kind:
            case Kind.PICK_UP:
                return f"pick up {np}"
            case Kind.PUT:
                return f"put {np} {place_phrase(self.destination, words)}"
            case Kind.PUT_AWAY:
                return f"put away {np}"
            case Kind.TIDY:
                return "tidy up " + (place_phrase(self.area, words) if self.area else "the room")
            case Kind.WIPE:
                return f"wipe {np}"
            case Kind.VACUUM:
                return "vacuum " + (place_phrase(self.area, words) if self.area else "the room")
            case Kind.OPEN:
                return f"open {np}"
            case Kind.CLOSE:
                return f"close {np}"
            case Kind.STOP:
                return "stop"
            case Kind.COME_HERE:
                return "come here"


def place_phrase(relation: Relation | None, words: Vocabulary = WORDS) -> str:
    if relation is None:
        return "somewhere"
    if relation.place == "floor":
        return "on the floor"
    return f"{relation.prep} the {words.name(relation.place)}"


def phrase(target: Target, words: Vocabulary = WORDS) -> str:
    """A noun phrase for `target`, such as "the red cup on the table"."""
    where = f" {place_phrase(target.where, words)}" if target.where else ""
    colour = f"{target.colour} " if target.colour else ""
    if target.noun is None:
        return ("everything" if target.every else "the thing") + where
    if target.every:
        return f"all the {colour}{words.plural_name(target.noun)}{where}"
    name = words.singular_name(target.noun)
    if target.other:
        return f"the other {colour}{name}{where}"
    if target.nearest:
        return f"the nearest {colour}{name}{where}"
    return f"the {colour}{name}{where}"


@dataclass(frozen=True)
class Item:
    """A thing or piece of furniture that the robot knows of. Positions are x and z on the floor."""

    id: str
    cls: str
    at: tuple[float, float]
    colour: str | None = None
    on: str | None = None
    """The id of the piece it is on or in; None on the floor, `robot` while held."""
    belongs: str | None = None
    """The class of furniture where it belongs; None for furniture and things without a place."""
    area: str | None = None
    open: bool | None = None
    """None: it can't be opened."""


@dataclass(frozen=True)
class Dirt:
    """Dust, crumbs or a spill: on the floor (`on` None), or on a piece of furniture."""

    id: str
    at: tuple[float, float]
    radius_m: float
    amount: float
    """0 (clean) to 1."""
    on: str | None = None
    area: str | None = None


class RoomView(Protocol):
    """What is known of a room: by a person standing in it, a generator, or the robot's perception
    (which may leave out dirt, or what it hasn't seen)."""

    def items(self) -> Sequence[Item]: ...
    def dirt(self) -> Sequence[Dirt]: ...
    def robot_at(self) -> tuple[float, float]: ...


@dataclass
class Room:
    """A `RoomView` from lists, which a robot can change."""

    things: dict[str, Item]
    stains: dict[str, Dirt] = field(default_factory=dict)
    robot: tuple[float, float] = (0.0, 0.0)
    areas: dict[str, tuple[float, float, float, float]] = field(default_factory=dict)
    """x0, z0, x1, z1 of each area."""

    @classmethod
    def of(cls, items: Sequence[Item], dirt: Sequence[Dirt] = (), **kwargs) -> "Room":
        return cls({i.id: i for i in items}, {d.id: d for d in dirt}, **kwargs)

    def items(self) -> Sequence[Item]:
        return list(self.things.values())

    def dirt(self) -> Sequence[Dirt]:
        return list(self.stains.values())

    def robot_at(self) -> tuple[float, float]:
        return self.robot

    def area_of(self, at: tuple[float, float]) -> str | None:
        for name, (x0, z0, x1, z1) in self.areas.items():
            if x0 <= at[0] <= x1 and z0 <= at[1] <= z1:
                return name
        return None


def distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def in_place(item: Item, by_id: dict[str, Item]) -> bool:
    if item.belongs is None:
        return True
    piece = by_id.get(item.on) if item.on else None
    return piece is not None and piece.cls == item.belongs


def is_dirty(item: Item, room: RoomView, at_least: float = 0.05) -> bool:
    return any(d.on == item.id and d.amount >= at_least for d in room.dirt())


def pieces_of(place: str, items: Sequence[Item], words: Vocabulary = WORDS) -> list[Item]:
    return [i for i in items if words.covers(place, i.cls)]


def at_place(item: Item, where: Relation, items: Sequence[Item], words: Vocabulary = WORDS) -> bool:
    """Whether `item` is where `where` says."""
    if where.place == "floor":
        return item.on is None
    if where.place == "room":
        return True
    if words.is_area(where.place):
        return item.area == where.place
    if where.prep in ("on", "in"):
        piece = next((i for i in items if i.id == item.on), None)
        return piece is not None and words.covers(where.place, piece.cls)
    near = [p for p in pieces_of(where.place, items, words) if p.id != item.id]
    return any(distance(item.at, p.at) <= NEAR_M for p in near)


def dirt_at(dirt: Dirt, area: Relation | None, items: Sequence[Item], words: Vocabulary = WORDS):
    """Whether floor dirt is in `area` (None: anywhere on the floor)."""
    if dirt.on is not None:
        return False
    if area is None or area.place in ("floor", "room"):
        return True
    if words.is_area(area.place):
        return dirt.area == area.place
    pieces = pieces_of(area.place, items, words)
    return any(distance(dirt.at, p.at) <= NEAR_M + dirt.radius_m for p in pieces)


def candidates(
    target: Target,
    room: RoomView,
    kind: Kind | None = None,
    exclude: Sequence[str] = (),
    words: Vocabulary = WORDS,
) -> list[Item]:
    """What in `room` `target` may mean, those that the task would change first."""
    items = room.items()
    if target.noun is None and kind in (Kind.OPEN, Kind.CLOSE):
        found = [i for i in items if i.open is not None]
    elif target.noun is None and kind is Kind.WIPE:
        found = [i for i in items if i.cls in words.furniture]
    elif target.noun is None:
        found = [i for i in items if i.cls in words.things]
    else:
        found = [i for i in items if words.covers(target.noun, i.cls)]
    if target.colour:
        found = [i for i in found if i.colour == target.colour]
    if target.where:
        where = target.where
        found = [i for i in found if at_place(i, where, items, words)]
    if target.other:
        found = [i for i in found if i.id not in exclude]
    by_id = {i.id: i for i in items}
    prefer = (
        {
            Kind.PUT_AWAY: lambda i: not in_place(i, by_id),
            Kind.PICK_UP: lambda i: not in_place(i, by_id),
            Kind.PUT: lambda i: not in_place(i, by_id),
            Kind.TIDY: lambda i: not in_place(i, by_id),
            Kind.WIPE: lambda i: is_dirty(i, room),
            Kind.OPEN: lambda i: i.open is False,
            Kind.CLOSE: lambda i: i.open is True,
        }.get(kind)
        if kind
        else None
    )
    if prefer and len(found) > 1:
        found = [i for i in found if prefer(i)] or found
    if target.nearest and found:
        robot = room.robot_at()
        found = [min(found, key=lambda i: distance(i.at, robot))]
    return found


@dataclass(frozen=True)
class Option:
    ids: tuple[str, ...]
    target: Target
    """What tells it from the others, without the noun: such as colour red."""
    words: str
    """Such as "the one on the table"."""


@dataclass(frozen=True)
class Question:
    text: str
    slot: str
    """`which` (one of `options`), `where` (a destination) or `what` (a target)."""
    options: tuple[Option, ...] = ()


def location(item: Item, items: Sequence[Item], words: Vocabulary = WORDS) -> list[Relation]:
    """Ways to say where `item` is, the plainest first."""
    found = []
    piece = next((i for i in items if i.id == item.on), None)
    if piece is not None:
        prep = "in" if item.cls in words.openable else words.prep_for(piece.cls)
        found.append(Relation(prep, piece.cls))
    elif item.on is None and item.cls in words.things:
        found.append(Relation("on", "floor"))
    near = [
        p
        for p in items
        if p.cls in words.furniture and p.id not in (item.id, item.on) and p.cls != item.cls
    ]
    near.sort(key=lambda p: distance(p.at, item.at))
    found += [Relation("by", p.cls) for p in near[:3] if distance(p.at, item.at) <= NEAR_M]
    if item.area:
        found.append(Relation("in", item.area))
    return found


def distinguish(
    item: Item, among: Sequence[Item], items: Sequence[Item], words: Vocabulary = WORDS
) -> Target | None:
    """Qualifiers that tell `item` from the rest of `among`, or None if nothing does."""
    others = [i for i in among if i.id != item.id]
    if not others:
        return Target()
    tries = []
    if item.colour:
        tries.append(Target(colour=item.colour))
    tries += [Target(where=w) for w in location(item, items, words)]
    if item.colour:
        tries += [Target(colour=item.colour, where=w) for w in location(item, items, words)]
    for t in tries:
        if not any(fits(o, t, items, words) for o in others) and fits(item, t, items, words):
            return t
    return None


def fits(item: Item, t: Target, items: Sequence[Item], words: Vocabulary = WORDS) -> bool:
    """Whether `item` has the colour and place that `t` asks for."""
    if t.colour and item.colour != t.colour:
        return False
    return t.where is None or at_place(item, t.where, items, words)


def one_words(t: Target, words: Vocabulary = WORDS) -> str:
    """Such as "the red one on the table"."""
    colour = f"{t.colour} " if t.colour else ""
    where = f" {place_phrase(t.where, words)}" if t.where else ""
    return f"the {colour}one{where}"


def which(
    noun: str | None, found: Sequence[Item], room: RoomView, words: Vocabulary = WORDS
) -> Question:
    """Asks which of `found` is meant."""
    items = room.items()
    options = []
    for item in found:
        t = distinguish(item, found, items, words)
        if t is not None:
            options.append(Option((item.id,), t, one_words(t, words)))
    name = words.singular_name(noun) if noun else "one"
    said = [o.words for o in options]
    if len(said) >= 2:
        text = f"Which {name}: {', '.join(said[:-1])} or {said[-1]}?"
    else:
        text = f"Which {name} do you mean?"
    return Question(text, "which", tuple(options))


def describe(
    item: Item, room: RoomView, kind: Kind | None = None, words: Vocabulary = WORDS
) -> Target | None:
    """The plainest target that means `item` alone to someone who knows `room`."""
    plain = Target(noun=item.cls)
    found = candidates(plain, room, kind, words=words)
    if [i.id for i in found] == [item.id]:
        return plain
    items = room.items()
    tries = []
    if item.colour:
        tries.append(replace(plain, colour=item.colour))
    tries += [replace(plain, where=w) for w in location(item, items, words)]
    if item.colour:
        tries += [replace(plain, colour=item.colour, where=w) for w in location(item, items, words)]
    for t in tries:
        if [i.id for i in candidates(t, room, kind, words=words)] == [item.id]:
            return t
    return None
