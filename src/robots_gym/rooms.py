"""Rooms made from the objects module's recipes (`WorldConfig.room_type`), as a person giving the
robot tasks sees them: what is where, where it belongs, what is open, and where the dirt is."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from robots_gym import _sim

ROOM_TYPES = tuple(_sim.ROOM_TYPES)
"""The objects module's recipes (`objects::ROOM_TYPES`)."""

AREAS = {
    "living": "living room",
    "kitchen": "kitchen",
    "bedroom": "bedroom",
    "child": "bedroom",
    "hall": "hallway",
    "office": "office",
}

WORDS = {
    "refrigerator": "fridge",
    "cell phone": "phone",
    "car": "toy car",
    "truck": "toy car",
    "blocks": "block",
    "boot": "boots",
    "waste basket": "bin",
    "toy bin": "toy box",
    "oven": "counter",
    "chest of drawers": "dresser",
    "trousers": "shirt",
    "scarf": "sweater",
}
"""The objects module's class names that the operator's vocabulary calls otherwise. The rest are
the same, such as `cup`, `couch` or `teddy bear`."""


@dataclass(frozen=True)
class Item:
    """A thing or piece of furniture. Positions are x and z on the floor."""

    id: str
    cls: str
    at: tuple[float, float]
    colour: str | None = None
    on: str | None = None
    """The id of the piece it is on or in; None on the floor, `robot` while held."""
    belongs: str | None = None
    """The class of furniture where it belongs; None for furniture."""
    area: str | None = None
    open: bool | None = None
    """None: it can't be opened."""


@dataclass(frozen=True)
class Dirt:
    """The dirt of one zone, such as the floor around the table: on the floor (`on` None), or on a
    piece of furniture."""

    id: str
    at: tuple[float, float]
    radius_m: float
    amount: float
    """0 (clean) to 1."""
    on: str | None = None
    area: str | None = None


class GeneratedRoom:
    """A `RoomView` of simulation `index` of a `RobotVectorEnv`'s simulator, read when it is made
    and again by `refresh()`. `words` turns class names into the operator's (`WORDS`)."""

    def __init__(self, sim: Any, index: int = 0, words: Mapping[str, str] = WORDS) -> None:
        self._sim = sim
        self._index = index
        self._words = words
        self.kind = ""
        self.mess = 0
        self._items: list[Item] = []
        self._dirt: list[Dirt] = []
        self._robot = (0.0, 0.0)
        self.refresh()

    def refresh(self) -> None:
        view = self._sim.room(self._index)
        if view is None:
            raise ValueError("the simulation has no room from a recipe: set WorldConfig.room_type")
        self.read(view)

    def read(self, view: Mapping[str, Any]) -> None:
        self.kind = view["kind"]
        self.mess = view["mess"]
        area = AREAS.get(self.kind, self.kind)
        word = self._words.get
        self._items = [
            Item(
                id=i["id"],
                cls=word(i["cls"], i["cls"]),
                at=(i["at"][0], i["at"][1]),
                on=i["on"],
                belongs=None if i["belongs"] is None else word(i["belongs"], i["belongs"]),
                area=area,
                open=i["open"],
            )
            for i in view["items"]
        ]
        self._dirt = [
            Dirt(
                id=d["id"],
                at=(d["at"][0], d["at"][1]),
                radius_m=d["radius_m"],
                amount=d["amount"],
                on=d["on"],
                area=area,
            )
            for d in view["dirt"]
        ]
        self._robot = (view["robot_at"][0], view["robot_at"][1])

    def items(self) -> Sequence[Item]:
        return list(self._items)

    def dirt(self) -> Sequence[Dirt]:
        return list(self._dirt)

    def robot_at(self) -> tuple[float, float]:
        return self._robot
