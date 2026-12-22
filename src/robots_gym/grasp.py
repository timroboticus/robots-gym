"""How the humanoid's jaw grippers take hold of a thing, by its shape: where each hand goes, how it
points and which way its jaw closes. Frames are Bevy's: y up.

What the arms can do sets the choices. A gripper opens 3.5 to 9.8 cm between the middles of its
pads, which are 6.5 cm long and 2 cm wide, and its fingers reach 5 cm past that middle. At table
height its fingers point ahead and level or a little up, never down, and the jaw turns about them
freely. So it takes things from the side with the jaw closing level, and lowers onto them from
above; a plate it takes by the lip of its rim, with the jaw closing up and down."""

import math
from dataclasses import dataclass, field

import numpy as np

from robots_gym.reach import Vec, rotate
from robots_gym.task import Array

WIDEST_THING_M = 0.093
"""Across a thing between open jaws, with room to spare."""
PAD_HALF_M = 0.011
"""Half the pads' width: how near the middle of the grip comes to the surface below."""
FIXED_PAD_M = 0.04
"""From the middle of the grip (`Arms.grip`) to the fixed pad: 4.3 cm left, 3.8 cm right."""
UP = np.array([0.0, 1.0, 0.0])


@dataclass
class Grip:
    """One hand: the middle between its pads, where its fingers point, the way its jaw closes, and a
    point a little away to come from."""

    at: Array
    points: Array
    across: Array | None
    """`None`: level, across the fingers."""
    before: Array
    thin: bool = False
    """Held near the tips: the pads end up closer than a thick thing would leave them."""


@dataclass
class Grasp:
    how: str
    """"body", "rim", "lip" or "two hands"."""
    grips: list[Grip]
    lift: Array = field(default_factory=lambda: UP * 0.1)
    side: int | None = None
    """Which hand, for one; `None` for either."""


@dataclass
class Box:
    """A thing as the box around it, as it lies: its middle, height, and its two level axes with
    their lengths."""

    middle: Array
    bottom: float
    height: float
    axes: list[tuple[Array, float]]


def box(thing: dict) -> Box:
    turn = np.array(thing["turn"])
    size = np.array(thing["size"], dtype=float)
    columns = [rotate(turn, e) for e in np.eye(3)]
    upright = int(np.argmax([abs(c[1]) for c in columns]))
    height = float(sum(abs(c[1]) * s for c, s in zip(columns, size, strict=True)))
    axes = []
    for i in range(3):
        if i == upright:
            continue
        level = columns[i] * np.array([1.0, 0.0, 1.0])
        n = float(np.linalg.norm(level))
        if n < 1e-6:
            level, n = np.array([1.0, 0.0, 0.0]), 1.0
        level = level / n
        # Along this level direction, the box reaches as far as all three of its edges do.
        length = float(sum(abs(c @ level) * s for c, s in zip(columns, size, strict=True)))
        axes.append((level, length))
    at = np.array(thing["at"], dtype=float)
    bottom = float(at[1] - thing["low_m"])
    middle = at.copy()
    middle[1] = bottom + height / 2
    return Box(middle, bottom, height, axes)


def grasps(thing: dict, robot_at: Vec, ahead: Vec) -> list[Grasp]:
    """Ways to take hold of it, the likeliest first, for a robot at `robot_at` looking `ahead`
    (level)."""
    b = box(thing)
    cls = thing["cls"]
    ahead = np.asarray(ahead, dtype=float)
    out: list[Grasp] = []
    if cls == "plate":
        out += _lip(b, robot_at, ahead)
    elif cls == "bowl":
        out += _rim(b, robot_at, ahead)
    if cls == "cup":
        out += _cup(thing, b, ahead)
    else:
        out += _body(b, ahead)
    if b.height > 0.02 and thing["mass_kg"] < 1.5:
        out += _two_hands(b, ahead)
    return out


def _body(b: Box, ahead: Array) -> list[Grasp]:
    """Slid onto it level with the jaw closing across its narrow side, fingers along the other,
    pointing away from the robot. A mug's handle then lies along the fingers, out of the jaw."""
    out = []
    for i, (axis, width) in enumerate(b.axes):
        if width > WIDEST_THING_M or width < 0.01:
            continue
        along = b.axes[1 - i][0]
        points = along if along @ ahead >= 0 else -along
        if points @ ahead < 0.5:
            # Across the robot: fingers point at most 60° aside.
            continue
        rise = float(np.clip(b.height * 0.45, PAD_HALF_M + 0.002, 0.08))
        at = b.middle.copy()
        at[1] = b.bottom + rise
        # From the robot's side, level: a pad that meets it pushes it aside instead of landing on
        # its top.
        before = at - points * (max(length for _, length in b.axes) / 2 + 0.07)
        thin = width < 0.035
        out.append(Grasp("body", [Grip(at, points, axis, before, thin)]))
    out.sort(key=lambda g: -float(g.grips[0].points @ ahead))
    return out


def _cup(thing: dict, b: Box, ahead: Array) -> list[Grasp]:
    """A mug's handle stands out along its own +x (as the objects' mugs are made). With the handle
    away from the robot, the fingers point at it and close on the body, the handle between their
    tips; with the handle toward the robot, they close on the handle; with it to a side, the fingers
    can't point along it."""
    size = np.array(thing["size"], dtype=float)
    handle = rotate(thing["turn"], (1.0, 0.0, 0.0)) * np.array([1.0, 0.0, 1.0])
    handle /= max(float(np.linalg.norm(handle)), 1e-6)
    out_m = (size[0] - size[2]) / 2
    body = b.middle - handle * out_m
    toward = float(handle @ ahead)
    if toward > 0.5 and size[2] <= WIDEST_THING_M:
        at = body.copy()
        at[1] = b.bottom + float(np.clip(b.height * 0.4, 0.03, 0.05))
        across = np.cross(UP, handle)
        before = at - handle * (size[2] / 2 + 0.08)
        return [Grasp("body", [Grip(at, handle, across, before)])]
    if toward < -0.5:
        at = body + handle * (size[2] / 2 + out_m * 0.6)
        at[1] = b.bottom + b.height * 0.55
        across = np.cross(UP, handle)
        before = at + handle * 0.08
        return [Grasp("handle", [Grip(at, -handle, across, before, thin=True)])]
    return []


def _lip(b: Box, robot_at: Vec, ahead: Array) -> list[Grasp]:
    """A plate's rim stands up from its foot, with a gap of 1 to 1.5 cm under its lip: the lower
    finger slides in under it level, the jaw closing up and down at the edge nearest the robot."""
    radius = max(length for _, length in b.axes) / 2
    # The jaws end 3.25 cm past the middle of their pads: 2 cm under the lip.
    edge = b.middle - ahead * (radius + 0.0125)
    # The fixed jaw's pad just under the lip, 1 cm up.
    at = np.array([edge[0], b.bottom + 0.01 + FIXED_PAD_M, edge[2]])
    across = UP.copy()
    before = at - ahead * 0.07
    return [Grasp("lip", [Grip(at, ahead.copy(), across, before, thin=True)], lift=UP * 0.08)]


def _rim(b: Box, robot_at: Vec, ahead: Array) -> list[Grasp]:
    """A bowl by its wall, at one side: one finger inside, one out, lowered from above with the jaw
    closing level across the wall."""
    radius = min(length for _, length in b.axes) / 2
    right = np.array([-ahead[2], 0.0, ahead[0]])
    out = []
    for sign, side in ((1.0, 1), (-1.0, 0)):
        at = b.middle + right * sign * (radius - 0.006)
        at[1] = b.bottom + b.height - 0.018
        before = at + UP * 0.07
        out.append(Grasp("rim", [Grip(at, ahead.copy(), right, before, thin=True)], side=side))
    near = np.asarray(robot_at, dtype=float)
    out.sort(key=lambda g: float(np.linalg.norm((g.grips[0].at - near)[[0, 2]])))
    return out


def _two_hands(b: Box, ahead: Array) -> list[Grasp]:
    """Squeezed between both closed hands, fingers ahead, from its left and right."""
    right = np.array([-ahead[2], 0.0, ahead[0]])
    width = sum(abs(float(axis @ right)) * length for axis, length in b.axes)
    if width > 0.45:
        return []
    rise = float(np.clip(b.height * 0.5, PAD_HALF_M + 0.004, 0.06))
    grips = []
    for sign in (-1.0, 1.0):
        at = b.middle + right * sign * (width / 2 - 0.02)
        at[1] = b.bottom + rise
        before = at + right * sign * 0.06 + UP * 0.03
        grips.append(Grip(at, ahead.copy(), right, before))
    return [Grasp("two hands", grips, lift=UP * 0.08)]


def angle_between(a: Vec, b: Vec) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return math.degrees(
        math.acos(float(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))
    )
