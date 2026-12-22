"""A way across a room's floor, and turns and headings. Frames are Bevy's: y up, the robot's forward
is its -z. The arms' kinematics are `SimConfig.reach` and `SimConfig.hand_grip`."""

import heapq
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from robots_gym.task import Array

Vec = Sequence[float] | NDArray[Any]


def rotate(turn: Vec, v: Vec) -> Array:
    """`v` turned by the quaternion `turn` (x, y, z, w)."""
    q = np.asarray(turn, dtype=float)
    u, w = q[:3], q[3]
    v = np.asarray(v, dtype=float)
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def heading(turn: Vec) -> float:
    """Of a body whose forward is its -z: 0 looking along -z of the world, growing to the left."""
    f = rotate(turn, (0.0, 0.0, -1.0))
    return math.atan2(-f[0], -f[2])


def ahead_of(angle: float) -> Array:
    """On the floor (x, z), the way a heading looks."""
    return np.array([-math.sin(angle), -math.cos(angle)])


def wrap[T: (float, Array)](angle: T) -> T:
    """`angle` in radians, from -π to π. Arrays keep their dtype."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


class Floor:
    """Where the robot can stand: the cells of the floor clear of furniture (`true_room["free"]`),
    kept clear by a radius."""

    def __init__(self, free: dict) -> None:
        self.cell = float(free["cell_m"])
        self.low = np.array(free["low"], dtype=float)
        nx, nz = free["n"]
        self.n = (int(nx), int(nz))
        grid = np.frombuffer(free["free"], dtype=np.uint8).reshape(nz, nx).T
        self._blocked = grid == 0
        self._grown: dict[float, Array] = {}

    def blocked(self, radius: float) -> Array:
        if radius not in self._grown:
            k = int(math.ceil(radius / self.cell))
            pad = np.pad(self._blocked, k, constant_values=True)
            out = np.zeros_like(self._blocked)
            nx, nz = self.n
            for di in range(-k, k + 1):
                for dj in range(-k, k + 1):
                    if math.hypot(di, dj) * self.cell <= radius:
                        out |= pad[k + di : k + di + nx, k + dj : k + dj + nz]
            self._grown[radius] = out
        return self._grown[radius]

    def index(self, p: Vec) -> tuple[int, int]:
        i = int((p[0] - self.low[0]) / self.cell)
        j = int((p[1] - self.low[1]) / self.cell)
        return min(max(i, 0), self.n[0] - 1), min(max(j, 0), self.n[1] - 1)

    def point(self, ij: tuple[int, int]) -> Array:
        return self.low + (np.array(ij) + 0.5) * self.cell

    def free(self, p: Vec, radius: float = 0.0) -> bool:
        return not self.blocked(radius)[self.index(p)]

    def nearest_free(self, p: Vec, radius: float) -> Array:
        blocked = self.blocked(radius)
        i0, j0 = self.index(p)
        if not blocked[i0, j0]:
            return np.asarray(p, dtype=float)
        free = np.argwhere(~blocked)
        if len(free) == 0:
            return np.asarray(p, dtype=float)
        k = int(np.argmin((free[:, 0] - i0) ** 2 + (free[:, 1] - j0) ** 2))
        return self.point((int(free[k, 0]), int(free[k, 1])))

    def path(self, start: Vec, goal: Vec, radius: float) -> list[Array] | None:
        """Corners of a short way from `start` to `goal`, or None if there is none. It may leave a
        start that is too near furniture."""
        blocked = self.blocked(radius)
        a, b = self.index(start), self.index(goal)
        if blocked[b]:
            return None
        nx, nz = self.n
        came: dict[tuple[int, int], tuple[int, int]] = {}
        cost = {a: 0.0}
        todo = [(0.0, a)]
        steps = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
        while todo:
            _, c = heapq.heappop(todo)
            if c == b:
                break
            for di, dj in steps:
                nxt = (c[0] + di, c[1] + dj)
                if not (0 <= nxt[0] < nx and 0 <= nxt[1] < nz):
                    continue
                # Out of a blocked start, but not into blocked cells from free ones.
                if blocked[nxt] and not blocked[c]:
                    continue
                new = cost[c] + math.hypot(di, dj)
                if new < cost.get(nxt, math.inf):
                    cost[nxt] = new
                    came[nxt] = c
                    heapq.heappush(todo, (new + math.hypot(b[0] - nxt[0], b[1] - nxt[1]), nxt))
        if b not in cost:
            return None
        cells = [b]
        while cells[-1] != a:
            cells.append(came[cells[-1]])
        cells.reverse()
        corners = [np.asarray(start, dtype=float)]
        for k in range(1, len(cells)):
            if not self._clear(corners[-1], self.point(cells[k]), blocked):
                corners.append(self.point(cells[k - 1]))
        corners.append(np.asarray(goal, dtype=float))
        return corners[1:]

    def _clear(self, a: Array, b: Array, blocked: Array) -> bool:
        steps = int(np.linalg.norm(b - a) / (self.cell / 2)) + 1
        cells = {self.index(a + (b - a) * t) for t in np.linspace(0, 1, steps)}
        start = self.index(a)
        return all(not blocked[c] or c == start for c in cells)
