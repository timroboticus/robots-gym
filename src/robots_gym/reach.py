"""Where the humanoid's hands are and how to bring them somewhere: its arms' kinematics, and a way
across a room's floor. Frames are Bevy's: y up, the robot's forward is its -z."""

import heapq
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from robots_gym._sim import SimConfig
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


class Arms:
    """The two arms of `HUMANOID` with hands, in the frame of its trunk."""

    # Starting points for the search, for the left arm (the right one mirrors it): hanging, forward
    # and bent, forward and up.
    STARTS = ((0.0, 0.0, 0.0, 0.0, 0.0), (-0.6, 0.2, 0.0, 0.9, 0.0), (-1.2, 0.2, 0.0, 0.5, 0.0))

    def __init__(self, config: SimConfig) -> None:
        self.config = config
        self.limits = np.array(config.hand_limits_rad)
        self.either_way = True
        """Whether `solve` may close the jaw against `across` too. `across` points from the fixed
        jaw to the one that moves."""

    def grip(self, angles: Vec) -> Array:
        """(2, 3, 3): per hand, the middle between its pads, where its fingers point, and the way
        its jaw closes."""
        return np.array(self.config.hand_grip([float(a) for a in angles]))

    def _one(self, side: int, q: Array) -> Array:
        full = np.zeros(10)
        full[5 * side : 5 * side + 5] = q
        return self.grip(full)[side]

    def solve(
        self,
        side: int,
        at: Vec,
        points: Vec | None = None,
        across: Vec | None = None,
        start: Vec | None = None,
        turn_weight: float = 0.1,
        margin: float = 0.0,
    ) -> tuple[Array, float]:
        """Five angles that bring one hand to `at`, pointing as near as it can to `points` with the
        jaw closing along `across` (either way), and how far from `at` it stays. With a `margin`,
        it keeps the joints that far from their limits where it can: a servo at its limit can't be
        told more to hold up a load."""
        low, high = self.limits[5 * side : 5 * side + 5].T
        starts = [np.asarray(start, dtype=float)] if start is not None else []
        mirror = -np.ones(5) if side else np.ones(5)
        starts += [np.array(s) * mirror for s in self.STARTS]
        best, best_cost, best_off = np.zeros(5), math.inf, math.inf
        goal = np.asarray(at, dtype=float)
        want_p = None if points is None else np.asarray(points) / np.linalg.norm(points)
        want_a = None if across is None else np.asarray(across) / np.linalg.norm(across)

        def residual(q: Array) -> Array:
            g = self._one(side, q)
            parts = [goal - g[0]]
            if want_p is not None:
                parts.append(turn_weight * (want_p - g[1]))
            if want_a is not None:
                sign = 1.0 if float(g[2] @ want_a) >= 0 or not self.either_way else -1.0
                parts.append(turn_weight * 0.5 * (sign * want_a - g[2]))
            if margin > 0:
                parts.append(
                    0.05 * (np.maximum(low + margin - q, 0) + np.maximum(q - high + margin, 0))
                )
            return np.concatenate(parts)

        for q in starts:
            q = np.clip(q, low, high)
            r = residual(q)
            damping = 1e-3
            for _ in range(40):
                jac = np.empty((len(r), 5))
                for j in range(5):
                    dq = q.copy()
                    dq[j] += 1e-4
                    jac[:, j] = (residual(dq) - r) / 1e-4
                step = np.linalg.solve(jac.T @ jac + damping * np.eye(5), -jac.T @ r)
                step *= min(1.0, 0.4 / max(np.abs(step).max(), 1e-9))
                tried = np.clip(q + step, low, high)
                r_new = residual(tried)
                if r_new @ r_new < r @ r:
                    q, r = tried, r_new
                    damping = max(damping * 0.3, 1e-6)
                else:
                    damping *= 10
                if np.linalg.norm(r[:3]) < 1e-3 and damping > 1e3:
                    break
            off = float(np.linalg.norm(r[:3]))
            cost = float(r @ r)
            if (off < 0.01 and best_off >= 0.01) or (
                cost < best_cost and (off < 0.01) == (best_off < 0.01)
            ):
                best, best_cost, best_off = q, cost, off
            if best_off < 0.005:
                break
        return best, best_off

    def action(self, angles: Vec) -> Array:
        """The ten numbers of an action that turn the arms to these angles."""
        low, high = self.limits.T
        return np.clip((np.asarray(angles) - low) / (high - low) * 2 - 1, -1, 1)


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
