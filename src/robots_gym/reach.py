"""Where the humanoid's hands are and how to bring them somewhere: its arms' kinematics, and a way
across a room's floor. Frames are Bevy's: y up, the robot's forward is its -z."""

import heapq
import math
from collections.abc import Sequence

import numpy as np

from robots_gym._sim import SimConfig
from robots_gym.task import Array


def rotate(turn: Sequence[float], v: Sequence[float]) -> Array:
    """`v` turned by the quaternion `turn` (x, y, z, w)."""
    q = np.asarray(turn, dtype=float)
    u, w = q[:3], q[3]
    v = np.asarray(v, dtype=float)
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def heading(turn: Sequence[float]) -> float:
    """Of a body whose forward is its -z: 0 looking along -z of the world, growing to the left."""
    f = rotate(turn, (0.0, 0.0, -1.0))
    return math.atan2(-f[0], -f[2])


def ahead_of(angle: float) -> Array:
    """On the floor (x, z), the way a heading looks."""
    return np.array([-math.sin(angle), -math.cos(angle)])


def wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


class Arms:
    """The two arms of `HUMANOID` with hands, in the frame of its trunk."""

    # Starting points for the search, for the left arm (the right one mirrors it): hanging, forward and bent,
    # forward and up.
    STARTS = ((0.0, 0.0, 0.0, 0.0, 0.0), (-0.6, 0.2, 0.0, 0.9, 0.0), (-1.2, 0.2, 0.0, 0.5, 0.0))

    def __init__(self, config: SimConfig) -> None:
        self.config = config
        self.limits = np.array(config.hand_limits_rad)

    def grip(self, angles: Sequence[float]) -> Array:
        """(2, 3, 3): per hand, the middle between its pads, where its fingers point, and the way its jaw closes."""
        return np.array(self.config.hand_grip([float(a) for a in angles]))

    def _one(self, side: int, q: Array) -> Array:
        full = np.zeros(10)
        full[5 * side : 5 * side + 5] = q
        return self.grip(full)[side]

    def solve(
        self,
        side: int,
        at: Sequence[float],
        points: Sequence[float] | None = None,
        across: Sequence[float] | None = None,
        start: Sequence[float] | None = None,
        turn_weight: float = 0.1,
    ) -> tuple[Array, float]:
        """Five angles that bring one hand to `at`, pointing as near as it can to `points` with the jaw closing
        along `across` (either way), and how far from `at` it stays."""
        low, high = self.limits[5 * side : 5 * side + 5].T
        starts = [np.asarray(start, dtype=float)] if start is not None else []
        mirror = np.array([1, -1, 1, -1, 1]) if side else np.ones(5)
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
                sign = 1.0 if float(g[2] @ want_a) >= 0 else -1.0
                parts.append(turn_weight * 0.5 * (sign * want_a - g[2]))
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
            if (off < 0.01 and best_off >= 0.01) or (cost < best_cost and (off < 0.01) == (best_off < 0.01)):
                best, best_cost, best_off = q, cost, off
            if best_off < 0.005:
                break
        return best, best_off

    def action(self, angles: Sequence[float]) -> Array:
        """The ten numbers of an action that turn the arms to these angles."""
        low, high = self.limits.T
        return np.clip((np.asarray(angles) - low) / (high - low) * 2 - 1, -1, 1)


class Floor:
    """Where the robot can stand in a room to clean: a grid of cells clear of furniture by `radius`."""

    def __init__(self, room: dict, radius: float = 0.26, cell: float = 0.05) -> None:
        self.cell = cell
        self.half = room["size_m"] / 2
        n = int(math.ceil(2 * self.half / cell))
        self.n = n
        xs = (np.arange(n) + 0.5) * cell - self.half
        gx, gz = np.meshgrid(xs, xs, indexing="ij")
        blocked = (np.abs(gx) > self.half - radius) | (np.abs(gz) > self.half - radius)
        for piece in room["fixtures"]:
            blocked |= _near_box(gx, gz, piece["at"], piece["yaw"], piece["size"], radius)
        for piece in room["furniture"]:
            blocked |= _near_box(gx, gz, piece["at"], piece["yaw"], piece["size"], radius)
        self.blocked = blocked

    def index(self, p: Sequence[float]) -> tuple[int, int]:
        i = int((p[0] + self.half) / self.cell)
        j = int((p[1] + self.half) / self.cell)
        return min(max(i, 0), self.n - 1), min(max(j, 0), self.n - 1)

    def point(self, ij: tuple[int, int]) -> Array:
        return (np.array(ij) + 0.5) * self.cell - self.half

    def free(self, p: Sequence[float]) -> bool:
        return not self.blocked[self.index(p)]

    def nearest_free(self, p: Sequence[float]) -> Array:
        i0, j0 = self.index(p)
        for r in range(0, 30):
            found = [
                (i, j)
                for i in range(i0 - r, i0 + r + 1)
                for j in range(j0 - r, j0 + r + 1)
                if 0 <= i < self.n and 0 <= j < self.n and not self.blocked[i, j]
            ]
            if found:
                return self.point(min(found, key=lambda c: (c[0] - i0) ** 2 + (c[1] - j0) ** 2))
        return np.asarray(p, dtype=float)

    def path(self, start: Sequence[float], goal: Sequence[float]) -> list[Array] | None:
        """Corners of a short way from `start` to `goal`, or None if there is none. A start inside furniture's
        margin may leave it."""
        a, b = self.index(start), self.index(goal)
        if self.blocked[b]:
            return None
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
                if not (0 <= nxt[0] < self.n and 0 <= nxt[1] < self.n) or self.blocked[nxt]:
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
            if not self._clear(corners[-1], self.point(cells[k])):
                corners.append(self.point(cells[k - 1]))
        corners.append(np.asarray(goal, dtype=float))
        return corners[1:]

    def _clear(self, a: Array, b: Array) -> bool:
        steps = int(np.linalg.norm(b - a) / (self.cell / 2)) + 1
        return all(self.free(a + (b - a) * t) for t in np.linspace(0, 1, steps))


def _near_box(gx: Array, gz: Array, at: Sequence[float], yaw: float, size: Sequence[float], radius: float) -> Array:
    """Cells within `radius` of a box on the floor, of width size[0] and depth size[2], turned by `yaw`."""
    s, c = math.sin(yaw), math.cos(yaw)
    dx, dz = gx - at[0], gz - at[1]
    # Into the box's frame: its local x is (cos, -sin), its local z (sin, cos).
    lx = c * dx - s * dz
    lz = s * dx + c * dz
    ox = np.maximum(np.abs(lx) - size[0] / 2, 0)
    oz = np.maximum(np.abs(lz) - size[2] / 2, 0)
    return np.hypot(ox, oz) < radius
