"""How long a robot lasts, to compare designs and ways to drive them."""

from dataclasses import dataclass

import numpy as np

from robots_gym._sim import SimConfig
from robots_gym.task import Mask, Signals


@dataclass(frozen=True)
class PartLife:
    name: str
    hours: float
    """Until it fails at the pace seen so far, infinite for what took no damage. An estimate."""
    broken_per_hour: float
    """How often it broke."""
    hottest_c: float


class LifeMeter:
    """Adds up the damage of many robots.

    Call `add` with the signals of every step, and which environments count.
    """

    def __init__(self, config: SimConfig, control_hz: int) -> None:
        self._names = config.health_names
        self._control_hz = control_hz
        self._harm = np.zeros(len(self._names))
        self._broke = np.zeros(len(self._names))
        self._hottest_c = np.full(len(self._names), -np.inf)
        self.hours = 0.0

    def add(self, signals: Signals, mask: Mask | None = None) -> None:
        rows = slice(None) if mask is None else mask
        harm = signals["true_harm"][rows].astype(np.float64)
        if len(harm) == 0:
            return
        self._harm += harm.sum(axis=0)
        # What is broken takes no more harm, so each break counts once.
        self._broke += ((signals["true_damage"][rows] >= 1) & (harm > 0)).sum(axis=0)
        hottest = signals["true_temperatures_c"][rows].max(axis=0)
        self._hottest_c = np.maximum(self._hottest_c, hottest)
        self.hours += len(harm) / self._control_hz / 3600

    def parts(self) -> list[PartLife]:
        """The weakest first."""
        hours = np.full(len(self._names), np.inf)
        np.divide(self.hours, self._harm, out=hours, where=self._harm > 0)
        broken = self._broke / max(self.hours, 1e-9)
        rows = zip(self._names, hours, broken, self._hottest_c, strict=True)
        lives = [PartLife(n, float(h), float(b), float(c)) for n, h, b, c in rows]
        return sorted(lives, key=lambda part: part.hours)
