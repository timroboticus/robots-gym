from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray

UPDATE_HZ: int
Signals = dict[str, NDArray[np.float32]]

class SimConfig:
    def __init__(
        self,
        robot_ron: str,
        parts_dirs: Sequence[str],
        *,
        updates_per_action: int,
        macs: float,
        max_steer: float,
        arena_size_m: float,
        obstacles: int,
        obstacle_size_m: tuple[float, float],
        spawn_clearance_m: float,
        goal_distance_m: tuple[float, float],
        goal_clearance_m: float,
        ambient_c: tuple[float, float],
        battery_soc: tuple[float, float],
    ) -> None: ...
    @property
    def report(self) -> str: ...
    @property
    def range_max_m(self) -> list[float]: ...
    @property
    def action_size(self) -> int: ...
    @property
    def wheel_counts_per_rad(self) -> list[float]: ...
    @property
    def columns(self) -> list[tuple[str, int]]: ...

class VecSim:
    def __init__(self, config: SimConfig, seeds: Sequence[int], threads: int = 0) -> None: ...
    def step(self, actions: NDArray[np.float32]) -> None: ...
    def reset(self, episodes: Sequence[tuple[int, int]]) -> None: ...
    def signals(self) -> Signals: ...

def view(
    config: SimConfig,
    seeds: Sequence[int],
    policy: Callable[[Signals, bool], tuple[NDArray[np.float32], bool]],
) -> None: ...
