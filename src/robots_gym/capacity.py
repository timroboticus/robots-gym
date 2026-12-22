"""How much of the computer to use, from `$ROBOTS_CPU` and `$ROBOTS_GPU` in percent, and what
the computer has."""

import importlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def share(name: str) -> float:
    """From 0 to 1; 1 if nothing is set."""
    text = os.environ.get(name, "").strip().removesuffix("%")
    if not text:
        return 1.0
    try:
        percent = float(text)
    except ValueError:
        percent = 0.0
    if not 1 <= percent <= 100:
        raise ValueError(f"{name} is a percentage from 1 to 100, not {os.environ[name]!r}")
    return percent / 100


def cpu_share() -> float:
    return share("ROBOTS_CPU")


def gpu_share() -> float:
    return share("ROBOTS_GPU")


def cpu_threads() -> int:
    """How many of the processor's threads that is, at least one, and no more than this process
    may use (`taskset`)."""
    threads = max(1, int(cpu_share() * (os.cpu_count() or 1)))
    if hasattr(os, "sched_getaffinity"):
        threads = min(threads, len(os.sched_getaffinity(0)))
    return threads


def keep_to_share() -> None:
    """Ties this process, and what it starts, to its share of the processor. All processes with a
    share get the same threads, so together they don't use more. Only Linux can do this."""
    if cpu_share() < 1 and hasattr(os, "sched_setaffinity"):
        allowed = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, allowed[: cpu_threads()])


@dataclass(frozen=True)
class Probe:
    """What this computer has for simulating and learning."""

    threads: int
    """`cpu_threads()`."""
    ram_gb: float
    """Free to use now."""
    ram_total_gb: float
    card: str | None
    """`nvidia`, `amd`, `intel` or `apple`, as PyTorch sees it; None without PyTorch or a card."""
    card_gb: float
    """Free on the card now; 0 without one, and for Apple's, which shares the memory."""


def probe() -> Probe:
    total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    free = total
    info = Path("/proc/meminfo")
    if info.exists():
        lines = dict(line.split(":", 1) for line in info.read_text().splitlines())
        free = int(lines["MemAvailable"].split()[0]) * 1024 / 1e9
    card, card_gb = _card()
    return Probe(cpu_threads(), free, total, card, card_gb)


def _card() -> tuple[str | None, float]:
    try:
        torch: Any = importlib.import_module("torch")
    except ImportError:
        return None, 0.0
    if torch.cuda.is_available():
        free, _ = torch.cuda.mem_get_info()
        return ("amd" if torch.version.hip else "nvidia"), free / 1e9
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        props = torch.xpu.get_device_properties(0)
        return "intel", (props.total_memory - torch.xpu.memory_reserved(0)) / 1e9
    if torch.backends.mps.is_available():
        return "apple", 0.0
    return None, 0.0
