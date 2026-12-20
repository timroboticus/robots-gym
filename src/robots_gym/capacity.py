"""How much of the computer to use, from `$ROBOTS_CPU` and `$ROBOTS_GPU` in percent."""

import os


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
    """How many of the processor's threads that is, at least one."""
    return max(1, int(cpu_share() * (os.cpu_count() or 1)))


def keep_to_share() -> None:
    """Ties this process, and what it starts, to its share of the processor. All processes with a
    share get the same threads, so together they don't use more. Only Linux can do this."""
    if cpu_share() < 1 and hasattr(os, "sched_setaffinity"):
        allowed = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, allowed[: cpu_threads()])
