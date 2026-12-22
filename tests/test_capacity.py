import os
import subprocess
import sys

import pytest

from robots_gym import capacity


@pytest.mark.skipif(not hasattr(os, "sched_getaffinity"), reason="Linux only")
def test_a_process_keeps_to_its_share() -> None:
    code = "import os, robots_gym; print(len(os.sched_getaffinity(0)))"
    run = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "ROBOTS_CPU": "1%"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert int(run.stdout) == 1


def test_a_share_is_a_percentage(monkeypatch: pytest.MonkeyPatch) -> None:
    assert capacity.gpu_share() == 1
    monkeypatch.setenv("ROBOTS_GPU", "80")
    assert capacity.gpu_share() == 0.8
    monkeypatch.setenv("ROBOTS_GPU", "lots")
    with pytest.raises(ValueError, match="percentage from 1 to 100"):
        capacity.gpu_share()


@pytest.mark.skipif(not hasattr(os, "sched_getaffinity"), reason="Linux only")
def test_threads_are_those_the_process_may_use() -> None:
    code = "import os; os.sched_setaffinity(0, {0}); from robots_gym import capacity\n"
    code += "print(capacity.cpu_threads())"
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert int(run.stdout) == 1


def test_the_probe_finds_threads_and_memory() -> None:
    found = capacity.probe()
    assert found.threads >= 1
    assert 0 < found.ram_gb <= found.ram_total_gb
    assert found.card in (None, "nvidia", "amd", "intel", "apple")
    assert found.card_gb >= 0
