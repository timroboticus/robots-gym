from pathlib import Path

import numpy as np
import pytest

from robots_gym import OPEN_DUCK_MINI, ROVER_PI, WorldConfig
from robots_gym._sim import VecSim

EXAMPLES = Path(__file__).parents[1] / "examples" / "variants"


def signals(world: WorldConfig) -> list[dict[str, np.ndarray]]:
    sim = VecSim(world.build(), [3, 4, 5])
    seen = [sim.signals()]
    for _ in range(20):
        sim.step(np.full((3, 2), 0.6, np.float32))
        seen.append(sim.signals())
    sim.reset([(0, 9), (2, 11)])
    return seen + [sim.signals()]


def test_variants_that_change_nothing_give_the_same_bits(tmp_path: Path) -> None:
    same = tmp_path / "same.ron"
    same.write_text(
        '(count: 4, choices: [(name: "plate", options: '
        '[(name: "abs", set: {"base.chassis_material": "abs"})])])'
    )
    plain, varied = (
        signals(WorldConfig(obstacles=3)),
        signals(WorldConfig(obstacles=3, variants=same)),
    )
    for a, b in zip(plain, varied, strict=True):
        for name in a:
            np.testing.assert_array_equal(a[name], b[name], err_msg=name)


@pytest.mark.parametrize(
    ("robot", "file"),
    [(ROVER_PI, "rover_pi.ron"), (OPEN_DUCK_MINI, "open-duck-mini.ron")],
)
def test_every_variant_is_checked_and_the_good_ones_export(
    robot: Path, file: str, capsys: pytest.CaptureFixture[str]
) -> None:
    config = WorldConfig(
        robot=robot, obstacles=0, picture_px=None, variants=EXAMPLES / file
    ).build()
    kept, dropped = config.variants, config.dropped_variants
    assert len(kept) + len(dropped) == 50
    assert kept and dropped
    with capsys.disabled():
        print(f"\n{file}: {len(kept)} kept, {len(dropped)} dropped")
        for label, reason in dropped:
            print(f"  {label}: {reason}")
    if robot == OPEN_DUCK_MINI:
        mujoco = pytest.importorskip("mujoco")
        for i in range(len(kept)):
            mujoco.MjModel.from_xml_string(config.practice(variant=i)["mjcf"])
    sim = VecSim(config, list(range(8)))
    sim.step(np.zeros((8, config.action_size), np.float32))
