import json
import os
import struct
import zlib
from pathlib import Path
from typing import Any

import gymnasium
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from robots_gym import (
    HUMANOID,
    ROVER_CAM,
    ROVER_VISION,
    FindTask,
    GeneratedRoom,
    GoalTask,
    ObjectTask,
    RobotVectorEnv,
    Signals,
    StepResult,
    WorldConfig,
    estimated_goal,
)
from robots_gym._sim import VecSim
from robots_gym.config import bodies_folder
from robots_gym.task import Array


def rollout(threads: int, steps: int = 60) -> list[Any]:
    env = RobotVectorEnv(4, threads=threads)
    observations = [env.reset(seed=1)[0]]
    rng = np.random.default_rng(0)
    for _ in range(steps):
        observations.append(env.step(rng.uniform(-1, 1, (4, 2)))[0])
    return observations


def test_follows_the_gymnasium_api() -> None:
    check_env(gymnasium.make("robots/Goal-v0").unwrapped, skip_render_check=True)


def test_same_seed_same_rollout_on_any_number_of_threads() -> None:
    np.testing.assert_array_equal(rollout(1), rollout(4))


def test_reused_world_matches_a_fresh_one() -> None:
    def episode(env: RobotVectorEnv) -> list[Any]:
        observations = [env.reset(seed=1, options={"episode_seeds": [7]})[0]]
        return observations + [env.step([[0.5, 0.2]])[0] for _ in range(40)]

    reused = RobotVectorEnv(1)
    reused.reset(seed=3)
    reused.step([[1.0, -0.5]])
    np.testing.assert_array_equal(episode(RobotVectorEnv(1)), episode(reused))


STORM = WorldConfig(wind_mps=(8.0, 12.0), visibility_m=(5.0, 10.0), floor_friction=(0.3, 0.5))


def weathered(world: WorldConfig, threads: int = 1, *, reused: bool = False) -> list[Signals]:
    """What four robots measure for 2 s."""
    sim = VecSim(world.build(), [1, 2, 3, 4] if reused else [7, 8, 9, 10], threads)
    if reused:
        sim.step(np.ones((4, 2), np.float32))
        sim.reset(list(enumerate([7, 8, 9, 10])))
    signals = [sim.signals()]
    for _ in range(40):
        sim.step(np.tile(np.array([0.5, 0.2], np.float32), (4, 1)))
        signals.append(sim.signals())
    return signals


def test_weather_changes_nothing_else_about_a_seed() -> None:
    calm, windy = weathered(WorldConfig())[0], weathered(STORM)[0]
    for name in ("goal", "battery_soc"):
        np.testing.assert_array_equal(calm[name], windy[name])
    assert calm["true_wind_mps"].shape == (4, 0)
    wind = np.linalg.norm(windy["true_wind_mps"], axis=1)
    assert windy["true_wind_mps"].shape == (4, 2)
    assert (wind > 2).all()


def test_weather_is_the_same_on_any_number_of_threads_and_in_reused_worlds() -> None:
    fresh = weathered(STORM)
    np.testing.assert_equal(fresh, weathered(STORM, threads=4))
    np.testing.assert_equal(fresh, weathered(STORM, reused=True))


IMPERFECT = WorldConfig(
    bounce=True, sensor_bias=True, bus_drop_rate=0.01, gear_play=True, lens_dust=True
)


def test_imperfections_change_nothing_else_about_a_seed() -> None:
    perfect, imperfect = weathered(WorldConfig())[0], weathered(IMPERFECT)
    for name in ("goal", "battery_soc"):
        np.testing.assert_array_equal(perfect[name], imperfect[0][name])
    np.testing.assert_equal(imperfect, weathered(IMPERFECT, threads=4))
    with pytest.raises(ValueError, match="bus_drop_rate"):
        WorldConfig(bus_drop_rate=1.0).build()


def test_impossible_weather_is_an_error() -> None:
    for world in (
        WorldConfig(wind_mps=(0.0, 40.0)),
        WorldConfig(wind_gusts=1.0),
        WorldConfig(visibility_m=(0.5, 5.0)),
        WorldConfig(floor_friction=(0.5, 0.3)),
        WorldConfig(robot=HUMANOID, course=True, visibility_m=(5.0, 5.0)),
    ):
        with pytest.raises(ValueError, match="wind|visibility|friction"):
            world.build()


def test_impossible_goal_is_an_error() -> None:
    with pytest.raises(ValueError, match="no room for a goal"):
        RobotVectorEnv(1, WorldConfig(goal_distance_m=(9.0, 10.0))).reset(seed=0)
    with pytest.raises(ValueError, match="don't fit"):
        RobotVectorEnv(1, WorldConfig(arena_size_m=1.0)).reset(seed=0)


def test_a_broken_robot_file_is_named(tmp_path: Path) -> None:
    robot = tmp_path / "broken.ron"
    robot.write_text("(name: ")
    with pytest.raises(ValueError, match="broken.ron:1:"):
        WorldConfig(robot=robot).build()


def test_results_of_a_task_need_one_number_per_robot() -> None:
    class Wide(GoalTask):
        def step(self, signals: Signals, actions: Array) -> StepResult:
            result = super().step(signals, actions)
            result.terminated = signals["collided"] > 0
            return result

    env = RobotVectorEnv(2, task=Wide())
    env.reset(seed=0)
    with pytest.raises(ValueError, match=r"terminated with shape \(2, 1\)"):
        env.step(np.zeros((2, 2)))


def test_terrain_changes_nothing_else_about_a_seed_and_nothing_is_inside_it() -> None:
    flat, rough = weathered(WorldConfig())[0], weathered(WorldConfig(terrain=(1.0, 1.0)))[0]
    np.testing.assert_array_equal(flat["battery_soc"], rough["battery_soc"])
    env = RobotVectorEnv(4, WorldConfig(terrain=(1.0, 1.0)))
    signals = env.reset(seed=0)[1]["signals"]
    for _ in range(30):
        signals = env.step(np.tile([0.5, 0.0], (4, 1)))[4]["signals"]
    for i in range(4):
        assert env.penetrations(i) == []
    above = signals["true_position"][:, 1] - signals["true_ground_m"][:, 0]
    assert (above > 0.0).all() and (above < 0.2).all(), above


def test_drives_straight_and_knows_where_it_is() -> None:
    env = RobotVectorEnv(8, WorldConfig(obstacles=0, arena_size_m=8.0))
    start = env.reset(seed=0)[1]["signals"]["true_position"]
    signals = {}
    for _ in range(40):
        signals = env.step(np.tile([0.6, 0.0], (8, 1)))[4]["signals"]
    moved = np.linalg.norm(signals["true_position"] - start, axis=1)
    assert (moved > 0.6).all(), moved
    error = signals["odometry"][:, :2] - signals["true_position"][:, [0, 2]]
    assert np.abs(error).max() < 0.1


def test_steering_towards_the_goal_reaches_it() -> None:
    env = RobotVectorEnv(16, WorldConfig(obstacles=0))
    signals = env.reset(seed=0)[1]["signals"]
    reached = np.zeros(16, bool)
    for _ in range(400):
        _, bearing = estimated_goal(signals)
        throttle = np.where(np.abs(bearing) < 0.5, 0.6, 0.0)
        info = env.step(np.column_stack([throttle, np.clip(-2 * bearing, -1, 1)]))[4]
        signals = info["signals"]
        reached |= info["outcome"]["success"]
    assert reached.mean() > 0.9


def test_bigger_model_runs_hotter_and_slower() -> None:
    def computer(macs: float) -> tuple[float, float]:
        env = RobotVectorEnv(1, WorldConfig(macs=macs, ambient_c=(25, 25)))
        env.reset(seed=0)
        signals = env.step(np.zeros((1, 2)))[4]["signals"]
        return float(signals["computer_c"][0, 0]), float(signals["computer_latency_s"][0, 0])

    small, large = computer(1e4), computer(1e9)
    assert large[0] > small[0] + 10
    assert large[1] > 0.1 > 0.01 > small[1]


CAMERA_WORLD = WorldConfig(robot=ROVER_CAM, marker=True, lighting=("office", "dark"))


def test_pictures_are_the_same_for_any_batch_and_number_of_threads() -> None:
    def pictures(num_envs: int, threads: int) -> list[np.ndarray]:
        env = RobotVectorEnv(num_envs, CAMERA_WORLD, FindTask(), threads=threads)
        options = {"episode_seeds": list(range(num_envs))}
        seen = [env.reset(options=options)[0]]
        seen += [env.step(np.tile([0.5, 0.4, 1.0], (num_envs, 1)))[0] for _ in range(8)]
        return [o["image"][:2] for o in seen if isinstance(o, dict)]

    two, four = pictures(2, 1), pictures(4, 4)
    assert len(two) == 9
    np.testing.assert_array_equal(two, four)
    assert (two[0] != two[-1]).any()


def test_headlight_lights_up_the_dark_and_uses_the_battery() -> None:
    def run(headlight: float) -> tuple[float, float]:
        world = WorldConfig(robot=ROVER_CAM, marker=True, lighting=("dark",))
        env = RobotVectorEnv(2, world, FindTask())
        observation, info = env.reset(seed=0)
        for _ in range(15):
            observation, _, _, _, info = env.step(np.tile([0.0, 0.0, headlight], (2, 1)))
        assert isinstance(observation, dict)
        return float(observation["image"].mean()), float(info["signals"]["battery_soc"][0, 0])

    (dark, rested), (bright, used) = run(-1.0), run(1.0)
    assert bright > 2.0 * dark
    assert used < rested


def write_objects(folder: Path) -> None:
    """A single kind of object, a pyramid, and a grey floor."""
    corners = np.array([[-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1], [0, 2, 0]], np.float32) / 5
    triangles = np.array([0, 1, 2, 0, 2, 3, 0, 4, 1, 1, 4, 2, 2, 4, 3, 3, 4, 0], np.uint32)
    normals = np.tile(np.array([0, 1, 0], np.float32), (5, 1))
    arrays = [corners, normals, np.zeros((5, 2), np.float32), triangles]
    starts = np.cumsum([0] + [a.nbytes for a in arrays]).tolist()
    kinds = [(5126, 5, "VEC3"), (5126, 5, "VEC3"), (5126, 5, "VEC2"), (5125, 18, "SCALAR")]
    looks = {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}
    gltf = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": starts[-1]}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": s, "byteLength": a.nbytes}
            for s, a in zip(starts, arrays, strict=False)
        ],
        "accessors": [
            {"bufferView": i, "componentType": kind, "count": count, "type": shape}
            for i, (kind, count, shape) in enumerate(kinds)
        ],
        "materials": [{}],
        "meshes": [
            {"primitives": [{"attributes": looks, "indices": 3, "material": 0}]},
            {"primitives": [{"attributes": {"POSITION": 0}, "mode": 0}]},
        ],
    }
    for accessor in gltf["accessors"][:1]:
        accessor |= {"min": corners.min(0).tolist(), "max": corners.max(0).tolist()}
    text = json.dumps(gltf).encode()
    text += b" " * (-len(text) % 4)
    data = b"".join(a.tobytes() for a in arrays)
    glb = struct.pack("<III", 0x46546C67, 2, 28 + len(text) + len(data))
    glb += struct.pack("<II", len(text), 0x4E4F534A) + text
    glb += struct.pack("<II", len(data), 0x004E4942) + data
    (folder / "pyramid.glb").write_bytes(glb)

    def chunk(kind: bytes, content: bytes) -> bytes:
        check = struct.pack(">I", zlib.crc32(kind + content))
        return struct.pack(">I", len(content)) + kind + content + check

    rows = (b"\0" + b"\x80" * 1024) * 1024
    png = chunk(b"IHDR", struct.pack(">IIBBBBB", 1024, 1024, 8, 0, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")
    (folder / "floor.png").write_bytes(b"\x89PNG\r\n\x1a\n" + png)
    (folder / "index.ron").write_text(
        '(objects: [(id: "pyramid", class: "pyramid", mass_kg: 1.0, place: Floor, source: "", '
        'credit: "", license: "")], floors: [("floor.png", 1.0)])'
    )


def test_furnished_room_says_which_picture_the_vision_model_has_seen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_objects(tmp_path)
    monkeypatch.setenv("ROBOTS_OBJECTS", str(tmp_path))
    world = WorldConfig(
        robot=ROVER_VISION, furnished=True, target="pyramid", picture_px=(64, 36), vision_s=0.067
    )
    env = RobotVectorEnv(1, world, ObjectTask())
    _, info = env.reset(seed=0)
    assert info["signals"]["true_distance_m"][0, 0] > 0
    observation = {}
    for _ in range(20):
        observation = env.step(np.zeros((1, 3)))[0]
    assert observation["image"].any()
    assert 0 < observation["seen"][0, 0] < observation["picture"][0, 0]


@pytest.mark.skipif(
    not (bodies_folder() / "humanoid").exists(),
    reason="needs python -m robots_gym.get humanoid",
)
def test_humanoid_walks_where_it_is_told() -> None:
    world = WorldConfig(robot=HUMANOID, arena_size_m=20.0, obstacles=0)
    sim = VecSim(world.build(), [1, 2, 3])
    start = sim.signals()
    for _ in range(10 * world.control_hz):
        sim.step(
            np.array([[0.8, 0, 0], [0, 0, 0], [0, 1, 0]], np.float32)
            @ np.eye(3, 6, dtype=np.float32)
        )
    end = sim.signals()
    walked = np.linalg.norm(end["true_position"] - start["true_position"], axis=1)
    assert (end["true_up"] > 0.9).all()
    assert 5.0 < walked[0] < 8.0
    assert walked[1] < 0.1
    assert walked[2] < 1.0


@pytest.mark.skipif(
    not (bodies_folder() / "humanoid").exists(),
    reason="needs python -m robots_gym.get humanoid",
)
def test_humanoid_turns_its_head() -> None:
    world = WorldConfig(robot=HUMANOID, obstacles=0, picture_px=None)
    sim = VecSim(world.build(), [1, 1, 1])
    sides = np.zeros((3, 6), np.float32)
    sides[:, 4] = [0, -1, 1]
    for _ in range(2 * world.control_hz):
        sim.step(sides)
    signals = sim.signals()
    pan = signals["joint_angles_rad"][:, -2]
    assert np.allclose(pan, [0, 1.57, -1.57], atol=0.1)
    ahead, left, right = signals["depth_m"]
    assert not np.array_equal(ahead, left, equal_nan=True)
    assert not np.array_equal(left, right, equal_nan=True)


@pytest.mark.skipif(
    not (bodies_folder() / "humanoid").exists(),
    reason="needs python -m robots_gym.get humanoid",
)
def test_humanoid_opens_and_closes_its_hands() -> None:
    world = WorldConfig(robot=HUMANOID, obstacles=0, picture_px=None, hands=True)
    config = world.build()
    assert config.action_size == 29
    sim = VecSim(config, [1, 1])
    action = np.zeros((2, 29), np.float32)
    action[:, 6:8] = [[1, 1], [-1, -1]]
    for _ in range(world.control_hz):
        sim.step(action)
    width = sim.signals()["hand_width_m"]
    assert np.all(width[0] > 0.09) and np.all(width[1] < 0.02)
    hands = sim.signals()["true_hands_m"].reshape(2, 2, 3)
    assert np.all((hands[..., 1] > 0.1) & (hands[..., 1] < 0.4)), "they hang by its sides"


@pytest.mark.skipif(
    not (bodies_folder() / "humanoid").exists(),
    reason="needs python -m robots_gym.get humanoid",
)
def test_humanoid_keeps_its_camera_on_a_place() -> None:
    world = WorldConfig(robot=HUMANOID, obstacles=0, picture_px=None, hands=True)
    config = world.build()
    sim = VecSim(config, [1])
    action = np.zeros((1, config.action_size), np.float32)
    action[0, 25:29] = [1.0, 1.0, -1.0, -0.4]
    sim.step(action)
    first = sim.signals()
    heading = first["true_heading"][0, 0]
    ahead = np.array([-np.sin(heading), 0.0, -np.cos(heading)])
    right = np.array([np.cos(heading), 0.0, -np.sin(heading)])
    place = first["true_position"][0] + ahead + right + np.array([0.0, -0.4, 0.0])
    for _ in range(world.control_hz):
        sim.step(action)
    signals = sim.signals()
    eye = signals["true_position"][0] + np.array([0.0, 0.41, 0.0])
    way = (place - eye) / np.linalg.norm(place - eye)
    assert way @ signals["true_view"][0] > np.cos(np.radians(3))


@pytest.mark.skipif(
    not (bodies_folder() / "humanoid").exists(),
    reason="needs python -m robots_gym.get humanoid",
)
def test_humanoid_gets_up() -> None:
    world = WorldConfig(
        robot=HUMANOID, arena_size_m=20.0, obstacles=0, picture_px=None, fallen=True
    )
    sim = VecSim(world.build(), list(range(8)))
    modes = []
    for _ in range(15 * world.control_hz):
        sim.step(np.zeros((8, 6), np.float32))
        modes.append(sim.signals()["mode"][:, 0])
    assert (np.array(modes) == 2).any(axis=0).all(), "all have to get up"
    assert (sim.signals()["true_up"] > 0.9).sum() >= 7


@pytest.mark.skipif(
    not (bodies_folder() / "humanoid").exists(),
    reason="needs python -m robots_gym.get humanoid",
)
def test_humanoid_remembers_the_post_of_a_course() -> None:
    world = WorldConfig(robot=HUMANOID, arena_size_m=10.0, picture_px=None, course=True)
    sim = VecSim(world.build(), list(range(16)))
    for step in range(12 * world.control_hz):
        # Looks to all sides while it stands.
        action = np.zeros((16, 6), np.float32)
        action[:, 4] = np.sin(step / world.control_hz)
        action[:, 5] = 0.4
        sim.step(action)
    signals = sim.signals()
    right, far, _ = signals["tag"].T
    off = signals["goal"] - signals["true_position"][:, [0, 2]]
    heading = signals["true_heading"][:, 0]
    to = np.arctan2(-off[:, 0], -off[:, 1]) - heading
    wrong = np.abs((-right - to + np.pi) % (2 * np.pi) - np.pi)
    found = np.isfinite(far)
    assert found.sum() >= 3
    assert (wrong[found] < 0.2).all()
    assert (np.abs(far - np.linalg.norm(off, axis=1))[found] < 0.4).all()
    assert (signals["true_way_m"] > 2).all()


def test_refuses_actions_that_are_not_numbers() -> None:
    env = RobotVectorEnv(1)
    env.reset(seed=0)
    with pytest.raises(ValueError, match="NaN"):
        env.step([[np.nan, 0.0]])


@pytest.mark.skipif(
    not (bodies_folder() / "humanoid").exists() or "ROBOTS_OBJECTS" not in os.environ,
    reason="needs the humanoid and the objects with their rooms in $ROBOTS_OBJECTS",
)
def test_a_kitchen_from_its_recipe_has_counters_and_dirt() -> None:
    world = WorldConfig(
        robot=HUMANOID, furnished=True, room_type="kitchen", mess=2, robot_radius_m=0.3
    )
    room = GeneratedRoom(VecSim(world.build(), [0]))
    classes = {item.cls for item in room.items()}
    assert {"fridge", "sink"} <= classes
    assert any(item.belongs for item in room.items())
    assert room.dirt() and all(0 <= d.amount <= 1 for d in room.dirt())
