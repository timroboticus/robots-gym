"""Gymnasium environments for robots built from real parts."""

import gymnasium

from robots_gym._sim import LIGHTING, NINJA_STATIONS
from robots_gym.arm import ArmPolicy, PickRule, PickTask, ReachTask
from robots_gym.capacity import keep_to_share
from robots_gym.config import (
    HUMANOID,
    LEKIWI,
    OPEN_DUCK_MINI,
    ROVER_CAM,
    ROVER_PI,
    ROVER_VISION,
    SO101,
    WorldConfig,
)
from robots_gym.env import RobotEnv, RobotVectorEnv, view
from robots_gym.fetch import FetchSeenRule, View, lekiwi_cameras
from robots_gym.lekiwi import FetchRule, FetchTask
from robots_gym.life import LifeMeter, PartLife
from robots_gym.ninja import LaneRule, full_speeds
from robots_gym.record import Episode, Recorder, Replayed
from robots_gym.rooms import ROOM_TYPES, GeneratedRoom
from robots_gym.task import (
    FindTask,
    GoalTask,
    ObjectTask,
    Observation,
    Signals,
    StepResult,
    Task,
    estimated_goal,
)

__version__ = "0.11.0"
keep_to_share()
__all__ = [
    "HUMANOID",
    "LEKIWI",
    "LIGHTING",
    "NINJA_STATIONS",
    "OPEN_DUCK_MINI",
    "ROOM_TYPES",
    "ROVER_CAM",
    "ROVER_PI",
    "ROVER_VISION",
    "SO101",
    "ArmPolicy",
    "Episode",
    "FetchRule",
    "FetchSeenRule",
    "FetchTask",
    "FindTask",
    "GeneratedRoom",
    "GoalTask",
    "LaneRule",
    "LifeMeter",
    "ObjectTask",
    "Observation",
    "PartLife",
    "PickRule",
    "PickTask",
    "ReachTask",
    "Recorder",
    "Replayed",
    "RobotEnv",
    "RobotVectorEnv",
    "Signals",
    "StepResult",
    "Task",
    "View",
    "WorldConfig",
    "estimated_goal",
    "full_speeds",
    "lekiwi_cameras",
    "view",
]

gymnasium.register(
    id="robots/Goal-v0",
    entry_point="robots_gym.env:RobotEnv",
    vector_entry_point="robots_gym.env:RobotVectorEnv",
)
