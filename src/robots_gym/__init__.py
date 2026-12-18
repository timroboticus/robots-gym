"""Gymnasium environments for robots built from real parts."""

import gymnasium

from robots_gym.config import ROVER_PI, WorldConfig
from robots_gym.env import RobotEnv, RobotVectorEnv, view
from robots_gym.task import GoalTask, Signals, StepResult, Task, estimated_goal

__version__ = "0.1.0"
__all__ = [
    "ROVER_PI",
    "GoalTask",
    "RobotEnv",
    "RobotVectorEnv",
    "Signals",
    "StepResult",
    "Task",
    "WorldConfig",
    "estimated_goal",
    "view",
]

gymnasium.register(
    id="robots/Goal-v0",
    entry_point="robots_gym.env:RobotEnv",
    vector_entry_point="robots_gym.env:RobotVectorEnv",
)
