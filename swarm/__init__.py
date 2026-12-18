"""Deep Reinforcement Learning framework for autonomous drone swarm path planning.

Exports the lightweight core simulator, Gymnasium/PettingZoo environments,
A* planner, and scenario registry without eagerly importing PyTorch.
"""

from . import scenarios
from .astar import AStarAgent, astar
from .core import (
    ACTIONS,
    DYNAMICS,
    EXOGENOUS_DYNAMICS,
    LEGACY_DYNAMICS,
    N_ACTIONS,
    SYMMETRIC_DYNAMICS,
    GridSwarm,
    RewardConfig,
    ScenarioConfig,
    bfs_distances,
)
from .envs import DroneNavEnv, SwarmParallelEnv
from .sensors import KalmanFilter2D, PositionSensor, SensorConfig

__all__ = [
    "ACTIONS",
    "DYNAMICS",
    "EXOGENOUS_DYNAMICS",
    "LEGACY_DYNAMICS",
    "N_ACTIONS",
    "SYMMETRIC_DYNAMICS",
    "AStarAgent",
    "DroneNavEnv",
    "GridSwarm",
    "KalmanFilter2D",
    "PositionSensor",
    "RewardConfig",
    "ScenarioConfig",
    "SensorConfig",
    "SwarmParallelEnv",
    "astar",
    "bfs_distances",
    "scenarios",
]
