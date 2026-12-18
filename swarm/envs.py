"""Standard RL environment wrappers over the `GridSwarm` 2D simulator.

- `DroneNavEnv`: Single-drone Gymnasium environment (Stable-Baselines3 compatible).
- `SwarmParallelEnv`: Multi-agent PettingZoo `ParallelEnv` exposing local per-drone
  observations and a global `state()` vector for centralized critics (CTDE / MAPPO).
"""

from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from . import scenarios
from .core import N_ACTIONS, GridSwarm, ScenarioConfig


def _resolve(scenario: str | ScenarioConfig) -> ScenarioConfig:
    return scenarios.get(scenario) if isinstance(scenario, str) else scenario


class DroneNavEnv(gym.Env):
    """Single-drone 2D navigation environment with static/dynamic obstacles and optional sensor noise."""

    metadata: ClassVar[dict[str, list[str]]] = {"render_modes": ["ansi"]}

    def __init__(self, scenario: str | ScenarioConfig = "estatico", render_mode: str | None = None) -> None:
        super().__init__()
        cfg = _resolve(scenario)
        if cfg.n_agents != 1:
            cfg = cfg.with_(n_agents=1)
        self.cfg = cfg
        self.render_mode = render_mode
        self.sim = GridSwarm(cfg)
        self.action_space = spaces.Discrete(N_ACTIONS)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(cfg.obs_dim,), dtype=np.float32)

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self.sim.seed(seed)
        self.sim.reset()
        return self.sim.observe(0), self._info()

    def _info(self, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        info: dict[str, Any] = {
            "collisions": int(self.sim.collisions[0]),
            "success": bool(self.sim.reached[0]),
            "steps": self.sim.t,
            "path_len": int(self.sim.path_len[0]),
            "est_error": float(np.linalg.norm(self.sim.est[0] - self.sim.pos[0])),
        }
        if extra:
            info.update(extra)
        return info

    def step(self, action: int | np.integer) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        rewards, _ = self.sim.step([int(action)])
        terminated = self.sim.all_reached
        truncated = (not terminated) and self.sim.timeout
        return self.sim.observe(0), float(rewards[0]), terminated, truncated, self._info()

    def render(self) -> str | None:
        if self.render_mode == "ansi":
            return self.sim.render_text()
        return None


class SwarmParallelEnv(ParallelEnv):
    """Multi-agent drone swarm environment (PettingZoo Parallel API).

    Drones that reach their goal remain in place (as in a drone light show) and stay
    in `agents` with ignored actions until the episode ends, simplifying fixed-size
    MAPPO training.
    """

    metadata: ClassVar[dict[str, Any]] = {"render_modes": ["ansi"], "name": "drone_swarm_v1"}

    def __init__(
        self,
        scenario: str | ScenarioConfig = "colaborativo",
        render_mode: str | None = None,
        seed: int | None = None,
    ) -> None:
        self.cfg = _resolve(scenario)
        self.sim = GridSwarm(self.cfg, seed=seed)
        self.possible_agents = [f"dron_{i}" for i in range(self.cfg.n_agents)]
        self.agents: list[str] = []
        self.render_mode = render_mode
        self._obs_space = spaces.Box(-np.inf, np.inf, shape=(self.cfg.obs_dim,), dtype=np.float32)
        self._act_space = spaces.Discrete(N_ACTIONS)

    def observation_space(self, agent: str) -> spaces.Box:
        return self._obs_space

    def action_space(self, agent: str) -> spaces.Discrete:
        return self._act_space

    @property
    def state_space(self) -> spaces.Box:
        return spaces.Box(-np.inf, np.inf, shape=(self.cfg.state_dim,), dtype=np.float32)

    def state(self) -> np.ndarray:
        return self.sim.global_state()

    def _obs(self) -> dict[str, np.ndarray]:
        return {a: self.sim.observe(i) for i, a in enumerate(self.possible_agents)}

    def _infos(self) -> dict[str, dict[str, Any]]:
        return {
            a: {"collisions": int(self.sim.collisions[i]), "reached": bool(self.sim.reached[i])}
            for i, a in enumerate(self.possible_agents)
        }

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
        if seed is not None:
            self.sim.seed(seed)
        self.sim.reset()
        self.agents = list(self.possible_agents)
        return self._obs(), self._infos()

    def step(
        self,
        actions: dict[str, int | np.integer],
    ) -> tuple[
        dict[str, np.ndarray],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, dict[str, Any]],
    ]:
        acts = [int(actions.get(a, 0)) for a in self.possible_agents]
        rewards, _ = self.sim.step(acts)
        done = self.sim.all_reached
        trunc = (not done) and self.sim.timeout
        obs = self._obs()
        rew = {a: float(rewards[i]) for i, a in enumerate(self.possible_agents)}
        terms = {a: done for a in self.possible_agents}
        truncs = {a: trunc for a in self.possible_agents}
        infos = self._infos()
        if done or trunc:
            self.agents = []
        return obs, rew, terms, truncs, infos

    def render(self) -> str | None:
        if self.render_mode == "ansi":
            return self.sim.render_text()
        return None
