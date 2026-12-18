"""Entorno original del Trabajo Final (versión mínima de un solo dron).

Se conserva por compatibilidad con el Anexo 7.13 de la tesis. Los experimentos
nuevos usan `swarm.envs.DroneNavEnv` (un dron) y `swarm.envs.SwarmParallelEnv`
(enjambre multiagente).
"""
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces


class DroneSwarmEnv(gym.Env):
    metadata: ClassVar[dict[str, list[str]]] = {"render_modes": []}

    def __init__(self, max_steps: int = 100):
        super().__init__()
        self.grid_size = 10
        self.max_steps = max_steps
        # Acción: 0: Arriba, 1: Abajo, 2: Izquierda, 3: Derecha
        self.action_space = spaces.Discrete(4)
        # Observación: posición [x, y] del dron
        self.observation_space = spaces.Box(
            low=0, high=self.grid_size - 1, shape=(2,), dtype=np.float32
        )
        self.goal = np.array([9, 9])  # Meta
        self.obstacle = np.array([5, 5])  # Obstáculo estático
        self.state = np.array([0, 0])
        self.steps = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.state = np.array([0, 0])
        self.steps = 0
        return self.state.astype(np.float32), {}

    def step(self, action):
        self.steps += 1
        if action == 0 and self.state[1] < self.grid_size - 1:
            self.state[1] += 1
        elif action == 1 and self.state[1] > 0:
            self.state[1] -= 1
        elif action == 2 and self.state[0] > 0:
            self.state[0] -= 1
        elif action == 3 and self.state[0] < self.grid_size - 1:
            self.state[0] += 1

        terminated = bool(np.array_equal(self.state, self.goal))
        if terminated:
            reward = 100.0  # Éxito: meta alcanzada
        elif np.array_equal(self.state, self.obstacle):
            reward = -50.0  # Penalización: choque con obstáculo
            terminated = True
        else:
            reward = -1.0  # Penalización por tiempo/paso
        truncated = self.steps >= self.max_steps
        return self.state.astype(np.float32), reward, terminated, truncated, {}
