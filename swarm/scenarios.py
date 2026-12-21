"""Escenarios experimentales (Cap. 5 de la tesis).

- estatico: un dron, obstáculos fijos.
- dinamico: un dron, obstáculos fijos + obstáculos que se mueven.
- ruido_gps / ruido_kalman: escenario dinámico con sensores ruidosos (H3).
- colaborativo: 4 drones con metas aleatorias y obstáculos dinámicos.
- show_luces: 6 drones que despegan de una base y forman una V (caso de estudio).
- no_visto_*: escenarios que no se usan en entrenamiento (H4).
"""
from collections.abc import Callable

import numpy as np

from .core import RewardConfig, ScenarioConfig
from .sensors import SensorConfig

GPS_SIGMA = 1.0  # desvío estándar del GPS, en celdas
LIDAR_FLIP = 0.05

SCENARIOS: dict[str, ScenarioConfig] = {
    "estatico": ScenarioConfig(name="estatico", size=10, n_static=18, n_dynamic=0, max_steps=60),
    "dinamico": ScenarioConfig(name="dinamico", size=10, n_static=12, n_dynamic=8, max_steps=60),
    "ruido_gps": ScenarioConfig(
        name="ruido_gps", size=10, n_static=12, n_dynamic=8, max_steps=60,
        sensor=SensorConfig(mode="gps", gps_sigma=GPS_SIGMA, lidar_flip_prob=LIDAR_FLIP),
    ),
    "ruido_kalman": ScenarioConfig(
        name="ruido_kalman", size=10, n_static=12, n_dynamic=8, max_steps=60,
        sensor=SensorConfig(mode="kalman", gps_sigma=GPS_SIGMA, odom_sigma=0.1, lidar_flip_prob=LIDAR_FLIP),
    ),
    # --- Escenarios no vistos (generalización, H4) ---
    "no_visto_grande": ScenarioConfig(name="no_visto_grande", size=16, n_static=45, n_dynamic=16, max_steps=120),
    "no_visto_muros": ScenarioConfig(name="no_visto_muros", size=12, layout="muros", n_static=6, n_dynamic=4, max_steps=100),
    "no_visto_rapido": ScenarioConfig(
        name="no_visto_rapido", size=10, n_static=12, n_dynamic=12, move_prob=1.0, turn_prob=0.4, max_steps=60
    ),
    # --- Multiagente ---
    "colaborativo": ScenarioConfig(
        name="colaborativo", size=12, n_agents=4, n_static=14, n_dynamic=6, max_steps=60,
        formation="aleatoria", min_goal_frac=0.5, reward=RewardConfig(sharing=0.5),
    ),
    "show_luces": ScenarioConfig(
        name="show_luces", size=12, n_agents=6, n_static=8, n_dynamic=4, max_steps=60,
        formation="v", min_goal_frac=0.3, start_zone="base", reward=RewardConfig(sharing=0.5),
    ),
    "no_visto_enjambre": ScenarioConfig(
        name="no_visto_enjambre", size=12, n_agents=4, n_static=18, n_dynamic=8, move_prob=0.9, max_steps=70,
        formation="cuadrado", min_goal_frac=0.3, reward=RewardConfig(sharing=0.5),
    ),
}

SINGLE_TRAIN = ["estatico", "dinamico"]
SINGLE_UNSEEN = ["no_visto_grande", "no_visto_muros", "no_visto_rapido"]
MULTI_TRAIN = ["colaborativo", "show_luces"]
MULTI_UNSEEN = ["no_visto_enjambre"]


def get(name: str) -> ScenarioConfig:
    if name not in SCENARIOS:
        raise KeyError(f"Escenario desconocido '{name}'. Opciones: {sorted(SCENARIOS)}")
    return SCENARIOS[name]


# --- Escalado del enjambre (no se usan en entrenamiento) ---
SCENARIOS["escala_8"] = ScenarioConfig(
    name="escala_8", size=16, n_agents=8, n_static=24, n_dynamic=10, max_steps=90,
    formation="aleatoria", min_goal_frac=0.5, reward=RewardConfig(sharing=0.5),
)
SCENARIOS["escala_16"] = ScenarioConfig(
    name="escala_16", size=20, n_agents=16, n_static=38, n_dynamic=16, max_steps=110,
    formation="aleatoria", min_goal_frac=0.35, reward=RewardConfig(sharing=0.5),
)
SCALE = ["colaborativo", "escala_8", "escala_16"]


def curriculum_sampler(
    base: ScenarioConfig, max_agents: int = 6, ramp: float = 0.6, base_start: bool = False
) -> Callable[[np.random.Generator, float], ScenarioConfig]:
    """Currículum con escenarios variados para el enjambre (H4).

    En cada episodio sortea la cantidad de drones, los obstáculos, la formación de las metas y
    la zona de despegue. La cantidad máxima de drones crece de 2 a `max_agents` durante la
    primera fracción `ramp` del entrenamiento (de fácil a difícil). Nunca usa las formaciones en
    V ni en cuadrado, para que show_luces y no_visto_enjambre sigan siendo escenarios no vistos.
    Con `base_start=True` también sortea el despegue desde una base (filas inferiores).
    """

    def sample(rng: np.random.Generator, progress: float) -> ScenarioConfig:
        n_hi = 2 + int(round((max_agents - 2) * min(1.0, progress / ramp)))
        n = int(rng.integers(2, n_hi + 1))
        # A 2-cell-spaced line of n drones spans 2 * (n - 1) cells; only sample it when it fits the grid
        formations = ["aleatoria", "linea"] if 2 * (n - 1) < base.size else ["aleatoria"]
        return base.with_(
            name="curriculum", n_agents=n,
            n_static=int(rng.integers(6, 17)), n_dynamic=int(rng.integers(2, 9)),
            move_prob=float(rng.uniform(0.5, 0.9)),
            formation=str(rng.choice(formations)),
            start_zone=str(rng.choice(["aleatoria", "base"])) if base_start else "aleatoria",
            min_goal_frac=float(rng.uniform(0.3, 0.6)),
        )

    return sample
