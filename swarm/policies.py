"""Checkpoint catalog and policy adapters for PPO, MAPPO/IPPO, A*, and random baselines."""

from pathlib import Path
from typing import Any

import numpy as np

from . import scenarios
from .astar import AStarAgent
from .core import N_ACTIONS, GridSwarm, ScenarioConfig
from .utils import MODELS_DIR

# Checkpoint mapping per scenario. Unseen ("no_visto_*") scenarios evaluate zero-shot transfer.
SINGLE_MODEL = {
    "estatico": "ppo_estatico_s0",
    "dinamico": "ppo_dinamico_s0",
    "ruido_gps": "ppo_ruido_gps_s0",
    "ruido_kalman": "ppo_ruido_kalman_s0",
    "no_visto_grande": "ppo_dinamico_s0",
    "no_visto_muros": "ppo_dinamico_s0",
    "no_visto_rapido": "ppo_dinamico_s0",
}
MULTI_MODEL = {s: "colaborativo_s0" for s in ["colaborativo", "show_luces", "no_visto_enjambre"]}
# "+ mapa" variant (appends 4-direction static-map BFS route hint to the observation)
SINGLE_MAPA = {
    "estatico": "ppo_mapa_dinamico_s0",  # zero-shot from 'dinamico'
    "dinamico": "ppo_mapa_dinamico_s0",
    "ruido_gps": "ppo_mapa_ruido_gps_s0",
    "ruido_kalman": "ppo_mapa_ruido_kalman_s0",
    "no_visto_grande": "ppo_mapa_dinamico_s0",
    "no_visto_muros": "ppo_mapa_dinamico_s0",
    "no_visto_rapido": "ppo_mapa_dinamico_s0",
}
MULTI_MAPA = {
    "colaborativo": "mappo_mapa_colaborativo_s0",
    "show_luces": "mappo_mapa_show_luces_s0",
    "no_visto_enjambre": "mappo_mapa_colaborativo_s0",
}
WEB_POLICIES = (
    ("dinamico", "ppo", "PPO (entrenado en dinámico)"),
    ("dinamico", "ppo_mapa", "PPO + mapa (entrenado en dinámico)"),
    ("ruido_kalman", "ppo", "PPO (entrenado con ruido + Kalman)"),
    ("ruido_gps", "ppo_mapa", "PPO + mapa (entrenado con GPS ruidoso)"),
    ("colaborativo", "mappo", "MAPPO (entrenado en colaborativo)"),
    ("colaborativo", "mappo_mapa", "MAPPO + mapa (entrenado en colaborativo)"),
    ("show_luces", "mappo", "MAPPO (entrenado en el show de luces)"),
    ("show_luces", "mappo_mapa", "MAPPO + mapa (entrenado en el show de luces)"),
    ("colaborativo", "mappo_mapa_tiempo", "MAPPO + mapa + recompensa por tiempo (colaborativo)"),
    ("colaborativo", "mappo_mapa_tiempo10", "MAPPO + mapa + recompensa por tiempo fuerte (colaborativo)"),
    ("colaborativo", "mappo_mapa_com_tiempo", "MAPPO + mapa + comunicación + tiempo (colaborativo)"),
)
WEB_POLICY_CHECKPOINTS = {
    "mappo_mapa_tiempo": "mappo_mapa_tiempo_colaborativo_s0.pt",
    "mappo_mapa_tiempo10": "mappo_mapa_tiempo10_colaborativo_s0.pt",
    "mappo_mapa_com_tiempo": "mappo_mapa_com_tiempo_colaborativo_s0.pt",
}

LABELS = {
    "ppo": "PPO (DRL)",
    "mappo": "MAPPO (DRL, CTDE)",
    "ippo": "IPPO (DRL, sin crítico central)",
    "ppo_mapa": "PPO + mapa (DRL)",
    "mappo_mapa": "MAPPO + mapa (DRL, CTDE)",
    "mappo_transferido": "MAPPO entrenado en 'colaborativo'",
    "mappo_mapa_transferido": "MAPPO + mapa entrenado en 'colaborativo'",
    "ppo_sensor_cruzado": "PPO entrenado con el otro sensor",
    "ppo_mapa_sensor_cruzado": "PPO + mapa entrenado con el otro sensor",
    "astar": "A* reactivo (estado global privilegiado)",
    "astar_fijo": "A* plan fijo (mapa estático)",
    "aleatorio": "Aleatorio",
}


class SB3Policy:
    """Adapter around a Stable-Baselines3 PPO checkpoint."""

    def __init__(self, path: str | Path, deterministic: bool = False) -> None:
        from stable_baselines3 import PPO

        self.model = PPO.load(str(path), device="cpu")
        self.deterministic = deterministic
        obs_shape = self.model.observation_space.shape
        assert obs_shape is not None
        self.obs_len = obs_shape[0]
        self.memory = "_sinmem" not in Path(path).name  # ablation: checkpoint trained without visit memory

    def reset(self) -> None:
        pass

    def act_all(self, sim: GridSwarm) -> np.ndarray:
        return self.predict_actions(self.observe_all(sim))

    def observe_all(self, sim: GridSwarm) -> np.ndarray:
        hint = self.obs_len > sim.cfg.with_(global_hint=False, comm=False).obs_dim  # "+ mapa" checkpoint
        return np.stack([sim.observe(i, hint=hint, comm=False, memory=self.memory) for i in range(sim.n)])

    def predict_actions(self, obs: np.ndarray) -> np.ndarray:
        a, _ = self.model.predict(obs, deterministic=self.deterministic)
        return np.asarray(a).reshape(len(obs))


class RandomPolicy:
    """Uniform random action baseline."""

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)

    def reset(self) -> None:
        pass

    def act_all(self, sim: GridSwarm) -> np.ndarray:
        return self.rng.integers(0, N_ACTIONS, size=sim.n)


def policy_matrix(scenario: str, *, historical: bool = False) -> dict[str, str | None]:
    """Return `{method: checkpoint_filename_or_None}` for a given scenario."""
    if scenario in SINGLE_MODEL:
        ppo = SINGLE_MODEL[scenario]
        if scenario == "estatico" and not historical:
            ppo = SINGLE_MODEL["dinamico"]
        models: dict[str, str | None] = {"ppo_mapa": SINGLE_MAPA[scenario] + ".zip", "ppo": ppo + ".zip"}
        if not historical and scenario in ("ruido_gps", "ruido_kalman"):
            other = "ruido_kalman" if scenario == "ruido_gps" else "ruido_gps"
            models.update(
                ppo_sensor_cruzado=SINGLE_MODEL[other] + ".zip",
                ppo_mapa_sensor_cruzado=SINGLE_MAPA[other] + ".zip",
            )
    else:
        base = MULTI_MODEL[scenario]
        models = {
            "mappo": f"mappo_{base}.pt",
            "ippo": f"ippo_{base}.pt",
            "mappo_mapa": MULTI_MAPA[scenario] + ".pt",
        }
        if scenario == "show_luces":
            models.update(
                mappo="mappo_show_luces_s0.pt",
                mappo_transferido=f"mappo_{base}.pt",
                mappo_mapa_transferido="mappo_mapa_colaborativo_s0.pt",
            )
    return {**models, "astar": None, "astar_fijo": None, "aleatorio": None}


def load_policy(method: str, checkpoint: str | None) -> Any:
    """Instantiate a policy adapter from a method name and optional checkpoint filename."""
    if checkpoint is not None:
        path = str(Path(MODELS_DIR) / checkpoint)
        if path.endswith(".zip"):
            return SB3Policy(path)
        from swarm.mappo import MAPPOPolicy

        return MAPPOPolicy(path, deterministic=False)
    if method == "aleatorio":
        return RandomPolicy()
    return AStarAgent(replan=method == "astar")


def web_policy_filename(scenario: str, method: str) -> str:
    """Return the checkpoint filename for an entry in `WEB_POLICIES`."""
    if method in WEB_POLICY_CHECKPOINTS:
        return WEB_POLICY_CHECKPOINTS[method]
    fname = policy_matrix(scenario, historical=True)[method]
    assert fname is not None
    return fname


def policies_for(scenario: str) -> tuple[ScenarioConfig, dict[str, Any]]:
    """Historical catalog used by the web episode recorder."""
    matrix = policy_matrix(scenario, historical=True)
    return scenarios.get(scenario), {
        m: load_policy(m, checkpoint)
        for m, checkpoint in matrix.items()
        if checkpoint is None or (Path(MODELS_DIR) / checkpoint).is_file()
    }
