"""Coverage for the checkpoint catalog and lightweight policy adapters."""

from __future__ import annotations

import numpy as np
import pytest

from swarm.astar import AStarAgent
from swarm.core import GridSwarm
from swarm.policies import RandomPolicy, load_policy, policy_matrix, web_policy_filename
from swarm.scenarios import get


def test_policy_matrix_historical_and_cross_sensor() -> None:
    historical = policy_matrix("estatico", historical=True)
    assert historical["ppo"] == "ppo_estatico_s0.zip"
    current = policy_matrix("estatico")
    assert current["ppo"] == "ppo_dinamico_s0.zip"
    gps = policy_matrix("ruido_gps")
    assert gps["ppo_sensor_cruzado"] == "ppo_ruido_kalman_s0.zip"
    show = policy_matrix("show_luces")
    assert show["mappo_transferido"] == "mappo_colaborativo_s0.pt"
    swarm = policy_matrix("colaborativo")
    assert swarm["mappo"] == "mappo_colaborativo_s0.pt"


def test_load_policy_baselines_and_random_reproducible() -> None:
    astar = load_policy("astar", None)
    fixed = load_policy("astar_fijo", None)
    rnd = load_policy("aleatorio", None)
    assert isinstance(astar, AStarAgent) and astar.replan is True
    assert isinstance(fixed, AStarAgent) and fixed.replan is False
    assert isinstance(rnd, RandomPolicy)
    sim = GridSwarm(get("dinamico"), seed=3)
    sim.reset()
    a = RandomPolicy(seed=11)
    b = RandomPolicy(seed=11)
    assert np.array_equal(a.act_all(sim), b.act_all(sim))
    a.reset()
    b.reset()


def test_web_policy_filename_known_and_unknown() -> None:
    assert web_policy_filename("colaborativo", "mappo_mapa_tiempo10") == "mappo_mapa_tiempo10_colaborativo_s0.pt"
    assert web_policy_filename("dinamico", "ppo_mapa") == "ppo_mapa_dinamico_s0.zip"
    with pytest.raises(KeyError):
        web_policy_filename("dinamico", "not-a-method")
