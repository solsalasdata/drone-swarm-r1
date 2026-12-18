"""Pruebas de las funciones de la segunda etapa: comunicación, currículum, escalado y física 3D."""
import numpy as np
import pytest

from swarm import scenarios
from swarm.core import GridSwarm
from swarm.mappo import MAPPO, MAPPOConfig


def test_comunicacion_agrega_un_canal():
    cfg = scenarios.get("colaborativo").with_(global_hint=True, comm=True)
    sim = GridSwarm(cfg, seed=1)
    sim.reset()
    assert sim.observe(0).shape == (cfg.obs_dim,)
    assert cfg.obs_dim == scenarios.get("colaborativo").with_(global_hint=True).obs_dim + cfg.window**2
    c = sim.intent_cell(1)
    assert c is not None and np.abs(c - np.rint(sim.est[1])).sum() <= 1


def test_sin_memoria_anula_el_canal():
    sim = GridSwarm(scenarios.get("dinamico").with_(memory=False), seed=2)
    sim.reset()
    w = sim.local_window(0)
    assert w[4].sum() == 0


def test_curriculum_y_relleno_del_estado():
    base = scenarios.get("colaborativo").with_(global_hint=True, n_agents=6, pad_agents=6)
    sample = scenarios.curriculum_sampler(base)
    rng = np.random.default_rng(0)
    assert sample(rng, 0.0).n_agents == 2
    for p in (0.3, 1.0):
        c = sample(rng, p)
        assert 2 <= c.n_agents <= 6 and c.formation in ("aleatoria", "linea")
        sim = GridSwarm(c, seed=3)
        sim.reset()
        assert sim.global_state().shape == (base.state_dim,)
    trainer = MAPPO(base, MAPPOConfig(total_steps=256, n_envs=2, rollout=64), sampler=sample)
    trainer.train(verbose=False)


def test_curriculum_narrow_grid_avoids_oversized_line():
    narrow = scenarios.get("dinamico").with_(name="curriculum", n_agents=6, pad_agents=6)
    sample = scenarios.curriculum_sampler(narrow, max_agents=6)
    rng = np.random.default_rng(0)
    for k in range(30):
        cfg = sample(rng, 1.0)
        if cfg.n_agents == 6:
            assert cfg.formation == "aleatoria"
        sim = GridSwarm(cfg, seed=k)
        sim.reset()


@pytest.mark.parametrize("name", ["escala_8", "escala_16"])
def test_escenarios_de_escalado(name):
    sim = GridSwarm(scenarios.get(name), seed=10_000)
    sim.reset()
    assert sim.n == scenarios.get(name).n_agents


def test_fisica3d_episodio_corto():
    pytest.importorskip("pybullet")
    from swarm.astar import AStarAgent
    from swarm.fisica3d import Physics3DSwarm, PhysicsConfig

    env = Physics3DSwarm(scenarios.get("dinamico"), PhysicsConfig(wind_sigma=1.0), seed=10_000)
    pol = AStarAgent()
    while not env.done:
        env.step(pol.act_all(env.sim))
    m = env.metrics()
    env.close()
    assert m["exito"] == 1 and m["tiempo_s"] > 0
