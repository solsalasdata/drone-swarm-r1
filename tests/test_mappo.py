import os

import numpy as np
import torch

from swarm import scenarios
from swarm.core import GridSwarm
from swarm.episode import run_episode
from swarm.mappo import MAPPO, MAPPOConfig, MAPPOPolicy
from swarm.policies import RandomPolicy


def test_mappo_trains_and_reloads(tmp_path):
    torch.set_num_threads(1)
    sc = scenarios.get("colaborativo")
    for critic in ("central", "local"):
        m = MAPPO(sc.with_(max_steps=8), MAPPOConfig(critic=critic, n_envs=2, rollout=16, total_steps=64, epochs=1))
        before = {name: p.detach().clone() for name, p in m.actor.named_parameters()}
        log = m.train(verbose=False)
        assert log and np.isfinite(np.array(log, dtype=float)).all()
        assert all(np.isfinite(r).all() for r in np.array(log, dtype=float))
        assert all(torch.isfinite(p).all() for p in m.actor.parameters())
        assert any(not torch.equal(before[name], p) for name, p in m.actor.named_parameters())
        path = os.path.join(tmp_path, f"{critic}.pt")
        m.save(path)
        pol = MAPPOPolicy(path)
        sim = GridSwarm(sc, seed=0)
        sim.reset()
        a = pol.act_all(sim)
        assert a.shape == (sc.n_agents,) and ((0 <= a) & (a < 5)).all()
        np.testing.assert_array_equal(a, m.act(np.stack([sim.observe(i) for i in range(sim.n)])))


def test_actor_generalizes_to_other_swarm_sizes(tmp_path):
    """El actor es compartido y usa solo observaciones locales: sirve para cualquier N."""
    m = MAPPO(scenarios.get("colaborativo"), MAPPOConfig(n_envs=1, rollout=8, total_steps=8, epochs=1))
    m.train(verbose=False)
    path = os.path.join(tmp_path, "m.pt")
    m.save(path)
    sim = GridSwarm(scenarios.get("show_luces"), seed=0)
    sim.reset()
    actions = MAPPOPolicy(path).act_all(sim)
    assert actions.shape == (sim.n,) and sim.n != m.sc.n_agents
    r = run_episode(MAPPOPolicy(path), scenarios.get("show_luces"), seed=0)
    assert 0 <= r["fraccion_en_meta"] <= 1


def test_run_episode_metrics():
    r = run_episode(RandomPolicy(), scenarios.get("dinamico"), seed=0)
    assert r["tiempo_mision"] == 60 or r["exito"] == 1
    assert r["colisiones"] >= 0 and r["ms_por_decision"] >= 0


def test_mappo_with_map_hint_and_csv_log(tmp_path):
    """MAPPO + map trains, writes CSV log, and MAPPOPolicy auto-detects the 4-dim route hint."""
    torch.set_num_threads(1)
    base_sc = scenarios.get("colaborativo").with_(max_steps=8)
    map_sc = base_sc.with_(global_hint=True)
    log_csv = tmp_path / "mappo_map.csv"
    model_pt = tmp_path / "mappo_map.pt"

    trainer = MAPPO(map_sc, MAPPOConfig(critic="central", n_envs=2, rollout=16, total_steps=32, epochs=1))
    assert trainer.critic.net[0].in_features == map_sc.obs_dim + map_sc.state_dim
    trainer.train(log_path=log_csv, verbose=False)
    trainer.save(model_pt)

    assert log_csv.is_file()
    header = log_csv.read_text(encoding="utf-8").splitlines()[0]
    assert header == "pasos,exito_equipo,fraccion_en_meta,colisiones,duracion"

    # Loading into a base-config simulator (global_hint=False) must still auto-enable the hint.
    pol = MAPPOPolicy(model_pt, deterministic=True)
    sim = GridSwarm(base_sc, seed=3)
    sim.reset()
    obs = pol.observe_all(sim)
    assert obs.shape == (base_sc.n_agents, map_sc.obs_dim)
    actions = pol.act_all(sim)
    assert actions.shape == (base_sc.n_agents,) and ((0 <= actions) & (actions < 5)).all()
