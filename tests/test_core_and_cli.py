"""Unit and smoke tests for core environment edge cases, A* planner, and CLI entry points."""

import numpy as np
import pytest

import evaluate
import play
import train
import train_mappo
from swarm import scenarios
from swarm.astar import AStarAgent, astar
from swarm.core import (
    LEGACY_DYNAMICS,
    SYMMETRIC_DYNAMICS,
    GridSwarm,
    RewardConfig,
    ScenarioConfig,
    formation_offsets,
)
from swarm.sensors import SensorConfig


# ------------------------------------------------------------------ core env
def test_symmetric_dynamics_contested_cell_and_swap():
    """In exogena-v3, contested empty cells yield cleanly while direct head-on swaps collide."""
    cfg = ScenarioConfig(
        name="contested",
        size=6,
        n_agents=2,
        n_static=0,
        n_dynamic=0,
        max_steps=10,
        dynamics=SYMMETRIC_DYNAMICS,
    )
    sim = GridSwarm(cfg, seed=42)
    sim.reset()
    sim.static[:] = False
    sim.goals = np.array([[5, 5], [0, 5]], dtype=np.int64)

    # Both drones contest (2, 2) from (1, 2) and (3, 2) -> one enters, the other yields with 0 collisions.
    sim.pos = np.array([[1, 2], [3, 2]], dtype=np.int64)
    _, info = sim.step([4, 3])  # right, left
    assert not info["collided"].any()
    assert sim.collisions.sum() == 0
    assert sorted(map(tuple, sim.pos)) in ([(1, 2), (2, 2)], [(2, 2), (3, 2)])

    # Direct head-on swap between adjacent drones -> both stay put and record collisions.
    sim.pos = np.array([[2, 2], [3, 2]], dtype=np.int64)
    _, info = sim.step([4, 3])  # right into (3,2), left into (2,2)
    assert info["collided"].all()
    assert tuple(sim.pos[0]) == (2, 2) and tuple(sim.pos[1]) == (3, 2)


def test_formation_offsets_and_validation():
    for kind in ("linea", "cuadrado", "v"):
        offs = formation_offsets(kind, 6)
        assert offs.shape == (6, 2)
        assert len({tuple(p) for p in offs}) == 6
    with pytest.raises(ValueError):
        formation_offsets("triangulo", 4)
    with pytest.raises(ValueError):
        ScenarioConfig(dynamics="unknown-v9")
    with pytest.raises(ValueError):
        SensorConfig(mode="radar")
    with pytest.raises(KeyError):
        scenarios.get("nonexistent_scenario")


def test_global_state_render_and_reward_sharing():
    cfg = scenarios.get("colaborativo").with_(reward=RewardConfig(sharing=0.5))
    sim = GridSwarm(cfg, seed=7)
    sim.reset()
    state = sim.global_state()
    assert state.shape == (cfg.state_dim,)
    assert state.dtype == np.float32
    assert np.isfinite(state).all()
    text = sim.render_text()
    lines = text.splitlines()
    assert len(lines) == cfg.size and all(len(line) == cfg.size for line in lines)


# --------------------------------------------------------------- A* baseline
def test_astar_edge_cases_and_fallback():
    blocked = np.zeros((5, 5), dtype=bool)
    assert astar(blocked, (2, 2), (2, 2)) == [(2, 2)]

    # Fully walled-off goal is unreachable.
    blocked[3, :] = True
    assert astar(blocked, (0, 0), (4, 4)) is None

    # Reactive A* returns 0 once a drone has reached its goal, and falls back to static map when boxed in.
    cfg = ScenarioConfig(name="boxed", size=5, n_agents=1, n_static=0, n_dynamic=0, max_steps=10)
    sim = GridSwarm(cfg, seed=0)
    sim.reset()
    sim.static[:] = False
    sim.pos[0] = [2, 2]
    sim.est[0] = [2.0, 2.0]
    sim.goals[0] = [4, 2]
    sim.dyn = np.array([[1, 2], [3, 2], [2, 1], [2, 3]], dtype=np.int64)
    agent = AStarAgent(replan=True)
    action = agent.act(sim, 0)
    assert action == 4  # falls back to static map and steps right toward (4, 2)
    sim.reached[0] = True
    assert agent.act(sim, 0) == 0


# ----------------------------------------------------------------- CLI smoke
def test_cli_parsers_accept_new_flags():
    t_args = train.build_parser().parse_args(
        ["--scenario", "dinamico", "--mapa", "--sin-memoria", "--timesteps", "100", "--dynamics", SYMMETRIC_DYNAMICS]
    )
    assert t_args.mapa and t_args.sin_memoria and t_args.timesteps == 100 and t_args.dynamics == SYMMETRIC_DYNAMICS
    assert (
        train.default_run_name("dinamico", mapa=True, dynamics=LEGACY_DYNAMICS, seed=0, sin_memoria=True)
        == "ppo_mapa_sinmem_dinamico_s0"
    )

    m_args = train_mappo.build_parser().parse_args(
        [
            "--scenario", "colaborativo", "--critic", "local", "--mapa", "--comm",
            "--sin-memoria", "--paso", "-1.0", "--colision", "-8.0", "--ent", "0.02",
            "--curriculum", "--steps", "64",
        ]
    )
    assert m_args.critic == "local" and m_args.mapa and m_args.comm and m_args.sin_memoria
    assert m_args.paso == -1.0 and m_args.colision == -8.0 and m_args.ent == 0.02 and m_args.curriculum
    assert (
        train_mappo.default_run_name(
            "colaborativo", critic="central", mapa=True, dynamics=LEGACY_DYNAMICS, seed=0, comm=True, paso=-0.3
        )
        == "mappo_mapa_com_tiempo_colaborativo_s0"
    )
    assert (
        train_mappo.default_run_name(
            "colaborativo", critic="central", mapa=True, dynamics=LEGACY_DYNAMICS, seed=1, paso=-1.0
        )
        == "mappo_mapa_tiempo10_colaborativo_s1"
    )
    assert (
        train_mappo.default_run_name(
            "show_luces",
            critic="central",
            mapa=True,
            dynamics=LEGACY_DYNAMICS,
            seed=0,
            paso=-0.25,
            colision=-8.0,
            ent=0.02,
            curriculum=True,
        )
        == "mappo_mapa_tiempo0.25_col8_ent0.02_curriculum_show_luces_s0"
    )

    e_args = evaluate.build_parser().parse_args(["--episodes", "5", "--seed", "42", "--no-plots", "--allow-partial"])
    assert e_args.episodes == 5 and e_args.seed == 42 and e_args.no_plots

    p_args = play.build_parser().parse_args(["--scenario", "show_luces", "--method", "astar", "--mapa", "--fps", "10"])
    assert p_args.scenario == "show_luces" and p_args.method == "astar" and p_args.mapa and p_args.fps == 10


def test_evaluate_plot_from_published_summary(tmp_path):
    out_dir = tmp_path / "figs"
    evaluate.main(["--plot-from", "results/eval/resumen.csv", "--out-dir", str(out_dir)])
    assert (out_dir / "comparacion_un_dron.png").is_file()
    assert (out_dir / "comparacion_enjambre.png").is_file()

    # Re-plotting a swarm-only subset into the same directory removes the stale single-drone chart.
    import pandas as pd

    subset_csv = tmp_path / "swarm_only.csv"
    df = pd.read_csv("results/eval/resumen.csv")
    df[df.escenario == "colaborativo"].to_csv(subset_csv, index=False)
    evaluate.main(["--plot-from", str(subset_csv), "--out-dir", str(out_dir)])
    assert not (out_dir / "comparacion_un_dron.png").exists()
    assert (out_dir / "comparacion_enjambre.png").is_file()


def test_default_training_names_isolate_non_legacy_dynamics():
    assert train.default_run_name("dinamico", mapa=False, dynamics="reactiva-v1", seed=0) == "ppo_dinamico_s0"
    assert train.default_run_name("dinamico", mapa=True, dynamics=SYMMETRIC_DYNAMICS, seed=1) == (
        f"ppo_mapa_dinamico_{SYMMETRIC_DYNAMICS}_s1"
    )
    assert train_mappo.default_run_name(
        "colaborativo", critic="central", mapa=True, dynamics="reactiva-v1", seed=0
    ) == "mappo_mapa_colaborativo_s0"
    assert train_mappo.default_run_name(
        "colaborativo", critic="local", mapa=False, dynamics=SYMMETRIC_DYNAMICS, seed=2
    ) == f"ippo_colaborativo_{SYMMETRIC_DYNAMICS}_s2"


def test_play_headless_snapshot_smoke_and_seed(tmp_path, monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    app = play.App("colaborativo", method="astar", seed=42)
    ref = GridSwarm(app.cfg, seed=42)
    ref.reset()
    assert app.seed == 42
    assert np.array_equal(app.sim.static, ref.static) and np.array_equal(app.sim.pos, ref.pos)
    out_png = tmp_path / "snapshot.png"
    play.main(["--scenario", "colaborativo", "--method", "astar", "--seed", "42", "--snapshot", "3", "--out", str(out_png)])
    assert out_png.is_file() and out_png.stat().st_size > 0
