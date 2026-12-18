"""El simulador web (docs/simulador.js) debe dar las mismas observaciones y acciones de A*
que el simulador de Python. Se omite si no hay Node.js."""
import json
import os
import shutil
import subprocess
from dataclasses import replace

import numpy as np
import pytest
import torch

from export_policies import layers_of
from swarm import scenarios
from swarm.astar import AStarAgent
from swarm.core import DYNAMICS, LEGACY_DYNAMICS, SYMMETRIC_DYNAMICS, GridSwarm, bfs_distances
from swarm.policies import WEB_POLICIES, policy_matrix
from swarm.sensors import SensorConfig
from swarm.utils import MODELS_DIR, ROOT


@pytest.fixture
def node():
    executable = shutil.which("node")
    if executable is None:
        if os.environ.get("CI"):
            pytest.fail("Node.js es obligatorio para verificar la paridad en CI")
        pytest.skip("Node.js no está instalado")
    return executable


def test_js_legacy_rewards_match_base(node):
    script = """
const S = require(process.argv[1]);
const world = new S.World(S.config("colaborativo", { dynamics: "reactiva-v1" }), 2);
const agent = new S.AStarAgent(true);
console.log(JSON.stringify(Array.from({ length: 3 }, () => world.step(agent.actAll(world)))));
"""
    result = subprocess.run([node, "-e", script, os.path.join(ROOT, "docs", "simulador.js")],
                            capture_output=True, text=True, check=True)
    # Vectores de la misma corrida en 6661d55.
    assert json.loads(result.stdout) == [[0.9, 0.9, 0.9, 0.9], [-5.1, 0.9, 0.9, 0.9], [0.9, 0.9, 0.9, 0.9]]


def test_js_v3_astar_clears_contested_cell(node):
    script = """
const S = require(process.argv[1]);
const world = new S.World(S.config("colaborativo", { dynamics: "exogena-v3" }), 2);
const agent = new S.AStarAgent(true);
while (!world.done) world.step(agent.actAll(world));
console.log(JSON.stringify({ reached: world.reached, collisions: world.collisions }));
"""
    result = subprocess.run([node, "-e", script, os.path.join(ROOT, "docs", "simulador.js")],
                            capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == {"reached": [True] * 4, "collisions": [0] * 4}


CHECK = r"""
const S = require(process.argv[2]);
const fx = JSON.parse(require("fs").readFileSync(process.argv[3], "utf8"));
const out = fx.map(f => {
  const w = new S.World(S.config(f.name, { lidar_flip: 0, ...f.config }), f.seed ?? 1);
  w.static = Uint8Array.from(f.static); w.pos = f.pos; w.goals = f.goals; w.dyn = f.dyn; w.prevDyn = f.prev;
  w.visits = f.visits.map(v => Float32Array.from(v)); w.est = f.est; w.reached = f.reached;
  w.distMaps = f.goals.map(g => S.bfs(f.size, w.static, g[0], g[1]));
  const obs = [...Array(f.n).keys()].map(i => Array.from(w.observe(i, true)));
  const reac = new S.AStarAgent(true).actAll(w), fixed = new S.AStarAgent(false).actAll(w);
  const step = f.actions ? (() => {
    const rewards = w.step(f.actions);
    return { pos: w.pos, rewards, collided: w.lastCollided };
  })() : null;
  return { obs, reac, fixed, step };
});
global.window = {};
require(process.argv[4]);
const logits = window.POLICIES.map(p => ({ id: p.id, obs: p.test.obs, expected: p.test.logits,
  actual: Array.from(new S.NeuralPolicy(p, 0).logits(Float32Array.from(p.test.obs))) }));
console.log(JSON.stringify({out, logits}));
"""


def test_js_matches_python(tmp_path, node):
    fixtures, expected = [], []
    for k, sc in enumerate(["dinamico", "ruido_kalman", "colaborativo", "show_luces", "no_visto_muros"]):
        base = scenarios.get(sc)
        cfg = base.with_(sensor=SensorConfig(mode=base.sensor.mode, gps_sigma=base.sensor.gps_sigma))
        sim = GridSwarm(cfg, seed=k)
        sim.reset()
        rng = np.random.default_rng(k)
        for _ in range(6):
            sim.step(rng.integers(0, 5, size=sim.n))
        fixtures.append({"name": sc, "n": sim.n, "size": cfg.size, "static": sim.static.astype(int).ravel().tolist(),
                         "pos": sim.pos.tolist(), "goals": sim.goals.tolist(), "dyn": sim.dyn.tolist(),
                         "prev": sim.prev_dyn.tolist(), "visits": [v.ravel().tolist() for v in sim.visits],
                         "est": sim.est.tolist(), "reached": sim.reached.tolist()})
        expected.append({"obs": [sim.observe(i, hint=True) for i in range(sim.n)],
                         "reac": AStarAgent(True).act_all(sim).tolist(), "fixed": AStarAgent(False).act_all(sim).tolist()})
        if sc == "colaborativo":
            # Sin movimiento aleatorio: comparamos la transición con el mismo estado.
            sim.cfg = sim.cfg.with_(move_prob=0, reward=replace(sim.cfg.reward, sharing=0))
            fixtures[-1]["config"] = {"move_prob": 0, "sharing": 0}
            fixtures[-1]["actions"] = expected[-1]["reac"]
            rewards, info = sim.step(fixtures[-1]["actions"])
            expected[-1]["step"] = {"pos": sim.pos.tolist(), "rewards": rewards, "collided": info["collided"]}
    cases = [
        ([[1, 2], [3, 2]], [4, 3], [False, False]),
        ([[3, 2], [1, 2]], [3, 4], [False, False]),
        ([[1, 2], [2, 2]], [4, 3], [True, True]),
        ([[1, 2], [2, 2], [3, 2]], [4, 4, 0], [True, True, False]),
        ([[1, 2], [2, 2], [3, 2]], [4, 4, 4], [False, False, False]),
        ([[1, 2], [3, 2], [2, 2], [2, 3]], [4, 3, 1, 0], [True, True, True, False]),
    ]
    for dynamics in DYNAMICS:
        contested = []
        for case_index, (pos, actions, collided) in enumerate(cases):
            n = len(pos)
            cfg = scenarios.get("colaborativo").with_(n_agents=n, n_static=0, n_dynamic=0, dynamics=dynamics)
            if dynamics == LEGACY_DYNAMICS:
                cfg = cfg.with_(reward=replace(cfg.reward, sharing=0))
            sim = GridSwarm(cfg, seed=0)
            sim.reset()
            sim.pos = sim.est = np.array(pos)
            sim.goals = np.array([[i, 8] for i in range(n)])
            sim.dist_maps = [bfs_distances(sim.static, goal) for goal in sim.goals]
            fixtures.append({"name": "colaborativo", "config": {"n_agents": n, "dynamics": dynamics},
                             "n": n, "size": cfg.size, "seed": 0, "static": sim.static.astype(int).ravel().tolist(),
                             "pos": pos, "goals": sim.goals.tolist(), "dyn": [], "prev": [],
                             "visits": [v.ravel().tolist() for v in sim.visits], "est": pos,
                             "reached": sim.reached.tolist(), "actions": actions})
            obs = [sim.observe(i, hint=True) for i in range(n)]
            reac = AStarAgent(True).act_all(sim).tolist()
            fixed = AStarAgent(False).act_all(sim).tolist()
            rewards, info = sim.step(actions)
            if dynamics == SYMMETRIC_DYNAMICS:
                np.testing.assert_array_equal(info["collided"], collided)
                if any(collided):
                    assert sim.pos.tolist() == pos
                if case_index < 2:
                    contested.append(sim.pos.tolist())
                    assert sum(p != q for p, q in zip(sim.pos.tolist(), pos, strict=True)) == 1
                    assert not sim.collisions.any()
            expected.append({"obs": obs, "reac": reac, "fixed": fixed,
                             "step": {"pos": sim.pos.tolist(), "rewards": rewards, "collided": info["collided"]}})
        if dynamics == SYMMETRIC_DYNAMICS:
            assert contested[0] == contested[1][::-1]
    fx, script = tmp_path / "fx.json", tmp_path / "check.js"
    fx.write_text(json.dumps(fixtures))
    script.write_text(CHECK)
    res = subprocess.run([node, str(script), os.path.join(ROOT, "docs", "simulador.js"), str(fx),
                          os.path.join(ROOT, "docs", "politicas.js")],
                         capture_output=True, text=True, check=True)
    result = json.loads(res.stdout)
    assert len(result["out"]) == len(expected)
    for got, exp in zip(result["out"], expected, strict=True):
        assert np.allclose(np.array(got["obs"]), np.array(exp["obs"]), atol=1e-5)
        assert got["reac"] == exp["reac"] and got["fixed"] == exp["fixed"]
        if "step" in exp:
            np.testing.assert_array_equal(got["step"]["pos"], exp["step"]["pos"])
            np.testing.assert_array_equal(got["step"]["collided"], exp["step"]["collided"])
            np.testing.assert_allclose(got["step"]["rewards"], exp["step"]["rewards"], atol=1e-5)
    checkpoints = {fname.rsplit(".", 1)[0]: fname for sc, method, _ in WEB_POLICIES
                   for fname in [policy_matrix(sc, historical=True)[method]]}
    assert {r["id"] for r in result["logits"]} == set(checkpoints)
    for result_logits in result["logits"]:
        np.testing.assert_allclose(result_logits["actual"], result_logits["expected"], atol=3e-4)
        first, second, output = layers_of(os.path.join(MODELS_DIR, checkpoints[result_logits["id"]]))
        with torch.no_grad():
            obs = torch.tensor(result_logits["obs"], dtype=torch.float32)
            logits = output(torch.tanh(second(torch.tanh(first(obs))))).numpy()
        np.testing.assert_allclose(result_logits["actual"], logits, atol=3e-4)
