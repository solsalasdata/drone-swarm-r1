import numpy as np

from swarm import scenarios
from swarm.core import N_HINT, GridSwarm


def test_hint_points_along_shortest_path():
    cfg = scenarios.get("dinamico").with_(global_hint=True)
    sim = GridSwarm(cfg, seed=3)
    sim.reset()
    assert sim.observe(0).shape == (cfg.obs_dim,)
    assert cfg.obs_dim == scenarios.get("dinamico").obs_dim + N_HINT
    h = sim.route_hint(0)
    # Al menos una dirección acerca a la meta (hay ruta) y ninguna mejora más de una celda
    assert h.min() == -1.0 and h.max() <= 1.0
    # Seguir siempre la pista llega a la meta en un mundo sin obstáculos móviles
    sim = GridSwarm(scenarios.get("estatico").with_(global_hint=True), seed=5)
    sim.reset()
    for _ in range(60):
        if sim.all_reached:
            break
        sim.step(np.array([1 + int(np.argmin(sim.route_hint(0)))]))
    assert sim.all_reached


def test_hint_does_not_change_the_world():
    a = GridSwarm(scenarios.get("ruido_gps"), seed=11)
    b = GridSwarm(scenarios.get("ruido_gps").with_(global_hint=True), seed=11)
    a.reset()
    b.reset()
    for t in range(20):
        act = np.array([t % 5])
        a.step(act)
        b.step(act)
        b.observe(0)
    assert np.array_equal(a.pos, b.pos) and np.array_equal(a.dyn, b.dyn) and np.allclose(a.est, b.est)
