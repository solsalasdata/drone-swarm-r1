import warnings

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from pettingzoo.test import parallel_api_test

from drone_env import DroneSwarmEnv
from swarm import scenarios
from swarm.astar import AStarAgent, astar
from swarm.core import EXOGENOUS_DYNAMICS, LEGACY_DYNAMICS, GridSwarm, bfs_distances
from swarm.envs import DroneNavEnv, SwarmParallelEnv
from swarm.sensors import KalmanFilter2D, PositionSensor, SensorConfig

warnings.filterwarnings("ignore")


def test_legacy_env_truncates():
    env = DroneSwarmEnv(max_steps=5)
    check_env(env, skip_render_check=True)
    env.reset()
    for _ in range(5):
        _, _, term, trunc, _ = env.step(2)  # contra la pared, nunca llega
    assert trunc and not term


@pytest.mark.parametrize("name", scenarios.SINGLE_TRAIN + scenarios.SINGLE_UNSEEN + ["ruido_kalman"])
def test_single_env_api(name):
    check_env(DroneNavEnv(name), skip_render_check=True)


@pytest.mark.parametrize("name", scenarios.MULTI_TRAIN + scenarios.MULTI_UNSEEN)
def test_parallel_env_api(name):
    parallel_api_test(SwarmParallelEnv(name), num_cycles=100)


def test_reset_is_reproducible():
    a, b = DroneNavEnv("dinamico"), DroneNavEnv("dinamico")
    oa, _ = a.reset(seed=7)
    ob, _ = b.reset(seed=7)
    np.testing.assert_array_equal(oa, ob)
    for act in [1, 4, 4, 0, 2]:
        ra = a.step(act)
        rb = b.step(act)
        np.testing.assert_array_equal(ra[0], rb[0])
        assert ra[1] == rb[1]


def test_goals_reachable_and_far():
    cfg = scenarios.get("estatico")
    for seed in range(30):
        sim = GridSwarm(cfg, seed=seed)
        sim.reset()
        d = bfs_distances(sim.static, sim.goals[0])[tuple(sim.start_pos[0])]
        assert np.isfinite(d) and d >= int(cfg.min_goal_frac * cfg.size)


def test_dynamic_obstacles_move():
    sim = GridSwarm(scenarios.get("dinamico"), seed=0)
    sim.reset()
    before = sim.dyn.copy()
    for _ in range(5):
        sim.step([0])
    assert not np.array_equal(before, sim.dyn)
    assert not sim.static[sim.dyn[:, 0], sim.dyn[:, 1]].any()


def test_collision_with_static_obstacle_is_counted():
    sim = GridSwarm(scenarios.get("estatico").with_(n_static=0), seed=0)
    sim.reset()
    sim.static[:] = False
    x, y = sim.pos[0]
    nx = x + 1 if x + 1 < sim.cfg.size else x - 1
    sim.static[nx, y] = True
    action = 4 if nx > x else 3
    rewards, _ = sim.step([action])
    assert sim.collisions[0] == 1 and tuple(sim.pos[0]) == (x, y)
    assert rewards[0] < 0


def test_agents_never_share_a_cell():
    sim = GridSwarm(scenarios.get("colaborativo"), seed=1)
    sim.reset()
    rng = np.random.default_rng(0)
    for _ in range(60):
        sim.step(rng.integers(0, 5, size=sim.n))
        assert len({tuple(p) for p in sim.pos}) == sim.n


def test_astar_finds_shortest_path():
    blocked = np.zeros((5, 5), dtype=bool)
    blocked[2, 0:4] = True
    path = astar(blocked, (0, 0), (4, 0))
    assert path[0] == (0, 0) and path[-1] == (4, 0)
    assert len(path) - 1 == bfs_distances(blocked, (4, 0))[0, 0]


def test_astar_solves_static_scenario():
    agent = AStarAgent()
    for seed in range(20):
        sim = GridSwarm(scenarios.get("estatico"), seed=seed)
        sim.reset()
        while not (sim.all_reached or sim.timeout):
            sim.step(agent.act_all(sim))
        assert sim.all_reached and sim.collisions.sum() == 0


def test_kalman_reduces_gps_error():
    rng = np.random.default_rng(0)
    raw = PositionSensor(SensorConfig(mode="gps", gps_sigma=1.0), np.random.default_rng(1), np.random.default_rng(2))
    kf = PositionSensor(SensorConfig(mode="kalman", gps_sigma=1.0, odom_sigma=0.1), np.random.default_rng(1), np.random.default_rng(2))
    pos = np.array([5.0, 5.0])
    raw.reset(pos)
    kf.reset(pos)
    err_raw, err_kf = [], []
    for _ in range(200):
        d = rng.integers(-1, 2, size=2).astype(float)
        pos = pos + d
        err_raw.append(np.linalg.norm(raw.step(pos, d) - pos))
        err_kf.append(np.linalg.norm(kf.step(pos, d) - pos))
    assert np.mean(err_kf[20:]) < 0.6 * np.mean(err_raw[20:])


def test_kalman_scalar_update():
    kf = KalmanFilter2D(q=0.0, r=1.0, x0=np.zeros(2), p0=1.0)
    kf.update(np.array([2.0, 2.0]))
    np.testing.assert_allclose(kf.x, [1.0, 1.0])


def test_fixed_plan_astar_searches_once_per_drone():
    agent = AStarAgent(replan=False)
    for name in ("ruido_gps", "colaborativo"):
        sim = GridSwarm(scenarios.get(name), seed=10000)
        sim.reset()
        agent.reset()
        while not (sim.all_reached or sim.timeout):
            sim.step(agent.act_all(sim))
        assert agent.searches == sim.n


def test_world_randomness_independent_of_observations():
    """Leer el LIDAR (como hace la política DRL) no cambia cómo se mueven los obstáculos."""
    cfg = scenarios.get("ruido_gps")
    a, b = GridSwarm(cfg, seed=10000), GridSwarm(cfg, seed=10000)
    a.reset()
    b.reset()
    for _ in range(20):
        a.observe(0)
        a.step([0])
        b.step([0])
        np.testing.assert_array_equal(a.dyn, b.dyn)


@pytest.mark.parametrize("dynamics", [LEGACY_DYNAMICS, EXOGENOUS_DYNAMICS])
def test_obstacle_contact_rule(dynamics):
    cfg = scenarios.get("dinamico").with_(n_static=0, n_dynamic=1, dynamics=dynamics, move_prob=1, turn_prob=0)
    a, b = GridSwarm(cfg, seed=34), GridSwarm(cfg, seed=34)
    for sim in (a, b):
        sim.reset()
        sim.pos[0] = [2, 2]
        sim.goals[0] = [9, 9]
        sim.dyn[0] = [1, 2]
        sim.dyn_heading[0] = 4
    a.step([0])
    b.step([1])
    assert (a.collisions[0], b.collisions[0]) == (1, 0)
    assert tuple(b.dyn[0]) == (2, 2)
    assert tuple(a.dyn[0]) == ((2, 2) if dynamics == EXOGENOUS_DYNAMICS else (1, 2))
    if dynamics == EXOGENOUS_DYNAMICS:
        for step in range(10):
            a.step([step % 5])
            b.step([(step + 3) % 5])
            np.testing.assert_array_equal(a.dyn, b.dyn)
            np.testing.assert_array_equal(a.dyn_heading, b.dyn_heading)


@pytest.mark.parametrize("obstacle_moves", [True, False])
def test_exogenous_hover_contact_depends_on_obstacle_final_position(obstacle_moves):
    cfg = scenarios.get("dinamico").with_(n_static=0, n_dynamic=1, dynamics=EXOGENOUS_DYNAMICS,
                                         move_prob=1, turn_prob=0)
    sim = GridSwarm(cfg, seed=34)
    sim.reset()
    sim.pos[0] = [2, 2]
    sim.goals[0] = [9, 9]
    sim.dyn[0] = [1, 2]
    sim.dyn_heading[0] = 4
    _, contact = sim.step([0])
    assert contact["collided"][0] and sim.collisions[0] == 1
    if not obstacle_moves:
        sim.cfg = cfg.with_(move_prob=0)
    _, next_contact = sim.step([0])
    assert tuple(sim.dyn[0]) == ((3, 2) if obstacle_moves else (2, 2))
    assert bool(next_contact["collided"][0]) is not obstacle_moves
    assert sim.collisions[0] == (1 if obstacle_moves else 2)


def test_exogenous_lidar_is_independent_of_observation_order():
    cfg = scenarios.get("ruido_gps").with_(dynamics=EXOGENOUS_DYNAMICS, n_agents=2)
    a, b = GridSwarm(cfg, seed=34), GridSwarm(cfg, seed=34)
    for sim in (a, b):
        sim.reset()
    for _ in range(5):
        expected = [a.observe(0), a.observe(1)]
        for i in (1, 0, 1):
            np.testing.assert_array_equal(b.observe(i), expected[i])
        for sim in (a, b):
            sim.step([1, 3])


def test_gps_noise_identical_with_and_without_kalman():
    gps = GridSwarm(scenarios.get("ruido_gps"), seed=3)
    kf = GridSwarm(scenarios.get("ruido_kalman"), seed=3)
    gps.reset()
    kf.reset()
    for _ in range(15):
        gps.step([1])
        kf.step([1])
        np.testing.assert_array_equal(gps.dyn, kf.dyn)
        np.testing.assert_array_equal(gps.pos, kf.pos)


def test_fixed_plan_does_not_get_stuck_against_static_wall():
    """Regresión: con Kalman y semilla 10008 el plan fijo quedaba chocando contra una pared."""
    agent = AStarAgent(replan=False)
    sim = GridSwarm(scenarios.get("ruido_kalman"), seed=10008)
    sim.reset()
    agent.reset()
    while not (sim.all_reached or sim.timeout):
        sim.step(agent.act_all(sim))
    assert sim.path_len[0] > 0 and sim.collisions[0] < 30
    assert agent.searches == 1


@pytest.mark.parametrize("name,seed", [("ruido_gps", 10041), ("ruido_kalman", 10090)])
def test_fixed_plan_reaches_goal_in_noisy_regressions(name, seed):
    """Regresiones: el avance no retrocede y el campo de reingreso ignora celdas bloqueadas."""
    agent = AStarAgent(replan=False)
    sim = GridSwarm(scenarios.get(name), seed=seed)
    sim.reset()
    agent.reset()
    while not (sim.all_reached or sim.timeout):
        sim.step(agent.act_all(sim))
    assert sim.all_reached and agent.searches == 1
