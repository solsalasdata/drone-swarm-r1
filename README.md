# Deep RL for Autonomous Drone Swarm Path Planning (`drone-swarm-r1`)

Reproducible Deep Reinforcement Learning framework for autonomous single-drone and multi-agent drone swarm path planning, developed for the **B.S. in Data Science Thesis (UCASAL — Universidad Católica de Salta)**. It benchmarks **PPO**, **MAPPO (Centralized Training, Decentralized Execution)**, **IPPO**, and **map-assisted DRL (`+ map`)** against classical **Reactive A\*** and **Fixed-Plan A\*** across static, dynamic, sensor-noisy (GPS + LIDAR + Kalman filter), formation, and unseen generalization scenarios.

**Resources:** [Full Thesis (PDF, ES)](./Drone_Swarm_DRL_Salas.pdf) | [Defense Slides (PDF, ES)](./Presentacion_Sol_Salas.pdf) | [Full Statistical Report (ES)](./RESULTADOS.md) | [Interactive Browser Simulator](./docs/simulador.html) | [Recorded Episode Viewer](./docs/index.html)

---

## Key Benchmark Results

All published metrics come from **100 paired episodes per scenario and method** (shared seeds `10000–10099`, `reactiva-v1` historical protocol; full CSVs in `results/eval/` and paired significance tests in [RESULTADOS.md](./RESULTADOS.md)).

### Multi-Agent Swarm (`colaborativo`: 4 drones, 12x12 grid, 14 static + 6 dynamic obstacles)

| Method | Observation / Planning | Team Success | Collisions / Ep | Mission Time (steps) | CPU Latency (ms/dec) |
|---|---|---:|---:|---:|---:|
| **MAPPO + map (CTDE)** | Local 7x7 + 4-dir static BFS hint | **95%** | **0.51 ± 0.24** | 36.0 ± 2.1 | 0.17 |
| **Reactive A\*** | Privileged global state (replans every step) | **97%** | 1.45 ± 0.91 | 17.2 ± 1.8 | 0.09 |
| **IPPO (ablation)** | Local 7x7, decentralized critic | 80% | 0.88 ± 0.24 | 39.9 ± 2.7 | 0.12 |
| **Plain MAPPO (CTDE)** | Local 7x7 only (no global map hint) | **78%** | 0.68 ± 0.21 | 40.8 ± 2.8 | 0.12 |
| **Fixed-Plan A\*** | Static map planned once at takeoff | 62% | 47.71 ± 11.95 | 32.6 ± 4.3 | 0.01 |
| **Random** | Uniform random actions | 0% | 31.38 ± 1.84 | 60.0 ± 0.0 | <0.01 |

**Headline takeaway:** Adding a lightweight 4-dimensional static-map route hint (`--mapa`, equivalent to a preloaded flight plan) lifts decentralized **MAPPO** from **78% to 95% team success**—nearly matching privileged **Reactive A\* (97%)** while cutting collisions by **65%** (`0.51` vs. `1.45` collisions/ep) and **99%** vs. Fixed-Plan A\* (`47.71` collisions/ep).

### Cross-Scenario Highlights (Single-Drone, Sensor Noise & Zero-Shot Generalization)

| Scenario | Regime | DRL (`+ map`) Success / Col | Plain DRL Success / Col | Reactive A\* Success / Col | Fixed-Plan A\* Success / Col |
|---|---|---:|---:|---:|---:|
| `dinamico` | 1 drone, dynamic obstacles | **100%** / **0.22** | 99% / 0.47 | 100% / 0.29 | 99% / 4.37 |
| `ruido_gps` | 1 drone, noisy GPS + LIDAR | **99%** / **0.74** | 97% / 1.13 | 97% / 6.48 | 96% / 6.80 |
| `ruido_kalman` | 1 drone, GPS + odom Kalman fusion | **100%** / **0.53** | 97% / 1.35 | 100% / 2.82 | 98% / 6.16 |
| `no_visto_grande` | 1 drone, unseen 16x16 grid | **100%** / **0.46** | 87% / 7.51 | 100% / 1.00 | 100% / 5.50 |
| `no_visto_muros` | 1 drone, unseen wall-gap mazes | **100%** / **0.17** | 72% / 2.26 | 100% / 0.71 | 99% / 3.24 |
| `show_luces` | 6 drones, V-formation from base | **77%** / 0.74 | 74% / **0.64** | 99% / 2.19 | 46% / 48.31 |
| `no_visto_enjambre` | 4 drones, unseen square + fast dyn | **83%** / **1.27** | 71% / 1.82 | 99% / 2.04 | 28% / 63.12 |

Under noisy GPS (`ruido_gps`), **PPO + map** reduces collisions by **89%** vs. Reactive A\* (`0.74` vs. `6.48`, paired t-test *p* < 0.001) and finishes **22% faster** (`18.2` vs. `23.3` steps, *p* < 0.001).

![Multi-agent swarm comparison](results/figures/comparacion_enjambre.png)
![Single-drone comparison](results/figures/comparacion_un_dron.png)

---

## Architecture Overview

```
                     +------------------------------------------+
                     |         swarm/core.py (GridSwarm)        |
                     |  2D grid, static/dynamic obstacles,      |
                     |  formations, BFS route hint, dynamics    |
                     +--------------------+---------------------+
                                          |
                 +------------------------+------------------------+
                 v                                                 v
    +-------------------------+                       +-------------------------+
    |    swarm/sensors.py     |                       |      swarm/envs.py      |
    | GPS, Odometry, LIDAR,   |                       | DroneNavEnv (Gymnasium) |
    | 2D Scalar Kalman Filter |                       | SwarmParallelEnv (PZ)   |
    +-------------------------+                       +------------+------------+
                                                                   |
          +----------------------------+---------------------------+-------------------+
          v                            v                           v                   v
  +---------------+          +-------------------+        +----------------+   +--------------+
  |   train.py    |          |  train_mappo.py   |        | swarm/astar.py |   |  evaluate.py |
  | SB3 PPO (1D)  |          | MAPPO / IPPO CTDE |        | Reactive &     |   | Paired stats |
  | + --mapa hint |          | (swarm/mappo.py)  |        | Fixed-Plan A*  |   | + plots      |
  +---------------+          +-------------------+        +----------------+   +--------------+
```

### Repository Structure

| Component | Path | Description |
|---|---|---|
| Core simulator | `swarm/core.py` | `GridSwarm` 2D grid, 5 actions (`hover/up/down/left/right`), 7x7 5-channel local observation, 4-dim static-map BFS `route_hint`, `reactiva-v1` / `exogena-v2` / `exogena-v3` dynamics |
| Scenarios | `swarm/scenarios.py` | 10 experimental scenarios (`estatico`, `dinamico`, `ruido_gps`, `ruido_kalman`, `colaborativo`, `show_luces`, and 4 zero-shot `no_visto_*` scenarios) |
| Sensors & Kalman | `swarm/sensors.py` | Noisy GPS, odometry, LIDAR bit-flip noise, and `KalmanFilter2D` sensor fusion |
| RL environments | `swarm/envs.py` | `DroneNavEnv` (Gymnasium) and `SwarmParallelEnv` (PettingZoo Parallel API with global `state()`) |
| MAPPO / IPPO | `swarm/mappo.py` | PyTorch CTDE implementation with parameter-shared 3-layer Tanh MLP actor and centralized/local critic |
| A\* baselines | `swarm/astar.py` | `AStarAgent(replan=True)` (reactive) and `AStarAgent(replan=False)` (fixed-plan with monotonic BFS re-entry) |
| Policy catalog & runner | `swarm/policies.py`, `swarm/episode.py` | Checkpoint registry, SB3/MAPPO/A\*/Random adapters, and unified `run_episode()` |
| Training CLIs | `train.py`, `train_mappo.py` | Single-drone PPO and multi-agent MAPPO/IPPO training with `--mapa`, `--dynamics`, `--models-dir`, `--log-dir` |
| Evaluation & benchmarks | `evaluate.py`, `evaluate_seeds.py`, `benchmark.py` | Paired evaluation (Holm-corrected paired *t* & exact McNemar), 3-seed variance, CPU p50/p95 latency |
| Visualization & web export | `play.py`, `export_episodes.py`, `export_policies.py`, `docs/` | Interactive Pygame viewer + Three.js 3D browser simulator and recorded episode viewer |
| Published artifacts | `models/`, `results/` | Pretrained `.zip`/`.pt` checkpoints, evaluation CSVs, training curves, and figures |
| Tests & CI | `tests/`, `.github/workflows/tests.yml` | Unit, API, regression, CLI smoke, and Python/JS parity tests + Ruff linting |

### Environment Formulation

- **Actions (5):** hover, up, down, left, right.
- **Local observation:** relative vector to goal (from sensor-estimated position), reached flag, and a 7x7 local window with 5 channels (static obstacles/walls, dynamic obstacles at *t* and *t-1*, other drones, and per-drone visit memory). The `+ map` variant appends 4 scalars: the clipped BFS distance change `[-1, 1]` on the static map for each cardinal move.
- **Rewards:** `-0.1` per step, `+1.0` per step of BFS progress toward goal, `+10.0` upon reaching goal, `-5.0` per collision, `-0.5` for out-of-bounds attempts. Multi-agent scenarios blend `50%` individual and `50%` team-mean reward (`sharing=0.5`).

---

## Quickstart

Requires **Python 3.10+**. All training and evaluation runs are designed for **CPU** (no GPU required).

### 1. Install

```bash
python3 -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate

# CPU-only PyTorch (Linux/Windows; on macOS omit --index-url)
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[eval,dev,viz]'
```

> Install only the lightweight simulator core with `pip install -e .`, or pick extras individually: `[train]`, `[eval]`, `[viz]`, `[dev]`.

### 2. Run Tests & Lint

```bash
ruff check .
pytest -q
```

> Python-to-JavaScript parity tests (`tests/test_simulador_js.py`, `tests/test_web_viewer.py`) automatically run when Node.js is on `PATH` (CI pins Node `24.22.3`).

### 3. Train Policies

Pretrained thesis checkpoints already live in `models/`. To train into an isolated directory without overwriting published checkpoints:

```bash
# Single-drone PPO / PPO + map (~8-10 min for 1M steps on CPU)
python train.py --scenario dinamico --mapa --models-dir runs/models --log-dir runs/logs

# Multi-agent MAPPO + map (CTDE, ~15 min for 800k env steps on CPU)
python train_mappo.py --scenario colaborativo --mapa --models-dir runs/models --log-dir runs/logs

# IPPO ablation (decentralized local critic)
python train_mappo.py --scenario colaborativo --critic local --models-dir runs/models --log-dir runs/logs
```

### 4. Evaluate & Benchmark

Evaluations write isolated, manifest-tracked runs to `runs/eval/<run-id>/` and never overwrite `results/`:

```bash
# Quick smoke evaluation (5 episodes on colaborativo)
python evaluate.py --scenarios colaborativo --episodes 5 --allow-partial

# Full evaluation (100 paired episodes, exogena-v2 default; pass --dynamics reactiva-v1 for legacy)
python evaluate.py

# Multi-seed variance check (3 training seeds)
python evaluate_seeds.py --dynamics reactiva-v1

# Single-threaded CPU latency benchmark (p50/p95 ms per stage)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python benchmark.py --threads 1
```

To retrain every model and regenerate all evaluations and web exports from scratch (~1–2 h on 4 CPU cores):

```bash
./reproducir.sh
```

---

## Visualization & Plot Generation

### Regenerate Benchmark Figures

Generate `comparacion_un_dron.png` and `comparacion_enjambre.png` from any evaluation `resumen.csv` (including the published thesis results) without re-running episodes:

```bash
python evaluate.py --plot-from results/eval/resumen.csv --out-dir runs/figures
```

### Interactive Pygame Visualizer & Headless Snapshots

```bash
# Interactive window (SPACE pause, TAB switch policy, 1-9 scenario, N sensor mode, D dynamic obstacles)
python play.py --scenario colaborativo --mapa

# Headless PNG snapshot (works without a display)
python play.py --scenario show_luces --mapa --snapshot 25 --out runs/show_luces.png
```

### 3D Browser Simulator & Recorded Episode Viewer

Export fresh episodes or neural network weights for the browser viewers and serve `docs/` over HTTP (required for WebGL 2 / 3D Flight mode):

```bash
python export_episodes.py --episodes 5    # updates docs/episodios.js
python export_policies.py                 # exports 3-layer Tanh MLPs to docs/politicas.js
python -m http.server -d docs 8000
```

Then open:
- **Recorded episode comparison:** `http://localhost:8000/`
- **Interactive in-browser simulator:** `http://localhost:8000/simulador.html`

The 3D viewer includes token-free local scenes (**Andean Metropolis**, **Salta Hybrid**, and **Salta OpenStreetMap**, built from OpenStreetMap and Overture Maps footprints within ~1.2 km of Plaza 9 de Julio, Salta, Argentina; CC0 asset credits in [docs/assets/CREDITS.md](./docs/assets/CREDITS.md)). Optional photorealistic background tiles via **Cesium ion Community** or **Google Maps Platform** can be configured directly inside the viewer's 3D Flight panel without committing credentials.

---

## Simulation Dynamics & Reproducibility Notes

- **`reactiva-v1`**: Historical dynamics used for the published thesis CSVs in `results/eval/` (dynamic obstacles bounce when encountering a drone).
- **`exogena-v2`** (default in `evaluate.py`): Exogenous obstacle trajectories independent of drone actions, plus deterministic per-episode/step/drone LIDAR noise.
- **`exogena-v3`**: Exogenous obstacles with symmetric seeded tie-breaking for contested empty cells (yielding drones do not incur collisions; direct head-on swaps do).
- Every `evaluate.py`, `evaluate_seeds.py`, and `benchmark.py` run writes a `manifest.json` capturing git commit, package versions, exact scenario configs, episode seeds, and SHA-256 checkpoint hashes.

> Note: The thesis document proposes AirSim for full 3D physics; this repository implements a fast, deterministic 2D grid simulator so all RL experiments and statistical tests can be reproduced on any CPU without a GPU.

## License

MIT — see [LICENSE](./LICENSE).
