# Deep RL for Autonomous Drone Swarm Path Planning (`drone-swarm-r1`)

Reproducible Deep Reinforcement Learning framework for autonomous single-drone and multi-agent drone swarm path planning, developed for the **B.S. in Data Science Thesis (UCASAL — Universidad Católica de Salta)**. It benchmarks **PPO**, **MAPPO (Centralized Training, Decentralized Execution)**, **IPPO**, and **map-assisted DRL (`+ map`)** against classical **Reactive A\*** and **Fixed-Plan A\*** across static, dynamic, sensor-noisy (GPS + LIDAR + Kalman filter), formation, and unseen generalization scenarios.

**Resources:** [Full Thesis (PDF, ES)](./Drone_Swarm_DRL_Salas.pdf) | [Defense Slides (PDF, ES)](./Presentacion_Sol_Salas.pdf) | [Full Statistical Report (ES)](./RESULTADOS.md) | [Model Card](./MODEL_CARD.md) | [Live Demo (GitHub Pages)](https://solsalasdata.github.io/drone-swarm-r1/) | [Live Simulator](https://solsalasdata.github.io/drone-swarm-r1/simulador.html) | [Live 3D Physics Viewer](https://solsalasdata.github.io/drone-swarm-r1/entorno3d.html)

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

### Stage 2: Swarm Scaling (8 & 16 Drones), Reward Shaping & 3D Physics

#### Zero-Shot Scaling to 8 & 16 Drones (Policies Trained on 4 Drones)

Decentralized MAPPO actors trained exclusively on 4-drone `colaborativo` transfer zero-shot to **8 drones (`16x16`, `escala_8`)** and **16 drones (`20x20`, `escala_16`)** (100 paired episodes, `results/mejoras/`):

| Swarm Size | Method | Team Success | Collisions / Ep | Mission Time (steps) |
|---:|---|---:|---:|---:|
| **8 drones** | **MAPPO + map + comm + time (3M steps)** | **97%** | **1.29** (**-77%** vs. A\*, *p* < 0.001) | 40.8 |
| 8 drones | MAPPO + map + time (`--paso -1.0`) | 96% | 5.20 | 28.8 |
| 8 drones | Reactive A\* (privileged global state) | 96% | 5.64 | 28.2 |
| 8 drones | Fixed-Plan A\* | 15% | 228.6 | 80.1 |
| **16 drones** | **MAPPO + map + comm + time (3M steps)** | **97%** | **4.46** (**-58%** vs. A\*, *p* < 0.001) | 55.8 |
| 16 drones | MAPPO + map + time (`--paso -1.0`) | **97%** | 11.15 | 39.9 |
| 16 drones | Reactive A\* (privileged global state) | **97%** | 10.64 | 35.7 |
| 16 drones | Fixed-Plan A\* | 2% | 749.0 | 108.6 |

- **Light show >80% (H4: 5/5 unseen scenarios):** Increasing the per-step time penalty (`--paso -0.3`) lifts zero-shot `show_luces` success from **79% to 89% / 91% / 94%** across 3 training seeds (mean **91.3%**, McNemar *p* < 0.001). With `--paso -1.0`, 4-drone `colaborativo` mission time drops from **36.0 to 17.0 steps**, matching Reactive A\* (`17.2` steps, *p* = 0.83) while beating Fixed-Plan A\* by **29–64%** across all five swarm scenarios.
- **3-Seed Ablation (`ablacion.py`):** Static-map hint, per-drone visit memory (removing memory drops `show_luces` from 79.7% to 47.3%), time-penalty reward shaping, and Kalman fusion under noisy GPS deliver the largest gains; centralized critics help zero-shot transfer to `show_luces` (+8.4 pp, *p* = 0.021), while 1-step neighbor intent communication (`--comm`) does not improve success.

![Swarm scaling to 8 and 16 drones](results/figures/escalado_enjambre.png)
![Stage 2 swarm improvements](results/figures/mejoras_enjambre.png)

#### PyBullet 3D Physics Validation (`swarm/fisica3d.py`)

Trained grid policies are evaluated as high-level planners (1.2 s decision interval) over continuous 3D rigid-body physics in **PyBullet**: 2 m grid cells, 5–10 m obstacle columns, moving spherical obstacles, 1 kg drones at 3 m cruise altitude with a thrust-limited PD controller (max 6 m/s², 3 m/s), Ornstein-Uhlenbeck wind gusts (σ ∈ {0, 1.5, 3.0} m/s²), and contact-based collision detection (`results/fisica3d/`):

| Scenario & Wind (σ m/s²) | Method | Success | Physical Collisions | Mission Time (s) |
|---|---|---:|---:|---:|
| `colaborativo`, σ = 0.0 | **MAPPO + map + time (-1.0)** | **99%** | **0.67** (**-41%**, *p* = 0.005) | **19.9** |
| `colaborativo`, σ = 0.0 | Reactive A\* | 99% | 1.13 | 20.2 |
| `colaborativo`, σ = 1.5 | **MAPPO + map + time (-1.0)** | **99%** | **0.68** | **20.1** |
| `colaborativo`, σ = 1.5 | Reactive A\* | 100% | 1.17 | 19.5 |
| `colaborativo`, σ = 3.0 | MAPPO + map + time (-1.0) | 96% | 5.43 | 30.7 |
| `colaborativo`, σ = 3.0 | Reactive A\* | 100% | 4.29 | 25.4 |
| `show_luces`, σ = 0.0 | **MAPPO + map + time (-0.3)** | 93% | **1.07** (**-55%**, *p* < 0.001) | 39.8 |
| `show_luces`, σ = 0.0 | MAPPO + map + time (-1.0) | **100%** | 1.96 | 25.2 |
| `show_luces`, σ = 0.0 | Reactive A\* | 99% | 2.40 | 22.0 |

Policies trained on the 2D grid transfer directly to inertia and moderate wind (σ = 1.5 m/s²), matching Reactive A\* in mission time with fewer physical contacts; under strong wind (σ = 3.0 m/s²), DRL degrades more than privileged Reactive A\*.

![PyBullet 3D physics validation](results/figures/fisica3d.png)
![3-seed ablation study](results/figures/ablacion.png)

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
| Core simulator | `swarm/core.py` | `GridSwarm` 2D grid, 5 actions (`hover/up/down/left/right`), 7x7 5-channel (+ optional communication) local observation, 4-dim static-map BFS `route_hint`, visit-memory toggle, padded `global_state`, `reactiva-v1` / `exogena-v2` / `exogena-v3` dynamics |
| Scenarios | `swarm/scenarios.py` | 12 experimental scenarios (10 Stage-1 scenarios + `escala_8` 8-drone and `escala_16` 16-drone scaling scenarios + `curriculum_sampler`) |
| 3D Physics layer | `swarm/fisica3d.py` | PyBullet rigid-body 3D flight layer with PD thrust controller, Ornstein-Uhlenbeck wind gusts, and physical contact collision tracking |
| Sensors & Kalman | `swarm/sensors.py` | Noisy GPS, odometry, LIDAR bit-flip noise, and `KalmanFilter2D` sensor fusion |
| RL environments | `swarm/envs.py` | `DroneNavEnv` (Gymnasium) and `SwarmParallelEnv` (PettingZoo Parallel API with global `state()`) |
| MAPPO / IPPO | `swarm/mappo.py` | PyTorch CTDE implementation with parameter-shared 3-layer Tanh MLP actor, centralized/local critic, curriculum sampler, and checkpoint `obs_flags` |
| A\* baselines | `swarm/astar.py` | `AStarAgent(replan=True)` (reactive) and `AStarAgent(replan=False)` (fixed-plan with monotonic BFS re-entry) |
| Policy catalog & runner | `swarm/policies.py`, `swarm/episode.py` | Checkpoint registry, SB3/MAPPO/A\*/Random adapters, and unified `run_episode()` |
| Training CLIs | `train.py`, `train_mappo.py` | Single-drone PPO and multi-agent MAPPO/IPPO training with `--mapa`, `--comm`, `--sin-memoria`, `--paso`, `--colision`, `--ent`, `--curriculum`, `--dynamics`, `--models-dir`, `--log-dir` |
| Evaluation & benchmarks | `evaluate.py`, `evaluate_seeds.py`, `evaluate_mejoras.py`, `evaluate_3d.py`, `ablacion.py`, `benchmark.py` | Paired evaluation (Holm-corrected paired *t* & exact McNemar), 3-seed variance & ablation, 8/16-drone scaling, PyBullet 3D physics evaluation, CPU p50/p95 latency |
| Visualization & web export | `play.py`, `figuras_mejoras.py`, `videos.py`, `export_episodes.py`, `export_policies.py`, `export_3d.py`, `docs/` | Pygame viewer, Wilson-CI figures, MP4/GIF clips, Three.js 3D browser simulator, and realistic Three.js PyBullet 3D viewer (`docs/entorno3d.html`) |
| Unified CLI | `swarm/cli.py` | `drone-swarm` console entrypoint (`info`, `inspect`, `summary`, `check-docs`, `benchmark`, `eval`, `train`, `export-web`) |
| Published artifacts | `models/`, `results/`, `MODEL_CARD.md` | Pretrained `.zip`/`.pt` checkpoints, model card, evaluation/ablation/3D-physics CSVs, training curves, Wilson-CI figures, and videos |
| Tests & CI | `tests/`, `.github/workflows/`, `scripts/check_docs.py` | Unit, API, regression, Stage-2/3D-scene parity, CLI entrypoint, docs integrity, and Python/JS parity tests + Ruff, strict mypy, coverage & GitHub Pages deploy |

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
python -m pip install -e '.[eval,dev,viz,physics]'
```

> Install only the lightweight simulator core with `pip install -e .`, or pick extras individually: `[train]`, `[eval]`, `[physics]`, `[viz]`, `[dev]`.

### 2. Unified CLI (`drone-swarm`)

Installing the package registers the `drone-swarm` console entrypoint (`swarm/cli.py`). Inspection, published-summary export, and docs checks run in-process; training, evaluation, and web export still wrap the repository workflows without changing any root script flags:

```bash
drone-swarm --help
drone-swarm info                                               # version, scenarios, checkpoints, backends
drone-swarm inspect                                            # list registered scenarios
drone-swarm inspect colaborativo --mapa --json                 # scenario shape and observation size
drone-swarm summary --suite eval --scenario colaborativo       # published CSV metrics as Markdown
drone-swarm summary --suite fisica3d --format json             # same metrics as JSON
drone-swarm check-docs                                         # validate docs/ HTML, scenes, and relative paths
drone-swarm eval --scenarios colaborativo --episodes 5 --allow-partial
drone-swarm eval --suite 3d --jobs 4                           # PyBullet 3D suite
drone-swarm benchmark --episodes 5 --threads 1                 # CPU p50/p95 latency
drone-swarm train --algo mappo --scenario colaborativo --mapa --models-dir runs/models --log-dir runs/logs
drone-swarm export-web --target all                            # regenerate docs/ viewer assets
```

### 3. Run Tests, Type Checking & Lint

```bash
ruff check .
mypy --strict swarm
pytest -q --cov=swarm --cov-report=term-missing
python scripts/check_docs.py
```

> Python-to-JavaScript parity tests (`tests/test_simulador_js.py`, `tests/test_web_viewer.py`) automatically run when Node.js is on `PATH` (CI pins Node `24.22.3`).

### 4. Train Policies

Pretrained thesis checkpoints already live in `models/`. To train into an isolated directory without overwriting published checkpoints:

```bash
# Single-drone PPO / PPO + map (~8-10 min for 1M steps on CPU)
python train.py --scenario dinamico --mapa --models-dir runs/models --log-dir runs/logs

# Multi-agent MAPPO + map (CTDE, ~15 min for 800k env steps on CPU)
python train_mappo.py --scenario colaborativo --mapa --models-dir runs/models --log-dir runs/logs

# Multi-agent MAPPO + map + time reward shaping (Stage 2)
python train_mappo.py --scenario colaborativo --mapa --paso -1.0 --models-dir runs/models --log-dir runs/logs

# IPPO ablation (decentralized local critic)
python train_mappo.py --scenario colaborativo --critic local --models-dir runs/models --log-dir runs/logs
```

### 5. Evaluate & Benchmark

Evaluations write isolated, manifest-tracked runs to `runs/eval/<run-id>/` and never overwrite `results/`:

```bash
# Quick smoke evaluation (5 episodes on colaborativo)
python evaluate.py --scenarios colaborativo --episodes 5 --allow-partial

# Full evaluation (100 paired episodes, exogena-v2 default; pass --dynamics reactiva-v1 for legacy)
python evaluate.py

# Multi-seed variance check (3 training seeds)
python evaluate_seeds.py --dynamics reactiva-v1

# Stage 2: swarm scaling (8/16 drones), PyBullet 3D physics, 3-seed ablation & Wilson-CI plots
python evaluate_mejoras.py --jobs 4       # results/mejoras/
python evaluate_3d.py --jobs 4            # results/fisica3d/
python ablacion.py --jobs 4               # results/ablacion/
python figuras_mejoras.py && python videos.py

# Single-threaded CPU latency benchmark (p50/p95 ms per stage)
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python benchmark.py --threads 1
```

To retrain every model and regenerate all evaluations and web exports from scratch (~4 h on 4 CPU cores):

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

### Interactive 3D Physics Viewer, Browser Simulator & Recorded Episodes

**Live demos (auto-deployed from `docs/` via GitHub Pages):**
- **Recorded episode comparison:** https://solsalasdata.github.io/drone-swarm-r1/
- **Interactive in-browser policy simulator:** https://solsalasdata.github.io/drone-swarm-r1/simulador.html
- **Realistic Three.js PyBullet 3D Physics Viewer:** https://solsalasdata.github.io/drone-swarm-r1/entorno3d.html

GitHub Pages must be enabled once in the repository settings: **Settings → Pages → Build and deployment → Source: GitHub Actions**. The default `GITHUB_TOKEN` cannot create the Pages site. After that switch, `.github/workflows/pages.yml` validates `docs/` with `scripts/check_docs.py` and publishes the three viewers. Relative asset paths work when the site is served under `/drone-swarm-r1/`.

The viewers share keyboard shortcuts (`docs/visor.js`): Space pauses, arrows or `S` step, `R` restarts. The 2D pages show a live delta between the left and right panels; the 3D viewer shows DRL vs Reactive A* deltas from `docs/escenas3d/indice.json` on paired scenes.

To export fresh episodes, neural network weights, or PyBullet 3D flight scenes and serve `docs/` locally over HTTP (required for WebGL 2 / Three.js):

```bash
python export_episodes.py --episodes 5    # updates docs/episodios.js
python export_policies.py                 # exports 3-layer Tanh MLPs to docs/politicas.js
python export_3d.py                       # exports real PyBullet 3D flights to docs/escenas3d/
python -m http.server -d docs 8000
```

Then open:
- **Realistic Three.js 3D Physics Viewer (`docs/entorno3d.html`):** `http://localhost:8000/entorno3d.html` — replays real PyBullet 3D trajectories (10 Hz, with propeller tilt, wind drift, trails, physical collisions, and cinematic/free/overhead/chase cameras) across **urban logistics (daytime city)**, **night light show (park)**, **16-drone scaling**, and **forest search & rescue**. Verified against `results/fisica3d/episodios.csv` by `tests/test_escenas3d.py`; MP4 clips live in `results/videos/entorno3d_*.mp4`.
- **Interactive in-browser simulator (`docs/simulador.html`):** `http://localhost:8000/simulador.html` — includes presets up to 8 and 16 drones and Stage-2 time-reward/communication policies.
- **Recorded episode comparison (`docs/index.html`):** `http://localhost:8000/`

The 3D viewer includes token-free local scenes (**Andean Metropolis**, **Salta Hybrid**, and **Salta OpenStreetMap**, built from OpenStreetMap and Overture Maps footprints within ~1.2 km of Plaza 9 de Julio, Salta, Argentina; CC0 asset credits in [docs/assets/CREDITS.md](./docs/assets/CREDITS.md)). Optional photorealistic background tiles via **Cesium ion Community** or **Google Maps Platform** can be configured directly inside the viewer's 3D Flight panel without committing credentials.

---

## Simulation Dynamics & Reproducibility Notes

- **`reactiva-v1`**: Historical dynamics used for the published thesis CSVs in `results/eval/` (dynamic obstacles bounce when encountering a drone).
- **`exogena-v2`** (default in `evaluate.py`): Exogenous obstacle trajectories independent of drone actions, plus deterministic per-episode/step/drone LIDAR noise.
- **`exogena-v3`**: Exogenous obstacles with symmetric seeded tie-breaking for contested empty cells (yielding drones do not incur collisions; direct head-on swaps do).
- Every `evaluate.py`, `evaluate_seeds.py`, and `benchmark.py` run writes a `manifest.json` capturing git commit, package versions, exact scenario configs, episode seeds, and SHA-256 checkpoint hashes.

> Note: The thesis document proposes AirSim for full 3D physics; this repository pairs a fast, deterministic 2D grid simulator (for CPU-reproducible RL training and statistical tests) with a PyBullet 3D rigid-body validation layer (`swarm/fisica3d.py`) and an interactive Three.js 3D flight viewer (`docs/entorno3d.html`).

## Citation

If you use this codebase, pretrained checkpoints, or benchmark results, please use the GitHub **Cite this repository** button ([CITATION.cff](./CITATION.cff)) or cite:

```bibtex
@thesis{salas2026droneswarm,
  author      = {Salas, Sol Brenda},
  title       = {Planificaci{\'o}n de trayectorias para enjambres de drones aut{\'o}nomos mediante aprendizaje por refuerzo profundo},
  type        = {B.S. Thesis (Licenciatura en Ciencia de Datos)},
  institution = {Universidad Cat{\'o}lica de Salta (UCASAL)},
  year        = {2026},
  url         = {https://github.com/solsalasdata/drone-swarm-r1}
}
```

## License

MIT — see [LICENSE](./LICENSE).
