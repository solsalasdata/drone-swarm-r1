# Model Card — `drone-swarm-r1` Pretrained Policies (`models/`)

Software release: **v0.4.0**. The published success, collision, and mission-time figures below are unchanged from the verified thesis CSVs in `results/`.

## Model Overview

`models/` contains **49 pretrained CPU checkpoints** trained for the B.S. in Data Science thesis at Universidad Católica de Salta (UCASAL):

- **Single-drone PPO (`.zip`, Stable-Baselines3):** Trained on `estatico`, `dinamico`, `ruido_gps`, and `ruido_kalman` (3 seeds, with and without static-map BFS hint `--mapa` and visit-memory ablations `--sin-memoria`).
- **Multi-agent MAPPO / IPPO (`.pt`, PyTorch CTDE in `swarm/mappo.py`):** Parameter-shared decentralized actor (3-layer Tanh MLP, 128 hidden units) paired with either a centralized critic (MAPPO) or local critic (IPPO ablation), trained primarily on 4-drone `colaborativo` (including time-penalty reward shaping `--paso`, neighbor intent communication `--comm`, curriculum learning `--curriculum`, and 3M-step long-horizon checkpoints).

## Observation & Action Spaces

- **Action space (`Discrete(5)`):** `0 = hover`, `1 = up`, `2 = down`, `3 = left`, `4 = right`.
- **Base local observation (`248` floats):**
  - Relative vector to assigned goal `(dx, dy)` normalized by grid size (`2` floats), computed from the sensor-estimated position.
  - Goal-reached indicator (`1` float).
  - Local `7×7` egocentric window across **5 channels** (`245` floats): static obstacles/walls, dynamic obstacles at `t`, dynamic obstacles at `t-1`, other drones, and per-drone visit memory.
- **Optional observation flags (stored in `.pt` checkpoint `obs_flags`):**
  - `+ map` (`--mapa`): appends `4` clipped BFS distance-change scalars in `[-1, 1]` on the static map (`252` dims total).
  - `+ comm` (`--comm`): adds a 6th `7×7` channel encoding 1-step neighbor intended moves (`+49` dims).
  - `--sin-memoria`: ablation zeroing out the visit-memory channel.
- **Centralized critic input (CTDE training only):** Padded global state vector (`SwarmParallelEnv.state()`), not required at decentralized execution time.

## Verified Benchmark Metrics

All metrics are from **100 paired episodes per scenario and method** (shared seeds `10000–10099`; full CSVs in `results/` and statistical tests in [RESULTADOS.md](./RESULTADOS.md)).

### 1. Multi-Agent Swarm & Zero-Shot Scaling (4 → 8 → 16 Drones)

| Scenario (Drones, Grid) | Policy | Team Success | Collisions / Ep | Mission Time (steps) |
|---|---|---:|---:|---:|
| `colaborativo` (4, 12×12) | MAPPO + map | 95% | **0.51** | 36.0 |
| `colaborativo` (4, 12×12) | MAPPO + map + time (`--paso -1.0`) | 95% | 0.90 | **17.0** |
| `colaborativo` (4, 12×12) | Reactive A\* (privileged global state) | 97% | 1.45 | 17.2 |
| `escala_8` (8, 16×16, zero-shot) | MAPPO + map + comm + time (3M) | **97%** | **1.29** (-77% vs. A\*) | 40.8 |
| `escala_8` (8, 16×16, zero-shot) | Reactive A\* | 96% | 5.64 | 28.2 |
| `escala_16` (16, 20×20, zero-shot) | MAPPO + map + comm + time (3M) | **97%** | **4.46** (-58% vs. A\*) | 55.8 |
| `escala_16` (16, 20×20, zero-shot) | Reactive A\* | 97% | 10.64 | 35.7 |

### 2. Unseen Generalization & Light Show (H4: 5/5 Unseen Scenarios)

- **Single-drone `+ map` zero-shot:** `100%` success on `no_visto_grande` (16×16, `0.46` col/ep) and `no_visto_muros` (wall-gap mazes, `0.17` col/ep).
- **Sensor noise (`ruido_gps` / `ruido_kalman`):** PPO + map achieves `99%` (`0.74` col/ep, -89% vs. Reactive A\*) and `100%` (`0.53` col/ep) respectively.
- **Light Show (`show_luces`, 6 drones, V-formation from base, zero-shot):** MAPPO + map + time (`--paso -0.3`) achieves **89% / 91% / 94%** across 3 training seeds (mean **91.3%**, McNemar *p* < 0.001), surpassing the 80% H4 threshold across all 5 unseen scenarios.

### 3. PyBullet 3D Rigid-Body Physics Validation (`swarm/fisica3d.py`)

Policies act as high-level grid planners (`1.2 s` decision interval) over continuous 3D quadrotor dynamics (2 m cells, 1 kg drones, thrust-limited PD controller, Ornstein-Uhlenbeck wind gusts σ):

| Scenario & Wind (σ m/s²) | Policy | Success | Physical Collisions | Mission Time (s) |
|---|---|---:|---:|---:|
| `colaborativo`, σ = 0.0 | MAPPO + map + time (-1.0) | **99%** | **0.67** (-41% vs. A\*) | **19.9** |
| `colaborativo`, σ = 1.5 | MAPPO + map + time (-1.0) | **99%** | **0.68** | **20.1** |
| `colaborativo`, σ = 3.0 | MAPPO + map + time (-1.0) | 96% | 5.43 | 30.7 |
| `show_luces`, σ = 0.0 | MAPPO + map + time (-0.3) | 93% | **1.07** (-55% vs. A\*) | 39.8 |
| `show_luces`, σ = 0.0 | MAPPO + map + time (-1.0) | **100%** | 1.96 | 25.2 |

## Intended Use & Known Limitations

- **Intended use:** Academic benchmarking, reproducible multi-agent RL research, and interactive educational visualization (Pygame & Three.js web viewers). **Not** certified or safe for direct deployment on physical drone flight controllers.
- **Strong-wind degradation in 3D:** Under severe wind gusts (`σ = 3.0 m/s²`), grid-trained DRL degrades more than privileged Reactive A\* (`96%` / `5.43` collisions vs. `100%` / `4.29`).
- **Discrete high-level control:** Policies output 5 discrete 2D cardinal actions rather than continuous 3D thrust/attitude commands; vertical obstacle avoidance is delegated to the fixed-altitude PD controller in `swarm/fisica3d.py`.
- **Sensor noise scope:** GPS + LIDAR + Kalman noise was evaluated on single-drone scenarios (`ruido_gps`, `ruido_kalman`); multi-agent noisy localization and hardware-in-the-loop transfer remain future work.
- **Neighbor communication:** 3-seed ablations (`ablacion.py`) show 1-step neighbor intent communication (`--comm`) does not improve team success over local observations + static-map BFS hint.
