"""Graba videos (MP4 y GIF) de episodios del simulador para las slides y la defensa.

    python videos.py            # escribe results/videos/*.mp4 y *.gif

Clips:
- enjambre_drl_vs_astar: el mismo episodio de 'colaborativo' con MAPPO + mapa + recompensa por
  tiempo (izquierda) y con A* reactivo (derecha).
- show_luces: el show de luces (6 drones, formación en V, nunca visto en el entrenamiento) con
  el mismo modelo y con A* reactivo.
- escala_16: 16 drones en una grilla de 20×20 (MAPPO + mapa + comunicación + tiempo, 3M pasos).
- fisica3d: el episodio de 'colaborativo' volado en la capa física 3D (PyBullet), con viento.
Necesita ffmpeg para el MP4.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import animation
from matplotlib.patches import Circle, Rectangle

from swarm import scenarios
from swarm.astar import AStarAgent
from swarm.core import GridSwarm
from swarm.mappo import MAPPOPolicy
from swarm.utils import MODELS_DIR, RESULTS_DIR

OUT = os.path.join(RESULTS_DIR, "videos")
DRONE_COLORS = ["#257de0", "#00b894", "#f2a600", "#6a4ce2", "#ee7fac", "#008a17", "#f47230", "#3a2a8c"]


def record(policy, cfg, seed):
    """Corre un episodio y devuelve los cuadros (estado en cada paso)."""
    torch.manual_seed(seed)
    sim = GridSwarm(cfg, seed=seed)
    sim.reset()
    policy.reset()
    frames = [(sim.pos.copy(), sim.dyn.copy(), sim.reached.copy(), int(sim.collisions.sum()))]
    while not (sim.all_reached or sim.timeout):
        sim.step(policy.act_all(sim))
        frames.append((sim.pos.copy(), sim.dyn.copy(), sim.reached.copy(), int(sim.collisions.sum())))
    return sim, frames


def draw_grid(ax, sim, frames, k, title):
    ax.clear()
    s = sim.cfg.size
    ax.set_xlim(0, s)
    ax.set_ylim(0, s)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor("#fafafa")
    for x, y in np.argwhere(sim.static):
        ax.add_patch(Rectangle((x, y), 1, 1, color="#5b5f6b"))
    pos, dyn, reached, col = frames[min(k, len(frames) - 1)]
    for i, g in enumerate(sim.goals):
        c = DRONE_COLORS[i % len(DRONE_COLORS)]
        ax.add_patch(Rectangle((g[0] + 0.12, g[1] + 0.12), 0.76, 0.76, fill=False, lw=1.8, ec=c))
    for d in dyn:
        ax.add_patch(Circle((d[0] + 0.5, d[1] + 0.5), 0.38, color="#ec4647"))
    for i in range(sim.n):
        c = DRONE_COLORS[i % len(DRONE_COLORS)]
        tr = np.array([f[0][i] for f in frames[: k + 1]]) + 0.5
        ax.plot(tr[:, 0], tr[:, 1], color=c, lw=1.2, alpha=0.6)
        ax.add_patch(Circle((pos[i][0] + 0.5, pos[i][1] + 0.5), 0.33, color=c, ec="white", lw=1.5 if not reached[i] else 3))
    step = min(k, len(frames) - 1)
    done = f"  ✓ {int(reached.sum())}/{sim.n} en meta"
    ax.set_title(f"{title}\npaso {step}  ·  colisiones {col}{done}", fontsize=10)


def grid_clip(name, panels, fps=4):
    """panels: lista de (título, sim, frames). Mismo episodio, varios métodos lado a lado."""
    n_frames = max(len(f) for _, _, f in panels) + 4
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 5.0))
    axes = np.atleast_1d(axes)

    def update(k):
        for ax, (title, sim, fr) in zip(axes, panels, strict=True):
            draw_grid(ax, sim, fr, k, title)
        return []

    anim = animation.FuncAnimation(fig, update, frames=n_frames, interval=1000 / fps)
    fig.tight_layout()
    os.makedirs(OUT, exist_ok=True)
    anim.save(os.path.join(OUT, f"{name}.mp4"), writer=animation.FFMpegWriter(fps=fps, bitrate=1800), dpi=110)
    anim.save(os.path.join(OUT, f"{name}.gif"), writer=animation.PillowWriter(fps=fps), dpi=70)
    plt.close(fig)
    print(f"{name}: {n_frames} cuadros")


def physics_clip(name, policy, cfg, seed, wind=1.5, width=800, height=500):
    import pybullet as p

    from swarm.fisica3d import Physics3DSwarm, PhysicsConfig

    torch.manual_seed(seed)
    policy.reset()
    env = Physics3DSwarm(cfg, PhysicsConfig(wind_sigma=wind), seed=seed)
    L = env.ph.cell * cfg.size
    view = p.computeViewMatrix(cameraEyePosition=[L * 0.5, -L * 0.18, L * 0.62], cameraTargetPosition=[L * 0.5, L * 0.5, 0],
                               cameraUpVector=[0, 0, 1], physicsClientId=env.client)
    proj = p.computeProjectionMatrixFOV(fov=62, aspect=width / height, nearVal=0.1, farVal=200, physicsClientId=env.client)
    # Marcas de las metas (visuales, sin colisión)
    for i, g in enumerate(env.sim.goals):
        c = matplotlib.colors.to_rgba(DRONE_COLORS[i % len(DRONE_COLORS)])
        vs = p.createVisualShape(p.GEOM_CYLINDER, radius=0.6, length=0.05, rgbaColor=[c[0], c[1], c[2], 0.8], physicsClientId=env.client)
        p.createMultiBody(0, -1, vs, basePosition=env._center(g, z=0.03).tolist(), physicsClientId=env.client)
    for i, b in enumerate(env.drones):
        c = matplotlib.colors.to_rgba(DRONE_COLORS[i % len(DRONE_COLORS)])
        p.changeVisualShape(b, -1, rgbaColor=list(c), physicsClientId=env.client)
    frames = []

    def snap():
        img = p.getCameraImage(width, height, view, proj, renderer=p.ER_TINY_RENDERER, physicsClientId=env.client)[2]
        frames.append(np.reshape(img, (height, width, 4))[:, :, :3].astype(np.uint8))

    snap()
    while not env.done:
        env.step(policy.act_all(env.sim))
        snap()
    m = env.metrics()
    env.close()
    for _ in range(4):
        frames.append(frames[-1])
    fig, ax = plt.subplots(figsize=(width / 100, height / 100 + 0.4))
    ax.axis("off")
    im = ax.imshow(frames[0])
    ttl = ax.set_title("", fontsize=9)

    def update(k):
        im.set_data(frames[k])
        ttl.set_text(f"Física 3D (PyBullet), viento σ={wind} m/s²  ·  decisión {min(k, m['decisiones'])}")
        return [im]

    anim = animation.FuncAnimation(fig, update, frames=len(frames), interval=250)
    fig.tight_layout()
    anim.save(os.path.join(OUT, f"{name}.mp4"), writer=animation.FFMpegWriter(fps=4, bitrate=2000), dpi=100)
    anim.save(os.path.join(OUT, f"{name}.gif"), writer=animation.PillowWriter(fps=4), dpi=60)
    plt.close(fig)
    print(f"{name}: {len(frames)} cuadros, métricas {m}")


def model(fname):
    return MAPPOPolicy(os.path.join(MODELS_DIR, fname), deterministic=False)


def main():
    os.makedirs(OUT, exist_ok=True)
    seed = 10_001  # episodios elegidos donde ambos métodos completan la misión (ver results/mejoras/episodios.csv)
    best = "mappo_mapa_tiempo10_colaborativo_s0.pt"
    cfg = scenarios.get("colaborativo")
    a = record(model(best), cfg, seed)
    b = record(AStarAgent(replan=True), cfg, seed)
    grid_clip("enjambre_drl_vs_astar", [("MAPPO + mapa + tiempo (paso −1,0)", *a), ("A* reactivo", *b)])
    show = scenarios.get("show_luces")
    grid_clip("show_luces", [("MAPPO + mapa + tiempo (show no visto)", *record(model(best), show, 10_045)),
                             ("A* reactivo", *record(AStarAgent(replan=True), show, 10_045))])
    big = "mappo_mapa_com_tiempo_largo_s0.pt"
    grid_clip("escala_16", [("16 drones (no visto), MAPPO + mapa + com. + tiempo", *record(model(big), scenarios.get("escala_16"), seed))], fps=5)
    physics_clip("fisica3d", model(best), cfg, seed)


if __name__ == "__main__":
    main()
