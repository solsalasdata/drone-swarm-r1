"""Exporta vuelos de la capa física 3D (PyBullet) para el visor 3D realista (docs/entorno3d.html).

    python export_3d.py          # escribe docs/escenas3d/*.json y docs/escenas3d/indice.json

Cada escena es un episodio real: las políticas entrenadas (MAPPO + mapa + recompensa por tiempo)
o A* reactivo deciden sobre la grilla y los drones vuelan en el mundo continuo de
swarm/fisica3d.py, con viento, inercia y choques medidos por PyBullet. El visor solo dibuja esas
posiciones (10 por segundo) sobre una ciudad o un parque; no inventa movimiento.
"""
import json
import os

import numpy as np
import torch

from swarm import scenarios
from swarm.astar import AStarAgent
from swarm.fisica3d import Physics3DSwarm, PhysicsConfig
from swarm.mappo import MAPPOPolicy
from swarm.utils import MODELS_DIR, ROOT

OUT = os.path.join(ROOT, "docs", "escenas3d")
BEST = "mappo_mapa_tiempo10_colaborativo_s0.pt"  # mejor modelo de la segunda etapa (RESULTADOS.md, sección 7)
BIG = "mappo_mapa_com_tiempo_largo_s0.pt"  # modelo de 3M pasos usado para 8 y 16 drones

# Logística y show: episodios típicos de evaluate_3d.py con viento σ = 1,5 (semillas 10026 y 10092, ambos
# métodos completan la misión con tiempo y choques cercanos a la mediana). 16 drones y rescate son
# demostraciones: esos escenarios no se evaluaron en 3D.
# (id, título, escenario, política, semilla, viento σ, ambiente del visor, descripción)
SCENES = [
    ("logistica-drl", "Logística urbana · DRL", "colaborativo", ("mappo", BEST), 10_026, 1.5, "ciudad",
     "4 drones de reparto cruzan una manzana con edificios y obstáculos móviles. MAPPO + mapa + recompensa por tiempo."),
    ("logistica-astar", "Logística urbana · A* reactivo", "colaborativo", ("astar", None), 10_026, 1.5, "ciudad",
     "El mismo episodio (misma semilla, mismo viento) resuelto por A* con rebúsqueda en cada paso."),
    ("show-drl", "Show de luces · DRL", "show_luces", ("mappo", BEST), 10_092, 1.5, "noche",
     "6 drones despegan de una base y forman una V. Escenario nunca visto en el entrenamiento."),
    ("show-astar", "Show de luces · A* reactivo", "show_luces", ("astar", None), 10_092, 1.5, "noche",
     "El mismo show resuelto por A* reactivo."),
    ("escala16-drl", "16 drones · DRL", "escala_16", ("mappo", BIG), 10_001, 1.5, "ciudad",
     "16 drones en una zona de 40 × 40 m, sin reentrenar. MAPPO + mapa + comunicación + tiempo (3M pasos)."),
    ("rescate-drl", "Búsqueda y rescate · DRL", "no_visto_enjambre", ("mappo", BEST), 10_003, 1.5, "bosque",
     "4 drones llegan a una formación en cuadrado entre árboles, con viento fuerte. Escenario no visto."),
]


class RecordingSwarm(Physics3DSwarm):
    """Igual que Physics3DSwarm, pero anota cada choque (un evento por par de cuerpos, como lo cuenta
    PyBullet) con su tiempo y los drones que participan, para que el visor lo marque."""

    def __init__(self, *a, **kw):
        self.events = []
        super().__init__(*a, **kw)

    def _count_contacts(self):
        # Misma lógica que Physics3DSwarm._count_contacts, más el registro del evento
        p, c = self.p, self.client
        for i, b in enumerate(self.drones):
            for cp in p.getContactPoints(bodyA=b, physicsClientId=c):
                other = cp[2]
                if other == self.ground:
                    continue
                if self.kind.get(other) == "dron" and b > other:
                    continue
                key = (min(b, other), max(b, other))
                last = self._last_touch.get(key, -np.inf)
                self._last_touch[key] = self.t_sim
                if self.t_sim - last > self.ph.contact_gap:
                    kind = self.kind.get(other, "columna")
                    self.collisions[kind] += 1
                    self.collisions_per_drone[i] += 1
                    drones = [i]
                    if kind == "dron":
                        j = self.drones.index(other)
                        self.collisions_per_drone[j] += 1
                        drones.append(j)
                    self.events.append({"t": round(self.t_sim, 2), "drones": drones, "tipo": kind})


def make_policy(kind, fname):
    if kind == "astar":
        return AStarAgent(replan=True), "A* reactivo"
    return MAPPOPolicy(os.path.join(MODELS_DIR, fname), deterministic=False), "MAPPO (" + fname.rsplit(".", 1)[0] + ")"


def r2(a):
    return np.round(np.asarray(a, float), 2).tolist()


def export_scene(sid, title, sc, pol, seed, wind, theme, desc):
    cfg = scenarios.get(sc)
    policy, label = make_policy(*pol)
    torch.manual_seed(seed)
    policy.reset()
    env = RecordingSwarm(cfg, PhysicsConfig(wind_sigma=wind), seed=seed)
    p, c = env.p, env.client
    columns = []
    for b in env.columns:
        (x, y, z), _ = p.getBasePositionAndOrientation(b, physicsClientId=c)
        columns.append([round(x, 2), round(y, 2), round(2 * z, 2)])
    starts = r2(env.positions())
    frames = [[0.0, r2(env.positions()), r2([p.getBasePositionAndOrientation(m, physicsClientId=c)[0] for m in env.movers])]]
    while not env.done:
        env.step(policy.act_all(env.sim))
    frames += [[round(t, 2), r2(pos), r2(mov)] for t, pos, mov in env.trace]
    if env.t_sim - frames[-1][0] > 1e-3:  # estado final real (la traza se guarda cada 0,1 s)
        frames.append([round(env.t_sim, 2), r2(env.positions()), r2([p.getBasePositionAndOrientation(m, physicsClientId=c)[0] for m in env.movers])])
    m = env.metrics()
    reach = [None if np.isnan(t) else round(float(t), 2) for t in env.reach_time]
    goals = [r2(env._center(g)) for g in env.sim.goals]
    env.close()
    scene = {
        "id": sid, "titulo": title, "descripcion": desc, "ambiente": theme,
        "escenario": sc, "politica": label, "semilla": seed, "viento_sigma": wind,
        "celda_m": env.ph.cell, "lado_m": env.ph.cell * cfg.size, "altura_crucero_m": env.ph.cruise_z,
        "radio_dron_m": env.ph.radius, "radio_movil_m": env.ph.obstacle_radius,
        "columnas": columns, "metas": goals, "inicios": starts, "llegada_s": reach,
        "choques": env.events, "metricas": m, "cuadros": frames,
    }
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"{sid}.json"), "w", encoding="utf-8") as f:
        json.dump(scene, f, ensure_ascii=False, separators=(",", ":"))
    print(f"{sid}: {len(frames)} cuadros, éxito {m['exito']}, tiempo {m['tiempo_s']:.1f} s, colisiones {m['colisiones']}")
    return {k: scene[k] for k in ("id", "titulo", "descripcion", "ambiente", "escenario", "politica", "semilla", "viento_sigma", "metricas")}


def main():
    index = [export_scene(*s) for s in SCENES]
    with open(os.path.join(OUT, "indice.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
