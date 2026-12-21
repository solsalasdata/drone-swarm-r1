"""Capa física 3D con PyBullet para validar las políticas fuera de la grilla.

Las políticas (PPO, MAPPO, A*) siguen decidiendo sobre la grilla, como un planificador de alto
nivel, pero el vuelo ocurre en un mundo continuo en 3D con física de cuerpo rígido:

- Cada celda mide `cell` metros. Los obstáculos estáticos son columnas (cajas) de altura
  variable; los dinámicos son esferas que se desplazan de forma continua entre celdas, a la
  altura de vuelo, siguiendo la misma lógica aleatoria que en la grilla.
- Cada dron es un cuerpo rígido (esfera, `mass` kg) que despega desde el suelo. Un controlador
  PD de posición con límites de aceleración y velocidad lo lleva hacia el centro de la celda
  elegida por la política; además recibe ráfagas de viento (proceso de Ornstein-Uhlenbeck) y
  arrastre aerodinámico.
- Las colisiones se miden con los contactos físicos de PyBullet (dron contra columna, dron
  contra obstáculo móvil y dron contra dron), no con la regla de la grilla. Un choque empuja
  físicamente al dron.
- En cada decisión, la posición física se lleva a la celda que la contiene; esa es la
  posición que usan la observación de la política y A*.

Es una aproximación de "punto masa con empuje limitado", no un modelo aerodinámico de
cuadricóptero con hélices; sirve para medir si lo aprendido en la grilla sobrevive a la inercia,
el viento y la geometría continua.
"""
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .core import ACTIONS, GridSwarm, ScenarioConfig


@dataclass
class PhysicsConfig:
    cell: float = 2.0  # metros por celda
    cruise_z: float = 3.0  # altura de vuelo (m)
    decision_dt: float = 1.2  # segundos entre decisiones de la política
    sim_hz: int = 120  # frecuencia de la simulación física
    mass: float = 1.0  # kg
    radius: float = 0.25  # radio del dron (m)
    obstacle_radius: float = 0.6  # radio de los obstáculos móviles (m)
    kp: float = 8.0
    kd: float = 5.0
    a_max: float = 6.0  # aceleración horizontal máxima (m/s²)
    v_max: float = 3.0  # velocidad horizontal máxima (m/s)
    drag: float = 0.15  # arrastre lineal (1/s)
    wind_sigma: float = 0.0  # intensidad de las ráfagas (m/s² de aceleración equivalente)
    wind_tau: float = 2.0  # tiempo de correlación del viento (s)
    reach_tol: float = 0.5  # distancia horizontal a la meta para considerarla alcanzada (m)
    contact_gap: float = 0.5  # s sin contacto para que un nuevo contacto del mismo par cuente como otro choque


class Physics3DSwarm:
    """Episodio de enjambre con física 3D. Uso:

        env = Physics3DSwarm(scenario_cfg, PhysicsConfig(wind_sigma=1.0), seed=10000)
        while not env.done:
            env.step(policy.act_all(env.sim))
        env.metrics()
    """

    def __init__(self, cfg: ScenarioConfig, phys: PhysicsConfig | None = None, seed: int | None = None, gui: bool = False):
        import pybullet as p

        self.p = p
        self.cfg = cfg
        self.ph = phys or PhysicsConfig()
        self.sim = GridSwarm(cfg, seed=seed)
        self.sim.reset()
        self.wind_rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(5)[4])
        self.client = p.connect(p.GUI if gui else p.DIRECT)
        p.resetSimulation(physicsClientId=self.client)
        p.setGravity(0, 0, -9.81, physicsClientId=self.client)
        p.setTimeStep(1.0 / self.ph.sim_hz, physicsClientId=self.client)
        self._build_world()
        n = self.sim.n
        self.t_sim = 0.0
        self.decisions = 0
        self.reached = np.zeros(n, bool)
        self.reach_time = np.full(n, np.nan)
        self.collisions = {"columna": 0, "movil": 0, "dron": 0}
        self.collisions_per_drone = np.zeros(n, int)
        self._last_touch: dict[tuple[int, int], float] = {}
        self.path_m = np.zeros(n)
        self.energy = np.zeros(n)  # integral de |fuerza de control| dt (N·s), aproximación del gasto
        self.wind = np.zeros((n, 2))
        self.targets = np.array([self._center(c) for c in self.sim.pos])
        self.trace: list[tuple[float, np.ndarray, np.ndarray]] = []  # posiciones para gráficos o video

    # ------------------------------------------------------------------ mundo
    def _center(self, cell: Sequence[float] | np.ndarray, z: float | None = None) -> np.ndarray:
        L = self.ph.cell
        return np.array([(cell[0] + 0.5) * L, (cell[1] + 0.5) * L, self.ph.cruise_z if z is None else z])

    def _build_world(self) -> None:
        p, c, L = self.p, self.client, self.ph.cell
        ground = p.createCollisionShape(p.GEOM_PLANE, physicsClientId=c)
        self.ground = p.createMultiBody(0, ground, physicsClientId=c)
        h_rng = np.random.default_rng(int(self.sim.static.sum()) + 7)
        self.columns = []
        for x, y in np.argwhere(self.sim.static):
            h = float(h_rng.uniform(5.0, 10.0))
            half = [0.47 * L, 0.47 * L, h / 2]
            col = p.createCollisionShape(p.GEOM_BOX, halfExtents=half, physicsClientId=c)
            vis = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=[0.45, 0.47, 0.52, 1], physicsClientId=c)
            self.columns.append(p.createMultiBody(0, col, vis, basePosition=[(x + 0.5) * L, (y + 0.5) * L, h / 2], physicsClientId=c))
        # Bordes del área de vuelo (paredes invisibles bajas no hacen falta: se recorta el objetivo)
        r = self.ph.obstacle_radius
        sph = p.createCollisionShape(p.GEOM_SPHERE, radius=r, physicsClientId=c)
        vis = p.createVisualShape(p.GEOM_SPHERE, radius=r, rgbaColor=[0.93, 0.27, 0.28, 1], physicsClientId=c)
        self.movers = [p.createMultiBody(0, sph, vis, basePosition=self._center(d).tolist(), physicsClientId=c) for d in self.sim.dyn]
        dr = self.ph.radius
        dsh = p.createCollisionShape(p.GEOM_SPHERE, radius=dr, physicsClientId=c)
        dvis = p.createVisualShape(p.GEOM_SPHERE, radius=dr, rgbaColor=[0.15, 0.49, 0.88, 1], physicsClientId=c)
        self.drones = []
        for cell in self.sim.pos:
            pos = self._center(cell, z=dr + 0.01)
            b = p.createMultiBody(self.ph.mass, dsh, dvis, basePosition=pos.tolist(), physicsClientId=c)
            p.changeDynamics(b, -1, linearDamping=0.0, angularDamping=0.9, restitution=0.3, physicsClientId=c)
            self.drones.append(b)
        self.kind = {b: "columna" for b in self.columns}
        self.kind.update({b: "movil" for b in self.movers})
        self.kind.update({b: "dron" for b in self.drones})

    # --------------------------------------------------------------- estado
    def positions(self) -> np.ndarray:
        return np.array([self.p.getBasePositionAndOrientation(b, physicsClientId=self.client)[0] for b in self.drones])

    def velocities(self) -> np.ndarray:
        return np.array([self.p.getBaseVelocity(b, physicsClientId=self.client)[0] for b in self.drones])

    def _cell_of(self, xyz: Sequence[float] | np.ndarray) -> np.ndarray:
        """Celda de la grilla que contiene la posición física (si cae en una columna, la libre más cercana)."""
        L, s = self.ph.cell, self.cfg.size
        c = np.clip(np.floor(np.asarray(xyz[:2]) / L).astype(int), 0, s - 1)
        if not self.sim.static[c[0], c[1]]:
            return np.asarray(c)
        free = np.argwhere(~self.sim.static)
        centers = (free + 0.5) * L
        nearest = free[np.argmin(np.linalg.norm(centers - np.asarray(xyz[:2]), axis=1))]
        return np.asarray(nearest)

    @property
    def done(self) -> bool:
        return bool(self.reached.all()) or self.decisions >= self.cfg.max_steps

    # ------------------------------------------------------------------ paso
    def step(self, actions: Sequence[int] | np.ndarray) -> None:
        p, c, ph, sim = self.p, self.client, self.ph, self.sim
        actions = np.asarray(actions, int).reshape(sim.n)
        s = self.cfg.size
        # 1) Objetivo de cada dron: centro de la celda elegida (la política no ve la física)
        cells = sim.pos.copy()
        for i in range(sim.n):
            if self.reached[i]:
                cells[i] = sim.goals[i]
                continue
            cells[i] = np.clip(sim.pos[i] + ACTIONS[actions[i]], 0, s - 1)
        self.targets = np.array([self._center(cc) for cc in cells])
        # 2) Obstáculos móviles: misma lógica aleatoria que la grilla, con interpolación continua
        #    Las órdenes de vuelo no cuentan como ocupación: los choques los resuelve PyBullet
        sim.prev_dyn = sim.dyn.copy()
        sim._move_dynamic(np.zeros(sim.n, bool), agents=False)
        # 3) Vuelo
        n_sub = int(round(ph.decision_dt * ph.sim_hz))
        dt = 1.0 / ph.sim_hz
        g = np.array([0, 0, 9.81])
        prev = self.positions()
        for k in range(n_sub):
            frac = (k + 1) / n_sub
            for m, b in enumerate(self.movers):
                xy = (1 - frac) * self._center(sim.prev_dyn[m]) + frac * self._center(sim.dyn[m])
                p.resetBasePositionAndOrientation(b, xy.tolist(), [0, 0, 0, 1], physicsClientId=c)
            pos, vel = self.positions(), self.velocities()
            # viento (Ornstein-Uhlenbeck)
            if ph.wind_sigma > 0:
                self.wind += -self.wind / ph.wind_tau * dt + ph.wind_sigma * np.sqrt(2 * dt / ph.wind_tau) * self.wind_rng.standard_normal(self.wind.shape)
            for i, b in enumerate(self.drones):
                err = self.targets[i] - pos[i]
                a = ph.kp * err - ph.kd * vel[i]
                ah = a[:2]
                nh = np.linalg.norm(ah)
                if nh > ph.a_max:
                    ah = ah * ph.a_max / nh
                vh = vel[i][:2]
                if np.linalg.norm(vh) > ph.v_max:  # frena si supera la velocidad máxima
                    ah = ah - 2.0 * (vh - vh / np.linalg.norm(vh) * ph.v_max)
                az = float(np.clip(a[2], -5.0, 5.0))
                f_ctrl = ph.mass * (np.array([ah[0], ah[1], az]) + g)
                f_ext = ph.mass * np.array([self.wind[i, 0], self.wind[i, 1], 0.0]) - ph.mass * ph.drag * vel[i]
                p.applyExternalForce(b, -1, (f_ctrl + f_ext).tolist(), pos[i].tolist(), p.WORLD_FRAME, physicsClientId=c)
                self.energy[i] += np.linalg.norm(f_ctrl) * dt
            p.stepSimulation(physicsClientId=c)
            self.t_sim += dt
            self._count_contacts()
            now = self.positions()
            self.path_m += np.linalg.norm(now[:, :2] - prev[:, :2], axis=1)
            prev = now
            for i in range(sim.n):
                if not self.reached[i] and np.linalg.norm(now[i, :2] - self._center(sim.goals[i])[:2]) < ph.reach_tol and now[i, 2] > 1.0:
                    self.reached[i] = True
                    self.reach_time[i] = self.t_sim
            if k % 12 == 0:
                movers = np.array([p.getBasePositionAndOrientation(b, physicsClientId=c)[0] for b in self.movers]).reshape(-1, 3)
                self.trace.append((self.t_sim, now.copy(), movers))
        # 4) La grilla sigue a la física: celda actual, metas alcanzadas, memoria y sensores
        self.decisions += 1
        sim.t += 1
        now = self.positions()
        for i in range(sim.n):
            cell = self._cell_of(now[i])
            sim.pos[i] = cell
            sim.visits[i, cell[0], cell[1]] += 1
            if self.reached[i]:
                sim.reached[i] = True
                sim.pos[i] = sim.goals[i]
            sim.est[i] = sim.sensors[i].step(sim.pos[i], np.zeros(2))

    def _count_contacts(self) -> None:
        """Cuenta cada choque entre un dron y otro cuerpo. Un contacto continuo, o rebotes del mismo
        par separados por menos de `contact_gap` segundos, cuentan como un solo choque."""
        p, c = self.p, self.client
        for i, b in enumerate(self.drones):
            for cp in p.getContactPoints(bodyA=b, physicsClientId=c):
                other = cp[2]
                if other == self.ground:
                    continue
                if self.kind.get(other) == "dron" and b > other:
                    continue  # el par de drones se procesa una sola vez (desde el de menor id)
                key = (min(b, other), max(b, other))
                last = self._last_touch.get(key, -np.inf)
                self._last_touch[key] = self.t_sim
                if self.t_sim - last > self.ph.contact_gap:
                    kind = self.kind.get(other, "columna")
                    self.collisions[kind] += 1
                    self.collisions_per_drone[i] += 1
                    if kind == "dron":
                        self.collisions_per_drone[self.drones.index(other)] += 1

    def metrics(self) -> dict[str, Any]:
        t_end = np.where(np.isnan(self.reach_time), self.decisions * self.ph.decision_dt, self.reach_time)
        return {
            "exito": int(self.reached.all()),
            "fraccion_en_meta": float(self.reached.mean()),
            "colisiones": int(sum(self.collisions.values())),
            "col_columna": self.collisions["columna"],
            "col_movil": self.collisions["movil"],
            "col_dron": self.collisions["dron"],
            "tiempo_s": float(t_end.max()) if self.reached.all() else self.cfg.max_steps * self.ph.decision_dt,
            "decisiones": self.decisions,
            "recorrido_m": float(self.path_m.sum()),
            "energia_Ns": float(self.energy.sum()),
        }

    def close(self) -> None:
        self.p.disconnect(physicsClientId=self.client)
