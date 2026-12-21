"""Simulador de grilla 2D para uno o varios drones.

Es el núcleo común de todos los entornos del proyecto:
- `swarm.envs.DroneNavEnv` (Gymnasium, un dron) y
- `swarm.envs.SwarmParallelEnv` (PettingZoo, N drones).

Características (alineadas con el Cap. 5 de la tesis):
- Metas y posiciones iniciales aleatorias, siempre alcanzables.
- Obstáculos estáticos (aleatorios o en forma de muros con huecos).
- Obstáculos dinámicos que se mueven en cada paso con una dirección persistente.
- Colisiones con obstáculos y entre drones (se cuentan, penalizan y el dron no avanza).
- Límite de pasos (truncamiento) y metas en formación para el caso de espectáculos de luces.
- Sensores ruidosos (GPS, odometría, LIDAR) y filtro de Kalman (`swarm.sensors`).
"""
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from .sensors import PositionSensor, SensorConfig, noisy_lidar

# Acciones: 0 = quedarse (hover), 1 = arriba, 2 = abajo, 3 = izquierda, 4 = derecha
ACTIONS = np.array([[0, 0], [0, 1], [0, -1], [-1, 0], [1, 0]], dtype=np.int64)
N_ACTIONS = len(ACTIONS)
OBS_SCALE = 10.0  # escala fija para el vector a la meta (independiente del tamaño de grilla)
# Canales de la ventana local: estáticos+bordes, dinámicos (t), dinámicos (t-1), otros drones,
# memoria de celdas ya visitadas por el propio dron (ayuda a salir de callejones sin salida)
N_CHANNELS = 5
VISIT_CAP = 4.0
N_HINT = 4  # largo de la pista global (una entrada por dirección de movimiento)
LEGACY_DYNAMICS = "reactiva-v1"
EXOGENOUS_DYNAMICS = "exogena-v2"
SYMMETRIC_DYNAMICS = "exogena-v3"
DYNAMICS = (LEGACY_DYNAMICS, EXOGENOUS_DYNAMICS, SYMMETRIC_DYNAMICS)


def _priority(seed: int, step: int, cell: int) -> int:
    # MurmurHash3 finalizer; same unsigned arithmetic as the browser.
    x = (seed ^ (step * 0x9E3779B9) ^ cell) & 0xFFFFFFFF
    x = ((x ^ (x >> 16)) * 0x85EBCA6B) & 0xFFFFFFFF
    x = ((x ^ (x >> 13)) * 0xC2B2AE35) & 0xFFFFFFFF
    return x ^ (x >> 16)


@dataclass
class RewardConfig:
    step: float = -0.1  # costo por paso (tiempo de misión / energía)
    progress: float = 1.0  # por cada celda que se acerca a la meta (distancia BFS)
    goal: float = 10.0  # al llegar a la meta
    collision: float = -5.0  # choque con obstáculo u otro dron
    wall: float = -0.5  # intento de salir de la grilla
    sharing: float = 0.0  # 0 = recompensa individual, 1 = totalmente compartida (promedio del equipo)


@dataclass
class ScenarioConfig:
    name: str = "estatico"
    size: int = 10
    n_agents: int = 1
    n_static: int = 8
    n_dynamic: int = 0
    move_prob: float = 0.7  # probabilidad de que un obstáculo dinámico se mueva en un paso
    turn_prob: float = 0.2  # probabilidad de cambiar de dirección
    max_steps: int = 60
    layout: str = "aleatorio"  # "aleatorio" | "muros"
    formation: str = "aleatoria"  # "aleatoria" | "linea" | "cuadrado" | "v"
    start_zone: str = "aleatoria"  # "aleatoria" | "base" (filas inferiores, como plataforma de despegue)
    view_radius: int = 3
    # Pista global: para cada una de las 4 direcciones, cuánto cambia la distancia a la meta
    # sobre el mapa estático (la misma información que usa A*). Variante "PPO + mapa".
    global_hint: bool = False
    # Comunicación entre drones: cada dron difunde la celda a la que planea moverse (la que
    # indica su propia pista de mapa) y los vecinos la ven como un canal extra de la ventana local.
    comm: bool = False
    # Memoria de celdas visitadas en la observación (se puede apagar para la ablación).
    memory: bool = True
    # Relleno del estado global para entrenar con varios escenarios a la vez (crítico central):
    # 0 = sin relleno (n_agents y size del propio escenario).
    pad_agents: int = 0
    pad_size: int = 0
    min_goal_frac: float = 0.7  # distancia mínima inicio-meta, como fracción del tamaño de la grilla
    sensor: SensorConfig = field(default_factory=SensorConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    dynamics: str = LEGACY_DYNAMICS

    def __post_init__(self) -> None:
        if self.dynamics not in DYNAMICS:
            raise ValueError(f"Dinámica desconocida: {self.dynamics}")

    def with_(self, **kw: Any) -> "ScenarioConfig":
        return replace(self, **kw)

    @property
    def window(self) -> int:
        return 2 * self.view_radius + 1

    @property
    def n_channels(self) -> int:
        return N_CHANNELS + int(self.comm)

    @property
    def obs_dim(self) -> int:
        return 3 + self.n_channels * self.window**2 + (N_HINT if self.global_hint else 0)

    @property
    def state_dim(self) -> int:
        n = max(self.n_agents, self.pad_agents)
        size = max(self.size, self.pad_size)
        return 5 * n + 2 * size**2 + 1


def bfs_distances(blocked: np.ndarray, goal: Sequence[int] | np.ndarray) -> np.ndarray:
    """Distancia mínima (en pasos) desde cada celda a `goal`, evitando celdas bloqueadas."""
    size = blocked.shape[0]
    dist = np.full(blocked.shape, np.inf)
    gx, gy = int(goal[0]), int(goal[1])
    dist[gx, gy] = 0
    q = deque([(gx, gy)])
    while q:
        x, y = q.popleft()
        for dx, dy in ACTIONS[1:]:
            nx, ny = x + dx, y + dy
            if 0 <= nx < size and 0 <= ny < size and not blocked[nx, ny] and dist[nx, ny] == np.inf:
                dist[nx, ny] = dist[x, y] + 1
                q.append((nx, ny))
    return dist


def formation_offsets(kind: str, n: int) -> np.ndarray:
    """Desplazamientos relativos de las metas para una formación de n drones."""
    if kind == "linea":
        return np.array([[2 * i, 0] for i in range(n)])
    if kind == "cuadrado":
        side = int(np.ceil(np.sqrt(n)))
        return np.array([[2 * (i % side), 2 * (i // side)] for i in range(n)])
    if kind == "v":
        pts = [[0, 0]]
        k = 1
        while len(pts) < n:
            pts.append([-k, k])
            if len(pts) < n:
                pts.append([k, k])
            k += 1
        arr = np.array(pts)
        return np.asarray(arr - arr.min(axis=0), dtype=np.int64)
    raise ValueError(kind)


class GridSwarm:
    """Estado y dinámica del enjambre. Todas las posiciones son (x, y) enteros."""

    def __init__(self, cfg: ScenarioConfig, seed: int | None = None):
        self.cfg = cfg
        self.seed(seed)
        self.n = cfg.n_agents
        self.t = 0

    # ------------------------------------------------------------------ reset
    def seed(self, seed: int | None) -> None:
        """Crea flujos aleatorios independientes para el mapa, los obstáculos móviles, el LIDAR y
        los sensores de posición. Así, con la misma semilla, el mundo evoluciona igual sin importar
        cuántas lecturas haga cada método (comparaciones pareadas justas)."""
        ss = np.random.SeedSequence(seed)
        assert isinstance(ss.entropy, int)
        self.priority_seed = ss.entropy & 0xFFFFFFFF
        self.episode = 0
        layout, dyn, lidar, sensors = ss.spawn(4)
        self.rng = np.random.default_rng(layout)
        self.dyn_rng = np.random.default_rng(dyn)
        self.lidar_rng = np.random.default_rng(lidar)
        self.sensor_rng = np.random.default_rng(sensors)

    def _static_layout(self) -> np.ndarray:
        cfg, size = self.cfg, self.cfg.size
        blocked = np.zeros((size, size), dtype=bool)
        if cfg.layout == "muros":
            # Muros verticales u horizontales con 1-2 huecos (escenario estructurado, no visto en entrenamiento)
            n_walls = max(1, size // 5)
            for w in range(n_walls):
                pos = int((w + 1) * size / (n_walls + 1))
                gaps = self.rng.choice(size, size=self.rng.integers(1, 3), replace=False)
                vertical = self.rng.random() < 0.5
                for k in range(size):
                    if k in gaps:
                        continue
                    if vertical:
                        blocked[pos, k] = True
                    else:
                        blocked[k, pos] = True
        free = np.argwhere(~blocked)
        idx = self.rng.choice(len(free), size=min(cfg.n_static, len(free)), replace=False)
        blocked[tuple(free[idx].T)] = True
        return blocked

    def _sample_goals(self, free_mask: np.ndarray) -> np.ndarray:
        cfg = self.cfg
        if cfg.formation == "aleatoria" or self.n == 1:
            cells = np.argwhere(free_mask)
            return cells[self.rng.choice(len(cells), size=self.n, replace=False)]
        offs = formation_offsets(cfg.formation, self.n)
        span = offs.max(axis=0)
        for _ in range(200):
            origin = np.array(
                [self.rng.integers(0, cfg.size - span[0]), self.rng.integers(cfg.size // 3, cfg.size - span[1])]
            )
            goals = origin + offs
            if np.all(free_mask[goals[:, 0], goals[:, 1]]):
                return np.asarray(goals, dtype=np.int64)
        raise RuntimeError("no se pudo ubicar la formación")

    def _sample_starts(self, free_mask: np.ndarray) -> np.ndarray:
        mask = free_mask.copy()
        if self.cfg.start_zone == "base":
            mask[:, 2:] = False
        cells = np.argwhere(mask)
        return cells[self.rng.choice(len(cells), size=self.n, replace=False)]

    def reset(self) -> None:
        cfg = self.cfg
        for _ in range(500):
            static = self._static_layout()
            free = ~static
            if cfg.start_zone == "base":
                static[:, :2] = False  # la plataforma de despegue queda libre
                free = ~static
            goals = self._sample_goals(free)
            free_s = free.copy()
            free_s[goals[:, 0], goals[:, 1]] = False
            starts = self._sample_starts(free_s)
            dists = [bfs_distances(static, g) for g in goals]
            min_d = max(1, int(cfg.min_goal_frac * cfg.size))
            if all(np.isfinite(d[s[0], s[1]]) and d[s[0], s[1]] >= min_d for d, s in zip(dists, starts, strict=True)):
                break
        else:  # pragma: no cover
            raise RuntimeError("no se pudo generar un escenario alcanzable")

        self.static = static
        self.goals = goals.astype(np.int64)
        self.pos = starts.astype(np.int64)
        self.start_pos = self.pos.copy()
        self.dist_maps = dists
        self.reached = np.zeros(self.n, dtype=bool)
        self.collisions = np.zeros(self.n, dtype=np.int64)
        self.path_len = np.zeros(self.n, dtype=np.int64)
        self.visits = np.zeros((self.n, cfg.size, cfg.size), dtype=np.float32)
        for i, p in enumerate(self.pos):
            self.visits[i, p[0], p[1]] += 1
        self.reach_time = np.full(self.n, -1, dtype=np.int64)
        self.t = 0

        # Obstáculos dinámicos: celdas libres, lejos de inicios y metas
        taken = static.copy()
        for p in list(self.pos) + list(self.goals):
            taken[max(0, p[0] - 1) : p[0] + 2, max(0, p[1] - 1) : p[1] + 2] = True
        cells = np.argwhere(~taken)
        k = min(cfg.n_dynamic, len(cells))
        self.dyn = cells[self.rng.choice(len(cells), size=k, replace=False)].astype(np.int64) if k else np.zeros((0, 2), np.int64)
        self.dyn_heading = self.rng.integers(1, N_ACTIONS, size=len(self.dyn))
        self.prev_dyn = self.dyn.copy()
        self.episode += 1
        if cfg.dynamics != LEGACY_DYNAMICS:
            self.lidar_episode_seed = int(self.lidar_rng.integers(2**63))

        self.sensors = []
        for _ in range(self.n):
            gps_seed, odom_seed = self.sensor_rng.integers(2**63, size=2)
            self.sensors.append(PositionSensor(cfg.sensor, np.random.default_rng(gps_seed), np.random.default_rng(odom_seed)))
        self.est = np.array([s.reset(p) for s, p in zip(self.sensors, self.pos, strict=True)])

    # ------------------------------------------------------------------- step
    def _in_bounds(self, p: Sequence[int] | np.ndarray) -> bool:
        return bool(0 <= p[0] < self.cfg.size and 0 <= p[1] < self.cfg.size)

    def dyn_mask(self, previous: bool = False) -> np.ndarray:
        cells = self.prev_dyn if previous else self.dyn
        m = np.zeros_like(self.static)
        if len(cells):
            m[cells[:, 0], cells[:, 1]] = True
        return m

    def _move_obstacles(self, collided: np.ndarray) -> None:
        cfg = self.cfg
        self.prev_dyn = self.dyn.copy()
        if not len(self.dyn):
            return
        exogenous = cfg.dynamics != LEGACY_DYNAMICS
        occ_agents = set() if exogenous else {tuple(p) for p in self.pos}
        goal_cells = {tuple(g) for g in self.goals}
        u = self.dyn_rng.random((len(self.dyn), 4))
        for k in range(len(self.dyn)):
            if u[k, 0] < cfg.turn_prob:
                self.dyn_heading[k] = 1 + int(u[k, 1] * (N_ACTIONS - 1))
            if u[k, 2] >= cfg.move_prob:
                continue
            bounce = 1 + int(u[k, 3] * (N_ACTIONS - 1))
            p = self.dyn[k] + ACTIONS[self.dyn_heading[k]]
            if not self._in_bounds(p) or self.static[p[0], p[1]] or tuple(p) in goal_cells:
                self.dyn_heading[k] = bounce
                continue
            if any(np.array_equal(p, d) for d in self.dyn):
                continue
            if tuple(p) in occ_agents:
                for i in range(self.n):
                    if not self.reached[i] and np.array_equal(self.pos[i], p):
                        collided[i] = True
                self.dyn_heading[k] = bounce
                continue
            self.dyn[k] = p
        if exogenous:
            # El obstáculo conserva su trayectoria aunque termine el paso sobre un dron.
            occupied = self.dyn_mask()
            collided |= ~self.reached & occupied[self.pos[:, 0], self.pos[:, 1]]

    def _resolve_conflicts(self, target: np.ndarray, collided: np.ndarray) -> None:
        if self.cfg.dynamics == SYMMETRIC_DYNAMICS:
            self._resolve_seeded_conflicts(target, collided)
            return
        for _ in range(self.n):
            changed = False
            for i in range(self.n):
                if np.array_equal(target[i], self.pos[i]):
                    continue
                for j in range(self.n):
                    if i == j:
                        continue
                    same_cell = np.array_equal(target[i], target[j])
                    swap = np.array_equal(target[i], self.pos[j]) and np.array_equal(target[j], self.pos[i])
                    if same_cell or swap:
                        target[i] = self.pos[i]
                        collided[i] = True
                        changed = True
                        break
            if not changed:
                break

    def _resolve_seeded_conflicts(self, target: np.ndarray, collided: np.ndarray) -> None:
        origins = [tuple(int(v) for v in p) for p in self.pos]
        occupants = {p: i for i, p in enumerate(origins)}
        moves = {i: tuple(int(v) for v in p) for i, p in enumerate(target) if tuple(int(v) for v in p) != origins[i]}
        swaps = {
            i
            for i, p in moves.items()
            if (occ := occupants.get(p)) is not None and moves.get(occ) == origins[i]
        }
        for i in swaps:
            target[i] = self.pos[i]
            collided[i] = True
            del moves[i]

        groups: dict[tuple[int, ...], list[int]] = {}
        for i, p in moves.items():
            groups.setdefault(p, []).append(i)
        episode_seed = self.priority_seed + (self.episode - 1) * 0x6D2B79F5
        waiting: list[tuple[int, tuple[int, ...]]] = []
        for p, contenders in groups.items():
            if len(contenders) < 2 or (p in occupants and occupants[p] not in moves):
                continue
            winner = min(contenders, key=lambda i: _priority(
                episode_seed, self.t, int(origins[i][0]) * self.cfg.size + int(origins[i][1])))
            waiting.extend((i, p) for i in contenders if i != winner)
        for i, _ in waiting:
            target[i] = self.pos[i]
            del moves[i]

        while True:
            blocked = [i for i, p in moves.items() if p in occupants and occupants[p] not in moves]
            if not blocked:
                break
            for i in blocked:
                target[i] = self.pos[i]
                collided[i] = True
                del moves[i]
        for i, p in waiting:
            if p in occupants and occupants[p] not in moves:
                collided[i] = True

    def step(self, actions: Sequence[int] | np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        cfg, rc = self.cfg, self.cfg.reward
        actions = np.asarray(actions, dtype=np.int64).reshape(self.n)
        self.t += 1
        rewards = np.zeros(self.n)
        collided = np.zeros(self.n, dtype=bool)
        wall = np.zeros(self.n, dtype=bool)
        old = self.pos.copy()
        dyn = self.dyn_mask()

        # 1) Movimiento propuesto de cada dron
        target = self.pos.copy()
        for i in range(self.n):
            if self.reached[i]:
                continue
            p = self.pos[i] + ACTIONS[actions[i]]
            if not self._in_bounds(p):
                wall[i] = True
            elif self.static[p[0], p[1]] or (
                dyn[p[0], p[1]] and (cfg.dynamics == LEGACY_DYNAMICS or actions[i] != 0)
            ):
                collided[i] = True
            else:
                target[i] = p

        # 2) Conflictos entre drones: misma celda destino o intercambio de posiciones
        self._resolve_conflicts(target, collided)
        self.pos = target

        # 3) Obstáculos dinámicos
        self._move_obstacles(collided)

        # 4) Recompensas, métricas y sensores
        newly = np.zeros(self.n, dtype=bool)
        for i in range(self.n):
            if self.reached[i]:
                continue
            d_old = self.dist_maps[i][old[i][0], old[i][1]]
            d_new = self.dist_maps[i][self.pos[i][0], self.pos[i][1]]
            moved = not np.array_equal(old[i], self.pos[i])
            self.path_len[i] += int(moved)
            self.visits[i, self.pos[i][0], self.pos[i][1]] += 1
            rewards[i] += rc.step + rc.progress * (d_old - d_new)
            if collided[i]:
                rewards[i] += rc.collision
                self.collisions[i] += 1
            if wall[i]:
                rewards[i] += rc.wall
            if np.array_equal(self.pos[i], self.goals[i]):
                rewards[i] += rc.goal
                self.reached[i] = True
                self.reach_time[i] = self.t
                newly[i] = True
            disp = (self.pos[i] - old[i]).astype(np.float64)
            self.est[i] = self.sensors[i].step(self.pos[i], disp)

        if rc.sharing > 0 and self.n > 1:
            active = ~self.reached | newly
            team = rewards[active].mean() if active.any() else 0.0
            rewards = np.where(active, (1 - rc.sharing) * rewards + rc.sharing * team, 0.0)

        info = {
            "collided": collided,
            "est_error": np.linalg.norm(self.est - self.pos, axis=1),
        }
        return rewards, info

    def _move_dynamic(self, collided: np.ndarray, agents: bool = True) -> None:
        """Mueve los obstáculos dinámicos un paso (con su propio generador aleatorio).
        Si un obstáculo intenta entrar en la celda de un dron activo, marca la colisión y rebota.
        Con agents=False los drones no cuentan como ocupación (la física 3D resuelve los contactos)."""
        cfg = self.cfg
        if len(self.dyn):
            occ_agents = {tuple(p) for p in self.pos} if agents else set()
            goal_cells = {tuple(g) for g in self.goals}
            # Cantidad fija de muestras por obstáculo y paso: el azar de los obstáculos no depende de los drones
            u = self.dyn_rng.random((len(self.dyn), 4))
            for k in range(len(self.dyn)):
                if u[k, 0] < cfg.turn_prob:
                    self.dyn_heading[k] = 1 + int(u[k, 1] * (N_ACTIONS - 1))
                if u[k, 2] >= cfg.move_prob:
                    continue
                bounce = 1 + int(u[k, 3] * (N_ACTIONS - 1))
                p = self.dyn[k] + ACTIONS[self.dyn_heading[k]]
                if not self._in_bounds(p) or self.static[p[0], p[1]] or tuple(p) in goal_cells:
                    self.dyn_heading[k] = bounce
                    continue
                if any(np.array_equal(p, d) for d in self.dyn):
                    continue
                if tuple(p) in occ_agents:
                    # El obstáculo impacta a un dron activo: colisión, el obstáculo rebota
                    for i in range(self.n):
                        if not self.reached[i] and np.array_equal(self.pos[i], p):
                            collided[i] = True
                    self.dyn_heading[k] = bounce
                    continue
                self.dyn[k] = p

    @property
    def all_reached(self) -> bool:
        return bool(self.reached.all())

    @property
    def timeout(self) -> bool:
        return self.t >= self.cfg.max_steps

    # ------------------------------------------------------------ observación
    def intent_cell(self, j: int) -> np.ndarray | None:
        """Celda a la que el dron j planea moverse según su propia pista de mapa (mensaje que
        difunde a sus vecinos). Se calcula con su posición estimada, no con la real."""
        if self.reached[j]:
            return None
        h = self.route_hint(j)
        c = np.clip(np.rint(self.est[j]).astype(np.int64), 0, self.cfg.size - 1)
        k = int(np.argmin(h))
        if h[k] >= 0:
            return np.asarray(c)
        nb = c + ACTIONS[k + 1]
        return np.asarray(nb if self._in_bounds(nb) else c)

    def local_window(self, i: int, comm: bool | None = None, memory: bool | None = None) -> np.ndarray:
        """Ventana local centrada en el dron i (canales: estáticos+bordes, dinámicos ahora,
        dinámicos en el paso anterior —da la velocidad—, otros drones, celdas visitadas)."""
        r, w = self.cfg.view_radius, self.cfg.window
        x0, y0 = self.pos[i]
        others = np.zeros_like(self.static)
        for j in range(self.n):
            if j != i:
                others[self.pos[j][0], self.pos[j][1]] = True
        comm = self.cfg.comm if comm is None else comm
        memory = self.cfg.memory if memory is None else memory
        visited = np.minimum(self.visits[i], VISIT_CAP) / VISIT_CAP if memory else np.zeros(self.static.shape, np.float32)
        layers = [self.static, self.dyn_mask(), self.dyn_mask(previous=True), others, visited]
        if comm:
            intents = np.zeros(self.static.shape, np.float32)
            for j in range(self.n):
                if j != i:
                    c = self.intent_cell(j)
                    if c is not None:
                        intents[c[0], c[1]] = 1.0
            layers.append(intents)
        maps = np.stack(layers).astype(np.float32)
        nch = len(layers)
        padded = np.zeros((nch, self.cfg.size + 2 * r, self.cfg.size + 2 * r), dtype=np.float32)
        padded[0] = 1.0  # fuera de la grilla = obstáculo (borde)
        padded[:, r:-r, r:-r] = maps
        out = padded[:, x0 : x0 + w, y0 : y0 + w].copy()
        flip = self.cfg.sensor.lidar_flip_prob
        if flip > 0:
            rng = (np.random.default_rng([self.lidar_episode_seed, self.t, i])
                   if self.cfg.dynamics != LEGACY_DYNAMICS else self.lidar_rng)
            out[:3] = noisy_lidar(out[:3], flip, rng)
        return np.asarray(out)

    def route_hint(self, i: int) -> np.ndarray:
        """Pista global del dron i: para arriba, abajo, izquierda y derecha, el cambio de la
        distancia a la meta (búsqueda en anchura sobre el mapa estático), recortado a [-1, 1].
        -1 = esa dirección acerca a la meta; +1 = aleja o está bloqueada. Usa la posición
        ESTIMADA (GPS o Kalman), igual que A*, así que hereda el ruido de los sensores."""
        out = np.zeros(N_HINT, dtype=np.float32)
        if self.reached[i]:
            return out
        size = self.cfg.size
        c = np.clip(np.rint(self.est[i]).astype(np.int64), 0, size - 1)
        dist = self.dist_maps[i]
        nbs = []
        for a in range(1, N_ACTIONS):
            nb = c + ACTIONS[a]
            nbs.append(dist[nb[0], nb[1]] if 0 <= nb[0] < size and 0 <= nb[1] < size else np.inf)
        d0 = dist[c[0], c[1]]
        if not np.isfinite(d0):  # la estimación cayó sobre un obstáculo
            finite = [d for d in nbs if np.isfinite(d)]
            if not finite:
                return out
            d0 = min(finite) + 1
        for k, d in enumerate(nbs):
            out[k] = float(np.clip(d - d0, -1.0, 1.0) if np.isfinite(d) else 1.0)
        return out

    def observe(self, i: int, hint: bool | None = None, comm: bool | None = None, memory: bool | None = None) -> np.ndarray:
        rel = (self.goals[i] - self.est[i]) / OBS_SCALE
        head = np.array([rel[0], rel[1], float(self.reached[i])], dtype=np.float32)
        parts = [head, self.local_window(i, comm=comm, memory=memory).ravel()]
        if self.cfg.global_hint if hint is None else hint:
            parts.append(self.route_hint(i))
        return np.concatenate(parts).astype(np.float32)

    def global_state(self) -> np.ndarray:
        """Estado global (solo para el crítico centralizado en CTDE)."""
        s = self.cfg.size
        agents = np.concatenate([self.pos / s, self.goals / s, self.reached[:, None]], axis=1).ravel()
        n_pad = max(0, self.cfg.pad_agents - self.n)
        P = max(s, self.cfg.pad_size)
        st = np.zeros((P, P), np.float32)
        st[:s, :s] = self.static
        dy = np.zeros((P, P), np.float32)
        dy[:s, :s] = self.dyn_mask()
        return np.concatenate(
            [agents, np.zeros(5 * n_pad), st.ravel(), dy.ravel(), [self.t / self.cfg.max_steps]]
        ).astype(np.float32)

    # ------------------------------------------------------------------ texto
    def render_text(self) -> str:
        size = self.cfg.size
        grid = [["." for _ in range(size)] for _ in range(size)]
        for x, y in np.argwhere(self.static):
            grid[y][x] = "#"
        for x, y in self.dyn:
            grid[y][x] = "o"
        for x, y in self.goals:
            grid[y][x] = "G"
        for i, (x, y) in enumerate(self.pos):
            grid[y][x] = str(i % 10)
        return "\n".join("".join(row) for row in reversed(grid))
