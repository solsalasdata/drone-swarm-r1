// Simulador de enjambre en grilla 2D para el navegador.
// Es una traducción directa de swarm/core.py, swarm/sensors.py y swarm/astar.py:
// misma dinámica, mismas observaciones y mismas recompensas. Solo cambia el generador
// aleatorio (mulberry32 en vez del de NumPy), así que una semilla no da el mismo mapa que en Python.
(function (root) {
  "use strict";
  const ACTIONS = [[0, 0], [0, 1], [0, -1], [-1, 0], [1, 0]];
  const N_ACTIONS = 5, N_CHANNELS = 5, VISIT_CAP = 4, OBS_SCALE = 10, N_HINT = 4;

  // ------------------------------------------------------------ azar
  function mulberry32(a) {
    a = a >>> 0;
    const r = function () {
      a = (a + 0x6D2B79F5) >>> 0;
      let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    r.int = (lo, hi) => lo + Math.floor(r() * (hi - lo)); // [lo, hi)
    r.normal = (mu, sd) => { let u = 0; while (u === 0) u = r(); return mu + sd * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r()); };
    r.choice = (n, k) => { // k índices distintos de [0, n)
      const idx = [...Array(n).keys()];
      for (let i = 0; i < k; i++) { const j = i + Math.floor(r() * (n - i)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
      return idx.slice(0, k);
    };
    return r;
  }
  function spawn(seed, k) { // flujos independientes, como SeedSequence.spawn
    const base = mulberry32(seed * 2654435761 + 12345);
    return [...Array(k)].map(() => mulberry32(Math.floor(base() * 4294967296)));
  }
  function priority(seed, step, cell) {
    let x = seed ^ Math.imul(step, 0x9E3779B9) ^ cell;
    x = Math.imul(x ^ (x >>> 16), 0x85EBCA6B);
    x = Math.imul(x ^ (x >>> 13), 0xC2B2AE35);
    return (x ^ (x >>> 16)) >>> 0;
  }

  // ------------------------------------------------------------ escenarios (swarm/scenarios.py)
  const PRESETS = {
    estatico: { size: 10, n_agents: 1, n_static: 18, n_dynamic: 0, max_steps: 60 },
    dinamico: { size: 10, n_agents: 1, n_static: 12, n_dynamic: 8, max_steps: 60 },
    ruido_gps: { size: 10, n_agents: 1, n_static: 12, n_dynamic: 8, max_steps: 60, sensor: "gps", gps_sigma: 1.0, lidar_flip: 0.05 },
    ruido_kalman: { size: 10, n_agents: 1, n_static: 12, n_dynamic: 8, max_steps: 60, sensor: "kalman", gps_sigma: 1.0, lidar_flip: 0.05 },
    no_visto_grande: { size: 16, n_agents: 1, n_static: 45, n_dynamic: 16, max_steps: 120 },
    no_visto_muros: { size: 12, n_agents: 1, layout: "muros", n_static: 6, n_dynamic: 4, max_steps: 100 },
    no_visto_rapido: { size: 10, n_agents: 1, n_static: 12, n_dynamic: 12, move_prob: 1.0, turn_prob: 0.4, max_steps: 60 },
    colaborativo: { size: 12, n_agents: 4, n_static: 14, n_dynamic: 6, max_steps: 60, min_goal_frac: 0.5, sharing: 0.5 },
    show_luces: { size: 12, n_agents: 6, n_static: 8, n_dynamic: 4, max_steps: 60, formation: "v", min_goal_frac: 0.3, start_zone: "base", sharing: 0.5 },
    no_visto_enjambre: { size: 12, n_agents: 4, n_static: 18, n_dynamic: 8, move_prob: 0.9, max_steps: 70, formation: "cuadrado", min_goal_frac: 0.3, sharing: 0.5 },
    escala_8: { size: 16, n_agents: 8, n_static: 24, n_dynamic: 10, max_steps: 90, min_goal_frac: 0.5, sharing: 0.5 },
    escala_16: { size: 20, n_agents: 16, n_static: 38, n_dynamic: 16, max_steps: 110, min_goal_frac: 0.35, sharing: 0.5 },
  };
  const DEFAULTS = {
    size: 10, n_agents: 1, n_static: 8, n_dynamic: 0, move_prob: 0.7, turn_prob: 0.2, max_steps: 60,
    layout: "aleatorio", formation: "aleatoria", start_zone: "aleatoria", view_radius: 3, min_goal_frac: 0.7,
    sensor: "perfecto", gps_sigma: 0, odom_sigma: 0.1, lidar_flip: 0,
    dynamics: "reactiva-v1",
    r_step: -0.1, r_progress: 1, r_goal: 10, r_collision: -5, r_wall: -0.5, sharing: 0,
  };
  function config(name, overrides) { return Object.assign({}, DEFAULTS, PRESETS[name] || {}, overrides || {}); }

  // ------------------------------------------------------------ utilidades de grilla
  function bfs(size, blocked, gx, gy) {
    const d = new Float64Array(size * size).fill(Infinity);
    d[gx * size + gy] = 0;
    const q = [[gx, gy]];
    for (let h = 0; h < q.length; h++) {
      const [x, y] = q[h];
      for (let a = 1; a < 5; a++) {
        const nx = x + ACTIONS[a][0], ny = y + ACTIONS[a][1];
        if (nx >= 0 && nx < size && ny >= 0 && ny < size && !blocked[nx * size + ny] && d[nx * size + ny] === Infinity) {
          d[nx * size + ny] = d[x * size + y] + 1; q.push([nx, ny]);
        }
      }
    }
    return d;
  }
  function formationOffsets(kind, n) {
    if (kind === "linea") return [...Array(n)].map((_, i) => [2 * i, 0]);
    if (kind === "cuadrado") { const s = Math.ceil(Math.sqrt(n)); return [...Array(n)].map((_, i) => [2 * (i % s), 2 * Math.floor(i / s)]); }
    if (kind === "v") {
      const pts = [[0, 0]]; let k = 1;
      while (pts.length < n) { pts.push([-k, k]); if (pts.length < n) pts.push([k, k]); k++; }
      const mx = Math.min(...pts.map(p => p[0])), my = Math.min(...pts.map(p => p[1]));
      return pts.map(p => [p[0] - mx, p[1] - my]);
    }
    throw new Error(kind);
  }

  // ------------------------------------------------------------ sensores (swarm/sensors.py)
  class PositionSensor {
    constructor(cfg, gpsRng, odomRng) { this.cfg = cfg; this.gps = gpsRng; this.odom = odomRng; }
    _gps(p) { return [p[0] + this.gps.normal(0, this.cfg.gps_sigma), p[1] + this.gps.normal(0, this.cfg.gps_sigma)]; }
    reset(p) {
      const c = this.cfg;
      if (c.sensor === "perfecto") this.est = [p[0], p[1]];
      else if (c.sensor === "gps") this.est = this._gps(p);
      else {
        this.kx = this._gps(p); this.q = Math.max(c.odom_sigma ** 2, 1e-6); this.r = Math.max(c.gps_sigma ** 2, 1e-6);
        this.kp = [c.gps_sigma ** 2 + 1e-3, c.gps_sigma ** 2 + 1e-3]; this.est = this.kx.slice();
      }
      return this.est;
    }
    step(p, disp) {
      const c = this.cfg;
      if (c.sensor === "perfecto") this.est = [p[0], p[1]];
      else if (c.sensor === "gps") this.est = this._gps(p);
      else {
        const u = [disp[0] + this.odom.normal(0, c.odom_sigma), disp[1] + this.odom.normal(0, c.odom_sigma)];
        const z = this._gps(p);
        for (let k = 0; k < 2; k++) {
          this.kx[k] += u[k]; this.kp[k] += this.q;               // predicción
          const g = this.kp[k] / (this.kp[k] + this.r);          // actualización
          this.kx[k] += g * (z[k] - this.kx[k]); this.kp[k] *= 1 - g;
        }
        this.est = this.kx.slice();
      }
      return this.est;
    }
  }

  // ------------------------------------------------------------ mundo (swarm/core.py)
  class World {
    constructor(cfg, seed) {
      this.cfg = cfg; this.n = cfg.n_agents; this.size = cfg.size;
      this.prioritySeed = seed >>> 0; this.episode = 0;
      [this.rng, this.dynRng, this.lidarRng, this.sensorRng] = spawn(seed, 4);
      this.lidarSeed = Math.floor(this.lidarRng() * 4294967296);
      this.reset();
    }
    idx(x, y) { return x * this.size + y; }
    _staticLayout() {
      const c = this.cfg, s = this.size, blocked = new Uint8Array(s * s);
      if (c.layout === "muros") {
        const nw = Math.max(1, Math.floor(s / 5));
        for (let w = 0; w < nw; w++) {
          const pos = Math.floor((w + 1) * s / (nw + 1));
          const gaps = this.rng.choice(s, this.rng.int(1, 3));
          const vertical = this.rng() < 0.5;
          for (let k = 0; k < s; k++) if (!gaps.includes(k)) blocked[vertical ? this.idx(pos, k) : this.idx(k, pos)] = 1;
        }
      }
      const free = []; for (let i = 0; i < s * s; i++) if (!blocked[i]) free.push(i);
      for (const j of this.rng.choice(free.length, Math.min(c.n_static, free.length))) blocked[free[j]] = 1;
      return blocked;
    }
    _sampleGoals(free) {
      const c = this.cfg, s = this.size;
      if (c.formation === "aleatoria" || this.n === 1) {
        const cells = []; for (let i = 0; i < s * s; i++) if (free[i]) cells.push(i);
        return this.rng.choice(cells.length, this.n).map(j => [Math.floor(cells[j] / s), cells[j] % s]);
      }
      const offs = formationOffsets(c.formation, this.n);
      const sx = Math.max(...offs.map(o => o[0])), sy = Math.max(...offs.map(o => o[1]));
      for (let t = 0; t < 200; t++) {
        if (sx >= s || Math.floor(s / 3) >= s - sy) break;
        const ox = this.rng.int(0, s - sx), oy = this.rng.int(Math.floor(s / 3), s - sy);
        const g = offs.map(o => [ox + o[0], oy + o[1]]);
        if (g.every(p => free[this.idx(p[0], p[1])])) return g;
      }
      return null;
    }
    _sampleStarts(free) {
      const s = this.size, cells = [];
      for (let i = 0; i < s * s; i++) if (free[i] && (this.cfg.start_zone !== "base" || i % s < 2)) cells.push(i);
      if (cells.length < this.n) return null;
      return this.rng.choice(cells.length, this.n).map(j => [Math.floor(cells[j] / s), cells[j] % s]);
    }
    reset() {
      const c = this.cfg, s = this.size;
      let ok = false;
      for (let t = 0; t < 500 && !ok; t++) {
        const st = this._staticLayout();
        if (c.start_zone === "base") for (let x = 0; x < s; x++) { st[this.idx(x, 0)] = 0; st[this.idx(x, 1)] = 0; }
        const free = st.map(v => 1 - v);
        const goals = this._sampleGoals(free); if (!goals) continue;
        const fs = free.slice(); for (const g of goals) fs[this.idx(g[0], g[1])] = 0;
        const starts = this._sampleStarts(fs); if (!starts) continue;
        const dists = goals.map(g => bfs(s, st, g[0], g[1]));
        const minD = Math.max(1, Math.floor(c.min_goal_frac * s));
        ok = starts.every((p, i) => { const d = dists[i][this.idx(p[0], p[1])]; return isFinite(d) && d >= minD; });
        if (ok) { this.static = st; this.goals = goals; this.pos = starts.map(p => p.slice()); this.distMaps = dists; }
      }
      if (!ok) throw new Error("No se pudo generar un escenario alcanzable con estos parámetros.");
      this.reached = Array(this.n).fill(false); this.collisions = Array(this.n).fill(0);
      this.pathLen = Array(this.n).fill(0); this.t = 0;
      this.visits = [...Array(this.n)].map(() => new Float32Array(s * s));
      this.pos.forEach((p, i) => this.visits[i][this.idx(p[0], p[1])] += 1);
      const taken = this.static.slice();
      for (const p of [...this.pos, ...this.goals])
        for (let x = Math.max(0, p[0] - 1); x <= Math.min(s - 1, p[0] + 1); x++)
          for (let y = Math.max(0, p[1] - 1); y <= Math.min(s - 1, p[1] + 1); y++) taken[this.idx(x, y)] = 1;
      const cells = []; for (let i = 0; i < s * s; i++) if (!taken[i]) cells.push(i);
      const k = Math.min(c.n_dynamic, cells.length);
      this.dyn = this.rng.choice(cells.length, k).map(j => [Math.floor(cells[j] / s), cells[j] % s]);
      this.dynHeading = this.dyn.map(() => this.rng.int(1, N_ACTIONS));
      this.prevDyn = this.dyn.map(p => p.slice());
      this.sensors = this.pos.map(() => new PositionSensor(c, mulberry32(Math.floor(this.sensorRng() * 4294967296)), mulberry32(Math.floor(this.sensorRng() * 4294967296))));
      this.est = this.pos.map((p, i) => this.sensors[i].reset(p));
      this.errSum = 0; this.errN = 0;
      this.episode += 1;
    }
    inBounds(p) { return p[0] >= 0 && p[0] < this.size && p[1] >= 0 && p[1] < this.size; }
    dynMask(prev) { const m = new Uint8Array(this.size * this.size); for (const p of prev ? this.prevDyn : this.dyn) m[this.idx(p[0], p[1])] = 1; return m; }
    get allReached() { return this.reached.every(Boolean); }
    get timeout() { return this.t >= this.cfg.max_steps; }
    get done() { return this.allReached || this.timeout; }
    resolveSeededConflicts(target, collided) {
      const origins = this.pos.map(p => this.idx(...p));
      const occupants = new Map(origins.map((p, i) => [p, i]));
      const moves = new Map(target.map((p, i) => [i, this.idx(...p)]).filter(([i, p]) => p !== origins[i]));
      const block = (i, collision) => {
        target[i] = this.pos[i].slice();
        if (collision) collided[i] = true;
        moves.delete(i);
      };
      const swaps = [...moves].filter(([i, p]) => moves.get(occupants.get(p)) === origins[i]);
      for (const [i] of swaps) block(i, true);
      const groups = new Map();
      for (const [i, p] of moves) {
        if (!groups.has(p)) groups.set(p, []);
        groups.get(p).push(i);
      }
      const episodeSeed = this.prioritySeed + Math.imul(this.episode - 1, 0x6D2B79F5), waiting = [];
      for (const [p, contenders] of groups) {
        if (contenders.length < 2 || (occupants.has(p) && !moves.has(occupants.get(p)))) continue;
        const rank = i => priority(episodeSeed, this.t, origins[i]);
        const winner = contenders.reduce((a, b) => rank(a) < rank(b) ? a : b);
        for (const i of contenders) if (i !== winner) waiting.push([i, p]);
      }
      for (const [i] of waiting) block(i, false);
      while (true) {
        const blocked = [...moves].filter(([, p]) => occupants.has(p) && !moves.has(occupants.get(p)));
        if (!blocked.length) break;
        for (const [i] of blocked) block(i, true);
      }
      for (const [i, p] of waiting)
        if (occupants.has(p) && !moves.has(occupants.get(p))) collided[i] = true;
    }
    step(actions) {
      const c = this.cfg, n = this.n, eq = (a, b) => a[0] === b[0] && a[1] === b[1];
      const exogenous = c.dynamics !== "reactiva-v1", symmetric = c.dynamics === "exogena-v3";
      this.t += 1;
      const rewards = Array(n).fill(0), collided = Array(n).fill(false), wall = Array(n).fill(false);
      const old = this.pos.map(p => p.slice()), dyn = this.dynMask(false);
      const target = this.pos.map(p => p.slice());
      for (let i = 0; i < n; i++) {                                      // 1) movimiento propuesto
        if (this.reached[i]) continue;
        const a = ACTIONS[actions[i]], p = [this.pos[i][0] + a[0], this.pos[i][1] + a[1]];
        if (!this.inBounds(p)) wall[i] = true;
        else if (this.static[this.idx(p[0], p[1])] ||
                 (dyn[this.idx(p[0], p[1])] && (!exogenous || actions[i] !== 0))) collided[i] = true;
        else target[i] = p;
      }
      if (symmetric) this.resolveSeededConflicts(target, collided);     // 2) conflictos entre drones
      else for (let r = 0; r < n; r++) {
        let changed = false;
        for (let i = 0; i < n; i++) {
          if (eq(target[i], this.pos[i])) continue;
          for (let j = 0; j < n; j++) {
            if (i === j) continue;
            if (eq(target[i], target[j]) || (eq(target[i], this.pos[j]) && eq(target[j], this.pos[i]))) {
              target[i] = this.pos[i].slice(); collided[i] = true; changed = true;
              break;
            }
          }
        }
        if (!changed) break;
      }
      this.pos = target;
      this.prevDyn = this.dyn.map(p => p.slice());                       // 3) obstáculos móviles
      if (this.dyn.length) {
        const occ = new Set(exogenous ? [] : this.pos.map(p => p[0] + "," + p[1]));
        const goalCells = new Set(this.goals.map(g => g[0] + "," + g[1]));
        for (let k = 0; k < this.dyn.length; k++) {
          const u = [this.dynRng(), this.dynRng(), this.dynRng(), this.dynRng()];
          if (u[0] < c.turn_prob) this.dynHeading[k] = 1 + Math.floor(u[1] * (N_ACTIONS - 1));
          if (u[2] >= c.move_prob) continue;
          const bounce = 1 + Math.floor(u[3] * (N_ACTIONS - 1));
          const a = ACTIONS[this.dynHeading[k]], p = [this.dyn[k][0] + a[0], this.dyn[k][1] + a[1]];
          if (!this.inBounds(p) || this.static[this.idx(p[0], p[1])] || goalCells.has(p[0] + "," + p[1])) { this.dynHeading[k] = bounce; continue; }
          if (this.dyn.some(q => eq(q, p))) continue;
          if (occ.has(p[0] + "," + p[1])) {
            for (let i = 0; i < n; i++) if (!this.reached[i] && eq(this.pos[i], p)) collided[i] = true;
            this.dynHeading[k] = bounce; continue;
          }
          this.dyn[k] = p;
        }
        if (exogenous) {
          const occupied = this.dynMask(false);
          for (let i = 0; i < n; i++)
            if (!this.reached[i] && occupied[this.idx(...this.pos[i])]) collided[i] = true;
        }
      }
      const newly = Array(n).fill(false);                                // 4) recompensas y sensores
      for (let i = 0; i < n; i++) {
        if (this.reached[i]) continue;
        const dOld = this.distMaps[i][this.idx(old[i][0], old[i][1])], dNew = this.distMaps[i][this.idx(this.pos[i][0], this.pos[i][1])];
        const moved = !eq(old[i], this.pos[i]);
        this.pathLen[i] += moved ? 1 : 0;
        this.visits[i][this.idx(this.pos[i][0], this.pos[i][1])] += 1;
        rewards[i] += c.r_step + c.r_progress * (dOld - dNew);
        if (collided[i]) { rewards[i] += c.r_collision; this.collisions[i] += 1; }
        if (wall[i]) rewards[i] += c.r_wall;
        if (eq(this.pos[i], this.goals[i])) { rewards[i] += c.r_goal; this.reached[i] = true; newly[i] = true; }
        this.est[i] = this.sensors[i].step(this.pos[i], [this.pos[i][0] - old[i][0], this.pos[i][1] - old[i][1]]);
      }
      if (exogenous && c.sharing > 0 && n > 1) {
        const active = rewards.filter((_, i) => !this.reached[i] || newly[i]);
        const mean = active.length ? active.reduce((a, b) => a + b, 0) / active.length : 0;
        for (let i = 0; i < n; i++)
          rewards[i] = !this.reached[i] || newly[i] ? (1 - c.sharing) * rewards[i] + c.sharing * mean : 0;
      }
      this.errSum += this.est.reduce((a, e, i) => a + Math.hypot(e[0] - this.pos[i][0], e[1] - this.pos[i][1]), 0) / n; this.errN += 1;
      this.lastCollided = collided;
      return rewards;
    }
    // ---- observación (local_window + route_hint + observe)
    // Comunicación: celda a la que el dron j planea moverse según su propia pista de mapa
    intentCell(j) {
      if (this.reached[j]) return null;
      const h = this.routeHint(j), s = this.size;
      const c = this.est[j].map(v => Math.min(s - 1, Math.max(0, Math.round(v))));
      let k = 0; for (let q = 1; q < 4; q++) if (h[q] < h[k]) k = q;
      if (h[k] >= 0) return c;
      const nx = c[0] + ACTIONS[k + 1][0], ny = c[1] + ACTIONS[k + 1][1];
      return nx >= 0 && nx < s && ny >= 0 && ny < s ? [nx, ny] : c;
    }
    localWindow(i, comm) {
      const nch = N_CHANNELS + (comm ? 1 : 0);
      const r = this.cfg.view_radius, w = 2 * r + 1, s = this.size, out = new Float32Array(nch * w * w);
      const dynNow = this.dynMask(false), dynPrev = this.dynMask(true), others = new Uint8Array(s * s);
      for (let j = 0; j < this.n; j++) if (j !== i) others[this.idx(this.pos[j][0], this.pos[j][1])] = 1;
      const intents = new Uint8Array(s * s);
      if (comm) for (let j = 0; j < this.n; j++) if (j !== i) { const c = this.intentCell(j); if (c) intents[this.idx(c[0], c[1])] = 1; }
      const [x0, y0] = this.pos[i];
      for (let dx = 0; dx < w; dx++) for (let dy = 0; dy < w; dy++) {
        const x = x0 - r + dx, y = y0 - r + dy, inside = x >= 0 && x < s && y >= 0 && y < s, k = this.idx(x, y);
        const vals = inside ? [this.static[k], dynNow[k], dynPrev[k], others[k], Math.min(this.visits[i][k], VISIT_CAP) / VISIT_CAP, intents[k]] : [1, 0, 0, 0, 0, 0];
        for (let ch = 0; ch < nch; ch++) out[ch * w * w + dx * w + dy] = vals[ch];
      }
      const flip = this.cfg.lidar_flip;
      if (flip > 0) {
        // Ruido propio de cada dron y paso: no depende de cuántas observaciones pida la política,
        // así dos métodos con la misma semilla ven el mismo ruido aunque un dron llegue antes.
        const nr = mulberry32(this.lidarSeed ^ Math.imul(this.t + 1, 0x9E3779B1) ^ Math.imul(i + 1, 0x85EBCA77));
        for (let q = 0; q < 3 * w * w; q++) if (nr() < flip) out[q] = 1 - out[q];
      }
      return out;
    }
    routeHint(i) {
      const out = [0, 0, 0, 0], s = this.size;
      if (this.reached[i]) return out;
      const c = this.est[i].map(v => Math.min(s - 1, Math.max(0, Math.round(v))));
      const dist = this.distMaps[i], nbs = [];
      for (let a = 1; a < 5; a++) {
        const nx = c[0] + ACTIONS[a][0], ny = c[1] + ACTIONS[a][1];
        nbs.push(nx >= 0 && nx < s && ny >= 0 && ny < s ? dist[this.idx(nx, ny)] : Infinity);
      }
      let d0 = dist[this.idx(c[0], c[1])];
      if (!isFinite(d0)) { const f = nbs.filter(isFinite); if (!f.length) return out; d0 = Math.min(...f) + 1; }
      nbs.forEach((d, k) => { out[k] = isFinite(d) ? Math.max(-1, Math.min(1, d - d0)) : 1; });
      return out;
    }
    observe(i, hint, comm) {
      const w = this.localWindow(i, comm), extra = hint ? N_HINT : 0, o = new Float32Array(3 + w.length + extra);
      o[0] = (this.goals[i][0] - this.est[i][0]) / OBS_SCALE; o[1] = (this.goals[i][1] - this.est[i][1]) / OBS_SCALE; o[2] = this.reached[i] ? 1 : 0;
      o.set(w, 3);
      if (hint) o.set(this.routeHint(i), 3 + w.length);
      return o;
    }
  }

  // ------------------------------------------------------------ A* (swarm/astar.py)
  function astar(size, blocked, start, goal) {
    const key = (x, y) => x * size + y, h = (x, y) => Math.abs(x - goal[0]) + Math.abs(y - goal[1]);
    if (start[0] === goal[0] && start[1] === goal[1]) return [start];
    const g = new Map([[key(...start), 0]]), came = new Map([[key(...start), null]]);
    let open = [[h(...start), 0, start]];
    while (open.length) {
      let bi = 0; // mismo orden que heapq de Python: (f, g, x, y)
      const less = (A, B) => A[0] !== B[0] ? A[0] < B[0] : A[1] !== B[1] ? A[1] < B[1] : A[2][0] !== B[2][0] ? A[2][0] < B[2][0] : A[2][1] < B[2][1];
      for (let q = 1; q < open.length; q++) if (less(open[q], open[bi])) bi = q;
      const [, gc, cur] = open[bi]; open.splice(bi, 1);
      if (cur[0] === goal[0] && cur[1] === goal[1]) {
        const path = [cur]; let k = came.get(key(...cur));
        while (k !== null) { path.push([Math.floor(k / size), k % size]); k = came.get(k); }
        return path.reverse();
      }
      if (gc > g.get(key(...cur))) continue;
      for (let a = 1; a < 5; a++) {
        const nb = [cur[0] + ACTIONS[a][0], cur[1] + ACTIONS[a][1]];
        if (nb[0] < 0 || nb[0] >= size || nb[1] < 0 || nb[1] >= size) continue;
        if (blocked[key(...nb)] && !(nb[0] === goal[0] && nb[1] === goal[1])) continue;
        const ng = gc + 1, kk = key(...nb);
        if (ng < (g.has(kk) ? g.get(kk) : Infinity)) { g.set(kk, ng); came.set(kk, key(...cur)); open.push([ng + h(...nb), ng, nb]); }
      }
    }
    return null;
  }
  function deltaToAction(dx, dy) { for (let a = 0; a < 5; a++) if (ACTIONS[a][0] === dx && ACTIONS[a][1] === dy) return a; return 0; }
  function distanceToCells(size, blocked, cells) {
    const d = new Float64Array(size * size).fill(Infinity), q = [];
    for (const c of cells) { if (blocked[c[0] * size + c[1]]) continue; d[c[0] * size + c[1]] = 0; q.push(c); }
    for (let hh = 0; hh < q.length; hh++) {
      const [x, y] = q[hh];
      for (let a = 1; a < 5; a++) {
        const nx = x + ACTIONS[a][0], ny = y + ACTIONS[a][1];
        if (nx >= 0 && nx < size && ny >= 0 && ny < size && !blocked[nx * size + ny] && d[nx * size + ny] === Infinity) { d[nx * size + ny] = d[x * size + y] + 1; q.push([nx, ny]); }
      }
    }
    return d;
  }
  class AStarAgent {
    constructor(replan) { this.replan = replan; this.reset(); }
    reset() { this.plans = {}; this.progress = {}; this.fields = {}; }
    believed(w, i) { return w.est[i].map(v => Math.min(w.size - 1, Math.max(0, Math.round(v)))); }
    act(w, i) {
      if (w.reached[i]) return 0;
      const pos = this.believed(w, i), goal = w.goals[i];
      if (!this.replan) return this.followFixed(w, i, pos, goal);
      const blocked = w.static.slice(), dyn = w.dynMask(false);
      for (let k = 0; k < blocked.length; k++) blocked[k] |= dyn[k];
      for (let j = 0; j < w.n; j++) if (j !== i) blocked[w.idx(w.pos[j][0], w.pos[j][1])] = 1;
      blocked[w.idx(pos[0], pos[1])] = 0;
      let path = astar(w.size, blocked, pos, goal);
      if (path === null) path = astar(w.size, w.static, pos, goal);
      if (!path || path.length < 2) return 0;
      return deltaToAction(path[1][0] - pos[0], path[1][1] - pos[1]);
    }
    followFixed(w, i, pos, goal) {
      if (!(i in this.plans)) { this.plans[i] = astar(w.size, w.static, pos, goal) || [pos]; this.progress[i] = 0; this.fields[i] = null; }
      const plan = this.plans[i]; let k = this.progress[i];
      let kNew = -1; for (let q = k; q < plan.length; q++) if (plan[q][0] === pos[0] && plan[q][1] === pos[1]) { kNew = q; break; }
      if (kNew >= 0) {
        if (kNew !== k) this.fields[i] = null;
        k = this.progress[i] = kNew;
        if (k + 1 >= plan.length) return 0;
        return deltaToAction(plan[k + 1][0] - pos[0], plan[k + 1][1] - pos[1]);
      }
      if (this.fields[i] === null) this.fields[i] = distanceToCells(w.size, w.static, plan.length > k + 1 ? plan.slice(k + 1) : plan.slice(-1));
      const field = this.fields[i]; let best = 0, bestD = field[w.idx(pos[0], pos[1])];
      for (let a = 1; a < 5; a++) {
        const q = [pos[0] + ACTIONS[a][0], pos[1] + ACTIONS[a][1]];
        if (w.inBounds(q) && !w.static[w.idx(q[0], q[1])] && field[w.idx(q[0], q[1])] < bestD) { best = a; bestD = field[w.idx(q[0], q[1])]; }
      }
      return best;
    }
    actAll(w) { return [...Array(w.n)].map((_, i) => this.act(w, i)); }
  }

  // ------------------------------------------------------------ redes (export_policies.py)
  function decode(b64) {
    const bin = typeof atob === "function" ? atob(b64) : Buffer.from(b64, "base64").toString("binary");
    const buf = new ArrayBuffer(bin.length), u8 = new Uint8Array(buf);
    for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    return new Float32Array(buf);
  }
  class NeuralPolicy {
    constructor(spec, seed, stochastic) {
      this.spec = spec; this.hint = spec.hint; this.comm = !!spec.comm; this.stochastic = stochastic !== false;
      this.layers = spec.layers.map(l => ({ w: decode(l.w), b: decode(l.b), rows: l.rows, cols: l.cols }));
      this.rng = mulberry32(seed + 777);
    }
    reset() {}
    logits(obs) {
      let x = obs;
      this.layers.forEach((L, li) => {
        const y = new Float32Array(L.rows);
        for (let r = 0; r < L.rows; r++) { let s = L.b[r]; const off = r * L.cols; for (let c = 0; c < L.cols; c++) s += L.w[off + c] * x[c]; y[r] = li < 2 ? Math.tanh(s) : s; }
        x = y;
      });
      return x;
    }
    act(w, i) {
      if (w.reached[i]) return 0;
      const z = this.logits(w.observe(i, this.hint, this.comm));
      if (!this.stochastic) return z.indexOf(Math.max(...z));
      const m = Math.max(...z), p = Array.from(z, v => Math.exp(v - m)), tot = p.reduce((a, b) => a + b, 0);
      let u = this.rng() * tot; for (let a = 0; a < p.length; a++) { u -= p[a]; if (u <= 0) return a; }
      return p.length - 1;
    }
    actAll(w) { return [...Array(w.n)].map((_, i) => this.act(w, i)); }
  }
  class RandomPolicy {
    constructor(seed) { this.rng = mulberry32(seed + 999); }
    reset() {}
    actAll(w) { return [...Array(w.n)].map(() => this.rng.int(0, N_ACTIONS)); }
  }

  const api = { ACTIONS, PRESETS, DEFAULTS, config, mulberry32, bfs, World, AStarAgent, NeuralPolicy, RandomPolicy, astar, decode };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.Sim = api;
})(typeof window !== "undefined" ? window : globalThis);
