"""Evaluación en la capa física 3D (PyBullet), con y sin viento.

Las mismas políticas de la grilla deciden cada 1,2 s; un controlador PD vuela cada dron en 3D
con inercia, límites de aceleración, arrastre y ráfagas de viento (ver swarm/fisica3d.py). Las
colisiones son contactos físicos. 100 episodios pareados por escenario, método y nivel de viento.

    python evaluate_3d.py --jobs 4
    python evaluate_3d.py --episodes 20 --vientos 0 1.5

Escribe results/fisica3d/episodios.csv, resumen.csv y pruebas.csv.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import stats

from swarm import scenarios
from swarm.utils import MODELS_DIR, RESULTS_DIR, ROOT

EVAL_SEED = 10_000
OUT = os.path.join(RESULTS_DIR, "fisica3d")
METHODS = {
    "dinamico": ["ppo_mapa", "ppo", "astar", "astar_fijo"],
    "colaborativo": ["mappo_mapa", "mappo_mapa_tiempo", "mappo_mapa_tiempo10", "mappo_mapa_com_tiempo", "astar", "astar_fijo"],
    "show_luces": ["mappo_mapa", "mappo_mapa_tiempo", "mappo_mapa_tiempo10", "astar", "astar_fijo"],
}
FILES = {
    "ppo_mapa": "ppo_mapa_dinamico_s0.zip",
    "ppo": "ppo_dinamico_s0.zip",
    "mappo_mapa": "mappo_mapa_colaborativo_s0.pt",
    "mappo_mapa_com_tiempo": "mappo_mapa_com_tiempo_colaborativo_s0.pt",
    "mappo_mapa_tiempo": "mappo_mapa_tiempo_colaborativo_s0.pt",
    "mappo_mapa_tiempo10": "mappo_mapa_tiempo10_colaborativo_s0.pt",
}


def make_policy(method):
    from swarm.astar import AStarAgent

    if method == "astar":
        return AStarAgent(replan=True)
    if method == "astar_fijo":
        return AStarAgent(replan=False)
    path = os.path.join(MODELS_DIR, FILES[method])
    if path.endswith(".zip"):
        from swarm.policies import SB3Policy

        return SB3Policy(path)
    from swarm.mappo import MAPPOPolicy

    return MAPPOPolicy(path, deterministic=False)


def run_job(job):
    import torch

    from swarm.fisica3d import Physics3DSwarm, PhysicsConfig

    torch.set_num_threads(1)
    sc, method, wind, episodes = job
    cfg = scenarios.get(sc)
    pol = make_policy(method)
    rows = []
    for ep in range(episodes):
        torch.manual_seed(EVAL_SEED + ep)
        pol.reset()
        env = Physics3DSwarm(cfg, PhysicsConfig(wind_sigma=wind), seed=EVAL_SEED + ep)
        while not env.done:
            env.step(pol.act_all(env.sim))
        rows.append({"escenario": sc, "metodo": method, "viento": wind, "episodio": ep, **env.metrics()})
        env.close()
    d = pd.DataFrame(rows)
    print(f"{sc:13s} {method:24s} viento={wind:3.1f} éxito={d.exito.mean():6.1%} colisiones={d.colisiones.mean():5.2f} "
          f"tiempo={d.tiempo_s.mean():5.1f}s", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--vientos", type=float, nargs="*", default=[0.0, 1.5, 3.0])
    ap.add_argument("--scenarios", nargs="*", default=list(METHODS))
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--methods", nargs="*", default=None, help="solo estos métodos (conserva lo ya medido del resto)")
    ap.add_argument("--out-dir", default=None, help="directorio de salida (por defecto results/fisica3d)")
    args = ap.parse_args()
    out_dir = args.out_dir or (OUT if args.episodes >= 100 else os.path.join(ROOT, "runs", f"fisica3d_ep{args.episodes}"))
    jobs = [(sc, m, w, args.episodes) for sc in args.scenarios for m in METHODS[sc] if not args.methods or m in args.methods
            if m.startswith("astar") or os.path.exists(os.path.join(MODELS_DIR, FILES[m])) for w in args.vientos]
    if args.jobs > 1:
        with ProcessPoolExecutor(args.jobs) as ex:
            rows = [r for part in ex.map(run_job, jobs) for r in part]
    else:
        rows = [r for j in jobs for r in run_job(j)]
    df = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    prev = os.path.join(out_dir, "episodios.csv")
    if os.path.exists(prev):
        old = pd.read_csv(prev)
        done = set(zip(df.escenario, df.metodo, df.viento, strict=True))
        keep = [k not in done for k in zip(old.escenario, old.metodo, old.viento, strict=True)]
        df = pd.concat([old[keep], df], ignore_index=True)
        order = {s: i for i, s in enumerate(METHODS)}
        morder = {m: i for i, m in enumerate(dict.fromkeys(m for ms in METHODS.values() for m in ms))}
        df["_o"] = [
            order.get(s, 99) * 1000 + morder.get(m, 99) * 10 + w
            for s, m, w in zip(df.escenario, df.metodo, df.viento, strict=True)
        ]
        df = df.sort_values(["_o", "episodio"]).drop(columns="_o").reset_index(drop=True)
    df.to_csv(os.path.join(out_dir, "episodios.csv"), index=False)
    metrics = ["exito", "colisiones", "col_columna", "col_movil", "col_dron", "tiempo_s", "recorrido_m", "energia_Ns"]
    agg = {}
    for m in metrics:
        agg[f"{m}_media"] = (m, "mean")
        agg[f"{m}_ic95"] = (m, lambda s: 1.96 * s.std(ddof=1) / np.sqrt(len(s)))
    df.groupby(["escenario", "viento", "metodo"], sort=False).agg(**agg).reset_index().round(4).to_csv(
        os.path.join(out_dir, "resumen.csv"), index=False)
    tests = []
    for (sc, w), g in df.groupby(["escenario", "viento"], sort=False):
        for a in [m for m in METHODS[sc] if not m.startswith("astar") and m in set(g.metodo)]:
            for b in ("astar", "astar_fijo"):
                x = g[g.metodo == a].set_index("episodio")
                y = g[g.metodo == b].set_index("episodio")
                pr = x.join(y, lsuffix="_a", rsuffix="_b", how="inner")  # solo episodios con pareja
                if len(pr) < 2:
                    continue
                row = {"escenario": sc, "viento": w, "metodo": a, "base": b, "n_pares": len(pr)}
                for m in ("colisiones", "tiempo_s", "energia_Ns"):
                    u, v = pr[f"{m}_a"], pr[f"{m}_b"]
                    row[f"{m}_metodo"], row[f"{m}_base"] = u.mean(), v.mean()
                    row[f"{m}_cambio_%"] = 100 * (u.mean() - v.mean()) / v.mean() if v.mean() else np.nan
                    row[f"{m}_p"] = stats.ttest_rel(u, v).pvalue if (u - v).std() > 0 else 1.0
                oa = int(((pr.exito_a == 1) & (pr.exito_b == 0)).sum())
                ob = int(((pr.exito_a == 0) & (pr.exito_b == 1)).sum())
                row["exito_metodo"], row["exito_base"] = pr.exito_a.mean(), pr.exito_b.mean()
                row["exito_p_mcnemar"] = stats.binomtest(oa, oa + ob, 0.5).pvalue if oa + ob else 1.0
                tests.append(row)
    pd.DataFrame(tests).round(5).to_csv(os.path.join(out_dir, "pruebas.csv"), index=False)
    print(f"Resultados en {out_dir}")


if __name__ == "__main__":
    main()
