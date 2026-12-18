"""Evaluación de las mejoras del enjambre (segunda etapa).

Compara, con el mismo protocolo que evaluate.py (100 episodios pareados, semillas 10000 a
10099), las variantes nuevas de MAPPO + mapa contra A*:

- `tiempo`: recompensa por paso más negativa (−0,3 en vez de −0,1), para priorizar el tiempo.
- `com`: comunicación entre drones (cada dron ve la próxima celda que planean sus vecinos).
- `curriculum`: entrenado con escenarios variados de 2 a 6 drones (sin formaciones en V ni en
  cuadrado), para generalizar al show de luces y al enjambre no visto.
- Escalado: los mismos modelos con 8 y 16 drones (escala_8, escala_16), nunca vistos.

    python evaluate_mejoras.py                       # todo
    python evaluate_mejoras.py --scenarios escala_8  # algunos escenarios
    python evaluate_mejoras.py --jobs 4              # en paralelo (un proceso por escenario y método)

Escribe results/mejoras/episodios.csv, resumen.csv y pruebas.csv.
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
OUT = os.path.join(RESULTS_DIR, "mejoras")

# método -> archivo del modelo (sin extensión)
MODELS = {
    "mappo_mapa": "mappo_mapa_colaborativo_s0",
    "mappo_mapa_tiempo": "mappo_mapa_tiempo_colaborativo_s0",
    "mappo_mapa_com": "mappo_mapa_com_colaborativo_s0",
    "mappo_mapa_com_tiempo": "mappo_mapa_com_tiempo_colaborativo_s0",
    "mappo_mapa_tiempo05": "mappo_mapa_tiempo05_colaborativo_s0",
    "mappo_mapa_tiempo10": "mappo_mapa_tiempo10_colaborativo_s0",
    "mappo_mapa_curriculum": "mappo_mapa_curriculum_s0",
    "mappo_mapa_tiempo_curriculum": "mappo_mapa_tiempo_curriculum_s0",
    "mappo_mapa_com_tiempo_largo": "mappo_mapa_com_tiempo_largo_s0",
}
LABELS = {
    "mappo_mapa": "MAPPO + mapa (etapa 1)",
    "mappo_mapa_tiempo": "+ recompensa por tiempo",
    "mappo_mapa_com": "+ comunicación",
    "mappo_mapa_com_tiempo": "+ comunicación + tiempo",
    "mappo_mapa_curriculum": "+ currículum",
    "mappo_mapa_tiempo05": "+ recompensa por tiempo (−0,5)",
    "mappo_mapa_tiempo_curriculum": "+ tiempo + currículum",
    "mappo_mapa_tiempo10": "+ recompensa por tiempo (−1,0)",
    "mappo_mapa_com_tiempo_largo": "+ com. + tiempo, 3M pasos",
    "astar": "A* reactivo",
    "astar_fijo": "A* plan fijo",
}
SCENARIOS = ["colaborativo", "show_luces", "no_visto_enjambre", "escala_8", "escala_16"]


def make_policy(method):
    from swarm.astar import AStarAgent
    from swarm.mappo import MAPPOPolicy

    if method == "astar":
        return AStarAgent(replan=True)
    if method == "astar_fijo":
        return AStarAgent(replan=False)
    return MAPPOPolicy(os.path.join(MODELS_DIR, MODELS[method] + ".pt"), deterministic=False)


def run_one(job):
    import torch

    from swarm.episode import run_episode

    torch.set_num_threads(1)
    sc, method, episodes = job
    cfg = scenarios.get(sc)
    pol = make_policy(method)
    rows = []
    for ep in range(episodes):
        r = run_episode(pol, cfg, EVAL_SEED + ep)
        rows.append({"escenario": sc, "metodo": method, "episodio": ep, **r})
    d = pd.DataFrame(rows)
    print(f"{sc:18s} {method:34s} éxito={d.exito.mean():6.1%} colisiones={d.colisiones.mean():6.2f} "
          f"tiempo={d.tiempo_mision.mean():6.1f}", flush=True)
    return rows


def summarize(df):
    metrics = ["exito", "fraccion_en_meta", "colisiones", "tiempo_mision", "largo_ruta", "ms_por_decision"]
    agg = {}
    for m in metrics:
        agg[f"{m}_media"] = (m, "mean")
        agg[f"{m}_ic95"] = (m, lambda s: 1.96 * s.std(ddof=1) / np.sqrt(len(s)))
    return df.groupby(["escenario", "metodo"], sort=False).agg(**agg).reset_index()


def paired_tests(df, pairs):
    """pairs: lista de (método, base). t pareada para colisiones y tiempo, McNemar exacta para éxito."""
    rows = []
    for sc, g in df.groupby("escenario", sort=False):
        have = set(g.metodo)
        for a, b in pairs:
            if a not in have or b not in have:
                continue
            x = g[g.metodo == a].set_index("episodio")
            y = g[g.metodo == b].set_index("episodio")
            pair = x.join(y, lsuffix="_a", rsuffix="_b", how="inner")
            row = {"escenario": sc, "metodo": a, "base": b, "pares": len(pair)}
            for m in ("colisiones", "tiempo_mision"):
                u, v = pair[f"{m}_a"], pair[f"{m}_b"]
                row[f"{m}_metodo"] = u.mean()
                row[f"{m}_base"] = v.mean()
                row[f"{m}_cambio_%"] = 100 * (u.mean() - v.mean()) / v.mean() if v.mean() else np.nan
                row[f"{m}_p"] = stats.ttest_rel(u, v).pvalue if (u - v).std() > 0 else 1.0
            only_a = int(((pair.exito_a == 1) & (pair.exito_b == 0)).sum())
            only_b = int(((pair.exito_a == 0) & (pair.exito_b == 1)).sum())
            row["exito_metodo"], row["exito_base"] = pair.exito_a.mean(), pair.exito_b.mean()
            row["exito_p_mcnemar"] = stats.binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--scenarios", nargs="*", default=SCENARIOS)
    ap.add_argument("--methods", nargs="*", default=None)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out-dir", default=None, help="directorio de salida (por defecto results/mejoras)")
    args = ap.parse_args()
    out_dir = args.out_dir or (OUT if args.episodes >= 100 else os.path.join(ROOT, "runs", f"mejoras_ep{args.episodes}"))

    methods = args.methods or [m for m in MODELS if os.path.exists(os.path.join(MODELS_DIR, MODELS[m] + ".pt"))] + ["astar", "astar_fijo"]
    jobs = [(sc, m, args.episodes) for sc in args.scenarios for m in methods]
    if args.jobs > 1:
        with ProcessPoolExecutor(args.jobs) as ex:
            rows = [r for part in ex.map(run_one, jobs) for r in part]
    else:
        rows = [r for j in jobs for r in run_one(j)]
    df = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    prev = os.path.join(out_dir, "episodios.csv")
    if os.path.exists(prev):  # conserva lo ya medido de otros escenarios/métodos
        old = pd.read_csv(prev)
        keep = ~(old.escenario.isin(args.scenarios) & old.metodo.isin(methods))
        df = pd.concat([old[keep], df], ignore_index=True)
    order = {sc: i for i, sc in enumerate(SCENARIOS)}
    morder = {m: i for i, m in enumerate(list(MODELS) + ["astar", "astar_fijo"])}
    df = df.sort_values(["escenario", "metodo", "episodio"], key=lambda c: c.map(order) if c.name == "escenario"
                        else (c.map(morder) if c.name == "metodo" else c)).reset_index(drop=True)
    df.to_csv(prev, index=False)
    summarize(df).round(4).to_csv(os.path.join(out_dir, "resumen.csv"), index=False)
    drl = [m for m in MODELS if m in set(df.metodo)]
    pairs = [(m, b) for m in drl for b in ("astar", "astar_fijo")] + [(m, "mappo_mapa") for m in drl if m != "mappo_mapa"]
    paired_tests(df, pairs).round(5).to_csv(os.path.join(out_dir, "pruebas.csv"), index=False)
    print(f"Resultados en {out_dir}")


if __name__ == "__main__":
    main()
