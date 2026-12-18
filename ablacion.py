"""Estudio de ablación: qué aporta cada componente, con 3 semillas de entrenamiento.

Para cada componente se compara el modelo completo con el mismo modelo entrenado sin ese
componente (misma red, mismo presupuesto, semillas 0, 1 y 2). Cada modelo se evalúa en los
mismos 100 episodios (semillas 10000 a 10099), así que las comparaciones son pareadas: se juntan
los 300 pares (3 semillas × 100 episodios) y se aplica t pareada (colisiones, tiempo) y McNemar
exacta (éxito). También se informa la media y el desvío entre semillas.

    python ablacion.py --jobs 4

Escribe results/ablacion/por_semilla.csv, resumen.csv y pruebas.csv.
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
OUT = os.path.join(RESULTS_DIR, "ablacion")
SEEDS = (0, 1, 2)
SW = ["colaborativo", "show_luces", "no_visto_enjambre"]
ONE = ["dinamico", "no_visto_grande", "no_visto_muros", "no_visto_rapido"]

# (componente, modelo completo, modelo sin el componente, escenarios). "{s}" = semilla.
# Para Kalman, el escenario de evaluación sigue al modelo: con Kalman en ruido_kalman y sin
# Kalman en ruido_gps (misma secuencia de ruido de GPS en ambos).
ABLATIONS = [
    ("pista_mapa_1dron", "ppo_mapa_dinamico_s{s}.zip", "ppo_dinamico_s{s}.zip", ONE),
    ("pista_mapa_enjambre", "mappo_mapa_colaborativo_s{s}.pt", "mappo_colaborativo_s{s}.pt", SW),
    ("critico_central", "mappo_mapa_colaborativo_s{s}.pt", "ippo_mapa_colaborativo_s{s}.pt", SW),
    ("memoria_1dron", "ppo_mapa_dinamico_s{s}.zip", "ppo_mapa_sinmem_dinamico_s{s}.zip", ONE),
    ("memoria_enjambre", "mappo_mapa_colaborativo_s{s}.pt", "mappo_mapa_sinmem_colaborativo_s{s}.pt", SW),
    ("kalman", "ppo_mapa_ruido_kalman_s{s}.zip", "ppo_mapa_ruido_gps_s{s}.zip", ["ruido"]),
    ("recompensa_tiempo", "mappo_mapa_tiempo_colaborativo_s{s}.pt", "mappo_mapa_colaborativo_s{s}.pt", SW),
    ("recompensa_tiempo_fuerte", "mappo_mapa_tiempo10_colaborativo_s{s}.pt", "mappo_mapa_colaborativo_s{s}.pt", SW),
    ("comunicacion", "mappo_mapa_com_tiempo_colaborativo_s{s}.pt", "mappo_mapa_tiempo_colaborativo_s{s}.pt", SW),
]


def eval_model(job):
    import torch

    from swarm.episode import run_episode
    from swarm.mappo import MAPPOPolicy
    from swarm.policies import SB3Policy

    torch.set_num_threads(1)
    fname, sc, episodes = job
    path = os.path.join(MODELS_DIR, fname)
    pol = SB3Policy(path) if fname.endswith(".zip") else MAPPOPolicy(path, deterministic=False)
    if sc == "ruido":
        sc = "ruido_kalman" if "kalman" in fname else "ruido_gps"
    cfg = scenarios.get(sc)
    return [{"modelo": fname, "escenario": sc, "episodio": ep, **run_episode(pol, cfg, EVAL_SEED + ep)} for ep in range(episodes)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--only", nargs="*", default=None, help="componentes a evaluar")
    ap.add_argument("--out-dir", default=None, help="directorio de salida (por defecto results/ablacion)")
    args = ap.parse_args()

    abl = [a for a in ABLATIONS if not args.only or a[0] in args.only]
    jobs = set()
    for _, full, cut, scs in abl:
        for s in SEEDS:
            for f in (full.format(s=s), cut.format(s=s)):
                if os.path.exists(os.path.join(MODELS_DIR, f)):
                    for sc in scs:
                        jobs.add((f, sc, args.episodes))
    jobs = sorted(jobs)
    print(f"{len(jobs)} evaluaciones de {args.episodes} episodios", flush=True)
    if args.jobs > 1:
        with ProcessPoolExecutor(args.jobs) as ex:
            parts = list(ex.map(eval_model, jobs))
    else:
        parts = [eval_model(j) for j in jobs]
    res = {(j[0], j[1]): pd.DataFrame(p) for j, p in zip(jobs, parts, strict=True)}

    per_seed, summary, tests = [], [], []
    for name, full, cut, scs in abl:
        for sc in scs:
            pairs = []
            for s in SEEDS:
                kf = (full.format(s=s), sc)
                kc = (cut.format(s=s), sc)
                if kf not in res or kc not in res:
                    continue
                a, b = res[kf].set_index("episodio"), res[kc].set_index("episodio")
                for variant, d in (("completo", a), ("sin_componente", b)):
                    per_seed.append({"componente": name, "escenario": sc, "semilla": s, "variante": variant,
                                     "exito": d.exito.mean(), "colisiones": d.colisiones.mean(), "tiempo": d.tiempo_mision.mean()})
                pairs.append(a.join(b, lsuffix="_a", rsuffix="_b"))
            if not pairs:
                continue
            pr = pd.concat(pairs)
            ps = pd.DataFrame([r for r in per_seed if r["componente"] == name and r["escenario"] == sc])
            sc_label = "ruido (Kalman vs GPS crudo)" if sc == "ruido" else sc
            row = {"componente": name, "escenario": sc_label, "semillas": len(pairs)}
            for variant in ("completo", "sin_componente"):
                d = ps[ps.variante == variant]
                for m in ("exito", "colisiones", "tiempo"):
                    row[f"{m}_{variant}_media"] = d[m].mean()
                    row[f"{m}_{variant}_desvio"] = d[m].std(ddof=1) if len(d) > 1 else np.nan
            summary.append(row)
            t = {"componente": name, "escenario": sc_label, "pares": len(pr)}
            for m in ("colisiones", "tiempo_mision"):
                u, v = pr[f"{m}_a"], pr[f"{m}_b"]
                t[f"{m}_p"] = stats.ttest_rel(u, v).pvalue if (u - v).std() > 0 else 1.0
            oa = int(((pr.exito_a == 1) & (pr.exito_b == 0)).sum())
            ob = int(((pr.exito_a == 0) & (pr.exito_b == 1)).sum())
            t["exito_solo_completo"], t["exito_solo_sin"] = oa, ob
            t["exito_p_mcnemar"] = stats.binomtest(oa, oa + ob, 0.5).pvalue if oa + ob else 1.0
            tests.append(t)
    out_dir = args.out_dir or (OUT if args.episodes >= 100 else os.path.join(ROOT, "runs", f"ablacion_ep{args.episodes}"))
    os.makedirs(out_dir, exist_ok=True)
    selected = {a[0] for a in abl}
    for fname, rows_data, ndigits in (
        ("por_semilla.csv", per_seed, 4),
        ("resumen.csv", summary, 4),
        ("pruebas.csv", tests, 5),
    ):
        dest = os.path.join(out_dir, fname)
        df_new = pd.DataFrame(rows_data)
        if args.only and os.path.exists(dest):
            old = pd.read_csv(dest)
            df_new = pd.concat([old[~old.componente.isin(selected)], df_new], ignore_index=True)
        df_new.round(ndigits).to_csv(dest, index=False)
    print(pd.DataFrame(summary).round(3).to_string())
    print(f"Resultados en {out_dir}")


if __name__ == "__main__":
    main()
