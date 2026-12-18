"""Evalúa la variación entre entrenamientos con la misma matriz de semillas."""
import argparse

import pandas as pd

from evaluate import add_run_options, create_run, validate_matrix, write_manifest
from swarm import scenarios
from swarm.episode import EVAL_SEED, run_episode
from swarm.policies import LABELS, load_policy

SINGLE = ["dinamico", "estatico", "no_visto_grande", "no_visto_muros", "no_visto_rapido"]
MULTI = ["colaborativo", "show_luces", "no_visto_enjambre"]
GROUPS = {
    "ppo": ("ppo_dinamico", ".zip", SINGLE),
    "ppo_mapa": ("ppo_mapa_dinamico", ".zip", SINGLE),
    "mappo": ("mappo_colaborativo", ".pt", MULTI),
    "mappo_mapa": ("mappo_mapa_colaborativo", ".pt", MULTI),
    "ippo": ("ippo_colaborativo", ".pt", MULTI),
}
TRAIN_SEEDS = (0, 1, 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_run_options(ap)
    args = ap.parse_args()
    if args.episodes < 1:
        ap.error("--episodes debe ser positivo")
    configs = {sc: scenarios.get(sc).with_(dynamics=args.dynamics) for sc in SINGLE + MULTI}
    matrix = {sc: {} for sc in configs}
    for method, (prefix, suffix, scs) in GROUPS.items():
        for sc in scs:
            matrix[sc].update({f"{method}_s{s}": f"{prefix}_s{s}{suffix}" for s in TRAIN_SEEDS})
    seeds = range(EVAL_SEED, EVAL_SEED + args.episodes)
    try:
        missing = validate_matrix(matrix, args.allow_partial)
        if len(missing) == sum(len(m) for m in matrix.values()):
            raise ValueError("No hay checkpoints disponibles.")
        out, manifest = create_run(args.out_dir, "evaluate_seeds", configs, matrix, missing, seeds, bool(missing))
    except (ValueError, FileExistsError) as exc:
        ap.error(str(exc))
    omitted = {(r["escenario"], r["metodo"]) for r in missing}
    if missing:
        print("Checkpoints omitidos (ver manifest.json):", ", ".join(sorted({r["checkpoint"] for r in missing})))

    rows = []
    for method, (prefix, _suffix, scs) in GROUPS.items():
        for train_seed in TRAIN_SEEDS:
            key = f"{method}_s{train_seed}"
            available = [sc for sc in scs if (sc, key) not in omitted]
            if not available:
                continue
            ck = matrix[available[0]][key]
            policy = load_policy(method, ck)
            for sc in available:
                for ep, seed in enumerate(seeds):
                    rows.append({"modelo": prefix, "metodo": method, "etiqueta_metodo": LABELS[method],
                                 "checkpoint": ck, "escenario": sc, "dinamica": args.dynamics, "semilla": train_seed,
                                 "episodio": ep, "semilla_episodio": seed, **run_episode(policy, configs[sc], seed)})
    df = pd.DataFrame(rows)
    df.to_csv(out / "episodios.csv", index=False)
    by_seed = df.groupby(["modelo", "escenario", "dinamica", "semilla", "checkpoint"], sort=False).agg(
        exito=("exito", "mean"), colisiones=("colisiones", "mean"),
        tiempo_mision=("tiempo_mision", "mean"), tiempo_exitoso=("tiempo_exitoso", "mean"),
    ).reset_index()
    by_seed.to_csv(out / "por_semilla.csv", index=False)
    agg = by_seed.groupby(["modelo", "escenario", "dinamica"], sort=False).agg(
        semillas=("semilla", "count"),
        exito_media=("exito", "mean"), exito_desvio=("exito", "std"),
        colisiones_media=("colisiones", "mean"), colisiones_desvio=("colisiones", "std"),
        tiempo_media=("tiempo_mision", "mean"), tiempo_desvio=("tiempo_mision", "std"),
    ).reset_index()
    agg.round(4).to_csv(out / "semillas_resumen.csv", index=False)
    manifest["status"] = "complete"
    write_manifest(out, manifest)
    print(f"Resultados en {out}")


if __name__ == "__main__":
    main()
