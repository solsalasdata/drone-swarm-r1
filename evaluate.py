"""Evaluación experimental: 100 episodios por escenario y por método (Cap. 5 de la tesis).

Mide éxito, colisiones, duración hasta éxito o corte, tiempo de decisión y error de
posición. Escribe CSV, gráficos y un manifiesto por corrida en runs/eval/.

    python evaluate.py                 # todo (requiere los modelos en models/)
    python evaluate.py --episodes 20   # rápido
"""
import argparse
import hashlib
import json
import os
import platform
import subprocess
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from swarm import scenarios
from swarm.core import DYNAMICS, EXOGENOUS_DYNAMICS
from swarm.episode import EVAL_SEED, run_episode
from swarm.policies import LABELS, MULTI_MODEL, SINGLE_MODEL, load_policy, policy_matrix
from swarm.utils import MODELS_DIR, RESULTS_DIR, ROOT, set_global_seed

DRL_METHODS = ["ppo", "mappo", "ippo", "ppo_mapa", "mappo_mapa", "mappo_transferido", "mappo_mapa_transferido"]
SIN_MAPA = {"ppo_mapa": "ppo", "mappo_mapa": "mappo", "mappo_mapa_transferido": "mappo_transferido"}


def validate_matrix(matrix, allow_partial):
    missing = [{"escenario": sc, "metodo": m, "checkpoint": ck}
               for sc, methods in matrix.items() for m, ck in methods.items()
               if ck is not None and not (Path(MODELS_DIR) / ck).is_file()]
    if missing and not allow_partial:
        details = ", ".join(sorted({row["checkpoint"] for row in missing}))
        raise ValueError(f"Matriz incompleta (faltan {details}); use --allow-partial para evaluar lo disponible.")
    return missing


def create_run(out_dir, command, configs, matrix, missing, seeds, partial):
    checkpoints = sorted({ck for methods in matrix.values() for ck in methods.values() if ck}
                         - {row["checkpoint"] for row in missing})
    hashes = {}
    for ck in checkpoints:
        with (Path(MODELS_DIR) / ck).open("rb") as f:
            sha = hashlib.sha256()
            for block in iter(lambda: f.read(1 << 20), b""):
                sha.update(block)
        hashes[ck] = sha.hexdigest()

    def git(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=ROOT, text=True,
                                           stderr=subprocess.DEVNULL).strip()
        except (FileNotFoundError, subprocess.CalledProcessError):
            return None

    commit = git("rev-parse", "HEAD") if (Path(ROOT) / ".git").exists() else None
    status = git("status", "--porcelain") if commit is not None else None

    if out_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        out_dir = Path(ROOT) / "runs" / "eval" / f"{command}-{stamp}"
    out_dir = out_dir.resolve()
    if any(out_dir == p or p in out_dir.parents
           for p in (Path(RESULTS_DIR), Path(MODELS_DIR), Path(ROOT) / "docs")):
        raise ValueError("El directorio de corrida no puede estar dentro de results/, models/ ni docs/.")
    manifest = {
        "schema": 1,
        "status": "running",
        "command": command,
        "commit": commit,
        "dirty": bool(status) if status is not None else None,
        "versions": {"python": platform.python_version(),
                     **{p: version(p) for p in ("numpy", "pandas", "scipy", "torch", "gymnasium",
                                                "stable-baselines3", "matplotlib")}},
        "platform": platform.platform(),
        "episode_seeds": list(seeds),
        "scenario_configs": {sc: asdict(cfg) for sc, cfg in configs.items()},
        "matrix": matrix,
        "missing": missing,
        "partial": partial,
        "checkpoint_sha256": hashes,
        "policy_sampling": "stochastic; reseeded per episode",
    }
    out_dir.mkdir(parents=True, exist_ok=False)
    write_manifest(out_dir, manifest)
    return out_dir, manifest


def write_manifest(out_dir, manifest):
    path = out_dir / "manifest.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def add_run_options(ap: argparse.ArgumentParser) -> None:
    """Register shared evaluation run options on an argument parser."""
    ap.add_argument("--episodes", type=int, default=100, help="paired episodes per scenario and method")
    ap.add_argument("--dynamics", choices=DYNAMICS, default=EXOGENOUS_DYNAMICS, help="simulation dynamics variant")
    ap.add_argument("--seed", type=int, default=EVAL_SEED, help="base episode seed (default: 10000)")
    ap.add_argument("--out-dir", type=Path, help="new output directory (default: runs/eval/...)")
    ap.add_argument("--allow-partial", action="store_true", help="allow subset/missing checkpoints without merging CSVs")


P_VALUES = ["colisiones_p_pareada", "tiempo_mision_p_pareada", "exito_p_mcnemar",
            "colisiones_30_pct_p"]


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    out = np.full(p.shape, np.nan)
    idx = np.flatnonzero(np.isfinite(p))
    idx = idx[np.argsort(p[idx])]
    out[idx] = np.minimum(1, np.maximum.accumulate(p[idx] * np.arange(len(idx), 0, -1)))
    return out


def paired_p(d, alternative="two-sided", exact_constant=True):
    if len(d) < 2:
        return np.nan
    if np.all(d == d.iloc[0]):
        if d.iloc[0] == 0:
            return 1.0
        if not exact_constant:
            return np.nan
        return stats.binomtest(int((d > 0).sum()), len(d), alternative=alternative).pvalue
    return stats.ttest_1samp(d, 0, alternative=alternative).pvalue


def statistics(df, *, historical=False):
    """Contrastes por semilla, con Holm sobre todos los p finitos de la corrida."""
    key = "episodio" if historical else "semilla_episodio"
    rows = []
    for sc, g in df.groupby("escenario", sort=False):
        methods = set(g.metodo)
        for drl_name in [m for m in DRL_METHODS if m in methods]:
            drl = g[g.metodo == drl_name].set_index(key)
            bases = ["astar", "astar_fijo"]
            if SIN_MAPA.get(drl_name) in methods:
                bases.append(SIN_MAPA[drl_name])
            if drl_name == "ippo" and not historical:
                bases.append("mappo_transferido" if sc == "show_luces" else "mappo")
            for base in bases:
                if base not in methods:
                    continue
                b = g[g.metodo == base].set_index(key)
                pair = drl.join(b, lsuffix="_drl", rsuffix="_base", how="inner", validate="one_to_one")
                if len(pair) != len(drl) or len(pair) != len(b):
                    raise ValueError(f"Episodios sin pareja: {sc}, {drl_name} vs {base}")
                row = {"escenario": sc, "drl": drl_name, "base": base, "pares": len(pair)}
                for m in ("colisiones", "tiempo_mision"):
                    x, y = pair[f"{m}_drl"], pair[f"{m}_base"]
                    delta = x - y
                    row[f"{m}_drl"] = x.mean()
                    row[f"{m}_base"] = y.mean()
                    row[f"{m}_cambio_%"] = 100 * (x.mean() - y.mean()) / y.mean() if y.mean() else np.nan
                    row[f"{m}_p_pareada"] = paired_p(delta)
                    half_width = stats.t.ppf(0.975, len(delta) - 1) * delta.std() / np.sqrt(len(delta))
                    row[f"{m}_delta_ic95_inf"] = delta.mean() - half_width
                    row[f"{m}_delta_ic95_sup"] = delta.mean() + half_width
                    if m == "colisiones":
                        row["colisiones_30_pct_p"] = (
                            paired_p(x - 0.7 * y, alternative="less", exact_constant=False)
                            if y.mean() > 0 and base in ("astar", "astar_fijo") else np.nan
                        )
                only_drl = int(((pair.exito_drl == 1) & (pair.exito_base == 0)).sum())
                only_base = int(((pair.exito_drl == 0) & (pair.exito_base == 1)).sum())
                row["exito_drl"] = pair.exito_drl.mean()
                row["exito_base"] = pair.exito_base.mean()
                row["exito_solo_drl"] = only_drl
                row["exito_solo_base"] = only_base
                n_disc = only_drl + only_base
                row["exito_p_mcnemar"] = stats.binomtest(only_drl, n_disc, 0.5).pvalue if n_disc else 1.0
                both = pair[(pair.exito_drl == 1) & (pair.exito_base == 1)]
                row["pares_ambos_exitosos"] = len(both)
                row["tiempo_ambos_exitosos_delta"] = (both.tiempo_mision_drl - both.tiempo_mision_base).mean()
                rows.append(row)
    result = pd.DataFrame(rows, columns=None if rows else ["escenario", "drl", "base", "pares", *P_VALUES])
    adjusted = holm(result[P_VALUES].to_numpy().ravel()).reshape(-1, len(P_VALUES))
    result[[f"{p}_holm" for p in P_VALUES]] = adjusted
    return result


COLORS = {  # paleta categórica en orden fijo
    "ppo": "#257de0", "mappo": "#257de0", "astar": "#f47230", "astar_fijo": "#00b894",
    "aleatorio": "#f2a600", "ippo": "#ee7fac", "mappo_transferido": "#6a4ce2", "mappo_mapa_transferido": "#3a2a8c",
    "ppo_mapa": "#6a4ce2", "mappo_mapa": "#6a4ce2",
}


def plot(summary, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#666666", "axes.labelcolor": "#191919"})
    metrics = [("exito", "Tasa de éxito (%)", 100), ("colisiones", "Colisiones por episodio", 1),
               ("tiempo_mision", "Tiempo de misión (pasos)", 1)]
    for group_name, scs in (("un_dron", scenarios.SINGLE_TRAIN + ["ruido_gps", "ruido_kalman"] + scenarios.SINGLE_UNSEEN),
                            ("enjambre", scenarios.MULTI_TRAIN + scenarios.MULTI_UNSEEN)):
        fig_path = Path(out_dir) / f"comparacion_{group_name}.png"
        sub = summary[summary.escenario.isin(scs) & (summary.metodo != "aleatorio")]
        if sub.empty:
            fig_path.unlink(missing_ok=True)
            continue
        methods = [m for m in ["ppo", "mappo", "ppo_mapa", "mappo_mapa", "ippo", "astar", "astar_fijo"] if m in set(sub.metodo)]
        fig, axes = plt.subplots(len(metrics), 1, figsize=(10, 9), sharex=True)
        x = np.arange(len(scs))
        w = 0.8 / len(methods)
        for ax, (m, label, k) in zip(axes, metrics, strict=True):
            for j, meth in enumerate(methods):
                d = sub[sub.metodo == meth].set_index("escenario").reindex(scs)
                ax.bar(x + (j - (len(methods) - 1) / 2) * w, k * d[f"{m}_media"], w * 0.92,
                       yerr=k * d[f"{m}_ic95"], color=COLORS[meth], label=LABELS[meth],
                       error_kw={"elinewidth": 1, "ecolor": "#666666", "capsize": 2})
            ax.set_ylabel(label)
            ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
            ax.set_axisbelow(True)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, ncol=3, frameon=False, loc="upper center")
        axes[-1].set_xticks(x, scs, rotation=20, ha="right")
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(os.path.join(out_dir, f"comparacion_{group_name}.png"), dpi=160)
        plt.close(fig)

def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for experimental evaluation."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_run_options(ap)
    ap.add_argument("--scenarios", nargs="+", choices=[*SINGLE_MODEL, *MULTI_MODEL], help="subset of scenarios")
    ap.add_argument("--no-plots", action="store_true", help="skip generating matplotlib comparison figures")
    ap.add_argument(
        "--plot-from",
        type=Path,
        default=None,
        help="regenerate comparison figures from an existing resumen.csv without running episodes",
    )
    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.plot_from is not None:
        if not args.plot_from.is_file():
            ap.error(f"summary CSV not found: {args.plot_from}")
        out_dir = (args.out_dir or (Path(ROOT) / "runs" / "figures")).resolve()
        if any(out_dir == p or p in out_dir.parents for p in (Path(RESULTS_DIR), Path(MODELS_DIR), Path(ROOT) / "docs")):
            ap.error("El directorio de salida no puede estar dentro de results/, models/ ni docs/.")
        plot(pd.read_csv(args.plot_from), out_dir)
        print(f"Figures saved to {out_dir}")
        return
    if args.episodes < 1:
        ap.error("--episodes debe ser positivo")
    names = list(dict.fromkeys(args.scenarios or [*SINGLE_MODEL, *MULTI_MODEL]))
    if len(names) < len(SINGLE_MODEL) + len(MULTI_MODEL) and not args.allow_partial:
        ap.error("seleccionar solo algunos escenarios requiere --allow-partial")
    set_global_seed(0)

    cfgs = {sc: scenarios.get(sc).with_(dynamics=args.dynamics) for sc in names}
    matrix = {sc: policy_matrix(sc) for sc in names}
    seeds = range(args.seed, args.seed + args.episodes)
    try:
        missing = validate_matrix(matrix, args.allow_partial)
        out, manifest = create_run(args.out_dir, "evaluate", cfgs, matrix, missing, seeds,
                                   len(names) < len(SINGLE_MODEL) + len(MULTI_MODEL) or bool(missing))
    except (ValueError, FileExistsError) as exc:
        ap.error(str(exc))
    omitted = {(r["escenario"], r["metodo"]) for r in missing}
    if missing:
        print("Checkpoints omitidos (ver manifest.json):", ", ".join(sorted({r["checkpoint"] for r in missing})))
    rows = []
    for sc in names:
        for method, ck in matrix[sc].items():
            if (sc, method) in omitted:
                continue
            policy = load_policy(method, ck)
            for ep, seed in enumerate(seeds):
                rows.append({"escenario": sc, "dinamica": args.dynamics, "metodo": method,
                             "etiqueta_metodo": LABELS[method], "checkpoint": ck,
                             "episodio": ep, "semilla_episodio": seed, **run_episode(policy, cfgs[sc], seed)})
            print(f"{sc:18s} {method}: {args.episodes} episodios", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "episodios.csv"), index=False)

    metrics = ["exito", "fraccion_en_meta", "colisiones", "tiempo_mision", "tiempo_exitoso",
               "largo_ruta", "ms_por_decision", "error_posicion"]
    agg = {}
    for m in metrics:
        agg[f"{m}_media"] = (m, "mean")
        agg[f"{m}_ic95"] = (m, lambda s: 1.96 * s.std(ddof=1) / np.sqrt(s.count()) if s.count() > 1 else np.nan)
    summary = df.groupby(["escenario", "dinamica", "metodo", "etiqueta_metodo", "checkpoint"],
                         sort=False, dropna=False).agg(**agg).reset_index()
    success_ci = [stats.binomtest(int(n), args.episodes).proportion_ci() for n in
                  (summary.exito_media * args.episodes).round()]
    summary["exito_ic95_inf"] = [ci.low for ci in success_ci]
    summary["exito_ic95_sup"] = [ci.high for ci in success_ci]
    summary.round(4).to_csv(os.path.join(out, "resumen.csv"), index=False)
    st = statistics(df)
    st.assign(dinamica=args.dynamics).to_csv(out / "pruebas_estadisticas.csv", index=False)
    if not args.no_plots:
        plot(summary, out / "figures")
    manifest["status"] = "complete"
    write_manifest(out, manifest)
    print(f"\nResultados en {out}")


if __name__ == "__main__":
    main()
