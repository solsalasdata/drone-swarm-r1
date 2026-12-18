"""Benchmark CPU por etapa y por equipo; escribe en runs/eval/benchmark-..."""
import argparse
import os
import platform
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

from evaluate import add_run_options, create_run, validate_matrix, write_manifest
from swarm import scenarios
from swarm.core import SYMMETRIC_DYNAMICS
from swarm.episode import run_episode
from swarm.policies import MULTI_MODEL, SINGLE_MODEL, load_policy, policy_matrix


def cpu_name():
    if sys.platform == "linux":
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    add_run_options(ap)
    ap.set_defaults(episodes=10, dynamics=SYMMETRIC_DYNAMICS)
    ap.add_argument("--scenarios", nargs="+", choices=[*SINGLE_MODEL, *MULTI_MODEL],
                    default=["dinamico", "no_visto_grande", "colaborativo", "show_luces"])
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    if min(args.episodes, args.threads) < 1 or args.seed < 0:
        ap.error("--episodes y --threads deben ser positivos y --seed no negativo")
    torch.set_num_threads(args.threads)
    configs = {name: scenarios.get(name).with_(dynamics=args.dynamics) for name in args.scenarios}
    matrix = {name: policy_matrix(name) for name in configs}
    warmup_seed = args.seed - 1 if args.seed > 0 else args.seed + args.episodes
    seeds = range(args.seed, args.seed + args.episodes)
    try:
        missing = validate_matrix(matrix, args.allow_partial)
        out, manifest = create_run(args.out_dir, "benchmark", configs, matrix, missing, seeds, bool(missing))
    except (ValueError, FileExistsError) as exc:
        ap.error(str(exc))
    manifest["benchmark"] = {"hardware_cpu": cpu_name(), "logical_cpus": os.cpu_count(),
                             "torch_threads": torch.get_num_threads(),
                             "omp_num_threads": os.getenv("OMP_NUM_THREADS"),
                             "mkl_num_threads": os.getenv("MKL_NUM_THREADS"), "warmup_seed": warmup_seed}
    write_manifest(out, manifest)
    omitted = {(r["escenario"], r["metodo"]) for r in missing}
    rows = []
    for name, cfg in configs.items():
        for method, ck in matrix[name].items():
            if (name, method) in omitted:
                continue
            policy = load_policy(method, ck)
            run_episode(policy, cfg, warmup_seed)
            timings = defaultdict(list)

            def _record_timing(stage: str, ns: int, bucket: dict[str, list[int]] = timings) -> None:
                bucket[stage].append(ns)

            for seed in seeds:
                run_episode(policy, cfg, seed, on_timing=_record_timing)
            for stage, values in timings.items():
                p50, p95 = np.percentile(values, [50, 95]) / 1e6
                rows.append({"escenario": name, "dinamica": args.dynamics, "grilla": cfg.size,
                             "drones": cfg.n_agents, "metodo": method, "checkpoint": ck, "etapa": stage,
                             "muestras": len(values), "p50_ms": p50, "p95_ms": p95})
    pd.DataFrame(rows).to_csv(out / "latencia.csv", index=False)
    manifest["status"] = "complete"
    write_manifest(out, manifest)
    print(f"Benchmark en {out}")


if __name__ == "__main__":
    main()
