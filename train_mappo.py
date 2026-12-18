"""Train a multi-agent drone swarm policy with MAPPO (CTDE) or IPPO (local critic ablation).

Examples:
    python train_mappo.py                                # MAPPO on 'colaborativo'
    python train_mappo.py --critic local                 # IPPO ablation
    python train_mappo.py --mapa                         # MAPPO + map (global route hint)
    python train_mappo.py --mapa --comm                  # + neighbor intent communication
    python train_mappo.py --mapa --paso -0.3             # stronger per-step time penalty
    python train_mappo.py --mapa --curriculum            # curriculum with 2-to-6 drone scenarios
    python train_mappo.py --scenario show_luces --steps 400000

By default, saves `models/<name>.pt` and `results/training/<name>.csv`.
Pass `--models-dir` / `--log-dir` to isolate experimental runs without touching published checkpoints.
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

import torch

from swarm import scenarios
from swarm.core import DYNAMICS, LEGACY_DYNAMICS
from swarm.mappo import MAPPO, MAPPOConfig
from swarm.utils import MODELS_DIR, RESULTS_DIR, set_global_seed


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for MAPPO / IPPO training."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default="colaborativo", choices=sorted(scenarios.SCENARIOS))
    ap.add_argument("--critic", choices=["central", "local"], default="central", help="central (MAPPO) or local (IPPO)")
    ap.add_argument("--steps", type=int, default=800_000, help="total environment steps")
    ap.add_argument("--seed", type=int, default=0, help="random seed")
    ap.add_argument("--n-envs", type=int, default=16, help="number of parallel simulation environments")
    ap.add_argument("--lr", type=float, default=5e-4, help="Adam learning rate")
    ap.add_argument("--hidden", type=int, default=128, help="MLP hidden layer width")
    ap.add_argument("--mapa", action="store_true", help="append the 4-direction static-map route hint to observations")
    ap.add_argument("--comm", action="store_true", help="broadcast each drone's planned next cell to neighbors")
    ap.add_argument("--sin-memoria", action="store_true", help="disable the visited-cells channel (ablation)")
    ap.add_argument("--paso", type=float, default=None, help="per-step reward (default: -0.1)")
    ap.add_argument("--colision", type=float, default=None, help="collision reward (default: -5)")
    ap.add_argument("--ent", type=float, default=None, help="entropy coefficient (default: 0.01)")
    ap.add_argument("--curriculum", action="store_true", help="train with varied 2-to-6 drone scenarios")
    ap.add_argument("--curriculum-base", action="store_true", help="also randomize takeoff from base zone in curriculum")
    ap.add_argument("--dynamics", choices=DYNAMICS, default=LEGACY_DYNAMICS, help="simulation dynamics variant")
    ap.add_argument("--name", default=None, help="model stem (default: <algo>_<scenario>_s<seed>)")
    ap.add_argument("--models-dir", type=Path, default=Path(MODELS_DIR), help="directory for saved checkpoints")
    ap.add_argument(
        "--log-dir",
        type=Path,
        default=Path(RESULTS_DIR) / "training",
        help="directory for training-curve CSV logs",
    )
    return ap


def default_run_name(
    scenario: str,
    *,
    critic: str,
    mapa: bool,
    dynamics: str,
    seed: int,
    comm: bool = False,
    sin_memoria: bool = False,
    paso: float | None = None,
    colision: float | None = None,
    ent: float | None = None,
    curriculum: bool = False,
    curriculum_base: bool = False,
) -> str:
    """Build the default checkpoint/log stem, isolating non-legacy dynamics from published models."""
    algo = "mappo" if critic == "central" else "ippo"
    if mapa:
        algo += "_mapa"
    if comm:
        algo += "_com"
    if sin_memoria:
        algo += "_sinmem"
    if paso is not None:
        # -0.3 preserves historical "_tiempo"; tenths use _tiempoXX (-0.5 -> _tiempo05, -1.0 -> _tiempo10)
        if abs(paso + 0.3) < 1e-9:
            algo += "_tiempo"
        elif abs(paso * 10 - round(paso * 10)) < 1e-9:
            algo += f"_tiempo{int(round(-paso * 10)):02d}"
        else:
            algo += f"_tiempo{abs(paso):g}"
    if colision is not None:
        algo += f"_col{abs(colision):g}"
    if ent is not None:
        algo += f"_ent{ent:g}"
    if curriculum or curriculum_base:
        sc_name = "curriculum" if scenario == "colaborativo" else f"curriculum_{scenario}"
        if curriculum_base:
            sc_name += "_base"
    else:
        sc_name = scenario
    dyn_tag = "" if dynamics == LEGACY_DYNAMICS else f"_{dynamics}"
    return f"{algo}_{sc_name}{dyn_tag}_s{seed}"


def train_mappo(args: argparse.Namespace) -> Path:
    """Train and save a MAPPO / IPPO policy according to parsed CLI arguments."""
    torch.set_num_threads(1)
    set_global_seed(args.seed)
    comm = getattr(args, "comm", False)
    sin_memoria = getattr(args, "sin_memoria", False)
    paso = getattr(args, "paso", None)
    colision = getattr(args, "colision", None)
    ent = getattr(args, "ent", None)
    curriculum = getattr(args, "curriculum", False)
    curriculum_base = getattr(args, "curriculum_base", False)
    name = args.name or default_run_name(
        args.scenario,
        critic=args.critic,
        mapa=args.mapa,
        dynamics=args.dynamics,
        seed=args.seed,
        comm=comm,
        sin_memoria=sin_memoria,
        paso=paso,
        colision=colision,
        ent=ent,
        curriculum=curriculum,
        curriculum_base=curriculum_base,
    )
    base = scenarios.get(args.scenario).with_(
        global_hint=args.mapa, comm=comm, memory=not sin_memoria, dynamics=args.dynamics
    )
    rw = base.reward
    if paso is not None:
        rw = type(rw)(**{**rw.__dict__, "step": paso})
    if colision is not None:
        rw = type(rw)(**{**rw.__dict__, "collision": colision})
    base = base.with_(reward=rw)
    sampler = None
    if curriculum or curriculum_base:
        base = base.with_(name="curriculum", n_agents=6, pad_agents=6)
        sampler = scenarios.curriculum_sampler(base, max_agents=6, base_start=curriculum_base)
    cfg = MAPPOConfig(
        critic=args.critic,
        total_steps=args.steps,
        seed=args.seed,
        n_envs=args.n_envs,
        lr=args.lr,
        hidden=args.hidden,
    )
    if ent is not None:
        cfg.ent_coef = ent
    trainer = MAPPO(base, cfg, sampler=sampler)
    print(f"Training {name} ({args.steps} environment steps)...", flush=True)
    trainer.train(log_path=args.log_dir / f"{name}.csv")
    path = args.models_dir / f"{name}.pt"
    trainer.save(path)
    print(f"Model saved to {path}")
    return path


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    train_mappo(args)


if __name__ == "__main__":
    main()
