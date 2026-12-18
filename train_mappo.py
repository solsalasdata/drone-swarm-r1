"""Train a multi-agent drone swarm policy with MAPPO (CTDE) or IPPO (local critic ablation).

Examples:
    python train_mappo.py                                # MAPPO on 'colaborativo'
    python train_mappo.py --critic local                 # IPPO ablation
    python train_mappo.py --mapa                         # MAPPO + map (global route hint)
    python train_mappo.py --scenario show_luces --steps 400000

By default, saves `models/<algo>_<scenario>_s<seed>.pt` and `results/training/<name>.csv`.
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


def default_run_name(scenario: str, *, critic: str, mapa: bool, dynamics: str, seed: int) -> str:
    """Build the default checkpoint/log stem, isolating non-legacy dynamics from published models."""
    algo = "mappo" if critic == "central" else "ippo"
    if mapa:
        algo += "_mapa"
    dyn_tag = "" if dynamics == LEGACY_DYNAMICS else f"_{dynamics}"
    return f"{algo}_{scenario}{dyn_tag}_s{seed}"


def train_mappo(args: argparse.Namespace) -> Path:
    """Train and save a MAPPO / IPPO policy according to parsed CLI arguments."""
    torch.set_num_threads(1)
    set_global_seed(args.seed)
    algo = "mappo" if args.critic == "central" else "ippo"
    if args.mapa:
        algo += "_mapa"
    name = args.name or default_run_name(
        args.scenario, critic=args.critic, mapa=args.mapa, dynamics=args.dynamics, seed=args.seed
    )
    cfg = MAPPOConfig(
        critic=args.critic,
        total_steps=args.steps,
        seed=args.seed,
        n_envs=args.n_envs,
        lr=args.lr,
        hidden=args.hidden,
    )
    sc = scenarios.get(args.scenario).with_(global_hint=args.mapa, dynamics=args.dynamics)
    trainer = MAPPO(sc, cfg)
    print(f"Training {algo.upper()} on '{args.scenario}' ({args.steps} environment steps)...", flush=True)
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
