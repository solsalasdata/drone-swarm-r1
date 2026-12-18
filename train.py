"""Train a single-drone PPO policy (Stable-Baselines3).

Examples:
    python train.py                                      # dynamic scenario, 1M steps
    python train.py --scenario estatico --timesteps 100000
    python train.py --scenario ruido_kalman --seed 1
    python train.py --mapa                               # "PPO + map" variant (global route hint)

By default, saves the checkpoint to `models/<name>.zip` and the training curve to
`results/training/<name>.csv`. Pass `--models-dir` / `--log-dir` to isolate new runs.
"""

import argparse
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env

from swarm import scenarios
from swarm.core import DYNAMICS, LEGACY_DYNAMICS
from swarm.envs import DroneNavEnv
from swarm.utils import MODELS_DIR, RESULTS_DIR, set_global_seed


class EpisodeLogger(BaseCallback):
    """Record per-episode return, length, success, and collisions to a CSV file."""

    def __init__(self, path: str | Path) -> None:
        super().__init__()
        self.path = Path(path)
        self.rows: list[tuple[int, float, int, int, int]] = []

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            ep = info.get("episode")
            if ep is not None:
                self.rows.append(
                    (self.num_timesteps, ep["r"], ep["l"], int(info["success"]), info["collisions"])
                )
        return True

    def _on_training_end(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as f:
            f.write("timestep,retorno,largo,exito,colisiones\n")
            f.writelines(
                ",".join(str(round(v, 4) if isinstance(v, float) else v) for v in r) + "\n"
                for r in self.rows
            )


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for single-drone PPO training."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default="dinamico", choices=sorted(scenarios.SCENARIOS))
    ap.add_argument("--mapa", action="store_true", help="append the 4-direction static-map route hint to observations")
    ap.add_argument("--sin-memoria", action="store_true", help="disable the visited-cells channel (ablation)")
    ap.add_argument("--timesteps", type=int, default=1_000_000, help="total environment timesteps")
    ap.add_argument("--seed", type=int, default=0, help="random seed")
    ap.add_argument("--n-envs", type=int, default=8, help="number of parallel vectorized environments")
    ap.add_argument("--lr", type=float, default=3e-4, help="Adam learning rate")
    ap.add_argument("--dynamics", choices=DYNAMICS, default=LEGACY_DYNAMICS, help="simulation dynamics variant")
    ap.add_argument("--name", default=None, help="model stem (default: ppo[_mapa]_<scenario>_s<seed>)")
    ap.add_argument("--models-dir", type=Path, default=Path(MODELS_DIR), help="directory for saved checkpoints")
    ap.add_argument(
        "--log-dir",
        type=Path,
        default=Path(RESULTS_DIR) / "training",
        help="directory for training-curve CSV logs",
    )
    return ap


def default_run_name(
    scenario: str, *, mapa: bool, dynamics: str, seed: int, sin_memoria: bool = False
) -> str:
    """Build the default checkpoint/log stem, isolating non-legacy dynamics from published models."""
    prefix = "ppo_mapa" if mapa else "ppo"
    if sin_memoria:
        prefix += "_sinmem"
    dyn_tag = "" if dynamics == LEGACY_DYNAMICS else f"_{dynamics}"
    return f"{prefix}_{scenario}{dyn_tag}_s{seed}"


def train_ppo(args: argparse.Namespace) -> Path:
    """Train and save a single-drone PPO policy according to parsed CLI arguments."""
    set_global_seed(args.seed)
    sin_memoria = getattr(args, "sin_memoria", False)
    name = args.name or default_run_name(
        args.scenario, mapa=args.mapa, dynamics=args.dynamics, seed=args.seed, sin_memoria=sin_memoria
    )
    sc = scenarios.get(args.scenario).with_(
        global_hint=args.mapa, memory=not sin_memoria, dynamics=args.dynamics
    )
    env = make_vec_env(DroneNavEnv, n_envs=args.n_envs, seed=args.seed, env_kwargs={"scenario": sc})
    model = PPO(
        "MlpPolicy",
        env,
        n_steps=256,
        batch_size=512,
        n_epochs=8,
        learning_rate=args.lr,
        gamma=0.98,
        gae_lambda=0.95,
        ent_coef=0.01,
        policy_kwargs={"net_arch": [128, 128]},
        seed=args.seed,
        device="cpu",
        verbose=0,
    )
    logger = EpisodeLogger(args.log_dir / f"{name}.csv")
    print(f"Training PPO on '{args.scenario}' for {args.timesteps} steps (seed {args.seed})...")
    t0 = time.time()
    model.learn(total_timesteps=args.timesteps, callback=logger)
    args.models_dir.mkdir(parents=True, exist_ok=True)
    path = args.models_dir / name
    model.save(str(path))
    last = np.array(logger.rows[-500:]) if logger.rows else np.zeros((1, 5))
    print(
        f"Done in {time.time() - t0:.0f}s. Recent episodes: success={last[:, 3].mean():.2%}, "
        f"collisions={last[:, 4].mean():.2f}, return={last[:, 1].mean():.2f}"
    )
    saved = Path(f"{path}.zip")
    print(f"Model saved to {saved}")
    return saved


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    train_ppo(args)


if __name__ == "__main__":
    main()
