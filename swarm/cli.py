"""Unified CLI entrypoint (``drone-swarm``) for the drone-swarm-r1 framework."""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import platform
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from . import scenarios
from .core import DYNAMICS
from .inspect import inspect_scenario, list_scenarios
from .summary import SUITES, load_suite, render_markdown
from .utils import MODELS_DIR, ROOT

__all__ = ["build_parser", "collect_info", "main"]

_FALLBACK_VERSION = "0.4.0"


def _package_version() -> str:
    try:
        return importlib.metadata.version("drone-swarm-r1")
    except importlib.metadata.PackageNotFoundError:
        return _FALLBACK_VERSION


def collect_info() -> dict[str, object]:
    """Return environment, scenario, and checkpoint metadata without eager heavy imports."""
    optional_deps = ("torch", "stable_baselines3", "pybullet", "pygame", "pandas", "scipy", "matplotlib")
    backends = {pkg: importlib.util.find_spec(pkg) is not None for pkg in optional_deps}
    models_path = Path(MODELS_DIR)
    checkpoints = (
        sorted(p.name for p in models_path.iterdir() if p.suffix in {".pt", ".zip"})
        if models_path.is_dir()
        else []
    )
    return {
        "package": "drone-swarm-r1",
        "version": _package_version(),
        "python": platform.python_version(),
        "root": str(Path(ROOT).resolve()),
        "dynamics": list(DYNAMICS),
        "scenarios": sorted(scenarios.SCENARIOS),
        "checkpoints_count": len(checkpoints),
        "backends": backends,
    }


def _resolve_script(script_name: str) -> Path | None:
    """Resolve a packaged workflow script from the installed package root (never untrusted CWD)."""
    candidate = Path(ROOT) / script_name
    if candidate.is_file():
        return candidate
    return None


def _run_script(script_name: str, extra_args: Sequence[str]) -> int:
    script_path = _resolve_script(script_name)
    if script_path is None:
        print(
            f"Error: workflow script '{script_name}' not found under installed root {ROOT}. "
            "Reinstall the package with `pip install -e .`.",
            file=sys.stderr,
        )
        return 2
    proc = subprocess.run([sys.executable, str(script_path), *extra_args], check=False)
    return int(proc.returncode)


def _cmd_info(args: argparse.Namespace) -> int:
    info = collect_info()
    if args.json:
        print(json.dumps(info, indent=2))
        return 0
    backends = info["backends"]
    assert isinstance(backends, dict)
    scenarios_list = info["scenarios"]
    assert isinstance(scenarios_list, list)
    dynamics_list = info["dynamics"]
    assert isinstance(dynamics_list, list)
    available = [k for k, ok in backends.items() if ok]
    missing = [k for k, ok in backends.items() if not ok]
    print(f"{info['package']} v{info['version']} (Python {info['python']})")
    print(f"Root:        {info['root']}")
    print(f"Scenarios:   {len(scenarios_list)} ({', '.join(scenarios_list)})")
    print(f"Dynamics:    {', '.join(dynamics_list)}")
    print(f"Checkpoints: {info['checkpoints_count']} in models/")
    print(f"Backends:    available=[{', '.join(available)}] missing=[{', '.join(missing)}]")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    if args.scenario is None:
        names = list_scenarios()
        if args.json:
            print(json.dumps({"scenarios": names}, indent=2))
            return 0
        print(f"{len(names)} scenarios:")
        for name in names:
            info = inspect_scenario(name)
            print(
                f"  {name:20} size={info['size']:<3} drones={info['n_agents']:<3} "
                f"static={info['n_static']:<3} dynamic={info['n_dynamic']:<3} steps={info['max_steps']}"
            )
        return 0
    try:
        payload = inspect_scenario(args.scenario, mapa=args.mapa, comm=args.comm)
    except KeyError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0
    print(f"{payload['name']}: {payload['n_agents']} drones on a {payload['size']}x{payload['size']} grid")
    print(f"Obstacles:   static={payload['n_static']} dynamic={payload['n_dynamic']}")
    print(f"Limits:      max_steps={payload['max_steps']} view_radius={payload['view_radius']}")
    print(f"Layout:      {payload['layout']}  formation={payload['formation']}  start={payload['start_zone']}")
    print(f"Observation: obs_dim={payload['obs_dim']} state_dim={payload['state_dim']}")
    print(f"Flags:       mapa={payload['global_hint']} comm={payload['comm']} memory={payload['memory']}")
    sensor = payload["sensor"]
    assert isinstance(sensor, dict)
    print(f"Sensors:     mode={sensor['mode']} gps_sigma={sensor['gps_sigma']} lidar_flip={sensor['lidar_flip_prob']}")
    return 0


def _cmd_summary(args: argparse.Namespace) -> int:
    try:
        payload = load_suite(args.suite, scenario=args.scenario)
    except (ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    if args.format == "json":
        print(json.dumps(payload, indent=2))
        return 0
    print(render_markdown(payload), end="")
    return 0


def _cmd_check_docs(_args: argparse.Namespace) -> int:
    script = Path(ROOT) / "scripts" / "check_docs.py"
    if not script.is_file():
        print(f"Error: docs checker not found at {script}", file=sys.stderr)
        return 2
    proc = subprocess.run([sys.executable, str(script)], check=False)
    return int(proc.returncode)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="drone-swarm",
        description="Unified CLI for drone-swarm-r1 (info, inspect, summary, check-docs, benchmark, eval, train, export-web).",
    )
    parser.add_argument("--version", action="version", version=f"drone-swarm-r1 {_package_version()}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show package version, scenarios, checkpoints, and installed backends.")
    p_info.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")

    p_inspect = sub.add_parser("inspect", help="List scenarios or show one scenario's configuration.")
    p_inspect.add_argument("scenario", nargs="?", help="Scenario name (omit to list every registered scenario).")
    p_inspect.add_argument("--mapa", action="store_true", help="Report observation size with the static-map BFS hint.")
    p_inspect.add_argument("--comm", action="store_true", help="Report observation size with neighbor communication.")
    p_inspect.add_argument("--json", action="store_true", help="Emit machine-readable JSON output.")

    p_summary = sub.add_parser("summary", help="Export a published benchmark summary from results/*/resumen.csv.")
    p_summary.add_argument("--suite", choices=tuple(SUITES), default="eval", help="Published result suite (default: eval).")
    p_summary.add_argument("--scenario", help="Optional scenario filter.")
    p_summary.add_argument("--format", choices=("json", "markdown"), default="markdown", help="Output format.")

    sub.add_parser("check-docs", help="Validate docs/ HTML, scene JSON, and relative asset paths.")

    sub.add_parser(
        "benchmark",
        help="Run CPU latency benchmark (delegates to benchmark.py; extra flags are forwarded).",
    )

    p_eval = sub.add_parser(
        "eval",
        help="Run evaluation suite (delegates to evaluate*.py / ablacion.py; extra flags are forwarded).",
    )
    p_eval.add_argument(
        "--suite",
        choices=("standard", "seeds", "mejoras", "3d", "ablacion"),
        default="standard",
        help="Evaluation script to run (default: standard -> evaluate.py).",
    )

    p_train = sub.add_parser(
        "train",
        help="Train a policy (delegates to train.py or train_mappo.py; extra flags are forwarded).",
    )
    p_train.add_argument(
        "--algo",
        choices=("ppo", "mappo"),
        default="mappo",
        help="Training algorithm script: ppo -> train.py, mappo -> train_mappo.py (default: mappo).",
    )

    p_export = sub.add_parser(
        "export-web",
        help="Export browser viewer assets to docs/ (delegates to export_*.py).",
    )
    p_export.add_argument(
        "--target",
        choices=("episodes", "policies", "3d", "all"),
        default="all",
        help="Which web export target to regenerate (default: all).",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args, extra = parser.parse_known_args(list(argv) if argv is not None else None)

    if args.command in {"info", "inspect", "summary", "check-docs"}:
        if extra:
            parser.error(f"unrecognized arguments: {' '.join(extra)}")
        if args.command == "info":
            return _cmd_info(args)
        if args.command == "inspect":
            return _cmd_inspect(args)
        if args.command == "summary":
            return _cmd_summary(args)
        return _cmd_check_docs(args)

    if args.command == "benchmark":
        return _run_script("benchmark.py", extra)

    if args.command == "eval":
        eval_scripts = {
            "standard": "evaluate.py",
            "seeds": "evaluate_seeds.py",
            "mejoras": "evaluate_mejoras.py",
            "3d": "evaluate_3d.py",
            "ablacion": "ablacion.py",
        }
        return _run_script(eval_scripts[args.suite], extra)

    if args.command == "train":
        script = "train.py" if args.algo == "ppo" else "train_mappo.py"
        return _run_script(script, extra)

    if args.command == "export-web":
        if extra and args.target == "all":
            parser.error("export-web --target all does not forward extra flags; export one target at a time")
        if args.target == "all":
            for script in ("export_episodes.py", "export_policies.py", "export_3d.py"):
                rc = _run_script(script, [])
                if rc != 0:
                    return rc
            return 0
        export_scripts = {
            "episodes": "export_episodes.py",
            "policies": "export_policies.py",
            "3d": "export_3d.py",
        }
        return _run_script(export_scripts[args.target], extra)

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
