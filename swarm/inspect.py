"""Inspect registered scenarios without constructing a simulation episode."""

from __future__ import annotations

from typing import Any

from . import scenarios
from .core import ScenarioConfig


def list_scenarios() -> list[str]:
    """Return scenario names in sorted order."""
    return sorted(scenarios.SCENARIOS)


def inspect_scenario(name: str, *, mapa: bool = False, comm: bool = False) -> dict[str, Any]:
    """Return a JSON-serializable summary of one registered scenario."""
    cfg = scenarios.get(name)
    if mapa or comm:
        cfg = cfg.with_(global_hint=mapa or cfg.global_hint, comm=comm or cfg.comm)
    return _scenario_payload(cfg)


def _scenario_payload(cfg: ScenarioConfig) -> dict[str, Any]:
    sensor = cfg.sensor
    return {
        "name": cfg.name,
        "size": cfg.size,
        "n_agents": cfg.n_agents,
        "n_static": cfg.n_static,
        "n_dynamic": cfg.n_dynamic,
        "max_steps": cfg.max_steps,
        "layout": cfg.layout,
        "formation": cfg.formation,
        "start_zone": cfg.start_zone,
        "dynamics": cfg.dynamics,
        "view_radius": cfg.view_radius,
        "global_hint": cfg.global_hint,
        "comm": cfg.comm,
        "memory": cfg.memory,
        "obs_dim": cfg.obs_dim,
        "state_dim": cfg.state_dim,
        "sensor": {
            "mode": sensor.mode,
            "gps_sigma": sensor.gps_sigma,
            "odom_sigma": sensor.odom_sigma,
            "lidar_flip_prob": sensor.lidar_flip_prob,
        },
    }
