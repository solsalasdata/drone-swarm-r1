"""Scenario inspection and published-benchmark summary export."""

from __future__ import annotations

import json

import pytest

from swarm.inspect import inspect_scenario, list_scenarios
from swarm.summary import SUITES, load_suite, render_markdown


def test_list_scenarios_includes_stage2_scaling() -> None:
    names = list_scenarios()
    assert "colaborativo" in names
    assert "escala_16" in names
    assert names == sorted(names)


def test_inspect_colaborativo_reports_verified_shape() -> None:
    info = inspect_scenario("colaborativo")
    assert info["name"] == "colaborativo"
    assert info["size"] == 12
    assert info["n_agents"] == 4
    assert info["n_static"] == 14
    assert info["n_dynamic"] == 6
    assert info["max_steps"] == 60
    assert info["obs_dim"] > 0
    assert info["state_dim"] > 0
    hinted = inspect_scenario("colaborativo", mapa=True)
    assert hinted["obs_dim"] == info["obs_dim"] + 4
    assert hinted["global_hint"] is True


def test_inspect_unknown_scenario_lists_options() -> None:
    with pytest.raises(KeyError, match="colaborativo"):
        inspect_scenario("no-such-scenario")


def test_summary_eval_reads_published_colaborativo_mappo_mapa() -> None:
    payload = load_suite("eval")
    rows = [
        row
        for row in payload["rows"]
        if row["escenario"] == "colaborativo" and row["metodo"] == "mappo_mapa"
    ]
    assert len(rows) == 1
    assert rows[0]["exito_media"] == 0.95
    assert rows[0]["colisiones_media"] == 0.51
    markdown = render_markdown(payload)
    assert "colaborativo" in markdown
    assert "mappo_mapa" in markdown
    assert "0.95" in markdown


def test_summary_rejects_unknown_suite() -> None:
    with pytest.raises(ValueError, match="eval"):
        load_suite("not-a-suite")
    assert set(SUITES) == {"eval", "mejoras", "fisica3d"}


def test_summary_missing_file_and_empty_markdown(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        load_suite("eval", results_dir=tmp_path)
    empty = render_markdown({"suite": "eval", "source": "x", "n_rows": 0, "rows": []})
    assert "No rows." in empty


def test_summary_json_roundtrip() -> None:
    payload = load_suite("fisica3d")
    encoded = json.dumps(payload)
    decoded = json.loads(encoded)
    assert decoded["suite"] == "fisica3d"
    assert decoded["source"].endswith("results/fisica3d/resumen.csv")
    assert decoded["n_rows"] == len(decoded["rows"])
    assert decoded["n_rows"] >= 1
