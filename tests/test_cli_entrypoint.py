"""Unit tests for the unified ``drone-swarm`` CLI entrypoint."""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest

from swarm import cli


def test_cli_info_text_and_json(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli.main(["info"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "drone-swarm-r1" in out
    assert "0.4.0" in out
    assert "Scenarios:" in out

    rc = cli.main(["info", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["package"] == "drone-swarm-r1"
    assert payload["version"] == "0.4.0"
    assert len(payload["scenarios"]) >= 12
    assert "colaborativo" in payload["scenarios"]
    assert "escala_16" in payload["scenarios"]
    assert payload["checkpoints_count"] >= 1


def test_cli_delegation_routing(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, list[str]]] = []

    def fake_run(script_name: str, extra_args: list[str]) -> int:
        calls.append((script_name, list(extra_args)))
        return 0

    monkeypatch.setattr(cli, "_run_script", fake_run)

    assert cli.main(["benchmark", "--episodes", "2", "--threads", "1"]) == 0
    assert cli.main(["eval", "--scenarios", "colaborativo", "--episodes", "1"]) == 0
    assert cli.main(["eval", "--suite", "3d", "--jobs", "2"]) == 0
    assert cli.main(["train", "--algo", "ppo", "--scenario", "dinamico", "--timesteps", "10"]) == 0
    assert cli.main(["train", "--algo", "mappo", "--scenario", "colaborativo", "--steps", "16"]) == 0
    assert cli.main(["export-web", "--target", "episodes", "--episodes", "2"]) == 0
    assert cli.main(["export-web", "--target", "all"]) == 0

    assert calls == [
        ("benchmark.py", ["--episodes", "2", "--threads", "1"]),
        ("evaluate.py", ["--scenarios", "colaborativo", "--episodes", "1"]),
        ("evaluate_3d.py", ["--jobs", "2"]),
        ("train.py", ["--scenario", "dinamico", "--timesteps", "10"]),
        ("train_mappo.py", ["--scenario", "colaborativo", "--steps", "16"]),
        ("export_episodes.py", ["--episodes", "2"]),
        ("export_episodes.py", []),
        ("export_policies.py", []),
        ("export_3d.py", []),
    ]


def test_installed_console_script_help_and_info() -> None:
    exe = shutil.which("drone-swarm")
    assert exe is not None, "drone-swarm console script not found on PATH (run `pip install --no-deps -e .`)"

    help_proc = subprocess.run([exe, "--help"], capture_output=True, text=True, check=True)
    for subcmd in ("info", "benchmark", "eval", "train", "export-web", "inspect", "summary", "check-docs"):
        assert subcmd in help_proc.stdout

    info_proc = subprocess.run([exe, "info", "--json"], capture_output=True, text=True, check=True)
    payload = json.loads(info_proc.stdout)
    assert payload["package"] == "drone-swarm-r1"
    assert payload["version"] == "0.4.0"
    assert "colaborativo" in payload["scenarios"]


def test_cli_inspect_summary_and_check_docs(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli.main(["inspect", "colaborativo", "--json"])
    assert rc == 0
    info = json.loads(capsys.readouterr().out)
    assert info["name"] == "colaborativo"
    assert info["n_agents"] == 4

    rc = cli.main(["inspect"])
    assert rc == 0
    listed = capsys.readouterr().out
    assert "colaborativo" in listed
    assert "escala_16" in listed

    rc = cli.main(["summary", "--suite", "eval", "--format", "json", "--scenario", "colaborativo"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    methods = {row["metodo"] for row in payload["rows"]}
    assert "mappo_mapa" in methods
    assert all(row["escenario"] == "colaborativo" for row in payload["rows"])

    rc = cli.main(["summary", "--suite", "eval", "--format", "markdown", "--scenario", "colaborativo"])
    assert rc == 0
    markdown = capsys.readouterr().out
    assert "| escenario |" in markdown
    assert "mappo_mapa" in markdown

    rc = cli.main(["check-docs"])
    assert rc == 0


def test_cli_inspect_list_json_and_summary_errors(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli.main(["inspect", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert "colaborativo" in payload["scenarios"]

    rc = cli.main(["inspect", "colaborativo"])
    assert rc == 0
    text = capsys.readouterr().out
    assert "12x12" in text
    assert "obs_dim=" in text

    rc = cli.main(["summary", "--suite", "eval", "--scenario", "missing-scenario"])
    assert rc == 2
    assert "missing-scenario" in capsys.readouterr().err


def test_cli_inspect_unknown_scenario_returns_error(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli.main(["inspect", "missing-scenario"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "missing-scenario" in err
    assert "colaborativo" in err


def test_resolve_script_never_trusts_cwd(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    untrusted_script = tmp_path / "benchmark.py"
    untrusted_script.write_text("raise RuntimeError('should not execute')\n", encoding="utf-8")
    monkeypatch.setattr(cli, "ROOT", str(tmp_path / "empty_install_root"))
    monkeypatch.chdir(tmp_path)
    assert cli._resolve_script("benchmark.py") is None
