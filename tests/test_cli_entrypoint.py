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
    assert "0.3.0" in out
    assert "Scenarios:" in out

    rc = cli.main(["info", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["package"] == "drone-swarm-r1"
    assert payload["version"] == "0.3.0"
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
    for subcmd in ("info", "benchmark", "eval", "train", "export-web"):
        assert subcmd in help_proc.stdout

    info_proc = subprocess.run([exe, "info", "--json"], capture_output=True, text=True, check=True)
    payload = json.loads(info_proc.stdout)
    assert payload["package"] == "drone-swarm-r1"
    assert payload["version"] == "0.3.0"
    assert "colaborativo" in payload["scenarios"]


def test_resolve_script_falls_back_to_cwd(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_script = tmp_path / "benchmark.py"
    fake_script.write_text("print('ok')\n", encoding="utf-8")
    monkeypatch.setattr(cli, "ROOT", str(tmp_path / "nonexistent_site_packages"))
    monkeypatch.chdir(tmp_path)
    assert cli._resolve_script("benchmark.py") == fake_script
    assert cli._resolve_script("missing_script.py") is None
