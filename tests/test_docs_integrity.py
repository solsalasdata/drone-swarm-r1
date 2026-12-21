"""Integrity checks for the GitHub Pages showcase in docs/."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from swarm.utils import ROOT

DOCS = Path(ROOT) / "docs"
PAGES = ("index.html", "simulador.html", "entorno3d.html")


def test_check_docs_script_passes_on_current_tree() -> None:
    script = Path(ROOT) / "scripts" / "check_docs.py"
    assert script.is_file(), "scripts/check_docs.py is required for the Pages integrity job"
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "docs integrity: OK" in proc.stdout


def test_pages_workflow_runs_docs_integrity_before_upload() -> None:
    workflow = Path(ROOT) / ".github" / "workflows" / "pages.yml"
    text = workflow.read_text(encoding="utf-8")
    assert "scripts/check_docs.py" in text
    assert "actions/configure-pages@v6" in text
    assert "actions/upload-pages-artifact@v5" in text
    assert "actions/deploy-pages@v5" in text
    assert "enablement:" not in text


def test_docs_pages_reject_root_absolute_asset_paths() -> None:
    for page in PAGES:
        text = (DOCS / page).read_text(encoding="utf-8")
        assert 'href="/' not in text, f"{page} has a root-absolute href"
        assert 'src="/' not in text, f"{page} has a root-absolute src"


def test_entorno3d_scene_ids_match_index_and_files() -> None:
    html = (DOCS / "entorno3d.html").read_text(encoding="utf-8")
    index = json.loads((DOCS / "escenas3d" / "indice.json").read_text(encoding="utf-8"))
    ids = {entry["id"] for entry in index}
    for scene_id in ids:
        assert (DOCS / "escenas3d" / f"{scene_id}.json").is_file()
        assert scene_id in html
    assert "escenas3d/indice.json" in html


def test_viewer_pages_expose_keyboard_help_and_delta_or_compare() -> None:
    index = (DOCS / "index.html").read_text(encoding="utf-8")
    simulador = (DOCS / "simulador.html").read_text(encoding="utf-8")
    entorno = (DOCS / "entorno3d.html").read_text(encoding="utf-8")
    for page, text in (("index.html", index), ("simulador.html", simulador), ("entorno3d.html", entorno)):
        assert "visor.js" in text, f"{page} must load visor.js"
        assert 'id="atajos"' in text, f"{page} must document keyboard shortcuts"
    assert 'id="delta"' in index
    assert 'id="delta"' in simulador
    assert 'id="compare"' in entorno


def test_nojekyll_marker_is_present() -> None:
    assert (DOCS / ".nojekyll").is_file()
    assert (DOCS / "favicon.svg").is_file()
    for page in PAGES:
        assert 'href="favicon.svg"' in (DOCS / page).read_text(encoding="utf-8")


@pytest.mark.parametrize("module_name", ["vuelo.js", "vuelo3d.js", "simulador.js", "visor.js"])
def test_docs_js_modules_exist(module_name: str) -> None:
    assert (DOCS / module_name).is_file()
