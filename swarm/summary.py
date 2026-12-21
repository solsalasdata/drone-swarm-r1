"""Load published benchmark CSVs and render JSON or Markdown summaries."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from .utils import RESULTS_DIR, ROOT

SUITES: dict[str, str] = {
    "eval": "eval/resumen.csv",
    "mejoras": "mejoras/resumen.csv",
    "fisica3d": "fisica3d/resumen.csv",
}

_FLOAT_FIELDS = {
    "exito_media",
    "exito_ic95",
    "fraccion_en_meta_media",
    "fraccion_en_meta_ic95",
    "colisiones_media",
    "colisiones_ic95",
    "tiempo_mision_media",
    "tiempo_mision_ic95",
    "largo_ruta_media",
    "largo_ruta_ic95",
    "ms_por_decision_media",
    "ms_por_decision_ic95",
    "error_posicion_media",
    "error_posicion_ic95",
    "viento",
    "col_columna_media",
    "col_columna_ic95",
    "col_movil_media",
    "col_movil_ic95",
    "col_dron_media",
    "col_dron_ic95",
    "tiempo_s_media",
    "tiempo_s_ic95",
    "recorrido_m_media",
    "recorrido_m_ic95",
    "energia_Ns_media",
    "energia_Ns_ic95",
}


def _coerce(key: str, value: str) -> str | float:
    if key in _FLOAT_FIELDS:
        return float(value)
    return value


def load_suite(suite: str, *, scenario: str | None = None, results_dir: str | Path | None = None) -> dict[str, Any]:
    """Read a published resumen.csv and optionally filter by scenario name."""
    if suite not in SUITES:
        known = ", ".join(sorted(SUITES))
        raise ValueError(f"Unknown summary suite {suite!r}. Options: {known}")
    base = Path(results_dir) if results_dir is not None else Path(RESULTS_DIR)
    path = base / SUITES[suite]
    if not path.is_file():
        raise FileNotFoundError(f"Published summary not found: {path}")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = [{key: _coerce(key, value) for key, value in row.items()} for row in csv.DictReader(handle)]
    if scenario is not None:
        rows = [row for row in rows if row.get("escenario") == scenario]
        if not rows:
            raise ValueError(f"No rows for scenario {scenario!r} in suite {suite!r}")
    source = path if results_dir is not None else Path("results") / SUITES[suite]
    try:
        source_label = str(source.resolve().relative_to(Path(ROOT).resolve()))
    except ValueError:
        source_label = str(source)
    return {
        "suite": suite,
        "source": source_label.replace("\\", "/"),
        "scenario": scenario,
        "n_rows": len(rows),
        "rows": rows,
    }


def render_markdown(payload: dict[str, Any]) -> str:
    """Render a compact Markdown table from a `load_suite` payload."""
    rows: list[dict[str, Any]] = list(payload["rows"])
    if not rows:
        return f"# {payload['suite']}\n\nNo rows.\n"
    preferred = [
        "escenario",
        "metodo",
        "viento",
        "exito_media",
        "colisiones_media",
        "tiempo_mision_media",
        "tiempo_s_media",
    ]
    columns = [name for name in preferred if name in rows[0]]
    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join("---" for _ in columns) + " |"
    body = []
    for row in rows:
        cells = []
        for name in columns:
            value = row[name]
            cells.append(f"{value:.4g}" if isinstance(value, float) else str(value))
        body.append("| " + " | ".join(cells) + " |")
    title = f"# Published {payload['suite']} summary"
    source = f"Source: `{payload['source']}` ({payload['n_rows']} rows)."
    return "\n".join([title, "", source, "", header, divider, *body, ""])
