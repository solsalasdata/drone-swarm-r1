#!/usr/bin/env python3
"""Validate GitHub Pages assets under docs/ using only the Python standard library."""

from __future__ import annotations

import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
PAGES = ("index.html", "simulador.html", "entorno3d.html")
JS_IMPORT = re.compile(r"""(?:from|import)\s*\(?\s*["'](\.[^"']+)["']""")
CSS_URL = re.compile(r"""url\(\s*['"]?([^'")]+)['"]?\s*\)""")
ABS_PATH = re.compile(r"""(?:href|src)\s*=\s*['"]/""")


class _AssetParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.refs: list[tuple[str, str]] = []
        self.importmaps: list[str] = []
        self._in_importmap = False
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        amap = dict(attrs)
        if tag == "a" and amap.get("href"):
            self.refs.append(("href", amap["href"] or ""))
        if tag == "link" and amap.get("href"):
            self.refs.append(("href", amap["href"] or ""))
        if tag in ("script", "img") and amap.get("src"):
            self.refs.append(("src", amap["src"] or ""))
        if tag == "script" and amap.get("type") == "importmap":
            self._in_importmap = True
            self._buf = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "script" and self._in_importmap:
            self.importmaps.append("".join(self._buf))
            self._in_importmap = False

    def handle_data(self, data: str) -> None:
        if self._in_importmap:
            self._buf.append(data)


def _is_relative(url: str) -> bool:
    return not url.startswith(("http://", "https://", "//", "#", "data:", "mailto:", "javascript:"))


def _clean(url: str) -> str:
    return url.split("?", 1)[0].split("#", 1)[0]


def _inside_docs(path: Path) -> bool:
    try:
        path.resolve().relative_to(DOCS.resolve())
    except ValueError:
        return False
    return True


def check_docs(docs_dir: Path | None = None) -> list[str]:
    """Return a list of integrity errors. An empty list means the showcase is consistent."""
    docs = docs_dir or DOCS
    errors: list[str] = []

    if not (docs / ".nojekyll").is_file():
        errors.append("missing docs/.nojekyll")

    for required in ("episodios.js", "politicas.js", "vuelo.js", "vuelo3d.js", "vuelo.css", "simulador.js", "visor.js", "favicon.svg"):
        if not (docs / required).is_file():
            errors.append(f"missing docs/{required}")

    for page in PAGES:
        html_path = docs / page
        if not html_path.is_file():
            errors.append(f"missing docs/{page}")
            continue
        text = html_path.read_text(encoding="utf-8")
        if ABS_PATH.search(text):
            errors.append(f"{page}: root-absolute href/src would break under /drone-swarm-r1/")
        parser = _AssetParser()
        parser.feed(text)
        for attr, target in parser.refs:
            if not _is_relative(target):
                continue
            resolved = (docs / _clean(target)).resolve()
            if not _inside_docs(resolved) and docs_dir is None:
                # Allow resolving against the provided docs dir in tests.
                resolved = (docs / _clean(target)).resolve()
            if not resolved.is_file():
                errors.append(f"{page}: broken relative {attr}={target!r}")
        for raw_map in parser.importmaps:
            try:
                mapping = json.loads(raw_map).get("imports", {})
            except json.JSONDecodeError as exc:
                errors.append(f"{page}: invalid importmap ({exc})")
                continue
            for specifier, target in mapping.items():
                if _is_relative(str(target)):
                    resolved = (docs / _clean(str(target))).resolve()
                    if not resolved.is_file():
                        errors.append(f"{page}: broken importmap {specifier!r} -> {target!r}")
        for match in re.finditer(r"""\bfrom\s+["'](\./[^"']+)["']""", text):
            rel = match.group(1)
            if not (docs / rel).resolve().is_file():
                errors.append(f"{page}: broken module import {rel!r}")

    index_path = docs / "escenas3d" / "indice.json"
    if not index_path.is_file():
        errors.append("missing docs/escenas3d/indice.json")
    else:
        try:
            entries = json.loads(index_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"escenas3d/indice.json is not valid JSON ({exc})")
            entries = []
        if not isinstance(entries, list) or len(entries) < 4:
            errors.append("escenas3d/indice.json must list at least 4 scenes")
        else:
            for entry in entries:
                scene_id = entry.get("id") if isinstance(entry, dict) else None
                if not scene_id:
                    errors.append("escenas3d/indice.json entry missing id")
                    continue
                scene_file = docs / "escenas3d" / f"{scene_id}.json"
                if not scene_file.is_file():
                    errors.append(f"missing 3D scene JSON: {scene_file.name}")
                    continue
                try:
                    scene = json.loads(scene_file.read_text(encoding="utf-8"))
                except json.JSONDecodeError as exc:
                    errors.append(f"{scene_file.name} is not valid JSON ({exc})")
                    continue
                if "cuadros" not in scene or "metricas" not in scene:
                    errors.append(f"{scene_file.name} missing cuadros/metricas")

    for js_path in sorted(docs.glob("*.js")):
        text = js_path.read_text(encoding="utf-8")
        for match in JS_IMPORT.finditer(text):
            rel = match.group(1)
            resolved = (js_path.parent / rel).resolve()
            if not resolved.is_file():
                errors.append(f"{js_path.name}: broken import {rel!r}")

    css_path = docs / "vuelo.css"
    if css_path.is_file():
        for match in CSS_URL.finditer(css_path.read_text(encoding="utf-8")):
            target = match.group(1)
            if _is_relative(target) and not (docs / _clean(target)).is_file():
                errors.append(f"vuelo.css: broken url({target})")

    return errors


def main() -> int:
    errors = check_docs()
    if errors:
        print("docs integrity: FAILED", file=sys.stderr)
        for item in errors:
            print(f"- {item}", file=sys.stderr)
        return 1
    print("docs integrity: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
