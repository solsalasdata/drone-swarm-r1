"""Las escenas del visor 3D (docs/escenas3d) son episodios reales de la evaluación en física 3D."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from swarm.utils import RESULTS_DIR, ROOT

DIR = os.path.join(ROOT, "docs", "escenas3d")
EVALUADAS = {  # escena -> método en results/fisica3d/episodios.csv
    "logistica-drl": "mappo_mapa_tiempo10", "logistica-astar": "astar",
    "show-drl": "mappo_mapa_tiempo10", "show-astar": "astar",
}


def load(sid):
    with open(os.path.join(DIR, f"{sid}.json"), encoding="utf-8") as f:
        return json.load(f)


def test_indice_y_cuadros():
    with open(os.path.join(DIR, "indice.json"), encoding="utf-8") as f:
        index = json.load(f)
    assert len(index) >= 4
    for e in index:
        s = load(e["id"])
        t = np.array([c[0] for c in s["cuadros"]])
        assert np.all(np.diff(t) > 0)
        pos = np.array([c[1] for c in s["cuadros"]])
        assert pos.shape[1] == len(s["inicios"]) == len(s["metas"]) == len(s["llegada_s"])
        assert pos[..., :2].min() > -1 and pos[..., :2].max() < s["lado_m"] + 1
        # un evento por choque (como lo cuenta PyBullet) y el último cuadro cubre llegadas y choques
        assert len(s["choques"]) == s["metricas"]["colisiones"]
        fin = [x for x in s["llegada_s"] if x is not None] + [e["t"] for e in s["choques"]]
        assert t[-1] >= max(fin, default=0)


@pytest.mark.parametrize("sid,metodo", EVALUADAS.items())
def test_coincide_con_la_evaluacion_3d(sid, metodo):
    s = load(sid)
    d = pd.read_csv(os.path.join(RESULTS_DIR, "fisica3d", "episodios.csv"))
    row = d[(d.escenario == s["escenario"]) & (d.metodo == metodo) & (d.viento == s["viento_sigma"]) & (d.episodio == s["semilla"] - 10_000)]
    assert len(row) == 1
    row = row.iloc[0]
    m = s["metricas"]
    assert m["exito"] == row.exito and m["colisiones"] == row.colisiones
    assert abs(m["tiempo_s"] - row.tiempo_s) < 1e-6
