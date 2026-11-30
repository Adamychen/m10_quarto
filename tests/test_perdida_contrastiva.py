"""Tests de los datos del vídeo 2 de funciones de pérdida (animaciones/perdida_contrastiva.py).

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest tests/test_perdida_contrastiva.py -v
"""

import json
import math
import re
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
D = json.loads((RAIZ / "animaciones" / "datos_perdida_contrastiva.json").read_text(encoding="utf-8"))
S = np.array(D["S"])
F = D["foco"]
T = {t["tau"]: t for t in D["taus"]}


def softmax(v):
    e = np.exp(v - v.max())
    return e / e.sum()


def test_negativo_dificil():
    assert D["respuestas"][F] == "Error E-4012" and D["respuestas"][4] == "Error E-4021"
    assert S[F, 4] > S[F, F]
    # el resto de filas sí ponen su positivo primero
    assert all(S[i].argmax() == i for i in range(len(S)) if i != F)


def test_probabilidades_y_perdidas_recalculadas():
    for tau, t in T.items():
        p = softmax(S[F] / tau)
        assert np.allclose(p, t["p"], atol=1e-3)
        assert abs(t["perdida_fila"] + math.log(p[F])) < 1e-2
        lote = -np.mean([math.log(softmax(S[i] / tau)[i]) for i in range(len(S))])
        assert abs(lote - t["perdida_lote"]) < 1e-3


def test_temperatura_no_monotona_y_reparto():
    l = [T[t]["perdida_lote"] for t in (1.0, 0.2, 0.05, 0.01)]
    assert l[0] > l[1] > l[2] < l[3]
    assert T[0.05]["reparto"]["4"] > 0.99
    assert max(T[1.0]["reparto"].values()) < 0.35


def test_lote_crece_con_n():
    m = [x["media"] for x in D["lote"]]
    assert all(a < b for a, b in zip(m, m[1:]))
    assert all(abs(x["logN"] - math.log(x["N"])) < 1e-3 for x in D["lote"])


def test_pies_de_dos_lineas_como_maximo():
    src = (RAIZ / "animaciones" / "perdida_contrastiva.py").read_text(encoding="utf-8")
    for llamada in re.findall(r"self\.(?:decir|narrar|pie)\(((?:f?\"[^\"]*\"\s*)+)", src):
        txt = "".join(re.findall(r"\"([^\"]*)\"", llamada))
        assert txt.count("\\n") <= 1, txt
