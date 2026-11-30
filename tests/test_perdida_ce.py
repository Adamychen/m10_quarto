"""Tests de los datos del vídeo 1 de funciones de pérdida (animaciones/perdida_ce.py).

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest tests/test_perdida_ce.py -v
"""

import json
import math
import re
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
D = json.loads((RAIZ / "animaciones" / "datos_perdida_ce.json").read_text(encoding="utf-8"))
P = D["posicion"]
LR = {r["lr"]: [h["train"] for h in r["hist"]] for r in D["lrs"]}


def test_ejemplos_son_los_de_03c():
    qmd = (RAIZ / "bloque3" / "03c-fine-tuning.qmd").read_text(encoding="utf-8")
    for entrada, resp in D["train"]:
        assert entrada in qmd and resp in qmd
    assert "learning_rate=2e-4" in qmd


def test_posicion_y_gradiente():
    assert P["objetivo"] == " NEG"
    assert abs(P["perdida"] + math.log(P["p_objetivo"])) < 1e-3
    for c in P["top"]:
        esperado = c["p"] - (1 if c["tok"] == P["objetivo"] else 0)
        assert abs(c["grad"] - esperado) < 1e-3
    assert P["rango"] == 5


def test_learning_rates_cuentan_lo_que_dice_el_video():
    assert LR[2e-5][-1] > 2.0                          # demasiado lento
    assert LR[2e-4][-1] < 0.1                          # baja limpio
    assert all(a > b for a, b in zip(LR[2e-4], LR[2e-4][1:]))
    assert LR[2e-3][6] > LR[2e-3][5]                   # tropiezo en el paso 6
    assert max(LR[2e-2]) > 20 and LR[2e-2][-1] > LR[2e-2][0]   # diverge


def test_sobreajuste():
    E = D["epocas"]
    imin = min(range(len(E)), key=lambda i: E[i]["val"])
    assert imin == 14
    assert E[-1]["val"] > E[imin]["val"] + 0.3
    assert E[-1]["train"] < 0.05


def test_pies_de_dos_lineas_como_maximo():
    src = (RAIZ / "animaciones" / "perdida_ce.py").read_text(encoding="utf-8")
    for llamada in re.findall(r"self\.(?:decir|narrar|pie)\(((?:f?\"[^\"]*\"\s*)+)", src):
        txt = "".join(re.findall(r"\"([^\"]*)\"", llamada))
        assert txt.count("\\n") <= 1, txt
