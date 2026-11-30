"""Tests de los datos del vídeo 3 de funciones de pérdida (animaciones/perdida_dpo.py).

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest tests/test_perdida_dpo.py -v
"""

import json
import math
import re
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
D = json.loads((RAIZ / "animaciones" / "datos_perdida_dpo.json").read_text(encoding="utf-8"))
C = {c["beta"]: c["hist"] for c in D["corridas"]}


def test_bradley_terry_exacto():
    for b in D["bt"]:
        assert abs(b["perdida"] - math.log(1 + math.exp(-b["dr"]))) < 1e-3
    assert abs(next(b for b in D["bt"] if b["dr"] == 0)["perdida"] - math.log(2)) < 1e-3


def test_perdida_dpo_es_menos_log_sigma():
    for beta, h in C.items():
        assert abs(h[0]["perdida"] - math.log(2)) < 1e-3 and h[0]["margen"] == 0
        for x in h:
            esperada = math.log1p(math.exp(-beta * x["margen"]))
            assert abs(x["perdida"] - esperada) < 2e-3
            assert abs(x["margen"] - (x["d_e"] - x["d_r"])) < 2e-3


def test_beta_grande_frena_el_margen_y_la_deriva():
    fin = {b: C[b][-1] for b in C}
    assert fin[0.5]["margen"] < fin[0.1]["margen"] < fin[0.02]["margen"]
    assert fin[0.5]["deriva"] < 0 < fin[0.1]["deriva"] < fin[0.02]["deriva"]
    # al principio las tres mejoran fuera del par
    assert all(C[b][5]["deriva"] < 0 for b in C)


def test_pies_de_dos_lineas_como_maximo():
    src = (RAIZ / "animaciones" / "perdida_dpo.py").read_text(encoding="utf-8")
    for llamada in re.findall(r"self\.(?:decir|narrar|pie)\(((?:f?\"[^\"]*\"\s*)+)", src):
        txt = "".join(re.findall(r"\"([^\"]*)\"", llamada))
        assert txt.count("\\n") <= 1, txt
