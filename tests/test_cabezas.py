"""Tests de los datos de la animación de cabezas y objetivos (animaciones/cabezas.py).

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest tests/test_cabezas.py -v
"""

import json
import math
import re
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
D = json.loads((RAIZ / "animaciones" / "datos_cabezas.json").read_text(encoding="utf-8"))
A, DPO, H = D["arq"], D["dpo"], D["dpo"]["historia"]


def test_arquitectura_qwen3():
    assert A["nombre"] == "Qwen/Qwen3-0.6B"
    assert (A["d"], A["capas"], A["vocab"]) == (1024, 28, 151936)
    assert A["tied"] is True
    assert A["lm_head"] == A["d"] * A["vocab"]


def test_prompt_es_el_de_03c():
    qmd = (RAIZ / "bloque3" / "03c-fine-tuning.qmd").read_text(encoding="utf-8")
    assert "Clasifica el sentimiento de esta reseña" in qmd
    assert "El producto llegó roto y la atención fue pésima" in qmd


def test_mascara_sft():
    sft = D["sft"]
    assert all(x["mascara"] == 0 and x["etiqueta"] == -100 for x in sft[:D["n_prompt"]])
    resp = sft[D["n_prompt"]:]
    assert resp and all(x["mascara"] == 1 and x["perdida"] is not None for x in resp)
    media = sum(x["perdida"] for x in resp) / len(resp)
    assert abs(media - D["sft_media"]) < 1e-3


def test_lm_head_no_empieza_por_el_formato():
    # Lo que cuenta el vídeo: el modelo base no espera «Sent».
    assert D["lm"]["top"][0]["tok"].strip() == "La"
    assert all("Sent" not in c["tok"] for c in D["lm"]["top"])


def test_cabezas_escalares():
    c = D["cabezas"]
    assert c["params_cabeza"] == A["d"] + 1
    assert len(c["valores"]) == c["T"] == len(D["sft"])


def test_dpo_empieza_en_ln2_y_baja():
    assert abs(H[0]["perdida"] - math.log(2)) < 1e-3
    assert H[0]["margen"] == 0
    assert H[3]["perdida"] < 0.05
    # pasos 0-3: sube la preferida y baja la rechazada
    assert H[3]["log_e"] > H[0]["log_e"] and H[3]["log_r"] < H[0]["log_r"]
    # al final la preferida también ha caído (lo que cuenta el vídeo)
    assert H[-1]["log_e"] < H[0]["log_e"]


def test_pies_de_dos_lineas_como_maximo():
    src = (RAIZ / "animaciones" / "cabezas.py").read_text(encoding="utf-8")
    for llamada in re.findall(r"self\.(?:decir|narrar|pie)\(((?:f?\"[^\"]*\"\s*)+)", src):
        txt = "".join(re.findall(r"\"([^\"]*)\"", llamada))
        assert txt.count("\\n") <= 1, txt
