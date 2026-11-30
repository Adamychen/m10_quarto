"""Tests de los datos de la animación de LoRA (animaciones/lora.py).

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest tests/test_lora.py -v
"""

import json
from pathlib import Path

import numpy as np

D = json.loads((Path(__file__).resolve().parent.parent / "animaciones" / "datos_lora.json")
               .read_text(encoding="utf-8"))
Q = D["qwen"]


def test_formas_qwen():
    assert Q["nombre"] == "Qwen/Qwen3-0.6B"
    assert Q["q_proj"] == [1024, 2048] and Q["v_proj"] == [1024, 1024]
    assert Q["q_completo"] == 1024 * 2048
    assert Q["q_lora"] == Q["r"] * (1024 + 2048)


def test_entrenables_coinciden_con_formula():
    # peft contó lo mismo que r · (entrada + salida) · capas
    por_capa = sum(Q["r"] * sum(Q[m]) for m in Q["objetivos"])
    assert Q["entrenables"] == por_capa * Q["capas"]
    assert Q["entrenables"] / Q["total"] < 0.005   # menos del 0,5 %


def test_b_empieza_en_cero():
    assert D["init"] == {"b_cero": True, "a_no_cero": True, "salida_igual": True}


def test_memoria_7b_cuadra_con_el_capitulo():
    m = D["mem7b"]
    assert m["pesos"] + m["gradientes"] + m["adam"] == m["completo"] == 56
    assert m["qlora"] < 16 <= m["lora"] < m["completo"]
    assert all(m["completo"] > g for _, g in D["gpus"])


def test_rango_de_un_producto_exterior():
    # Lo que se dibuja: B (d×r) · A (r×d) tiene rango r.
    rng = np.random.default_rng(3)
    d = 12
    for r in (1, 2):
        B, A = rng.normal(size=(d, r)), rng.normal(size=(r, d))
        assert np.linalg.matrix_rank(B @ A) == r
