"""Tests de los datos de la animación de búsqueda híbrida (animaciones/hibrida.py).

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest tests/test_hibrida.py -v
"""

import json
import re
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
D = json.loads((RAIZ / "animaciones" / "datos_hibrida.json").read_text(encoding="utf-8"))
Q = {c["q"]: c for c in D["consultas"]}
ETQ = D["etiquetas"]


def test_faq_igual_que_01e():
    qmd = (RAIZ / "bloque1" / "01e-recuperacion.qmd").read_text(encoding="utf-8")
    for doc in D["faq"]:
        assert f'"{doc}"' in qmd
    assert len(D["faq"]) == len(ETQ) == 14


def test_bm25_es_suma_de_aportaciones():
    for c in D["consultas"]:
        for d in range(14):
            assert abs(sum(fila[d] for fila in c["aport"]) - c["bm25"][d]) < 1e-3


def test_e4012_lo_que_cuenta_el_video():
    c = Q["¿qué significa el error E-4012?"]
    assert [t["t"] for t in c["terminos"]] == ["significa", "error", "e-4012"]
    assert [t["df"] for t in c["terminos"]] == [0, 2, 1]
    assert c["lex"][:2] == [13, 12]          # BM25: E-4012, E-4021
    assert c["den"][:2] == [12, 13]          # embeddings: al revés
    assert c["rrf"][0]["total"] == c["rrf"][1]["total"]   # empate exacto en RRF


def test_euribor_y_clave():
    e = Q["Euríbor"]
    assert e["lex"] == [11]
    assert e["den"].index(11) == 4           # quinto por embeddings
    assert max(e["cos"]) < 0.2
    assert e["hib"][0] == 11
    k = Q["he olvidado mi clave de acceso"]
    assert k["lex"] == []                    # BM25 no encuentra nada
    assert k["den"][0] == k["hib"][0] == 7   # contraseña


def test_metricas_coinciden_con_el_relato():
    m = D["metricas"]
    for clave in ("hit1", "hit3", "mrr"):
        assert m["Híbrido"][clave] > m["Denso"][clave] > m["BM25"][clave]


def test_pies_de_dos_lineas_como_maximo():
    src = (RAIZ / "animaciones" / "hibrida.py").read_text(encoding="utf-8")
    for llamada in re.findall(r"self\.(?:decir|narrar|pie)\(((?:\"[^\"]*\"\s*)+)", src):
        txt = "".join(re.findall(r"\"([^\"]*)\"", llamada))
        assert txt.count("\\n") <= 1, txt
