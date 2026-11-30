"""Tests de la animación de la historia (animaciones/historia.py).

Fijan que los números reales y las paradas del diagrama cuentan lo que dice el
guion (docs/superpowers/specs/2026-11-30-historia-design.md).

    .venv/bin/python -m pytest tests/test_historia.py -v
"""

import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "animaciones"))

from vias import cargar_datos  # noqa: E402


# ---- Datos reales -------------------------------------------------------------
def test_tfidf_no_distingue():
    t = cargar_datos()["tfidf"]
    s = t["sim"]
    assert s[0][1] == s[0][2] == s[1][2]          # 0,065 las tres
    assert 0 < s[0][1] < 0.1
    assert t["compartidas"]["0-1"] == ["la"]


def test_embeddings_si_distinguen():
    s = cargar_datos()["embeddings"]["sim"]
    assert s[0][1] > 0.6 > 0.1 > max(s[0][2], s[1][2])


# ---- Paradas ------------------------------------------------------------------
import re  # noqa: E402

from vias import CAPITULOS, PARADAS  # noqa: E402

BIB = set(re.findall(r"^@\w+\{([^,]+),", (RAIZ / "references.bib").read_text(), re.M))


def test_paradas_respaldadas_por_bib():
    for p in PARADAS:
        assert p.claves and set(p.claves) <= BIB, p.nombre


def test_anios_de_primera_aparicion():
    a = {p.nombre: p.anio for p in PARADAS}
    assert a["atención"] == 2014 and a["BERT"] == 2018 and a["agentes"] == 2022


def test_cada_capitulo_1_a_10_tiene_parada():
    assert {p.capitulo for p in PARADAS} == set(range(1, 11))
    assert len(CAPITULOS) == 12


def test_lineas_avanzan_en_el_tiempo():
    for linea in "AB":
        anios = [p.anio for p in PARADAS if p.linea == linea and p.capitulo != 2]
        assert anios == sorted(anios)


# ---- Pies de la escena --------------------------------------------------------
import ast  # noqa: E402


# método -> posición del texto del pie
PIES = {"pie": 0, "decir": 0, "narrar": 0, "problema": 0, "entrar_capitulo": 1}


def test_pies_caben_y_se_leen():
    arbol = ast.parse((RAIZ / "animaciones" / "historia.py").read_text())
    pies = 0
    for n in ast.walk(arbol):
        metodo = getattr(n.func, "attr", "") if isinstance(n, ast.Call) else ""
        if metodo in PIES:
            arg = n.args[PIES[metodo]] if len(n.args) > PIES[metodo] else None
            if not isinstance(arg, ast.Constant):
                continue                      # texto que llega por variable: se revisa donde nace
            t = arg.value
            lineas = t.split("\n")
            assert len(lineas) <= 2 and max(map(len, lineas)) <= 80, t
            if any(s in t for s in "−+≈→="):
                assert any(k.arg == "voz" for k in n.keywords), t
            pies += 1
    assert pies > 0


# ---- Render final e índice ----------------------------------------------------
import json  # noqa: E402
import subprocess  # noqa: E402


def test_indice_de_capitulos():
    caps = json.loads((RAIZ / "media" / "historia_capitulos.json").read_text())["capitulos"]
    t = [c["t"] for c in caps]
    dur = float(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
         str(RAIZ / "images" / "00-historia.mp4")], text=True))
    assert [c["k"] for c in caps] == list(range(12))
    assert t == sorted(t) and t[-1] < dur
    assert 10 * 60 <= dur <= 15 * 60


def test_indice_de_la_pagina_coincide():
    caps = json.loads((RAIZ / "media" / "historia_capitulos.json").read_text())["capitulos"]
    pagina = (RAIZ / "bloque1" / "00-panorama.qmd").read_text()
    for c in caps:
        assert f'data-t="{c["t"]}"' in pagina, c["titulo"]


# ---- Arreglos de la revisión final --------------------------------------------
def _textos_de_pies():
    arbol = ast.parse((RAIZ / "animaciones" / "historia.py").read_text())
    out = []
    for n in ast.walk(arbol):
        metodo = getattr(n.func, "attr", "") if isinstance(n, ast.Call) else ""
        if metodo in PIES and len(n.args) > PIES[metodo] and isinstance(n.args[PIES[metodo]], ast.Constant):
            out.append(n.args[PIES[metodo]].value)
    return out


def test_ventana_de_ngramas_cubre_palabras_enteras():
    from historia import palabras
    g = palabras("El gato duerme sobre la")
    assert [w.text for w in g] == ["El", "gato", "duerme", "sobre", "la"]


def test_tool_calling_no_se_fecha_en_2024():
    t = " ".join(_textos_de_pies())
    assert "tool calling, en 2023" in t


def test_capitulo_4_no_dice_que_la_atencion_siga_difuminando():
    assert not any("lo lejano sigue" in t for t in _textos_de_pies())


def test_pie_de_figura_explica_los_anios():
    assert "primera aparición" in (RAIZ / "bloque1" / "00-panorama.qmd").read_text()
