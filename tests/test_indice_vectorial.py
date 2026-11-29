"""Tests de la animación del índice vectorial (animaciones/indice_vectorial.py).

Fijan que los datos reales y el dibujo 2D cuentan la historia del guion
(docs/superpowers/specs/2026-11-29-indice-vectorial-design.md).

    .venv/bin/python -m pytest tests/test_indice_vectorial.py -v
"""

import sys

import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "animaciones"))

from geometria_vectordb import (  # noqa: E402
    CAPAS, CENTROIDES, CONSULTA, PUNTOS, cargar_datos, celda, hnsw, ivf, knn,
    poligonos_celdas,
)


def test_datos_reales():
    D = cargar_datos()
    assert D["consulta"] == "¿Cuánto cobran por enviar dinero al extranjero?"
    assert len(D["faq"]) == 14
    assert D["top"][0] == 4                      # transferencias internacionales
    cos = [f["cos"] for f in D["faq"]]
    assert D["top"] == sorted(range(14), key=lambda i: -cos[i])[:3]
    b = D["benchmark"]
    assert [r["nprobe"] for r in b["ivf"]] == [1, 4, 16]
    assert [r["ef"] for r in b["hnsw"]] == [4, 16, 64, 256]
    rec = [r["recall"] for r in b["hnsw"]]
    assert rec == sorted(rec) and rec[-1] > rec[0]   # la perilla compra recall


def test_dibujo_coincide_con_coseno_real():
    assert knn(CONSULTA, 3) == cargar_datos()["top"]


def test_relleno_no_gana():
    assert knn(CONSULTA, 1)[0] < 14


def test_ivf_falla_en_la_frontera_y_nprobe_lo_arregla():
    a, b = ivf(CONSULTA, 1), ivf(CONSULTA, 2)
    assert a.encontrado != 4 and a.encontrado < 14
    assert b.encontrado == 4
    assert a.comparaciones < b.comparaciones < len(PUNTOS)
    assert celda(4) != celda(a.encontrado)       # el bueno está en la celda vecina


def test_hnsw_se_atasca_y_ef_lo_arregla():
    a, b = hnsw(CONSULTA, 1), hnsw(CONSULTA, 4)
    assert a.encontrado == 3                     # SEPA, con total seguridad
    assert b.encontrado == 4
    assert a.comparaciones < b.comparaciones < len(PUNTOS)
    assert [c for c, _ in a.camino] == sorted([c for c, _ in a.camino], reverse=True)


def test_grafo_simetrico_y_capas_anidadas():
    for capa in CAPAS:
        for u, vs in capa.items():
            assert all(u in capa[v] for v in vs)
    for sup, inf in zip(CAPAS[1:], CAPAS[:-1]):
        assert set(sup) <= set(inf)
    assert set(CAPAS[0]) == set(range(len(PUNTOS)))


def test_poligonos_de_celdas_contienen_sus_puntos():
    from matplotlib.path import Path as Ruta
    pols = poligonos_celdas((-6.2, 6.2), (-2.6, 2.5))
    assert len(pols) == len(CENTROIDES)
    for i, p in enumerate(PUNTOS):
        assert Ruta(pols[celda(i)]).contains_point(p)


def _lloyd(cents):
    asign = np.argmin(np.linalg.norm(PUNTOS[:, None] - cents[None], axis=2), axis=1)
    return np.array([PUNTOS[asign == c].mean(axis=0) for c in range(len(cents))])


def test_centroides_son_un_punto_fijo_de_kmeans():
    # Un IVF real calcula los centroides con k-means: cada uno es la media de su celda.
    assert np.abs(_lloyd(CENTROIDES) - CENTROIDES).max() < 0.05


def test_capa0_es_el_grafo_de_vecinos_sin_retoques():
    # Ninguna arista de vecino cercano se borra a mano: la capa 0 es el 3-NN simétrico.
    n = len(PUNTOS)
    esperado = {u: set() for u in range(n)}
    for i in range(n):
        d = np.linalg.norm(PUNTOS - PUNTOS[i], axis=1)
        for j in np.argsort(d, kind="stable")[1:4]:
            esperado[i].add(int(j))
            esperado[int(j)].add(i)
    assert {u: set(v) for u, v in CAPAS[0].items()} == esperado
