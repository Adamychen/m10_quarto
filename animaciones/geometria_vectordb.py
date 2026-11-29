"""
Datos y geometría de la animación del índice vectorial (indice_vectorial.py).

`cargar_datos()` lee los datos reales que calcula
scripts/build_vectordb_anim_data.py (cosenos del FAQ y benchmark FAISS).

El resto es ILUSTRACIÓN: un plano 2D diseñado a mano, coherente con los
cosenos reales (el top-3 por distancia en el dibujo es el top-3 real), con
las celdas de un IVF y las capas de un HNSW de juguete. Las búsquedas de
abajo son las de verdad (IVF y HNSW simplificados), así que los fallos que se
ven en pantalla se calculan, no se dibujan a mano. tests/test_indice_vectorial.py
fija que la geometría cuenta la historia del guion:

  - IVF con nprobe=1 mira solo la celda de la consulta y devuelve la SEPA (3);
    la respuesta (4) está en la celda vecina y nprobe=2 la encuentra.
  - HNSW con ef=1 baja por la izquierda y se atasca en la SEPA (3): ninguno de
    sus vecinos está más cerca. Con ef=4 sigue también un nodo peor (PUENTE) y
    llega a la respuesta (4).

Para que el dibujo sea honesto con un índice real, los centroides salen de
k-means (cada uno es la media de su celda) y la capa 0 es el grafo de los 3
vecinos más cercanos tal cual, sin aristas borradas a mano.

Índices 0-13: el FAQ de bloque1/01d-vectordb.qmd, en su orden. 14 en adelante:
relleno sin texto.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DATOS = Path(__file__).resolve().parent / "datos_vectordb.json"


def cargar_datos():
    return json.loads(DATOS.read_text())


# ---- Plano 2D (ilustración) -----------------------------------------------
CONSULTA = np.array([0.5, 0.2])

_FAQ = [
    (-1.2, 1.6),    # 0  pagar con tarjeta
    (1.0, 0.85),    # 1  no se admite tarjeta > 3.000 €; usa transferencia
    (-2.4, 1.9),    # 2  reembolso
    (-0.3, -0.3),   # 3  comisión SEPA 0,50 €
    (0.9, 0.0),     # 4  transferencias internacionales 2 %  (respuesta)
    (-3.8, -0.6),   # 5  tarjeta perdida
    (1.8, -0.9),    # 6  IBAN
    (-4.8, -1.4),   # 7  cambiar contraseña
    (3.4, 1.8),     # 8  límite de cajero
    (4.6, 0.9),     # 9  abrir cuenta
    (3.6, -1.8),    # 10 préstamos
    (4.8, -1.0),    # 11 hipoteca
    (-2.6, -2.0),   # 12 error E-4021
    (-3.6, -2.3),   # 13 error E-4012
]
_RELLENO = [
    (0.3, 1.6), (-1.9, 0.4), (-1.6, -0.6), (2.0, 1.6), (2.6, 0.3),        # 14-18
    (1.5, -1.6), (2.7, -1.0), (-3.0, 0.9), (-4.6, 0.3), (-5.2, -2.2),     # 19-23
    (-1.7, -2.4), (0.3, -2.2), (3.2, -2.4), (5.4, 2.0), (3.9, 2.4),       # 24-28
    (5.5, -2.1), (-0.4, 2.3), (1.4, 2.3), (-5.4, 1.6),                    # 29-32
    (-0.9, -0.8), (-0.2, -1.1), (-1.0, 0.0),   # 33-35  vecinos de la SEPA, lejos de la consulta
    (1.5, -0.5), (1.6, 0.5),                   # 36-37  vecinos de la respuesta
    (-0.8, 0.7),                               # 38     lleva del pago con tarjeta (0) a la SEPA
    (0.4, -0.9),                               # 39     el puente: peor que la SEPA, vecino de la respuesta
    (-0.4, 1.8), (2.3, 0.5),                   # 40-41
]
PUNTOS = np.array(_FAQ + _RELLENO, dtype=float)
N_FAQ = len(_FAQ)
PUENTE = 39


def distancia(i, q=CONSULTA):
    return float(np.linalg.norm(PUNTOS[i] - q))


def knn(q, k):
    """Búsqueda exacta: los k puntos más cercanos a q entre todos."""
    d = np.linalg.norm(PUNTOS - q, axis=1)
    return [int(i) for i in np.argsort(d, kind="stable")[:k]]


@dataclass
class Busqueda:
    encontrado: int
    comparaciones: int
    visitados: list = field(default_factory=list)   # puntos comparados, en orden
    camino: list = field(default_factory=list)      # (capa, nodo) expandidos, en orden


# ---- IVF -------------------------------------------------------------------
def _kmeans(semillas, iteraciones=100):
    """k-means (Lloyd) desde semillas fijas: los centroides acaban siendo la media de su celda."""
    c = np.array(semillas, dtype=float)
    for _ in range(iteraciones):
        asign = np.argmin(np.linalg.norm(PUNTOS[:, None] - c[None], axis=2), axis=1)
        nuevo = np.array([PUNTOS[asign == k].mean(axis=0) for k in range(len(c))])
        if np.allclose(nuevo, c):
            break
        c = nuevo
    return c


# Semillas en el centro de cada grupo; k-means hace el resto.
CENTROIDES = _kmeans([(-0.4, 0.2), (1.8, 0.1), (-3.5, -1.0), (4.2, 1.8), (4.2, -1.8), (-2.5, 1.5)])


def celda(i):
    """Celda IVF del punto i: la de su centroide más cercano."""
    return int(np.argmin(np.linalg.norm(CENTROIDES - PUNTOS[i], axis=1)))


def ivf(q, nprobe):
    """Compara q con los centroides y luego solo con los puntos de las nprobe celdas más cercanas."""
    celdas = [int(c) for c in np.argsort(np.linalg.norm(CENTROIDES - q, axis=1))[:nprobe]]
    visitados = [i for c in celdas for i in range(len(PUNTOS)) if celda(i) == c]
    mejor = min(visitados, key=lambda i: distancia(i, q))
    return Busqueda(mejor, len(CENTROIDES) + len(visitados), visitados)


def poligonos_celdas(xs, ys):
    """Polígono de cada celda IVF (Voronoi de los centroides) recortado al rectángulo xs × ys."""
    marco = [(xs[0], ys[0]), (xs[1], ys[0]), (xs[1], ys[1]), (xs[0], ys[1])]
    pols = []
    for i, c in enumerate(CENTROIDES):
        pol = marco
        for j, o in enumerate(CENTROIDES):
            if i == j:
                continue
            # Semiplano de los puntos más cerca de c que de o: n·p <= b
            n, b = o - c, (o @ o - c @ c) / 2
            pol = _recortar(pol, n, b)
        pols.append(np.array(pol))
    return pols


def _recortar(pol, n, b):
    """Sutherland-Hodgman: parte del polígono con n·p <= b."""
    fuera = [float(np.dot(n, p)) - b for p in pol]
    nuevo = []
    for k in range(len(pol)):
        p, q = np.array(pol[k]), np.array(pol[(k + 1) % len(pol)])
        fp, fq = fuera[k], fuera[(k + 1) % len(pol)]
        if fp <= 0:
            nuevo.append(tuple(p))
        if (fp <= 0) != (fq <= 0):
            t = fp / (fp - fq)
            nuevo.append(tuple(p + t * (q - p)))
    return nuevo


# ---- HNSW ------------------------------------------------------------------
def _simetrico(aristas, nodos):
    g = {n: set() for n in nodos}
    for a, b in aristas:
        g[a].add(b)
        g[b].add(a)
    return {n: sorted(v) for n, v in g.items()}


def _capa0():
    """Grafo de vecinos cercanos: cada nodo, unido a sus 3 más cercanos (simétrico), sin retoques."""
    aristas = set()
    for i in range(len(PUNTOS)):
        d = np.linalg.norm(PUNTOS - PUNTOS[i], axis=1)
        for j in np.argsort(d, kind="stable")[1:4]:
            aristas.add((i, int(j)))
    return _simetrico(aristas, range(len(PUNTOS)))


CAPAS = [
    _capa0(),
    _simetrico([(7, 5), (5, 2), (2, 0), (0, 9), (9, 11), (11, 10), (10, 12), (12, 7)],
               [0, 2, 5, 7, 9, 10, 11, 12]),
    _simetrico([(7, 2)], [2, 7]),
]
ENTRADA = 7


def _buscar_capa(q, entradas, ef, capa, nivel, dist, visitados, camino):
    """Búsqueda en haz de una capa (Malkov y Yashunin, 2018), con lista de tamaño ef."""
    def d(i):
        if i not in dist:
            dist[i] = distancia(i, q)
            visitados.append(i)
        return dist[i]

    vistos = set(entradas)
    candidatos = sorted(entradas, key=d)
    mejores = sorted(entradas, key=d)[:ef]
    while candidatos:
        c = candidatos.pop(0)
        if d(c) > d(mejores[-1]):
            break
        camino.append((nivel, c))
        for e in capa[c]:
            if e in vistos:
                continue
            vistos.add(e)
            if len(mejores) < ef or d(e) < d(mejores[-1]):
                candidatos = sorted(candidatos + [e], key=d)
                mejores = sorted(mejores + [e], key=d)[:ef]
    return mejores


def hnsw(q, ef):
    """Baja por las capas con ef=1 y busca en la capa 0 con una lista de tamaño ef."""
    dist, visitados, camino = {}, [], []
    entrada = [ENTRADA]
    for nivel in range(len(CAPAS) - 1, 0, -1):
        entrada = _buscar_capa(q, entrada, 1, CAPAS[nivel], nivel, dist, visitados, camino)
    mejores = _buscar_capa(q, entrada, ef, CAPAS[0], 0, dist, visitados, camino)
    return Busqueda(mejores[0], len(dist), visitados, camino)
