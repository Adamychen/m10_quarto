"""
Paradas y diagrama de las dos vías para la animación de la historia
(animaciones/historia.py).

Los números reales salen de scripts/build_historia_anim_data.py y se leen de
datos_historia.json.
"""

import json
from pathlib import Path

DATOS = Path(__file__).resolve().parent / "datos_historia.json"


def cargar_datos():
    return json.loads(DATOS.read_text())


# ---- Paradas ------------------------------------------------------------------
from dataclasses import dataclass  # noqa: E402

from manim import (DOWN, LEFT, UP, CubicBezier, Dot, Line, VGroup,  # noqa: E402
                   VMobject)

from comun import CLARO, FOCO, FONDO, OK, PROC, SUAVE, TINTA, rotulo, texto  # noqa: E402


@dataclass(frozen=True)
class Parada:
    nombre: str
    anio: int
    linea: str          # "A" (representar), "B" (generar), "cruce" o "union"
    capitulo: int
    claves: tuple       # claves de references.bib que respaldan la parada


# Año de primera aparición (aunque sea preprint), no el del congreso.
PARADAS = [
    Parada("contar", 1972, "A", 1, ("sparckjones1972statistical", "salton1988termweighting")),
    Parada("contexto", 1954, "A", 2, ("harris1954distributional", "firth1957synopsis")),
    Parada("word2vec", 2013, "A", 3, ("bengio2003neural", "mikolov2013word2vec", "pennington2014glove")),
    Parada("n-gramas", 1948, "B", 4, ("shannon1948mathematical",)),
    Parada("RNN/LSTM", 1997, "B", 4, ("hochreiter1997lstm",)),
    Parada("atención", 2014, "B", 4, ("sutskever2014seq2seq", "bahdanau2014attention")),
    Parada("Transformer", 2017, "cruce", 5, ("vaswani2017attention",)),
    Parada("BERT", 2018, "A", 5, ("peters2018deep", "devlin2019bert")),
    Parada("GPT", 2018, "B", 5, ("radford2018gpt",)),
    Parada("SBERT/E5", 2019, "A", 6, ("reimers2019sbert", "wang2022e5")),
    Parada("GPT-3", 2020, "B", 7, ("radford2019gpt2", "brown2020gpt3")),
    Parada("ChatGPT", 2022, "B", 8, ("ouyang2022training", "openai2022chatgpt")),
    Parada("RAG", 2020, "union", 9, ("lewis2020rag",)),
    Parada("agentes", 2022, "union", 10, ("yao2023react", "mcp")),
]

CAPITULOS = [
    "La pregunta",
    "Contar palabras",
    "La compañía de las palabras",
    "Embeddings densos",
    "Generar lenguaje",
    "Transformer: el cruce",
    "De palabras a frases",
    "Escalar",
    "Seguir instrucciones",
    "Las vías se unen: RAG",
    "Herramientas y agentes",
    "Mapa del módulo",
]


# ---- Diagrama -----------------------------------------------------------------
YA, YB = 1.2, -1.2           # altura de cada vía
X0, XC, XU, X1 = -6.3, -1.0, 4.3, 6.4   # inicio, cruce, unión, final

POS = {
    "contar": (-5.4, YA), "contexto": (-4.0, YA), "word2vec": (-2.6, YA),
    "n-gramas": (-5.6, YB), "RNN/LSTM": (-4.05, YB), "atención": (-2.55, YB),
    "Transformer": (XC, 0), "BERT": (0.8, YA), "GPT": (0.8, YB),
    "SBERT/E5": (2.4, YA), "GPT-3": (1.85, YB), "ChatGPT": (3.05, YB),
    "RAG": (XU, 0), "agentes": (5.7, 0),
}


def _p(x, y):
    return [x, y, 0]


def _curva(a, b):
    """Tramo en S entre dos alturas, con tangentes horizontales en los extremos."""
    dx = (b[0] - a[0]) * 0.5
    return CubicBezier(_p(*a), _p(a[0] + dx, a[1]), _p(b[0] - dx, b[1]), _p(*b))


def _via(y, color):
    """Una vía: recta, baja (o sube) al cruce, vuelve a su altura y acaba en la unión."""
    tramos = [
        Line(_p(X0, y), _p(-2.4, y)),
        _curva((-2.4, y), (XC, 0)),
        _curva((XC, 0), (0.4, y)),
        Line(_p(0.4, y), _p(3.2, y)),
        _curva((3.2, y), (XU, 0)),
    ]
    via = VMobject()
    for t in tramos:
        via.append_points(t.points)
    return via.set_stroke(color, width=6, opacity=0.55)


class Vias(VGroup):
    """Las dos vías (representar arriba, generar abajo), el cruce y la unión."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.via_a = _via(YA, CLARO)
        self.via_b = _via(YB, PROC)
        self.via_u = Line(_p(XU, 0), _p(X1, 0)).set_stroke(OK, width=6, opacity=0.55)
        self.nombre_a = texto("REPRESENTAR", size=18, color=CLARO).move_to(_p(X0 + 0.9, YA + 0.95))
        self.nombre_b = texto("GENERAR", size=18, color=PROC).move_to(_p(X0 + 0.6, YB - 0.95))
        self.paradas = {}
        for p in PARADAS:
            self.paradas[p.nombre] = self._parada(p)
        self.add(self.via_a, self.via_b, self.via_u, self.nombre_a, self.nombre_b,
                 *self.paradas.values())
        self.fijar(-1)

    def _parada(self, p):
        x, y = POS[p.nombre]
        punto = Dot(_p(x, y), radius=0.12, color=TINTA)
        punto.set_stroke(FONDO, width=3, background=True)
        nombre = rotulo(p.nombre, size=21)
        anio = texto(str(p.anio), size=15)
        etiqueta = VGroup(nombre, anio).arrange(DOWN, buff=0.06)
        if p.linea == "A":
            etiqueta.next_to(punto, UP, buff=0.14)
        elif p.linea == "B":
            etiqueta.next_to(punto, DOWN, buff=0.14)
        elif p.nombre == "Transformer":
            etiqueta.next_to(punto, LEFT, buff=0.2)
        else:
            etiqueta.next_to(punto, UP, buff=0.14)
        return VGroup(punto, etiqueta)

    def _color(self, p, capitulo):
        if p.capitulo == capitulo:
            return FOCO
        return TINTA if p.capitulo < capitulo else SUAVE

    def marcar(self, capitulo):
        """Animaciones que dejan en naranja las paradas del capítulo, en tinta las ya vistas."""
        return [self.paradas[p.nombre].animate.set_color(self._color(p, capitulo))
                for p in PARADAS]

    def fijar(self, capitulo):
        """Lo mismo que `marcar`, sin animar."""
        for p in PARADAS:
            self.paradas[p.nombre].set_color(self._color(p, capitulo))


    def resaltar(self, nombres, color):
        """Animaciones que pintan de `color` las paradas nombradas y el resto en suave."""
        return [self.paradas[p.nombre].animate.set_color(color if p.nombre in nombres else SUAVE)
                for p in PARADAS]
