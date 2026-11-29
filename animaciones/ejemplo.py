"""
Ejemplo de juguete compartido por las animaciones 2, 3 y 4 de la atención.

Cuatro palabras de la frase del trofeo, d = 3 rasgos inventados y d_k = 2.
Todos los números que salen en pantalla se calculan aquí con numpy. No es un
modelo real. Incluye también los ayudantes de matrices y la barra de progreso.
"""

import numpy as np

from comun import *  # noqa: F401,F403

FRASE = ["El", "trofeo", "no", "cabía", "en", "la", "maleta",
         "porque", "era", "demasiado", "grande"]
TOKENS = ["trofeo", "maleta", "era", "grande"]
RASGOS = ["objeto", "tamaño", "verbo"]
ERA, TROFEO, GRANDE = 2, 0, 3

# ---- Cálculo (toda la cuenta sale de aquí) ---------------------------------
X = np.array([[1, 1, 0], [1, 0, 0], [0, 0, 1], [0, 1, 0]], float)
W_Q = np.array([[1, 0], [0, 0], [2, 1]], float)
W_K = np.array([[1, 0], [1, 1], [0, 0]], float)
W_V = np.array([[1, 0], [0, 1], [0, 0]], float)

Q, K, V = X @ W_Q, X @ W_K, X @ W_V
D_K = Q.shape[1]
RAW = Q @ K.T                          # QK^T
S = RAW / np.sqrt(D_K)                 # escalado
E = np.exp(S)
A = E / E.sum(axis=1, keepdims=True)   # softmax por filas
OUT = A @ V                            # salida

# Versión causal (animación 3): máscara con -inf por encima de la diagonal.
M = np.triu(np.full((4, 4), -np.inf), k=1)
E_C = np.exp(S + M)                    # exp(-inf) = 0
A_C = E_C / E_C.sum(axis=1, keepdims=True)
OUT_C = A_C @ V


def num(v, dec):
    return f"{v:.{dec}f}"


def coma(v, dec):
    """Número para los pies. Punto decimal, como el resto del sitio."""
    return num(v, dec)


def vec(v, dec=0):
    return r"[\," + r",\ ".join(num(x, dec) for x in v) + r"\,]"


def mat(m, dec=0, scale=0.75, h_buff=0.9):
    filas = [[num(v, dec) for v in fila] for fila in m]
    # Matrix usa blanco por defecto: en fondo blanco hay que pintarlo.
    return Matrix(filas, v_buff=0.6, h_buff=h_buff).scale(scale).set_color(TINTA)


def filas_lab(matriz, textos, size=22):
    g = VGroup(*[texto(t, size=size) for t in textos])
    for lab, fila in zip(g, matriz.get_rows()):
        lab.next_to(matriz, LEFT, buff=0.25).match_y(fila)
    return g


def cols_lab(matriz, textos, size=18, color=TINTA):
    g = VGroup(*[texto(t, size=size, color=color) for t in textos])
    for lab, col in zip(g, matriz.get_columns()):
        lab.next_to(matriz, UP, buff=0.18).match_x(col)
    return g


def nombre(tex, matriz, buff=0.55):
    return MathTex(tex, font_size=34, color=TINTA).next_to(matriz, UP, buff=buff)


def marco_fila(matriz, i, color=FOCO):
    return SurroundingRectangle(matriz.get_rows()[i], color=color, buff=0.08)


def corchetes(v, dec=0):
    """Vector para los pies: [2, 1]."""
    return "[" + ", ".join(num(x, dec) for x in v) + "]"


def celda(matriz, i, j):
    return matriz.get_entries()[i * len(matriz.get_columns()) + j]


class EscenaConProgreso(EscenaExplicada):
    """Escena con una barra de pasos arriba que marca dónde estamos."""

    # ---- Barra de progreso -------------------------------------------------
    PASOS = []  # cada escena define sus pasos (MathTex)

    def crear_progreso(self):
        def chip(p):
            # Pasos que son solo texto (\text{...}) van en la fuente del sitio.
            m = re.fullmatch(r"\\text\{(.*)\}", p)
            if m:
                return texto(m.group(1), size=24, color=SUAVE)
            return MathTex(p, font_size=30, color=SUAVE)

        chips = VGroup(*[chip(p) for p in self.PASOS])
        chips.arrange(RIGHT, buff=0.9).to_edge(UP, buff=0.35)
        flechas = VGroup(*[
            Arrow(a.get_right(), b.get_left(), buff=0.15, color=SUAVE,
                  stroke_width=2, max_tip_length_to_length_ratio=0.25)
            for a, b in zip(chips[:-1], chips[1:])
        ])
        self.chips, self.flechas = chips, flechas
        self.subrayado = None
        return VGroup(chips, flechas)

    def paso(self, k):
        anims = []
        for i, c in enumerate(self.chips):
            anims.append(c.animate.set_color(FOCO if i == k else (TINTA if i < k else SUAVE)))
        nuevo = Line(LEFT, RIGHT, color=FOCO, stroke_width=4)
        nuevo.set_width(self.chips[k].width + 0.2).next_to(self.chips[k], DOWN, buff=0.12)
        anims.append(Create(nuevo) if self.subrayado is None
                     else Transform(self.subrayado, nuevo))
        self.play(*anims, run_time=0.6)
        if self.subrayado is None:
            self.subrayado = nuevo
