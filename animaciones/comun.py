"""
Estilo compartido por las animaciones de atención (bloque1/01a-transformer.qmd).

Todas las escenas usan la misma paleta, el mismo título arriba y el mismo pie
explicativo abajo, para que se lean como partes de una misma explicación.

Paleta (la del sitio, ver AGENTS.md):
    FOCO   naranja  -> la palabra que pregunta («era»)
    PROC   azul     -> pesos de atención, arcos, matrices de pesos
    OK     verde    -> resultado / conclusión
    RIESGO rojo     -> posiciones bloqueadas por la máscara
"""

from manim import *

FONDO = "#ffffff"
TINTA = "#1f2933"
SUAVE = "#8a96a3"    # texto secundario y palabras sin peso
FOCO = "#e65100"     # palabra que pregunta
PROC = "#306998"     # atención / proceso
CLARO = "#4B8BBE"    # entradas
OK = "#2e7d32"       # resultado
RIESGO = "#c62828"   # bloqueado / máscara

T_TITULO = 30
T_PIE = 25
T_TEXTO = 26

config.background_color = FONDO


def texto(t, size=T_TEXTO, color=TINTA, **kw):
    return Text(t, font_size=size, color=color, **kw)


class EscenaExplicada(Scene):
    """Escena con un título fijo arriba y un pie que se va sustituyendo."""

    def setup(self):
        self.titulo_actual = None
        self.pie_actual = None

    def titulo(self, t):
        nuevo = texto(t, size=T_TITULO).to_edge(UP, buff=0.4)
        if self.titulo_actual is None:
            self.play(FadeIn(nuevo, shift=DOWN * 0.2), run_time=0.6)
        else:
            self.play(FadeOut(self.titulo_actual), FadeIn(nuevo), run_time=0.6)
        self.titulo_actual = nuevo

    def pie(self, t, espera=None):
        """Pie de dos líneas como máximo. La espera crece con la longitud."""
        nuevo = texto(t, size=T_PIE, line_spacing=0.9).to_edge(DOWN, buff=0.35)
        if self.pie_actual is None:
            self.play(FadeIn(nuevo), run_time=0.5)
        else:
            self.play(FadeOut(self.pie_actual), FadeIn(nuevo), run_time=0.5)
        self.pie_actual = nuevo
        self.wait(espera if espera is not None else 1.0 + 0.035 * len(t))

    def quitar_pie(self):
        if self.pie_actual is not None:
            self.play(FadeOut(self.pie_actual), run_time=0.4)
            self.pie_actual = None

    def limpiar(self, *objetos):
        self.play(*[FadeOut(o) for o in objetos], run_time=0.5)
