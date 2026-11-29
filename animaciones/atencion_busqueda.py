"""
Animación 2/4 de la atención, para bloque1/01a-transformer.qmd.

De dónde salen Q, K y V: la atención como búsqueda blanda.
  1. Un diccionario hace una búsqueda dura: clave exacta -> un valor.
  2. La atención compara la consulta con todas las claves y mezcla todos los
     valores según el parecido (como una base vectorial, pero sin top-k).
  3. Por qué proyectar: con Q = K = X, «era» solo se parece a sí misma; con
     W_Q y W_K aprendidas, su pregunta encuentra a «trofeo».

Usa el ejemplo de juguete de ejemplo.py (mismos números que las animaciones
3 y 4). No es un modelo real.

Render (desde la raíz del proyecto):
    .venv/bin/manim -qm animaciones/atencion_busqueda.py AtencionBusqueda
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ejemplo import *  # noqa: E402,F401,F403

MONO = "Menlo"
YS = [1.0, 0.3, -0.4, -1.1]      # altura de cada fila de la tabla
X_TOK, X_CLAVE, X_BARRA, X_VALOR, X_SALIDA = -5.6, -4.1, -2.7, 2.6, 5.0
LARGO = 3.2                       # longitud de la barra más larga


def mono(t, size=24, color=TINTA):
    return Text(t, font=MONO, font_size=size, color=color)


def mtex(t, size=30, color=TINTA):
    return MathTex(t, font_size=size, color=color)


def barras(valores, color, maximo):
    g = VGroup()
    for v, y in zip(valores, YS):
        r = Rectangle(width=max(LARGO * v / maximo, 0.03), height=0.34,
                      fill_color=color, fill_opacity=0.9, stroke_width=0)
        g.add(r.move_to([X_BARRA, y, 0], aligned_edge=LEFT))
    return g


def cifras(textos, barras_, color):
    return VGroup(*[texto(t, size=20, color=color).next_to(b, RIGHT, buff=0.2)
                    for t, b in zip(textos, barras_)])


# Guion de la voz en off. El pie en pantalla resume la idea; la voz la explica
# con más calma, como lo contaría un profesor. Cada clave corresponde a un pie,
# en orden.
NARRACION = {
    "dura": (
        "Para entender la atención, empecemos por algo que seguro que ya conoces: un "
        "diccionario de Python. Le pides la clave trofeo y te devuelve su valor. Es una "
        "búsqueda dura: la consulta tiene que coincidir exactamente con una clave, y el "
        "resultado es un único valor. O aciertas, o no hay nada."
    ),
    "piezas": (
        "La atención funciona con estas mismas tres piezas: una consulta, que llamamos Q; "
        "unas claves, que son la K; y unos valores, la V. Lo que cambia es la forma de buscar."
    ),
    "vectores": (
        "Aquí la consulta y las claves ya no son palabras, sino vectores de números. Así que "
        "en lugar de preguntar si coinciden exactamente, podemos medir cuánto se parece la "
        "consulta de era a cada una de las claves."
    ),
    "producto": (
        "Para medir ese parecido usamos el producto escalar entre la consulta y cada clave: "
        "se multiplican los números posición a posición y se suman. Con trofeo sale un cinco, "
        "la puntuación más alta. Y fíjate en algo importante: aquí ninguna clave se descarta. "
        "Todas reciben su puntuación."
    ),
    "softmax": (
        "Luego esas puntuaciones se convierten en pesos que suman el cien por cien. Esto se "
        "hace con una función llamada softmax, cuya cuenta veremos con detalle en el "
        "siguiente vídeo. Estos pesos son exactamente los arcos que veíamos antes: trofeo se "
        "lleva más del setenta por ciento."
    ),
    "mezcla": (
        "Y ahora viene lo interesante. La salida no es un único valor, como en el diccionario, "
        "sino una mezcla de todos los valores, cada uno multiplicado por su peso. Como trofeo "
        "pesa mucho más que el resto, el resultado se parece sobre todo a su valor."
    ),
    "rag": (
        "Si has visto RAG, esto te sonará: una base vectorial también compara una consulta con "
        "muchos documentos. La diferencia es que la base vectorial se queda con los k mejores "
        "y descarta el resto, mientras que la atención no descarta nada: lo mezcla todo."
    ),
    "sin_proy": (
        "Queda una pregunta. ¿Por qué no usamos directamente los vectores de las palabras como "
        "consulta y como clave? Mira lo que pasa. El vector de era solo tiene el rasgo de "
        "verbo, y no comparte ningún rasgo con las demás palabras. Así que solo se parece "
        "a sí misma, y no encontraría nada útil."
    ),
    "con_proy": (
        "Por eso, antes de comparar, cada vector se multiplica por unas matrices aprendidas, "
        "W Q y W K. Con ellas, la pregunta de era se transforma: ahora busca algo que sea un "
        "objeto y tenga tamaño. Y eso lo encuentra precisamente en trofeo."
    ),
    "tres": (
        "Y esta es la razón de que haya tres matrices distintas. Lo que una palabra busca, "
        "lo que la hace encontrable para las demás, y lo que finalmente aporta, no tienen "
        "por qué ser lo mismo. Cada cosa tiene su propia proyección."
    ),
    "cierre": (
        "Un último detalle: nadie programa estas matrices a mano. Se ajustan solas durante "
        "el entrenamiento. Los nombres de consulta, clave y valor son solo una forma útil de "
        "interpretar lo que hacen."
    ),
}


class AtencionBusqueda(EscenaExplicada):
    def construct(self):
        self.portada("Consulta, clave y valor",
                     "¿De dónde salen Q, K y V?",
                     "Bloque 1 · Transformer · La atención, 2 de 4",
                     voz="Segunda animación sobre la atención. ¿De dónde salen la consulta, "
                         "la clave y el valor? Empecemos por algo que ya conoces.")
        self.diccionario()
        self.busqueda_blanda()
        self.por_que_proyectar()
        self.cierre("La atención es una búsqueda blanda: compara con todas las claves\n"
                    "y mezcla todos los valores según el parecido.",
                    "la cuenta completa con matrices")

    # ---- 1. Búsqueda dura ------------------------------------------------
    def diccionario(self):
        self.titulo("Primero, una búsqueda que ya conoces")
        consulta = mono('d["trofeo"]', size=28, color=FOCO).move_to([X_CLAVE + 0.6, 2.2, 0])
        cab_k = texto("clave", size=20, color=SUAVE).move_to([X_CLAVE, 1.65, 0])
        cab_v = texto("valor", size=20, color=SUAVE).move_to([X_VALOR, 1.65, 0])
        claves = VGroup(*[mono(f'"{t}"', size=24).move_to([X_CLAVE, y, 0])
                          for t, y in zip(TOKENS, YS)])
        valores = VGroup(*[mtex(vec(V[i])).move_to([X_VALOR, y, 0])
                           for i, y in enumerate(YS)])
        puntos = VGroup(*[mono(":", size=24, color=SUAVE).move_to([(X_CLAVE + X_VALOR) / 2, y, 0])
                          for y in YS])
        self.decir("Un diccionario hace una búsqueda dura: la consulta tiene que coincidir\n"
                   "exactamente con una clave, y devuelve su valor. Uno solo.",
                   voz=NARRACION["dura"])
        self.play(FadeIn(cab_k), FadeIn(cab_v), FadeIn(claves), FadeIn(puntos), FadeIn(valores))
        self.play(Write(consulta))
        acierto = SurroundingRectangle(VGroup(claves[TROFEO], valores[TROFEO]), color=OK, buff=0.15)
        salida = mtex(vec(V[TROFEO]), size=34, color=OK).move_to([X_SALIDA, YS[TROFEO], 0])
        flecha = Arrow(valores[TROFEO].get_right(), salida.get_left(), buff=0.2, color=OK, stroke_width=3)
        self.play(Create(acierto))
        self.play(GrowArrow(flecha), FadeIn(salida))
        self.decir("La atención usa las mismas tres piezas: una consulta (Q), unas claves (K)\n"
                   "y unos valores (V). Lo que cambia es cómo se buscan.",
                   voz=NARRACION["piezas"])
        self.play(FadeOut(VGroup(acierto, flecha, salida, puntos)))
        self.claves, self.valores, self.consulta = claves, valores, consulta
        self.cab_k, self.cab_v = cab_k, cab_v

    # ---- 2. Búsqueda blanda ----------------------------------------------
    def busqueda_blanda(self):
        self.titulo("La atención: una búsqueda blanda")
        tokens = VGroup(*[texto(t, size=24, color=FOCO if i == ERA else TINTA)
                          .move_to([X_TOK, y, 0]) for i, (t, y) in enumerate(zip(TOKENS, YS))])
        claves_k = VGroup(*[mtex(vec(K[i])).move_to([X_CLAVE + 0.3, y, 0])
                            for i, y in enumerate(YS)])
        consulta = VGroup(texto("consulta de «era»:", size=26, color=FOCO),
                          mtex(r"Q_{\text{era}} = " + vec(Q[ERA]), size=32, color=FOCO))
        consulta.arrange(RIGHT, buff=0.2).move_to([-1.2, 2.2, 0])
        cab_k = texto("clave K", size=20, color=SUAVE).move_to([X_CLAVE + 0.3, 1.65, 0])
        cab_v = texto("valor V", size=20, color=SUAVE).move_to([X_VALOR, 1.65, 0])
        self.decir("Ahora la consulta y las claves son vectores. En vez de buscar una\n"
                   "coincidencia exacta, medimos cuánto se parece la consulta a cada clave.",
                   voz=NARRACION["vectores"])
        self.play(FadeIn(tokens),
                  ReplacementTransform(self.claves, claves_k),
                  ReplacementTransform(self.consulta, consulta),
                  ReplacementTransform(self.cab_k, cab_k),
                  ReplacementTransform(self.cab_v, cab_v))

        # Parecido: producto escalar
        cab_b = texto("parecido  Q·K", size=20, color=SUAVE).move_to([X_BARRA + 1.0, 1.65, 0])
        b_par = barras(RAW[ERA], CLARO, RAW[ERA].max())
        c_par = cifras([num(v, 0) for v in RAW[ERA]], b_par, CLARO)
        self.decir(f"El parecido es el producto escalar Q·K: {self._v(Q[ERA])}"
                   f" · {self._v(K[TROFEO])} = {num(RAW[ERA, TROFEO], 0)} con «trofeo».\n"
                   "Ninguna clave se descarta: todas reciben una puntuación.",
                   voz=NARRACION["producto"])
        self.play(FadeIn(cab_b), *[GrowFromEdge(b, LEFT) for b in b_par], FadeIn(c_par))

        # Pesos: softmax
        cab_p = texto("peso", size=20, color=SUAVE).move_to(cab_b)
        b_peso = barras(A[ERA], PROC, A[ERA].max())
        c_peso = cifras([f"{num(100 * a, 1)} %" for a in A[ERA]], b_peso, PROC)
        self.decir("Los parecidos se convierten en pesos que suman 100 % (con softmax;\n"
                   "la cuenta exacta, en el siguiente vídeo). Hacen el papel de los arcos.",
                   voz=NARRACION["softmax"])
        self.play(ReplacementTransform(cab_b, cab_p),
                  *[ReplacementTransform(a, b) for a, b in zip(b_par, b_peso)],
                  *[ReplacementTransform(a, b) for a, b in zip(c_par, c_peso)], run_time=1.2)

        # Salida: mezcla de todos los valores
        valores_v = VGroup(*[mtex(vec(V[i])).move_to([X_VALOR + 0.4, y, 0])
                             for i, y in enumerate(YS)])
        self.decir("La salida no es un valor, sino la mezcla de todos, cada uno con su peso.\n"
                   "Como «trofeo» pesa más, la mezcla se parece sobre todo a su valor.",
                   voz=NARRACION["mezcla"])
        self.play(*[ReplacementTransform(a, b) for a, b in zip(self.valores, valores_v)],
                  cab_v.animate.move_to([X_VALOR + 0.4, 1.65, 0]))
        salida = mtex(vec(OUT[ERA], 2), size=34, color=OK).move_to([X_SALIDA + 0.5, sum(YS) / 4, 0])
        flechas = VGroup(*[
            Arrow(valores_v[i].get_right(), salida.get_left(), buff=0.15, color=PROC,
                  stroke_width=1 + 9 * A[ERA, i], max_tip_length_to_length_ratio=0.12)
            for i in range(4)])
        self.play(*[GrowArrow(f) for f in flechas], FadeIn(salida), run_time=1.2)
        self.pie("Es lo mismo que hace una base vectorial en RAG con una consulta y unos\n"
                 "documentos. Solo que aquí no se queda con los k mejores: los mezcla todos.",
                 voz=NARRACION["rag"])
        self.limpiar(tokens, claves_k, consulta, cab_k, cab_v, cab_p, b_peso, c_peso,
                     valores_v, flechas, salida)

    # ---- 3. Por qué tres proyecciones ------------------------------------
    def por_que_proyectar(self):
        self.titulo("¿Por qué no usar X directamente?")
        tokens = VGroup(*[texto(t, size=24, color=FOCO if i == ERA else TINTA)
                          .move_to([X_TOK, y, 0]) for i, (t, y) in enumerate(zip(TOKENS, YS))])
        filas_x = VGroup(*[mtex(vec(X[i])).move_to([X_CLAVE + 0.4, y, 0])
                           for i, y in enumerate(YS)])
        cab_x = texto("X: objeto, tamaño, verbo", size=20, color=CLARO)
        cab_x.move_to([X_CLAVE + 0.4, 1.65, 0])
        regla = mtex(r"Q = K = X", size=32, color=SUAVE).move_to([0, 2.3, 0])
        self.decir("Si la consulta y las claves fueran X tal cual, «era» solo se parecería\n"
                   "a sí misma: no comparte ningún rasgo con las demás. No encontraría nada.",
                   voz=NARRACION["sin_proy"])
        self.play(FadeIn(tokens), FadeIn(filas_x), FadeIn(cab_x), FadeIn(regla))

        crudo = X @ X.T
        cab_b = mtex(r"X_{\text{era}}\cdot X", size=28, color=SUAVE).move_to([X_BARRA + 4.2, 1.65, 0])
        b_crudo = VGroup()
        for v, y in zip(crudo[ERA], YS):
            r = Rectangle(width=max(LARGO * v / 5, 0.03), height=0.34,
                          fill_color=SUAVE, fill_opacity=0.9, stroke_width=0)
            b_crudo.add(r.move_to([X_BARRA + 3.0, y, 0], aligned_edge=LEFT))
        c_crudo = cifras([num(v, 0) for v in crudo[ERA]], b_crudo, SUAVE)
        self.play(FadeIn(cab_b), *[GrowFromEdge(b, LEFT) for b in b_crudo], FadeIn(c_crudo))
        marco = SurroundingRectangle(VGroup(tokens[ERA], c_crudo[ERA]), color=FOCO, buff=0.1)
        self.play(Create(marco))

        cab_q = mtex(r"Q_{\text{era}}\cdot K", size=28, color=PROC).move_to(cab_b)
        b_qk = VGroup()
        for v, y in zip(RAW[ERA], YS):
            r = Rectangle(width=max(LARGO * v / 5, 0.03), height=0.34,
                          fill_color=PROC, fill_opacity=0.9, stroke_width=0)
            b_qk.add(r.move_to([X_BARRA + 3.0, y, 0], aligned_edge=LEFT))
        c_qk = cifras([num(v, 0) for v in RAW[ERA]], b_qk, PROC)
        marco_t = SurroundingRectangle(VGroup(tokens[TROFEO], c_qk[TROFEO]), color=OK, buff=0.1)
        regla2 = mtex(r"Q = X\,W_Q, \qquad K = X\,W_K", size=32, color=PROC).move_to(regla)
        self.decir(f"Con proyecciones aprendidas, la pregunta de «era» pasa a ser {self._v(Q[ERA])}:\n"
                   "busca algo que sea un objeto con tamaño. Y lo encuentra en «trofeo».",
                   voz=NARRACION["con_proy"])
        self.play(FadeOut(marco), ReplacementTransform(cab_b, cab_q),
                  ReplacementTransform(regla, regla2),
                  *[ReplacementTransform(a, b) for a, b in zip(b_crudo, b_qk)],
                  *[ReplacementTransform(a, b) for a, b in zip(c_crudo, c_qk)], run_time=1.2)
        self.play(Create(marco_t))
        self.pie("Por eso hay tres matrices distintas: lo que una palabra busca (Q), lo que\n"
                 "la hace encontrable (K) y lo que aporta (V) no tienen por qué coincidir.",
                 voz=NARRACION["tres"])
        self.narrar("Nadie programa W_Q, W_K ni W_V: el entrenamiento las ajusta.\n"
                    "Los nombres consulta, clave y valor son una interpretación útil.",
                    voz=NARRACION["cierre"])

    @staticmethod
    def _v(v, dec=0):
        return corchetes(v, dec)
