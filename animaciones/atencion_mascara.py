"""
Animación 4/4 de la atención, para bloque1/01a-transformer.qmd.

Atención causal: el mismo ejemplo de juguete de la animación 3, pero sumando
la máscara M (0 en el pasado, -inf en el futuro) antes del softmax. Muestra por
qué -inf se convierte en un peso 0, cómo se reparte de nuevo cada fila y qué
pierde «era» al no poder mirar a «grande».

Todos los números salen de ejemplo.py (numpy). No es un modelo real.

Render (desde la raíz del proyecto):
    .venv/bin/manim -qm animaciones/atencion_mascara.py AtencionMascara
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ejemplo import *  # noqa: E402,F401,F403

ROSA = "#f6d6d6"  # fondo de las celdas bloqueadas


def entrada_s(v, dec=2):
    return r"-\infty" if np.isinf(v) else num(v, dec)


def mat_tex(m, scale=0.75, h_buff=1.5, rojo=True, dec=2):
    """Matriz que admite -inf; las celdas -inf van en rojo."""
    filas = [[entrada_s(v, dec) for v in fila] for fila in m]
    mt = Matrix(filas, v_buff=0.6, h_buff=h_buff).scale(scale).set_color(TINTA)
    if rojo:
        for e, v in zip(mt.get_entries(), m.flatten()):
            if np.isinf(v):
                e.set_color(RIESGO)
    return mt


# Guion de la voz en off. El pie en pantalla resume la idea; la voz la explica
# con más calma, como lo contaría un profesor. Cada clave corresponde a un pie,
# en orden.
NARRACION = {
    "orden": (
        "Hay un detalle que todavía no hemos tenido en cuenta. Un modelo generativo, como "
        "los LLM que usamos a diario, escribe de izquierda a derecha, una palabra detrás de "
        "otra. Así que cuando está procesando era, la palabra grande todavía ni siquiera "
        "existe: no se ha generado."
    ),
    "no_mirar": (
        "Por tanto, era no puede mirarla. Sería como hacer trampa: mirar una palabra del "
        "futuro. La pregunta es cómo se impide esto dentro de la fórmula. Y la respuesta "
        "es sorprendentemente simple: con una máscara que se suma justo antes del softmax."
    ),
    "partida": (
        "Partimos de las mismas puntuaciones escaladas que calculamos en el vídeo anterior. "
        "Hasta aquí no ha cambiado nada: cada palabra sigue puntuando a todas las demás."
    ),
    "mascara": (
        "Ahora sumamos la máscara M. Es una matriz que vale cero en las posiciones que sí se "
        "pueden mirar, es decir, la diagonal y todo lo que queda a su izquierda. Y vale menos "
        "infinito en el futuro, que es todo lo que está por encima de la diagonal."
    ),
    "borrado": (
        "Cualquier número más menos infinito sigue siendo menos infinito. Así que el futuro "
        "queda completamente borrado. En la fila de era solo sobreviven trofeo, maleta y "
        "ella misma, que son las palabras que van antes."
    ),
    "exp": (
        "Ahora aplicamos el softmax igual que antes. Y aquí está el truco: la exponencial de "
        "menos infinito es exactamente cero. Así que grande no aporta nada a la suma, que "
        "baja de casi cuarenta y ocho a unos treinta y nueve."
    ),
    "reparto": (
        "El resultado es que grande pasa a tener un cero por ciento de atención. El diecisiete "
        "por ciento que tenía antes se reparte entre el resto de palabras. Trofeo, por ejemplo, "
        "sube del setenta y dos al ochenta y siete por ciento. Y la fila sigue sumando uno."
    ),
    "triangulo": (
        "Si miramos la matriz entera, se ve muy claro: todo lo que está por encima de la "
        "diagonal son ceros. Recuerda que cada fila es la palabra que pregunta y cada columna "
        "aquella a la que mira. Cada palabra solo puede ver hacia atrás."
    ),
    "trofeo": (
        "Fíjate en trofeo. Es la primera palabra de nuestro ejemplo, así que no tiene nada "
        "detrás. Solo puede mirarse a sí misma, y toda su atención va a parar a ella."
    ),
    "grande": (
        "En el otro extremo está grande, que es la última. Ella sí puede verlo todo, así que "
        "su fila no cambia respecto a la de antes. Cuanto más al principio está una palabra, "
        "menos contexto tiene disponible."
    ),
    "media": (
        "El último paso es igual que antes: una media ponderada de los valores, pero ahora "
        "usando la fila con máscara. El valor de grande entra multiplicado por cero, así que "
        "no aporta absolutamente nada."
    ),
    "salida": (
        "¿Y cuánto cambia la salida de era? El rasgo de tamaño baja un poco, de cero coma "
        "ochenta y nueve a cero coma ochenta y siete. Pero no se pierde, porque la pista del "
        "tamaño también le llega a través de trofeo, que sí va antes."
    ),
    "cierre": (
        "Un último apunte. Durante el entrenamiento, toda esta matriz se calcula de una vez, "
        "en paralelo, para todas las posiciones. Y es precisamente la máscara la que "
        "garantiza que ninguna posición pueda ver el futuro."
    ),
}


class AtencionMascara(EscenaConProgreso):
    PASOS = [r"Q,\,K,\,V", r"QK^\top", r"\div\sqrt{d_k}", r"+\,M",
             r"\operatorname{softmax}", r"A\,V"]

    def construct(self):
        self.portada("Atención causal",
                     "¿Por qué un LLM no puede mirar al futuro?",
                     "Bloque 1 · Transformer · La atención, 4 de 4",
                     voz="Última animación sobre la atención. ¿Por qué un modelo de lenguaje "
                         "no puede mirar al futuro de la frase?")
        self.contenido()
        self.cierre("La máscara suma −∞ al futuro: tras el softmax,\nsu peso es exactamente cero.",
                    "Bloque 1 · LLM e inferencia",
                    voz="La máscara suma menos infinito al futuro: tras el softmax, su peso es exactamente cero.")

    def contenido(self):
        self.intro()
        self.decir("Partimos de las puntuaciones escaladas del vídeo anterior.\n"
                   "Hasta aquí, nada cambia: cada palabra puntúa a todas.",
                   voz=NARRACION["partida"])
        self.play(FadeIn(self.crear_progreso()))
        self.paso(3)
        self.paso_mascara()
        self.paso(4)
        self.paso_softmax()
        self.paso(5)
        self.paso_salida()

    # ---- 1. Planteamiento ----------------------------------------------------
    def intro(self):
        self.titulo("Atención causal: solo hacia atrás")
        palabras = VGroup(*[texto(t, size=30, color=FOCO if i == ERA else TINTA)
                            for i, t in enumerate(TOKENS)])
        palabras.arrange(RIGHT, buff=0.9).shift(UP * 0.4)
        flecha = Arrow(palabras.get_left() + DOWN * 0.6, palabras.get_right() + DOWN * 0.6,
                       buff=0, color=SUAVE, stroke_width=3)
        orden = texto("orden de generación", size=20, color=SUAVE).next_to(flecha, DOWN, buff=0.15)
        self.decir("Un LLM generativo escribe de izquierda a derecha. Cuando procesa\n"
                   "«era», la palabra «grande» todavía no se ha generado.",
                   voz=NARRACION["orden"])
        self.play(FadeIn(palabras[:ERA + 1], lag_ratio=0.3), GrowArrow(flecha), FadeIn(orden))
        fantasma = palabras[GRANDE].copy().set_opacity(0.25)
        tachon = Line(fantasma.get_left(), fantasma.get_right(), color=RIESGO, stroke_width=4)
        self.decir("Así que «era» no puede mirarla. ¿Cómo se impide en la fórmula?\n"
                   "Con una máscara que se suma antes del softmax.",
                   voz=NARRACION["no_mirar"])
        self.play(FadeIn(fantasma), Create(tachon))
        self.limpiar(palabras[:ERA + 1], fantasma, tachon, flecha, orden, self.titulo_actual)
        self.titulo_actual = None

    # ---- 2. Sumar la máscara -------------------------------------------------
    def etiquetas(self, m, cols=True):
        g = VGroup(filas_lab(m, TOKENS))
        if cols:
            g.add(cols_lab(m, TOKENS, size=20))
        return g

    def paso_mascara(self):
        ms = mat_tex(S, scale=0.62, h_buff=1.45)
        mas = MathTex("+", font_size=44, color=TINTA)
        mm = mat_tex(M, scale=0.62, h_buff=1.75, dec=0)
        fila = VGroup(ms, mas, mm).arrange(RIGHT, buff=0.5).shift(DOWN * 0.35 + RIGHT * 0.5)
        lab_s = self.etiquetas(ms)
        n_s = MathTex(r"QK^\top/\sqrt{d_k}", font_size=30, color=TINTA).next_to(lab_s[1], UP, buff=0.25)
        lab_m = cols_lab(mm, TOKENS, size=20)
        n_m = MathTex("M", font_size=34, color=TINTA).next_to(lab_m, UP, buff=0.25)

        self.play(FadeIn(ms), FadeIn(lab_s), FadeIn(n_s))
        self.decir("La máscara M vale 0 donde se puede mirar (la diagonal y a su izquierda)\n"
                   "y −∞ en el futuro, por encima de la diagonal.",
                   voz=NARRACION["mascara"])
        self.play(FadeIn(mas), FadeIn(mm), FadeIn(lab_m), FadeIn(n_m))
        futuro = VGroup(*[e for e, v in zip(mm.get_entries(), M.flatten()) if np.isinf(v)])
        self.play(Indicate(futuro, color=RIESGO, scale_factor=1.25), run_time=1.2)

        # Resultado S + M en el sitio de S
        msm = mat_tex(S + M, scale=0.75, h_buff=1.5).move_to(DOWN * 0.35)
        lab_sm = self.etiquetas(msm)
        n_sm = MathTex(r"QK^\top/\sqrt{d_k}+M", font_size=30, color=TINTA)
        n_sm.next_to(lab_sm[1], UP, buff=0.25)
        self.decir("Un número más −∞ es −∞: el futuro queda borrado. En la fila de «era»\n"
                   "solo sobreviven «trofeo», «maleta» y ella misma.",
                   voz=NARRACION["borrado"])
        self.play(FadeOut(VGroup(mas, mm, lab_m, n_m)),
                  ReplacementTransform(ms, msm), ReplacementTransform(lab_s, lab_sm),
                  ReplacementTransform(n_s, n_sm), run_time=1.2)
        mf = marco_fila(msm, ERA)
        self.play(Create(mf))
        self.limpiar(msm, lab_sm, n_sm, mf)

    # ---- 3. Softmax con -inf -------------------------------------------------
    def paso_softmax(self):
        f_soft = MathTex(r"e^{-\infty}=0", font_size=36, color=RIESGO).shift(UP * 2.3)
        cab = VGroup(texto("s", size=22, color=SUAVE),
                     MathTex("e^{s}", font_size=30, color=SUAVE),
                     texto("peso: sin máscara → con máscara", size=20, color=SUAVE))
        xs = [-5.0, -3.4, -1.9, -0.7]
        ancho = 4.0
        filas = VGroup()
        for j, tok in enumerate(TOKENS):
            y = 1.0 - 0.66 * j
            bloqueada = np.isinf(M[ERA, j])
            col = RIESGO if bloqueada else TINTA
            lab = texto(tok, size=24, color=FOCO if j == ERA else TINTA).move_to([xs[0], y, 0])
            s = MathTex(entrada_s(S[ERA, j] + M[ERA, j]), font_size=30, color=col).move_to([xs[1], y, 0])
            e = MathTex(num(E_C[ERA, j], 2), font_size=30, color=col).move_to([xs[2], y, 0])
            antes = Rectangle(width=max(ancho * A[ERA, j], 0.02), height=0.36,
                              stroke_color=SUAVE, stroke_width=1.5, fill_opacity=0)
            antes.move_to([xs[3], y, 0], aligned_edge=LEFT)
            ahora = Rectangle(width=max(ancho * A_C[ERA, j], 0.02), height=0.36,
                              fill_color=PROC, fill_opacity=0.9, stroke_width=0)
            ahora.move_to([xs[3], y, 0], aligned_edge=LEFT)
            p_antes = texto(f"{num(100 * A[ERA, j], 1)} %", size=20, color=SUAVE)
            p_ahora = texto(f"{num(100 * A_C[ERA, j], 1)} %", size=22,
                            color=RIESGO if bloqueada else PROC)
            p_antes.move_to([xs[3] + ancho + 0.55, y, 0])
            p_ahora.move_to([xs[3] + ancho + 1.75, y, 0])
            filas.add(VGroup(lab, s, e, antes, ahora, p_antes, p_ahora))
        for x, c in zip(xs[1:3] + [xs[3] + 2.6], cab):
            c.move_to([x, 1.65, 0])
        flechas = VGroup(*[MathTex(r"\to", font_size=26, color=SUAVE)
                           .move_to((f[5].get_center() + f[6].get_center()) / 2) for f in filas])

        self.decir(f"La exponencial de −∞ es 0. «grande» aporta 0 a la suma, que baja\n"
                   f"de {num(E[ERA].sum(), 1)} a {num(E_C[ERA].sum(), 1)}.",
                   voz=NARRACION["exp"])
        self.play(Write(f_soft))
        self.play(FadeIn(cab[:2]), *[FadeIn(f[:3]) for f in filas])
        self.decir(f"«grande» pasa a 0 %. Su {num(100 * A[ERA, GRANDE], 1)} % se reparte entre el resto: "
                   f"«trofeo»\nsube de {num(100 * A[ERA, TROFEO], 1)} % a {num(100 * A_C[ERA, TROFEO], 1)} %. "
                   "La fila sigue sumando 1.",
                   voz=NARRACION["reparto"])
        self.play(FadeIn(cab[2]), *[Create(f[3]) for f in filas], *[FadeIn(f[5]) for f in filas])
        self.play(*[GrowFromEdge(f[4], LEFT) for f in filas if f[4].width > 0.05],
                  *[FadeIn(f[4]) for f in filas if f[4].width <= 0.05],
                  *[FadeIn(f[6]) for f in filas], FadeIn(flechas), run_time=1.0)
        self.limpiar(f_soft, cab, filas, flechas)

        # Matriz A causal: triángulo inferior
        lado = 0.95
        grid, txts = VGroup(), VGroup()
        for i in range(4):
            for j in range(4):
                w = A_C[i, j]
                c = Square(side_length=lado, stroke_width=1, stroke_color=GRAY_B)
                if np.isinf(M[i, j]):
                    c.set_fill(ROSA, opacity=1)
                    t = texto("0", size=19, color=RIESGO)
                else:
                    c.set_fill(ManimColor(WHITE).interpolate(ManimColor(PROC), w), opacity=1)
                    t = texto(num(w, 3), size=19, color=WHITE if w > 0.5 else TINTA)
                c.move_to(RIGHT * (j - 1.5) * lado + UP * ((1.5 - i) * lado - 0.5))
                grid.add(c)
                txts.add(t.move_to(c))
        lf = VGroup(*[texto(t, size=22).next_to(grid[i * 4], LEFT, buff=0.25)
                      for i, t in enumerate(TOKENS)])
        lc = VGroup(*[texto(t, size=20).next_to(grid[j], UP, buff=0.2)
                      for j, t in enumerate(TOKENS)])
        na = MathTex(r"A_{\text{causal}}", font_size=34, color=TINTA)
        na.next_to(lf, UP, buff=0.35).align_to(lf, RIGHT)
        self.decir("Toda la matriz: por encima de la diagonal, ceros. Fila = quién pregunta;\n"
                   "columna = a quién mira. Cada palabra solo ve hacia atrás.",
                   voz=NARRACION["triangulo"])
        self.play(FadeIn(grid), FadeIn(txts), FadeIn(lf), FadeIn(lc), FadeIn(na), run_time=1.0)

        def marco(i, color):
            return SurroundingRectangle(VGroup(*grid[i * 4:i * 4 + 4]), color=color, buff=0.04)

        m_t = marco(TROFEO, FOCO)
        self.decir("«trofeo» es la primera palabra: solo puede mirarse a sí misma,\n"
                   "así que su fila es [1, 0, 0, 0].",
                   voz=NARRACION["trofeo"])
        self.play(Create(m_t))
        m_g = marco(GRANDE, OK)
        self.decir("«grande» es la última: lo ve todo y su fila no cambia.\n"
                   "Cuanto más atrás está una palabra, menos contexto tiene.",
                   voz=NARRACION["grande"])
        self.play(ReplacementTransform(m_t, m_g))
        self.limpiar(grid, txts, lf, lc, na, m_g)

    # ---- 4. Salida -----------------------------------------------------------
    def paso_salida(self):
        f_bi = mat(OUT[ERA:ERA + 1], 3, h_buff=1.5)
        f_ca = mat(OUT_C[ERA:ERA + 1], 3, h_buff=1.5)
        t_bi = texto("sin máscara", size=24, color=SUAVE)
        t_ca = texto("con máscara", size=24, color=PROC)
        n = MathTex(r"\text{salida}_{\text{era}}", font_size=36, color=TINTA)
        tabla = VGroup(
            VGroup(t_bi, f_bi).arrange(RIGHT, buff=0.5),
            VGroup(t_ca, f_ca).arrange(RIGHT, buff=0.5),
        ).arrange(DOWN, buff=0.6, aligned_edge=RIGHT).shift(DOWN * 0.1)
        # Primero la cuenta, con los pesos causales
        a = A_C[ERA]
        terminos = [rf"{num(a[j], 3)}\,{vec(V[j])}" for j in range(4)]
        terminos[GRANDE] = r"0\,%s" % vec(V[GRANDE])
        cuenta = VGroup(
            MathTex(r"\text{salida}_{\text{era}}=" + "+".join(terminos[:2]), font_size=32, color=TINTA),
            MathTex("+" + "+".join(terminos[2:]) + "=" + vec(OUT_C[ERA], 3), font_size=32, color=TINTA),
        ).arrange(DOWN, buff=0.3).shift(UP * 0.3)
        self.decir("La misma media ponderada de los V que antes, con la fila causal de A.\n"
                   "El V de «grande» entra multiplicado por 0: no aporta nada.",
                   voz=NARRACION["media"])
        self.play(Write(cuenta[0]))
        self.play(Write(cuenta[1]))
        self.limpiar(cuenta)

        cab = cols_lab(f_bi, RASGOS[:2], color=CLARO)
        n.next_to(cab, UP, buff=0.35)
        self.decir(f"Sin «grande», el tamaño de «era» baja un poco ({num(OUT[ERA, 1], 3)} → "
                   f"{num(OUT_C[ERA, 1], 3)}), pero no se\npierde: la pista llega a través de "
                   "«trofeo», que va antes.",
                   voz=NARRACION["salida"])
        self.play(FadeIn(n), FadeIn(cab), FadeIn(tabla[0]))
        self.play(FadeIn(tabla[1]))
        dif = SurroundingRectangle(VGroup(f_bi.get_entries()[1], f_ca.get_entries()[1]),
                                   color=FOCO, buff=0.1)
        self.play(Create(dif))
        self.narrar("Al entrenar, la matriz entera se calcula a la vez, en paralelo.\n"
                    "La máscara garantiza que ninguna posición vea el futuro.",
                    voz=NARRACION["cierre"])
