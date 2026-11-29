"""
Animación 3/4 de la atención, para bloque1/01a-transformer.qmd.

Recorre el cálculo completo con matrices, con la misma frase de la animación 1
reducida a 4 palabras: X, proyecciones Q/K/V, QK^T, escalado por sqrt(d_k),
softmax por filas, matriz de atención A y salida A·V. Una barra de progreso
arriba indica en qué paso de la fórmula estamos.

Los valores son un ejemplo de juguete (d = 3, d_k = 2) con rasgos inventados.
Todos los números que aparecen en pantalla se calculan aquí con numpy, así que
el vídeo y las cuentas son coherentes. No es un modelo real.

Render (desde la raíz del proyecto):
    .venv/bin/manim -qm animaciones/atencion_matrices.py AtencionMatrices
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ejemplo import *  # noqa: E402,F401,F403


# Guion de la voz en off. El pie en pantalla resume la idea; la voz la explica
# con más calma, como lo contaría un profesor. Cada clave corresponde a un pie,
# en orden.
NARRACION = {
    "intro": (
        "Hasta ahora hemos visto la atención de forma intuitiva. Ahora vamos a hacer las "
        "cuentas de verdad. Para que se puedan seguir, usamos un ejemplo de juguete: nos "
        "quedamos solo con cuatro palabras de la frase. Las operaciones son exactamente las "
        "que hace un Transformer; lo único inventado son los números, elegidos para que se "
        "lean bien."
    ),
    "formula": (
        "Esta es la fórmula de la atención, la que aparece en el artículo original. Asusta un "
        "poco, pero la vamos a calcular en cinco pasos, siguiendo en todo momento a la "
        "palabra era. En la parte de arriba tienes siempre a la vista en qué paso estamos."
    ),
    "x": (
        "Empezamos por la matriz X, que tiene una fila por cada palabra. En un modelo real "
        "cada fila tendría cientos o miles de números. Aquí nos bastan tres rasgos: si la "
        "palabra es un objeto, si habla de tamaño, y si es un verbo."
    ),
    "x_era": (
        "Fíjate en la fila de era: solo tiene marcado el rasgo de verbo. No sabe nada de "
        "objetos ni de tamaños, y no sabe cuál es su sujeto. Eso es justamente lo que "
        "necesita averiguar mirando al resto de la frase."
    ),
    "q": (
        "El primer paso es calcular Q, K y V. Para ello, el modelo ha aprendido una matriz "
        "de pesos, W Q. Multiplicamos X por W Q y obtenemos Q, que representa lo que busca "
        "cada palabra. La fila de era nos da su pregunta: dos, uno."
    ),
    "k": (
        "Con otra matriz distinta, W K, obtenemos K. K representa lo que cada palabra ofrece "
        "para que las demás la encuentren. Podemos pensar en ella como su etiqueta."
    ),
    "v": (
        "Y con una tercera matriz, W V, sale V: el contenido que cada palabra aporta cuando "
        "alguien le presta atención. En nuestro ejemplo, V simplemente copia dos rasgos, "
        "objeto y tamaño."
    ),
    "resumen": (
        "Así que Q, K y V son tres maneras distintas de leer la misma matriz X: qué busca "
        "cada palabra, qué ofrece y qué aporta. A partir de aquí seguimos a era, cuya "
        "pregunta es dos, uno."
    ),
    "qk": (
        "Segundo paso: multiplicamos Q por K traspuesta. El resultado es una tabla en la que "
        "cada fila es la pregunta de una palabra y cada columna lo que ofrece otra. Cada "
        "celda es un producto escalar: cuanto más se parecen pregunta y etiqueta, más alto "
        "sale el número."
    ),
    "trofeo": (
        "Hagamos una cuenta a mano. La pregunta de era, dos, uno, por la etiqueta de trofeo, "
        "dos, uno: dos por dos, más uno por uno, cinco. Es la puntuación más alta de su fila. "
        "Y mira la fila de grande: su pregunta es cero, cero, así que todo le sale cero. "
        "Grande no está buscando nada en concreto."
    ),
    "escala": (
        "Tercer paso: dividimos todo entre la raíz cuadrada de la dimensión, que aquí es dos. "
        "Parece un detalle menor, pero es importante. En un modelo real, con vectores de "
        "cientos de dimensiones, las puntuaciones serían enormes, y en el siguiente paso "
        "toda la atención acabaría en una sola palabra."
    ),
    "exp": (
        "Cuarto paso, el softmax. Primero calculamos la exponencial de cada puntuación, y "
        "después dividimos cada una entre la suma de todas, que es casi cuarenta y ocho. "
        "Gracias a eso, todos los pesos son positivos y suman exactamente uno."
    ),
    "reparto": (
        "El resultado: trofeo se lleva casi el setenta y dos por ciento de la atención de "
        "era. Pero ojo, ninguna palabra queda a cero; todas reciben algo. Es el mismo reparto "
        "que veíamos en el vídeo anterior, solo que ahora calculado paso a paso."
    ),
    "mapa": (
        "Si hacemos lo mismo con todas las filas, obtenemos la matriz A, que es el mapa de "
        "atención. Cada fila es la palabra que pregunta, y cada columna, la palabra a la que "
        "mira. Y todas las filas suman uno."
    ),
    "grande": (
        "La fila de grande es curiosa. Como su pregunta era cero, cero, todas sus puntuaciones "
        "empatan. Y cuando hay empate, el softmax reparte por igual: un veinticinco por ciento "
        "para cada palabra."
    ),
    "media": (
        "Quinto y último paso: multiplicamos A por V. La salida de era es una media de los "
        "valores de todas las palabras, ponderada con su fila de A. La palabra que más peso "
        "tiene es la que más aporta."
    ),
    "salida": (
        "Y aquí se ve el efecto. Al principio, el valor de era era cero, cero: no aportaba "
        "nada sobre objetos ni tamaños. Después de la atención vale aproximadamente cero coma "
        "ocho, cero coma nueve. Ha recogido la idea de objeto grande, sobre todo de trofeo."
    ),
    "cierre": (
        "Esto se hace para todas las palabras a la vez: cada una sale mezclada con las demás "
        "según el mapa de atención, y el resultado pasa a la siguiente capa. Un modelo real "
        "repite esto con muchas cabezas en paralelo y a lo largo de muchas capas."
    ),
}


class AtencionMatrices(EscenaConProgreso):
    PASOS = [r"Q,\,K,\,V", r"QK^\top", r"\div\sqrt{d_k}",
             r"\operatorname{softmax}", r"A\,V"]

    # ---- Escena ------------------------------------------------------------
    def construct(self):
        self.portada("La atención con matrices",
                     "¿Cómo se hace la cuenta completa, paso a paso?",
                     "Bloque 1 · Transformer · La atención, 3 de 4",
                     voz="Tercera animación sobre la atención. Ahora hacemos la cuenta "
                         "completa, con matrices, paso a paso.")
        self.contenido()
        self.cierre("Cada palabra sale como una mezcla de los valores,\npesada por su fila de la matriz de atención.",
                    "la máscara causal")

    def contenido(self):
        self.intro()
        progreso = self.crear_progreso()
        self.play(FadeIn(progreso))
        self.paso_x()
        self.paso_qkv()
        m_s, labs = self.paso_puntuaciones()
        self.paso_escalado(m_s, labs)
        self.paso_softmax()
        self.paso_salida()
        self.resultado_final(progreso)

    def intro(self):
        self.titulo("La misma atención, ahora con números")
        f = VGroup(*[texto(w, size=28) for w in FRASE]).arrange(RIGHT, buff=0.22)
        self.decir("Ejemplo de juguete: nos quedamos con 4 palabras de la frase.\n"
                   "Las cuentas son reales; los números, inventados para que se lean.",
                   voz=NARRACION["intro"])
        self.play(FadeIn(f), run_time=0.8)
        f[FRASE.index("era")].set_color(FOCO)
        quedan = [f[FRASE.index(t)] for t in TOKENS]
        sobran = [w for w in f if not any(w is q for q in quedan)]
        self.play(*[w.animate.set_opacity(0.15) for w in sobran])
        cuatro = VGroup(*[q.copy() for q in quedan]).arrange(RIGHT, buff=0.6)
        self.decir("Vamos a calcular esta fórmula en cinco pasos y a seguir\n"
                   "a «era» en cada uno. Arriba verás en qué paso estamos.",
                   voz=NARRACION["formula"])
        self.play(FadeOut(VGroup(*sobran)),
                  *[Transform(q, c) for q, c in zip(quedan, cuatro)])
        formula = MathTex(
            r"\text{Atención}(Q,K,V)=\operatorname{softmax}"
            r"\left(\frac{QK^\top}{\sqrt{d_k}}\right)V",
            font_size=40, color=TINTA,
        ).next_to(cuatro, DOWN, buff=0.8)
        self.play(Write(formula), run_time=1.2)
        self.esperar_voz()
        self.play(FadeOut(VGroup(*quedan)), FadeOut(formula),
                  FadeOut(self.titulo_actual), run_time=0.6)
        self.titulo_actual = None

    def paso_x(self):
        mx = mat(X, h_buff=1.5).shift(DOWN * 0.2)
        lab_f = filas_lab(mx, TOKENS)
        lab_c = cols_lab(mx, RASGOS, color=CLARO)
        nx = nombre("X", VGroup(mx, lab_c), buff=0.2)
        self.decir("X: una fila por palabra. En el ejemplo, cada palabra tiene 3 rasgos:\n"
                   "si es un objeto, si habla de tamaño y si es un verbo.",
                   voz=NARRACION["x"])
        self.play(FadeIn(mx), FadeIn(lab_f), FadeIn(lab_c), FadeIn(nx))
        mf = marco_fila(mx, ERA)
        self.decir(f"«era» solo tiene el rasgo «verbo»: {self._v(X[ERA])}.\n"
                   "No sabe nada de objetos ni de tamaños. Eso es lo que le falta.",
                   voz=NARRACION["x_era"])
        self.play(Create(mf))
        self.limpiar(mx, lab_f, lab_c, nx, mf)

    def paso_qkv(self):
        self.paso(0)
        mx = mat(X, scale=0.7)
        lab_f = filas_lab(mx, TOKENS)
        nx = nombre("X", mx)
        por = MathTex(r"\times", font_size=40, color=TINTA)
        igual = MathTex("=", font_size=40, color=TINTA)
        mw = mat(W_Q, scale=0.7)
        mr = mat(Q, scale=0.7)
        fila = VGroup(VGroup(lab_f, mx), por, mw, igual, mr).arrange(RIGHT, buff=0.45)
        fila.shift(DOWN * 0.2)
        nw = nombre("W_Q", mw)
        nr = nombre("Q", mr)
        nx.next_to(mx, UP, buff=0.55)
        self.decir(f"El modelo aprende una matriz de pesos W_Q. X por W_Q da Q: lo que\n"
                   f"busca cada palabra. La fila de «era» da su pregunta: {self._v(Q[ERA])}.",
                   voz=NARRACION["q"])
        self.play(FadeIn(VGroup(lab_f, mx, nx, por, mw, nw, igual)))
        mf_x = marco_fila(mx, ERA)
        mf_q = marco_fila(mr, ERA)
        self.play(FadeIn(mr), FadeIn(nr))
        self.play(Create(mf_x), Create(mf_q))

        for W, M, n_w, n_m, clave, txt in [
            (W_K, K, "W_K", "K", "k", "Con otros pesos, W_K, sale K: lo que ofrece cada palabra\n"
                                 "para que la encuentren. Es su «etiqueta»."),
            (W_V, V, "W_V", "V", "v", "Y con W_V sale V: el contenido que aporta cada palabra.\n"
                                 "Aquí V copia dos rasgos: objeto y tamaño."),
        ]:
            mw2 = mat(W, scale=0.7).move_to(mw)
            mr2 = mat(M, scale=0.7).move_to(mr)
            self.decir(txt, voz=NARRACION[clave])
            self.play(FadeOut(mf_q),
                      Transform(mw, mw2), Transform(nw, nombre(n_w, mw2)),
                      Transform(mr, mr2), Transform(nr, nombre(n_m, mr2)))
            mf_q = marco_fila(mr, ERA)
            self.play(Create(mf_q), run_time=0.4)
        self.limpiar(fila, nx, nw, nr, mf_x, mf_q)

        # Resumen: las tres lecturas de la misma X
        mats = VGroup(mat(Q, scale=0.7), mat(K, scale=0.7), mat(V, scale=0.7))
        mats.arrange(RIGHT, buff=1.3).shift(DOWN * 0.1 + RIGHT * 0.6)
        lab_f = filas_lab(mats[0], TOKENS)
        nombres = VGroup(*[nombre(n, m, buff=0.3) for n, m in zip("QKV", mats)])
        roles = VGroup(*[texto(t, size=22, color=PROC) for t in
                         ("qué busca", "qué ofrece", "qué aporta")])
        for r, m in zip(roles, mats):
            r.next_to(m, DOWN, buff=0.3)
        self.decir("Q, K y V son tres lecturas distintas de la misma X.\n"
                   f"Seguimos a «era»: su pregunta es Q = {self._v(Q[ERA])}.",
                   voz=NARRACION["resumen"])
        self.play(FadeIn(mats), FadeIn(lab_f), FadeIn(nombres), FadeIn(roles))
        mf = marco_fila(mats[0], ERA)
        self.play(Create(mf))
        self.limpiar(mats, lab_f, nombres, roles, mf)

    def paso_puntuaciones(self):
        self.paso(1)
        m = mat(RAW, h_buff=1.5).shift(DOWN * 0.45)
        labs = self.etiquetas_puntuaciones(m)
        self.decir("QKᵀ compara cada pregunta (fila) con lo que ofrece cada palabra\n"
                   "(columna). Cada celda es un producto escalar: más parecido, más alto.",
                   voz=NARRACION["qk"])
        self.play(FadeIn(m), FadeIn(labs[:4]))
        self.play(Create(labs[4]))

        q, k = Q[ERA], K[TROFEO]
        dot = MathTex(
            r"Q_{\text{era}}\cdot K_{\text{trofeo}}=" + vec(q) + r"\cdot" + vec(k)
            + rf"={num(q[0], 0)}\cdot{num(k[0], 0)}+{num(q[1], 0)}\cdot{num(k[1], 0)}"
            + rf"={num(RAW[ERA, TROFEO], 0)}",
            font_size=32, color=TINTA,
        ).next_to(labs[3], UP, buff=0.3)
        mc = SurroundingRectangle(celda(m, ERA, TROFEO), color=OK, buff=0.08)
        self.decir(f"«era» puntúa más alto a «trofeo» ({num(RAW[ERA, TROFEO], 0)}). "
                   "Y «grande» pregunta [0, 0]:\nsu fila es todo ceros, no busca nada en concreto.",
                   voz=NARRACION["trofeo"])
        self.play(Write(dot), Create(mc))
        self.limpiar(dot, mc)
        return m, labs

    @staticmethod
    def etiquetas_puntuaciones(m):
        lf, lc = filas_lab(m, TOKENS), cols_lab(m, TOKENS, size=20)
        etiqueta_f = texto("pregunta →", size=18, color=SUAVE)
        etiqueta_f.next_to(lf, UP, buff=0.25).align_to(lf, RIGHT)
        etiqueta_c = texto("↓ a quién mira", size=18, color=SUAVE)
        etiqueta_c.next_to(lc, UP, buff=0.12)
        return VGroup(lf, lc, etiqueta_f, etiqueta_c, marco_fila(m, ERA))

    def paso_escalado(self, m, labs):
        self.paso(2)
        nota = MathTex(rf"\div\sqrt{{d_k}}=\div\sqrt{{{D_K}}}\approx\div{np.sqrt(D_K):.2f}",
                       font_size=34, color=TINTA).next_to(labs[3], UP, buff=0.3)
        self.decir(f"Dividimos entre √{D_K}. Con vectores de cientos de dimensiones, sin esto\n"
                   "las puntuaciones serían enormes y el softmax iría todo a una palabra.",
                   voz=NARRACION["escala"])
        self.play(Write(nota))
        m_s = mat(S, 2, h_buff=1.5).move_to(m)
        self.play(*[FadeTransform(a, b) for a, b in zip(m.get_entries(), m_s.get_entries())],
                  Transform(m.get_brackets(), m_s.get_brackets()),
                  Transform(labs, self.etiquetas_puntuaciones(m_s)), run_time=1.2)
        self.limpiar(nota, labs, m_s, m.get_brackets())

    def paso_softmax(self):
        self.paso(3)
        f_soft = MathTex(r"\operatorname{softmax}(s)_j=\frac{e^{s_j}}{\sum_k e^{s_k}}",
                         font_size=34, color=TINTA).shift(UP * 2.2)
        self.decir("Primero la exponencial de cada puntuación; después, cada una\n"
                   f"entre la suma ({coma(E[ERA].sum(), 1)}). Así los pesos son positivos y suman 1.",
                   voz=NARRACION["exp"])
        self.play(Write(f_soft))

        cab = VGroup(texto("s", size=22, color=SUAVE),
                     MathTex("e^{s}", font_size=30, color=SUAVE),
                     texto("peso", size=22, color=SUAVE))
        filas = VGroup()
        ancho = 4.2
        for j, tok in enumerate(TOKENS):
            filas.add(VGroup(
                texto(tok, size=24, color=FOCO if j == ERA else TINTA),
                texto(coma(S[ERA, j], 2), size=22),
                texto(coma(E[ERA, j], 2), size=22),
                Rectangle(width=max(ancho * A[ERA, j], 0.02), height=0.34,
                          fill_color=PROC, fill_opacity=0.9, stroke_width=0),
                texto(f"{coma(100 * A[ERA, j], 1)} %", size=22, color=PROC),
            ))
        xs = [-5.0, -3.3, -1.8, -0.6]
        for i, fila in enumerate(filas):
            y = 0.9 - 0.62 * i
            for x, obj in zip(xs, fila[:3]):
                obj.move_to([x, y, 0])
            fila[3].move_to([xs[3], y, 0], aligned_edge=LEFT)
            fila[4].next_to(fila[3], RIGHT, buff=0.25)
        for x, c in zip(xs[1:3] + [xs[3] + 0.4], cab):
            c.move_to([x, 1.55, 0])
        suma = MathTex(rf"\textstyle\sum e^{{s}} = {num(E[ERA].sum(), 1)}",
                       font_size=30, color=TINTA)
        suma.move_to([xs[2], 0.9 - 0.62 * 4 + 0.05, 0])

        self.play(FadeIn(cab), *[FadeIn(f[:3]) for f in filas])
        self.play(FadeIn(suma))
        self.decir(f"«trofeo» se lleva el {coma(100 * A[ERA, TROFEO], 1)} %, pero ninguna palabra "
                   "queda a cero.\nEs el reparto del vídeo anterior, ahora calculado paso a paso.",
                   voz=NARRACION["reparto"])
        self.play(*[GrowFromEdge(f[3], LEFT) for f in filas],
                  *[FadeIn(f[4]) for f in filas], run_time=1.0)
        self.limpiar(f_soft, cab, filas, suma)

        # Matriz A completa, como mapa de calor
        lado = 0.95
        grid, txts = VGroup(), VGroup()
        for i in range(4):
            for j in range(4):
                w = A[i, j]
                c = Square(side_length=lado, stroke_width=1, stroke_color=GRAY_B)
                c.set_fill(ManimColor(WHITE).interpolate(ManimColor(PROC), w), opacity=1)
                c.move_to(RIGHT * (j - 1.5) * lado + UP * ((1.5 - i) * lado - 0.5))
                grid.add(c)
                txts.add(texto(num(w, 3), size=19, color=WHITE if w > 0.5 else TINTA).move_to(c))
        lf = VGroup(*[texto(t, size=22).next_to(grid[i * 4], LEFT, buff=0.25)
                      for i, t in enumerate(TOKENS)])
        lc = VGroup(*[texto(t, size=20).next_to(grid[j], UP, buff=0.2)
                      for j, t in enumerate(TOKENS)])
        na = MathTex("A", font_size=36, color=TINTA).next_to(lf, UP, buff=0.35).align_to(lf, RIGHT)
        self.decir("Lo mismo para cada fila: A es el mapa de atención.\n"
                   "Fila = quién pregunta; columna = a quién mira. Cada fila suma 1.",
                   voz=NARRACION["mapa"])
        self.play(FadeIn(grid), FadeIn(txts), FadeIn(lf), FadeIn(lc), FadeIn(na), run_time=1.0)
        fila_era = SurroundingRectangle(VGroup(*grid[ERA * 4:ERA * 4 + 4]), color=FOCO, buff=0.04)
        suma1 = texto("suma = 1", size=22, color=FOCO).next_to(fila_era, RIGHT, buff=0.2)
        self.play(Create(fila_era), FadeIn(suma1))
        fila_g = SurroundingRectangle(VGroup(*grid[GRANDE * 4:GRANDE * 4 + 4]), color=SUAVE, buff=0.04)
        self.decir("«grande» preguntaba [0, 0]: todas sus puntuaciones empatan\n"
                   f"y reparte un {coma(100 * A[GRANDE, 0], 0)} % a cada palabra.",
                   voz=NARRACION["grande"])
        self.play(Create(fila_g))
        self.limpiar(grid, txts, lf, lc, na, fila_era, suma1, fila_g)

    def paso_salida(self):
        self.paso(4)
        mv = mat(V, scale=0.75, h_buff=1.4).move_to(LEFT * 4.6 + DOWN * 0.2)
        lf = filas_lab(mv, TOKENS)
        lc = cols_lab(mv, RASGOS[:2], color=CLARO)
        nv = nombre("V", VGroup(mv, lc), buff=0.2)
        self.decir("La salida de «era» es una media de los V de todas las palabras,\n"
                   "ponderada con su fila de A: quien más peso tiene, más aporta.",
                   voz=NARRACION["media"])
        self.play(FadeIn(mv), FadeIn(lf), FadeIn(lc), FadeIn(nv))

        a = A[ERA]
        terminos = [rf"{num(a[j], 3)}\,{vec(V[j])}" for j in range(4)]
        lin1 = MathTex(r"\text{salida}_{\text{era}}=" + "+".join(terminos[:2]),
                       font_size=32, color=TINTA)
        lin2 = MathTex("+" + "+".join(terminos[2:]), font_size=32, color=TINTA)
        lin3 = MathTex("=" + vec(OUT[ERA], 3), font_size=38, color=OK)
        bloque = VGroup(lin1, lin2, lin3).arrange(DOWN, buff=0.3, aligned_edge=LEFT)
        lin2.shift(RIGHT * 1.6)
        lin3.shift(RIGHT * 1.6)
        bloque.move_to(RIGHT * 1.7 + DOWN * 0.1)
        self.play(Write(lin1))
        self.play(Write(lin2))
        self.decir(f"«era» tenía V = {self._v(V[ERA])}: no aportaba nada sobre objeto ni tamaño.\n"
                   f"Ahora vale {self._v(OUT[ERA], 2)}: ha recogido «objeto grande» de «trofeo».",
                   voz=NARRACION["salida"])
        self.play(Write(lin3))
        self.limpiar(mv, lf, lc, nv, bloque)

    def resultado_final(self, progreso):
        self.play(*[c.animate.set_color(OK) for c in self.chips],
                  self.subrayado.animate.set_color(OK).set_width(0.01), run_time=0.6)
        mo = mat(OUT, 3, h_buff=1.5).shift(DOWN * 0.3)
        lf = filas_lab(mo, TOKENS)
        lc = cols_lab(mo, RASGOS[:2], color=CLARO)
        no = MathTex(r"\text{salida}=AV", font_size=34, color=TINTA).next_to(lc, UP, buff=0.3)
        self.decir("Cada palabra sale mezclada con las demás según A, y eso pasa\n"
                   "a la siguiente capa. Un modelo real lo hace con muchas cabezas y capas.",
                   voz=NARRACION["cierre"])
        self.play(FadeIn(mo), FadeIn(lf), FadeIn(lc), FadeIn(no))
        self.play(Create(marco_fila(mo, ERA, color=OK)))

    @staticmethod
    def _v(v, dec=0):
        return "[" + ", ".join(coma(x, dec) for x in v) + "]"
