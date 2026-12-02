"""
Serie «funciones de pérdida», vídeo 2: pérdida contrastiva (InfoNCE), la
temperatura τ y el tamaño del lote. Para bloque1/01c-embeddings.qmd.

Mismo modelo y FAQ que 01c/01e. Un lote de 6 pares (pregunta, respuesta) en el
que el modelo confunde E-4012 con E-4021:

  Lote          matriz de similitudes: la diagonal son los pares correctos
  Softmax       cada fila es una entropía cruzada sobre las respuestas del lote
  Temperatura   τ = 1, 0.2, 0.05, 0.01: probabilidades, pérdida y a qué
                negativo va el empujón
  Lote          más pares, más negativos: pérdida media frente a log N

Datos: scripts/build_perdida_contrastiva_anim_data.py -> datos_perdida_contrastiva.json.

Render (desde la raíz del proyecto):
    .venv/bin/manim -qm animaciones/perdida_contrastiva.py PerdidaContrastiva
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ejemplo import EscenaConProgreso  # noqa: E402
from comun import *  # noqa: E402,F401,F403

D = json.loads((Path(__file__).resolve().parent / "datos_perdida_contrastiva.json").read_text(encoding="utf-8"))
S = D["S"]
N = len(S)
F = D["foco"]
T = {t["tau"]: t for t in D["taus"]}
PREG = ["¿bloquear tarjeta perdida?", "¿coste SEPA?", "¿qué es el IBAN?",
        "¿qué es el error E-4012?", "rechazo por falta de fondos", "¿revisión de la hipoteca?"]
RESP = D["respuestas"]
DURO = 4                         # columna del negativo difícil (E-4021)
CELDA = 0.72


def color_sim(v):
    return interpolate_color(ManimColor(FONDO), ManimColor(PROC), max(0.0, min(1.0, v / 0.75)))


def tau_txt(t):
    return f"{t:g}"


class PerdidaContrastiva(EscenaConProgreso):
    PASOS = [r"\text{Lote}", r"\text{Softmax}", r"\text{Temperatura}", r"\text{Tamaño del lote}"]

    def construct(self):
        self.portada("Pérdida contrastiva",
                     "¿Cómo aprende un modelo de embeddings, y qué hace τ?",
                     "Funciones de pérdida · 2 de 3",
                     voz="Funciones de pérdida, segunda parte: la pérdida contrastiva, la que entrena "
                         "los modelos de embeddings. ¿Qué compara exactamente, y qué hace esa "
                         "temperatura, tau, que aparece en la fórmula?")
        self.contenido()
        self.cierre("La contrastiva es una entropía cruzada entre las respuestas del lote.\n"
                    "τ decide cuánto pesan los negativos difíciles; el lote, cuántos hay.",
                    sigue="vídeo 3 · preferencias: Bradley-Terry, DPO y β (03c-previo)",
                    voz="La pérdida contrastiva es una entropía cruzada en la que las clases son las "
                        "respuestas del lote. La temperatura decide cuánto pesan los negativos "
                        "difíciles, y el tamaño del lote, cuántos negativos hay.")

    def contenido(self):
        self.barra = self.crear_progreso()
        self.play(FadeIn(self.barra))
        self.paso(0)
        self.lote()
        self.paso(1)
        self.softmax()
        self.paso(2)
        self.temperatura()
        self.paso(3)
        self.tamano()

    # ---- 1. Lote ------------------------------------------------------------
    def matriz(self, x0=0.9, y0=1.3):
        celdas, nums = VGroup(), VGroup()
        for i in range(N):
            for j in range(N):
                c = Square(CELDA, fill_color=color_sim(S[i][j]), fill_opacity=1, stroke_color=FONDO,
                           stroke_width=2).move_to([x0 + j * CELDA, y0 - i * CELDA, 0])
                n = texto(f"{S[i][j]:.2f}", size=16, color="#ffffff" if S[i][j] > 0.45 else TINTA).move_to(c)
                celdas.add(c)
                nums.add(n)
        filas = VGroup(*[texto(PREG[i], size=17, color=TINTA)
                         .move_to([x0 - CELDA / 2 - 0.15, y0 - i * CELDA, 0], aligned_edge=RIGHT) for i in range(N)])
        cols = VGroup(*[texto(RESP[j], size=15, color=TINTA).rotate(PI / 5)
                        .move_to([x0 + j * CELDA, y0 + CELDA / 2 + 0.05, 0], aligned_edge=DL) for j in range(N)])
        return celdas, nums, filas, cols

    def celda(self, celdas, i, j):
        return celdas[i * N + j]

    def lote(self):
        celdas, nums, filas, cols = self.matriz()
        self.decir("Un modelo de embeddings se entrena con pares (pregunta, respuesta).\n"
                   "Un lote de 6 pares del FAQ de 01c y 01e, con el modelo real.",
                   voz="Un modelo de embeddings se entrena con pares: una pregunta y la respuesta que "
                       "la contesta. Aquí tienes un lote de seis pares del buscador del banco de 01c y "
                       "01e, con las similitudes coseno reales del modelo que usamos en el curso.")
        self.play(FadeIn(filas), FadeIn(cols))
        self.play(LaggedStart(*[FadeIn(VGroup(c, n)) for c, n in zip(celdas, nums)], lag_ratio=0.02),
                  run_time=1.5)
        self.esperar_voz()
        diag = VGroup(*[SurroundingRectangle(self.celda(celdas, i, i), color=OK, buff=0, stroke_width=4)
                        for i in range(N)])
        self.decir("La diagonal son los pares correctos (positivos). Todo lo demás son\n"
                   "negativos gratis: las respuestas de las otras preguntas del lote.",
                   voz="La diagonal son los pares correctos, los positivos. Y todo lo que queda fuera "
                       "de la diagonal son negativos gratis: las respuestas de las otras preguntas del "
                       "lote, que casi seguro no contestan a esta.")
        self.play(Create(diag))
        self.esperar_voz()
        malo = SurroundingRectangle(self.celda(celdas, F, DURO), color=RIESGO, buff=0, stroke_width=5)
        self.decir(f"Fíjate en «error E-4012»: el modelo da {S[F][DURO]:.2f} a la respuesta de E-4021\n"
                   f"y solo {S[F][F]:.2f} a la suya. Es un negativo difícil.",
                   voz="Pero fíjate en la fila del error E-4012. El modelo da cero coma sesenta y ocho a la "
                       "respuesta del E-4021, y solo cero coma cincuenta y nueve a la suya. Es lo que se "
                       "llama un negativo difícil: casi igual en la forma, distinto en el fondo.")
        self.play(Create(malo), Indicate(filas[F], color=RIESGO))
        self.esperar_voz()
        self.mat = VGroup(celdas, nums, filas, cols, diag, malo)
        self.play(self.mat.animate.scale(0.6).move_to([-3.9, 1.2, 0]), run_time=1.0)

    # ---- 2. Softmax por fila ---------------------------------------------------
    def barras_fila(self, tau, x0=1.6, y0=1.7, ancho=3.4):
        t = T[tau]
        filas = VGroup()
        for j in range(N):
            y = y0 - 0.45 * j
            col = OK if j == F else (RIESGO if j == DURO else PROC)
            lab = texto(RESP[j], size=17, color=col if j in (F, DURO) else TINTA).move_to([x0, y, 0], aligned_edge=RIGHT)
            b = Rectangle(width=max(t["p"][j] * ancho, 0.02), height=0.3, fill_color=col, fill_opacity=0.9,
                          stroke_width=0).move_to([x0 + 0.15, y, 0], aligned_edge=LEFT)
            n = texto(f"{100 * t['p'][j]:.1f} %", size=16, color=col).next_to(b, RIGHT, buff=0.1)
            filas.add(VGroup(lab, b, n))
        return filas

    def softmax(self):
        f = MathTex(r"\mathcal{L}_i = -\log \frac{e^{s_{ii}/\tau}}{\sum_j e^{s_{ij}/\tau}}",
                    font_size=38, color=TINTA).move_to([3.0, 2.3, 0])
        self.decir("Para cada pregunta, la pérdida aplica un softmax a su fila de similitudes\n"
                   "y mira la probabilidad de la respuesta correcta.",
                   voz="Para cada pregunta, la pérdida toma su fila de similitudes, la divide por la "
                       "temperatura tau, aplica un softmax, y mira qué probabilidad le queda a la "
                       "respuesta correcta.")
        self.play(Write(f))
        self.esperar_voz()
        barras = self.barras_fila(0.05, x0=2.4, y0=1.3)
        t = T[0.05]
        perd = MathTex(r"\tau = 0.05:\quad \mathcal{L}_{\text{E-4012}} = -\log %.3f = %.2f" % (t["p"][F], t["perdida_fila"]),
                       font_size=32, color=TINTA).move_to([2.6, -1.85, 0])
        self.decir("Es la entropía cruzada del vídeo 1, pero las «clases» son las 6 respuestas\n"
                   "del lote. Con τ = 0.05, la de E-4012 se queda con un 13 %.",
                   voz="Es exactamente la entropía cruzada del vídeo anterior, solo que ahora las "
                       "clases no son tokens: son las seis respuestas del lote. Con tau igual a cero coma "
                       "cero cinco, el valor por defecto en sentence-transformers, la respuesta correcta "
                       "de E-4012 se queda con un trece por ciento. El ochenta y siete se lo lleva E-4021.")
        self.play(LaggedStart(*[AnimationGroup(FadeIn(b[0]), GrowFromEdge(b[1], LEFT), FadeIn(b[2]))
                                for b in barras], lag_ratio=0.12), run_time=1.5)
        self.play(FadeIn(perd))
        self.esperar_voz()
        self.f, self.barras, self.perd = f, barras, perd

    # ---- 3. Temperatura -----------------------------------------------------------
    def temperatura(self):
        self.play(FadeOut(self.perd))
        voces = {
            1.0: ("τ = 1: todo se parece. Las probabilidades quedan casi planas y la\n"
                  "pérdida del lote es alta (1.44) aunque casi todas las filas estén bien.",
                  "Con tau igual a uno, las similitudes, que van de cero a cero coma siete, apenas se "
                  "distinguen tras el softmax. Las probabilidades quedan casi planas, y la pérdida del "
                  "lote es alta, uno coma cuarenta y cuatro, aunque cinco de las seis filas ya estén bien "
                  "ordenadas."),
            0.2: ("τ = 0.2: dividir por un número pequeño estira las diferencias.\n"
                  "La pérdida del lote baja a 0.62.",
                  "Con tau igual a cero coma dos, dividir por un número pequeño estira las diferencias: "
                  "lo parecido se dispara y lo distinto se hunde. La pérdida del lote baja a cero coma "
                  "sesenta y dos."),
            0.05: ("τ = 0.05: las filas bien ordenadas casi no cuestan; la de E-4012,\n"
                   "que está mal, cuesta 2.02. La pérdida del lote es mínima: 0.42.",
                   "Con cero coma cero cinco, las filas bien ordenadas ya casi no cuestan nada. La de "
                   "E-4012, que está mal ordenada, cuesta dos coma cero dos. Y la pérdida del lote toca "
                   "su mínimo, cero coma cuarenta y dos."),
            0.01: ("τ = 0.01: demasiado. La fila de E-4012 cuesta 9.4 y domina el lote,\n"
                   "que vuelve a subir (1.57). Un solo error lo decide todo.",
                   "Y con cero coma cero uno nos pasamos. La fila de E-4012 cuesta nueve coma cuatro, y "
                   "ese único error domina el lote entero, cuya pérdida vuelve a subir a uno coma "
                   "cincuenta y siete. Con tau muy pequeña, el entrenamiento se vuelve inestable."),
        }
        x_r, y_r = -3.9, -1.0
        cab = VGroup(texto("τ", size=20, color=SUAVE), texto("L(E-4012)", size=18, color=SUAVE),
                     texto("L(lote)", size=18, color=SUAVE))
        for k, c in enumerate(cab):
            c.move_to([x_r - 1.6 + 1.5 * k, y_r, 0])
        tabla = VGroup()
        tau_lab = MathTex(r"\tau = 0.05", font_size=36, color=FOCO).move_to([4.4, -1.6, 0])
        self.play(FadeIn(cab), FadeIn(tau_lab))
        for k, tau in enumerate(D["taus"]):
            tv = tau["tau"]
            nuevas = self.barras_fila(tv, x0=2.4, y0=1.3)
            nuevo_lab = MathTex(r"\tau = %s" % tau_txt(tv), font_size=34, color=FOCO).move_to(tau_lab)
            fila = VGroup(*[texto(t, size=19, color=c).move_to([x_r - 1.6 + 1.5 * i, y_r - 0.36 * (k + 1), 0])
                            for i, (t, c) in enumerate([(tau_txt(tv), TINTA),
                                                        (f"{tau['perdida_fila']:.2f}", RIESGO),
                                                        (f"{tau['perdida_lote']:.2f}", FOCO)])])
            pie, voz = voces[tv]
            self.decir(pie, voz=voz)
            self.play(Transform(self.barras, nuevas), Transform(tau_lab, nuevo_lab), FadeIn(fila), run_time=1.2)
            tabla.add(fila)
            self.esperar_voz()
        self.limpiar(self.barras, tabla, cab, tau_lab)

        # Reparto del empujón entre negativos
        self.play(FadeOut(self.f))
        tit = texto("¿a qué negativo va el empujón? (∂L/∂s ∝ p/τ)", size=20, color=SUAVE).move_to([2.6, 2.2, 0])
        negs = [j for j in range(N) if j != F]
        grupos = {}
        for tv, x in [(1.0, 0.9), (0.05, 4.1)]:
            t = T[tv]
            g = VGroup(MathTex(r"\tau = %s" % tau_txt(tv), font_size=30, color=FOCO).move_to([x + 0.6, 1.2, 0]))
            for k, j in enumerate(negs):
                v = t["reparto"][str(j)]
                y = 0.65 - 0.45 * k
                col = RIESGO if j == DURO else PROC
                lab = texto(RESP[j], size=15, color=col if j == DURO else TINTA).move_to([x, y, 0], aligned_edge=RIGHT)
                b = Rectangle(width=max(v * 1.9, 0.02), height=0.28, fill_color=col, fill_opacity=0.9,
                              stroke_width=0).move_to([x + 0.1, y, 0], aligned_edge=LEFT)
                n = texto(f"{100 * v:.0f} %", size=15, color=col).next_to(b, RIGHT, buff=0.08)
                g.add(VGroup(lab, b, n))
            grupos[tv] = g
        self.decir("Lo más importante de τ: cómo reparte el empujón entre los negativos.\n"
                   "Con τ = 1, los cinco negativos se alejan casi por igual.",
                   voz="Pero lo más importante de tau no es el valor de la pérdida, sino cómo reparte el "
                       "gradiente. Con tau igual a uno, el entrenamiento aleja a los cinco negativos casi "
                       "por igual, incluidos los que ya estaban lejísimos.")
        self.play(FadeIn(tit), FadeIn(grupos[1.0]))
        self.esperar_voz()
        self.decir("Con τ = 0.05, el 100 % del empujón va a E-4021: el entrenamiento se\n"
                   "concentra en el negativo difícil, que es justo el que importa.",
                   voz="Con tau igual a cero coma cero cinco, el cien por cien del empujón va a E-4021. El "
                       "entrenamiento se concentra en el negativo difícil, que es justo el error que hay "
                       "que corregir. Por eso se usan temperaturas pequeñas: cero coma cero cinco en "
                       "sentence-transformers; CLIP incluso la aprende.")
        self.play(FadeIn(grupos[0.05]))
        self.esperar_voz()
        self.limpiar(tit, grupos[1.0], grupos[0.05], self.mat)

    # ---- 4. Tamaño del lote ---------------------------------------------------------
    def tamano(self):
        L = D["lote"]
        nmax = L[-1]["N"]
        ax = Axes(x_range=[2, nmax, 1], y_range=[0, 2.5, 0.5], x_length=7.2, y_length=3.7,
                  axis_config={"color": TINTA, "stroke_width": 1.5}, tips=False).move_to([-1.2, 0.15, 0])
        xl = VGroup(*[texto(str(v), size=17, color=SUAVE).next_to(ax.c2p(v, 0), DOWN, buff=0.12)
                      for v in range(2, nmax + 1)])
        yl = VGroup(*[texto(f"{v:g}", size=17, color=SUAVE).next_to(ax.c2p(2, v), LEFT, buff=0.12)
                      for v in (0, 0.5, 1, 1.5, 2, 2.5)])
        xt = texto("pares en el lote (N)", size=18, color=SUAVE).next_to(ax, DOWN, buff=0.4)
        yt = texto("pérdida media (τ = 0.05)", size=18, color=SUAVE).next_to(ax, UP, buff=0.1).align_to(ax, LEFT)
        azar = VMobject(color=SUAVE, stroke_width=3).set_points_smoothly(
            [ax.c2p(l["N"], l["logN"]) for l in L])
        real = VMobject(color=PROC, stroke_width=4).set_points_as_corners([ax.c2p(l["N"], l["media"]) for l in L])
        dots = VGroup(*[Dot(ax.c2p(l["N"], l["media"]), radius=0.06, color=PROC) for l in L])
        ley = VGroup(
            VGroup(Line(ORIGIN, RIGHT * 0.4, color=SUAVE, stroke_width=4),
                   texto("sin distinguir: log N", size=18, color=SUAVE)).arrange(RIGHT, buff=0.15),
            VGroup(Line(ORIGIN, RIGHT * 0.4, color=PROC, stroke_width=4),
                   texto("MiniLM real", size=18, color=PROC)).arrange(RIGHT, buff=0.15),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.15).move_to([2.8, 1.6, 0], aligned_edge=LEFT)
        self.decir("Último hiperparámetro: el tamaño del lote. Un modelo que no distingue nada\n"
                   "reparte por igual y su pérdida es log N: crece con el lote.",
                   voz="El último hiperparámetro es el tamaño del lote, porque decide cuántos negativos "
                       "hay. Un modelo que no distinguiera nada repartiría la probabilidad por igual entre "
                       "las N respuestas, y su pérdida sería logaritmo de N, que crece con el lote.")
        self.play(Create(ax), FadeIn(xl), FadeIn(yl), FadeIn(xt), FadeIn(yt), FadeIn(ley[0]), Create(azar))
        self.esperar_voz()
        self.decir(f"El modelo real, con 9 pares del FAQ, sube de {L[0]['media']:.2f} (N = 2) a {L[-1]['media']:.2f} (N = 9):\n"
                   "cada negativo extra es otra respuesta con la que no confundirse.",
                   voz="El modelo real, promediando todos los lotes posibles con nueve pares del FAQ, también "
                       "sube: de cero coma cero cuatro con dos pares a cero coma tres con nueve. Cada negativo "
                       "extra es una respuesta más con la que no hay que confundirse.")
        self.play(FadeIn(ley[1]), Create(real), FadeIn(dots), run_time=2.0)
        self.esperar_voz()
        self.narrar("Más lote: más negativos difíciles y más señal por paso (CLIP o E5 usan miles).\n"
                    "Y la pérdida solo es comparable entre lotes del mismo tamaño.",
                    voz="Un lote más grande hace la tarea más difícil y trae más negativos difíciles, así "
                        "que cada paso enseña más. Por eso modelos como CLIP o E5 se entrenan con lotes de "
                        "miles de pares. Y una consecuencia práctica: la pérdida contrastiva solo se puede "
                        "comparar entre entrenamientos con el mismo tamaño de lote.")
        self.limpiar(ax, xl, yl, xt, yt, azar, real, dots, ley)
