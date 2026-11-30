"""
Serie «funciones de pérdida», vídeo 3: preferencias. Bradley-Terry, DPO y β.
Para bloque3/03c-previo-cabezas.qmd.

  Bradley-Terry   −log σ(Δr): la entropía cruzada con dos «clases»
  DPO             la recompensa pasa a ser β·log(π/π_ref): −log σ(β·m)
  β               cuánto margen hace falta; tres entrenamientos reales
  Deriva          cuánto se aleja el modelo de la referencia fuera del par

Reales (scripts/build_perdida_dpo_anim_data.py -> datos_perdida_dpo.json):
Qwen3-0.6B, el prompt de 03c y el par NEGATIVO / POSITIVO, LoRA r = 8,
lr = 1e-4, β = 0.02, 0.1 y 0.5. Las curvas −log σ son cálculo exacto.

Render (desde la raíz del proyecto):
    .venv/bin/manim -qm animaciones/perdida_dpo.py PerdidaDPO
"""

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ejemplo import EscenaConProgreso  # noqa: E402
from comun import *  # noqa: E402,F401,F403

D = json.loads((Path(__file__).resolve().parent / "datos_perdida_dpo.json").read_text(encoding="utf-8"))
C = {c["beta"]: c["hist"] for c in D["corridas"]}
COL = {0.02: RIESGO, 0.1: FOCO, 0.5: OK}
BETAS = [0.02, 0.1, 0.5]


def nlsig(x):
    return math.log1p(math.exp(-x)) if x > -30 else -x


def ejes(xr, yr, xl, yl, pos, w=7.2, h=3.6):
    ax = Axes(x_range=xr, y_range=yr, x_length=w, y_length=h,
              axis_config={"color": TINTA, "stroke_width": 1.5}, tips=False).move_to(pos)
    xs = VGroup(*[texto(f"{v:g}", size=17, color=SUAVE).next_to(ax.c2p(v, yr[0]), DOWN, buff=0.12)
                  for v in xl])
    ys = VGroup(*[texto(f"{v:g}", size=17, color=SUAVE).next_to(ax.c2p(xr[0], v), LEFT, buff=0.12)
                  for v in yl])
    return ax, xs, ys


def leyenda(items, pos):
    g = VGroup(*[VGroup(Line(ORIGIN, RIGHT * 0.4, color=c, stroke_width=5), texto(t, size=19, color=c))
                 .arrange(RIGHT, buff=0.15) for t, c in items]).arrange(DOWN, aligned_edge=LEFT, buff=0.15)
    return g.move_to(pos, aligned_edge=LEFT)


class PerdidaDPO(EscenaConProgreso):
    PASOS = [r"\text{Bradley-Terry}", r"\text{DPO}", r"\beta", r"\text{Deriva}"]

    def construct(self):
        self.portada("Pérdidas de preferencia",
                     "¿Qué aprende DPO, y para qué sirve β?",
                     "Funciones de pérdida · 3 de 3",
                     voz="Funciones de pérdida, tercera parte: las pérdidas de preferencia. Qué optimiza "
                         "DPO cuando le das una respuesta preferida y otra rechazada, y para qué sirve beta.")
        self.contenido()
        self.cierre("Bradley-Terry y DPO son −log σ del margen: otra entropía cruzada.\n"
                    "β decide cuánto margen basta y, con ello, cuánto se aleja el modelo.",
                    sigue="03c — Fine-tuning eficiente (LoRA)",
                    voz="Bradley-Terry y DPO son menos logaritmo de la sigmoide del margen: otra entropía "
                        "cruzada, ahora con dos opciones. Beta decide cuánto margen basta y, con ello, "
                        "cuánto se aleja el modelo de la referencia.")

    def contenido(self):
        self.barra = self.crear_progreso()
        self.play(FadeIn(self.barra))
        self.paso(0)
        self.bradley_terry()
        self.paso(1)
        self.dpo()
        self.paso(2)
        self.beta_margen()
        self.paso(3)
        self.deriva()

    # ---- 1. Bradley-Terry -------------------------------------------------------
    def bradley_terry(self):
        par = VGroup(texto(f"y+  «{D['elegida']}»", size=22, color=OK),
                     texto(f"y−  «{D['rechazada']}»", size=22, color=RIESGO)).arrange(DOWN, aligned_edge=LEFT, buff=0.15)
        par.move_to([-3.2, 2.2, 0])
        f = MathTex(r"P(y^+ \succ y^-) = \sigma(r^+ - r^-)", font_size=36, color=TINTA).move_to([3.0, 2.3, 0])
        self.decir("Las preferencias llegan en pares: una respuesta mejor que otra.\n"
                   "Bradley-Terry: la probabilidad de preferir y+ es σ de la diferencia de puntuaciones.",
                   voz="Con preferencias, los datos llegan en pares: para una misma reseña, una respuesta "
                       "es mejor que otra. El modelo de Bradley-Terry dice que la probabilidad de preferir "
                       "la buena es la sigmoide de la diferencia entre sus puntuaciones.")
        self.play(FadeIn(par), Write(f))
        self.esperar_voz()

        ax, xs, ys = ejes([-4, 4, 1], [0, 4.5, 1], range(-4, 5, 2), range(0, 5), [-0.8, -0.4, 0], h=3.1)
        xt = MathTex(r"\Delta r = r^+ - r^-", font_size=28, color=SUAVE).next_to(ax, DOWN, buff=0.4)
        yt = texto("pérdida", size=18, color=SUAVE).next_to(ax, UP, buff=0.05).align_to(ax, LEFT)
        g = ax.plot(nlsig, x_range=[-4, 4, 0.02], color=FOCO, stroke_width=4)
        fl = MathTex(r"\mathcal{L} = -\log\sigma(\Delta r)", font_size=34, color=FOCO).move_to([4.6, 0.9, 0])
        self.decir("La pérdida es −log de esa probabilidad: otra vez la entropía cruzada,\n"
                   "ahora con solo dos opciones.",
                   voz="Y la pérdida es, otra vez, menos el logaritmo de la probabilidad de lo correcto. "
                       "Es la misma entropía cruzada de los vídeos anteriores, pero ahora solo hay dos "
                       "opciones: la preferida o la rechazada.")
        self.play(Create(ax), FadeIn(xs), FadeIn(ys), FadeIn(xt), FadeIn(yt), FadeIn(fl))
        self.play(Create(g), run_time=1.5)
        self.esperar_voz()
        puntos = VGroup()
        for d in (0, 2, -2):
            b = next(x for x in D["bt"] if x["dr"] == d)
            dot = Dot(ax.c2p(d, b["perdida"]), radius=0.08, color=PROC)
            t = texto(f"Δr = {d}: {b['perdida']:.2f}", size=18, color=PROC).next_to(dot, UR if d <= 0 else UP, buff=0.1)
            puntos.add(VGroup(dot, t))
        self.decir("Empate (Δr = 0): ln 2 = 0.69. Si la buena puntúa 2 más: 0.13.\n"
                   "Si puntúa 2 menos: 2.13. Ordenar al revés cuesta mucho más.",
                   voz="Si las dos puntúan igual, la pérdida es logaritmo de dos, cero coma sesenta y nueve. "
                       "Si la buena puntúa dos más, baja a cero coma trece. Y si puntúa dos menos, sube a dos "
                       "coma trece. Como siempre, equivocarse cuesta mucho más de lo que se gana acertando.")
        self.play(LaggedStart(*[FadeIn(p) for p in puntos], lag_ratio=0.5), run_time=1.6)
        self.esperar_voz()
        self.narrar("Así se entrena el reward model de PPO: su reward head da r+ y r−,\n"
                    "y esta pérdida le enseña a ordenarlas como las personas.",
                    voz="Así se entrena el reward model de la ruta PPO: su cabeza de recompensa puntúa las dos "
                        "respuestas, y esta pérdida le enseña a ordenarlas como lo harían las personas.")
        self.limpiar(par, f, ax, xs, ys, xt, yt, g, fl, puntos)

    # ---- 2. DPO -----------------------------------------------------------------
    def dpo(self):
        f1 = MathTex(r"r(y) \;\longrightarrow\; \beta \log\frac{\pi(y)}{\pi_{\text{ref}}(y)}",
                     font_size=38, color=TINTA).move_to([0, 2.25, 0])
        self.decir("DPO se salta el reward model: usa como «puntuación» cuánto ha subido\n"
                   "la probabilidad de la respuesta respecto a la referencia, por β.",
                   voz="DPO se salta el reward model. Como puntuación de una respuesta usa cuánto ha subido "
                       "su probabilidad respecto a la referencia congelada, medido en logaritmos y "
                       "multiplicado por beta.")
        self.play(Write(f1))
        self.esperar_voz()
        f2 = MathTex(r"\mathcal{L}_{\text{DPO}} = -\log\sigma(\beta\, m),\qquad "
                     r"m = \Delta^+ - \Delta^-,\quad \Delta = \log\pi(y) - \log\pi_{\text{ref}}(y)",
                     font_size=32, color=TINTA).next_to(f1, DOWN, buff=0.35)
        self.decir("Sustituido en Bradley-Terry: −log σ(β·m), con m el margen que la política\n"
                   "ha ganado a favor de la preferida.",
                   voz="Si lo sustituyes en Bradley-Terry, sale la pérdida de DPO: menos logaritmo de la "
                       "sigmoide de beta por m, donde m es el margen que la política ha ganado a favor de la "
                       "preferida, respecto a la referencia.")
        self.play(Write(f2))
        self.esperar_voz()

        ax, xs, ys = ejes([0, 60, 10], [0, 0.75, 0.25], range(0, 61, 10), (0, 0.25, 0.5, 0.75),
                          [-1.0, -0.85, 0], w=7.0, h=2.3)
        xt = texto("margen m (nats)", size=17, color=SUAVE).next_to(ax, DOWN, buff=0.35)
        curvas = VGroup(*[ax.plot(lambda m, b=b: nlsig(b * m), x_range=[0, 60, 0.2], color=COL[b], stroke_width=4)
                          for b in BETAS])
        ley = leyenda([(f"β = {b:g}", COL[b]) for b in BETAS], [3.2, -0.9, 0])
        self.decir("β decide cuánto margen basta: con β = 0.5 la pérdida es casi 0 con m ≈ 10;\n"
                   "con β = 0.02 hacen falta más de 100 nats.",
                   voz="Y aquí aparece el papel de beta. Con beta igual a cero coma cinco, la pérdida es casi "
                       "cero en cuanto el margen llega a diez. Con beta igual a cero coma cero dos, haría falta "
                       "un margen de más de cien para dar el par por aprendido.")
        self.play(FadeOut(f1), f2.animate.move_to([0, 2.3, 0]))
        self.play(Create(ax), FadeIn(xs), FadeIn(ys), FadeIn(xt), FadeIn(ley))
        self.play(LaggedStart(*[Create(c) for c in curvas], lag_ratio=0.4), run_time=2.0)
        self.esperar_voz()
        self.limpiar(f2, ax, xs, ys, xt, curvas, ley)

    # ---- 3. β en un entrenamiento real ----------------------------------------------
    def curvas_reales(self, ax, clave):
        return {b: VMobject(color=COL[b], stroke_width=4).set_points_as_corners(
            [ax.c2p(h["paso"], h[clave]) for h in C[b]]) for b in BETAS}

    def beta_margen(self):
        n = len(C[0.1]) - 1
        ax, xs, ys = ejes([0, n, 5], [0, 60, 10], range(0, n + 1, 5), range(0, 61, 20), [-1.3, 0.1, 0])
        xt = texto(f"paso de DPO (LoRA, lr = {D['lr']:g})", size=18, color=SUAVE).next_to(ax, DOWN, buff=0.4)
        yt = texto("margen m (nats)", size=18, color=SUAVE).next_to(ax, UP, buff=0.1).align_to(ax, LEFT)
        ley = leyenda([(f"β = {b:g}", COL[b]) for b in BETAS], [3.6, 1.4, 0])
        cr = self.curvas_reales(ax, "margen")
        self.decir("Tres entrenamientos reales de DPO con Qwen3 sobre el par de 03c,\n"
                   "idénticos salvo β. Eje vertical: el margen ganado.",
                   voz="Ahora, tres entrenamientos reales de DPO con Qwen3 sobre el par de 03c, idénticos "
                       "salvo beta. En vertical, el margen que gana la preferida sobre la rechazada.")
        self.play(Create(ax), FadeIn(xs), FadeIn(ys), FadeIn(xt), FadeIn(yt), FadeIn(ley))
        self.play(*[Create(cr[b]) for b in BETAS], run_time=3.0)
        self.esperar_voz()
        fin = {b: C[b][-1]["margen"] for b in BETAS}
        self.decir(f"Al principio van igual (AdamW normaliza el paso). Pero con β = 0.5 la pérdida\n"
                   f"se satura, el gradiente se apaga y el margen se para en {fin[0.5]:.0f}.",
                   voz="Al principio las tres van igual, porque AdamW normaliza el tamaño del paso. Pero con "
                       "beta cero coma cinco la pérdida se satura enseguida, el gradiente se apaga, y el "
                       f"margen se queda en unos {fin[0.5]:.0f}.")
        self.play(Indicate(cr[0.5], color=OK))
        self.esperar_voz()
        self.narrar(f"Con β = 0.1 llega a {fin[0.1]:.0f}; con β = 0.02, a {fin[0.02]:.0f} y sigue subiendo:\n"
                    "la pérdida aún no está satisfecha y el modelo sigue empujando.",
                    voz=f"Con beta cero coma uno llega a {fin[0.1]:.0f}, y con cero coma cero dos, a "
                        f"{fin[0.02]:.0f} y sigue subiendo: la pérdida todavía no está satisfecha, así que el "
                        "modelo sigue empujando. ¿Y qué le cuesta ese empujón?")
        self.limpiar(ax, xs, ys, xt, yt, ley, *cr.values())

    # ---- 4. Deriva --------------------------------------------------------------------
    def deriva(self):
        n = len(C[0.1]) - 1
        lo = min(h["deriva"] for b in BETAS for h in C[b])
        hi = max(h["deriva"] for b in BETAS for h in C[b])
        ax, xs, ys = ejes([0, n, 5], [-2, 8, 2], range(0, n + 1, 5), range(-2, 9, 2), [-1.3, 0.1, 0])
        cero = DashedLine(ax.c2p(0, 0), ax.c2p(n, 0), color=SUAVE, stroke_width=2)
        xt = texto("paso de DPO", size=18, color=SUAVE).next_to(ax, DOWN, buff=0.4)
        yt = texto("deriva: cuánto baja la log-probabilidad de la respuesta correcta en reseñas no vistas", size=17,
                   color=SUAVE).next_to(ax, UP, buff=0.1).align_to(ax, LEFT)
        ley = leyenda([(f"β = {b:g}", COL[b]) for b in BETAS], [3.6, 1.4, 0])
        cr = self.curvas_reales(ax, "deriva")
        self.decir("Medimos lo que pasa fuera del par: 4 reseñas que DPO no ve, con su\n"
                   "respuesta correcta. ¿Cuánto baja su log-probabilidad?",
                   voz="Para verlo, medimos lo que pasa fuera del par: cuatro reseñas distintas que DPO nunca "
                       "ve, cada una con su respuesta correcta. La deriva es cuánto baja la log-probabilidad "
                       "de esas respuestas respecto al modelo de partida. Por debajo de cero, mejora; por "
                       "encima, empeora.")
        self.play(Create(ax), FadeIn(xs), FadeIn(ys), FadeIn(xt), FadeIn(yt), FadeIn(ley))
        self.play(*[Create(cr[b]) for b in BETAS], run_time=3.0)
        self.esperar_voz()
        d = {b: C[b][-1]["deriva"] for b in BETAS}
        self.decir("Al principio, las tres mejoran: aprender «Sentimiento: X.» ayuda también\n"
                   "en reseñas nuevas. Hasta aquí, DPO generaliza.",
                   voz="Al principio, las tres curvas bajan: aprender el formato Sentimiento, dos puntos, "
                       "etiqueta, también ayuda en reseñas nuevas. Hasta aquí, DPO generaliza bien.")
        self.esperar_voz()
        self.decir(f"Después, con β pequeña el modelo se aleja: la deriva sube a {d[0.1]:.1f} (β = 0.1)\n"
                   f"y {d[0.02]:.1f} (β = 0.02). Con β = 0.5 se queda en {d[0.5]:.1f}: no se ha roto nada.",
                   voz=f"Pero después, con beta pequeña, el modelo se aleja de la referencia para seguir "
                       f"ganando margen, y estropea lo demás: la deriva sube a cuatro coma siete con beta "
                       f"cero coma uno, y a siete coma siete con cero coma cero dos. Con beta cero coma cinco "
                       f"se queda por debajo de cero: no se ha roto nada.")
        self.play(Indicate(cr[0.02], color=RIESGO), Indicate(cr[0.5], color=OK))
        self.esperar_voz()
        self.narrar("β es la correa que ata la política a la referencia. El valor por defecto\n"
                    "en TRL es 0.1; con pocos datos o muchas épocas, conviene subirlo.",
                    voz="Beta es la correa que ata la política a la referencia. Cuanto más grande, más corta "
                        "la correa. El valor por defecto en la librería TRL es cero coma uno; con pocos datos o "
                        "muchas épocas, conviene subirlo y vigilar siempre un conjunto de control.")
        self.limpiar(ax, xs, ys, xt, yt, ley, *cr.values())
