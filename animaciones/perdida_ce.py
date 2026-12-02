"""
Serie «funciones de pérdida», vídeo 1: entropía cruzada, learning rate y
épocas. Para bloque3/03c-fine-tuning.qmd.

Con Qwen3-0.6B y los tres ejemplos de entrenamiento del ejemplo de Colab de
03c (pérdida solo sobre la respuesta, LoRA r = 8 en q_proj y v_proj):

  −log p      una posición real: tras «Sentimiento:», « NEG» tiene p = 0.042
  Gradiente   sobre los logits, p − y: sube el correcto y baja a los rivales
  LR          cuatro entrenamientos reales que solo cambian la tasa
  Épocas      entrenamiento frente a validación: el sobreajuste

Datos: scripts/build_perdida_ce_anim_data.py -> datos_perdida_ce.json.
El cuenco 1D del paso «LR» es ilustración.

Render (desde la raíz del proyecto):
    .venv/bin/manim -qm animaciones/perdida_ce.py PerdidaCE
"""

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ejemplo import EscenaConProgreso  # noqa: E402
from comun import *  # noqa: E402,F401,F403

D = json.loads((Path(__file__).resolve().parent / "datos_perdida_ce.json").read_text(encoding="utf-8"))
P = D["posicion"]
GRIS = "#c5ccd3"
COLOR_LR = {2e-5: SUAVE, 2e-4: OK, 2e-3: PROC, 2e-2: RIESGO}
NOMBRE_LR = {2e-5: "2e-5", 2e-4: "2e-4 (03c)", 2e-3: "2e-3", 2e-2: "2e-2"}


def vis(t):
    t = t.replace("\n", "↵")
    return f"«{t.strip()}»" if t.strip() else "«␣»"


def ficha(t, fondo, tinta="#ffffff", size=22):
    lab = texto(t, size=size, color=tinta)
    caja = RoundedRectangle(corner_radius=0.07, width=lab.width + 0.3, height=0.52,
                            fill_color=fondo, fill_opacity=1, stroke_width=0)
    lab.move_to(caja)
    return VGroup(caja, lab)


class PerdidaCE(EscenaConProgreso):
    PASOS = [r"\text{−log p}", r"\text{Gradiente}", r"\text{Learning rate}", r"\text{Épocas}"]

    def construct(self):
        self.portada("Entropía cruzada",
                     "¿Qué número baja cuando un modelo aprende?",
                     "Funciones de pérdida · 1 de 3",
                     voz="Funciones de pérdida, primera parte: la entropía cruzada. ¿Qué número "
                         "baja exactamente cuando un modelo de lenguaje aprende? ¿Y qué pintan el "
                         "learning rate y las épocas?")
        self.contenido()
        self.cierre("La entropía cruzada castiga la confianza equivocada.\n"
                    "El learning rate decide el tamaño del paso; las épocas, cuándo parar.",
                    sigue="vídeo 2 · la pérdida contrastiva y la temperatura (01c)",
                    voz="La entropía cruzada castiga la confianza equivocada. El learning rate "
                        "decide el tamaño de cada paso, y la validación te dice cuándo parar antes "
                        "de memorizar.")

    def contenido(self):
        self.barra = self.crear_progreso()
        self.play(FadeIn(self.barra))
        self.paso(0)
        self.menos_log_p()
        self.curva()
        self.paso(1)
        self.gradiente()
        self.paso(2)
        self.cuenco()
        self.lr_real()
        self.paso(3)
        self.epocas()

    # ---- 1. Una posición real -------------------------------------------------
    def barras_top(self, x_lab=-1.2, y0=1.6, escala=40, con_grad=False):
        filas = VGroup()
        for k, c in enumerate(P["top"]):
            y = y0 - 0.5 * k
            ok = c["tok"] == P["objetivo"]
            col = OK if ok else PROC
            lab = texto(vis(c["tok"]), size=22, color=OK if ok else TINTA).move_to([x_lab, y, 0], aligned_edge=RIGHT)
            b = Rectangle(width=max(c["p"] * escala, 0.03), height=0.34, fill_color=col, fill_opacity=0.9,
                          stroke_width=0).move_to([x_lab + 0.2, y, 0], aligned_edge=LEFT)
            n = texto(f"{100 * c['p']:.1f} %", size=19, color=col).next_to(b, RIGHT, buff=0.12)
            filas.add(VGroup(lab, b, n))
        return filas

    def menos_log_p(self):
        ctx = VGroup(texto("… ### Respuesta:↵", size=24, color=SUAVE),
                     texto(P["contexto"], size=24, color=TINTA),
                     ficha("?", FOCO)).arrange(RIGHT, buff=0.2).move_to([0, 2.45, 0])
        self.decir("Entrenar es bajar un número: la pérdida. Veámosla en una posición real\n"
                   "de un ejemplo de 03c: tras «Sentimiento:», toca « NEG».",
                   voz="Entrenar un modelo es hacer bajar un número, la pérdida. Veámosla en una "
                       "posición real de uno de los ejemplos de entrenamiento de 03c. Después de "
                       "Sentimiento, dos puntos, el token correcto es NEG, de negativo.")
        self.play(FadeIn(ctx))
        self.esperar_voz()
        filas = self.barras_top()
        self.decir(f"Qwen3-0.6B, sin ajustar, le da a « NEG» solo un {100 * P['p_objetivo']:.1f} %:\n"
                   f"queda en el puesto {P['rango']}, por detrás de « Neg», « A» o « P».",
                   voz="El modelo base, sin ajustar, reparte la probabilidad entre muchos tokens. Al "
                       "correcto, NEG, le da solo un cuatro coma dos por ciento: queda quinto, por "
                       "detrás de Neg con minúsculas, de A o de P.")
        self.play(LaggedStart(*[AnimationGroup(FadeIn(f[0]), GrowFromEdge(f[1], LEFT), FadeIn(f[2]))
                                for f in filas], lag_ratio=0.15), run_time=1.6)
        self.esperar_voz()
        ok = [f for f, c in zip(filas, P["top"]) if c["tok"] == P["objetivo"]][0]
        f = MathTex(r"\mathcal{L} = -\log p(\text{correcto}) = -\log %.3f = %.2f" % (P["p_objetivo"], P["perdida"]),
                    font_size=36, color=TINTA).move_to([0, -1.55, 0])
        self.decir("La entropía cruzada solo mira la probabilidad del token correcto\n"
                   f"y le aplica −log: −log 0.042 = {P['perdida']:.2f}.",
                   voz="La entropía cruzada solo mira la probabilidad que el modelo dio al token "
                       "correcto, y le aplica menos logaritmo. Menos logaritmo de cero coma cero "
                       "cuatro dos: tres coma diecisiete.")
        self.play(Indicate(ok, color=OK, scale_factor=1.05), Write(f))
        self.esperar_voz()
        self.limpiar(ctx, filas, f)

    def curva(self):
        ax = Axes(x_range=[0, 1, 0.25], y_range=[0, 6, 1], x_length=7.5, y_length=3.9,
                  axis_config={"color": TINTA, "stroke_width": 1.5}, tips=False).move_to([-0.6, 0.15, 0])
        xl = VGroup(*[texto(f"{v:g}", size=17, color=SUAVE).next_to(ax.c2p(v, 0), DOWN, buff=0.12)
                      for v in (0, 0.25, 0.5, 0.75, 1)])
        yl = VGroup(*[texto(str(v), size=17, color=SUAVE).next_to(ax.c2p(0, v), LEFT, buff=0.12)
                      for v in range(0, 7)])
        xt = texto("p(correcto)", size=19, color=SUAVE).next_to(ax, DOWN, buff=0.45)
        yt = texto("pérdida", size=19, color=SUAVE).next_to(ax, UP, buff=0.1).align_to(ax, LEFT)
        g = ax.plot(lambda p: -math.log(p), x_range=[math.exp(-6), 1, 0.002], color=FOCO, stroke_width=4)
        self.decir("Así es −log p: vale 0 si el modelo acierta con total seguridad\n"
                   "y se dispara cuando la probabilidad del correcto tiende a 0.",
                   voz="Así es la curva de menos logaritmo de p. Vale cero si el modelo da al "
                       "correcto el cien por cien, y se dispara hacia arriba cuando esa probabilidad "
                       "se acerca a cero.")
        self.play(Create(ax), FadeIn(xl), FadeIn(yl), FadeIn(xt), FadeIn(yt))
        self.play(Create(g), run_time=1.5)
        self.esperar_voz()

        p = ValueTracker(P["p_objetivo"])
        punto = always_redraw(lambda: Dot(ax.c2p(p.get_value(), -math.log(p.get_value())), radius=0.09, color=OK))
        etq = always_redraw(lambda: texto(f"p = {p.get_value():.2f}  →  {-math.log(p.get_value()):.2f}",
                                          size=20, color=OK).next_to(punto, UR, buff=0.12))
        self.decir("Nuestro token está aquí (p = 0.04, pérdida 3.17). Si subiera a 0.5,\n"
                   "la pérdida bajaría a 0.69; a 0.9, a solo 0.11.",
                   voz="Nuestro token está aquí, con una probabilidad de cero coma cero cuatro y una "
                       "pérdida de tres coma diecisiete. Si el modelo le diera la mitad, la pérdida "
                       "bajaría a cero coma sesenta y nueve. Y con un noventa por ciento, a solo cero "
                       "coma once.")
        self.play(FadeIn(punto), FadeIn(etq))
        self.play(p.animate.set_value(0.5), run_time=2.0)
        self.play(p.animate.set_value(0.9), run_time=1.5)
        self.esperar_voz()
        self.decir("La asimetría es la clave: equivocarse con confianza cuesta muchísimo;\n"
                   "pulir un acierto apenas rebaja. El modelo aprende de sus errores.",
                   voz="Fíjate en la asimetría. Equivocarse con confianza, dar casi cero al correcto, "
                       "cuesta muchísimo. En cambio, pulir un acierto que ya era probable apenas "
                       "rebaja nada. El entrenamiento se concentra en lo que el modelo hace peor.")
        self.play(p.animate.set_value(0.01), run_time=2.0)
        self.esperar_voz()
        ppl = math.exp(D["base_train"])
        self.narrar(f"La pérdida del ejemplo es la media de sus tokens: {D['base_train']:.2f} con el modelo base.\n"
                    f"e^{D['base_train']:.2f} ≈ {ppl:.0f}: como dudar entre {ppl:.0f} tokens en cada paso.",
                    voz=f"La pérdida de un ejemplo es la media de la de todos los tokens de la "
                        f"respuesta. Con el modelo base, en los tres ejemplos de 03c, sale tres coma "
                        f"dieciocho. Elevado e a esa cifra da unos {ppl:.0f}: es la perplejidad, como "
                        f"si el modelo dudara entre {ppl:.0f} tokens en cada paso.")
        self.limpiar(ax, xl, yl, xt, yt, g, punto, etq)

    # ---- 2. Gradiente ---------------------------------------------------------------
    def gradiente(self):
        f = MathTex(r"\frac{\partial \mathcal{L}}{\partial z_i} = p_i - y_i", font_size=42, color=TINTA)
        f.move_to([0, 2.3, 0])
        self.decir("¿Hacia dónde empuja esa pérdida? Su gradiente sobre cada logit es\n"
                   "p − y: lo que el modelo daba menos lo que debía dar.",
                   voz="¿Y hacia dónde empuja esa pérdida? Su derivada respecto a cada logit es muy "
                       "sencilla: p menos y. La probabilidad que el modelo daba, menos la que debía "
                       "dar, que es uno para el correcto y cero para todos los demás.")
        self.play(Write(f))
        self.esperar_voz()
        x_lab, y0 = -2.2, 1.2
        filas = VGroup()
        flechas = VGroup()
        for k, c in enumerate(P["top"]):
            y = y0 - 0.55 * k
            ok = c["tok"] == P["objetivo"]
            lab = texto(vis(c["tok"]), size=22, color=OK if ok else TINTA).move_to([x_lab, y, 0], aligned_edge=RIGHT)
            pv = texto(f"p = {c['p']:.3f}", size=19, color=SUAVE).move_to([x_lab + 0.3, y, 0], aligned_edge=LEFT)
            gv = texto(f"{c['grad']:+.3f}", size=21, color=OK if ok else RIESGO).move_to([x_lab + 2.6, y, 0], aligned_edge=LEFT)
            largo = -c["grad"] * 2.6
            a = Arrow([x_lab + 4.0, y, 0], [x_lab + 4.0 + max(abs(largo), 0.2) * np.sign(largo), y, 0], buff=0,
                      color=OK if ok else RIESGO, stroke_width=5, max_tip_length_to_length_ratio=0.3)
            filas.add(VGroup(lab, pv, gv))
            flechas.add(a)
        cab = VGroup(texto("p − y", size=19, color=SUAVE).move_to([x_lab + 2.9, y0 + 0.55, 0]),
                     texto("el logit se mueve", size=19, color=SUAVE).move_to([x_lab + 4.9, y0 + 0.55, 0]))
        self.decir("« NEG» recibe −0.958: el paso de descenso sube su logit con fuerza.\n"
                   "Cada rival recibe +p: baja más el que más probabilidad se llevaba.",
                   voz="El token correcto recibe menos cero coma nueve cinco ocho, y como el descenso "
                       "va en contra del gradiente, su logit sube con fuerza. Cada rival recibe más su "
                       "propia probabilidad, así que baja, y baja más el que más se llevaba: Neg con "
                       "minúsculas.")
        self.play(FadeIn(cab), LaggedStart(*[FadeIn(r) for r in filas], lag_ratio=0.1))
        self.play(LaggedStart(*[GrowArrow(a) for a in flechas], lag_ratio=0.1))
        self.esperar_voz()
        self.narrar("Cuando el correcto ya tiene p ≈ 1, p − y ≈ 0 y el empujón desaparece:\n"
                    "por eso la pérdida se aplana y los aciertos dejan de enseñar.",
                    voz="Y cuando el correcto ya tiene una probabilidad cercana a uno, p menos y vale "
                        "casi cero y el empujón desaparece. Por eso la curva se aplana a la derecha: "
                        "lo que ya se acierta deja de enseñar.")
        self.limpiar(f, filas, flechas, cab)

    # ---- 3. Learning rate ---------------------------------------------------------
    def cuenco(self):
        ax = Axes(x_range=[-4, 4, 1], y_range=[0, 16, 4], x_length=4.0, y_length=2.6,
                  axis_config={"color": GRIS, "stroke_width": 1, "include_ticks": False}, tips=False)
        nota = texto("ilustración: una pérdida de un solo parámetro", size=18, color=SUAVE)
        paneles = VGroup()
        casos = [("muy pequeño", 0.06, SUAVE), ("adecuado", 0.35, OK), ("demasiado grande", 1.05, RIESGO)]
        self.decir("El gradiente dice hacia dónde; el learning rate, cuánto avanzar.\n"
                   "Con un cuenco de juguete se ven los tres regímenes.",
                   voz="El gradiente dice hacia dónde moverse. El learning rate dice cuánto. Antes de "
                       "ver el caso real, un cuenco de juguete con un solo parámetro, donde se ven los "
                       "tres regímenes.")
        grupos = []
        for k, (nom, lr, col) in enumerate(casos):
            a = ax.copy().move_to([-4.6 + 4.6 * k, 0.4, 0])
            curva = a.plot(lambda w: w * w, x_range=[-4, 4], color=TINTA, stroke_width=2.5)
            t = texto(f"paso {nom}", size=21, color=col).next_to(a, UP, buff=0.2)
            w, pts = -2.0, []
            for _ in range(7):
                pts.append(a.c2p(w, w * w))
                w = w - lr * 2 * w
            camino = VMobject(color=col, stroke_width=3).set_points_as_corners(pts)
            dots = VGroup(*[Dot(p, radius=0.06, color=col) for p in pts])
            grupos.append((a, curva, t, camino, dots))
            paneles.add(VGroup(a, curva, t))
        nota.next_to(paneles, DOWN, buff=0.35)
        self.play(FadeIn(paneles), FadeIn(nota))
        for a, curva, t, camino, dots in grupos:
            self.play(Create(camino), LaggedStart(*[FadeIn(d) for d in dots], lag_ratio=0.2), run_time=1.6)
        self.esperar_voz()
        self.narrar("Pequeño: baja, pero tarda una eternidad. Adecuado: llega en pocos pasos.\n"
                    "Grande: se pasa del fondo, rebota y acaba más arriba que al empezar.",
                    voz="Con un paso pequeño, baja, pero tarda una eternidad. Con uno adecuado, llega "
                        "al fondo en pocos pasos. Y con uno demasiado grande, se pasa del fondo, rebota "
                        "de pared en pared y acaba más arriba que al empezar.")
        self.limpiar(paneles, nota, *[VGroup(g[3], g[4]) for g in grupos])

    def lr_real(self):
        # eje vertical: log10(pérdida) + 3, para que el eje x quede abajo (0.001)
        ax = Axes(x_range=[0, 20, 5], y_range=[0, 4.5, 1], x_length=7.6, y_length=3.9,
                  axis_config={"color": TINTA, "stroke_width": 1.5}, tips=False).move_to([-1.3, 0.1, 0])
        xl = VGroup(*[texto(str(v), size=17, color=SUAVE).next_to(ax.c2p(v, 0), DOWN, buff=0.12)
                      for v in range(0, 21, 5)])
        yl = VGroup(*[texto(t, size=17, color=SUAVE).next_to(ax.c2p(0, e + 3), LEFT, buff=0.12)
                      for t, e in [("0.001", -3), ("0.01", -2), ("0.1", -1), ("1", 0), ("10", 1)]])
        xt = texto("paso de entrenamiento (LoRA, 3 ejemplos de 03c)", size=18, color=SUAVE).next_to(ax, DOWN, buff=0.4)
        yt = texto("pérdida (escala log)", size=18, color=SUAVE).next_to(ax, UP, buff=0.1).align_to(ax, LEFT)
        self.decir("Ahora en serio: cuatro entrenamientos reales de Qwen3-0.6B, idénticos\n"
                   "salvo la tasa de aprendizaje. Eje vertical en escala logarítmica.",
                   voz="Ahora, en serio: cuatro entrenamientos reales de Qwen3 con LoRA sobre los tres "
                       "ejemplos de 03c. Son idénticos salvo la tasa de aprendizaje. El eje vertical va "
                       "en escala logarítmica, para que se vea a la vez lo grande y lo pequeño.")
        self.play(Create(ax), FadeIn(xl), FadeIn(yl), FadeIn(xt), FadeIn(yt))
        self.esperar_voz()

        leyenda = VGroup()
        voces = {
            2e-5: ("2e-5: demasiado prudente. En 20 pasos solo baja de 3.18 a 2.38.",
                   "Con dos por diez a la menos cinco, demasiado prudente: en veinte pasos solo baja "
                   "de tres coma dieciocho a dos coma treinta y ocho."),
            2e-4: ("2e-4, la tasa del ejemplo de 03c: baja de forma limpia hasta 0.05.",
                   "Con dos por diez a la menos cuatro, la tasa del ejemplo de 03c, baja de forma "
                   "limpia y constante hasta cero coma cero cinco."),
            2e-3: ("2e-3: más rápido todavía, pero con un tropiezo en el paso 6.\n"
                   "Con solo 3 ejemplos se lo puede permitir; con datos reales, peligroso.",
                   "Con dos por diez a la menos tres, todavía más rápido, pero ya da un tropiezo en el "
                   "paso seis. Con solo tres ejemplos se lo puede permitir; con datos de verdad suele "
                   "ser peligroso."),
            2e-2: ("2e-2: diverge. La pérdida sube hasta 24 y se queda rebotando:\n"
                   "el modelo ha olvidado incluso lo que sabía al empezar.",
                   "Y con dos por diez a la menos dos, diverge: la pérdida sube hasta veinticuatro y "
                   "se queda rebotando por encima de diez. El modelo ha destrozado incluso lo que "
                   "sabía al empezar."),
        }
        for k, run in enumerate(D["lrs"]):
            lr = run["lr"]
            col = COLOR_LR[lr]
            pts = [ax.c2p(h["paso"], math.log10(max(h["train"], 1e-3)) + 3) for h in run["hist"]]
            linea = VMobject(color=col, stroke_width=4).set_points_as_corners(pts)
            l = VGroup(Line(ORIGIN, RIGHT * 0.4, color=col, stroke_width=5),
                       texto(f"lr = {NOMBRE_LR[lr]}", size=19, color=col)).arrange(RIGHT, buff=0.15)
            l.move_to([4.2, 1.6 - 0.5 * k, 0], aligned_edge=LEFT)
            leyenda.add(l)
            pie, voz = voces[lr]
            self.decir(pie, voz=voz)
            self.play(FadeIn(l), Create(linea), run_time=2.0)
            self.esperar_voz()
            leyenda.add(linea)
        self.limpiar(ax, xl, yl, xt, yt, leyenda)

    # ---- 4. Épocas -------------------------------------------------------------------
    def epocas(self):
        E = D["epocas"]
        n = len(E) - 1
        ax = Axes(x_range=[0, n, 5], y_range=[0, 3.5, 0.5], x_length=7.6, y_length=3.9,
                  axis_config={"color": TINTA, "stroke_width": 1.5}, tips=False).move_to([-1.3, 0.1, 0])
        xl = VGroup(*[texto(str(v), size=17, color=SUAVE).next_to(ax.c2p(v, 0), DOWN, buff=0.12)
                      for v in range(0, n + 1, 5)])
        yl = VGroup(*[texto(f"{v:g}", size=17, color=SUAVE).next_to(ax.c2p(0, v), LEFT, buff=0.12)
                      for v in (0, 1, 2, 3)])
        xt = texto("época (lr = 2e-4)", size=18, color=SUAVE).next_to(ax, DOWN, buff=0.4)
        yt = texto("pérdida", size=18, color=SUAVE).next_to(ax, UP, buff=0.1).align_to(ax, LEFT)
        tr = VMobject(color=PROC, stroke_width=4).set_points_as_corners([ax.c2p(e["epoca"], e["train"]) for e in E])
        va = VMobject(color=FOCO, stroke_width=4).set_points_as_corners([ax.c2p(e["epoca"], e["val"]) for e in E])
        ley = VGroup(
            VGroup(Line(ORIGIN, RIGHT * 0.4, color=PROC, stroke_width=5),
                   texto("entrenamiento", size=19, color=PROC)).arrange(RIGHT, buff=0.15),
            VGroup(Line(ORIGIN, RIGHT * 0.4, color=FOCO, stroke_width=5),
                   texto("validación", size=19, color=FOCO)).arrange(RIGHT, buff=0.15),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.2).move_to([3.1, 1.4, 0], aligned_edge=LEFT)
        self.decir("¿Cuántas épocas? Repetimos el entrenamiento de 03c y medimos también\n"
                   "la pérdida en 4 reseñas que el modelo nunca ve.",
                   voz="¿Y cuántas épocas? Una época es una pasada completa por los datos; aquí, por los "
                       "tres ejemplos. Repetimos el entrenamiento con la tasa de 03c y medimos también la "
                       "pérdida en cuatro reseñas nuevas que el modelo nunca ve: la validación.")
        self.play(Create(ax), FadeIn(xl), FadeIn(yl), FadeIn(xt), FadeIn(yt), FadeIn(ley[0]))
        self.play(Create(tr), run_time=2.5)
        self.esperar_voz()
        imin = min(range(len(E)), key=lambda i: E[i]["val"])
        self.decir(f"El entrenamiento baja hasta {E[-1]['train']:.2f}. La validación también baja…\n"
                   f"hasta la época {imin} ({E[imin]['val']:.2f}). Después, sube.",
                   voz=f"La pérdida de entrenamiento baja sin parar, hasta cero coma cero uno. La de "
                       f"validación también baja al principio: el modelo está aprendiendo el formato. "
                       f"Pero solo hasta la época {imin}. A partir de ahí, sube.")
        self.play(FadeIn(ley[1]), Create(va), run_time=2.5)
        corte = DashedLine(ax.c2p(imin, 0), ax.c2p(imin, 3.3), color=OK, stroke_width=3)
        mt = texto(f"mejor modelo: época {imin}", size=19, color=OK).next_to(corte, UP, buff=0.08)
        self.play(Create(corte), FadeIn(mt))
        self.esperar_voz()
        self.decir("Es sobreajuste: el modelo ya no aprende a clasificar, memoriza las\n"
                   "frases exactas de sus 3 ejemplos, y eso empeora con reseñas nuevas.",
                   voz="Eso es sobreajuste. El modelo ya no aprende a clasificar reseñas: memoriza las "
                       "frases exactas de las explicaciones de sus tres ejemplos, y esa memoria le hace "
                       "equivocarse más con reseñas nuevas.")
        zona = Rectangle(width=ax.c2p(n, 0)[0] - ax.c2p(imin, 0)[0], height=ax.y_length,
                         fill_color=RIESGO, fill_opacity=0.08, stroke_width=0)
        zona.move_to(ax.c2p(imin, 0), aligned_edge=DL)
        self.play(FadeIn(zona))
        self.esperar_voz()
        self.narrar("Por eso: guarda siempre una validación, quédate con el mejor punto\n"
                    "(early stopping) y, sobre todo, consigue más datos.",
                    voz="Por eso, en cualquier fine-tuning: guarda siempre un conjunto de validación, "
                        "quédate con el modelo del mejor punto, lo que se llama early stopping, y, sobre "
                        "todo, consigue más ejemplos. Tres no bastan para nada serio.")
        self.limpiar(ax, xl, yl, xt, yt, tr, va, ley, corte, mt, zona)
