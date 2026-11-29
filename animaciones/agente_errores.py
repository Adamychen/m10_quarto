"""
Animación de los errores compuestos, para bloque2/02f-patrones-agentes.qmd
(@sec-principios-diseno). Tercera de la serie de agentes, tras
agente_tool_calling.py y agente_cinta.py.

Idea intuitiva: si cada paso acierta el 95 %, una cadena de 20 pasos acierta
solo el 0.95^20 ≈ 35.8 % de las veces. La fiabilidad por paso importa mucho
(0.99^20 ≈ 81.8 %, 0.90^20 ≈ 12.2 %). Dos palancas: menos pasos y puntos de
control que detectan el fallo y reintentan el tramo.

Modelo simplificado: pasos independientes y controles que detectan todos los
fallos y permiten un reintento por tramo. Las cuentas se hacen en el código.

Render (desde la raíz del proyecto):
    .venv/bin/manim -qm animaciones/agente_errores.py AgenteErrores
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from comun import *  # noqa: E402,F401,F403

P = 0.95
N = 20
TRAMO = 5                                    # pasos entre puntos de control
P_TRAMO = P ** TRAMO                         # 0.774
P_TRAMO_REINTENTO = 1 - (1 - P_TRAMO) ** 2   # 0.949: un reintento si falla
CONTROLES = ["test", "esquema", "humano", "test"]

Y_BARRA = 2.25
ANCHO_BARRA = 9.0
X_BARRA = -6.4
Y_CADENA = 0.3


def pct(p):
    return f"{100 * p:.1f} %"


def color_p(p):
    """Verde cuando todo va bien, rojo cuando la probabilidad cae."""
    if p < 0.5:
        return interpolate_color(ManimColor(RIESGO), ManimColor(FOCO), p / 0.5)
    return interpolate_color(ManimColor(FOCO), ManimColor(OK), (p - 0.5) / 0.5)


# Guion de la voz en off. El pie en pantalla resume la idea; la voz la explica
# con más calma, como lo contaría un profesor. Cada clave corresponde a un pie,
# en orden.
NARRACION = {
    "cadena": (
        "Pensemos en un agente que resuelve una tarea en veinte pasos. En cada paso tiene que "
        "hacer algo bien: elegir la herramienta adecuada, escribir bien los argumentos, "
        "interpretar correctamente el resultado... y así hasta el final."
    ),
    "fiable": (
        "Supongamos que cada uno de esos pasos sale bien el noventa y cinco por ciento de las "
        "veces. Dicho así, parece un agente muy fiable, ¿verdad? Vamos a ver qué pasa."
    ),
    "multiplica": (
        "El problema es que las probabilidades se multiplican. Después del primer paso "
        "estamos en un noventa y cinco por ciento. Después del segundo, multiplicamos otra "
        "vez por cero coma noventa y cinco. Y así sucesivamente, porque para que el resultado "
        "final sea correcto, tienen que salir bien todos los pasos."
    ),
    "resultado": (
        "Al llegar al paso veinte, la probabilidad de que todo haya salido bien es de apenas "
        "un treinta y seis por ciento. O dicho de otra forma: casi dos de cada tres "
        "ejecuciones fallan en algún punto del camino."
    ),
    "curvas": (
        "Esto hace que la fiabilidad de cada paso pese muchísimo. Si cada paso pasa del "
        "noventa y cinco al noventa y nueve por ciento, el agente completo sube del treinta "
        "y seis al ochenta y dos. Pero si baja al noventa, se hunde hasta un doce por ciento. "
        "Diferencias pequeñas por paso se convierten en diferencias enormes al final."
    ),
    "palanca1": (
        "¿Qué podemos hacer? Tenemos dos palancas. La primera es usar menos pasos. Si la "
        "tarea cabe en un workflow fijo de cinco pasos, la probabilidad se queda en torno al "
        "setenta y siete por ciento. No todo necesita un agente que decida libremente."
    ),
    "palanca2": (
        "La segunda palanca son los puntos de control. Cada pocos pasos, algo comprueba el "
        "resultado: puede ser un test automático, una validación de esquema o una persona. "
        "Y si detecta un fallo, se repite ese tramo."
    ),
    "tramo": (
        "Mira el efecto en un tramo. Cinco pasos seguidos salen bien un setenta y siete por "
        "ciento de las veces. Pero si el control detecta el fallo y nos permite un reintento, "
        "el tramo sube a casi un noventa y cinco por ciento."
    ),
    "diseno": (
        "Y al final de la cadena, con los mismos veinte pasos y el mismo modelo, pasamos de un "
        "treinta y seis a un ochenta y uno por ciento. La conclusión es importante: la "
        "fiabilidad de un agente no sale solo del modelo. Sale, sobre todo, de cómo lo diseñas."
    ),
    "simplificado": (
        "Un apunte para ser honestos: esto es un modelo simplificado. Suponemos que los pasos "
        "son independientes y que los controles detectan todos los fallos, y en la realidad no "
        "siempre es así. Pero la idea de fondo se mantiene: los errores se multiplican."
    ),
}


class AgenteErrores(EscenaExplicada):
    def construct(self):
        self.portada("Errores compuestos",
                     "¿Por qué fallan las cadenas largas?",
                     "Bloque 2 · Agentes, 3 de 3",
                     voz="Errores compuestos. ¿Por qué un agente que acierta casi siempre "
                         "falla tanto en las tareas largas?")
        self.contenido()
        self.cierre("Los errores se multiplican: menos pasos\ny puntos de control que reintentan.")

    def contenido(self):
        # ---------- Barra de «probabilidad de que todo vaya bien» ----------
        self.prob = ValueTracker(1.0)
        marco = Rectangle(width=ANCHO_BARRA, height=0.45, stroke_color=SUAVE,
                          stroke_width=2).move_to([X_BARRA + ANCHO_BARRA / 2, Y_BARRA, 0])
        relleno = always_redraw(lambda: Rectangle(
            width=max(ANCHO_BARRA * self.prob.get_value(), 0.001), height=0.45,
            fill_color=color_p(self.prob.get_value()), fill_opacity=1, stroke_width=0)
            .align_to(marco, LEFT).set_y(Y_BARRA))
        valor = always_redraw(lambda: texto(pct(self.prob.get_value()), size=36,
                                            color=color_p(self.prob.get_value()),
                                            weight=BOLD)
                              .next_to(marco, RIGHT, buff=0.35))
        barra_tit = texto("probabilidad de que todo salga bien", size=18, color=SUAVE)
        barra_tit.next_to(marco, UP, buff=0.1).align_to(marco, LEFT)
        barra = VGroup(marco, barra_tit)

        # ---------- 1. Una cadena de 20 pasos ----------
        self.titulo("Los errores se componen")
        pasos = self.cadena(N, separar=False)
        self.decir(f"Un agente que resuelve una tarea en {N} pasos: elegir herramienta,\n"
                   "escribir argumentos, interpretar el resultado…",
                   voz=NARRACION["cadena"])
        self.play(LaggedStart(*[FadeIn(p) for p in pasos], lag_ratio=0.03),
                  run_time=1.2)
        self.decir(f"Supongamos que cada paso sale bien el {pct(P)} de las veces.\n"
                   "Parece un agente muy fiable.",
                   voz=NARRACION["fiable"])
        self.play(FadeIn(barra), FadeIn(relleno), FadeIn(valor), run_time=0.6)

        ficha = Dot(radius=0.13, color=FOCO).move_to(pasos[0][0].get_center() + UP * 0.5)
        self.play(FadeIn(ficha), run_time=0.3)
        for k in range(N):
            if k == 0:
                self.decir("Cada paso multiplica la probabilidad por 0.95.\n"
                           "Para acertar al final, tienen que salir bien todos.",
                           voz=NARRACION["multiplica"])
            lento = k < 3
            circ = pasos[k][0]
            anim = [ficha.animate.move_to(circ.get_center() + UP * 0.5),
                    circ.animate.set_fill(PROC, opacity=1),
                    self.prob.animate.set_value(P ** (k + 1))]
            if lento:
                por = texto(f"× {P}", size=18, color=PROC).next_to(ficha, UP, buff=0.1)
                por.move_to(circ.get_center() + UP * 1.0)
                self.play(*anim, FadeIn(por), run_time=0.8)
                self.play(FadeOut(por), run_time=0.3)
            else:
                self.play(*anim, run_time=0.2)
        self.pie(f"Tras {N} pasos: 0.95 multiplicado {N} veces ≈ {pct(P ** N)}.\nCasi dos de cada tres "
                 "ejecuciones fallan en algún punto.", espera=3,
                 voz=NARRACION["resultado"])

        # ---------- 2. Fiabilidad por paso ----------
        self.titulo("La fiabilidad de cada paso pesa mucho")
        self.play(FadeOut(pasos), FadeOut(ficha), FadeOut(barra), FadeOut(relleno),
                  FadeOut(valor), run_time=0.5)
        ejes = Axes(x_range=[0, N, 5], y_range=[0, 1, 0.25], x_length=8, y_length=3.6,
                    tips=False, axis_config={"color": SUAVE, "stroke_width": 2})
        ejes.move_to([-0.8, 0.45, 0])
        x_lbl = VGroup(*[texto(str(v), size=16, color=SUAVE)
                         .next_to(ejes.c2p(v, 0), DOWN, buff=0.12) for v in (0, 5, 10, 15, 20)])
        y_lbl = VGroup(*[texto(f"{int(v * 100)} %", size=16, color=SUAVE)
                         .next_to(ejes.c2p(0, v), LEFT, buff=0.12) for v in (0, 0.5, 1)])
        x_tit = texto("número de pasos", size=18, color=SUAVE)
        x_tit.next_to(x_lbl, DOWN, buff=0.12)
        self.decir("Pasar del 95 % al 99 % por paso lleva el agente del 36 % al 82 %.\n"
                   "Bajar al 90 % lo hunde hasta el 12 %.",
                   voz=NARRACION["curvas"])
        self.play(Create(ejes), FadeIn(x_lbl), FadeIn(y_lbl), FadeIn(x_tit), run_time=0.8)

        curvas = VGroup()
        for p, color in ((0.99, OK), (P, FOCO), (0.90, RIESGO)):
            c = ejes.plot(lambda x, p=p: p ** x, x_range=[0, N], color=color,
                          stroke_width=4)
            fin = Dot(ejes.c2p(N, p ** N), color=color, radius=0.07)
            etq = texto(f"{int(p * 100)} % por paso → {pct(p ** N)}", size=19,
                        color=color).next_to(fin, RIGHT, buff=0.15)
            self.play(Create(c), run_time=1.0)
            self.play(FadeIn(fin), FadeIn(etq), run_time=0.4)
            curvas.add(VGroup(c, fin, etq))

        # ---------- 3. Dos palancas ----------
        self.titulo("Dos palancas: menos pasos y puntos de control")
        self.play(FadeOut(curvas), FadeOut(ejes), FadeOut(x_lbl), FadeOut(y_lbl),
                  FadeOut(x_tit), run_time=0.5)

        self.decir(f"Palanca 1, menos pasos: si la tarea cabe en un workflow fijo de "
                   f"{TRAMO} pasos,\nla probabilidad se queda en {pct(P ** TRAMO)}. "
                   "No todo necesita un agente.",
                   voz=NARRACION["palanca1"])
        corto = self.cadena(TRAMO, separar=False, y=Y_CADENA)
        self.prob.set_value(1.0)
        self.play(FadeIn(barra), FadeIn(relleno), FadeIn(valor),
                  LaggedStart(*[FadeIn(p) for p in corto], lag_ratio=0.1), run_time=0.8)
        ficha = Dot(radius=0.13, color=FOCO).move_to(corto[0][0].get_center() + UP * 0.5)
        self.play(FadeIn(ficha), run_time=0.3)
        for k in range(TRAMO):
            self.play(ficha.animate.move_to(corto[k][0].get_center() + UP * 0.5),
                      corto[k][0].animate.set_fill(PROC, opacity=1),
                      self.prob.animate.set_value(P ** (k + 1)), run_time=0.3)
        self.esperar_voz()
        self.play(FadeOut(corto), FadeOut(ficha), run_time=0.4)

        # Cadena de 20 con controles cada 5 pasos
        pasos = self.cadena(N, separar=True)
        controles = VGroup()
        for i, nombre in enumerate(CONTROLES):
            ultimo = pasos[(i + 1) * TRAMO - 1][0]
            rombo = Square(0.36, fill_color=OK, fill_opacity=1, stroke_color="#0d3010",
                           stroke_width=2).rotate(PI / 4)
            rombo.next_to(ultimo, RIGHT, buff=0.18)
            etq = texto(nombre, size=15, color=OK).next_to(rombo, DOWN, buff=0.12)
            controles.add(VGroup(rombo, etq))
        self.prob.set_value(1.0)
        self.decir("Palanca 2, puntos de control: cada pocos pasos, un test, un esquema\n"
                   "o un humano comprueba el resultado y, si falla, se repite el tramo.",
                   voz=NARRACION["palanca2"])
        self.play(LaggedStart(*[FadeIn(p) for p in pasos], lag_ratio=0.03),
                  LaggedStart(*[FadeIn(c) for c in controles], lag_ratio=0.2),
                  run_time=1.2)

        ficha = Dot(radius=0.13, color=FOCO).move_to(pasos[0][0].get_center() + UP * 0.5)
        self.play(FadeIn(ficha), run_time=0.3)
        p_acum = 1.0
        for i in range(len(CONTROLES)):
            if i == 0:
                self.decir(f"El tramo de {TRAMO} pasos sale bien el {pct(P_TRAMO)}; con un "
                           f"reintento\nsi el control detecta el fallo, sube al "
                           f"{pct(P_TRAMO_REINTENTO)}.",
                           voz=NARRACION["tramo"])
            for k in range(i * TRAMO, (i + 1) * TRAMO):
                j = k - i * TRAMO + 1
                self.play(ficha.animate.move_to(pasos[k][0].get_center() + UP * 0.5),
                          pasos[k][0].animate.set_fill(PROC, opacity=1),
                          self.prob.animate.set_value(p_acum * P ** j), run_time=0.2)
            rombo = controles[i][0]
            self.play(ficha.animate.move_to(rombo.get_center() + UP * 0.5), run_time=0.25)
            p_acum *= P_TRAMO_REINTENTO
            reintento = texto("↻ reintento", size=16, color=OK)
            reintento.move_to(rombo.get_center() + UP * 1.0)
            self.play(Indicate(rombo, color=OK, scale_factor=1.3),
                      FadeIn(reintento),
                      self.prob.animate.set_value(p_acum), run_time=0.6)
            self.play(FadeOut(reintento), run_time=0.2)
        self.pie(f"Mismos {N} pasos, mismo modelo: del {pct(P ** N)} al {pct(p_acum)}.\n"
                 "La fiabilidad no sale solo del LLM: sale del diseño.", espera=3.5,
                 voz=NARRACION["diseno"])

        self.narrar("Modelo simplificado: pasos independientes y controles que detectan\n"
                    "todos los fallos. La idea se mantiene: los errores se multiplican.",
                    voz=NARRACION["simplificado"])

    # ---------- Ayudantes ----------
    def cadena(self, n, separar, y=Y_CADENA):
        """n círculos unidos por líneas; con separar, hueco cada TRAMO pasos."""
        paso_x = 0.5
        hueco = 0.75 if separar else 0.0
        ancho = (n - 1) * paso_x + hueco * ((n - 1) // TRAMO)
        # Con controles, el último rombo sobresale a la derecha: se compensa.
        x0 = -ancho / 2 - (0.35 if separar else 0.0)
        g = VGroup()
        x = x0
        for k in range(n):
            c = Circle(radius=0.19, fill_color="#ffffff", fill_opacity=1,
                       stroke_color=PROC, stroke_width=2.5).move_to([x, y, 0])
            num = texto(str(k + 1), size=13, color=SUAVE).next_to(c, DOWN, buff=0.1)
            g.add(VGroup(c, num))
            x += paso_x
            if separar and (k + 1) % TRAMO == 0:
                x += hueco
        # La línea al paso siguiente va dentro de cada paso (índice 2), para
        # que aparezca y desaparezca con él; [0] sigue siendo el círculo.
        for k in range(n - 1):
            if separar and (k + 1) % TRAMO == 0:
                continue
            g[k].add(Line(g[k][0].get_right(), g[k + 1][0].get_left(),
                          color=SUAVE, stroke_width=2))
        return g
