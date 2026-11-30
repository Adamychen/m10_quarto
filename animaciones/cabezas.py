"""
Animación de cabezas de salida y objetivos de entrenamiento, para
bloque3/03c-previo-cabezas.qmd.

Un mismo tronco (Qwen3-0.6B) y tres formas de leer sus estados ocultos:
LM head (logits), value head (un número por posición) y reward head (un número
por secuencia). Después, SFT como máscara sobre la pérdida de la LM head y las
dos rutas de preferencias: PPO (bucle con reward model y crítico) y DPO
(pérdida directa sobre un par).

Reales (scripts/build_cabezas_anim_data.py -> datos_cabezas.json):
  arquitectura de Qwen3-0.6B, top-5 del siguiente token, tokens y pérdidas SFT
  por token, salida de una cabeza d -> 1 recién creada (sin entrenar) y unos
  pasos reales de DPO con LoRA sobre el par NEGATIVO / POSITIVO.
Ilustración: el bucle de PPO (no se ejecuta).

Render (desde la raíz del proyecto):
    .venv/bin/manim -qm animaciones/cabezas.py Cabezas
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ejemplo import EscenaConProgreso  # noqa: E402
from comun import *  # noqa: E402,F401,F403

D = json.loads((Path(__file__).resolve().parent / "datos_cabezas.json").read_text(encoding="utf-8"))
A = D["arq"]
SFT = D["sft"]
NP = D["n_prompt"]
DPO = D["dpo"]
H = DPO["historia"]
CAB = D["cabezas"]

AMARILLO = "#FFD43B"
GRIS = "#c5ccd3"
N_VISTA = 4                      # tokens del final del prompt que se ven en la tira


def miles(n):
    return f"{n:,}".replace(",", " ")


def visible(t):
    t = t.replace("\n", "↵").strip()
    return t if t else "␣"


def ficha(t, fondo, tinta="#ffffff", size=20, alto=0.5):
    lab = texto(visible(t), size=size, color=tinta)
    caja = RoundedRectangle(corner_radius=0.07, width=max(lab.width + 0.24, 0.42), height=alto,
                            fill_color=fondo, fill_opacity=1, stroke_width=0)
    lab.move_to(caja)
    return VGroup(caja, lab)


def caja(t, color, w=2.6, h=0.9, size=22, tinta="#ffffff"):
    r = RoundedRectangle(corner_radius=0.12, width=w, height=h, fill_color=color,
                         fill_opacity=1, stroke_width=0)
    lab = texto(t, size=size, color=tinta, line_spacing=0.8).move_to(r)
    if lab.width > w - 0.2:
        lab.scale_to_fit_width(w - 0.2)
    return VGroup(r, lab)


def tira(y=1.9, x0=-5.2):
    """Últimos tokens del prompt (precedidos de «…») y la respuesta."""
    vista = SFT[NP - N_VISTA:]
    puntos = ficha("…", GRIS, tinta=TINTA)
    fichas = VGroup(*[ficha(x["tok"], CLARO if not x["mascara"] else PROC) for x in vista])
    g = VGroup(puntos, *fichas).arrange(RIGHT, buff=0.1).move_to([x0, y, 0], aligned_edge=LEFT)
    return puntos, fichas, vista


class Cabezas(EscenaConProgreso):
    PASOS = [r"\text{Tronco}", r"\text{LM head}", r"\text{SFT}", r"\text{Valor y recompensa}",
             r"\text{PPO y DPO}"]

    def construct(self):
        self.portada("Cabezas y objetivos",
                     "¿Qué se entrena cuando se «alinea» un modelo?",
                     "Bloque 3 · Previo al fine-tuning",
                     voz="Cabezas y objetivos de entrenamiento. Cuando se dice que un modelo se "
                         "ajusta o se alinea, ¿qué parte cambia y con qué señal?")
        self.contenido()
        self.cierre("El tronco construye estados; la cabeza decide cómo se leen.\n"
                    "SFT, PPO y DPO no son cabezas: son formas de entrenar.",
                    sigue="03c — Fine-tuning eficiente (LoRA)",
                    voz="El tronco construye los estados ocultos; la cabeza decide cómo se leen. "
                        "SFT, PPO y DPO no son cabezas: son formas de entrenar. Y LoRA, que verás "
                        "a continuación, es una forma barata de hacerlo.")

    def contenido(self):
        self.barra = self.crear_progreso()
        self.play(FadeIn(self.barra))
        self.paso(0)
        self.tronco()
        self.paso(1)
        self.lm_head()
        self.paso(2)
        self.sft()
        self.paso(3)
        self.valor_recompensa()
        self.paso(4)
        self.ppo()
        self.dpo()

    # ---- 1. Tronco ------------------------------------------------------------
    def tronco(self):
        prompt = texto(D["prompt"].strip(), size=19, color=TINTA, line_spacing=0.8, font="Menlo")
        prompt.scale_to_fit_width(4.3)
        marco = SurroundingRectangle(prompt, color=GRIS, buff=0.2, corner_radius=0.08)
        bloque = VGroup(marco, prompt).move_to([-4.6, 0.6, 0])
        nota = texto("el prompt del ejemplo de 03c", size=18, color=SUAVE).next_to(bloque, UP, buff=0.15)
        self.decir("El ejemplo práctico de 03c: clasificar el sentimiento de una reseña,\n"
                   "con Qwen3-0.6B, el mismo modelo que se ajusta allí con LoRA.",
                   voz="Partimos del ejemplo práctico de 03c: clasificar el sentimiento de una "
                       "reseña con Qwen3 de seiscientos millones de parámetros, el mismo modelo "
                       "que allí se ajusta con LoRA.")
        self.play(FadeIn(nota), FadeIn(bloque, shift=UP * 0.1))
        self.esperar_voz()

        tr = caja(f"Tronco\n{A['capas']} capas Transformer", PROC, w=2.5, h=1.5, size=22).move_to([-0.7, 0.4, 0])
        flecha = Arrow(bloque.get_right(), tr.get_left(), buff=0.15, color=TINTA, stroke_width=3)
        estados = VGroup(*[Rectangle(width=0.5, height=0.14, fill_color=AMARILLO, fill_opacity=1,
                                     stroke_color="#b8860b", stroke_width=1) for _ in range(9)])
        estados.arrange(DOWN, buff=0.06).move_to([1.4, 0.4, 0])
        f2 = Arrow(tr.get_right(), estados.get_left(), buff=0.15, color=TINTA, stroke_width=3)
        hlab = MathTex(r"H \in \mathbb{R}^{%d \times %d}" % (NP, A["d"]), font_size=32,
                       color=TINTA).next_to(estados, DOWN, buff=0.25)
        self.decir(f"El tronco convierte los {NP} tokens en {NP} vectores de {A['d']} números:\n"
                   "los estados ocultos. Todavía no es una respuesta.",
                   voz=f"El tronco, veintiocho capas Transformer, convierte los treinta y ocho "
                       f"tokens del prompt en treinta y ocho vectores de mil veinticuatro números "
                       f"cada uno: los estados ocultos. Eso todavía no es una respuesta.")
        self.play(GrowArrow(flecha), FadeIn(tr))
        self.play(GrowArrow(f2), LaggedStart(*[FadeIn(e, shift=RIGHT * 0.1) for e in estados],
                                             lag_ratio=0.08), FadeIn(hlab))
        self.esperar_voz()

        cabezas = [
            ("LM head", PROC, f"{miles(A['vocab'])} logits\npor posición"),
            ("Value head", FOCO, "1 número\npor posición"),
            ("Reward head", FOCO, "1 número\npor secuencia"),
        ]
        grupo = VGroup()
        for k, (n, col, sal) in enumerate(cabezas):
            y = 1.5 - 1.15 * k
            c = caja(n, col, w=1.9, h=0.62, size=20).move_to([3.5, y, 0])
            a = Arrow(estados.get_right(), c.get_left(), buff=0.1, color=SUAVE, stroke_width=2.5)
            s = texto(sal, size=16, color=col, line_spacing=0.8).next_to(c, RIGHT, buff=0.15)
            grupo.add(VGroup(a, c, s))
        self.decir("Una cabeza es la capa que lee esos estados. La misma H sirve para\n"
                   "predecir tokens, valorar un estado o puntuar una respuesta.",
                   voz="Una cabeza de salida es la capa que lee esos estados y los convierte en lo "
                       "que necesita cada tarea. Con la misma H se pueden predecir tokens, estimar "
                       "el valor de un estado o puntuar una respuesta completa.")
        self.play(LaggedStart(*[FadeIn(g, shift=RIGHT * 0.15) for g in grupo], lag_ratio=0.35), run_time=1.8)
        self.esperar_voz()
        self.limpiar(nota, bloque, flecha, tr, f2, estados, hlab, grupo)

    # ---- 2. LM head -------------------------------------------------------------
    def lm_head(self):
        h = Rectangle(width=0.5, height=0.14, fill_color=AMARILLO, fill_opacity=1,
                      stroke_color="#b8860b", stroke_width=1).move_to([-5.6, 0.8, 0])
        hl = MathTex(r"\mathbf{h}_{%d}" % NP, font_size=32, color=TINTA).next_to(h, UP, buff=0.15)
        lm = caja(f"LM head\n{A['d']} → {miles(A['vocab'])}", PROC, w=2.6, h=1.0, size=21).move_to([-2.8, 0.8, 0])
        a1 = Arrow(h.get_right(), lm.get_left(), buff=0.15, color=TINTA, stroke_width=3)
        tam = texto(f"{miles(A['lm_head'])} parámetros", size=18, color=SUAVE).next_to(lm, DOWN, buff=0.15)
        tie = texto("compartidos con los embeddings\n(weight tying)", size=17, color=SUAVE,
                    line_spacing=0.8).next_to(tam, DOWN, buff=0.1)
        self.decir(f"La LM head proyecta el último estado sobre el vocabulario: {miles(A['vocab'])}\n"
                   "logits, uno por token posible. En Qwen3 reutiliza la tabla de embeddings.",
                   voz="La LM head es una proyección lineal del último estado oculto sobre todo el "
                       "vocabulario: ciento cincuenta y un mil novecientos treinta y seis logits, uno "
                       "por cada token posible. En Qwen3 no tiene pesos propios: reutiliza la tabla de "
                       "embeddings de la entrada.")
        self.play(FadeIn(h), FadeIn(hl), GrowArrow(a1), FadeIn(lm))
        self.play(FadeIn(tam), FadeIn(tie))
        self.esperar_voz()

        x_lab, x_bar = 1.4, 1.7
        filas = VGroup()
        for k, c in enumerate(D["lm"]["top"]):
            y = 1.8 - 0.55 * k
            lab = texto(f"«{c['tok'].strip() or c['tok']}»", size=22).move_to([x_lab, y, 0], aligned_edge=RIGHT)
            b = Rectangle(width=max(c["p"] * 7, 0.03), height=0.36, fill_color=PROC, fill_opacity=0.9,
                          stroke_width=0).move_to([x_bar, y, 0], aligned_edge=LEFT)
            n = texto(f"{round(100 * c['p'])} %", size=20, color=PROC).next_to(b, RIGHT, buff=0.12)
            filas.add(VGroup(lab, b, n))
        a2 = Arrow(lm.get_right(), [x_lab - 1.0, 0.8, 0], buff=0.15, color=TINTA, stroke_width=3)
        sm = texto("softmax · top-5", size=18, color=SUAVE).next_to(filas, UP, buff=0.2)
        top = D["lm"]["top"][0]
        self.decir(f"Tras «### Respuesta:», el modelo base apuesta por «{top['tok']}» ({round(100 * top['p'])} %).\n"
                   "Nadie le ha enseñado que aquí toca «Sentimiento: …».",
                   voz=f"Y esto es lo que predice el modelo base justo después de Respuesta: lo más "
                       f"probable es empezar con La, un cuarenta y tres por ciento, o con un guion. "
                       f"Escribiría una frase libre. Nadie le ha enseñado que aquí toca escribir "
                       f"Sentimiento, dos puntos y la etiqueta.")
        self.play(GrowArrow(a2), FadeIn(sm),
                  LaggedStart(*[AnimationGroup(FadeIn(f[0]), GrowFromEdge(f[1], LEFT), FadeIn(f[2]))
                                for f in filas], lag_ratio=0.2), run_time=1.6)
        self.esperar_voz()
        self.limpiar(h, hl, lm, a1, tam, tie, filas, a2, sm)

    # ---- 3. SFT -------------------------------------------------------------------
    def sft(self):
        puntos, fichas, vista = tira(y=1.9)
        leyenda = VGroup(
            VGroup(Square(0.22, fill_color=CLARO, fill_opacity=1, stroke_width=0),
                   texto("prompt", size=18, color=SUAVE)).arrange(RIGHT, buff=0.12),
            VGroup(Square(0.22, fill_color=PROC, fill_opacity=1, stroke_width=0),
                   texto("respuesta", size=18, color=SUAVE)).arrange(RIGHT, buff=0.12),
        ).arrange(RIGHT, buff=0.4).next_to(VGroup(puntos, fichas), UP, buff=0.25).align_to(puntos, LEFT)
        self.decir("SFT: se le enseñan ejemplos con la respuesta que queremos.\n"
                   "El mismo texto, ahora con «Sentimiento: NEGATIVO.» al final.",
                   voz="SFT, ajuste fino supervisado: le damos ejemplos con la respuesta que "
                       "queremos. Es el mismo texto, ahora con la respuesta, Sentimiento, NEGATIVO, al "
                       "final. Aquí vemos solo los últimos tokens del prompt y los de la respuesta.")
        self.play(FadeIn(leyenda), FadeIn(puntos),
                  LaggedStart(*[FadeIn(f, shift=RIGHT * 0.1) for f in fichas], lag_ratio=0.08))
        self.esperar_voz()

        y_m, y_e = 1.05, 0.5
        rm = texto("máscara", size=18, color=SUAVE).move_to([-6.6, y_m, 0], aligned_edge=LEFT)
        re_ = texto("etiqueta", size=18, color=SUAVE).move_to([-6.6, y_e, 0], aligned_edge=LEFT)
        mask, etq = VGroup(), VGroup()
        for f, x in zip(fichas, vista):
            col = OK if x["mascara"] else RIESGO
            mask.add(texto(str(x["mascara"]), size=20, color=col).move_to([f.get_x(), y_m, 0]))
            etq.add(texto("-100" if not x["mascara"] else "✓", size=17, color=col).move_to([f.get_x(), y_e, 0]))
        self.decir("La máscara decide qué tokens cuentan: el prompt lleva la etiqueta -100\n"
                   "y no se aprende; solo se aprende a escribir la respuesta.",
                   voz="La clave de SFT es la máscara. Los tokens del prompt llevan la etiqueta "
                       "menos cien y no cuentan en la pérdida: el modelo no tiene que aprender a "
                       "escribir la pregunta. Solo aprende a escribir la respuesta.")
        self.play(FadeIn(rm), FadeIn(re_), LaggedStart(*[FadeIn(m) for m in mask], lag_ratio=0.05),
                  LaggedStart(*[FadeIn(e) for e in etq], lag_ratio=0.05))
        self.esperar_voz()

        base = -2.0
        barras = VGroup()
        for f, x in zip(fichas, vista):
            if not x["mascara"]:
                continue
            b = Rectangle(width=0.36, height=max(x["perdida"] * 0.35, 0.03), fill_color=FOCO,
                          fill_opacity=0.9, stroke_width=0).move_to([f.get_x(), base, 0], aligned_edge=DOWN)
            n = texto(f"{x['perdida']:.2f}", size=16, color=FOCO).next_to(b, UP, buff=0.08)
            barras.add(VGroup(b, n))
        eje = Line([fichas[N_VISTA].get_left()[0] - 0.1, base, 0], [fichas[-1].get_right()[0] + 0.1, base, 0],
                   color=TINTA, stroke_width=1.5)
        tit = texto("pérdida por token\n= −log P(token correcto)", size=17, color=SUAVE, line_spacing=0.8)
        tit.move_to([-6.6, -0.8, 0], aligned_edge=LEFT)
        media = MathTex(r"\text{media} = %.2f" % D["sft_media"], font_size=32, color=FOCO)
        media.move_to([-6.6, -1.7, 0], aligned_edge=LEFT)
        r = {x["tok"]: x["perdida"] for x in vista if x["mascara"]}
        self.decir(f"La pérdida es alta donde el modelo base no esperaba el formato: «Sent» ({r['Sent']:.2f}),\n"
                   f"«NEG» ({r[' NEG']:.2f}), el punto final. «imiento» ya es casi obvio.",
                   voz="Encima, la pérdida de cada token de la respuesta, calculada con el modelo "
                       "real. Es alta justo donde el modelo base no esperaba este formato: el "
                       "comienzo, Sent, la etiqueta NEG, y el punto final. En cambio, imiento, "
                       "después de Sent, ya es casi obvio.")
        self.play(Create(eje), FadeIn(tit),
                  LaggedStart(*[AnimationGroup(GrowFromEdge(b[0], DOWN), FadeIn(b[1])) for b in barras],
                              lag_ratio=0.15), run_time=1.6)
        self.play(FadeIn(media))
        self.esperar_voz()
        self.narrar("Entrenar es bajar esa media. Y fíjate: es la misma LM head con otra\n"
                    "máscara. SFT no es una cabeza nueva, es una forma de entrenar.",
                    voz="Entrenar con SFT es bajar esa media. Y fíjate en que no hemos añadido nada: "
                        "es la misma LM head, con una máscara distinta en la pérdida. SFT no es una "
                        "cabeza nueva; es una forma de entrenar.")
        self.limpiar(leyenda, puntos, fichas, rm, re_, mask, etq, barras, eje, tit, media)

    # ---- 4. Value y reward head --------------------------------------------------
    def valor_recompensa(self):
        puntos, fichas, vista = tira(y=2.1)
        self.play(FadeIn(puntos), FadeIn(fichas))
        vals = CAB["valores"][-len(vista):]
        y0 = -0.1
        eje = Line([fichas[0].get_left()[0] - 0.1, y0, 0], [fichas[-1].get_right()[0] + 0.1, y0, 0],
                   color=TINTA, stroke_width=1.5)
        barras = VGroup()
        for f, v in zip(fichas, vals):
            b = Rectangle(width=0.32, height=max(abs(v) * 0.32, 0.03), fill_color=FOCO,
                          fill_opacity=0.85, stroke_width=0)
            b.move_to([f.get_x(), y0, 0], aligned_edge=DOWN if v >= 0 else UP)
            barras.add(b)
        vlab = MathTex(r"V(s_t)", font_size=32, color=FOCO).next_to(eje, LEFT, buff=0.3)
        cab = caja(f"Value head\n{A['d']} → 1", FOCO, w=2.2, h=0.9, size=20).move_to([5.6, 0.6, 0])
        self.decir("La value head es una capa de 1 024 → 1: un número por posición.\n"
                   "Estima cuánta recompensa cabe esperar desde ese punto.",
                   voz="La value head es mucho más pequeña: una capa de mil veinticuatro a uno. "
                       "Devuelve un número por posición, el valor de ese estado: cuánta recompensa "
                       "cabe esperar a partir de ahí si el modelo sigue escribiendo.")
        self.play(FadeIn(cab), FadeIn(vlab), Create(eje),
                  LaggedStart(*[GrowFromEdge(b, DOWN if v >= 0 else UP) for b, v in zip(barras, vals)],
                              lag_ratio=0.08), run_time=1.6)
        self.esperar_voz()

        ult = fichas[-1]
        rew = texto(f"r = {CAB['recompensa']:.2f}", size=26, color=FOCO, weight=BOLD)
        rew.move_to([ult.get_right()[0], -1.6, 0], aligned_edge=RIGHT)
        rflecha = Arrow([rew.get_right()[0] - 0.3, -0.35, 0], [rew.get_right()[0] - 0.3, rew.get_top()[1], 0], buff=0.05, color=FOCO, stroke_width=3)
        rcab = caja(f"Reward head\n{A['d']} → 1", FOCO, w=2.2, h=0.9, size=20).move_to([5.6, -1.6, 0])
        self.decir("La reward head es igual de pequeña, pero solo lee el último token:\n"
                   "un número para toda la respuesta.",
                   voz="La reward head tiene el mismo tamaño, pero se aplica una sola vez, al estado "
                       "del último token, que ya ha visto toda la secuencia. Da un único número para la "
                       "respuesta completa.")
        self.play(FadeIn(rcab), GrowArrow(rflecha), FadeIn(rew))
        self.esperar_voz()
        aviso = texto(f"{miles(CAB['params_cabeza'])} parámetros cada una, recién creadas y sin entrenar:\n"
                      "los números aún no significan nada, lo que cuenta es la forma.",
                      size=18, color=SUAVE, line_spacing=0.8).move_to([-2.2, -2.2, 0])
        self.decir("Estas dos acaban de crearse: sus números aún no significan nada.\n"
                   "Se entrenan con recompensas y con preferencias entre respuestas.",
                   voz="Ojo: estas dos cabezas están recién creadas sobre el modelo real, sin "
                       "entrenar, así que sus números todavía no significan nada. Lo que importa es "
                       "la forma. La de recompensa se entrena con pares de respuestas: la preferida "
                       "debe puntuar más que la rechazada.")
        self.play(FadeIn(aviso))
        self.esperar_voz()
        self.limpiar(puntos, fichas, eje, barras, vlab, cab, rew, rflecha, rcab, aviso)

    # ---- 5a. PPO (ilustración) ---------------------------------------------------
    def ppo(self):
        cab = rotulo("Ruta PPO (RLHF)", size=26).move_to([0, 2.45, 0])
        centro = np.array([0, -0.05, 0])
        nodos = [
            ("Política\ngenera respuesta", PROC, [-3.2, 1.0, 0]),
            ("Reward model\npuntúa", FOCO, [3.2, 1.0, 0]),
            ("Value head\nestima ventajas", FOCO, [3.2, -1.3, 0]),
            ("PPO actualiza\n(sin alejarse de la referencia)", OK, [-3.2, -1.3, 0]),
        ]
        cajas = VGroup(*[caja(t, c, w=3.4, h=0.95, size=20).move_to(p) for t, c, p in nodos])
        flechas = VGroup(*[
            Arrow(cajas[i].get_center(), cajas[(i + 1) % 4].get_center(), buff=0.75 if i % 2 == 1 else 1.85,
                  color=TINTA, stroke_width=3)
            for i in range(4)
        ])
        ref = texto("política de referencia (congelada)", size=18, color=SUAVE).move_to(centro)
        self.decir("Con PPO, la política genera, el reward model puntúa, la value head\n"
                   "estima ventajas y PPO actualiza. Y vuelta a empezar.",
                   voz="Las cabezas de valor y de recompensa aparecen en la ruta clásica, PPO. Es un "
                       "bucle: la política genera una respuesta, el reward model la puntúa, la value "
                       "head estima qué parte del mérito corresponde a cada token, y PPO actualiza la "
                       "política sin dejar que se aleje demasiado de la referencia. Y vuelta a empezar.")
        self.play(FadeIn(cab))
        for i in range(4):
            self.play(FadeIn(cajas[i], shift=UP * 0.1), run_time=0.5)
            self.play(GrowArrow(flechas[i]), run_time=0.4)
        self.play(FadeIn(ref))
        self.esperar_voz()
        self.narrar("Funciona, pero es caro: cuatro modelos en memoria (política, referencia,\n"
                    "reward model y crítico) y un entrenamiento delicado de ajustar.",
                    voz="Funciona, pero es caro: hay que tener cuatro modelos en memoria, la política, "
                        "la referencia, el reward model y el crítico, y el entrenamiento es delicado de "
                        "ajustar. Aquí no lo ejecutamos: este bucle es una ilustración.")
        self.limpiar(cab, cajas, flechas, ref)

    # ---- 5b. DPO (real) ----------------------------------------------------------
    def dpo(self):
        cab = rotulo("Ruta DPO: una pérdida sobre un par", size=26).move_to([0, 2.45, 0])
        par = VGroup(
            texto(f"preferida   «{DPO['elegida']}»", size=21, color=OK),
            texto(f"rechazada   «{DPO['rechazada']}»", size=21, color=RIESGO),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.18).move_to([0, 1.65, 0])
        f = MathTex(r"\mathcal{L} = -\log\sigma\Big(\beta\big[\,\Delta_{+} - \Delta_{-}\big]\Big),\quad"
                    r"\Delta = \log\pi(y) - \log\pi_{\text{ref}}(y)", font_size=32, color=TINTA)
        f.move_to([0, 0.5, 0])
        self.decir("DPO se salta el bucle: con un par preferida / rechazada y una copia\n"
                   "congelada (la referencia) basta una pérdida directa.",
                   voz="DPO se salta todo ese bucle. Solo necesita pares de respuestas, una preferida "
                       "y una rechazada, y una copia congelada del modelo, la referencia. Con eso "
                       "escribe una pérdida directa: sube la preferida y baja la rechazada, siempre "
                       "medidas respecto a la referencia.")
        self.play(FadeIn(cab), FadeIn(par))
        self.play(Write(f), run_time=1.5)
        self.esperar_voz()
        ln2 = MathTex(r"\text{paso 0:}\ \pi = \pi_{\text{ref}} \;\Rightarrow\; \Delta_{\pm} = 0"
                      r"\;\Rightarrow\; \mathcal{L} = \ln 2 = %.3f" % DPO["ln2"], font_size=34, color=FOCO)
        ln2.move_to([0, -0.5, 0])
        self.decir("Al empezar, la política es la referencia: las dos Δ valen 0\n"
                   f"y la pérdida es ln 2 = {DPO['ln2']:.3f}. Lo comprobamos con Qwen3 real.",
                   voz="Al empezar, la política y la referencia son el mismo modelo, así que las dos "
                       "deltas valen cero y la pérdida es logaritmo de dos, cero coma seis nueve tres. "
                       "Lo hemos comprobado con Qwen3 real.")
        self.play(FadeIn(ln2))
        self.esperar_voz()
        self.limpiar(par, f, ln2)

        ax = Axes(x_range=[0, len(H) - 1, 1], y_range=[-120, 0, 20], x_length=6.4, y_length=3.0,
                  axis_config={"color": TINTA, "stroke_width": 1.5, "include_ticks": True},
                  tips=False).move_to([-2.4, -0.1, 0])
        xl = VGroup(*[texto(str(i), size=16, color=SUAVE).next_to(ax.c2p(i, -120), DOWN, buff=0.12)
                      for i in range(len(H))])
        yl = VGroup(*[texto(str(v), size=16, color=SUAVE).next_to(ax.c2p(0, v), LEFT, buff=0.12)
                      for v in range(-100, 1, 20)])
        xt = texto("paso de DPO (LoRA r = 8)", size=17, color=SUAVE).next_to(ax, DOWN, buff=0.4)
        yt = MathTex(r"\log \pi(y)", font_size=28, color=SUAVE).rotate(PI / 2).next_to(yl, LEFT, buff=0.15)

        def linea(clave, hasta, desde=0, color=OK):
            pts = [ax.c2p(h["paso"], h[clave]) for h in H[desde:hasta + 1]]
            return VMobject(color=color, stroke_width=4).set_points_as_corners(pts)

        def puntos(clave, a, b, color):
            return VGroup(*[Dot(ax.c2p(h["paso"], h[clave]), radius=0.06, color=color) for h in H[a:b + 1]])

        leg = VGroup(texto("preferida (NEGATIVO)", size=18, color=OK),
                     texto("rechazada (POSITIVO)", size=18, color=RIESGO)).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        leg.move_to([3.9, 1.6, 0], aligned_edge=LEFT)
        tabla_t = texto("pérdida", size=18, color=SUAVE).move_to([4.6, 0.6, 0])

        def fila_p(k):
            return texto(f"paso {H[k]['paso']}:  {H[k]['perdida']:.3f}", size=17, color=FOCO)

        filas = VGroup(*[fila_p(k) for k in range(len(H))]).arrange(DOWN, buff=0.1, aligned_edge=LEFT)
        filas.scale(0.9).next_to(tabla_t, DOWN, buff=0.15)

        n1 = 3
        self.decir(f"Pasos reales de DPO: en {n1} pasos la rechazada se hunde, la preferida sube\n"
                   f"y la pérdida cae de {H[0]['perdida']:.2f} a {H[n1]['perdida']:.2f}.",
                   voz="Ahora, pasos reales de DPO sobre este par, entrenando un LoRA como el de 03c. "
                       "En tres pasos, la probabilidad de la respuesta rechazada se hunde, la de la "
                       "preferida sube un poco, y la pérdida cae de cero coma sesenta y nueve a cero "
                       "coma cero cuatro.")
        self.play(Create(ax), FadeIn(xl), FadeIn(yl), FadeIn(xt), FadeIn(yt), FadeIn(leg), FadeIn(tabla_t))
        t1 = VGroup(linea("log_e", n1), linea("log_r", n1, color=RIESGO),
                    puntos("log_e", 0, n1, OK), puntos("log_r", 0, n1, RIESGO))
        self.play(Create(t1[0]), Create(t1[1]), FadeIn(t1[2]), FadeIn(t1[3]),
                  LaggedStart(*[FadeIn(filas[k]) for k in range(n1 + 1)], lag_ratio=0.3), run_time=2.0)
        self.esperar_voz()
        ult = len(H) - 1
        self.decir(f"Si seguimos, la pérdida ya es casi 0, pero la preferida también cae\n"
                   f"(hasta {H[ult]['log_e']:.0f}). DPO solo vigila la diferencia entre las dos.",
                   voz="Pero si seguimos, pasa algo curioso: la pérdida ya es casi cero, y aun así la "
                       "respuesta preferida también empieza a caer, hasta menos cuarenta. DPO solo "
                       "vigila la diferencia entre las dos, no que la buena siga siendo probable.")
        t2 = VGroup(linea("log_e", ult, n1), linea("log_r", ult, n1, color=RIESGO),
                    puntos("log_e", n1 + 1, ult, OK), puntos("log_r", n1 + 1, ult, RIESGO))
        self.play(Create(t2[0]), Create(t2[1]), FadeIn(t2[2]), FadeIn(t2[3]),
                  LaggedStart(*[FadeIn(filas[k]) for k in range(n1 + 1, len(H))], lag_ratio=0.3), run_time=2.0)
        self.esperar_voz()
        self.narrar("Con un solo par y pocos pasos se sobreajusta enseguida. En la práctica:\n"
                    "muchos pares, β moderado, pocas épocas y vigilar también la preferida.",
                    voz="Con un solo par y una tasa de aprendizaje alta, se sobreajusta enseguida. En "
                        "la práctica se usan muchos pares, un beta moderado, pocas épocas, y se vigila "
                        "también la probabilidad de la respuesta preferida, no solo la pérdida.")
        self.limpiar(cab, ax, xl, yl, xt, yt, leg, tabla_t, filas, t1, t2)
