"""
Animación del pipeline RAG, para bloque3/03b-rag-avanzado.qmd.

Hay muchas variantes de RAG (híbrido, multi-fuente, HyDE, RAG-Fusion,
re-ranking...), pero todas comparten el mismo esqueleto de cuatro piezas:
indexar, recuperar, aumentar y generar. La animación:

  1. Recorre el esqueleto con un RAG «naive» sobre seis fragmentos de las
     condiciones de un banco.
  2. Enseña el fallo típico: el fragmento con la respuesta queda en el
     puesto 4 y no entra en el top-3. El LLM responde con lo que le dan,
     cita un fragmento equivocado y se equivoca con total seguridad.
  3. Lo arregla con una variante concreta (re-ranking con cross-encoder).
  4. Termina con el mapa: cada variante cambia una pieza del esqueleto.

Puntuaciones ilustrativas, elegidas a mano: no salen de un modelo real.

Render (desde la raíz del proyecto):
    .venv/bin/manim -qm animaciones/rag.py RagEsqueleto
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ejemplo import EscenaConProgreso  # noqa: E402
from comun import *  # noqa: E402,F401,F403

AMARILLO = "#FFD43B"
GRIS = "#c5ccd3"

PREGUNTA = "¿Cuánto cuesta cancelar la hipoteca antes de tiempo?"

# id, texto, similitud del bi-encoder (ilustrativa), ángulo en el mapa
FRAGMENTOS = [
    ("F1", "La hipoteca tiene un plazo máximo de 30 años.", 0.71, 110),
    ("F2", "Cancelar la tarjeta de crédito no tiene coste.", 0.69, 20),
    ("F3", "La cuenta se cancela en cualquier oficina.", 0.66, -40),
    ("F4", "Amortizar antes de plazo tiene una comisión del 0.5 %.", 0.64, 200),
    ("F5", "El tipo de interés de la hipoteca es variable.", 0.60, 150),
    ("F6", "Las oficinas abren de 8:30 a 14:00.", 0.31, -110),
]
CORRECTO = "F4"
K = 3
K_CANDIDATOS = 5

# Guion de la voz en off. El pie en pantalla resume la idea; la voz la explica
# con más calma, como lo contaría un profesor. Cada clave corresponde a un pie, en orden.
NARRACION = {
    "variantes": (
        "Si buscas información sobre RAG, enseguida te encuentras con un montón de nombres: "
        "RAG híbrido, multi-fuente, HyDE, RAG-Fusion, re-ranking... Parece que cada semana sale "
        "uno nuevo. Pero no te agobies, porque en el fondo todos hacen exactamente lo mismo, "
        "en cuatro pasos."
    ),
    "esqueleto": (
        "Primero se indexan los documentos. Después, cuando llega una pregunta, se recuperan "
        "los fragmentos que parecen útiles. Esos fragmentos se añaden al prompt, que es lo que "
        "llamamos aumentar. Y por último, el modelo genera la respuesta. Vamos a verlo con la "
        "versión más sencilla posible, la que se suele llamar RAG naive."
    ),
    "trocear": (
        "Empezamos indexando. Un documento entero es demasiado largo para trabajar con él de "
        "golpe, así que se corta en trozos más pequeños, que llamamos fragmentos o chunks. "
        "En nuestro ejemplo son seis frases sacadas de las condiciones de un banco."
    ),
    "vectores": (
        "Cada fragmento pasa por un modelo de embeddings, que lo convierte en un vector, una "
        "lista de números que representa su significado. Esos vectores se guardan en una base "
        "de datos vectorial. Lo interesante es que las frases que hablan de cosas parecidas "
        "acaban cerca unas de otras en este espacio."
    ),
    "similitud": (
        "Ahora llega la pregunta del usuario: cuánto cuesta cancelar la hipoteca antes de "
        "tiempo. La pregunta pasa por el mismo modelo y se convierte también en un vector. "
        "Así podemos medir lo cerca que está de cada fragmento. Cuanto más cerca, mayor es "
        "la similitud, que es lo que ves en las barras."
    ),
    "topk": (
        "Pero al modelo no le pasamos todo. Nos quedamos solo con los tres fragmentos más "
        "parecidos, el famoso top-k, y el resto se descarta. Da igual lo útil que fuera: "
        "si no ha entrado en el corte, el modelo nunca lo va a ver."
    ),
    "problema": (
        "Y aquí está el problema. Fíjate en el fragmento cuatro: es el que tiene la respuesta, "
        "porque habla de amortizar antes de plazo, que es justo lo que pregunta el usuario. "
        "Pero el usuario ha dicho cancelar, no amortizar. Como las palabras no coinciden, "
        "su similitud sale un poco más baja, queda cuarto y se queda fuera del top tres."
    ),
    "aumentar": (
        "Pasamos al tercer paso, aumentar. Construimos el prompt: una instrucción que le pide "
        "al modelo responder solo con el contexto y citar la fuente, luego los tres fragmentos "
        "recuperados y, al final, la pregunta."
    ),
    "generar": (
        "El modelo hace exactamente lo que le hemos pedido: usa el contexto y cita su fuente, "
        "el fragmento dos. El problema es que ese fragmento habla de la tarjeta de crédito, "
        "no de la hipoteca. Así que la respuesta es falsa, pero suena convincente y además "
        "viene con su cita. Es el peor tipo de error, porque parece fundado."
    ),
    "culpa": (
        "Y ojo, que aquí el modelo no se ha equivocado. Ha respondido bien con la información "
        "que le dimos. El fallo estaba antes, en la recuperación, y el modelo no tiene forma "
        "de saberlo, porque nunca vio el fragmento correcto."
    ),
    "rerank_1": (
        "¿Cómo lo arreglamos? Sin tocar nada más, cambiamos una sola pieza: la recuperación. "
        "En lugar de quedarnos directamente con tres, primero traemos más candidatos, en este "
        "caso cinco, usando el mismo buscador rápido de antes."
    ),
    "rerank_2": (
        "Y ahora entra un segundo modelo, el cross-encoder. Es más lento, pero mucho más "
        "preciso, porque no compara vectores sueltos: lee la pregunta y cada fragmento juntos, "
        "como un todo, y les vuelve a poner nota."
    ),
    "rerank_3": (
        "El resultado cambia por completo. El fragmento cuatro sube al primer puesto, porque "
        "el cross-encoder sí entiende que amortizar antes de plazo es precisamente lo que el "
        "usuario quería decir con cancelar la hipoteca."
    ),
    "rerank_4": (
        "Fíjate en lo que ha cambiado: el modelo es el mismo y el prompt también. Lo único "
        "distinto es el contexto que le llega. Y con eso basta para que la respuesta sea "
        "correcta, una comisión del cero coma cinco por ciento, y para que la cita apunte "
        "al fragmento bueno."
    ),
    "mapa": (
        "Y esta es la idea con la que te tienes que quedar. Cada variante de RAG que vas a "
        "ver cambia una pieza concreta de este esqueleto. El chunking afecta a cómo se indexa; "
        "la búsqueda híbrida, HyDE o el re-ranking que acabamos de ver, a cómo se recupera; "
        "y así con el resto."
    ),
    "cierre": (
        "Por eso, cuando un RAG falle, no empieces cambiando de modelo. Primero averigua en "
        "qué pieza está el fallo. Y para eso hay que medir la recuperación por separado de "
        "la respuesta final, que es justo lo que veremos al hablar de evaluación."
    ),
}
# Puntuación del cross-encoder sobre los 5 candidatos (ilustrativa)
RERANK = {"F4": 0.93, "F1": 0.38, "F5": 0.22, "F2": 0.10, "F3": 0.05}

# ---------- Geometría ----------
MAPA_C = np.array([-4.3, -0.35, 0])
MAPA_W, MAPA_H = 3.6, 3.6
X_FILAS = -1.75
Y_FILA0, DY = 1.45, 0.62
ANCHO_BAR = 1.4


def ficha_id(fid, color=PROC):
    caja = RoundedRectangle(corner_radius=0.06, width=0.55, height=0.38,
                            fill_color=color, fill_opacity=1, stroke_width=0)
    t = texto(fid, size=18, color="#ffffff" if color != AMARILLO else "#000000").move_to(caja)
    return VGroup(caja, t)


def pos_mapa(score, ang):
    r = (1 - score) * 2.3 + 0.25
    a = np.deg2rad(ang)
    return MAPA_C + np.array([r * np.cos(a) * 0.75, r * np.sin(a) * 0.65, 0])


def fila(fid, txt, score, k, color_bar=PROC):
    y = Y_FILA0 - k * DY
    chip = ficha_id(fid).move_to([X_FILAS, y, 0])
    t = texto(txt, size=18, color=TINTA).next_to(chip, RIGHT, buff=0.2)
    bar = Rectangle(width=ANCHO_BAR * score, height=0.3, fill_color=color_bar,
                    fill_opacity=0.9, stroke_width=0)
    bar.move_to([5.15, y, 0], aligned_edge=LEFT)
    num_ = texto(f"{score:.2f}", size=19, color=color_bar).next_to(bar, RIGHT, buff=0.12)
    return VGroup(chip, t, bar, num_)


class RagEsqueleto(EscenaConProgreso):
    PASOS = [r"\text{1. Indexar}", r"\text{2. Recuperar}", r"\text{3. Aumentar}",
             r"\text{4. Generar}"]

    def construct(self):
        self.portada("El esqueleto de RAG",
                     "¿Qué comparten todas las variantes?",
                     "Bloque 3 · RAG avanzado",
                     voz="El esqueleto de RAG. Hay muchas variantes, pero ¿qué tienen "
                         "en común todas ellas?")
        self.contenido()
        self.cierre("Toda variante de RAG cambia una pieza del mismo esqueleto:\nindexar, recuperar, aumentar y generar.")

    def contenido(self):
        self.intro()
        self.decir("El documento se trocea en fragmentos (chunks). Aquí, seis frases\n"
                   "de las condiciones de un banco.",
                   voz=NARRACION["trocear"])
        self.play(FadeIn(self.crear_progreso()))
        self.paso(0)
        self.indexar()
        self.paso(1)
        self.recuperar()
        self.paso(2)
        self.aumentar()
        self.paso(3)
        self.generar()
        self.arreglo()
        self.mapa()

    # ---- 0. Planteamiento ----------------------------------------------------
    def intro(self):
        self.titulo("Muchos tipos de RAG, un mismo esqueleto")
        nombres = ["RAG naive", "híbrido", "multi-fuente", "HyDE",
                   "RAG-Fusion", "re-ranking", "Text-to-SQL"]
        nube = VGroup(*[texto(n, size=24, color=SUAVE) for n in nombres])
        nube.arrange_in_grid(rows=2, buff=(0.7, 0.5)).shift(UP * 0.4)
        self.decir("Hay muchas variantes de RAG y cada una tiene su nombre.\n"
                   "Pero todas hacen las mismas cuatro cosas.",
                   voz=NARRACION["variantes"])
        self.play(FadeIn(nube, lag_ratio=0.12))
        piezas = VGroup(*[ficha_texto(t) for t in
                          ["Indexar", "Recuperar", "Aumentar", "Generar"]]).arrange(RIGHT, buff=0.7)
        flechas = VGroup(*[Arrow(a.get_right(), b.get_left(), buff=0.1, color=SUAVE, stroke_width=3)
                           for a, b in zip(piezas[:-1], piezas[1:])])
        esqueleto = VGroup(piezas, flechas).shift(UP * 0.3)
        self.decir("Indexar los documentos, recuperar los fragmentos útiles, añadirlos\n"
                   "al prompt y generar. Primero, la versión más simple.",
                   voz=NARRACION["esqueleto"])
        self.play(FadeOut(nube), FadeIn(esqueleto, lag_ratio=0.2))
        self.limpiar(esqueleto, self.titulo_actual)
        self.titulo_actual = None

    # ---- 1. Indexar ----------------------------------------------------------
    def indexar(self):
        doc = VGroup(Rectangle(width=2.2, height=2.8, stroke_color=TINTA, stroke_width=2),
                     *[Line(LEFT * 0.8, RIGHT * 0.8, color=GRIS, stroke_width=3).shift(UP * (1 - 0.32 * i))
                       for i in range(7)])
        doc.move_to(MAPA_C)
        cab = texto("Condiciones del banco", size=20, color=TINTA).next_to(doc, UP, buff=0.15)
        self.play(FadeIn(doc), FadeIn(cab))

        self.filas = VGroup(*[fila(f, t, s, k) for k, (f, t, s, _) in enumerate(FRAGMENTOS)])
        self.play(LaggedStart(*[FadeIn(VGroup(r[0], r[1]), shift=RIGHT * 0.3) for r in self.filas],
                              lag_ratio=0.15), run_time=1.6)

        marco = Rectangle(width=MAPA_W, height=MAPA_H, stroke_color=GRIS, stroke_width=1.5).move_to(MAPA_C)
        rot = texto("espacio de embeddings", size=18, color=SUAVE).next_to(marco, DOWN, buff=0.12)
        self.puntos = VGroup()
        self.lab_puntos = VGroup()
        for f, _, s, ang in FRAGMENTOS:
            p = Dot(pos_mapa(s, ang), radius=0.09, color=PROC)
            self.puntos.add(p)
            self.lab_puntos.add(texto(f, size=16, color=PROC).next_to(p, UR, buff=0.04))
        self.decir("Cada fragmento se convierte en un vector y se guarda en la base\n"
                   "vectorial. Frases de significado parecido quedan cerca.",
                   voz=NARRACION["vectores"])
        self.play(FadeOut(doc), FadeOut(cab), Create(marco), FadeIn(rot))
        self.play(*[TransformFromCopy(r[0], p) for r, p in zip(self.filas, self.puntos)], run_time=1.2)
        self.play(FadeIn(self.lab_puntos))
        self.marco_mapa = VGroup(marco, rot)

    # ---- 2. Recuperar --------------------------------------------------------
    def recuperar(self):
        preg = texto(PREGUNTA, size=22, color=FOCO).move_to([X_FILAS + 3.3, 2.05, 0])
        self.decir("La pregunta también se convierte en vector. Se compara con todos\n"
                   "los fragmentos: cuanto más cerca, más similitud.",
                   voz=NARRACION["similitud"])
        self.play(self.filas.animate.shift(DOWN * 0.35), FadeIn(preg))
        q = Star(n=5, outer_radius=0.17, color=FOCO, fill_opacity=1).move_to(MAPA_C)
        self.play(TransformFromCopy(preg, q), run_time=0.9)
        circ = Circle(radius=0.3, color=FOCO, stroke_width=2).move_to(MAPA_C)
        self.play(circ.animate.scale(4.2).set_stroke(opacity=0.5), run_time=1.0)
        self.play(*[GrowFromEdge(r[2], LEFT) for r in self.filas],
                  *[FadeIn(r[3]) for r in self.filas])

        corte = DashedLine([X_FILAS - 0.4, 0, 0], [6.9, 0, 0], color=RIESGO, stroke_width=2.5)
        corte.set_y((self.filas[K - 1].get_y() + self.filas[K].get_y()) / 2)
        lab_k = texto(f"top-{K}", size=20, color=RIESGO).next_to(corte, LEFT, buff=0.12)
        self.decir(f"Solo los {K} más parecidos pasan al LLM. El resto se descarta,\n"
                   "por muy útil que sea.",
                   voz=NARRACION["topk"])
        self.play(Create(corte), FadeIn(lab_k))
        for r in self.filas[K:]:
            r.save_state()
        self.play(*[r.animate.set_opacity(0.35) for r in self.filas[K:]])
        fila4 = self.filas[3]
        m4 = SurroundingRectangle(fila4, color=RIESGO, buff=0.06)
        self.decir("Y aquí está el problema: la respuesta está en F4, que dice «amortizar\n"
                   "antes de plazo», no «cancelar». Queda cuarta, fuera del top-3.",
                   voz=NARRACION["problema"])
        self.play(fila4.animate.set_opacity(1), Create(m4))
        self.m4 = m4
        self.preg, self.q, self.circ, self.corte = preg, q, circ, VGroup(corte, lab_k)

    # ---- 3. Aumentar ---------------------------------------------------------
    def aumentar(self):
        self.limpiar(self.puntos, self.lab_puntos, self.marco_mapa, self.q, self.circ,
                     self.corte, self.filas[K:], self.m4)
        caja = RoundedRectangle(corner_radius=0.12, width=8.6, height=3.3,
                                stroke_color=PROC, stroke_width=2).move_to([0, -0.15, 0])
        enc = texto("prompt", size=20, color=PROC).next_to(caja, UP, buff=0.08).align_to(caja, LEFT)
        inst = texto("Responde solo con el contexto y cita el fragmento.", size=19, color=SUAVE)
        ctx = texto("Contexto:", size=20, color=TINTA)
        tops = VGroup(*[VGroup(r[0].copy(), r[1].copy()).arrange(RIGHT, buff=0.2) for r in self.filas[:K]])
        p2 = VGroup(texto("Pregunta:", size=20, color=TINTA), texto(PREGUNTA, size=19, color=FOCO)).arrange(RIGHT, buff=0.2)
        cuerpo = VGroup(inst, ctx, *tops, p2).arrange(DOWN, aligned_edge=LEFT, buff=0.16)
        cuerpo.move_to(caja).align_to(caja, LEFT).shift(RIGHT * 0.35)
        self.decir("Aumentar: los fragmentos recuperados se pegan en el prompt, junto\n"
                   "con la pregunta y la instrucción de usar solo ese contexto.",
                   voz=NARRACION["aumentar"])
        self.play(Create(caja), FadeIn(enc), FadeIn(inst), FadeIn(ctx))
        self.play(*[ReplacementTransform(VGroup(r[0], r[1]), t) for r, t in zip(self.filas[:K], tops)],
                  *[FadeOut(VGroup(r[2], r[3])) for r in self.filas[:K]],
                  ReplacementTransform(self.preg, p2), run_time=1.2)
        self.prompt = VGroup(caja, enc, cuerpo)

    # ---- 4. Generar ----------------------------------------------------------
    def generar(self):
        self.play(self.prompt.animate.scale(0.82).to_edge(LEFT, buff=0.4).shift(UP * 0.5))
        llm = VGroup(RoundedRectangle(corner_radius=0.15, width=1.5, height=1.0,
                                      fill_color=PROC, fill_opacity=1, stroke_width=0),
                     texto("LLM", size=26, color="#ffffff"))
        llm.next_to(self.prompt, RIGHT, buff=0.6)
        fl = Arrow(self.prompt.get_right(), llm.get_left(), buff=0.08, color=SUAVE, stroke_width=3)
        resp = VGroup(texto("«Cancelar no tiene coste [F2]».", size=24, color=RIESGO))
        resp.next_to(self.prompt, DOWN, buff=0.45).set_x(0)
        self.decir("El LLM obedece: usa el contexto y cita la fuente. Pero F2 habla de\n"
                   "la tarjeta, no de la hipoteca. La respuesta es falsa y parece fundada.",
                   voz=NARRACION["generar"])
        self.play(GrowArrow(fl), FadeIn(llm))
        self.play(Write(resp), run_time=1.2)
        self.pie("El modelo no ha fallado: ha respondido con lo que le dieron.\n"
                 "El fallo está en la recuperación, y el LLM no puede verlo.",
                 voz=NARRACION["culpa"])
        self.limpiar(self.prompt, llm, fl, resp)

    # ---- 5. Una variante: re-ranking ----------------------------------------
    def arreglo(self):
        self.titulo_actual = None
        self.paso(1)
        rot = texto("Una variante: re-ranking con cross-encoder", size=26, color=FOCO)
        rot.next_to(self.chips, DOWN, buff=0.5)
        self.decir(f"Se cambia una sola pieza, la de recuperar: primero se traen más\n"
                   f"candidatos ({K_CANDIDATOS}) con el buscador rápido...",
                   voz=NARRACION["rerank_1"])
        self.play(FadeIn(rot))
        filas = VGroup(*[fila(f, t, s, k) for k, (f, t, s, _) in enumerate(FRAGMENTOS[:K_CANDIDATOS])])
        filas.shift(DOWN * 0.55 + LEFT * 2.0)
        self.play(FadeIn(filas, lag_ratio=0.1))

        # El cross-encoder lee pregunta + fragmento juntos y puntúa de nuevo
        nuevas = []
        for k, (f, t, s, _) in enumerate(FRAGMENTOS[:K_CANDIDATOS]):
            r = filas[k]
            sc = RERANK[f]
            col = OK if f == CORRECTO else FOCO
            bar = Rectangle(width=ANCHO_BAR * sc, height=0.3, fill_color=col,
                            fill_opacity=0.9, stroke_width=0).move_to(r[2], aligned_edge=LEFT)
            n = texto(f"{sc:.2f}", size=19, color=col).next_to(bar, RIGHT, buff=0.12)
            nuevas.append((bar, n))
        self.decir("...y un segundo modelo, más lento y más preciso, lee cada pareja\n"
                   "pregunta-fragmento entera y vuelve a puntuar.",
                   voz=NARRACION["rerank_2"])
        self.play(*[Transform(filas[k][2], b) for k, (b, _) in enumerate(nuevas)],
                  *[Transform(filas[k][3], n) for k, (_, n) in enumerate(nuevas)], run_time=1.2)

        orden = sorted(range(K_CANDIDATOS), key=lambda k: -RERANK[FRAGMENTOS[k][0]])
        y_base = filas[0].get_y()
        self.decir("F4 sube al primer puesto: el cross-encoder entiende que «amortizar\n"
                   "antes de plazo» es justo lo que se pregunta.",
                   voz=NARRACION["rerank_3"])
        self.play(*[filas[k].animate.set_y(y_base - pos * DY) for pos, k in enumerate(orden)], run_time=1.2)
        corte = DashedLine(LEFT, RIGHT, color=OK, stroke_width=2.5)
        corte.put_start_and_end_on([filas.get_left()[0] - 0.3, 0, 0], [filas.get_right()[0] + 0.1, 0, 0])
        corte.set_y(y_base - (K - 0.5) * DY)
        self.play(Create(corte))
        m = SurroundingRectangle(filas[3], color=OK, buff=0.06)
        self.play(Create(m))
        resp = texto("«Amortizarla antes de plazo tiene una comisión del 0.5 % [F4]».",
                     size=22, color=OK).next_to(filas, DOWN, buff=0.4)
        self.decir("Mismo LLM, mismo prompt, otro contexto: ahora la respuesta es\n"
                   "correcta y la cita apunta al fragmento bueno.",
                   voz=NARRACION["rerank_4"])
        self.play(Write(resp), run_time=1.2)
        self.limpiar(rot, filas, corte, m, resp)

    # ---- 6. El mapa de variantes --------------------------------------------
    def mapa(self):
        variantes = [
            ["chunking", "multi-fuente", "(PDF + SQL)"],
            ["híbrida (BM25)", "HyDE, RAG-Fusion", "re-ranking"],
            ["plantilla", "citas"],
            ["grounding", "evaluación (RAGAS)"],
        ]
        cols = VGroup()
        for chip, vs in zip(self.chips, variantes):
            g = VGroup(*[texto(v, size=24, color=TINTA) for v in vs]).arrange(DOWN, buff=0.3)
            g.next_to(chip, DOWN, buff=1.2)
            cols.add(g)
        lineas = VGroup(*[Line(c.get_bottom() + DOWN * 0.1, g.get_top() + UP * 0.12,
                               color=GRIS, stroke_width=2) for c, g in zip(self.chips, cols)])
        self.decir("Cada variante de RAG cambia una pieza concreta del esqueleto.\n"
                   "El re-ranking que acabamos de ver va en «Recuperar».",
                   voz=NARRACION["mapa"])
        self.play(*[c.animate.set_color(TINTA) for c in self.chips], FadeOut(self.subrayado))
        self.play(LaggedStart(*[AnimationGroup(Create(l), FadeIn(g, shift=DOWN * 0.2))
                                for l, g in zip(lineas, cols)], lag_ratio=0.3), run_time=2.0)
        self.play(Indicate(cols[1][2], color=OK))
        self.narrar("Para mejorar un RAG, primero localiza en qué pieza falla.\n"
                    "Por eso se mide la recuperación por separado de la respuesta.",
                    voz=NARRACION["cierre"])


def ficha_texto(t):
    lab = texto(t, size=26, color="#ffffff")
    caja = RoundedRectangle(corner_radius=0.1, width=lab.width + 0.5, height=0.7,
                            fill_color=PROC, fill_opacity=1, stroke_width=0)
    return VGroup(caja, lab.move_to(caja))
