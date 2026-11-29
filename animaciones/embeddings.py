"""
Animación de un modelo de embeddings, para bloque1/01c-embeddings.qmd.
Versión «para ver» de la demo demos/embeddings.qmd.

Tres partes:
  1. De frase a vector: tokens, vector de entrada de cada token (tabla fija),
     12 capas de Transformer que lo vuelven contextual, mean pooling y
     normalización. Con «banco»: mismo vector de entrada en dos frases,
     estados contextuales distintos.
  2. Cómo aprende: la matriz pregunta-respuesta del ejemplo contrastivo de 01c
     y una simulación de juguete en 2D de la pérdida contrastiva.
  3. Qué mide: la frase negada queda lejos de la paráfrasis, pero mucho más
     cerca que una frase sin relación (caso 1 de 01c).

Todo sale de scripts/build_embedding_anim_data.py (modelo
paraphrase-multilingual-MiniLM-L12-v2) y se lee de datos_embeddings.json.
Los vectores se dibujan con sus 8 primeras dimensiones de 384. La simulación
2D mueve puntos libres con la pérdida real; no es el modelo.

Render (desde la raíz del proyecto):
    .venv/bin/manim -qm animaciones/embeddings.py Embeddings
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from comun import *  # noqa: E402,F401,F403

D = json.loads((Path(__file__).resolve().parent / "datos_embeddings.json").read_text())
GRIS = "#c5ccd3"
LADO = 0.28
X_TABLA = -1.4
COLORES_PAR = [CLARO, FOCO, OK, "#8e5cb5"]


def color_valor(v, escala):
    t = max(-1.0, min(1.0, v / escala))
    base = ManimColor("#ffffff")
    return base.interpolate(ManimColor(PROC if t >= 0 else FOCO), abs(t))


def columna(valores, escala):
    """Vector dibujado como columna de celdas (azul +, naranja -)."""
    g = VGroup(*[Square(side_length=LADO, stroke_color=GRIS, stroke_width=0.8)
                 .set_fill(color_valor(v, escala), opacity=1) for v in valores])
    return g.arrange(DOWN, buff=0)


def recolorear(col, valores, escala):
    return [c.animate.set_fill(color_valor(v, escala), opacity=1) for c, v in zip(col, valores)]


def bonito(tok):
    if tok in ("<s>", "</s>"):
        return tok
    return tok.replace("▁", "")


def escala_de(m):
    return float(np.abs(np.array(m)).max())


def miles(n):
    return f"{n:,}".replace(",", " ")


# Guion de la voz en off. El pie en pantalla resume la idea; la voz la explica
# con más calma, como lo contaría un profesor. Cada clave corresponde a un pie,
# en orden.
NARRACION = {
    "tokens": (
        "Vamos a seguir, paso a paso, cómo un modelo de embeddings convierte una frase en un "
        "vector. Partimos de una pregunta típica de un banco: cómo bloqueo mi tarjeta si la "
        "pierdo. Lo primero es el tokenizador, que la parte en trozos. Bloqueo queda en "
        "bloque más o, y pierdo en pierd más o. Además, se añaden dos marcas especiales, "
        "una al principio y otra al final."
    ),
    "ids": (
        "Cada token tiene asignado un número fijo, su identificador, dentro de un vocabulario "
        "de unos doscientos cincuenta mil tokens. Fíjate en que las dos oes tienen el mismo "
        "identificador, el treinta y uno: para el tokenizador son exactamente el mismo token."
    ),
    "tabla": (
        "El modelo guarda una tabla enorme, la tabla de embeddings. Tiene una fila por cada "
        "token del vocabulario, es decir, doscientas cincuenta mil filas, y trescientas "
        "ochenta y cuatro columnas. Aquí solo vemos unas pocas filas y ocho columnas, "
        "porque si no, no cabría."
    ),
    "leer": (
        "Y convertir un token en vector es tan simple como leer su fila. Aquí no se calcula "
        "nada: es una consulta a la tabla, igual que buscar una clave en un diccionario de "
        "Python."
    ),
    "dos_o": (
        "Las dos oes leen la misma fila, aunque una venga de bloqueo y la otra de pierdo. "
        "Esto es importante: la tabla no sabe nada de la frase. Da el mismo vector para un "
        "token, aparezca en el texto que aparezca."
    ),
    "aprende": (
        "¿Y de dónde salen estos números? La tabla se aprende durante el entrenamiento, "
        "igual que el resto de pesos del modelo. Una vez entrenado, queda fija."
    ),
    "entrada": (
        "Hacemos lo mismo con los trece tokens, y ponemos cada vector en vertical. El azul "
        "indica valores positivos y el naranja, negativos. Y recuerda: hasta aquí, cada "
        "vector solo depende de su propio token, no de lo que tiene alrededor."
    ),
    "capas": (
        "Ahora los vectores pasan por el Transformer, con sus doce capas de atención. Las "
        "capas mezclan la información de toda la frase, y cada vector pasa a depender de sus "
        "vecinos. Es lo mismo que vimos con la atención: cada token mira a los demás."
    ),
    "pooling": (
        "Pero nosotros queremos un único vector para toda la frase, no trece. La forma más "
        "habitual de conseguirlo es hacer la media de todos ellos, lo que se llama mean "
        "pooling. Después se normaliza, para que tenga longitud uno. Y el resultado es un "
        "vector de trescientos ochenta y cuatro números que representa la frase entera."
    ),
    "banco_entrada": (
        "Veamos por qué es tan importante el paso por las capas. Tenemos la palabra banco en "
        "dos frases muy distintas: el banco aprobó la hipoteca, y el banco estaba junto al "
        "río. Antes de entrar al modelo, banco tiene exactamente el mismo vector en las dos, "
        "porque sale de la misma fila de la tabla. Su coseno es uno."
    ),
    "banco_salida": (
        "Pero a la salida ya no son iguales: el coseno baja a cero coma setenta y dos. El "
        "banco de la hipoteca y el banco del río se han separado, porque cada uno ha mirado "
        "a sus vecinos y ha recogido un significado distinto."
    ),
    "pares": (
        "Ahora la pregunta es cómo aprende el modelo a hacer esto bien. Se entrena con pares "
        "de pregunta y respuesta correcta. Aquí tienes el coseno real entre tres preguntas y "
        "tres respuestas de las preguntas frecuentes de un banco."
    ),
    "diagonal": (
        "La diagonal son los pares correctos: cada pregunta con su respuesta. Y lo bonito es "
        "que el resto de celdas salen gratis. Las respuestas de las otras preguntas del mismo "
        "lote sirven como ejemplos negativos, sin tener que buscarlos aparte."
    ),
    "perdida": (
        "La pérdida contrastiva premia que los valores de la diagonal suban y que el resto "
        "bajen. Y esto se repite con millones de pares, ajustando poco a poco los pesos del "
        "modelo."
    ),
    "sim_inicio": (
        "Para verlo de forma más intuitiva, aquí tienes una simulación en dos dimensiones con "
        "esa misma pérdida. Hay cuatro preguntas, los círculos, y sus respuestas, los "
        "cuadrados del mismo color. Al principio están colocadas al azar."
    ),
    "sim_fin": (
        "Mira lo que ocurre: cada pregunta se va acercando a su respuesta, y a la vez, los "
        "distintos pares se reparten por el espacio, alejándose unos de otros. La pérdida "
        "baja de dos coma cinco a casi cero."
    ),
    "sim_real": (
        "En un modelo real, claro, no se mueven puntos directamente. Lo que se ajusta son los "
        "pesos del modelo, y todo esto ocurre en trescientas ochenta y cuatro dimensiones y "
        "con millones de pares."
    ),
    "neg_esperado": (
        "Y para terminar, veamos qué es lo que mide realmente esta similitud. Comparamos la "
        "frase el banco aprobó la hipoteca con otras. Una frase sin ninguna relación, como "
        "mañana lloverá en Sevilla, queda casi en cero. Una paráfrasis, el banco concedió el "
        "préstamo hipotecario, queda muy cerca. Hasta aquí, todo lo esperado."
    ),
    "negacion": (
        "Pero ahora mira la frase negada: el banco no aprobó la hipoteca. Dice exactamente lo "
        "contrario, y aun así tiene una similitud de cero coma cincuenta y uno, porque "
        "comparte el tema. En la práctica, esto significa que si buscas si se aprobó la "
        "hipoteca, puedes acabar recuperando el documento que dice que no."
    ),
    "cierre": (
        "Tiene una explicación. El modelo aprendió con pares de frases que hablan de lo mismo. "
        "Así que lo que mide es de qué se habla, no si se afirma o se niega. Conviene tenerlo "
        "muy presente cuando lo uses para buscar."
    ),
}


class Embeddings(EscenaExplicada):

    # ---- La tabla de embeddings ------------------------------------------------
    def tabla_embeddings(self, escala, alto=0.36):
        """Unas filas reales de la tabla, con «⋮» donde se saltan filas."""
        filas = {}
        g = VGroup()
        y = 0.95
        previo = None
        for r in [r for r in D["tabla"] if r["token"] != "▁si"]:
            if previo is not None and r["id"] != previo + 1:
                pts = texto("⋮", size=18, color=SUAVE).move_to([-4.3, y - 0.08, 0])
                g.add(pts)
                y -= 0.18
            celdas = VGroup(*[Square(side_length=alto, stroke_color=GRIS, stroke_width=0.8)
                              .set_fill(color_valor(v, escala), opacity=1) for v in r["valores"]])
            celdas.arrange(RIGHT, buff=0).move_to([X_TABLA, y - alto / 2, 0])
            mas = texto("…", size=19, color=SUAVE).next_to(celdas, RIGHT, buff=0.12)
            lab_id = texto(miles(r["id"]), size=19, color=TINTA).next_to(celdas, LEFT, buff=1.3)
            tok = r["token"].replace("▁", "")
            lab_tok = texto(tok, size=19, color=SUAVE).next_to(celdas, LEFT, buff=0.15)
            fila = VGroup(lab_id, lab_tok, celdas, mas)
            g.add(fila)
            filas[r["id"]] = fila
            y -= alto + 0.02
            previo = r["id"]
        marco = SurroundingRectangle(VGroup(*[f[2] for f in filas.values()]), color=TINTA,
                                     buff=0.06, stroke_width=1.5)
        cab = texto("tabla de embeddings", size=24, color=TINTA).next_to(marco, RIGHT, buff=0.8).shift(UP * 1.0)
        dims = texto(f"{D['dim']} columnas →", size=20, color=SUAVE).next_to(cab, DOWN, buff=0.12).align_to(cab, LEFT)
        nfil = texto(f"{miles(D['vocab'])} filas ↓", size=20, color=SUAVE).next_to(dims, DOWN, buff=0.08).align_to(cab, LEFT)
        c_id = texto("ID", size=16, color=SUAVE).next_to(marco, UP, buff=0.08).match_x(list(filas.values())[0][0])
        c_tok = texto("token", size=16, color=SUAVE).next_to(marco, UP, buff=0.08).match_x(list(filas.values())[0][1])
        g.add(marco, cab, dims, nfil, c_id, c_tok)
        return g, filas

    def buscar(self, chips, ids, filas, indices, rotulo):
        """Del ID del token a su fila de la tabla, y la fila copiada a la derecha."""
        if getattr(self, "extra", None) is not None and len(self.extra):
            self.play(FadeOut(self.extra), self.fila_marcada.animate.set_color(TINTA), run_time=0.4)
        fila = filas[D["ids"][indices[0]]]
        marcos = VGroup(*[SurroundingRectangle(VGroup(chips[i], ids[i]), color=FOCO, buff=0.05)
                          for i in indices])
        viajeros = [ids[i].copy().set_color(FOCO) for i in indices]
        m_fila = SurroundingRectangle(fila, color=FOCO, buff=0.04)
        self.play(Create(marcos), run_time=0.5)
        self.play(*[v.animate.scale(1.15).move_to(fila[0]) for v in viajeros], run_time=1.0)
        self.play(*[FadeOut(v) for v in viajeros], fila[0].animate.set_color(FOCO), Create(m_fila), run_time=0.5)
        flechas = VGroup()
        copia = fila[2].copy()
        destino = copia.copy().scale(1.25).move_to([4.6, -1.6, 0])
        lab = texto(rotulo, size=18, color=FOCO).next_to(destino, UP, buff=0.15)
        lab.set_x(min(lab.get_x(), 6.9 - lab.width / 2))
        self.play(Transform(copia, destino), FadeIn(lab), run_time=1.0)
        self.extra = VGroup(marcos, flechas, m_fila, copia, lab)
        self.fila_marcada = fila[0]

    def construct(self):
        self.portada("Modelos de embeddings",
                     "¿Cómo se convierte una frase en un vector?",
                     "Bloque 1 · Embeddings",
                     voz="Modelos de embeddings. ¿Cómo se convierte una frase en un vector "
                         "de números, y qué mide ese vector?")
        self.contenido()
        self.cierre("Un embedding mide de qué se habla, no si se afirma o se niega.")

    def contenido(self):
        self.frase_a_vector()
        self.banco()
        self.contrastivo()
        self.simulacion()
        self.negacion()

    # ---- 1. De frase a vector ------------------------------------------------
    def frase_a_vector(self):
        self.titulo("Cómo un modelo de embeddings convierte una frase en un vector")
        frase = texto(D["frase"], size=28, color=TINTA).move_to([0, 2.75, 0])
        self.decir("Primero, el tokenizador parte la frase: «bloqueo» queda en «bloque» + «o»\n"
                   "y «pierdo» en «pierd» + «o». Se añaden dos marcas, <s> y </s>.",
                   voz=NARRACION["tokens"])
        self.play(FadeIn(frase))
        toks = D["tokens"]
        chips = VGroup()
        for t in toks:
            especial = t in ("<s>", "</s>")
            lab = texto(bonito(t), size=17, color=SUAVE if especial else "#ffffff")
            caja = RoundedRectangle(corner_radius=0.06, width=max(lab.width + 0.16, 0.5), height=0.4,
                                    fill_color="#ffffff" if especial else CLARO, fill_opacity=1,
                                    stroke_color=GRIS if especial else CLARO, stroke_width=1.2)
            chips.add(VGroup(caja, lab.move_to(caja)))
        chips.arrange(RIGHT, buff=0.12).move_to([0, 1.95, 0])
        self.play(ReplacementTransform(frase, chips), run_time=1.0)

        ids = VGroup(*[texto(str(i), size=15, color=SUAVE).next_to(c, DOWN, buff=0.12)
                       for c, i in zip(chips, D["ids"])])
        self.decir(f"Cada token tiene un número fijo, su ID, en un vocabulario de {miles(D['vocab'])}\n"
                   "tokens. Los dos «o» tienen el mismo ID: 31.",
                   voz=NARRACION["ids"])
        self.play(LaggedStart(*[FadeIn(i, shift=DOWN * 0.1) for i in ids], lag_ratio=0.05))

        esc_e = escala_de(D["entrada"] + [r["valores"] for r in D["tabla"]])
        tabla, filas = self.tabla_embeddings(esc_e)
        self.decir(f"El modelo guarda una tabla de embeddings: una fila por token del vocabulario\n"
                   f"({miles(D['vocab'])} filas) y {D['dim']} columnas. Aquí se ven unas pocas filas y 8 columnas.",
                   voz=NARRACION["tabla"])
        self.play(FadeIn(tabla), run_time=1.0)

        # Búsqueda de «tarjeta»: ID -> fila -> vector
        i_t = D["tokens"].index("▁tarjeta")
        self.decir("Convertir un token en vector es solo leer su fila. No se calcula nada:\n"
                   "es una consulta a la tabla, como un diccionario de Python.",
                   voz=NARRACION["leer"])
        self.buscar(chips, ids, filas, [i_t], "fila 111 109: el vector de «tarjeta»")
        i_o = [k for k, t in enumerate(D["tokens"]) if t == "o"]
        self.decir("Los dos «o» leen la misma fila, aunque uno venga de «bloqueo» y el otro de\n"
                   "«pierdo». La tabla no sabe nada de la frase: es igual en cualquier texto.",
                   voz=NARRACION["dos_o"])
        self.buscar(chips, ids, filas, i_o, "fila 31: el mismo vector para los dos «o»")
        self.pie("La tabla se aprende durante el entrenamiento, como el resto de pesos.\n"
                 "Después queda fija.",
                 voz=NARRACION["aprende"])
        self.play(FadeOut(tabla), FadeOut(self.extra), run_time=0.6)

        cols = VGroup(*[columna(v, esc_e).next_to(i, DOWN, buff=0.15) for i, v in zip(ids, D["entrada"])])
        rot_e = texto("vector de entrada: la fila de cada token, puesta en vertical", size=19, color=SUAVE)
        rot_e.next_to(cols, DOWN, buff=0.25)
        self.decir("Así con los 13 tokens. Azul, positivo; naranja, negativo.\n"
                   "Hasta aquí, cada vector solo depende de su token.",
                   voz=NARRACION["entrada"])
        self.play(LaggedStart(*[FadeIn(c, shift=DOWN * 0.15) for c in cols], lag_ratio=0.06), FadeIn(rot_e))

        caja = RoundedRectangle(corner_radius=0.12, width=cols.width + 0.5, height=cols.height + 0.4,
                                fill_color=PROC, fill_opacity=0.85, stroke_width=0).move_to(cols)
        rot_t = texto("Transformer: 12 capas de atención", size=24, color="#ffffff").move_to(caja)
        self.decir("Las capas de atención mezclan la información de toda la frase:\n"
                   "cada vector pasa a depender de sus vecinos (como en 01a).",
                   voz=NARRACION["capas"])
        self.play(FadeIn(caja), FadeIn(rot_t))
        esc_c = escala_de(D["contexto"])
        anims = []
        for col, v in zip(cols, D["contexto"]):
            anims += recolorear(col, v, esc_c)
        self.play(*anims, run_time=0.1)
        rot_c = texto("estado contextual: depende de toda la frase", size=19, color=SUAVE).move_to(rot_e)
        self.play(FadeOut(caja), FadeOut(rot_t), ReplacementTransform(rot_e, rot_c), run_time=1.2)

        media = columna(D["media"], escala_de(D["media"])).move_to([-1.2, cols.get_y(), 0])
        self.decir("Se promedian los vectores de todos los tokens y se normaliza.\n"
                   f"Resultado: un vector de {D['dim']} números para la frase entera.",
                   voz=NARRACION["pooling"])
        self.play(*[c.animate.move_to(media) for c in cols], FadeOut(rot_c), run_time=1.3)
        self.remove(*cols)
        self.add(media)
        rot_m = texto("mean pooling:\npromedio de los 13", size=19, color=TINTA).next_to(media, LEFT, buff=0.4)
        self.play(FadeIn(rot_m))
        final = columna(D["final"], escala_de(D["final"])).move_to([1.2, cols.get_y(), 0])
        fl = Arrow(media.get_right(), final.get_left(), buff=0.15, color=SUAVE, stroke_width=3)
        rot_n = texto("normalizar:\nlongitud 1", size=19, color=TINTA).next_to(fl, UP, buff=0.12)
        nums = texto("[" + ", ".join(f"{v:.3f}" for v in D["final"][:4]) + ", …]",
                     size=19, color=PROC).next_to(final, RIGHT, buff=0.35)
        self.play(GrowArrow(fl), FadeIn(rot_n), TransformFromCopy(media, final))
        self.play(FadeIn(nums))
        self.limpiar(chips, ids, media, rot_m, fl, rot_n, final, nums, self.titulo_actual)
        self.titulo_actual = None

    # ---- 1b. «banco» en dos contextos ---------------------------------------
    def banco(self):
        b = D["banco"]
        self.titulo("La misma palabra en dos frases")
        filas = VGroup()
        for k, f in enumerate(b["frases"]):
            t = MarkupText(f.replace("banco", f'<span foreground="{FOCO}" weight="bold">banco</span>'), font=F_TEXTO,
                           font_size=26, color=TINTA)
            filas.add(t)
        filas.arrange(DOWN, buff=1.3, aligned_edge=LEFT).move_to([-3.4, 0.3, 0])
        self.decir("Antes de entrar al modelo, «banco» tiene el mismo vector en las dos\n"
                   "frases: es una sola fila de la tabla. Coseno 1.",
                   voz=NARRACION["banco_entrada"])
        self.play(FadeIn(filas, lag_ratio=0.3))
        esc_e = escala_de(b["entrada"])
        esc_c = escala_de(b["contexto"])
        ent = VGroup(*[columna(v, esc_e).rotate(-PI / 2).scale(1.2).move_to([1.9, f.get_y(), 0])
                       for v, f in zip(b["entrada"], filas)])
        ctx = VGroup(*[columna(v, esc_c).rotate(-PI / 2).scale(1.2).move_to([5.0, f.get_y(), 0])
                       for v, f in zip(b["contexto"], filas)])
        cab_e = texto("vector de entrada", size=19, color=SUAVE).next_to(ent, UP, buff=0.3)
        cab_c = texto("estado contextual", size=19, color=SUAVE).next_to(ctx, UP, buff=0.3)
        cab_c.match_y(cab_e)
        self.play(FadeIn(ent), FadeIn(cab_e))
        cos_e = texto(f"coseno = {b['cos_entrada']:.2f}", size=22, color=TINTA).next_to(ent, DOWN, buff=0.3)
        cos_e.set_y(filas.get_y())
        self.play(FadeIn(cos_e))
        self.decir(f"A la salida ya no: coseno {b['cos_contexto']:.2f}. El «banco» de la hipoteca y el del río\n"
                   "se separan porque cada uno ha mirado a sus vecinos.",
                   voz=NARRACION["banco_salida"])
        self.play(FadeIn(ctx), FadeIn(cab_c))
        cos_c = texto(f"coseno = {b['cos_contexto']:.2f}", size=22, color=FOCO).set_y(filas.get_y()).match_x(ctx)
        self.play(FadeIn(cos_c))
        self.limpiar(filas, ent, ctx, cab_e, cab_c, cos_e, cos_c, self.titulo_actual)
        self.titulo_actual = None

    # ---- 2. Cómo aprende -----------------------------------------------------
    def contrastivo(self):
        c = D["contrastivo"]
        self.titulo("Cómo aprende: acercar lo que va junto, alejar el resto")
        cortas_q = ["¿Cómo bloqueo mi tarjeta?", "¿Cuánto cuesta una SEPA?", "¿Qué es el IBAN?"]
        cortas_r = ["tarjeta", "SEPA", "IBAN"]
        lado = 1.25
        x0, y0 = -0.4, 1.0
        celdas, nums = VGroup(), VGroup()
        for i in range(3):
            for j in range(3):
                v = c["S"][i][j]
                sq = Square(side_length=lado, stroke_color=GRIS, stroke_width=1)
                sq.set_fill(ManimColor("#ffffff").interpolate(ManimColor(PROC), v), opacity=1)
                sq.move_to([x0 + j * lado, y0 - i * lado, 0])
                celdas.add(sq)
                nums.add(texto(f"{v:.2f}", size=22, color="#ffffff" if v > 0.5 else TINTA).move_to(sq))
        lf = VGroup(*[texto(t, size=20, color=TINTA).next_to(celdas[3 * i], LEFT, buff=0.25)
                      for i, t in enumerate(cortas_q)])
        lc = VGroup(*[texto(t, size=18, color=TINTA).next_to(celdas[j], UP, buff=0.2)
                      for j, t in enumerate(cortas_r)])
        cab_f = VGroup()
        cab_c = texto("respuestas de la FAQ", size=18, color=SUAVE).next_to(lc, UP, buff=0.15)
        self.decir("Se entrena con pares (pregunta, respuesta correcta). Aquí, el coseno real\n"
                   "de tres preguntas con tres respuestas de la FAQ del banco.",
                   voz=NARRACION["pares"])
        self.play(FadeIn(lf), FadeIn(lc), FadeIn(cab_f), FadeIn(cab_c))
        self.play(FadeIn(celdas), FadeIn(nums))
        diag = VGroup(*[SurroundingRectangle(celdas[4 * i], color=OK, buff=0.02, stroke_width=4)
                        for i in range(3)])
        self.decir("La diagonal son los pares correctos. El resto de celdas son gratis:\n"
                   "las respuestas de las otras preguntas del lote hacen de ejemplos negativos.",
                   voz=NARRACION["diagonal"])
        self.play(Create(diag))
        self.pie("La pérdida contrastiva premia que la diagonal suba y el resto baje.\n"
                 "Se repite con millones de pares, ajustando los pesos del encoder.",
                 voz=NARRACION["perdida"])
        self.limpiar(celdas, nums, lf, lc, cab_f, cab_c, diag)

    def simulacion(self):
        sim = D["simulacion"]
        centro = np.array([-2.2, -0.05, 0])
        R = 1.8
        circ = Circle(radius=R, color=GRIS, stroke_width=1.5).move_to(centro)
        t = ValueTracker(0)

        def angulos(clave):
            x = t.get_value()
            i = min(int(x), len(sim) - 2)
            a = x - i
            return (1 - a) * np.array(sim[i][clave]) + a * np.array(sim[i + 1][clave])

        def punto(ang):
            return centro + R * np.array([np.cos(ang), np.sin(ang), 0])

        def dibujo():
            g = VGroup()
            aq, ar = angulos("q"), angulos("r")
            for k in range(len(aq)):
                pq, pr = punto(aq[k]), punto(ar[k])
                g.add(DashedLine(pq, pr, color=COLORES_PAR[k], stroke_width=2, dash_length=0.08))
                g.add(Dot(pq, radius=0.13, color=COLORES_PAR[k]))
                g.add(Square(side_length=0.22, color=COLORES_PAR[k], fill_opacity=1).move_to(pr))
            return g

        puntos = always_redraw(dibujo)
        ley = VGroup(
            VGroup(Dot(radius=0.1, color=TINTA), texto("pregunta", size=20, color=TINTA)).arrange(RIGHT, buff=0.2),
            VGroup(Square(side_length=0.18, color=TINTA, fill_opacity=1),
                   texto("su respuesta", size=20, color=TINTA)).arrange(RIGHT, buff=0.2),
            texto("mismo color = par correcto", size=20, color=SUAVE),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.22).move_to([3.4, 1.2, 0])

        def perdida_txt():
            x = t.get_value()
            i = min(int(round(x)), len(sim) - 1)
            return texto(f"pérdida: {sim[i]['perdida']:.2f}", size=28, color=PROC).move_to([3.4, -0.6, 0])

        perd = always_redraw(perdida_txt)
        aviso = texto("simulación de juguete en 2D", size=18, color=SUAVE).next_to(circ, DOWN, buff=0.2)
        self.decir("Una simulación en 2D con la misma pérdida: cuatro preguntas y sus\n"
                   "respuestas, colocadas al azar al principio.",
                   voz=NARRACION["sim_inicio"])
        self.play(Create(circ), FadeIn(puntos), FadeIn(ley), FadeIn(perd), FadeIn(aviso))
        self.decir("Cada pregunta se acerca a su respuesta y los pares se reparten por el\n"
                   f"espacio, lejos unos de otros. La pérdida baja de {sim[0]['perdida']:.2f} a {sim[-1]['perdida']:.2f}.",
                   voz=NARRACION["sim_fin"])
        self.play(t.animate.set_value(len(sim) - 1), run_time=7, rate_func=linear)
        self.pie("En un modelo real no se mueven los puntos: se ajustan los pesos del\n"
                 "encoder, en 384 dimensiones y con millones de pares.",
                 voz=NARRACION["sim_real"])
        self.limpiar(circ, puntos, ley, perd, aviso, self.titulo_actual)
        self.titulo_actual = None

    # ---- 3. Qué mide ---------------------------------------------------------
    def negacion(self):
        n = D["negacion"]
        self.titulo("Qué aprende: de qué se habla, no qué se afirma")
        base = texto(f"«{n['base']}»", size=26, color=FOCO).move_to([0, 2.2, 0])
        eje = NumberLine(x_range=[0, 1, 0.25], length=11, color=TINTA, include_numbers=True,
                         font_size=24, decimal_number_config={"num_decimal_places": 2, "color": TINTA})
        eje.move_to([0, -0.7, 0])
        rot = texto("similitud con la frase de arriba", size=20, color=SUAVE).next_to(eje, DOWN, buff=0.55)
        self.decir("Una frase sin relación queda casi a 0. La paráfrasis («concedió el préstamo\n"
                   "hipotecario»), muy cerca. Hasta aquí, lo esperado.",
                   voz=NARRACION["neg_esperado"])
        self.play(FadeIn(base), Create(eje), FadeIn(rot))
        colores = [RIESGO, OK, SUAVE]
        alturas = [1.35, 0.55, 0.55]
        marcas = VGroup()
        for f, v, col, h in zip(n["otras"], n["cos"], colores, alturas):
            p = eje.n2p(v)
            d = Dot(p, radius=0.11, color=col)
            lab = VGroup(texto(f, size=20, color=col), texto(f"{v:.2f}", size=20, color=col)).arrange(DOWN, buff=0.08)
            lab.move_to(p + UP * h)
            lab.set_x(min(max(lab.get_x(), -6.9 + lab.width / 2), 6.9 - lab.width / 2))
            ln = Line(p, lab.get_bottom() + DOWN * 0.05, color=col, stroke_width=1.5)
            marcas.add(VGroup(d, ln, lab))
        orden = [2, 1, 0]
        for k in orden[:2]:
            self.play(FadeIn(marcas[k]))
        self.decir(f"La frase negada dice lo contrario y aun así queda en {n['cos'][0]:.2f}: comparte el tema.\n"
                   "Una búsqueda sobre si se aprobó puede devolver la que dice que no.",
                   voz=NARRACION["negacion"])
        self.play(FadeIn(marcas[0]))
        self.play(Indicate(marcas[0][2], color=RIESGO))
        self.narrar("El modelo aprendió de pares que hablan de lo mismo. Por eso mide\n"
                    "de qué se habla, no si se afirma o se niega.",
                    voz=NARRACION["cierre"])
