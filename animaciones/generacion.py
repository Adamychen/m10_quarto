"""
Animación de la generación autorregresiva, para bloque1/01b-llms.qmd.
Continúa a atencion_mascara.py: si cada token solo puede mirar hacia atrás,
el texto se genera de uno en uno.

Tres partes:
  1. Generar es un bucle: el modelo lee toda la secuencia, da probabilidades
     para el siguiente token, se elige uno, se añade y se repite hasta <eos>.
  2. Caché KV: sin caché, cada pasada recalcula todos los tokens anteriores;
     con caché, solo el nuevo. Prefill frente a decode.
  3. Lo escrito no se borra: un token poco probable elegido al muestrear
     («Sídney», 30 %) arrastra el resto, que sigue con mucha confianza.

Probabilidades ilustrativas, elegidas a mano: no salen de un modelo real.

Render (desde la raíz del proyecto):
    .venv/bin/manim -qm animaciones/generacion.py GeneracionAutorregresiva
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from comun import *  # noqa: E402,F401,F403

AMARILLO = "#FFD43B"
GRIS = "#c5ccd3"
CACHE = "#dbe7f3"    # celdas reutilizadas de la caché

PROMPT = ["La", "capital", "de", "Australia", "es"]

# Pasadas de la parte 1: candidatas y probabilidades (ilustrativas)
PASADAS = [
    [("Canberra", 0.55), ("Sídney", 0.30), ("Melbourne", 0.08), ("una", 0.04)],
    [(".", 0.62), (",", 0.31), ("y", 0.04), ("desde", 0.02)],
    [("<eos>", 0.91), ("Es", 0.04), ("Su", 0.02), ("La", 0.01)],
]

# Parte 3: se muestrea «Sídney» y el modelo continúa con lo que ya ha escrito
DESVIO = [("Sídney", 0.30), (",", 0.50), ("famosa", 0.35), ("por", 0.92),
          ("su", 0.88), ("ópera", 0.81), (".", 0.90)]

# Parte 2: ejemplo de tamaño realista para el pie
N_PROMPT, N_RESP = 1000, 500

# ---------- Geometría ----------
Y_SEQ = 2.15
X_SEQ = -6.4
X_LAB, X_BAR, ANCHO_BAR = 0.6, 2.3, 3.4
Y_BARRAS = [0.85, 0.2, -0.45, -1.1]
LLM_POS = np.array([-3.6, -0.15, 0])


def miles(n):
    return f"{n:,}".replace(",", " ")


def visible(t):
    """La puntuación sola apenas se ve en un rótulo: se muestra entre comillas."""
    return f"«{t}»" if t in (".", ",") else t


def ficha(t, fondo, tinta="#ffffff", borde=None, size=24):
    """Token como etiqueta con fondo."""
    lab = texto(t, size=size, color=tinta)
    caja = RoundedRectangle(corner_radius=0.08, width=max(lab.width + 0.3, 0.5),
                            height=0.55, fill_color=fondo, fill_opacity=1,
                            stroke_color=borde or fondo, stroke_width=2)
    lab.move_to(caja)
    return VGroup(caja, lab)


def fila_tokens(textos):
    g = VGroup(*[ficha(t, CLARO) for t in textos]).arrange(RIGHT, buff=0.12)
    g.move_to([X_SEQ, Y_SEQ, 0], aligned_edge=LEFT)
    return g


def colocar_al_final(seq, nueva):
    nueva.next_to(seq[-1], RIGHT, buff=0.12)
    return nueva


def barras(cands, elegido=0, color_elegido=OK):
    filas = VGroup()
    for k, (t, p) in enumerate(cands):
        y = Y_BARRAS[k]
        lab = texto(visible(t), size=24, color=TINTA).move_to([X_LAB, y, 0], aligned_edge=LEFT)
        bar = Rectangle(width=max(ANCHO_BAR * p, 0.03), height=0.4,
                        fill_color=PROC, fill_opacity=0.9, stroke_width=0)
        bar.move_to([X_BAR, y, 0], aligned_edge=LEFT)
        pct = texto(f"{round(100 * p)} %", size=22, color=PROC)
        pct.next_to(bar, RIGHT, buff=0.15)
        filas.add(VGroup(lab, bar, pct))
    return filas


# Guion de la voz en off. El pie en pantalla resume la idea; la voz la explica
# con más calma, como lo contaría un profesor. Cada clave corresponde a un pie,
# en orden.
NARRACION = {
    "prompt": (
        "Aquí tenemos un prompt: la capital de Australia es. Ya está troceado en tokens. "
        "Y lo primero que hay que entender es que el modelo no escribe la respuesta de golpe. "
        "Lo único que sabe hacer es calcular qué token debería venir a continuación."
    ),
    "probs": (
        "En cada pasada, el modelo devuelve una probabilidad para cada uno de los tokens de su "
        "vocabulario. Aquí solo enseñamos los cuatro más altos. Canberra tiene un cincuenta y "
        "cinco por ciento. Y de momento elegimos siempre el más probable."
    ),
    "anadir": (
        "El token elegido se añade al final de la secuencia, y la secuencia entera vuelve a "
        "entrar en el modelo. Otra pasada, otro token. Y así una y otra vez: por eso decimos "
        "que la generación es autorregresiva."
    ),
    "eos": (
        "¿Y cuándo para? Cuando el modelo elige un token especial de fin de secuencia, que "
        "solemos ver como eos. O bien cuando llega al límite máximo que le hayamos puesto, "
        "con el parámetro max tokens."
    ),
    "lento": (
        "Piensa en lo que esto significa: una respuesta de quinientos tokens son quinientas "
        "pasadas por el modelo, una detrás de otra, sin poder hacerlas a la vez. Por eso "
        "generar texto es bastante más lento, y también más caro, que leerlo."
    ),
    "tabla": (
        "Vamos a ver cómo se hace esto más eficiente. En esta tabla, cada fila es una pasada "
        "y cada columna, un token. Recuerda que, para la atención, cada token tiene que "
        "calcular su clave K y su valor V."
    ),
    "sin": (
        "Si lo hacemos de la forma más ingenua, en cada pasada se recalculan desde cero las K "
        "y las V de todos los tokens anteriores. Y eso es un desperdicio, porque esos tokens "
        "no han cambiado: sus K y V son exactamente las mismas que en la pasada anterior."
    ),
    "con": (
        "La solución es la caché KV. Las K y V que ya se han calculado se guardan en memoria "
        "y se reutilizan. Así, en cada pasada nueva solo hay que calcular las del último "
        "token que se ha añadido."
    ),
    "prefill": (
        "Esto divide la generación en dos fases. La primera se llama prefill: el prompt "
        "entero se procesa en una sola pasada, con todos los tokens en paralelo. Por eso es "
        "rápida, aunque el prompt sea largo."
    ),
    "decode": (
        "La segunda fase es el decode, donde se genera un token por pasada. Y aquí la caché "
        "marca una diferencia enorme. Con un prompt de mil tokens y una respuesta de "
        "quinientos, sin caché serían más de seiscientos mil cálculos; con ella, menos "
        "de mil quinientos."
    ),
    "memoria": (
        "Eso sí, nada es gratis. La caché ocupa memoria de la GPU, y crece con cada token "
        "que se genera. En la práctica, es lo que limita cuántas conversaciones puede atender "
        "un servidor a la vez."
    ),
    "temperatura": (
        "Volvamos a nuestra pregunta, pero ahora con temperatura. Con temperatura, el modelo "
        "no elige siempre el token más probable, sino que lo sortea según las probabilidades. "
        "Canberra saldría cincuenta y cinco de cada cien veces."
    ),
    "sidney": (
        "Pero esta vez, el sorteo da Sídney, que tenía un treinta por ciento. Y no es nada "
        "raro: ocurre casi una de cada tres veces."
    ),
    "sigue": (
        "A partir de aquí, el modelo sigue escribiendo a partir de lo que ya tiene. Sídney ya "
        "forma parte del contexto, y no hay forma de volver atrás. El modelo no borra; "
        "solo continúa."
    ),
    "seguro": (
        "Y fíjate en las probabilidades de los siguientes tokens: noventa y dos, ochenta y "
        "ocho, ochenta y uno por ciento. El modelo está muy seguro. Pero ojo: está seguro de "
        "que el texto es coherente, no de que sea verdad."
    ),
    "ramas": (
        "Así que la misma pregunta puede dar dos respuestas distintas. Muchas alucinaciones "
        "empiezan exactamente así: una rama poco probable que el modelo, después, continúa "
        "con total fluidez."
    ),
    "consejo": (
        "Por eso, cuando lo que te importa son datos y hechos, conviene usar una temperatura "
        "baja, basar las respuestas en documentos, por ejemplo con RAG, y comprobar siempre "
        "las fuentes."
    ),
}


class GeneracionAutorregresiva(EscenaExplicada):

    def construct(self):
        self.portada("Generación autorregresiva",
                     "¿Cómo escribe un LLM?",
                     "Bloque 1 · LLM e inferencia",
                     voz="Generación autorregresiva. ¿Cómo escribe un modelo de lenguaje "
                         "una respuesta? Un token cada vez.")
        self.contenido()
        self.cierre("Un LLM escribe token a token, y lo que ya ha escrito no lo borra.")

    def contenido(self):
        self.bucle()
        self.cache()
        self.desvio()

    # ---- 1. Generar es un bucle ---------------------------------------------
    def bucle(self):
        self.titulo("Un LLM escribe un token cada vez")
        seq = fila_tokens(PROMPT)
        llm = VGroup(
            RoundedRectangle(corner_radius=0.15, width=2.0, height=1.2,
                             fill_color=PROC, fill_opacity=1, stroke_width=0),
            texto("LLM", size=30, color="#ffffff"),
        ).move_to(LLM_POS)
        lee = Arrow([LLM_POS[0], Y_SEQ - 0.3, 0], llm.get_top(), buff=0.08,
                    color=SUAVE, stroke_width=3)
        da = Arrow(llm.get_right(), [X_LAB - 0.25, LLM_POS[1], 0], buff=0.12,
                   color=SUAVE, stroke_width=3)
        cab = texto("siguiente token", size=20, color=SUAVE).move_to([X_BAR + 0.6, 1.5, 0])

        self.decir("El prompt, ya troceado en tokens. El modelo no escribe la frase\n"
                   "de golpe: solo calcula qué token debería venir a continuación.",
                   voz=NARRACION["prompt"])
        self.play(FadeIn(seq, lag_ratio=0.15))
        self.play(FadeIn(llm), GrowArrow(lee))

        contador = None
        for n, cands in enumerate(PASADAS):
            if n == 0:
                self.decir("El resultado es una probabilidad para cada token del vocabulario\n"
                           "(aquí, solo las cuatro más altas). Se elige uno: el más probable.",
                           voz=NARRACION["probs"])
            elif n == len(PASADAS) - 1:
                self.decir("Se para al elegir un token especial de fin, <eos>, o al llegar\n"
                           "al límite que fija el parámetro max_tokens.",
                           voz=NARRACION["eos"])
            nuevo_cont = texto(f"pasada {n + 1}", size=22, color=PROC).next_to(llm, DOWN, buff=0.25)
            self.play(Indicate(seq, color=PROC, scale_factor=1.04),
                      FadeIn(nuevo_cont) if contador is None
                      else ReplacementTransform(contador, nuevo_cont), run_time=0.8)
            contador = nuevo_cont
            filas = barras(cands)
            extra = [GrowArrow(da), FadeIn(cab)] if n == 0 else []
            self.play(*extra, *[FadeIn(f[0]) for f in filas],
                      *[GrowFromEdge(f[1], LEFT) for f in filas],
                      *[FadeIn(f[2]) for f in filas], run_time=0.9)
            marco = SurroundingRectangle(filas[0], color=OK, buff=0.1)
            self.play(Create(marco), run_time=0.5)
            fin = cands[0][0] == "<eos>"
            nueva = ficha(cands[0][0], RIESGO if fin else AMARILLO, tinta="#ffffff" if fin else "#000000")
            colocar_al_final(seq, nueva)
            if n == 0:
                self.decir("El token elegido se añade al final y la secuencia completa\n"
                           "vuelve a entrar en el modelo. Otra pasada, otro token.",
                           voz=NARRACION["anadir"])
            self.play(ReplacementTransform(filas[0][0].copy(), nueva), run_time=0.9)
            self.remove(nueva)  # pasa a formar parte de seq, no suelto en la escena
            seq.add(nueva)
            self.play(FadeOut(filas), FadeOut(marco), run_time=0.4)

        self.pie("Una respuesta de 500 tokens son 500 pasadas por el modelo, una detrás\n"
                 "de otra. Por eso generar es más lento (y más caro) que leer.",
                 voz=NARRACION["lento"])
        self.limpiar(seq, llm, lee, da, cab, contador, self.titulo_actual)
        self.titulo_actual = None

    # ---- 2. Caché KV ---------------------------------------------------------
    def cache(self):
        self.titulo("Caché KV: no repetir lo ya calculado")
        toks = PROMPT + ["Canberra", "."]
        n_t, lado_x, lado_y = len(toks), 1.15, 0.62
        x0, y0 = -3.0, 0.75
        cols = VGroup(*[texto(visible(t), size=19, color=FOCO if i >= len(PROMPT) else TINTA)
                        .move_to([x0 + i * lado_x, y0 + 0.65, 0]) for i, t in enumerate(toks)])
        filas_lab = VGroup(*[texto(f"pasada {p + 1}", size=20, color=TINTA)
                             .move_to([x0 - 1.55, y0 - p * lado_y, 0]) for p in range(3)])

        def celda(p, i, tipo):
            c = Rectangle(width=lado_x - 0.12, height=lado_y - 0.12, stroke_width=1.5)
            c.move_to([x0 + i * lado_x, y0 - p * lado_y, 0])
            if tipo == "calcula":
                c.set_fill(PROC, opacity=1).set_stroke(PROC)
            else:  # reutiliza
                c.set_fill(CACHE, opacity=1).set_stroke(CLARO)
            return c

        n_vistos = [len(PROMPT) + p for p in range(3)]
        sin = VGroup(*[VGroup(*[celda(p, i, "calcula") for i in range(n_vistos[p])]) for p in range(3)])

        self.decir("Fila = una pasada; columna = un token. Para generar el token siguiente,\n"
                   "cada token calcula su clave K y su valor V para la atención.",
                   voz=NARRACION["tabla"])
        self.play(FadeIn(cols), FadeIn(filas_lab))
        cuenta_sin = texto(f"sin caché: {sum(n_vistos)} cálculos", size=24, color=PROC)
        cuenta_sin.move_to([x0 + 3 * lado_x, y0 - 3 * lado_y - 0.15, 0])
        self.decir("Sin caché, cada pasada recalcula desde el principio las K y V de\n"
                   "todos los tokens anteriores, aunque no hayan cambiado.",
                   voz=NARRACION["sin"])
        for p in range(3):
            self.play(LaggedStart(*[FadeIn(c) for c in sin[p]], lag_ratio=0.08), run_time=0.8)
        self.play(FadeIn(cuenta_sin))

        con = VGroup(*[VGroup(*[celda(p, i, "calcula" if (p == 0 or i == n_vistos[p] - 1) else "reutiliza")
                                for i in range(n_vistos[p])]) for p in range(3)])
        cuenta_con = texto(f"con caché: {len(PROMPT) + 2} cálculos", size=24, color=OK)
        cuenta_con.move_to(cuenta_sin)
        self.decir("Con caché, las K y V ya calculadas se guardan y se reutilizan.\n"
                   "Cada pasada nueva solo calcula las del último token.",
                   voz=NARRACION["con"])
        self.play(*[Transform(a, b) for a, b in zip(sin, con)],
                  ReplacementTransform(cuenta_sin, cuenta_con), run_time=1.2)
        ley = VGroup(
            VGroup(Rectangle(width=0.35, height=0.25, fill_color=PROC, fill_opacity=1, stroke_width=0),
                   texto("se calcula", size=18, color=TINTA)).arrange(RIGHT, buff=0.15),
            VGroup(Rectangle(width=0.35, height=0.25, fill_color=CACHE, fill_opacity=1,
                             stroke_color=CLARO, stroke_width=1.5),
                   texto("se lee de la caché", size=18, color=TINTA)).arrange(RIGHT, buff=0.15),
        ).arrange(DOWN, aligned_edge=LEFT, buff=0.15).move_to([5.6, y0 - lado_y, 0])
        self.play(FadeIn(ley))

        def llave(p0, p1, rotulo, color):
            b = Brace(VGroup(*[filas_lab[p] for p in range(p0, p1 + 1)]), LEFT, color=color, buff=0.15)
            t = texto(rotulo, size=20, color=color).next_to(b, LEFT, buff=0.12)
            return VGroup(b, t)

        pre = llave(0, 0, "prefill", PROC)
        dec = llave(1, 2, "decode", FOCO)
        self.decir("Prefill: el prompt entero se procesa en una sola pasada, en paralelo.\n"
                   "Es rápido aunque sea largo.",
                   voz=NARRACION["prefill"])
        self.play(FadeIn(pre))
        sin_total = sum(range(N_PROMPT, N_PROMPT + N_RESP))
        con_total = N_PROMPT + N_RESP - 1
        self.decir(f"Decode: un token por pasada. Con un prompt de {miles(N_PROMPT)} tokens y {N_RESP} de\n"
                   f"respuesta, {miles(sin_total)} cálculos sin caché frente a {miles(con_total)} con ella.",
                   voz=NARRACION["decode"])
        self.play(FadeIn(dec))
        self.pie("A cambio, la caché ocupa memoria de la GPU y crece con cada token:\n"
                 "es lo que limita cuántas conversaciones caben a la vez.",
                 voz=NARRACION["memoria"])
        self.limpiar(cols, filas_lab, sin, cuenta_con, ley, pre, dec, self.titulo_actual)
        self.titulo_actual = None

    # ---- 3. Lo escrito no se borra ------------------------------------------
    def desvio(self):
        self.titulo("Lo que ya está escrito no se borra")
        seq = fila_tokens(PROMPT)
        self.decir("Con temperatura no se elige siempre el más probable: se sortea\n"
                   "según las probabilidades. «Canberra» gana 55 de cada 100 veces.",
                   voz=NARRACION["temperatura"])
        self.play(FadeIn(seq))
        nota = texto("muestreo con temperatura 1", size=20, color=SUAVE).move_to([X_BAR + 0.6, 1.5, 0])
        filas = barras(PASADAS[0])
        self.play(FadeIn(nota), *[FadeIn(f[0]) for f in filas],
                  *[GrowFromEdge(f[1], LEFT) for f in filas], *[FadeIn(f[2]) for f in filas])
        marco = SurroundingRectangle(filas[1], color=RIESGO, buff=0.1)
        self.decir("Pero esta vez sale «Sídney», con un 30 %. No es raro:\n"
                   "pasa casi una de cada tres veces.",
                   voz=NARRACION["sidney"])
        self.play(Create(marco))

        self.decir("A partir de ahí, el modelo continúa lo que tiene escrito. «Sídney»\n"
                   "ya es parte del contexto y no hay forma de volver atrás.",
                   voz=NARRACION["sigue"])
        probs = VGroup()
        for k, (t, p) in enumerate(DESVIO):
            color = RIESGO if k == 0 else AMARILLO
            nueva = ficha(t, color, tinta="#ffffff" if k == 0 else "#000000")
            colocar_al_final(seq, nueva)
            pr = texto(f"{round(100 * p)} %", size=18,
                       color=RIESGO if k == 0 else PROC).next_to(nueva, DOWN, buff=0.12)
            if k == 0:
                self.play(ReplacementTransform(filas[1][0].copy(), nueva), FadeIn(pr), run_time=0.9)
                self.play(FadeOut(filas), FadeOut(marco), FadeOut(nota), run_time=0.4)
            else:
                self.play(FadeIn(nueva, shift=LEFT * 0.2), FadeIn(pr), run_time=0.45)
            self.remove(nueva)  # pasa a formar parte de seq, no suelto en la escena
            seq.add(nueva)
            probs.add(pr)
        alta = SurroundingRectangle(VGroup(*probs[3:]), color=OK, buff=0.08)
        self.decir("Fíjate en las probabilidades: 92 %, 88 %, 81 %... El modelo está muy\n"
                   "seguro, pero de que el texto sea coherente, no de que sea verdad.",
                   voz=NARRACION["seguro"])
        self.play(Create(alta))
        self.esperar_voz()
        self.play(FadeOut(alta))

        # Rama correcta, debajo, para comparar
        bien = VGroup(*[ficha(t, CLARO) for t in PROMPT],
                      ficha("Canberra", OK), ficha(".", OK)).arrange(RIGHT, buff=0.12)
        bien.move_to([X_SEQ, -0.2, 0], aligned_edge=LEFT)
        t_bien = texto("55 de cada 100", size=20, color=OK).next_to(bien, RIGHT, buff=0.3)
        t_otro = texto("30 de cada 100", size=20, color=RIESGO)
        t_otro.next_to(seq, DOWN, buff=0.55).align_to(seq, LEFT)
        self.decir("La misma pregunta, dos respuestas posibles. Muchas alucinaciones\n"
                   "empiezan así: una rama poco probable que el modelo continúa con fluidez.",
                   voz=NARRACION["ramas"])
        self.play(FadeIn(bien), FadeIn(t_bien), FadeIn(t_otro))
        self.narrar("Por eso, para datos y hechos: temperatura baja, respuestas basadas\n"
                    "en documentos (RAG) y comprobar las fuentes.",
                    voz=NARRACION["consejo"])
