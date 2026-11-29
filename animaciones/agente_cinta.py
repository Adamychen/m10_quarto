"""
Animación de la memoria de un agente, para bloque2/02e-agentes.qmd.
Continúa a agente_tool_calling.py.

Idea intuitiva: el LLM no recuerda nada entre llamadas. Su memoria es la
conversación, una cinta que crece en cada vuelta del bucle y que el modelo
vuelve a leer entera en cada llamada. Por eso:
  1. Los tokens leídos por llamada crecen en línea recta y el total acumulado
     crece como el área de un triángulo (casi cuadrático).
  2. La cinta acaba chocando con la ventana de contexto.
  3. Tres salidas: recortar, resumir o delegar en subagentes.

Tamaños en tokens ilustrativos (elegidos a mano), no medidos en un modelo real.

Render (desde la raíz del proyecto):
    .venv/bin/manim -qm animaciones/agente_cinta.py AgenteCinta
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from comun import *  # noqa: E402,F401,F403

AMARILLO = "#FFD43B"
GRIS = "#c5ccd3"
RESUMEN = "#81c784"

# ---------- Tamaños ilustrativos (tokens) ----------
SISTEMA = 700        # system prompt + descripción de herramientas
USUARIO = 60
PETICION = 80        # JSON de la llamada a herramienta
OBS = [1100, 1600, 900, 2000, 1200, 1500, 1900]   # resultados de herramienta
VENTANA = 10_000
RESULTADO_SUB = 150  # lo que devuelve un subagente

# ---------- Geometría ----------
TOK_POR_U = 900                  # tokens por unidad de pantalla en la cinta
X0 = -6.4                        # inicio de la cinta
X_LIMITE = X0 + VENTANA / TOK_POR_U
Y_CINTA = 2.35
ALTO_CINTA = 0.5
MIN_ANCHO = 0.14

# Gráfico de barras: tokens que lee cada llamada
Y_BASE = -2.5
ALTO_MAX = 2.45
TOK_MAX = 12_000
X_BARRA0, PASO_BARRA, ANCHO_BARRA = -5.6, 0.85, 0.6

LLM_POS = np.array([-0.9, 1.0, 0])
TOOL_POS = np.array([2.3, 1.0, 0])


def miles(n):
    return f"{n:,}".replace(",", " ")


def bloque(tokens, color, etiqueta=None, tinta="#ffffff"):
    ancho = max(tokens / TOK_POR_U, MIN_ANCHO)
    r = Rectangle(width=ancho, height=ALTO_CINTA, fill_color=color,
                  fill_opacity=1, stroke_color=FONDO, stroke_width=1.5)
    g = VGroup(r)
    if etiqueta and ancho > 0.7:
        g.add(texto(etiqueta, size=15, color=tinta).move_to(r))
    g.tokens = tokens
    return g


class Cinta(VGroup):
    """Bloques colocados uno tras otro desde X0."""

    def __init__(self, y=Y_CINTA, **kw):
        super().__init__(**kw)
        self.y = y

    def fin(self):
        return X0 if len(self) == 0 else self[-1].get_right()[0]

    def tokens(self):
        return sum(b.tokens for b in self)

    def colocar(self, b):
        b.move_to([self.fin() + b.width / 2, self.y, 0])
        return b


def caja_rol(t, color, borde, ancho=2.0):
    r = RoundedRectangle(width=ancho, height=0.65, corner_radius=0.1,
                         fill_color=color, fill_opacity=1, stroke_color=borde,
                         stroke_width=2)
    return VGroup(r, texto(t, size=22, color="#ffffff", weight=BOLD).move_to(r))


# Guion de la voz en off. El pie en pantalla resume la idea; la voz la explica
# con más calma, como lo contaría un profesor. Cada clave corresponde a un pie,
# en orden.
NARRACION = {
    "memoria": (
        "Hay algo de los agentes que sorprende bastante al principio: el modelo no recuerda "
        "nada de una llamada a la siguiente. Su única memoria es la conversación, y tu código "
        "se la tiene que volver a enviar entera en cada vuelta. Podemos imaginarla como una "
        "cinta: empieza con el prompt de sistema, la descripción de las herramientas y la "
        "pregunta del usuario."
    ),
    "lee": (
        "Para dar cada paso, el modelo tiene que leer la cinta completa, de principio a fin. "
        "Y esa lectura no es gratis: cada token de la cinta cuenta como token de entrada, y "
        "se paga."
    ),
    "piezas": (
        "Cada vuelta del bucle añade dos piezas nuevas a la cinta: la petición que escribe el "
        "modelo, que suele ser corta, y el resultado de la herramienta, que muchas veces es "
        "bastante largo."
    ),
    "relee": (
        "En la segunda llamada, el modelo vuelve a leer todo lo anterior, incluida la primera "
        "vuelta entera. Y así en cada paso: aquí nada se lee una sola vez."
    ),
    "lineal": (
        "Si te fijas en las barras, los tokens que lee cada llamada van creciendo en línea "
        "recta, porque la cinta es cada vez más larga. Y el total que pagamos es la suma de "
        "todas, es decir, el área de todas las barras juntas."
    ),
    "medio": (
        "Y no es solo una cuestión de dinero. Con cintas muy largas, al modelo le cuesta más "
        "aprovechar la información que queda en medio. Tiende a fijarse más en el principio "
        "y en el final."
    ),
    "total": (
        "Al terminar, se han leído más de treinta y cinco mil tokens para una cinta que mide "
        "unos once mil quinientos. Es decir, se ha pagado tres veces lo que ocupa. Y cada "
        "vuelta extra encarece todas las que vienen detrás."
    ),
    "ventana": (
        "Pero además, la cinta no puede crecer sin límite. Este modelo tiene una ventana de "
        "contexto de diez mil tokens. Después de la séptima vuelta, la cinta ya no cabe, así "
        "que la siguiente llamada directamente fallaría."
    ),
    "recortar": (
        "¿Qué podemos hacer? Hay tres salidas. La primera es recortar: tiramos las vueltas "
        "más antiguas y nos quedamos solo con las últimas. Es lo más barato, pero el agente "
        "olvida todo lo que vio al principio."
    ),
    "resumir": (
        "La segunda es resumir: le pedimos al propio modelo que condense las vueltas antiguas "
        "en un resumen corto. Así se conserva lo esencial, aunque se pierde detalle, y además "
        "cuesta una llamada extra."
    ),
    "delegar": (
        "Y la tercera es delegar en subagentes. Cada subagente hace el trabajo pesado en su "
        "propia cinta, separada, y solo devuelve un resultado corto. Así, la cinta principal "
        "apenas crece."
    ),
    "cierre": (
        "La idea con la que quedarse es que diseñar un agente también es decidir qué entra "
        "en la cinta. Porque cada token que metes se vuelve a leer, y a pagar, en todas las "
        "vueltas siguientes."
    ),
}


class AgenteCinta(EscenaExplicada):
    def construct(self):
        self.portada("La memoria de un agente",
                     "¿Por qué cada vuelta cuesta más que la anterior?",
                     "Bloque 2 · Agentes, 2 de 3",
                     voz="La memoria de un agente. ¿Por qué cada vuelta del bucle "
                         "cuesta más que la anterior?")
        self.contenido()
        self.cierre("La memoria del agente es la conversación,\ny el modelo la relee entera en cada llamada.",
                    "los errores compuestos")

    def contenido(self):
        aviso = texto("Tokens ilustrativos", size=18, color=SUAVE)
        aviso.to_corner(UR, buff=0.25)

        # ---------- 1. La cinta ----------
        self.titulo("La memoria de un agente es una cinta")
        cinta = Cinta()
        self.cinta = cinta
        b_sis = bloque(SISTEMA, GRIS, "sistema", tinta=TINTA)
        b_usr = bloque(USUARIO, CLARO)
        for b in (b_sis, b_usr):
            cinta.add(cinta.colocar(b))
        self.decir("El LLM no recuerda nada entre llamadas. Su única memoria es\n"
                   "la conversación, que tu código le reenvía entera en cada vuelta.",
                   voz=NARRACION["memoria"])
        self.play(LaggedStart(*[FadeIn(b, shift=RIGHT * 0.2) for b in cinta],
                              lag_ratio=0.4), FadeIn(aviso), run_time=1)

        leyenda = VGroup(*[
            VGroup(Square(0.22, fill_color=c, fill_opacity=1, stroke_width=0),
                   texto(t, size=17, color=TINTA)).arrange(RIGHT, buff=0.1)
            for c, t in ((GRIS, "sistema + herramientas"), (CLARO, "usuario"),
                         (FOCO, "petición del modelo"),
                         (AMARILLO, "resultado de herramienta"))
        ]).arrange(RIGHT, buff=0.4).move_to([0, Y_CINTA - 0.6, 0])
        self.play(FadeIn(leyenda), run_time=0.6)

        llm = caja_rol("LLM", PROC, "#1e3a5f").move_to(LLM_POS)
        tool = caja_rol("herramienta", FOCO, "#9a3600", ancho=2.4).move_to(TOOL_POS)

        # Gráfico de barras
        eje = Line([X_BARRA0 - 0.55, Y_BASE, 0], [X_BARRA0 + 7 * PASO_BARRA, Y_BASE, 0],
                   color=SUAVE, stroke_width=2)
        eje_tit = texto("tokens que lee cada llamada", size=18, color=SUAVE)
        eje_tit.next_to(eje, UP, buff=0.05).align_to(eje, LEFT).shift(UP * 2.55)
        y_lim = Y_BASE + ALTO_MAX * VENTANA / TOK_MAX
        lim_graf = DashedLine([X_BARRA0 - 0.55, y_lim, 0],
                              [X_BARRA0 + 7 * PASO_BARRA + 0.55, y_lim, 0],
                              color=RIESGO, stroke_width=2, dash_length=0.12)
        lim_graf_tit = texto("ventana de contexto", size=16, color=RIESGO)
        lim_graf_tit.next_to(lim_graf, UP, buff=0.08).align_to(lim_graf, LEFT)

        total = ValueTracker(0)
        cont_tit = texto("tokens leídos en total", size=20, color=SUAVE)
        cont_tit.move_to([4.4, -0.6, 0])
        cont = always_redraw(lambda: texto(miles(int(round(total.get_value()))),
                                           size=44, color=PROC, weight=BOLD)
                             .next_to(cont_tit, DOWN, buff=0.15))
        tam_tit = texto("tamaño de la cinta", size=20, color=SUAVE)
        tam_tit.next_to(cont, DOWN, buff=0.35)
        tam = always_redraw(lambda: texto(miles(cinta.tokens()), size=30,
                                          color=TINTA, weight=BOLD)
                            .next_to(tam_tit, DOWN, buff=0.12))

        self.play(FadeIn(llm), FadeIn(tool), Create(eje), FadeIn(eje_tit),
                  FadeIn(cont_tit), FadeIn(cont), FadeIn(tam_tit), FadeIn(tam),
                  run_time=0.8)

        # ---------- 2. Vueltas del bucle ----------
        barras = VGroup()
        lentas = 2
        for k, obs in enumerate(OBS):
            rapido = k >= lentas
            if k == 0:
                self.decir("Para dar un paso, el modelo lee la cinta entera.\n"
                           "Esa lectura se paga: son tokens de entrada.",
                           voz=NARRACION["lee"])
            elif k == 1:
                self.decir("La segunda llamada vuelve a leer la primera vuelta entera.\n"
                           "Nada se lee una sola vez.",
                           voz=NARRACION["relee"])
            elif k == 3:
                self.decir("Los tokens por llamada crecen en línea recta.\n"
                           "El total acumulado es el área de todas las barras.",
                           voz=NARRACION["lineal"])
            elif k == 4:
                self.decir("Y no es solo coste: con cintas largas, al modelo le cuesta\n"
                           "más aprovechar lo que queda en medio.",
                           voz=NARRACION["medio"])
            leidos = cinta.tokens()
            self.leer(llm, rapido)
            barra = self.barra(k, leidos)
            etq = texto(miles(leidos), size=14, color=PROC).next_to(barra, UP, buff=0.05)
            self.play(GrowFromEdge(barra, DOWN), FadeIn(etq),
                      total.animate.increment_value(leidos),
                      run_time=0.4 if rapido else 0.8)
            barras.add(VGroup(barra, etq))

            pet = cinta.colocar(bloque(PETICION, FOCO))
            if k == 0:
                self.decir("Cada vuelta añade dos piezas a la cinta: la petición del\n"
                           "modelo y el resultado de la herramienta, a menudo largo.",
                           voz=NARRACION["piezas"])
            self.play(TransformFromCopy(llm[0], pet), run_time=0.35 if rapido else 0.7)
            cinta.add(pet)
            res = cinta.colocar(bloque(obs, AMARILLO, f"obs {k + 1}", tinta="#000000"))
            self.play(TransformFromCopy(tool[0], res), run_time=0.4 if rapido else 0.8)
            cinta.add(res)

        # Área bajo las barras = total acumulado
        n_total = int(round(total.get_value()))
        marco = SurroundingRectangle(barras, color=PROC, buff=0.12)
        self.decir(f"Se han leído {miles(n_total)} tokens para una cinta de "
                   f"{miles(cinta.tokens())}.\nCada vuelta extra encarece todas las "
                   "siguientes.",
                   voz=NARRACION["total"])
        self.play(Create(marco), Indicate(cont, color=PROC), run_time=0.8)
        self.esperar_voz()
        self.play(FadeOut(marco), run_time=0.3)

        # ---------- 3. La ventana de contexto ----------
        self.titulo("La cinta no puede crecer sin fin")
        lim_cinta = DashedLine([X_LIMITE, Y_CINTA + 0.5, 0], [X_LIMITE, Y_CINTA - 0.4, 0],
                               color=RIESGO, stroke_width=3, dash_length=0.1)
        self.decir(f"La ventana de este modelo es de {miles(VENTANA)} tokens. "
                   f"Tras la vuelta {len(OBS)},\nla cinta ya no cabe: "
                   "la siguiente llamada fallaría.",
                   voz=NARRACION["ventana"])
        self.play(Create(lim_cinta), Create(lim_graf), FadeIn(lim_graf_tit),
                  run_time=0.8)
        exceso = Rectangle(width=cinta.fin() - X_LIMITE, height=ALTO_CINTA + 0.1,
                           fill_color=RIESGO, fill_opacity=0.35, stroke_color=RIESGO,
                           stroke_width=2)
        exceso.move_to([(X_LIMITE + cinta.fin()) / 2, Y_CINTA, 0])
        self.play(FadeIn(exceso), run_time=0.6)
        siguiente = self.barra(len(OBS), cinta.tokens(), color=RIESGO)
        etq = texto("no cabe", size=16, color=RIESGO).next_to(siguiente, UP, buff=0.05)
        self.play(GrowFromEdge(siguiente, DOWN), FadeIn(etq), run_time=0.7)

        # ---------- 4. Tres salidas ----------
        self.titulo("Tres salidas: recortar, resumir o delegar")
        self.play(*[FadeOut(m) for m in (llm, tool, eje, eje_tit, lim_graf,
                                         lim_graf_tit, barras, siguiente, etq,
                                         cont_tit, cont, tam_tit, tam, leyenda,
                                         exceso)],
                  cinta.animate.set_opacity(0.35), run_time=0.7)

        filas_y = (0.75, -0.6, -1.95)
        guia = DashedLine([X_LIMITE, Y_CINTA + 0.5, 0], [X_LIMITE, filas_y[-1] - 0.4, 0],
                          color=RIESGO, stroke_width=2, dash_length=0.1)
        self.play(ReplacementTransform(lim_cinta, guia), run_time=0.5)

        ultimas = [(PETICION, OBS[-2]), (PETICION, OBS[-1])]
        base = [(SISTEMA, GRIS, "sistema", TINTA), (USUARIO, CLARO, None, "#ffffff")]

        def fila(y, piezas):
            c = Cinta(y=y)
            for tokens, color, etiq, tinta in piezas:
                c.add(c.colocar(bloque(tokens, color, etiq, tinta)))
            return c

        def cola():
            p = []
            for i, (pt, ot) in enumerate(ultimas):
                n = len(OBS) - 1 + i
                p += [(pt, FOCO, None, "#ffffff"),
                      (ot, AMARILLO, f"obs {n}", "#000000")]
            return p

        # a) Recortar
        recorte = fila(filas_y[0], base + cola())
        hueco = texto("…", size=30, color=SUAVE)
        # Separa las últimas vueltas para que se vea el corte
        recorte[2:].shift(RIGHT * 0.5)
        hueco.move_to([(recorte[1].get_right()[0] + recorte[2].get_left()[0]) / 2,
                       filas_y[0], 0])
        tit_a = self.titulo_fila("1. Recortar", recorte, recorte.tokens())
        self.decir("Recortar: se tiran las vueltas más antiguas y se queda lo último.\n"
                   "Es barato, pero el agente olvida lo que vio al principio.",
                   voz=NARRACION["recortar"])
        self.play(FadeIn(tit_a), LaggedStart(*[FadeIn(b) for b in recorte], lag_ratio=0.1),
                  FadeIn(hueco), run_time=1)

        # b) Resumir
        resumen = fila(filas_y[1], base + [(800, RESUMEN, "resumen", "#000000")] + cola())
        tit_b = self.titulo_fila("2. Resumir", resumen, resumen.tokens())
        self.decir("Resumir: el propio LLM condensa las vueltas antiguas en un resumen.\n"
                   "Conserva lo esencial, pero pierde detalle (y cuesta una llamada).",
                   voz=NARRACION["resumir"])
        self.play(FadeIn(tit_b), LaggedStart(*[FadeIn(b) for b in resumen], lag_ratio=0.1),
                  run_time=1)

        # c) Delegar
        piezas = list(base)
        for _ in OBS:
            piezas += [(PETICION, FOCO, None, "#ffffff"),
                       (RESULTADO_SUB, OK, None, "#ffffff")]
        delega = fila(filas_y[2], piezas)
        tit_c = self.titulo_fila("3. Delegar en subagentes", delega, delega.tokens())
        nota_c = texto("(el trabajo pesado ocurre en otras cintas)", size=17, color=SUAVE)
        nota_c.next_to(delega, RIGHT, buff=0.3)
        self.decir("Delegar: cada subagente trabaja con su propia cinta y solo devuelve\n"
                   "un resultado corto. La cinta principal apenas crece.",
                   voz=NARRACION["delegar"])
        self.play(FadeIn(tit_c), LaggedStart(*[FadeIn(b) for b in delega], lag_ratio=0.05),
                  run_time=1.2)
        self.play(FadeIn(nota_c), run_time=0.4)

        self.esperar_voz()
        self.play(FadeOut(cinta), run_time=0.5)
        self.narrar("Diseñar un agente también es decidir qué entra en la cinta:\n"
                    "cada token se vuelve a leer, y a pagar, en cada vuelta.",
                    voz=NARRACION["cierre"])

    # ---------- Ayudantes ----------
    def leer(self, llm, rapido):
        """Un foco recorre la cinta entera de izquierda a derecha."""
        ancho = self.cinta.fin() - X0
        foco = Rectangle(width=0.25, height=ALTO_CINTA + 0.16, fill_color=PROC,
                         fill_opacity=0.35, stroke_color=PROC, stroke_width=2)
        foco.move_to([X0 + 0.125, Y_CINTA, 0])
        self.add(foco)
        t = 0.35 + 0.06 * ancho if rapido else 0.6 + 0.12 * ancho
        self.play(foco.animate.stretch_to_fit_width(ancho + 0.1)
                  .move_to([X0 + ancho / 2, Y_CINTA, 0]),
                  run_time=t, rate_func=linear)
        self.play(FadeOut(foco), Indicate(llm, color=CLARO, scale_factor=1.08),
                  run_time=0.3 if rapido else 0.5)

    def barra(self, k, tokens, color=PROC):
        alto = ALTO_MAX * tokens / TOK_MAX
        r = Rectangle(width=ANCHO_BARRA, height=alto, fill_color=color,
                      fill_opacity=0.85, stroke_width=0)
        r.move_to([X_BARRA0 + k * PASO_BARRA, Y_BASE + alto / 2, 0])
        return r

    def titulo_fila(self, t, fila, tokens):
        g = VGroup(texto(t, size=19, color=TINTA, weight=BOLD),
                   texto(f"{miles(tokens)} tokens", size=17, color=SUAVE))
        g.arrange(RIGHT, buff=0.25)
        g.next_to(fila, UP, buff=0.1).align_to([X0, 0, 0], LEFT)
        return g
