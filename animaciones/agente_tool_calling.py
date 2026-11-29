"""
Animación de tool calling, para bloque2/02e-agentes.qmd (@sec-tool-calling).

Idea intuitiva: el LLM no ejecuta nada. Solo lee texto y escribe texto.
Cuando «usa» una herramienta, lo que hace es escribir una petición en JSON;
es tu código (el runtime) quien la lee, la valida, ejecuta la función de
verdad y devuelve el resultado como un mensaje más de la conversación.
Al final: como el modelo solo pide, tu código puede decir que no.

Mismo ejemplo que el código de la sección: «¿Cuánto factura ACME Corp en
dólares?» con buscar_cliente y convertir_moneda (150 000 EUR × 1.08).

Render (desde la raíz del proyecto):
    .venv/bin/manim -qm animaciones/agente_tool_calling.py AgenteToolCalling
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from comun import *  # noqa: E402,F401,F403

AMARILLO = "#FFD43B"
MONO = "Menlo"

# Columna de la conversación (lo que se envía al LLM en cada llamada)
CONV_X, CONV_W = -4.35, 4.7
CONV_TOP, CONV_BOTTOM = 2.95, -2.55
MSG_H, MSG_GAP = 0.5, 0.1

LLM_POS = np.array([0.35, 1.75, 0])
RUN_POS = np.array([5.0, -0.55, 0])
NOTA_POS = np.array([0.6, -0.35, 0])


def codigo(t, size=17, color=TINTA):
    return Text(t, font=MONO, font_size=size, color=color, line_spacing=0.8)


def caja(ancho, alto, relleno, borde, opacidad=1.0):
    return RoundedRectangle(width=ancho, height=alto, corner_radius=0.12,
                            fill_color=relleno, fill_opacity=opacidad,
                            stroke_color=borde, stroke_width=2)


def mensaje(rol, contenido, relleno, tinta="#ffffff", borde=None):
    """Un mensaje de la conversación: rol en negrita y contenido en monoespaciada."""
    fondo = caja(CONV_W - 0.3, MSG_H, relleno, borde or relleno)
    r = Text(rol, font=MONO, font_size=15, color=tinta, weight=BOLD)
    c = codigo(contenido, size=15, color=tinta)
    linea = VGroup(r, c).arrange(RIGHT, buff=0.15)
    if linea.width > fondo.width - 0.25:
        linea.scale_to_fit_width(fondo.width - 0.25)
    linea.move_to(fondo).align_to(fondo, LEFT).shift(RIGHT * 0.12)
    return VGroup(fondo, linea)


def nota(lineas, color):
    """La petición JSON que escribe el modelo: un papel con texto, nada más."""
    t = codigo("\n".join(lineas), size=15, color=TINTA)
    fondo = caja(t.width + 0.4, t.height + 0.35, "#fff8ec", color)
    fondo.set_stroke(width=2.5)
    return VGroup(fondo, t.move_to(fondo))


# Guion de la voz en off. El pie en pantalla resume la idea; la voz la explica
# con más calma, como lo contaría un profesor. Cada clave corresponde a un pie,
# en orden.
NARRACION = {
    "manos": (
        "Cuando decimos que un agente usa herramientas, hay una pregunta que conviene tener "
        "muy clara: ¿quién ejecuta realmente esas herramientas? Empecemos por el modelo. Un "
        "LLM solo sabe hacer una cosa: leer texto y escribir texto. No tiene manos. No puede "
        "abrir una base de datos, ni llamar a una API por su cuenta."
    ),
    "herramientas": (
        "Las herramientas viven en tu programa. Son funciones de Python normales y "
        "corrientes, como buscar un cliente o convertir una moneda. Y quien las ejecuta es "
        "siempre tu código, nunca el modelo."
    ),
    "envia": (
        "Entonces, ¿qué recibe el modelo? Tu código le envía la conversación, en este caso "
        "una pregunta del usuario: cuánto factura ACME en dólares. Y junto a ella, una "
        "descripción de las herramientas disponibles. Eso es absolutamente todo lo que el "
        "modelo ve."
    ),
    "json": (
        "El modelo lee todo eso y decide que necesita buscar al cliente. Pero fíjate: no "
        "busca nada. Lo que hace es escribir una petición en formato JSON, con el nombre de "
        "la herramienta y sus argumentos. Es solo texto, exactamente igual que cualquier otra "
        "respuesta que escriba."
    ),
    "comprueba": (
        "Esa petición llega a tu código. Tu código la lee, comprueba que la herramienta "
        "existe y que los argumentos son válidos, y entonces sí, ejecuta la función de "
        "verdad."
    ),
    "resultado": (
        "El resultado vuelve a la conversación como un mensaje más. Y esto es clave: el "
        "modelo solo se entera de lo que queda escrito ahí. No ve lo que pasó dentro de la "
        "función, solo el texto que le devolvemos."
    ),
    "segunda": (
        "Y empieza la segunda vuelta. El modelo vuelve a leer la conversación entera, ve que "
        "ya tiene la facturación en euros y pide otra herramienta, la de convertir moneda. "
        "Tu código, de nuevo, la valida y la ejecuta."
    ),
    "final": (
        "Cuando el modelo ya no necesita pedir más herramientas, lo que escribe es la "
        "respuesta final para el usuario: ACME factura unos ciento sesenta y dos mil dólares "
        "al año. Y ese es el bucle completo de un agente."
    ),
    "peticion": (
        "Y como el modelo solo pide, tu código puede decir que no. Imagina que el usuario "
        "escribe: borra a ACME, ya no es cliente. El modelo pide una herramienta de borrar "
        "cliente, pero esa herramienta no está en la lista de permitidas, así que tu código "
        "la rechaza y devuelve un error. Una petición no es una acción. Es tu código el que "
        "decide qué herramientas existen, con qué permisos, y el que registra cada llamada."
    ),
    "dispone": (
        "Resumiendo: el modelo propone y tu código dispone. Y precisamente por eso, es en tu "
        "código donde se valida, se limita y se audita lo que hace un agente."
    ),
}


class AgenteToolCalling(EscenaExplicada):
    def construct(self):
        self.portada("Tool calling",
                     "¿Cómo usa un LLM una herramienta?",
                     "Bloque 2 · Agentes, 1 de 3",
                     voz="Tool calling. Un modelo de lenguaje solo escribe texto. "
                         "¿Cómo puede, entonces, usar una herramienta?")
        self.contenido()
        self.cierre("El LLM solo pide: tu código valida, ejecuta y devuelve el resultado.",
                    "la memoria de un agente")

    def contenido(self):
        self.n_msgs = 0

        # ---------- Escenario ----------
        panel = caja(CONV_W, CONV_TOP - CONV_BOTTOM, "#f4f6f8", SUAVE)
        panel.move_to([CONV_X, (CONV_TOP + CONV_BOTTOM) / 2, 0])
        panel_tit = texto("Conversación (messages)", size=19, color=SUAVE)
        panel_tit.next_to(panel.get_top(), DOWN, buff=0.15)
        self.panel = panel
        self.y0 = panel_tit.get_bottom()[1] - 0.15

        llm_caja = caja(2.7, 1.45, PROC, "#1e3a5f")
        llm_caja.move_to(LLM_POS)
        llm_txt = VGroup(texto("LLM", size=34, color="#ffffff", weight=BOLD),
                         texto("texto → texto", size=19, color="#dbe7f3"))
        llm_txt.arrange(DOWN, buff=0.1).move_to(llm_caja)
        llm = VGroup(llm_caja, llm_txt)

        run_caja = caja(3.5, 3.5, "#fdf1e7", FOCO)
        run_caja.move_to(RUN_POS)
        run_tit = texto("Tu código (runtime)", size=22, color=FOCO, weight=BOLD)
        run_tit.next_to(run_caja.get_top(), DOWN, buff=0.18)
        tools = VGroup(*[
            VGroup(caja(3.0, 0.45, "#ffffff", FOCO),
                   codigo(n, size=16, color=TINTA))
            for n in ("buscar_cliente()", "convertir_moneda()")
        ])
        for t in tools:
            t[1].move_to(t[0])
        tools.arrange(DOWN, buff=0.15).next_to(run_tit, DOWN, buff=0.25)
        runtime = VGroup(run_caja, run_tit, tools)
        self.run_caja = run_caja
        self.tools = tools

        # Flechas fijas: conversación -> LLM
        flecha_in = Arrow([CONV_X + CONV_W / 2, LLM_POS[1], 0],
                          llm_caja.get_left(), buff=0.1, color=PROC,
                          stroke_width=4, max_tip_length_to_length_ratio=0.15)

        # ---------- 1. Planteamiento ----------
        self.titulo("¿Quién ejecuta la herramienta?")
        self.decir("Un LLM solo hace una cosa: leer texto y escribir texto.\n"
                   "No tiene manos: no puede abrir una base de datos ni llamar a una API.",
                   voz=NARRACION["manos"])
        self.play(FadeIn(llm, shift=DOWN * 0.2), run_time=0.8)
        self.decir("Las herramientas viven en tu programa: funciones de Python normales.\n"
                   "Las ejecuta tu código, nunca el modelo.",
                   voz=NARRACION["herramientas"])
        self.play(FadeIn(runtime, shift=LEFT * 0.2), run_time=0.8)

        # ---------- 2. Qué recibe el modelo ----------
        self.decir("Tu código envía al modelo la conversación y la descripción\n"
                   "de las herramientas. Eso es todo lo que el modelo «ve».",
                   voz=NARRACION["envia"])
        self.play(FadeIn(panel), FadeIn(panel_tit), run_time=0.6)
        m_tools = mensaje("tools:", "buscar_cliente, convertir_moneda",
                          "#e3e7eb", tinta=TINTA, borde=SUAVE)
        self.poner(m_tools, desde=tools.copy())
        m_user = mensaje("user:", "¿Cuánto factura ACME en dólares?", CLARO)
        self.poner(m_user)

        # ---------- 3. Primera llamada: el modelo escribe JSON ----------
        self.decir("El modelo no busca nada: escribe una petición en JSON.\n"
                   "Es solo texto, igual que cualquier otra respuesta suya.",
                   voz=NARRACION["json"])
        self.leer(flecha_in, llm_caja)
        json1 = nota(['{"name": "buscar_cliente",',
                      ' "args": {"nombre": "ACME"}}'], FOCO)
        self.escribir_nota(json1, llm_caja)
        self.poner(mensaje("assistant →", 'buscar_cliente("ACME")', FOCO),
                   desde=json1.copy())

        # ---------- 4. El runtime ejecuta ----------
        self.decir("Tu código lee el JSON, comprueba que la herramienta existe y que\n"
                   "los argumentos son válidos, y ejecuta la función de verdad.",
                   voz=NARRACION["comprueba"])
        self.play(json1.animate.scale(0.75).move_to(run_caja.get_bottom() + UP * 0.75),
                  run_time=0.9)
        checks = self.comprobar(json1)
        self.ejecutar(tools[0])
        self.decir("El resultado vuelve como un mensaje más de la conversación.\n"
                   "El modelo solo se entera de lo que está escrito ahí.",
                   voz=NARRACION["resultado"])
        res1 = mensaje("tool:", "ACME Corp … facturación 150k€/año",
                       AMARILLO, tinta="#000000", borde="#c9a400")
        self.devolver(res1, json1, checks)

        # ---------- 5. Segunda vuelta, más rápida ----------
        self.decir("Segunda vuelta: el modelo vuelve a leer toda la conversación,\n"
                   "pide otra herramienta y tu código vuelve a ejecutarla.",
                   voz=NARRACION["segunda"])
        self.leer(flecha_in, llm_caja)
        json2 = nota(['{"name": "convertir_moneda",',
                      ' "args": {"cantidad": 150000,',
                      '          "de": "EUR", "a": "USD"}}'], FOCO)
        self.escribir_nota(json2, llm_caja)
        self.poner(mensaje("assistant →", 'convertir_moneda(150000,"EUR","USD")', FOCO),
                   desde=json2.copy())
        self.play(json2.animate.scale(0.65).move_to(run_caja.get_bottom() + UP * 0.75),
                  run_time=0.8)
        self.decir("Pide convertir 150 000 euros a dólares. Tu código comprueba\n"
                   "la petición, ejecuta la conversión y devuelve el resultado.",
                   voz="Esta vez pide convertir ciento cincuenta mil euros a dólares. Tu código "
                       "comprueba la petición, ejecuta la conversión y devuelve el resultado.")
        checks = self.comprobar(json2)
        self.ejecutar(tools[1])
        res2 = mensaje("tool:", "150000 EUR = 162000.00 USD",
                       AMARILLO, tinta="#000000", borde="#c9a400")
        self.devolver(res2, json2, checks)

        # ---------- 6. Respuesta final ----------
        self.decir("Cuando el modelo ya no pide herramientas, lo que escribe\n"
                   "es la respuesta final. Ese es el bucle completo.",
                   voz=NARRACION["final"])
        self.leer(flecha_in, llm_caja)
        final = mensaje("assistant:", "ACME factura ~162 000 USD/año.", OK)
        self.poner(final)
        marco = SurroundingRectangle(final, color=OK, buff=0.06)
        self.play(Create(marco), run_time=0.5)
        self.esperar_voz()
        self.play(FadeOut(marco), run_time=0.3)

        # ---------- 7. El modelo propone; tu código dispone ----------
        self.titulo("Como el modelo solo pide, tu código puede decir que no")
        self.play(*[FadeOut(m) for m in self.msgs], run_time=0.5)
        self.n_msgs = 0
        self.decir("Una petición no es una acción. Tu código decide qué herramientas\n"
                   "existen, con qué permisos, y registra cada llamada.",
                   voz=NARRACION["peticion"])
        self.poner(mensaje("user:", "Borra a ACME, ya no es cliente", CLARO))
        self.leer(flecha_in, llm_caja)
        json3 = nota(['{"name": "borrar_cliente",',
                      ' "args": {"nombre": "ACME"}}'], FOCO)
        self.escribir_nota(json3, llm_caja)
        self.poner(mensaje("assistant →", 'borrar_cliente("ACME")', FOCO),
                   desde=json3.copy())
        self.play(json3.animate.scale(0.75).move_to(run_caja.get_bottom() + UP * 0.75),
                  run_time=0.8)
        cruz = Cross(json3, stroke_color=RIESGO, stroke_width=6)
        no = texto("no está en la lista", size=18, color=RIESGO)
        no.next_to(json3, DOWN, buff=0.1)
        self.play(Create(cruz), FadeIn(no), json3[0].animate.set_stroke(RIESGO),
                  run_time=0.7)
        res3 = mensaje("tool:", "Error: herramienta no permitida", RIESGO)
        self.devolver(res3, VGroup(json3, cruz, no), VGroup())

        recuadro = SurroundingRectangle(run_caja, color=OK, buff=0.1,
                                        stroke_width=4)
        self.decir("El modelo propone; tu código dispone.\n"
                   "Ahí es donde se valida, se limita y se audita a un agente.",
                   voz=NARRACION["dispone"])
        self.play(Create(recuadro), run_time=0.6)

    # ---------- Ayudantes ----------
    @property
    def msgs(self):
        return self._msgs

    def poner(self, m, desde=None):
        """Añade un mensaje al final de la conversación."""
        if self.n_msgs == 0:
            self._msgs = []
        y = self.y0 - MSG_H / 2 - self.n_msgs * (MSG_H + MSG_GAP)
        m.move_to([CONV_X, y, 0])
        if desde is None:
            self.play(FadeIn(m, shift=RIGHT * 0.2), run_time=0.6)
        else:
            self.play(ReplacementTransform(desde, m), run_time=0.9)
        self._msgs.append(m)
        self.n_msgs += 1

    def leer(self, flecha, llm_caja):
        """El modelo vuelve a leer toda la conversación en cada llamada."""
        barrido = self.panel.copy().set_fill(opacity=0).set_stroke(PROC, width=5)
        self.play(Create(barrido), GrowArrow(flecha), run_time=0.7)
        self.play(FadeOut(barrido), FadeOut(flecha),
                  Indicate(llm_caja, color=CLARO, scale_factor=1.06),
                  run_time=0.7)

    def escribir_nota(self, n, llm_caja):
        n.move_to(NOTA_POS)
        n.next_to(llm_caja, DOWN, buff=0.35)
        # Centrada en el hueco entre la conversación y el runtime.
        n.set_x(0.65)
        self.play(FadeIn(n[0]), AddTextLetterByLetter(n[1], time_per_char=0.02))

    def comprobar(self, n):
        checks = VGroup(*[
            VGroup(texto("✓", size=20, color=OK), texto(t, size=16, color=OK))
            .arrange(RIGHT, buff=0.08)
            for t in ("existe", "args válidos")
        ]).arrange(RIGHT, buff=0.3).next_to(n, UP, buff=0.12)
        self.play(LaggedStart(*[FadeIn(c) for c in checks], lag_ratio=0.4),
                  run_time=0.7)
        return checks

    def ejecutar(self, tool):
        self.play(tool[0].animate.set_fill(FOCO), tool[1].animate.set_color("#ffffff"),
                  run_time=0.4)
        engranaje = texto("ejecutando…", size=16, color=FOCO)
        engranaje.next_to(tool, LEFT, buff=0.15)
        self.play(FadeIn(engranaje), run_time=0.3)
        self.wait(0.5)
        self.play(FadeOut(engranaje), tool[0].animate.set_fill("#ffffff"),
                  tool[1].animate.set_color(TINTA), run_time=0.4)

    def devolver(self, res, nota_usada, checks):
        """El resultado sale del runtime y se añade a la conversación."""
        res_tmp = res.copy().scale(0.8).move_to(self.run_caja.get_bottom() + UP * 0.75)
        self.play(FadeOut(nota_usada), FadeOut(checks), FadeIn(res_tmp),
                  run_time=0.6)
        self.poner(res, desde=res_tmp)
