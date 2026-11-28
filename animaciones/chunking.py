"""
Animación del troceado (chunking), para bloque1/01e-recuperacion.qmd.
Versión «para ver» de la demo demos/chunking.qmd.

Mismo contrato del banco y mismo modelo de embeddings que 01e. La pregunta es
«¿Cobran un mínimo en las transferencias internacionales?» y la respuesta está
en «mínimo de 5 euros». Recorre cinco configuraciones:

  80 / 0     la frase se parte y el chunk más parecido no tiene la respuesta
  150 / 20   casi: el corte se come «euros»
  150 / 60   con más solape, el chunk ganador contiene la frase entera
  300 / 50   cortar por párrafos también funciona
  5000 / 0   todo el contrato: contiene la respuesta, pero el LLM recibe todo y
             el modelo de embeddings solo ve los primeros 128 tokens

Los chunks y las similitudes son reales: salen de
scripts/build_chunking_anim_data.py (RecursiveCharacterTextSplitter y
paraphrase-multilingual-MiniLM-L12-v2) y se leen de datos_chunking.json.

Render (desde la raíz del proyecto):
    .venv/bin/manim -qm animaciones/chunking.py Chunking
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from comun import *  # noqa: E402,F401,F403

D = json.loads((Path(__file__).resolve().parent / "datos_chunking.json").read_text())
CONTRATO = D["contrato"]
EV_INI = CONTRATO.index(D["evidencia"])
EV_FIN = EV_INI + len(D["evidencia"])
COMISIONES = next(p for p in D["parrafos"] if p["titulo"] == "Comisiones")

SOLAPE_BG = "#FFE98A"
GRIS = "#c5ccd3"
MAX_CAR = 72
X_IZQ = -6.6
X_BAR = 1.75
ESCALA_BAR = 3.0


def esc(t):
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def lineas(chunk):
    """Parte el texto del chunk en líneas por palabras; conserva posiciones."""
    out, actual = [], []
    for m in re.finditer(r"\S+", chunk["texto"]):
        a, b = chunk["ini"] + m.start(), chunk["ini"] + m.end()
        largo = (actual[-1][1] - actual[0][0]) if actual else 0
        if actual and largo + (b - a) + 1 > MAX_CAR:
            out.append(actual)
            actual = []
        actual.append((a, b))
    if actual:
        out.append(actual)
    return [(l[0][0], l[-1][1]) for l in out]


def markup(a, b, solape_hasta):
    """Texto entre a y b con el solape (fondo amarillo) y la evidencia (verde)."""
    partes, estado_prev, buf = [], None, ""
    for i in range(a, b):
        estado = (i < solape_hasta, EV_INI <= i < EV_FIN)
        if estado != estado_prev and buf:
            partes.append((estado_prev, buf))
            buf = ""
        buf += CONTRATO[i]
        estado_prev = estado
    if buf:
        partes.append((estado_prev, buf))
    html = ""
    for (sol, ev), t in partes:
        attrs = []
        if sol:
            attrs.append(f'background="{SOLAPE_BG}"')
        if ev:
            attrs.append(f'foreground="{OK}" weight="bold"')
        html += f"<span {' '.join(attrs)}>{esc(t)}</span>" if attrs else esc(t)
    return html


def tarjeta(chunk, solape_hasta, size=19):
    txt = VGroup(*[MarkupText(markup(a, b, solape_hasta), font_size=size, color=TINTA)
                   for a, b in lineas(chunk)]).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
    caja = RoundedRectangle(corner_radius=0.08, width=8.0, height=txt.height + 0.26,
                            stroke_color=GRIS, stroke_width=1.5)
    caja.move_to(txt).align_to(txt, LEFT).shift(LEFT * 0.15)
    return VGroup(caja, txt)


def barra(sim, color=PROC):
    b = Rectangle(width=max(ESCALA_BAR * sim, 0.03), height=0.28, fill_color=color,
                  fill_opacity=0.9, stroke_width=0)
    n = texto(f"{sim:.2f}", size=20, color=color)
    return b, n


class Chunking(EscenaExplicada):

    def construct(self):
        self.intro()
        for i, pies in enumerate(PIES):
            self.config(i, pies)
        self.todo()
        self.resumen()

    # ---- 0. Planteamiento ----------------------------------------------------
    def intro(self):
        self.titulo("Trocear documentos: ¿de qué tamaño?")
        filas = VGroup()
        for k, p in enumerate(D["parrafos"]):
            y = 1.3 - 0.42 * k
            t = texto(p["titulo"], size=20, color=TINTA).move_to([-2.4, y, 0], aligned_edge=RIGHT)
            b = Rectangle(width=p["tokens"] * 0.07, height=0.3, fill_color=CLARO,
                          fill_opacity=0.9, stroke_width=0).move_to([-2.1, y, 0], aligned_edge=LEFT)
            filas.add(VGroup(t, b))
        cab = texto("Contrato del banco (01e)", size=20, color=SUAVE).next_to(filas, UP, buff=0.25)
        self.play(FadeIn(cab), LaggedStart(*[FadeIn(f) for f in filas], lag_ratio=0.1))
        self.pie("El contrato de 01e: siete apartados y 1 306 caracteres. Para buscar\n"
                 "en él hay que partirlo en fragmentos (chunks) e indexar cada uno.")
        preg = texto(D["pregunta"], size=24, color=FOCO).next_to(cab, UP, buff=0.35)
        com = filas[1]
        marca = texto("«mínimo de 5 euros»", size=20, color=OK).next_to(com[1], RIGHT, buff=0.3)
        self.play(FadeIn(preg), Indicate(com, color=OK), FadeIn(marca))
        self.pie("La pregunta: ¿cobran un mínimo en las transferencias internacionales?\n"
                 "La respuesta está en «Comisiones». ¿Qué chunk la devolverá?")
        self.play(FadeOut(VGroup(cab, filas, marca)), preg.animate.scale(0.9).move_to([0, 2.55, 0]))
        self.preg = preg

    # ---- 1-4. Cada configuración --------------------------------------------
    def config(self, i, pies):
        c = D["configs"][i]
        nombre = f"chunk_size = {c['tam']}, solape = {c['solape']}"
        self.titulo(nombre)
        # chunks que tocan el apartado «Comisiones»
        idx = [k for k, ch in enumerate(c["chunks"])
               if ch["fin"] > COMISIONES["ini"] and ch["ini"] < COMISIONES["fin"]]
        tarjetas, barras = VGroup(), VGroup()
        for k in idx:
            ch = c["chunks"][k]
            previo = c["chunks"][k - 1]["fin"] if k > 0 else -1
            tarjetas.add(tarjeta(ch, previo))
        tarjetas.arrange(DOWN, aligned_edge=LEFT, buff=0.14).move_to([X_IZQ, 0, 0], aligned_edge=LEFT)
        tarjetas.set_y(-0.2)
        for k, t in zip(idx, tarjetas):
            ch = c["chunks"][k]
            b, n = barra(ch["sim"])
            b.move_to([X_BAR, t.get_y(), 0], aligned_edge=LEFT)
            n.next_to(b, RIGHT, buff=0.12)
            barras.add(VGroup(b, n))
        resto = texto(f"(+ {len(c['chunks']) - len(idx)} chunks de otros apartados, con menos similitud)",
                      size=18, color=SUAVE).next_to(tarjetas, DOWN, buff=0.18).align_to(tarjetas, LEFT)

        self.play(LaggedStart(*[FadeIn(t, shift=RIGHT * 0.2) for t in tarjetas], lag_ratio=0.15),
                  FadeIn(resto), run_time=1.2)
        self.pie(pies[0])
        self.play(*[GrowFromEdge(b[0], LEFT) for b in barras], *[FadeIn(b[1]) for b in barras])
        top = idx.index(c["top"])
        color = OK if c["acierto"] else RIESGO
        marco = SurroundingRectangle(VGroup(tarjetas[top], barras[top]), color=color, buff=0.08,
                                     stroke_width=3)
        veredicto = texto("top-1: contiene la respuesta" if c["acierto"]
                          else "top-1: NO contiene la respuesta", size=20, color=color)
        veredicto.move_to([3.9, resto.get_y(), 0])
        self.play(Create(marco), FadeIn(veredicto))
        for p in pies[1:]:
            self.pie(p)
        self.limpiar(tarjetas, barras, resto, marco, veredicto)

    # ---- 5. Todo el contrato -------------------------------------------------
    def todo(self):
        c = D["configs"][4]
        self.titulo(f"chunk_size = {c['tam']}: el contrato entero en un chunk")
        lim = D["limite_tokens"]
        u = 12.4 / D["tokens_contrato"]          # unidades de pantalla por token
        x0, y0 = -6.2, 0.6
        segs, labs, acum = VGroup(), VGroup(), 0
        for k, p in enumerate(D["parrafos"]):
            r = Rectangle(width=p["tokens"] * u - 0.04, height=0.6, fill_color=CLARO,
                          fill_opacity=0.9, stroke_color="#ffffff", stroke_width=0)
            r.move_to([x0 + acum * u + 0.02, y0, 0], aligned_edge=LEFT)
            lab = texto(p["titulo"], size=16, color=TINTA)
            lab.next_to(r, UP if k % 2 == 0 else DOWN, buff=0.12)
            segs.add(r)
            labs.add(lab)
            acum += p["tokens"]
        com = segs[1]
        ev = texto("«mínimo de 5 euros»", size=18, color=OK).next_to(labs[1], DOWN, buff=0.1)
        flecha_ev = VGroup()  # sin flecha: la etiqueta ya está debajo de «Comisiones»
        b, n = barra(c["chunks"][0]["sim"], OK)
        b.move_to([-1.2, -1.4, 0], aligned_edge=LEFT)
        n.next_to(b, RIGHT, buff=0.12)
        sim_lab = texto("similitud con la pregunta", size=20, color=TINTA).next_to(b, LEFT, buff=0.3)
        self.play(LaggedStart(*[FadeIn(r) for r in segs], lag_ratio=0.1), FadeIn(labs))
        self.play(FadeIn(ev), labs[1].animate.set_color(OK))
        self.play(FadeIn(sim_lab), GrowFromEdge(b, LEFT), FadeIn(n))
        self.pie("Un solo chunk: siempre contiene la respuesta (similitud 0.59). Pero es\n"
                 "una ilusión de este ejemplo con un único documento pequeño.")
        x_lim = x0 + lim * u
        linea = DashedLine([x_lim, y0 + 0.75, 0], [x_lim, y0 - 0.75, 0], color=RIESGO, stroke_width=3)
        rot = texto(f"límite del modelo: {lim} tokens", size=18, color=RIESGO).next_to(linea, UP, buff=0.1)
        sombra = Rectangle(width=x0 + D["tokens_contrato"] * u - x_lim, height=0.62, fill_color="#ffffff",
                           fill_opacity=0.65, stroke_width=0).move_to([x_lim, y0, 0], aligned_edge=LEFT)
        self.play(Create(linea), FadeIn(rot), FadeIn(sombra))
        self.pie(f"El contrato tiene {D['tokens_contrato']} tokens y el modelo de embeddings solo lee {lim}:\n"
                 "desde la mitad de «Tarjetas» en adelante, nada cuenta en la búsqueda.")
        self.pie("Y si gana, el LLM recibe el contrato entero (1 306 caracteres) para\n"
                 "contestar una pregunta de una línea. Más coste y más distracción.")
        self.limpiar(segs, labs, ev, flecha_ev, b, n, sim_lab, linea, rot, sombra)

    # ---- 6. Resumen ----------------------------------------------------------
    def resumen(self):
        self.titulo("Mismo documento, misma pregunta, cinco troceados")
        cab = ["chunk_size / solape", "top-1", "similitud", "caracteres al LLM"]
        xs = [-3.6, -0.6, 1.5, 4.1]
        tabla = VGroup(*[texto(t, size=20, color=SUAVE).move_to([x, 1.5, 0]) for t, x in zip(cab, xs)])
        for k, c in enumerate(D["configs"]):
            y = 0.9 - 0.55 * k
            top = c["chunks"][c["top"]]
            col = OK if c["acierto"] else RIESGO
            fila = VGroup(
                texto(f"{c['tam']} / {c['solape']}", size=22, color=TINTA).move_to([xs[0], y, 0]),
                texto("contiene" if c["acierto"] else "no contiene", size=22, color=col).move_to([xs[1], y, 0]),
                texto(f"{top['sim']:.2f}", size=22, color=TINTA).move_to([xs[2], y, 0]),
                texto(f"{c['car_al_llm']}", size=22, color=RIESGO if c["car_al_llm"] > 600 else TINTA)
                .move_to([xs[3], y, 0]),
            )
            tabla.add(fila)
        self.play(FadeIn(self.preg.copy()), FadeIn(tabla, lag_ratio=0.1), run_time=1.2)
        self.pie("Pequeño parte la respuesta; enorme la diluye y lo manda todo al LLM.\n"
                 "En medio, un párrafo o chunks con solape funcionan.")
        self.pie("No hay un tamaño universal: mídelo con tus propias preguntas.\n"
                 "En la demo de chunking puedes probar otros tamaños.", espera=4)


PIES = [
    [   # 80 / 0
        "Chunks de 80 caracteres sin solape: el apartado «Comisiones» queda\n"
        "en cuatro trozos. En verde, la respuesta.",
        "El chunk más parecido (0.63) habla de transferencias, pero el corte deja\n"
        "«internacionales... mínimo de 5 euros» en el chunk siguiente.",
        "Ese otro chunk tiene la respuesta, pero queda segundo: sin la palabra\n"
        "«transferencias», se parece menos a la pregunta.",
    ],
    [   # 150 / 20
        "Chunks de 150 caracteres con 20 de solape (en amarillo, el texto\n"
        "repetido del chunk anterior).",
        "Casi: el ganador (0.70) termina en «con un mínimo de 5». El corte se\n"
        "come «euros». ¿5 euros, 5 %? El LLM tendría que adivinarlo.",
    ],
    [   # 150 / 60
        "Mismo tamaño, pero 60 caracteres de solape: cada chunk repite el final\n"
        "del anterior, y una frase cortada en uno aparece entera en el siguiente.",
        "Ahora el ganador (0.73) contiene la frase completa. El solape cuesta\n"
        "algo de espacio, pero protege las fronteras.",
    ],
    [   # 300 / 50
        "Con 300 caracteres, cada chunk es más o menos un apartado. El corte\n"
        "cae entre párrafos y la respuesta queda dentro.",
        "Acierta (0.63), y el LLM recibe un párrafo con su contexto:\n"
        "las comisiones de la cuenta, no el contrato entero.",
    ],
]
