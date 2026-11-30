"""
Animación de la búsqueda híbrida (BM25 + embeddings + RRF), para
bloque1/01e-recuperacion.qmd. Versión «para ver» de la demo demos/hibrida.qmd.

Mismo FAQ del banco, mismo BM25 (k1 = 1.5, b = 0.75), mismo modelo de
embeddings y mismo RRF (c = 60) que el código de 01e. Tres consultas:

  «¿qué significa el error E-4012?»  BM25 acierta; el embedding confunde E-4012 con E-4021
  «Euríbor»                          BM25 acierta; el embedding lo deja quinto
  «he olvidado mi clave de acceso»   BM25 no encuentra nada; el embedding acierta

Pasos: Palabras (BM25) · Significado (embeddings) · Fusión (RRF) · Medir.

Todos los números son reales: salen de scripts/build_hibrida_anim_data.py y se
leen de datos_hibrida.json.

Render (desde la raíz del proyecto):
    .venv/bin/manim -qm animaciones/hibrida.py Hibrida
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ejemplo import EscenaConProgreso  # noqa: E402
from comun import *  # noqa: E402,F401,F403

D = json.loads((Path(__file__).resolve().parent / "datos_hibrida.json").read_text(encoding="utf-8"))
ETQ = D["etiquetas"]
Q = {c["q"]: c for c in D["consultas"]}
E4012 = Q["¿qué significa el error E-4012?"]
EURIBOR = Q["Euríbor"]
CLAVE = Q["he olvidado mi clave de acceso"]
ORDEN = [E4012, EURIBOR, CLAVE]          # filas del marcador
CORTA = {E4012["q"]: "error E-4012", EURIBOR["q"]: "Euríbor", CLAVE["q"]: "clave de acceso"}

AMARILLO = "#FFD43B"
C_ERROR = CLARO      # color del término «error»
C_CODIGO = PROC      # color del término «e-4012»


def fila_barra(lab, val, x, y, escala, color=PROC, lab_color=TINTA, dec=2, size=19):
    """Etiqueta alineada a la derecha en x, barra a la derecha y el valor."""
    t = texto(lab, size=size, color=lab_color).move_to([x, y, 0], aligned_edge=RIGHT)
    b = Rectangle(width=max(val * escala, 0.03), height=0.26, fill_color=color,
                  fill_opacity=0.9, stroke_width=0).move_to([x + 0.15, y, 0], aligned_edge=LEFT)
    n = texto(f"{val:.{dec}f}", size=size - 1, color=color).next_to(b, RIGHT, buff=0.1)
    return VGroup(t, b, n)


def lista(titulo, filas, x, y0, ancho=3.2, paso=0.42, size=19):
    """Columna de ranking: cabecera y filas (texto_izq, texto_der, color)."""
    cab = texto(titulo, size=20, color=SUAVE).move_to([x, y0, 0])
    g = VGroup()
    for k, (izq, der, color) in enumerate(filas):
        y = y0 - 0.5 - paso * k
        pos = texto(f"{k + 1}.", size=size, color=SUAVE).move_to([x - ancho / 2, y, 0], aligned_edge=LEFT)
        a = texto(izq, size=size, color=color).next_to(pos, RIGHT, buff=0.15)
        fila = VGroup(pos, a)
        if der:
            fila.add(texto(der, size=size - 2, color=color).move_to([x + ancho / 2, y, 0], aligned_edge=RIGHT))
        g.add(fila)
    return cab, g


def color_doc(c, doc):
    return OK if doc == c["oro"] else TINTA


class Hibrida(EscenaConProgreso):
    PASOS = [r"\text{Palabras}", r"\text{Significado}", r"\text{Fusión}", r"\text{Medir}"]

    def construct(self):
        self.portada("Búsqueda híbrida",
                     "¿Qué pasa si la pregunta lleva un código?",
                     "Bloque 1 · Recuperación",
                     voz="Búsqueda híbrida. Los embeddings entienden paráfrasis, pero, "
                         "¿qué pasa si la pregunta lleva un código o un nombre propio?")
        self.contenido()
        self.cierre("Las palabras encuentran códigos; el significado, paráfrasis.\n"
                    "RRF suma posiciones, no puntuaciones, y se queda con los dos.",
                    sigue="la demo de búsqueda híbrida",
                    voz="Las palabras encuentran códigos y nombres propios; el significado "
                        "encuentra paráfrasis. RRF suma posiciones, no puntuaciones, y se queda "
                        "con lo mejor de los dos. En la demo de búsqueda híbrida puedes probarlo "
                        "con tus propias consultas.")

    def contenido(self):
        self.barra = self.crear_progreso()
        self.play(FadeIn(self.barra))
        self.paso(0)
        self.bm25_detalle()
        self.bm25_otras()
        self.marcador(0)
        self.paso(1)
        self.denso()
        self.marcador(1)
        self.paso(2)
        self.escalas()
        self.rrf_euribor()
        self.rrf_clave()
        self.rrf_empate()
        self.marcador(2)
        self.paso(3)
        self.medir()

    # ---- 1. BM25 sobre «error E-4012» -------------------------------------------
    def bm25_detalle(self):
        c = E4012
        palabras = ["¿qué", "significa", "el", "error", "E-4012?"]
        vacias = {0, 2}
        q = VGroup(*[texto(p, size=30, color=FOCO) for p in palabras]).arrange(RIGHT, buff=0.22)
        q.move_to([0, 2.45, 0])
        self.decir("Buscador de preguntas frecuentes del banco (14 documentos, los de 01c).\n"
                   "Primera consulta: «¿qué significa el error E-4012?».",
                   voz="Volvemos al buscador de preguntas frecuentes del banco: catorce "
                       "documentos, los mismos de 01c. Primera consulta: ¿qué significa el "
                       "error E-4012?")
        self.play(FadeIn(q, shift=DOWN * 0.1))
        self.esperar_voz()

        tachas = VGroup(*[Line(q[i].get_left(), q[i].get_right(), color=SUAVE, stroke_width=3)
                          for i in vacias])
        self.decir("BM25 busca con palabras. Parte la pregunta y quita las palabras vacías\n"
                   "(«qué», «el»): quedan tres términos.",
                   voz="BM25 busca con palabras. Primero parte la pregunta y quita las palabras "
                       "vacías, como qué o el, que salen en todas partes. Quedan tres términos.")
        self.play(*[q[i].animate.set_color(SUAVE) for i in vacias], Create(tachas))
        self.esperar_voz()

        colores = {"error": C_ERROR, "e-4012": C_CODIGO}
        cols = VGroup()
        for k, t in enumerate(c["terminos"]):
            x = -4.2 + 4.2 * k
            col = colores.get(t["t"], SUAVE)
            nom = texto(t["t"], size=28, color=col, weight=BOLD).move_to([x, 1.3, 0])
            if t["df"] == 0:
                df = texto("en 0 documentos", size=19, color=RIESGO).next_to(nom, DOWN, buff=0.2)
                extra = texto("no puntúa", size=19, color=RIESGO).next_to(df, DOWN, buff=0.15)
            else:
                df = texto(f"en {t['df']} documento{'s' if t['df'] > 1 else ''}", size=19,
                           color=TINTA).next_to(nom, DOWN, buff=0.2)
                extra = texto(f"IDF = {t['idf']:.2f}", size=19, color=col).next_to(df, DOWN, buff=0.15)
            cols.add(VGroup(nom, df, extra))
        self.decir("Cada término pesa según lo raro que es (IDF): «error» sale en 2 documentos;\n"
                   "«e-4012», en uno solo, y pesa más. «Significa» no sale en ninguno.",
                   voz="Cada término pesa según lo raro que es en la colección: es el IDF. "
                       "Error aparece en dos documentos; e-4012, en uno solo, así que pesa más. "
                       "Y significa no aparece en ninguno, así que no puntúa.")
        self.play(LaggedStart(*[FadeIn(k, shift=UP * 0.1) for k in cols], lag_ratio=0.3), run_time=1.5)
        self.esperar_voz()

        # Puntuación de cada documento: suma de lo que aporta cada término.
        t_err = [t["t"] for t in c["terminos"]].index("error")
        t_cod = [t["t"] for t in c["terminos"]].index("e-4012")
        esc, x0 = 1.0, -1.0
        filas = VGroup()
        for k, doc in enumerate(c["lex"]):
            y = -0.7 - 0.6 * k
            lab = texto(ETQ[doc], size=21, color=color_doc(c, doc)).move_to([x0 - 0.2, y, 0], aligned_edge=RIGHT)
            a_err, a_cod = c["aport"][t_err][doc], c["aport"][t_cod][doc]
            b1 = Rectangle(width=a_err * esc, height=0.34, fill_color=C_ERROR, fill_opacity=0.9,
                           stroke_width=0).move_to([x0, y, 0], aligned_edge=LEFT)
            partes = VGroup(b1)
            if a_cod > 0:
                b2 = Rectangle(width=a_cod * esc, height=0.34, fill_color=C_CODIGO, fill_opacity=0.9,
                               stroke_width=0).next_to(b1, RIGHT, buff=0)
                partes.add(b2)
            tot = texto(f"{c['bm25'][doc]:.2f}", size=21, color=TINTA).next_to(partes, RIGHT, buff=0.15)
            filas.add(VGroup(lab, partes, tot))
        resto = texto(f"los otros {len(ETQ) - len(c['lex'])} documentos: 0", size=19, color=SUAVE)
        resto.next_to(filas, DOWN, buff=0.3).align_to(filas[0][1], LEFT)
        cab = texto("puntuación BM25 = suma de lo que aporta cada término", size=19, color=SUAVE)
        cab.move_to([0, -0.05, 0])
        self.decir("La puntuación de un documento suma lo que aporta cada término.\n"
                   f"E-4012 gana con {c['bm25'][E4012['oro']]:.2f}: tiene los dos.",
                   voz="La puntuación de cada documento es la suma de lo que aporta cada término "
                       "que contiene. El documento del error E-4012 tiene los dos y gana con "
                       "cuatro coma treinta y uno. El del E-4021 solo comparte la palabra error.")
        self.play(FadeIn(cab))
        for f in filas:
            self.play(FadeIn(f[0]), *[GrowFromEdge(p, LEFT) for p in f[1]], FadeIn(f[2]), run_time=0.8)
        self.play(FadeIn(resto))
        self.esperar_voz()
        self.limpiar(q, tachas, cols, filas, resto, cab)

    # ---- 1b. BM25 con «Euríbor» y «clave de acceso» ------------------------------
    def bm25_otras(self):
        paneles = VGroup()
        for c, x in [(EURIBOR, -3.6), (CLAVE, 3.6)]:
            qt = texto(f"«{c['q']}»", size=26, color=FOCO).move_to([x, 2.2, 0])
            terms = " · ".join(t["t"] for t in c["terminos"])
            df = c["terminos"][0]["df"]          # todos sus términos comparten df
            nota = f"en {df} documento{'s' if df != 1 else ''}"
            tt = texto(f"{terms}   ({nota})", size=19, color=SUAVE).next_to(qt, DOWN, buff=0.3)
            if c["lex"]:
                res = VGroup(*[fila_barra(ETQ[d], c["bm25"][d], x + 0.4, 0.4 - 0.5 * k, 0.6,
                                          lab_color=color_doc(c, d))
                               for k, d in enumerate(c["lex"])])
                veredicto = texto("✓ primero, y es el único", size=21, color=OK)
            else:
                res = texto("lista vacía", size=24, color=RIESGO).move_to([x, 0.4, 0])
                veredicto = texto("✗ ni una palabra en común con «contraseña»", size=21, color=RIESGO)
            veredicto.move_to([x, -0.8, 0])
            paneles.add(VGroup(qt, tt, res, veredicto))
        sep = DashedLine([0, 2.5, 0], [0, -1.3, 0], color=SUAVE, stroke_width=1.5)

        self.decir("Con «Euríbor», un nombre propio que solo sale en un documento,\n"
                   "BM25 lo encuentra al instante.",
                   voz="Otra consulta: Euríbor. Es un nombre propio que solo sale en un "
                       "documento, el de la hipoteca, y BM25 lo encuentra al instante.")
        self.play(FadeIn(paneles[0][:2]))
        self.play(FadeIn(paneles[0][2]), FadeIn(paneles[0][3]))
        self.esperar_voz()
        self.decir("Pero con «he olvidado mi clave de acceso» no hay coincidencias:\n"
                   "el documento correcto dice «contraseña». BM25 devuelve una lista vacía.",
                   voz="Pero si alguien escribe he olvidado mi clave de acceso, no hay ninguna "
                       "palabra en común con el documento correcto, que habla de cambiar la "
                       "contraseña. BM25 devuelve una lista vacía.")
        self.play(Create(sep), FadeIn(paneles[1][:2]))
        self.play(FadeIn(paneles[1][2]), FadeIn(paneles[1][3]))
        self.esperar_voz()
        self.limpiar(paneles, sep)

    # ---- Marcador: top-1 de cada método en las tres consultas --------------------
    def marcador(self, hasta):
        xs = [-4.4, -1.0, 2.0, 5.0]
        cab = VGroup(texto("consulta", size=20, color=SUAVE).move_to([xs[0], 1.8, 0]),
                     *[texto(n, size=20, color=SUAVE).move_to([x, 1.8, 0])
                       for n, x in zip(["BM25", "Embeddings", "Fusión (RRF)"], xs[1:])])
        filas = VGroup(*[texto(f"«{CORTA[c['q']]}»", size=22, color=FOCO).move_to([xs[0], 1.0 - 0.8 * k, 0])
                         for k, c in enumerate(ORDEN)])
        linea = Line([-6.4, 1.45, 0], [6.4, 1.45, 0], color=SUAVE, stroke_width=1.2)

        def celda(c, m, y):
            if m == 0:
                r = c["lex"]
            elif m == 1:
                r = c["den"]
            else:
                r = c["hib"]
            if not r:
                return texto("✗ nada", size=20, color=RIESGO).move_to([xs[m + 1], y, 0])
            if m == 2 and c["rrf"][0]["total"] == c["rrf"][1]["total"]:
                return texto("≈ empate", size=20, color=FOCO).move_to([xs[m + 1], y, 0])
            ok = r[0] == c["oro"]
            return texto(f"{'✓' if ok else '✗'} {ETQ[r[0]]}", size=19,
                         color=OK if ok else RIESGO).move_to([xs[m + 1], y, 0])

        celdas = [VGroup(*[celda(c, m, 1.0 - 0.8 * k) for k, c in enumerate(ORDEN)]) for m in range(3)]
        previas = VGroup(*celdas[:hasta])
        self.play(FadeIn(cab), FadeIn(filas), Create(linea), FadeIn(previas))
        textos = [
            ("BM25: aciertos con el código y con el nombre propio; nada con la paráfrasis.",
             "Resumen de BM25: acierta con el código y con el nombre propio, y no encuentra "
             "nada con la paráfrasis."),
            ("Embeddings: justo al revés. Cada método falla donde el otro acierta.",
             "Los embeddings, justo al revés: aciertan con la paráfrasis y fallan con el código y "
             "con el nombre propio. Cada método falla donde el otro acierta."),
            ("La fusión acierta dos de tres; con E-4012 los métodos se contradicen\n"
             "y queda en empate: RRF no inventa información que no tiene.",
             "La fusión acierta dos de tres. Con E-4012, los dos métodos se contradicen y la "
             "fusión queda en empate: RRF no puede inventar información que ninguno de los dos "
             "le da."),
        ]
        self.decir(textos[hasta][0], voz=textos[hasta][1])
        self.play(LaggedStart(*[FadeIn(x, shift=RIGHT * 0.15) for x in celdas[hasta]], lag_ratio=0.4),
                  run_time=1.5)
        self.esperar_voz()
        self.limpiar(cab, filas, linea, previas, celdas[hasta])

    # ---- 2. Embeddings ----------------------------------------------------------
    def denso(self):
        xs = [-4.7, 0.0, 4.7]
        paneles = []
        for c, x in zip(ORDEN, xs):
            qt = texto(f"«{CORTA[c['q']]}»", size=24, color=FOCO).move_to([x, 2.3, 0])
            filas = VGroup(*[fila_barra(ETQ[d], c["cos"][d], x + 0.55, 1.5 - 0.48 * k, 1.6,
                                        lab_color=color_doc(c, d), size=17)
                             for k, d in enumerate(c["den"][:5])])
            paneles.append((qt, filas))
        sep = VGroup(*[DashedLine([x, 2.6, 0], [x, -1.3, 0], color=SUAVE, stroke_width=1.2)
                       for x in (-2.35, 2.35)])
        cab = texto("similitud coseno con la pregunta (top-5)", size=19, color=SUAVE).move_to([0, -1.7, 0])

        self.decir("Ahora las mismas tres consultas con embeddings (el modelo de 01c):\n"
                   "el ranking lo da la similitud coseno, no las palabras.",
                   voz="Ahora repetimos las tres consultas con embeddings, el mismo modelo de 01c. "
                       "Aquí el ranking lo da la similitud coseno entre la pregunta y cada "
                       "documento, no las palabras que comparten.")
        self.play(Create(sep), FadeIn(cab), *[FadeIn(p[0]) for p in paneles])
        self.esperar_voz()

        c = CLAVE
        self.decir(f"«Clave de acceso» → «Cambiar contraseña» ({c['cos'][c['oro']]:.2f}), muy por\n"
                   "delante del resto. La paráfrasis que BM25 no veía.",
                   voz="Clave de acceso: el documento de cambiar la contraseña sale primero, con "
                       "cero coma cincuenta y dos, muy por delante del resto. Es justo la paráfrasis "
                       "que BM25 no veía.")
        self.mostrar(paneles[2][1], CLAVE)
        c = E4012
        self.decir(f"«Error E-4012»: E-4021 queda primero ({c['cos'][12]:.2f}) y E-4012 segundo\n"
                   f"({c['cos'][13]:.2f}). Para el embedding, 4012 y 4021 casi son lo mismo.",
                   voz="Error E-4012: el embedding pone primero el E-4021, con cero coma sesenta y "
                       "ocho, y el correcto queda segundo. Para el modelo, cuatro mil doce y cuatro "
                       "mil veintiuno son casi lo mismo.")
        self.mostrar(paneles[0][1], E4012)
        c = EURIBOR
        self.decir("«Euríbor»: todas las similitudes están por debajo de 0.2 y el correcto\n"
                   "queda quinto. El modelo no sabe qué es esa palabra: es ruido.",
                   voz="Y Euríbor: todas las similitudes están por debajo de cero coma dos, y el "
                       "documento correcto queda quinto. El modelo no sabe qué significa esa "
                       "palabra, así que el ranking es casi ruido.")
        self.mostrar(paneles[1][1], EURIBOR)
        self.esperar_voz()
        self.limpiar(sep, cab, *[m for p in paneles for m in p])

    def mostrar(self, filas, c):
        self.play(LaggedStart(*[AnimationGroup(FadeIn(f[0]), GrowFromEdge(f[1], LEFT), FadeIn(f[2]))
                                for f in filas], lag_ratio=0.2), run_time=1.4)
        top = c["den"][:len(filas)]
        if c["oro"] in top:
            self.play(Indicate(filas[top.index(c["oro"])][0], color=OK, scale_factor=1.1))
        self.esperar_voz()

    # ---- 3a. No se pueden sumar puntuaciones -----------------------------------
    def escalas(self):
        c = E4012
        b = c["bm25"][c["oro"]]
        s = c["cos"][c["oro"]]
        y1, y2, x0, w = 1.2, -0.2, -4.0, 8.0
        e1 = NumberLine(x_range=[0, 5, 1], length=w, color=TINTA, include_numbers=False).move_to([x0 + w / 2, y1, 0])
        e2 = NumberLine(x_range=[0, 1, 0.25], length=w, color=TINTA, include_numbers=False).move_to([x0 + w / 2, y2, 0])
        n1 = VGroup(*[texto(str(v), size=17, color=SUAVE).next_to(e1.n2p(v), DOWN, buff=0.15) for v in range(6)])
        n2 = VGroup(*[texto(f"{v:g}", size=17, color=SUAVE).next_to(e2.n2p(v), DOWN, buff=0.15)
                      for v in (0, 0.25, 0.5, 0.75, 1)])
        l1 = texto("BM25", size=22).next_to(e1, LEFT, buff=0.4)
        l2 = texto("coseno", size=22).next_to(e2, LEFT, buff=0.4)
        p1 = Dot(e1.n2p(b), color=PROC, radius=0.1)
        p2 = Dot(e2.n2p(s), color=PROC, radius=0.1)
        t1 = texto(f"{b:.2f}", size=20, color=PROC).next_to(p1, UP, buff=0.15)
        t2 = texto(f"{s:.2f}", size=20, color=PROC).next_to(p2, UP, buff=0.15)
        suma = texto(f"{b:.2f} + {s:.2f} = ?", size=30, color=RIESGO).move_to([0, -1.6, 0])
        self.decir("¿Y si sumamos las dos puntuaciones? No son comparables: BM25 va de 0\n"
                   "a lo que sea; el coseno, de 0 a 1. Ganaría siempre BM25.",
                   voz="¿Por qué no sumar las dos puntuaciones? Porque no son comparables. BM25 va "
                       "de cero a lo que salga, aquí más de cuatro; el coseno, de cero a uno. Si "
                       "las sumamos, BM25 decide siempre.")
        self.play(Create(e1), Create(e2), FadeIn(n1), FadeIn(n2), FadeIn(l1), FadeIn(l2))
        self.play(FadeIn(p1, scale=0.5), FadeIn(t1), FadeIn(p2, scale=0.5), FadeIn(t2))
        self.play(FadeIn(suma))
        self.esperar_voz()
        self.limpiar(e1, e2, n1, n2, l1, l2, p1, p2, t1, t2, suma)

    # ---- 3b. RRF con «Euríbor» --------------------------------------------------
    def formula(self):
        f = MathTex(r"\mathrm{RRF}(d) = \sum_{r} \frac{1}{60 + \mathrm{pos}_r(d)}",
                    font_size=40, color=TINTA)
        return f

    def columnas(self, c, n_den=5):
        lex = [(ETQ[d], "", color_doc(c, d)) for d in c["lex"][:n_den]]
        den = [(ETQ[d], "", color_doc(c, d)) for d in c["den"][:n_den]]
        cl, gl = lista("BM25", lex, -5.2, 1.5, ancho=2.6, size=18)
        cd, gd = lista("Embeddings", den, -1.6, 1.5, ancho=2.6, size=18)
        if not lex:
            gl = VGroup(texto("(vacía)", size=20, color=RIESGO).move_to([-5.2, 1.0, 0]))
        return cl, gl, cd, gd

    def fusion_col(self, c, n=3):
        filas = []
        for r in c["rrf"][:n]:
            partes = []
            if r["pos_lex"]:
                partes.append(f"1/{60 + r['pos_lex']}")
            partes.append(f"1/{60 + r['pos_den']}")
            filas.append((ETQ[r["doc"]], " + ".join(partes) + f" = {r['total']:.4f}",
                          color_doc(c, r["doc"])))
        return lista("Fusión", filas, 3.8, 1.5, ancho=5.0, size=18)

    def rrf_euribor(self):
        c = EURIBOR
        f = self.formula().move_to([0, 2.45, 0])
        self.decir("RRF (Reciprocal Rank Fusion) ignora las puntuaciones y usa solo\n"
                   "la posición: cada ranking da 1/(60 + posición) y se suman.",
                   voz="La solución más usada es RRF, Reciprocal Rank Fusion. Ignora las "
                       "puntuaciones y usa solo la posición: en cada ranking, un documento recibe "
                       "uno entre sesenta más su posición, y se suman.")
        self.play(Write(f), run_time=1.2)
        self.esperar_voz()
        cl, gl, cd, gd = self.columnas(c)
        cf, gf = self.fusion_col(c)
        self.decir("«Euríbor»: BM25 lo pone primero (1/61) y los embeddings, quinto (1/65).\n"
                   "El resto solo aparece en un ranking y recibe una sola fracción.",
                   voz="Con Euríbor: BM25 pone la hipoteca primera, que vale uno entre sesenta y uno, "
                       "y los embeddings la ponen quinta, uno entre sesenta y cinco. Los demás "
                       "documentos solo aparecen en uno de los dos rankings.")
        self.play(FadeIn(cl), FadeIn(gl), FadeIn(cd), FadeIn(gd))
        oro_l = gl[0]
        oro_d = gd[c["den"].index(c["oro"])]
        enlace = CurvedArrow(oro_l.get_right() + RIGHT * 0.1, oro_d.get_left() + LEFT * 0.1,
                             color=OK, stroke_width=2.5, angle=-0.6)
        self.play(Create(enlace))
        self.esperar_voz()
        self.decir("Sumado, la hipoteca casi duplica al siguiente: basta con que un método\n"
                   "la ponga arriba y el otro no la entierre.",
                   voz="Al sumar, la hipoteca casi duplica al siguiente. Basta con que un método "
                       "la ponga arriba y el otro no la entierre del todo.")
        self.play(FadeIn(cf), LaggedStart(*[FadeIn(x, shift=LEFT * 0.2) for x in gf], lag_ratio=0.3))
        self.play(Indicate(gf[0], color=OK, scale_factor=1.05))
        self.esperar_voz()
        self.f = f
        self.limpiar(cl, gl, cd, gd, enlace, cf, gf)

    def rrf_clave(self):
        c = CLAVE
        cl, gl, cd, gd = self.columnas(c)
        cf, gf = self.fusion_col(c)
        self.decir("«Clave de acceso»: BM25 no aporta nada y la fusión hereda el orden\n"
                   "de los embeddings. Si un método calla, no estorba.",
                   voz="Clave de acceso: BM25 no aporta nada, así que la fusión hereda el orden de "
                       "los embeddings, y la contraseña sigue primera. Si un método no encuentra "
                       "nada, no estorba.")
        self.play(FadeIn(cl), FadeIn(gl), FadeIn(cd), FadeIn(gd))
        self.play(FadeIn(cf), LaggedStart(*[FadeIn(x, shift=LEFT * 0.2) for x in gf], lag_ratio=0.3))
        self.esperar_voz()
        self.limpiar(cl, gl, cd, gd, cf, gf)

    def rrf_empate(self):
        c = E4012
        cl, gl, cd, gd = self.columnas(c)
        cf, gf = self.fusion_col(c, n=2)
        llave = Brace(gf, DOWN, color=FOCO)
        empate = texto("empate exacto", size=22, color=FOCO, weight=BOLD).next_to(llave, DOWN, buff=0.15)
        self.decir("«Error E-4012»: BM25 dice E-4012, E-4021; los embeddings, al revés.\n"
                   "Los dos suman 1/61 + 1/62.",
                   voz="Y error E-4012. BM25 dice primero E-4012 y luego E-4021. Los embeddings, al "
                       "revés. Así que los dos documentos suman exactamente lo mismo: uno entre "
                       "sesenta y uno más uno entre sesenta y dos.")
        self.play(FadeIn(cl), FadeIn(gl), FadeIn(cd), FadeIn(gd))
        cruz = VGroup(
            Line(gl[0].get_right() + RIGHT * 0.1, gd[1].get_left() + LEFT * 0.1, color=FOCO, stroke_width=2),
            Line(gl[1].get_right() + RIGHT * 0.1, gd[0].get_left() + LEFT * 0.1, color=FOCO, stroke_width=2),
        )
        self.play(Create(cruz))
        self.play(FadeIn(cf), LaggedStart(*[FadeIn(x, shift=LEFT * 0.2) for x in gf], lag_ratio=0.3))
        self.esperar_voz()
        self.decir("Empate. El código de 01e deja E-4012 delante solo porque suma BM25\n"
                   "primero: es el orden de la suma, no un mérito de la fusión.",
                   voz="Es un empate. El código de 01e deja E-4012 delante solo porque suma primero "
                       "el ranking de BM25. Es una cuestión de orden, no un mérito de la fusión.")
        self.play(GrowFromCenter(llave), FadeIn(empate))
        self.esperar_voz()
        self.limpiar(self.f, cl, gl, cd, gd, cruz, cf, gf, llave, empate)

    # ---- 4. Medir --------------------------------------------------------------
    def medir(self):
        M = D["metricas"]
        n = len(D["prueba"])
        cab_t = rotulo(f"{n} preguntas de prueba de 01e (paráfrasis, códigos y nombres propios)",
                       size=24).move_to([0, 2.4, 0])
        xs = [-3.6, -0.6, 1.9, 4.4]
        cab = VGroup(*[texto(t, size=22, color=SUAVE).move_to([x, 1.5, 0])
                       for t, x in zip(["método", "hit@1", "hit@3", "MRR"], xs)])
        linea = Line([-5.2, 1.15, 0], [5.6, 1.15, 0], color=SUAVE, stroke_width=1.2)
        filas = VGroup()
        for k, (nom, m) in enumerate(M.items()):
            y = 0.6 - 0.7 * k
            mejor = nom == "Híbrido"
            col = OK if mejor else TINTA
            fila = VGroup(texto(nom, size=26, color=col, weight=BOLD if mejor else NORMAL).move_to([xs[0], y, 0]))
            for v, x in zip((m["hit1"], m["hit3"], m["mrr"]), xs[1:]):
                fila.add(texto(f"{v:.2f}", size=26, color=col).move_to([x, y, 0]))
            filas.add(fila)
        self.decir("Con las 12 preguntas de prueba de 01e: BM25 se queda corto,\n"
                   "los embeddings fallan en códigos y la fusión mejora a los dos.",
                   voz="Para no fiarnos de tres ejemplos, medimos con las doce preguntas de prueba "
                       "de 01e. BM25 se queda corto porque no ve paráfrasis; los embeddings fallan "
                       "en códigos y nombres propios; y la fusión mejora a los dos en las tres "
                       "métricas.")
        self.play(FadeIn(cab_t), FadeIn(cab), Create(linea))
        self.play(LaggedStart(*[FadeIn(f, shift=UP * 0.1) for f in filas], lag_ratio=0.4), run_time=1.6)
        self.esperar_voz()
        self.narrar("Pero son solo 12 preguntas escritas por nosotros: una pregunta mueve\n"
                    "las cifras 8 puntos. En tu proyecto, mide con preguntas reales.",
                    voz="Eso sí, son solo doce preguntas, y las hemos escrito nosotros: una sola "
                        "pregunta mueve las cifras ocho puntos. En un proyecto real, mide con "
                        "preguntas de quienes van a usar el sistema.")
