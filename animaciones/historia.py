"""
Película de entrada al módulo, para bloque1/00-panorama.qmd: del texto a los
agentes en doce capítulos, sobre el diagrama de las dos vías (representar
arriba, generar abajo) de animaciones/vias.py.

Los números reales (similitudes TF-IDF y de embeddings de las tres frases de la
página) salen de scripts/build_historia_anim_data.py. Los planos y puntos son
ilustración y lo dicen en pantalla.

Al acabar un render completo escribe media/historia_capitulos.json con el
segundo en que empieza cada capítulo (índice de la página).

Render (desde la raíz del proyecto):
    env -u VOZ_CLON_PYTHON -u VOZ_CLON_REF .venv/bin/manim -qm animaciones/historia.py Historia

Previsualizar solo unos capítulos (las vías quedan como si los demás hubieran pasado):
    HISTORIA_CAPS=4-6 .venv/bin/manim -ql animaciones/historia.py Historia
"""

import json
import os

import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from comun import *  # noqa: E402,F401,F403
from vias import CAPITULOS, PARADAS, Vias, cargar_datos  # noqa: E402

D = cargar_datos()
CORTAS = ["gato", "felino", "bolsa"]   # nombre corto de cada frase
GRIS = "#c5ccd3"


def num(x, dec=2):
    return f"{x:.{dec}f}".replace(".", ",")


def capitulos_pedidos():
    rango = os.environ.get("HISTORIA_CAPS")
    if not rango:
        return range(len(CAPITULOS))
    a, b = rango.split("-")
    return range(int(a), int(b) + 1)


def palabras(frase, size=34, **kw):
    """Frase como VGroup de palabras, para poder señalar palabras enteras."""
    return VGroup(*[rotulo(w, size=size, **kw) for w in frase.split()]).arrange(RIGHT, buff=0.2)


def etiqueta_ilustracion():
    return texto("ilustración", size=16, color=SUAVE, slant=ITALIC).to_corner(UR, buff=0.4).shift(DOWN * 0.7)


def punto(nombre, pos, color=TINTA, lado=RIGHT, size=20):
    d = Dot([pos[0], pos[1], 0], radius=0.07, color=color)
    lab = texto(nombre, size=size, color=color).next_to(d, lado, buff=0.08)
    return VGroup(d, lab)


class Historia(EscenaExplicada):

    # ---- Andamiaje ------------------------------------------------------------
    def construct(self):
        self.tiempos = {}
        self.vias = Vias()
        pasos = [self.cap_pregunta, self.cap_contar, self.cap_contexto, self.cap_embeddings,
                 self.cap_generar, self.cap_transformer, self.cap_frases, self.cap_escalar,
                 self.cap_instrucciones, self.cap_rag, self.cap_agentes, self.cap_mapa]
        pedidos = capitulos_pedidos()
        for k, paso in enumerate(pasos):
            if k in pedidos:
                paso()
        if len(pedidos) == len(pasos):
            salida = Path(config.media_dir) / "historia_capitulos.json"
            salida.parent.mkdir(parents=True, exist_ok=True)
            caps = [{"k": k, "titulo": CAPITULOS[k], "t": round(self.tiempos[k], 1)}
                    for k in range(len(pasos))]
            salida.write_text(json.dumps({"capitulos": caps}, ensure_ascii=False, indent=2))

    def despejar(self):
        """Quita de pantalla todo menos el papel."""
        self.esperar_voz()
        resto = [m for m in self.mobjects if not isinstance(m, ImageMobject)]
        if resto:
            self.play(*[FadeOut(m) for m in resto], run_time=0.6)
        self.titulo_actual = self.pie_actual = None

    def entrar_capitulo(self, k, frase, voz=None):
        """Vuelve a las vías, marca la parada del capítulo k y deja su título arriba."""
        self.despejar()
        self.tiempos[k] = self.renderer.time
        self.titulo(f"{k} · {CAPITULOS[k]}")
        self.vias.fijar(k - 1)
        self.play(FadeIn(self.vias), run_time=0.8)
        self.play(*self.vias.marcar(k), run_time=0.8)
        self.narrar(frase, voz=voz)
        self.quitar_pie()
        self.play(FadeOut(self.vias), run_time=0.6)

    def problema(self, t, voz=None):
        """Lo que la etapa deja sin resolver: rótulo rojo encima del pie."""
        self.esperar_voz()
        marca = texto("Lo que queda pendiente", size=19, color=RIESGO, weight=BOLD)
        marca.to_edge(DOWN, buff=1.15)
        self.play(FadeIn(marca, shift=UP * 0.1), run_time=0.4)
        self.pie(t, voz=voz)
        self.play(FadeOut(marca), run_time=0.3)

    # ---- 0. La pregunta -------------------------------------------------------
    def cap_pregunta(self):
        self.tiempos[0] = self.renderer.time
        self.portada("Del texto a los agentes",
                     "Una historia de la IA generativa en doce paradas",
                     "Bloque 1 · Panorama histórico",
                     voz="Del texto a los agentes. Una historia de la inteligencia artificial "
                         "generativa, contada en doce paradas.")
        self.titulo(CAPITULOS[0])
        frases = VGroup(*[rotulo(f, size=34) for f in D["frases"]]).arrange(DOWN, buff=0.55)
        frases.move_to(UP * 0.4)
        self.decir("Lee estas tres frases. Para ti, las dos primeras dicen casi lo mismo,\n"
                   "aunque no compartan palabras. La tercera habla de otra cosa.")
        self.play(LaggedStart(*[FadeIn(f, shift=UP * 0.1) for f in frases], lag_ratio=0.4), run_time=2)
        llave = Brace(frases[:2], LEFT, color=OK)
        parecidas = texto("parecidas", size=20, color=OK).next_to(llave, LEFT, buff=0.1)
        self.play(GrowFromCenter(llave), FadeIn(parecidas), frases[2].animate.set_color(SUAVE))
        self.narrar("Pero una máquina solo recibe letras. ¿Cómo puede saber que «gato»\n"
                    "y «felino» se parecen, y que la bolsa no tiene nada que ver?")
        self.narrar("Esta es la historia de cómo se respondió a esa pregunta, y de cómo\n"
                    "la respuesta acabó dando lugar a ChatGPT, a RAG y a los agentes.")
        self.play(FadeOut(VGroup(frases, llave, parecidas)), run_time=0.6)

        self.vias.fijar(11)
        self.play(FadeIn(self.vias), run_time=1.0)
        self.decir("La historia tiene dos líneas. Arriba, cómo representar el significado:\n"
                   "convertir texto en números que se puedan comparar.")
        self.play(Indicate(self.vias.via_a, color=CLARO, scale_factor=1.03),
                  Indicate(self.vias.nombre_a, color=CLARO), run_time=1.5)
        self.decir("Abajo, cómo generar lenguaje: predecir qué palabra viene después,\n"
                   "una y otra vez, hasta escribir un texto.")
        self.play(Indicate(self.vias.via_b, color=PROC, scale_factor=1.03),
                  Indicate(self.vias.nombre_b, color=PROC), run_time=1.5)
        self.decir("Las dos líneas se cruzan en el Transformer y se unen al final,\n"
                   "en RAG y en los agentes. Vamos parada a parada.")
        self.play(Flash(self.vias.paradas["Transformer"][0], color=FOCO, flash_radius=0.4))
        self.play(Flash(self.vias.paradas["RAG"][0], color=OK, flash_radius=0.4))
        self.esperar_voz()

    # ---- 1. Contar palabras ---------------------------------------------------
    def cap_contar(self):
        self.entrar_capitulo(1, "Primera parada, arriba a la izquierda: contar palabras.\n"
                                "Es la forma más simple de convertir texto en números.")
        # One-hot
        vocab = ["gato", "felino", "bolsa", "duerme", "alfombra", "…"]
        cab = VGroup(*[texto(w, size=17, color=SUAVE).rotate(PI / 4) for w in vocab])
        filas = VGroup()
        for i, w in enumerate(vocab[:3]):
            celdas = VGroup(*[Square(0.42, stroke_color=GRIS, stroke_width=1.2)
                              .set_fill(CLARO if j == i else FONDO, opacity=1)
                              for j in range(len(vocab))]).arrange(RIGHT, buff=0.04)
            lab = texto(w, size=22).next_to(celdas, LEFT, buff=0.3)
            filas.add(VGroup(lab, celdas))
        filas.arrange(DOWN, buff=0.22, aligned_edge=RIGHT).move_to(LEFT * 2.2 + DOWN * 0.2)
        for c, celda in zip(cab, filas[0][1]):
            c.next_to(celda, UP, buff=0.12).shift(RIGHT * 0.12)
        nombre = texto("one-hot: una casilla por palabra", size=22, color=PROC)
        nombre.next_to(VGroup(cab, filas), UP, buff=0.4)
        self.decir("One-hot: cada palabra del vocabulario tiene su casilla. «gato» enciende\n"
                   "la suya, «felino» otra distinta, y así con todas.")
        self.play(FadeIn(nombre), FadeIn(cab), LaggedStart(*[FadeIn(f) for f in filas], lag_ratio=0.3))
        self.esperar_voz()
        dist = VGroup(
            texto("gato ↔ felino: nada en común", size=22),
            texto("gato ↔ bolsa: nada en común", size=22),
        ).arrange(DOWN, buff=0.25, aligned_edge=LEFT).next_to(filas, RIGHT, buff=1.0)
        self.decir("Problema: ningún par de palabras comparte casillas. «gato» queda\n"
                   "igual de lejos de «felino» que de «bolsa».")
        self.play(FadeIn(dist[0]), run_time=0.6)
        self.play(FadeIn(dist[1]), run_time=0.6)
        self.esperar_voz()
        self.play(FadeOut(VGroup(nombre, cab, filas, dist)), run_time=0.6)

        # Bolsa de palabras con las tres frases reales
        voc = D["tfidf"]["vocabulario"]
        presentes = [set(p) for p in D["tfidf"]["palabras"]]
        lado = 0.5
        tabla = VGroup()
        for i in range(3):
            celdas = VGroup(*[Square(lado, stroke_color=GRIS, stroke_width=1)
                              .set_fill(TINTA if w in presentes[i] else FONDO,
                                        opacity=0.8 if w in presentes[i] else 1)
                              for w in voc]).arrange(RIGHT, buff=0.03)
            tabla.add(celdas)
        tabla.arrange(DOWN, buff=0.06).move_to(RIGHT * 0.6 + DOWN * 0.6)
        etiquetas = VGroup(*[texto(c, size=22).next_to(f, LEFT, buff=0.3) for c, f in zip(CORTAS, tabla)])
        cols = VGroup(*[texto(w, size=16, color=SUAVE).rotate(PI / 2.6).next_to(c, UP, buff=0.12)
                        for w, c in zip(voc, tabla[0])])
        nombre = texto("bolsa de palabras: qué palabras aparecen en cada frase", size=22, color=PROC)
        nombre.next_to(cols, UP, buff=0.35)
        self.decir("Con frases se hace igual: una fila por frase y una columna por palabra.\n"
                   "Se marca cuáles aparecen. Es la bolsa de palabras.")
        self.play(FadeIn(nombre), FadeIn(cols), FadeIn(etiquetas),
                  LaggedStart(*[FadeIn(f) for f in tabla], lag_ratio=0.3), run_time=2)
        self.esperar_voz()
        j_la = voc.index("la")
        marco = SurroundingRectangle(VGroup(cols[j_la], *[f[j_la] for f in tabla]), color=FOCO, buff=0.06)
        self.decir("Solo hay una columna que comparten las tres frases: la del artículo «la».\n"
                   "«gato» y «felino» son columnas distintas, sin relación.")
        self.play(Create(marco), *[f[j_la].animate.set_fill(FOCO, opacity=1) for f in tabla])
        self.esperar_voz()
        self.decir("TF-IDF, de los años setenta, añade pesos: lo que aparece en todas partes,\n"
                   "como «la», cuenta poco; lo raro e informativo cuenta más.")
        self.play(*[f[j_la].animate.set_fill(FOCO, opacity=0.3) for f in tabla])
        self.esperar_voz()
        self.play(FadeOut(VGroup(nombre, cols, etiquetas, tabla, marco)), run_time=0.6)

        # Matriz real de similitud
        sim = D["tfidf"]["sim"]
        matriz = self.matriz_sim(sim, "similitud TF-IDF (datos reales)")
        self.decir("Con TF-IDF se puede medir el parecido entre frases. Estos son los números\n"
                   "reales: gato y felino, 0,07. Gato y bolsa… también 0,07.",
                   voz="Con TF-IDF se puede medir el parecido entre frases. Estos son los números "
                       "reales: gato y felino, cero coma cero siete. Gato y bolsa, también cero coma cero siete.")
        self.play(FadeIn(matriz), run_time=1)
        self.esperar_voz()
        self.problema("Contar palabras no ve el significado: para TF-IDF, «felino» está igual\n"
                      "de lejos de «gato» que una noticia de bolsa.")
        self.play(FadeOut(matriz), run_time=0.5)

    def matriz_sim(self, sim, titulo, resaltar=(0, 1)):
        """Matriz 3×3 de similitudes con los nombres cortos de las frases."""
        celdas = VGroup()
        for i in range(3):
            for j in range(3):
                v = sim[i][j]
                c = Square(1.0, stroke_color=GRIS, stroke_width=1).set_fill(PROC, opacity=0.08 + 0.8 * v)
                n = texto(num(v), size=24, color="#ffffff" if v > 0.5 else TINTA).move_to(c)
                celdas.add(VGroup(c, n))
        celdas.arrange_in_grid(3, 3, buff=0.04)
        filas = VGroup(*[texto(c, size=22).next_to(celdas[3 * i], LEFT, buff=0.25) for i, c in enumerate(CORTAS)])
        cols = VGroup(*[texto(c, size=22).next_to(celdas[j], UP, buff=0.2) for j, c in enumerate(CORTAS)])
        i, j = resaltar
        marco = SurroundingRectangle(celdas[3 * i + j], color=FOCO, buff=0.03, stroke_width=4)
        tit = texto(titulo, size=20, color=SUAVE).next_to(cols, UP, buff=0.3)
        return VGroup(celdas, filas, cols, marco, tit).move_to(UP * 0.15)

    # ---- 2. La compañía de las palabras ---------------------------------------
    def cap_contexto(self):
        self.entrar_capitulo(2, "Segunda parada: una idea de los lingüistas de los años cincuenta,\n"
                                "anterior incluso a TF-IDF, que tardaría décadas en dar fruto.")
        frases = ["El ___ maúlla en el tejado.",
                  "El ___ duerme junto a la ventana.",
                  "El ___ caza ratones por la noche."]
        g = VGroup(*[rotulo(f, size=32) for f in frases]).arrange(DOWN, buff=0.4, aligned_edge=LEFT)
        g.move_to(UP * 0.7 + LEFT * 1.5)
        ejemplo = texto("frases de ejemplo", size=16, color=SUAVE, slant=ITALIC).next_to(g, DOWN, buff=0.3).align_to(g, LEFT)
        self.decir("Las palabras que aparecen en contextos parecidos significan cosas\n"
                   "parecidas. Mira estas frases con un hueco.")
        self.play(LaggedStart(*[FadeIn(f) for f in g], lag_ratio=0.3), FadeIn(ejemplo))
        self.esperar_voz()
        candidatas = VGroup(texto("gato", size=28, color=OK), texto("felino", size=28, color=OK),
                            texto("bolsa", size=28, color=RIESGO)).arrange(DOWN, buff=0.35)
        candidatas.next_to(g, RIGHT, buff=1.2)
        self.decir("En el hueco encajan «gato» y «felino». «Bolsa», no. Sin saber qué es\n"
                   "un gato, basta con ver con quién aparece cada palabra.")
        self.play(FadeIn(candidatas, shift=LEFT * 0.2))
        tachon = Line(candidatas[2].get_left(), candidatas[2].get_right(), color=RIESGO, stroke_width=4)
        self.play(Create(tachon))
        self.esperar_voz()
        self.play(FadeOut(VGroup(g, ejemplo, candidatas, tachon)), run_time=0.6)

        # Tabla de co-apariciones (ilustración)
        ctx = ["maúlla", "duerme", "caza", "cotiza", "sube"]
        valores = {"gato": [9, 7, 8, 0, 1], "felino": [6, 5, 7, 0, 1], "bolsa": [0, 0, 0, 9, 8]}
        cab = VGroup(*[texto(c, size=20, color=SUAVE) for c in ctx])
        filas = VGroup()
        for w in CORTAS:
            celdas = VGroup(*[VGroup(Square(1.05, stroke_color=GRIS, stroke_width=1)
                                     .set_fill(CLARO, opacity=v / 10),
                                     texto(str(v), size=20, color="#ffffff" if v > 5 else TINTA))
                              for v in valores[w]])
            for c in celdas:
                c[1].move_to(c[0])
            celdas.arrange(RIGHT, buff=0.04)
            filas.add(VGroup(texto(w, size=24).next_to(celdas, LEFT, buff=0.3), celdas))
        filas.arrange(DOWN, buff=0.06, aligned_edge=RIGHT).move_to(DOWN * 0.1)
        for c, celda in zip(cab, filas[0][1]):
            c.next_to(celda, UP, buff=0.15)
        nota = etiqueta_ilustracion()
        self.decir("Se puede contar: cuántas veces aparece cada palabra cerca de otras.\n"
                   "Las filas de «gato» y «felino» salen casi iguales.")
        self.play(FadeIn(cab), FadeIn(nota), LaggedStart(*[FadeIn(f) for f in filas], lag_ratio=0.3))
        marco = SurroundingRectangle(filas[:2], color=OK, buff=0.08)
        self.play(Create(marco))
        self.esperar_voz()
        self.problema("Con un vocabulario real, estas tablas tienen cientos de miles de\n"
                      "columnas, casi todas vacías. Hacía falta algo más compacto.")
        self.play(FadeOut(VGroup(cab, filas, marco, nota)), run_time=0.5)

    # ---- 3. Embeddings densos -------------------------------------------------
    def cap_embeddings(self):
        self.entrar_capitulo(3, "Tercera parada: word2vec, en 2013, con precedentes como Bengio\n"
                                "en 2003. Aquí nacen los embeddings.")
        larga = VGroup(*[Square(0.22, stroke_color=GRIS, stroke_width=0.8)
                         .set_fill(TINTA if k in (3, 11, 17) else FONDO, opacity=1)
                         for k in range(36)]).arrange(RIGHT, buff=0.02).move_to(UP * 1.0)
        lab_l = texto("contar: miles de casillas, casi todas vacías", size=20, color=SUAVE).next_to(larga, UP, buff=0.2)
        corta = VGroup(*[Square(0.45, stroke_color=GRIS, stroke_width=1).set_fill(c, opacity=o)
                         for c, o in [(CLARO, 0.9), (FOCO, 0.5), (CLARO, 0.3), (FOCO, 0.8), (CLARO, 0.6),
                                      (CLARO, 0.2), (FOCO, 0.4), (CLARO, 0.7)]])
        corta.arrange(RIGHT, buff=0.03).move_to(DOWN * 0.8)
        lab_c = texto("embedding: unos cientos de números, todos con información", size=20, color=PROC)
        lab_c.next_to(corta, DOWN, buff=0.2)
        self.decir("En vez de contar, una red neuronal aprende un vector corto y denso\n"
                   "para cada palabra, intentando adivinar las palabras de su alrededor.")
        self.play(FadeIn(larga), FadeIn(lab_l))
        self.play(TransformFromCopy(larga, corta), FadeIn(lab_c), run_time=1.5)
        self.esperar_voz()
        self.play(FadeOut(VGroup(larga, lab_l, corta, lab_c)), run_time=0.5)

        # El plano (ilustración)
        grupos = {
            CLARO: [("gato", (-4.2, 1.2)), ("felino", (-3.6, 1.6)), ("perro", (-4.6, 0.6)), ("ratón", (-3.4, 0.7))],
            PROC: [("bolsa", (3.2, 1.4)), ("acciones", (3.9, 0.8)), ("euro", (2.8, 0.6)), ("mercado", (4.1, 1.7))],
            OK: [("rey", (-1.0, -1.2)), ("reina", (0.8, -1.5)), ("hombre", (-1.5, -0.1)), ("mujer", (0.3, -0.4))],
        }
        nubes = VGroup()
        for color, pals in grupos.items():
            for w, pos in pals:
                nubes.add(punto(w, pos, color=color, lado=UP if color == OK else RIGHT))
        marco = Rectangle(width=11, height=4.6, stroke_color=GRIS, stroke_width=1).move_to(DOWN * 0.1)
        nota = etiqueta_ilustracion()
        self.decir("Lo sorprendente: las palabras que comparten contextos acaban juntas.\n"
                   "Animales por un lado, finanzas por otro.")
        self.play(Create(marco), FadeIn(nota))
        self.play(LaggedStart(*[FadeIn(p, scale=0.6) for p in nubes], lag_ratio=0.08), run_time=2.5)
        self.esperar_voz()
        pos = {w: p for pals in grupos.values() for w, p in pals}

        def flecha(a, b):
            return Arrow([*pos[a], 0], [*pos[b], 0], buff=0.12, color=FOCO, stroke_width=4)

        self.decir("Hasta las relaciones se vuelven direcciones: de «hombre» a «mujer» hay\n"
                   "la misma flecha que de «rey» a «reina».")
        self.play(GrowArrow(flecha("hombre", "mujer")))
        f2 = flecha("rey", "reina")
        self.play(GrowArrow(f2))
        self.esperar_voz()
        self.narrar("La cuenta famosa: rey − hombre + mujer ≈ reina.",
                    voz="La cuenta famosa: rey, menos hombre, más mujer, da aproximadamente reina.")
        self.play(*[FadeOut(m) for m in self.mobjects if isinstance(m, Arrow)], run_time=0.4)

        banco = punto("banco", (0.0, 1.3), color=RIESGO, size=24)
        f_parque = texto("«Me senté en el banco del parque»", size=18, color=SUAVE).move_to([-2.6, 2.2, 0])
        f_dinero = texto("«El banco subió los intereses»", size=18, color=SUAVE).move_to([2.6, 2.4, 0])
        a1 = Arrow(f_parque.get_bottom(), banco[0].get_center(), buff=0.12, color=SUAVE, stroke_width=2.5)
        a2 = Arrow(f_dinero.get_bottom(), banco[0].get_center(), buff=0.12, color=SUAVE, stroke_width=2.5)
        self.decir("Pero cada palabra tiene un único vector. «Banco» cae en el mismo punto\n"
                   "hablemos de un parque o de dinero.")
        self.play(FadeIn(banco, scale=0.6))
        self.play(FadeIn(f_parque), GrowArrow(a1))
        self.play(FadeIn(f_dinero), GrowArrow(a2))
        self.esperar_voz()
        self.problema("Un vector por palabra, sin importar la frase. Hacía falta que el vector\n"
                      "dependiera del contexto en que aparece cada palabra.")

    # ---- 4. Generar lenguaje --------------------------------------------------
    def cap_generar(self):
        self.entrar_capitulo(4, "Cambiamos de vía. Abajo empieza la otra historia: no representar\n"
                                "el texto, sino generarlo.")
        # N-gramas
        contexto = palabras("El gato duerme sobre la")
        hueco = rotulo("___", size=34, color=FOCO)
        frase = VGroup(contexto, hueco).arrange(RIGHT, buff=0.2).move_to(UP * 1.8)
        opciones = [("alfombra", 0.42), ("cama", 0.31), ("mesa", 0.18), ("bolsa", 0.01)]
        barras = VGroup()
        for k, (w, p) in enumerate(opciones):
            b = Rectangle(width=max(p * 9, 0.05), height=0.4, stroke_width=0).set_fill(PROC, opacity=0.85)
            b.move_to([-1.5, 0.6 - 0.58 * k, 0], aligned_edge=LEFT)
            fila = VGroup(texto(w, size=22).next_to(b, LEFT, buff=0.3).align_to([-1.8, 0, 0], RIGHT), b,
                          texto(num(p), size=20, color=SUAVE).next_to(b, RIGHT, buff=0.25))
            barras.add(fila)
        nota = etiqueta_ilustracion()
        self.decir("Shannon, en 1948: predecir la palabra siguiente contando qué suele venir\n"
                   "detrás de las anteriores. Es un modelo de n-gramas.")
        self.play(FadeIn(frase), FadeIn(nota))
        self.play(LaggedStart(*[GrowFromEdge(f, LEFT) for f in barras], lag_ratio=0.2), run_time=1.5)
        self.esperar_voz()
        ventana = SurroundingRectangle(contexto[-2:], color=FOCO, buff=0.08)
        self.decir("Pero solo miraba dos o tres palabras hacia atrás. Lo que había antes\n"
                   "en la frase, o en el párrafo, se perdía.")
        self.play(Create(ventana), contexto[:-2].animate.set_opacity(0.3))
        self.esperar_voz()
        self.play(FadeOut(VGroup(frase, barras, ventana, nota)), run_time=0.5)

        # RNN: memoria que se desvanece
        lista = "El gato que vi ayer en casa de mi abuela duerme".split()
        fila = VGroup(*[texto(w, size=26) for w in lista]).arrange(RIGHT, buff=0.22).move_to(UP * 1.9)
        caja = RoundedRectangle(corner_radius=0.15, width=9.5, height=1.1, stroke_color=PROC,
                                fill_color=PROC, fill_opacity=0.08).move_to(DOWN * 0.6)
        lab = texto("memoria de la red", size=20, color=PROC).next_to(caja, DOWN, buff=0.15)
        self.decir("Las redes recurrentes leen palabra a palabra y llevan una memoria.\n"
                   "Las LSTM, en 1997, la hicieron bastante más duradera.")
        self.play(FadeIn(fila.set_opacity(0.35)), Create(caja), FadeIn(lab))
        dentro = VGroup()
        for k, w in enumerate(fila):
            chip = w.copy().set_opacity(1).scale(0.8)
            dentro.add(chip)
            objetivo = dentro.copy().arrange(RIGHT, buff=0.12)
            if objetivo.width > caja.width - 0.3:
                objetivo.scale_to_fit_width(caja.width - 0.3)
            objetivo.move_to(caja)
            anims = [w.animate.set_opacity(1).set_color(FOCO)]
            for i, (c, o) in enumerate(zip(dentro, objetivo)):
                edad = len(dentro) - 1 - i
                anims.append(c.animate.move_to(o).set_width(o.width).set_opacity(max(0.08, 1 - 0.13 * edad)))
            if k > 0:
                anims.append(fila[k - 1].animate.set_color(TINTA))
            self.play(*anims, run_time=0.35)
        self.esperar_voz()
        self.narrar("Aun así, en frases largas, lo del principio se va borrando: al leer\n"
                    "«duerme», del «gato» apenas queda rastro.")
        self.play(FadeOut(VGroup(fila, caja, lab, dentro)), run_time=0.5)

        # Atención en traducción
        origen = VGroup(*[texto(w, size=30) for w in ["El", "gato", "duerme"]]).arrange(RIGHT, buff=0.8).move_to(UP * 1.3)
        destino = VGroup(*[texto(w, size=30, color=PROC) for w in ["The", "cat", "sleeps"]]).arrange(RIGHT, buff=0.8).move_to(DOWN * 1.0)
        self.decir("En 2014, para traducir, llegó la atención: al escribir cada palabra,\n"
                   "el modelo mira las de la frase original que más le sirven.")
        self.play(FadeIn(origen))
        pesos = [[0.8, 0.1, 0.1], [0.1, 0.85, 0.05], [0.05, 0.1, 0.85]]
        arcos_previos = VGroup()
        for j, w in enumerate(destino):
            arcos = VGroup(*[Line(origen[i].get_bottom(), w.get_top(), buff=0.1, color=FOCO,
                                  stroke_width=1 + 9 * pesos[j][i], stroke_opacity=0.25 + 0.75 * pesos[j][i])
                             for i in range(3)])
            self.play(FadeOut(arcos_previos), FadeIn(w), Create(arcos), run_time=0.8)
            arcos_previos = arcos
        self.esperar_voz()
        self.problema("Pero la red sigue leyendo de una en una: es lento y no se puede\n"
                      "repartir el trabajo entre muchos procesadores.")
        self.play(FadeOut(VGroup(origen, destino, arcos_previos)), run_time=0.5)

    # ---- 5. Transformer -------------------------------------------------------
    def cap_transformer(self):
        self.entrar_capitulo(5, "El cruce de las dos vías: el Transformer, en 2017. Casi todo lo\n"
                                "que viene después se construye sobre él.")
        lista = "El banco subió los intereses".split()
        fila = VGroup(*[texto(w, size=32) for w in lista]).arrange(RIGHT, buff=0.7).move_to(UP * 0.2)
        arcos = VGroup()
        for i in range(len(fila)):
            for j in range(i + 1, len(fila)):
                arcos.add(ArcBetweenPoints(fila[i].get_top() + UP * 0.1, fila[j].get_top() + UP * 0.1,
                                           angle=-PI / 2.2, color=PROC, stroke_width=2, stroke_opacity=0.5))
        self.decir("La idea: dejar de leer palabra a palabra. Todas las palabras se miran\n"
                   "entre sí a la vez, con atención. Y eso se puede calcular en paralelo.")
        self.play(FadeIn(fila))
        self.play(LaggedStart(*[Create(a) for a in arcos], lag_ratio=0.05), run_time=1.5)
        self.esperar_voz()
        i_b, i_i = 1, 4
        clave = ArcBetweenPoints(fila[i_b].get_top() + UP * 0.1, fila[i_i].get_top() + UP * 0.1,
                                 angle=-PI / 2.2, color=FOCO, stroke_width=7)
        self.decir("Así «banco» puede fijarse directamente en «intereses», aunque estén lejos,\n"
                   "y saber de qué banco se habla.")
        self.play(arcos.animate.set_stroke(opacity=0.15), Create(clave),
                  fila[i_b].animate.set_color(FOCO), fila[i_i].animate.set_color(FOCO))
        self.esperar_voz()
        self.narrar("Cómo funciona por dentro, paso a paso, lo verás en los vídeos\n"
                    "de atención del Bloque 1.")
        self.play(FadeOut(VGroup(fila, arcos, clave)), run_time=0.5)

        # Dos ramas
        nucleo = RoundedRectangle(corner_radius=0.15, width=2.6, height=1.0, fill_color=FOCO,
                                  fill_opacity=0.9, stroke_width=0).move_to(LEFT * 3.5)
        t_nucleo = texto("Transformer", size=26, color="#ffffff").move_to(nucleo)
        enc = VGroup(rotulo("encoder → BERT (2018)", size=28, color=CLARO),
                     texto("lee la frase entera y la representa", size=20, color=SUAVE)).arrange(DOWN, buff=0.12)
        dec = VGroup(rotulo("decoder → GPT (2018)", size=28, color=PROC),
                     texto("escribe palabra a palabra", size=20, color=SUAVE)).arrange(DOWN, buff=0.12)
        enc.move_to(RIGHT * 2.3 + UP * 1.4)
        dec.move_to(RIGHT * 2.3 + DOWN * 1.4)
        f_enc = Arrow(nucleo.get_right(), enc.get_left(), buff=0.2, color=CLARO)
        f_dec = Arrow(nucleo.get_right(), dec.get_left(), buff=0.2, color=PROC)
        self.decir("De aquí salen dos familias. La mitad que lee, el encoder, da BERT:\n"
                   "vuelve a la vía de arriba. La mitad que escribe, el decoder, da GPT.",
                   voz="De aquí salen dos familias. La mitad que lee, el encoder, da BERT, "
                       "que vuelve a la vía de arriba. La mitad que escribe, el decoder, da GPT.")
        self.play(FadeIn(nucleo), FadeIn(t_nucleo))
        self.play(GrowArrow(f_enc), FadeIn(enc))
        self.play(GrowArrow(f_dec), FadeIn(dec))
        self.esperar_voz()
        self.play(FadeOut(VGroup(nucleo, t_nucleo, enc, dec, f_enc, f_dec)), run_time=0.5)

        # Los dos «banco» se separan (ilustración)
        marco = Rectangle(width=11, height=4.4, stroke_color=GRIS, stroke_width=1).move_to(DOWN * 0.1)
        nota = etiqueta_ilustracion()
        parque = VGroup(punto("parque", (-3.8, 1.0), color=OK), punto("silla", (-4.4, 0.2), color=OK))
        dinero = VGroup(punto("préstamo", (3.4, 1.1), color=PROC), punto("intereses", (4.0, 0.3), color=PROC))
        b1 = punto("banco", (0, 0.6), color=RIESGO, size=22)
        b2 = punto("banco", (0, 0.6), color=RIESGO, size=22)
        self.decir("Con BERT, y antes con ELMo, cada palabra recibe un vector según su\n"
                   "frase. Los dos «banco» del capítulo anterior por fin se separan.")
        self.play(Create(marco), FadeIn(nota), FadeIn(parque), FadeIn(dinero), FadeIn(b1), FadeIn(b2))
        self.play(b1.animate.move_to([-2.6, 0.4, 0]).set_color(OK),
                  b2.animate.move_to([2.3, 0.6, 0]).set_color(PROC), run_time=1.5)
        self.esperar_voz()
        self.problema("BERT da un vector por palabra. Para comparar frases enteras,\n"
                      "y buscar entre millones, todavía no servía bien.")
        self.play(FadeOut(VGroup(marco, nota, parque, dinero, b1, b2)), run_time=0.5)

    # ---- 6. De palabras a frases ----------------------------------------------
    def cap_frases(self):
        self.entrar_capitulo(6, "Volvemos arriba: Sentence-BERT, en 2019, y después E5.\n"
                                "De palabras sueltas a frases enteras.")
        marco = Rectangle(width=11, height=4.4, stroke_color=GRIS, stroke_width=1).move_to(DOWN * 0.1)
        nota = etiqueta_ilustracion()
        frases = VGroup(*[texto(f, size=20) for f in D["frases"]]).arrange(DOWN, buff=0.3).move_to(UP * 0.4)
        destinos = [(-3.2, 0.9), (-2.5, 0.3), (3.4, -0.8)]
        colores = [OK, OK, PROC]
        puntos = VGroup(*[punto(c, p, color=col, size=22) for c, p, col in zip(CORTAS, destinos, colores)])
        self.decir("Se entrena el modelo con pares de frases que dicen lo mismo, para que\n"
                   "acaben cerca. Cada frase entera se convierte en un solo punto.")
        self.play(FadeIn(frases))
        self.play(Create(marco), FadeIn(nota))
        self.play(*[ReplacementTransform(f, p) for f, p in zip(frases, puntos)], run_time=1.5)
        self.esperar_voz()
        self.play(FadeOut(VGroup(marco, nota, puntos)), run_time=0.5)

        izq = self.matriz_sim(D["tfidf"]["sim"], "TF-IDF (capítulo 1)").scale(0.75).move_to(LEFT * 3.2 + DOWN * 0.2)
        der = self.matriz_sim(D["embeddings"]["sim"], "embeddings de frase").scale(0.75).move_to(RIGHT * 3.2 + DOWN * 0.2)
        real = texto("datos reales: las tres frases de la página", size=18, color=SUAVE).move_to(UP * 2.4)
        e = D["embeddings"]["sim"]
        t = D["tfidf"]["sim"]
        self.decir(f"Los números reales. Gato y felino: {num(t[0][1])} con TF-IDF, {num(e[0][1])}\n"
                   f"con embeddings. La bolsa se queda lejos: {num(e[0][2])}.",
                   voz="Los números reales. Gato y felino: cero coma cero siete con TF-IDF, "
                       "y cero coma setenta y seis con embeddings. La bolsa se queda lejos: cero coma cero seis.")
        self.play(FadeIn(real), FadeIn(izq))
        self.play(FadeIn(der))
        self.esperar_voz()
        self.narrar("La pregunta del principio, resuelta: la máquina ya sabe que «gato»\n"
                    "y «felino» hablan de lo mismo.")
        self.play(FadeOut(VGroup(izq, der, real)), run_time=0.5)

        # Búsqueda semántica
        rng = np.random.default_rng(3)
        nube = VGroup(*[Dot([x, y, 0], radius=0.05, color=SUAVE)
                        for x, y in zip(rng.uniform(-5, 5, 60), rng.uniform(-1.9, 1.7, 60))])
        consulta = punto("¿dónde duerme mi gato?", (0.4, 0.2), color=FOCO, size=22, lado=UP)
        consulta[1].set_stroke(FONDO, width=6, background=True)
        cerca = sorted(nube, key=lambda d: np.linalg.norm(d.get_center() - consulta[0].get_center()))[:3]
        lineas = VGroup(*[Line(consulta[0].get_center(), d.get_center(), color=FOCO, stroke_width=3)
                          for d in cerca])
        nota = etiqueta_ilustracion()
        self.decir("Guarda millones de frases así y tienes una base de datos vectorial:\n"
                   "una pregunta encuentra a sus vecinas por significado, no por palabras.")
        self.play(FadeIn(nube), FadeIn(nota), run_time=1)
        self.play(FadeIn(consulta, scale=0.6))
        self.play(Create(lineas), *[d.animate.set_color(FOCO).scale(1.6) for d in cerca])
        self.bring_to_front(consulta)
        self.esperar_voz()
        self.narrar("Los vídeos de embeddings y de índices vectoriales del Bloque 1\n"
                    "lo cuentan en detalle.")
        self.problema("Buscar no es responder: encuentra los textos que hablan de tu pregunta,\n"
                      "pero no escribe la respuesta.")
        self.play(FadeOut(VGroup(nube, consulta, lineas, nota)), run_time=0.5)

    # ---- 7. Escalar -----------------------------------------------------------
    def cap_escalar(self):
        self.entrar_capitulo(7, "Abajo otra vez, con GPT. ¿Qué pasa si el decoder se hace\n"
                                "enorme y se entrena con medio internet?")
        prompt = ["La", "capital", "de", "Francia", "es"]
        nuevos = ["París", ",", "una", "ciudad", "con"]
        fila = VGroup(*[texto(w, size=30) for w in prompt]).arrange(RIGHT, buff=0.22).move_to(UP * 1.6 + LEFT * 2)
        caja = RoundedRectangle(corner_radius=0.15, width=2.4, height=0.9, fill_color=PROC,
                                fill_opacity=0.9, stroke_width=0).move_to(DOWN * 0.6 + LEFT * 2)
        t_caja = texto("modelo", size=24, color="#ffffff").move_to(caja)
        self.decir("Un GPT hace una sola cosa: predecir el siguiente token, añadirlo\n"
                   "al texto y repetir. Así, token a token, escribe.")
        self.play(FadeIn(fila), FadeIn(caja), FadeIn(t_caja))
        for w in nuevos:
            nuevo = texto(w, size=30, color=FOCO).next_to(caja, RIGHT, buff=0.4)
            entra = Arrow(fila.get_bottom(), caja.get_top(), buff=0.1, color=SUAVE, stroke_width=2)
            self.play(FadeIn(entra), FadeIn(nuevo, shift=RIGHT * 0.2), run_time=0.35)
            self.play(nuevo.animate.next_to(fila, RIGHT, buff=0.22), FadeOut(entra), run_time=0.45)
            fila.add(nuevo)
        self.esperar_voz()
        self.play(FadeOut(VGroup(fila, caja, t_caja)), run_time=0.5)

        # Escala: parámetros publicados (escala logarítmica)
        modelos = [("GPT", 2018, 117e6, "117 millones"), ("GPT-2", 2019, 1.5e9, "1.500 millones"),
                   ("GPT-3", 2020, 175e9, "175.000 millones")]
        barras = VGroup()
        for nombre, anio, n, lab in modelos:
            alto = (np.log10(n) - 7.5) * 0.9
            b = Rectangle(width=1.3, height=alto, stroke_width=0).set_fill(PROC, opacity=0.85)
            g = VGroup(b, texto(lab, size=18).next_to(b, UP, buff=0.12),
                       texto(f"{nombre} ({anio})", size=20, color=TINTA).next_to(b, DOWN, buff=0.15))
            barras.add(g)
        barras.arrange(RIGHT, buff=1.0, aligned_edge=DOWN).move_to(DOWN * 0.2 + LEFT * 2.2)
        eje = texto("parámetros (escala logarítmica)", size=17, color=SUAVE).next_to(barras, UP, buff=0.35)
        self.decir("De 2018 a 2020, el mismo objetivo con más de mil veces más parámetros\n"
                   "y muchísimos más textos.")
        self.play(FadeIn(eje), LaggedStart(*[GrowFromEdge(g, DOWN) for g in barras], lag_ratio=0.4), run_time=2)
        self.esperar_voz()
        caps = VGroup(*[texto(c, size=22, color=OK) for c in
                        ["traducir", "resumir", "programar", "aprender de pocos ejemplos"]])
        caps.arrange(DOWN, buff=0.3, aligned_edge=LEFT).move_to(RIGHT * 4.2 + DOWN * 0.1)
        self.decir("Y aparecieron capacidades que nadie había programado a mano: traducir,\n"
                   "resumir, escribir código, aprender de unos pocos ejemplos.")
        self.play(LaggedStart(*[FadeIn(c, shift=LEFT * 0.2) for c in caps], lag_ratio=0.3), run_time=1.5)
        self.esperar_voz()
        self.narrar("El vídeo de generación del Bloque 1 enseña este bucle por dentro.")
        self.problema("Pero GPT-3 completaba texto. Si le hacías una pregunta, podía\n"
                      "responder… o seguir escribiendo más preguntas.")
        self.play(FadeOut(VGroup(barras, eje, caps)), run_time=0.5)

    # ---- 8. Seguir instrucciones ----------------------------------------------
    def cap_instrucciones(self):
        self.entrar_capitulo(8, "Siguiente parada, 2022: de completar texto a seguir instrucciones.")
        pedido = VGroup(texto("Explica qué es un embedding.", size=26)).move_to(UP * 2.0)
        marco = SurroundingRectangle(pedido, color=TINTA, buff=0.2, corner_radius=0.1)
        base = VGroup(texto("modelo que completa", size=20, color=RIESGO),
                      texto("Explica qué es un vector.\nExplica qué es una matriz.\nExplica qué es…",
                            size=20, color=SUAVE, line_spacing=0.9)).arrange(DOWN, buff=0.25, aligned_edge=LEFT)
        inst = VGroup(texto("modelo que sigue instrucciones", size=20, color=OK),
                      texto("Un embedding es una lista de números\nque representa el significado de un texto…",
                            size=20, color=TINTA, line_spacing=0.9)).arrange(DOWN, buff=0.25, aligned_edge=LEFT)
        base.move_to(LEFT * 3.4 + DOWN * 0.3)
        inst.move_to(RIGHT * 2.8 + DOWN * 0.3)
        self.decir("La misma petición, dos modelos. El que solo completa la trata como el\n"
                   "comienzo de una lista. El que sigue instrucciones, responde.")
        self.play(FadeIn(pedido), Create(marco))
        self.play(FadeIn(base, shift=DOWN * 0.1))
        self.play(FadeIn(inst, shift=DOWN * 0.1))
        self.esperar_voz()
        self.play(FadeOut(VGroup(pedido, marco, base, inst)), run_time=0.5)

        pasos = ["el modelo propone\nvarias respuestas", "personas eligen\nla mejor", "el modelo se ajusta\npara preferirla"]
        cajas = VGroup()
        for t in pasos:
            c = RoundedRectangle(corner_radius=0.15, width=3.2, height=1.2, fill_color=PROC,
                                 fill_opacity=0.12, stroke_color=PROC)
            cajas.add(VGroup(c, texto(t, size=20, line_spacing=0.9).move_to(c)))
        cajas.arrange(RIGHT, buff=0.9).move_to(UP * 0.2)
        flechas = VGroup(*[Arrow(a.get_right(), b.get_left(), buff=0.1, color=PROC) for a, b in zip(cajas[:-1], cajas[1:])])
        vuelta = CurvedArrow(cajas[-1].get_bottom() + DOWN * 0.05, cajas[0].get_bottom() + DOWN * 0.05,
                             angle=-PI / 3, color=PROC)
        self.decir("InstructGPT: el modelo propone respuestas, personas eligen las mejores\n"
                   "y el modelo se ajusta para preferirlas. Es el RLHF.")
        self.play(LaggedStart(*[FadeIn(c) for c in cajas], lag_ratio=0.4), run_time=1.5)
        self.play(*[GrowArrow(f) for f in flechas], Create(vuelta))
        self.esperar_voz()
        chat = rotulo("ChatGPT · noviembre de 2022", size=30, color=FOCO).move_to(DOWN * 1.6)
        self.narrar("En noviembre de 2022, ChatGPT puso esto al alcance de todo el mundo.")
        self.play(FadeIn(chat, scale=0.9))
        self.problema("El modelo solo sabe lo que vio al entrenar. Y cuando no lo sabe,\n"
                      "a veces se lo inventa con total seguridad.")
        self.play(FadeOut(VGroup(cajas, flechas, vuelta, chat)), run_time=0.5)

    # ---- 9. RAG ---------------------------------------------------------------
    def cap_rag(self):
        self.entrar_capitulo(9, "Las dos vías se unen. RAG, de 2020: primero recuperar,\n"
                                "después generar.")
        pregunta = texto("¿Cuánto cuesta una\ntransferencia internacional?", size=24, line_spacing=0.9)
        buscar = VGroup(RoundedRectangle(corner_radius=0.15, width=2.8, height=1.1, fill_color=CLARO,
                                         fill_opacity=0.9, stroke_width=0),
                        texto("buscar\n(embeddings)", size=22, color="#ffffff", line_spacing=0.9))
        doc = VGroup(Rectangle(width=3.8, height=1.5, stroke_color=TINTA, stroke_width=1.2).set_fill("#ffffff", 1),
                     texto("Las transferencias internacionales\ntienen una comisión del 2 %\ndel importe.",
                           size=18, line_spacing=0.85))
        llm = VGroup(RoundedRectangle(corner_radius=0.15, width=2.8, height=1.1, fill_color=PROC,
                                      fill_opacity=0.9, stroke_width=0),
                     texto("generar\n(LLM)", size=22, color="#ffffff", line_spacing=0.9))
        resp = texto("Un 2 % del importe.\nFuente: FAQ del banco.", size=24, color=OK, line_spacing=0.9)
        doc[1].scale_to_fit_width(doc[0].width - 0.4)
        for g in (buscar, doc, llm):
            g[1].move_to(g[0])
        pregunta.move_to([-4.6, 1.3, 0])
        buscar.move_to([-0.9, 1.3, 0])
        doc.move_to([3.6, 1.3, 0])
        llm.move_to([0.6, -1.3, 0])
        resp.move_to([4.6, -1.3, 0])
        fila = VGroup(pregunta, buscar, doc, llm, resp)
        flechas = VGroup(
            Arrow(pregunta.get_right(), buscar.get_left(), buff=0.15, color=SUAVE, stroke_width=3),
            Arrow(buscar.get_right(), doc.get_left(), buff=0.15, color=SUAVE, stroke_width=3),
            Arrow(doc.get_bottom(), llm.get_right(), buff=0.15, color=SUAVE, stroke_width=3),
            Arrow(llm.get_right(), resp.get_left(), buff=0.15, color=SUAVE, stroke_width=3),
        )
        f_preg = Arrow(pregunta.get_bottom(), llm.get_left(), buff=0.15, color=SUAVE, stroke_width=3)
        self.decir("Llega una pregunta. Primero se busca, con embeddings, entre tus propios\n"
                   "documentos: es la vía de arriba.")
        self.play(FadeIn(pregunta))
        self.play(GrowArrow(flechas[0]), FadeIn(buscar))
        self.play(GrowArrow(flechas[1]), FadeIn(doc, shift=RIGHT * 0.2))
        self.esperar_voz()
        self.decir("Después, el modelo escribe la respuesta apoyándose en lo encontrado:\n"
                   "es la vía de abajo. Y puede decir de dónde lo ha sacado.")
        self.play(GrowArrow(flechas[2]), GrowArrow(f_preg), FadeIn(llm))
        self.play(GrowArrow(flechas[3]), FadeIn(resp, shift=RIGHT * 0.2))
        self.esperar_voz()
        self.narrar("Responde con información actual y tuya, no solo con lo que vio al entrenar.\n"
                    "Lo construirás en el Bloque 3; el vídeo de RAG lo enseña por dentro.")
        self.problema("Pero solo busca y responde. ¿Y si hace falta calcular, consultar\n"
                      "una base de datos o hacer algo en otro sistema?")
        self.play(FadeOut(VGroup(fila, flechas, f_preg)), run_time=0.5)

    # ---- 10. Agentes ----------------------------------------------------------
    def cap_agentes(self):
        self.entrar_capitulo(10, "Última parada: los agentes. El modelo ya no solo responde: actúa.")
        nombres = ["pensar", "usar una\nherramienta", "observar\nel resultado"]
        colores = [PROC, FOCO, CLARO]
        centro = UP * 0.1 + LEFT * 2.6
        nodos = VGroup()
        for k, (t, c) in enumerate(zip(nombres, colores)):
            ang = PI / 2 + k * 2 * PI / 3
            pos = centro + 1.7 * np.array([np.cos(ang), np.sin(ang), 0])
            circ = Circle(radius=0.75, color=c, fill_color=c, fill_opacity=0.15).move_to(pos)
            nodos.add(VGroup(circ, texto(t, size=16, line_spacing=0.9).move_to(pos)))
        arcos = VGroup()
        for k in range(3):
            a, b = nodos[k][0].get_center(), nodos[(k + 1) % 3][0].get_center()
            u = (b - a) / np.linalg.norm(b - a)
            arcos.add(CurvedArrow(a + 0.8 * u, b - 0.8 * u, angle=PI / 5, color=SUAVE, stroke_width=4))
        tarea = texto("«¿Cuántas ventas hubo en marzo?»", size=20, color=TINTA).move_to(RIGHT * 3.4 + UP * 1.8)
        traza = VGroup(
            texto("pensar: necesito la tabla de ventas", size=18, color=PROC),
            texto("herramienta: consulta SQL", size=18, color=FOCO),
            texto("observar: 1.284 filas", size=18, color=CLARO),
            texto("respuesta: 1.284 ventas", size=18, color=OK),
        ).arrange(DOWN, buff=0.22, aligned_edge=LEFT).next_to(tarea, DOWN, buff=0.4).align_to(tarea, LEFT)
        self.decir("ReAct, en 2022: el modelo razona, elige una herramienta, mira el resultado\n"
                   "y decide el siguiente paso. Así, en bucle, hasta terminar.")
        self.play(LaggedStart(*[FadeIn(n) for n in nodos], lag_ratio=0.3), FadeIn(tarea))
        self.play(*[Create(a) for a in arcos])
        for k, linea in enumerate(traza):
            anims = [FadeIn(linea, shift=LEFT * 0.1)]
            if k < 3:
                anims.append(Indicate(nodos[k], color=colores[k], scale_factor=1.08))
            self.play(*anims, run_time=0.7)
        self.esperar_voz()
        self.narrar("Con el tool calling, en 2023, y con MCP, en 2024, conectar herramientas\n"
                    "a un modelo se ha vuelto un estándar. Todo el Bloque 2 trata de esto.")
        self.problema("Un agente que actúa también puede equivocarse al actuar. Hay que\n"
                      "evaluarlo, vigilarlo y documentarlo: de eso va el Bloque 4.")
        self.play(FadeOut(VGroup(nodos, arcos, tarea, traza)), run_time=0.5)

    # ---- 11. Mapa del módulo --------------------------------------------------
    def cap_mapa(self):
        self.despejar()
        self.tiempos[11] = self.renderer.time
        self.titulo(f"11 · {CAPITULOS[11]}")
        self.vias.fijar(11)
        self.play(FadeIn(self.vias), run_time=0.8)
        bloques = [
            ("Bloque 1 · Fundamentos", ["contar", "contexto", "word2vec", "n-gramas", "RNN/LSTM", "atención",
                                         "Transformer", "BERT", "GPT", "SBERT/E5", "GPT-3"],
             "Bloque 1: el Transformer, los LLM, los embeddings y la búsqueda vectorial.\n"
             "Casi toda la historia que acabas de ver."),
            ("Bloque 2 · Orquestación", ["ChatGPT", "agentes"],
             "Bloque 2: cómo dar instrucciones a un modelo, conectarle herramientas\n"
             "y construir agentes."),
            ("Bloque 3 · Aplicaciones", ["RAG"],
             "Bloque 3: RAG en serio, datos sintéticos y cómo adaptar un modelo\n"
             "a tu problema."),
        ]
        rotulo_bloque = None
        for nombre, paradas, frase in bloques:
            nuevo = rotulo(nombre, size=30, color=FOCO).move_to(DOWN * 2.6)
            anims = self.vias.resaltar(paradas, FOCO)
            if rotulo_bloque is None:
                anims.append(FadeIn(nuevo))
            else:
                anims.append(ReplacementTransform(rotulo_bloque, nuevo))
            self.decir(frase)
            self.play(*anims, run_time=0.8)
            rotulo_bloque = nuevo
            self.esperar_voz()
        b4 = rotulo("Bloque 4 · Gobernanza", size=30, color=OK).move_to(DOWN * 2.6)
        marco = SurroundingRectangle(self.vias, color=OK, buff=0.25, corner_radius=0.15)
        self.decir("Y el Bloque 4 abarca todo el mapa: evaluar, controlar las alucinaciones,\n"
                   "proteger los datos y desplegar lo que construyas.")
        self.play(*self.vias.resaltar([p.nombre for p in PARADAS], TINTA),
                  ReplacementTransform(rotulo_bloque, b4), Create(marco), run_time=1)
        self.esperar_voz()
        self.cierre("Representar y generar: dos historias que hoy trabajan juntas.",
                    sigue="Bloque 1 · Fundamentos",
                    voz="Representar y generar: dos historias que hoy trabajan juntas. "
                        "Empezamos por los fundamentos.")

