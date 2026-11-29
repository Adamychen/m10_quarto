"""
Animación del índice vectorial, para bloque1/01d-vectordb.qmd (@sec-knn-vs-ann).

Idea intuitiva: buscar rápido entre millones de vectores consiste en elegir qué
parte se mira. El riesgo es que el vecino correcto quede fuera, y cada índice
tiene una perilla que cambia velocidad por exactitud. Eso se mide.

Cuatro partes, con el FAQ del banco de 01c/01d y la consulta «¿Cuánto cobran
por enviar dinero al extranjero?»:
  1. Exacto: compara con todos. O(n); la nube crece y con ella el coste.
  2. IVF: celdas y centroides. Con nprobe=1 la respuesta queda en la celda
     vecina y devuelve la SEPA; con nprobe=2 acierta.
  3. HNSW: grafo de vecinos por capas y búsqueda voraz. Con efSearch=1 se
     atasca en la SEPA; con efSearch=4 acierta.
  4. Se mide: la tabla del benchmark de 01d (200.000 vectores sintéticos).

Qué es real y qué es ilustración:
  - Reales: los cosenos de la consulta con el FAQ y la tabla final, calculados
    con scripts/build_vectordb_anim_data.py (datos_vectordb.json).
  - Ilustración: el plano 2D, las celdas y el grafo (geometria_vectordb.py),
    diseñados a mano y coherentes con los cosenos. Las búsquedas IVF y HNSW que
    se ven sí se ejecutan sobre ese dibujo: los fallos se calculan.

La narración acompaña a las animaciones con `decir()` / `esperar_voz()` de
comun.py: el pie empieza a leerse y las animaciones corren mientras habla.

Render (desde la raíz del proyecto):
    .venv/bin/manim -qm animaciones/indice_vectorial.py IndiceVectorial
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ejemplo import EscenaConProgreso  # noqa: E402
from comun import *  # noqa: E402,F401,F403
import geometria_vectordb as G  # noqa: E402


D = G.cargar_datos()
B = D["benchmark"]
GRIS = "#c5ccd3"
MONO = "Menlo"
MARCO_X, MARCO_Y = (-6.2, 6.2), (-2.6, 2.5)

# Las búsquedas que se ven en pantalla (se calculan sobre el dibujo).
IVF1, IVF2 = G.ivf(G.CONSULTA, 1), G.ivf(G.CONSULTA, 2)
HN1, HN4 = G.hnsw(G.CONSULTA, 1), G.hnsw(G.CONSULTA, 4)
N = len(G.PUNTOS)
NC = len(G.CENTROIDES)

# Frases abreviadas, solo para los puntos que importan en la historia.
CORTO = {1: "tarjeta > 3.000 €: usa transferencia",
         3: "SEPA: 0,50 €",
         4: "internacionales: 2 %"}


def es(v, dec):
    """Número con coma decimal."""
    return f"{v:.{dec}f}".replace(".", ",")


def pos(i):
    x, y = G.PUNTOS[i]
    return np.array([x, y, 0.0])


def p3(xy):
    return np.array([xy[0], xy[1], 0.0])


def codigo(t, size=22, color=TINTA):
    return Text(t, font=MONO, font_size=size, color=color)


class IndiceVectorial(EscenaConProgreso):
    PASOS = [r"\text{Exacto}", r"\text{IVF}", r"\text{HNSW}", r"\text{Se mide}"]

    def construct(self):
        self.portada("El índice vectorial",
                     "¿Cómo se busca entre millones de vectores?",
                     "Bloque 1 · Bases de datos vectoriales",
                     voz="¿Cómo se encuentra el vector más parecido entre millones, sin compararlos "
                         "todos? Veremos tres formas: la búsqueda exacta, IVF y HNSW.")
        self.contenido()
        self.cierre("Un índice rápido mira solo una parte, y la buena puede quedar fuera.\n"
                    "Su perilla cambia velocidad por exactitud, y eso se mide.\n"
                    "Y devuelve lo más parecido, no necesariamente lo correcto.",
                    sigue="chunking")

    def contenido(self):
        self.barra = self.crear_progreso()
        self.play(FadeIn(self.barra))
        self.paso(0)
        self.exacto()
        self.paso(1)
        self.ivf_parte()
        self.paso(2)
        self.hnsw_parte()
        self.paso(3)
        self.se_mide()

    # ---- Ayudantes -----------------------------------------------------------
    def crear_plano(self):
        self.puntos = VGroup(*[
            Dot(pos(i), radius=0.09 if i < G.N_FAQ else 0.06,
                color=PROC if i < G.N_FAQ else GRIS)
            for i in range(N)
        ])
        self.puntos.set_z_index(2)
        self.ilus = texto("ilustración", size=18, color=SUAVE, slant=ITALIC)
        self.ilus.move_to([5.75, 2.42, 0])
        self.q = Star(n=5, outer_radius=0.17, color=FOCO, fill_opacity=1).move_to(p3(G.CONSULTA))
        self.q.set_z_index(4)
        self.preg = texto(D["consulta"], size=21, color=FOCO).move_to([-3.0, 2.85, 0])
        self.n_comp = 0
        self.contador = self.txt_contador(0)

    def txt_contador(self, n):
        t = VGroup(texto("comparaciones:", size=20, color=SUAVE),
                   texto(f"{n}", size=24, color=TINTA, weight=BOLD)).arrange(RIGHT, buff=0.15)
        return t.move_to([4.9, 2.85, 0])

    def contar(self, n, run_time=0.25):
        nuevo = self.txt_contador(n)
        self.play(Transform(self.contador, nuevo), run_time=run_time)
        self.n_comp = n

    def etiqueta(self, i, color, lado=UR):
        t = texto(CORTO[i], size=18, color=color).next_to(self.puntos[i], lado, buff=0.08)
        fondo = BackgroundRectangle(t, color=FONDO, fill_opacity=0.85, buff=0.04)
        return VGroup(fondo, t).set_z_index(5)

    def anillo(self, i, color):
        return Circle(radius=0.2, color=color, stroke_width=3).move_to(pos(i)).set_z_index(3)

    def comparar(self, indices, desde=None, color=FOCO, total=None):
        """Líneas de la consulta a cada índice, con el contador subiendo."""
        desde = p3(G.CONSULTA) if desde is None else desde
        lineas = VGroup(*[Line(desde, pos(i), color=color, stroke_width=1.5, stroke_opacity=0.6)
                          for i in indices])
        base = self.n_comp
        objetivo = base + len(indices) if total is None else total
        self.play(LaggedStart(*[Create(l) for l in lineas], lag_ratio=0.08),
                  run_time=min(3.0, 0.15 * len(indices) + 0.6))
        self.contar(objetivo)
        return lineas

    def saltar(self, tramo, total_antes, total_despues, resaltes, nivel_actual):
        """Mueve la marca por los nodos de `tramo`, resaltando la capa en la que está."""
        for k, (nivel, nodo) in enumerate(tramo):
            if nivel != nivel_actual:
                otros = [g for n, g in resaltes.items() if n != nivel]
                self.play(resaltes[nivel].animate.set_stroke(opacity=1),
                          *[g.animate.set_stroke(opacity=0.25) for g in otros], run_time=0.4)
                nivel_actual = nivel
            parcial = total_antes + round((total_despues - total_antes) * (k + 1) / len(tramo))
            self.play(self.marca.animate.move_to(pos(nodo)),
                      Transform(self.contador, self.txt_contador(parcial)), run_time=0.7)
        self.n_comp = total_despues
        return nivel_actual

    # ---- 1. Exacto -----------------------------------------------------------
    def exacto(self):
        self.crear_plano()
        self.decir("Cada frase es un vector. Aquí, dibujadas en 2D: las del FAQ del banco\n"
                   "en azul y otras sin rótulo en gris. Las parecidas quedan cerca.")
        self.play(LaggedStart(*[GrowFromCenter(p) for p in self.puntos], lag_ratio=0.03),
                  FadeIn(self.ilus), run_time=1.8)
        self.esperar_voz()
        self.narrar("Es una ilustración: las posiciones están dibujadas a mano,\n"
                    "pero respetan el orden de parecido del modelo real.")

        self.decir("Llega la consulta: «¿Cuánto cobran por enviar dinero al extranjero?».\n"
                   "El mismo modelo la convierte en un vector: la estrella.")
        self.play(FadeIn(self.preg, shift=DOWN * 0.1))
        self.play(TransformFromCopy(self.preg, self.q), FadeIn(self.contador), run_time=1.0)
        self.esperar_voz()

        self.decir(f"La búsqueda exacta la compara con los {N} vectores, uno a uno,\n"
                   "y se queda con los más cercanos.")
        lineas = self.comparar(range(N))
        self.esperar_voz()

        top = D["top"]
        cos = [D["faq"][i]["cos"] for i in top]
        colores = [OK, TINTA, TINTA]
        anillos = VGroup(*[self.anillo(i, c) for i, c in zip(top, colores)])
        etqs = VGroup(*[self.etiqueta(i, c, lado) for i, c, lado in zip(top, colores, [DR, UR, DL])])
        self.decir(f"Gana «internacionales: 2 %», la buena. Con el modelo real, el coseno\n"
                   f"de las tres primeras es {es(cos[0], 2)}, {es(cos[1], 2)} y {es(cos[2], 2)}: el mismo orden.",
                   voz=f"Gana la de transferencias internacionales, la buena. Con el modelo real, "
                       f"el coseno de las tres primeras es {es(cos[0], 2)}, {es(cos[1], 2)} y "
                       f"{es(cos[2], 2)}: el mismo orden.")
        self.play(FadeOut(lineas), Create(anillos), FadeIn(etqs))
        self.esperar_voz()

        # La nube crece y el coste con ella.
        rng = np.random.default_rng(3)
        nube = VGroup(*[Dot([rng.uniform(*MARCO_X), rng.uniform(*MARCO_Y), 0], radius=0.025, color=GRIS)
                        for _ in range(900)])
        self.decir("Ahora imagina que la colección crece: diez mil vectores, diez millones.\n"
                   "La búsqueda exacta sigue comparando con todos.")
        self.play(FadeOut(anillos), FadeOut(etqs))
        for paso, (k, etq) in enumerate([(250, "10 000"), (900, "10 000 000")]):
            self.play(FadeIn(nube[:k] if paso == 0 else nube[250:k], lag_ratio=0.002),
                      Transform(self.contador, self.txt_contador(etq)), run_time=1.6)
        self.esperar_voz()
        self.narrar("Comparar con todas cuesta O(n): si hay el doble de vectores,\n"
                    "el doble de trabajo.",
                    voz="Comparar con todas cuesta orden n: si hay el doble de vectores, "
                        "el doble de trabajo.")

        gb = 10_000_000 * 384 * 4 / 1e9
        mem = texto(f"10 M × 384 × 4 B ≈ {gb:.0f} GB", size=26, color=RIESGO)
        mem_f = BackgroundRectangle(mem, color=FONDO, fill_opacity=0.9, buff=0.15)
        mem_g = VGroup(mem_f, mem).move_to([0, 1.3, 0]).set_z_index(6)
        self.decir("Y ocupa: diez millones de vectores de 384 dimensiones son\n"
                   f"unos {gb:.0f} GB solo en vectores.",
                   voz="Y ocupa: diez millones de vectores de 384 dimensiones, a cuatro bytes "
                       "cada número, son unos quince gigas solo en vectores.")
        self.play(FadeIn(mem_g))
        self.esperar_voz()

        self.decir("Hasta cientos de miles de vectores, la búsqueda exacta basta.\n"
                   "Más allá, hay que mirar menos. Hay dos formas habituales.")
        self.play(FadeOut(mem_g), FadeOut(nube))
        self.contar(0)
        self.esperar_voz()

    # ---- 2. IVF --------------------------------------------------------------
    def ivf_parte(self):
        pols = G.poligonos_celdas(MARCO_X, MARCO_Y)
        celdas = VGroup(*[Polygon(*[p3(v) for v in pol], stroke_color=SUAVE, stroke_width=2,
                                  fill_opacity=0) for pol in pols])
        cents = VGroup(*[Cross(scale_factor=0.13, stroke_color=TINTA, stroke_width=4).move_to(p3(c))
                         for c in G.CENTROIDES]).set_z_index(3)
        self.decir("IVF reparte los vectores en celdas con k-means. Cada celda tiene\n"
                   "un centro, el centroide (las cruces): la media de sus puntos.",
                   voz="IVF reparte los vectores en celdas con k-means. Cada celda tiene un centro, "
                       "el centroide, que son las cruces: la media de sus puntos.")
        self.play(Create(celdas), run_time=1.6)
        self.play(FadeIn(cents))
        self.esperar_voz()

        a = IVF1
        orden = np.argsort(np.linalg.norm(G.CENTROIDES - G.CONSULTA, axis=1))
        l_cent = VGroup(*[Line(p3(G.CONSULTA), p3(c), color=FOCO, stroke_width=1.5, stroke_opacity=0.6)
                          for c in G.CENTROIDES])
        c1 = int(orden[0])
        self.decir("Las celdas se calculan una vez, al construir el índice. Al buscar, compara\n"
                   f"la consulta solo con los {NC} centroides y entra en la celda más cercana.")
        self.play(LaggedStart(*[Create(l) for l in l_cent], lag_ratio=0.15), run_time=1.4)
        self.contar(NC)
        self.play(FadeOut(l_cent), celdas[c1].animate.set_fill(FOCO, opacity=0.10).set_stroke(FOCO, width=3))
        self.esperar_voz()

        perilla = codigo("nprobe = 1").move_to([-5.0, 2.35, 0])
        self.decir("La perilla nprobe dice cuántas celdas se miran. Con nprobe = 1,\n"
                   "compara solo con los puntos de esa celda.")
        self.play(FadeIn(perilla))
        lineas = self.comparar(a.visitados, total=a.comparaciones)
        self.esperar_voz()

        mal = VGroup(self.anillo(a.encontrado, RIESGO), self.etiqueta(a.encontrado, RIESGO, DL))
        self.decir("Gana la SEPA: 0,50 €.\nUna respuesta segura... y equivocada.",
                   voz="Gana la SEPA: cincuenta céntimos. Una respuesta segura, y equivocada.")
        self.play(FadeOut(lineas), Create(mal[0]), FadeIn(mal[1]))
        self.esperar_voz()

        bien = VGroup(self.anillo(4, OK), self.etiqueta(4, OK, UR))
        self.decir("La buena estaba justo al otro lado de la frontera,\n"
                   "en la celda vecina, y nunca se miró.")
        self.play(Create(bien[0]), FadeIn(bien[1]))
        self.esperar_voz()

        b = IVF2
        c2 = int(orden[1])
        nuevos = [i for i in b.visitados if i not in a.visitados]
        self.decir("Con nprobe = 2 mira también la celda vecina y acierta.\n"
                   f"A cambio, {b.comparaciones} comparaciones en vez de {a.comparaciones}.")
        self.play(Transform(perilla, codigo("nprobe = 2").move_to(perilla)),
                  celdas[c2].animate.set_fill(FOCO, opacity=0.10).set_stroke(FOCO, width=3))
        lineas = self.comparar(nuevos, total=b.comparaciones)
        self.play(FadeOut(lineas), FadeOut(mal), bien[0].animate.set_stroke(width=5))
        self.esperar_voz()

        self.decir("Más celdas, más exactitud y más trabajo. La otra forma habitual\n"
                   "no parte el espacio en celdas: lo recorre como un grafo.")
        self.play(FadeOut(celdas), FadeOut(cents), FadeOut(perilla), FadeOut(bien))
        self.contar(0)
        self.esperar_voz()

    # ---- 3. HNSW -------------------------------------------------------------
    def aristas(self, nivel, color, ancho, opacidad=1.0):
        capa = G.CAPAS[nivel]
        hechas = set()
        g = VGroup()
        for u, vs in capa.items():
            for v in vs:
                if (v, u) in hechas:
                    continue
                hechas.add((u, v))
                g.add(Line(pos(u), pos(v), color=color, stroke_width=ancho, stroke_opacity=opacidad))
        return g

    def hnsw_parte(self):
        c0 = self.aristas(0, GRIS, 1.6)
        self.decir("HNSW une cada punto con sus vecinos más cercanos y forma un grafo.\n"
                   "Para buscar, salta de vecino en vecino hacia la consulta.")
        self.play(Create(c0), run_time=2.0)
        self.esperar_voz()

        c1 = self.aristas(1, CLARO, 3.0)
        c2 = self.aristas(2, PROC, 5.5)
        leyenda = VGroup(*[
            VGroup(Line(LEFT * 0.3, RIGHT * 0.3, color=col, stroke_width=w), texto(t, size=18, color=TINTA))
            .arrange(RIGHT, buff=0.15)
            for col, w, t in [(PROC, 5.5, "capa 2 · autopista"), (CLARO, 3.0, "capa 1 · carretera"),
                              (GRIS, 1.6, "capa 0 · calle")]
        ]).arrange(DOWN, aligned_edge=LEFT, buff=0.12)
        leyenda.move_to([-4.9, -2.1, 0]).set_z_index(6)
        fondo_ley = BackgroundRectangle(leyenda, color=FONDO, fill_opacity=0.95, buff=0.12).set_z_index(5)
        self.decir("Para no dar mil saltos hay capas: arriba, pocas conexiones largas;\n"
                   "abajo, todas las cortas. Como autopista, carretera y calle.")
        self.play(Create(c1), Create(c2), FadeIn(fondo_ley), FadeIn(leyenda), run_time=1.6)
        self.esperar_voz()

        perilla = codigo("efSearch = 1").move_to([-4.9, 2.35, 0])
        self.decir("La perilla efSearch dice cuántos candidatos guarda la búsqueda\n"
                   "en la calle. Empezamos con uno solo: efSearch = 1.")
        self.play(FadeOut(fondo_ley), FadeOut(leyenda))
        self.play(FadeIn(perilla))
        self.esperar_voz()

        a = HN1
        resaltes = {2: c2, 1: c1, 0: c0}
        arriba = [(n, v) for n, v in a.camino if n > 0]
        calle = [(n, v) for n, v in a.camino if n == 0]
        compa_arriba = round(a.comparaciones * len(arriba) / len(a.camino))
        self.marca = Circle(radius=0.22, color=FOCO, stroke_width=4).move_to(pos(G.ENTRADA)).set_z_index(4)
        self.decir("Entra por la autopista y salta al nodo más cercano a la consulta.\n"
                   "Cuando ningún vecino mejora, baja a la capa siguiente.")
        self.play(Create(self.marca))
        nivel = self.saltar(arriba, 0, compa_arriba, resaltes, None)
        self.esperar_voz()

        mal = VGroup(self.anillo(a.encontrado, RIESGO), self.etiqueta(a.encontrado, RIESGO, DL))
        self.decir("En la calle hace lo mismo: salta mientras se acerca a la consulta\n"
                   "y llega a la SEPA.")
        self.saltar(calle, compa_arriba, a.comparaciones, resaltes, nivel)
        self.play(Create(mal[0]), FadeIn(mal[1]))
        self.esperar_voz()

        self.narrar("Ningún vecino de la SEPA está más cerca de la consulta:\n"
                    "se para ahí, con total seguridad. Y es la equivocada.")

        bien = VGroup(self.anillo(4, OK), self.etiqueta(4, OK, UR))
        puente = self.anillo(G.PUENTE, SUAVE)
        self.decir("La buena estaba cerca, pero solo se llega pasando por un punto\n"
                   "peor que la SEPA. Con un solo candidato, nunca lo prueba.")
        self.play(Create(bien[0]), FadeIn(bien[1]), Create(puente))
        self.esperar_voz()

        b = HN4
        extra = b.camino[len(a.camino):]
        self.decir("Con efSearch = 4 guarda también candidatos peores y los explora:\n"
                   "pasa por ese punto gris y desde ahí llega a la buena.")
        self.play(Transform(perilla, codigo("efSearch = 4").move_to(perilla)))
        self.saltar(extra, a.comparaciones, b.comparaciones, resaltes, 0)
        self.play(self.marca.animate.move_to(pos(b.encontrado)), FadeOut(mal),
                  bien[0].animate.set_stroke(width=5))
        self.esperar_voz()

        self.narrar(f"{b.comparaciones} comparaciones en vez de {a.comparaciones}. Las dos perillas\n"
                    "hacen lo mismo: más comparaciones, más exactitud.")
        resto = [m for m in self.mobjects
                 if not isinstance(m, ImageMobject) and m not in (self.barra, self.subrayado, self.pie_actual)]
        self.decir(f"Aun así, muchas menos que las {N} de la búsqueda exacta. Falta saber\n"
                   "cuánta exactitud se pierde con datos de verdad.")
        self.play(*[FadeOut(m) for m in resto], run_time=0.8)
        self.esperar_voz()

    # ---- 4. Se mide ----------------------------------------------------------
    def se_mide(self):
        cab = texto(f"{B['n']:,} vectores de {B['d']} dimensiones · benchmark de esta página".replace(",", " "),
                    size=22, color=SUAVE).move_to([0, 2.55, 0])
        filas = [("Exacto", "", B["exacto"]["ms"], B["exacto"]["recall"])]
        filas += [("IVF", f"nprobe = {r['nprobe']}", r["ms"], r["recall"]) for r in B["ivf"]]
        filas += [("HNSW", f"efSearch = {r['ef']}", r["ms"], r["recall"]) for r in B["hnsw"]]
        encab = [texto(t, size=20, color=SUAVE) for t in ["índice", "perilla", "ms / consulta", f"recall@{B['k']}"]]
        celdas = [encab]
        for idx, per, ms, rec in filas:
            color_rec = OK if rec >= 0.9 else RIESGO
            celdas.append([texto(idx, size=22), codigo(per, size=20) if per else texto("—", size=22, color=SUAVE),
                           texto(es(ms, 3), size=22), texto(es(rec, 2), size=22, color=color_rec)])
        tabla = VGroup(*[m for fila in celdas for m in fila])
        tabla.arrange_in_grid(rows=len(celdas), cols=4, buff=(0.9, 0.16),
                              col_alignments="llrr")
        tabla.move_to([0, -0.2, 0])
        raya = Line(tabla.get_left() + LEFT * 0.2, tabla.get_right() + RIGHT * 0.2, color=SUAVE,
                    stroke_width=1.5).next_to(VGroup(*encab), DOWN, buff=0.08)
        raya.set_x(tabla.get_x())
        nota = texto("ms en un portátil: orientativos. El recall se mide igual en cualquier máquina.",
                     size=17, color=SUAVE).next_to(tabla, DOWN, buff=0.3)
        self.decir("Así se ve con datos de verdad: 200 000 vectores. La búsqueda exacta\n"
                   "encuentra todos los vecinos, pero es la más lenta.",
                   voz="Así se ve con datos de verdad: doscientos mil vectores. La búsqueda exacta "
                       "encuentra todos los vecinos, pero es la más lenta.")
        self.play(FadeIn(cab), FadeIn(tabla, lag_ratio=0.02), Create(raya), FadeIn(nota), run_time=1.6)
        self.esperar_voz()
        self.narrar(f"El recall dice qué parte de los {B['k']} vecinos de verdad encuentra cada índice:\n"
                    "en verde, 0,9 o más; en rojo, menos.",
                    voz=f"El recall dice qué parte de los {B['k']} vecinos de verdad encuentra cada índice: "
                        "en verde, cero coma nueve o más; en rojo, menos.")
        hn = B["hnsw"]
        self.narrar(f"Cada perilla compra exactitud con tiempo: HNSW con efSearch = {hn[0]['ef']}\n"
                    f"solo encuentra el {hn[0]['recall'] * 100:.0f} % de los vecinos; con {hn[-1]['ef']}, "
                    f"el {hn[-1]['recall'] * 100:.0f} %.",
                    voz=f"Cada perilla compra exactitud con tiempo: HNSW con efSearch igual a {hn[0]['ef']} "
                        f"solo encuentra el {hn[0]['recall'] * 100:.0f} por ciento de los vecinos; "
                        f"con {hn[-1]['ef']}, el {hn[-1]['recall'] * 100:.0f} por ciento.")
        self.narrar("Aquí IVF sale muy bien porque los datos de prueba vienen en grupos.\n"
                    "Con otros datos cambia: no hay un índice mejor, hay que medir.")
        self.narrar(f"Y construir el índice también cuesta: este HNSW tardó\n"
                    f"{es(B['construccion_hnsw_s'], 1)} s en construirse.",
                    voz=f"Y construir el índice también cuesta: este HNSW tardó "
                        f"{es(B['construccion_hnsw_s'], 1)} segundos en construirse.")
