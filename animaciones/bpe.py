"""
Animación de la tokenización BPE, para bloque1/01b-llms.qmd.
Versión «para ver» de la demo demos/bpe.qmd.

  1. Tres formas de trocear una frase: caracteres, palabras y tokens.
  2. BPE paso a paso sobre un corpus de juguete en español: contar pares,
     fusionar el más frecuente, repetir. El vocabulario crece.
  3. Palabras que no estaban en el corpus: «bloqueo» → «bloque» + «o».
  4. En un modelo real (Qwen2.5): «bloqueo» se parte igual, y el español
     gasta más tokens que el inglés.

Todo sale de scripts/build_bpe_anim_data.py y se lee de datos_bpe.json.

Render (desde la raíz del proyecto):
    .venv/bin/manim -qm animaciones/bpe.py TokenizacionBPE
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from comun import *  # noqa: E402,F401,F403

D = json.loads((Path(__file__).resolve().parent / "datos_bpe.json").read_text())
R = D["real"]
AMARILLO = "#FFD43B"
GRIS = "#c5ccd3"


def miles(n):
    return f"{n:,}".replace(",", " ")


def ficha(t, fondo=CLARO, tinta="#ffffff", size=22, alto=0.46, borde=None):
    vis = t.replace(" ", "·")          # el espacio pegado al token se ve como «·»
    lab = texto(vis, size=size, color=tinta)
    caja = RoundedRectangle(corner_radius=0.06, width=max(lab.width + 0.2, 0.32), height=alto,
                            fill_color=fondo, fill_opacity=1, stroke_color=borde or fondo,
                            stroke_width=1.5)
    return VGroup(caja, lab.move_to(caja))


def fila_fichas(simbolos, nuevo=None, **kw):
    g = VGroup()
    for s in simbolos:
        if nuevo is not None and s == nuevo:
            g.add(ficha(s, fondo=AMARILLO, tinta="#000000", **kw))
        else:
            g.add(ficha(s, **kw))
    return g.arrange(RIGHT, buff=0.06)


# Guion de la voz en off. El pie en pantalla resume la idea; la voz la explica
# con más calma, como lo contaría un profesor. Cada clave corresponde a un pie,
# en orden.
NARRACION = {
    "extremos": (
        "Antes de que un modelo pueda leer un texto, hay que partirlo en trozos. Pero, "
        "¿en qué trozos? Tenemos dos extremos. Si lo partimos letra a letra, el vocabulario "
        "es pequeño, pero las secuencias se hacen larguísimas. Si lo partimos por palabras, "
        "las secuencias son cortas, pero el vocabulario se dispara a cientos de miles de "
        "entradas, y cualquier palabra nueva se queda fuera."
    ),
    "subwords": (
        "Los LLM usan un término medio: trozos de palabra, lo que se llama subwords. Por "
        "ejemplo, tokenización se parte en token más ización. El punto que ves delante de "
        "algunos trozos es el espacio, que va pegado al token. La gran pregunta es cómo se "
        "deciden esos trozos. Y la respuesta más extendida es un algoritmo llamado BPE."
    ),
    "corpus": (
        "Vamos a verlo con un corpus de juguete: seis palabras, cada una repetida varias "
        "veces. Al principio, cada palabra no es más que una secuencia de letras sueltas, "
        "y el vocabulario son solo las doce letras distintas que aparecen."
    ),
    "contar": (
        "La idea de BPE es muy sencilla. Se cuentan todos los pares de símbolos que aparecen "
        "juntos, teniendo en cuenta cuántas veces sale cada palabra. El par más frecuente es "
        "q seguida de u, que aparece dieciséis veces."
    ),
    "fusion": (
        "Así que q y u se fusionan en un símbolo nuevo, qu, en todo el corpus a la vez. "
        "Y ese símbolo nuevo entra en el vocabulario. Esta es la primera regla que aprende "
        "el tokenizador."
    ),
    "repetir": (
        "Y ahora, simplemente, se repite. Se vuelven a contar los pares, y gana qu con e, "
        "que forma que. Después, o con que, que forma oque. Cada fusión es una regla nueva, "
        "y lo importante es que se guardan en el orden en que se aprendieron."
    ),
    "final": (
        "Después de ocho fusiones, bloque y parque ya son un único símbolo. Esto es lo que "
        "pasa siempre: las palabras más frecuentes acaban convertidas en un token entero, "
        "mientras que las raras se quedan en trozos."
    ),
    "real_vocab": (
        "Un modelo real hace exactamente lo mismo, pero con miles de millones de palabras, "
        "y sigue fusionando hasta tener un vocabulario de decenas de miles de tokens. "
        "El de Qwen dos coma cinco, por ejemplo, tiene más de ciento cincuenta mil."
    ),
    "aplicar": (
        "¿Y qué pasa cuando llega una palabra que el tokenizador nunca ha visto? Pues se le "
        "aplican las reglas aprendidas, una a una, en el mismo orden en que se aprendieron."
    ),
    "bloqueo": (
        "Bloqueo no estaba en el corpus. Pero se puede escribir con piezas conocidas: bloque "
        "más o. Y esta es la gran ventaja de BPE: nunca hay palabras fuera del vocabulario, "
        "porque en el peor de los casos siempre puedes bajar a las letras."
    ),
    "toques": (
        "Con toques pasa algo parecido, pero se queda en tres trozos: t, oque y s. La regla "
        "general es que cuanto menos se parece una palabra a lo que había en el corpus de "
        "entrenamiento, en más trozos se acaba partiendo."
    ),
    "qwen": (
        "Esto no es solo un ejemplo de juguete. El tokenizador real de Qwen dos coma cinco "
        "hace exactamente lo mismo con bloqueo: lo parte en bloque, con el espacio delante, "
        "más o."
    ),
    "idiomas": (
        "Y aquí viene una consecuencia práctica. La misma frase ocupa doce tokens en inglés "
        "y quince en español. Palabras como gustaría o leche se parten en varios trozos, "
        "porque el vocabulario se aprendió con muchos más textos en inglés que en español. "
        "Con varias frases, el español gasta un treinta por ciento más con Qwen, y un ochenta "
        "por ciento más con GPT dos, que se entrenó casi solo en inglés."
    ),
    "coste": (
        "¿Y por qué debería importarte? Porque en las APIs se paga por token, y la ventana de "
        "contexto también se mide en tokens. Así que el mismo texto en español te cuesta más "
        "dinero y te ocupa más espacio en la ventana."
    ),
}


class TokenizacionBPE(EscenaExplicada):

    def construct(self):
        self.portada("Tokenización BPE",
                     "¿En qué trozos lee un LLM?",
                     "Bloque 1 · LLM e inferencia",
                     voz="Tokenización BPE. Un modelo de lenguaje no lee letras ni palabras: "
                         "lee trozos. ¿Cuáles, y quién los elige?")
        self.contenido()
        self.cierre("BPE aprende sus trozos del corpus: lo frecuente queda entero\ny lo raro se parte en piezas conocidas.",
                    "la generación autorregresiva")

    def contenido(self):
        self.tres_formas()
        self.entrenar()
        self.nuevas()
        self.real()

    # ---- 1. Tres formas de trocear --------------------------------------------
    def tres_formas(self):
        self.titulo("¿En qué trozos se parte un texto?")
        frase = R["frase"]
        f = texto(f"«{frase}»", size=28, color=FOCO).move_to([0, 2.5, 0])
        self.play(FadeIn(f))
        filas = [
            ("caracteres", list(frase), f"{R['caracteres']} piezas", "vocabulario ≈ 256"),
            ("palabras", frase.split(), f"{R['palabras']} piezas", "vocabulario de 500 000+"),
            ("subwords (BPE)", R["tokens"], f"{len(R['tokens'])} piezas", f"vocabulario de {miles(R['vocab'])}"),
        ]
        grupos = VGroup()
        for k, (nombre, piezas, n, voc) in enumerate(filas):
            y = 1.35 - 1.15 * k
            lab = texto(nombre, size=22, color=TINTA).move_to([-5.4, y, 0])
            chips = fila_fichas(piezas, size=17 if k == 0 else 20, alto=0.38 if k == 0 else 0.44)
            if k == 0:
                chips.arrange(RIGHT, buff=0.03)
            chips.move_to([-4.1, y, 0], aligned_edge=LEFT)
            if chips.get_right()[0] > 4.0:
                chips.scale_to_fit_width(4.0 + 4.1).move_to([-4.1, y, 0], aligned_edge=LEFT)
            cuenta = VGroup(texto(n, size=20, color=PROC), texto(voc, size=17, color=SUAVE))
            cuenta.arrange(DOWN, buff=0.06, aligned_edge=LEFT).move_to([4.3, y, 0], aligned_edge=LEFT)
            grupos.add(VGroup(lab, chips, cuenta))
        self.decir("Por caracteres, la secuencia es muy larga. Por palabras, el vocabulario es\n"
                   "enorme y cualquier palabra nueva queda fuera.",
                   voz=NARRACION["extremos"])
        for g in grupos:
            self.play(FadeIn(g[0]), LaggedStart(*[FadeIn(c) for c in g[1]], lag_ratio=0.03),
                      FadeIn(g[2]), run_time=1.0)
        self.decir("Los LLM usan un término medio: subwords. «tokenización» = «token» + «ización».\n"
                   "El «·» es el espacio, que va pegado al token. ¿Cómo se eligen esos trozos?",
                   voz=NARRACION["subwords"])
        self.play(Indicate(grupos[2][1], color=OK))
        self.limpiar(f, grupos, self.titulo_actual)
        self.titulo_actual = None

    # ---- 2. BPE paso a paso ----------------------------------------------------
    def entrenar(self):
        self.titulo("BPE: fusionar el par más frecuente, y repetir")
        corpus = D["corpus"]
        palabras = list(corpus)
        estado = {p: list(p) for p in palabras}
        ys = {p: 1.75 - 0.62 * k for k, p in enumerate(palabras)}
        x_ini = -5.4

        def fila(p, simbolos, nuevo=None):
            return fila_fichas(simbolos, nuevo).move_to([x_ini, ys[p], 0], aligned_edge=LEFT)

        frec = VGroup(*[texto(f"×{corpus[p]}", size=20, color=SUAVE).move_to([-6.3, ys[p], 0])
                        for p in palabras])
        filas = {p: fila(p, estado[p]) for p in palabras}
        cab_c = texto("corpus (palabra × veces)", size=19, color=SUAVE).move_to([-4.6, 2.4, 0])
        self.decir("Un corpus de juguete con seis palabras. Al principio cada palabra son sus\n"
                   "letras, y el vocabulario son las 12 letras distintas.",
                   voz=NARRACION["corpus"])
        self.play(FadeIn(cab_c), FadeIn(frec), *[FadeIn(f) for f in filas.values()])

        # Panel derecho: pares más frecuentes y vocabulario
        x_pan = 2.0
        cab_p = texto("pares más frecuentes", size=19, color=SUAVE).move_to([x_pan, 2.4, 0], aligned_edge=LEFT)
        cab_v = texto("vocabulario", size=19, color=SUAVE).move_to([x_pan, 0.1, 0], aligned_edge=LEFT)
        voc = VGroup(*[ficha(l, size=18, alto=0.38) for l in D["letras"]])
        self.colocar_vocab(voc, x_pan)
        n_voc = texto(f"{len(voc)} símbolos", size=19, color=PROC).next_to(cab_v, RIGHT, buff=0.3)
        self.play(FadeIn(cab_p), FadeIn(cab_v), FadeIn(voc, lag_ratio=0.05), FadeIn(n_voc))

        top_g = VGroup()
        for k, v in enumerate(D["vueltas"]):
            lento = k < 3
            par = tuple(v["par"])
            if k == 0:
                self.decir(f"Se cuentan todos los pares de símbolos vecinos, multiplicados por la\n"
                           f"frecuencia de cada palabra. Gana «q»+«u»: {v['frecuencia']} veces.",
                           voz=NARRACION["contar"])
            elif k == 1:
                self.decir("Se repite: «qu» + «e» → «que», y luego «o» + «que» → «oque».\n"
                           "Cada fusión es una regla nueva, y se guardan en orden.",
                           voz=NARRACION["repetir"])
            elif k == 3:
                self.decir("Y así, vuelta tras vuelta: «b» + «l», «bl» + «oque», «p» + «a»…\n"
                           "Siempre se fusiona el par más frecuente en ese momento.",
                           voz="Y así, vuelta tras vuelta. Be con ele, después ble con oque, pe con a. "
                               "Siempre se fusiona el par que más se repite en ese momento.")
            nuevo_top = VGroup()
            for j, (a, b, fr) in enumerate(v["top"]):
                r = VGroup(fila_fichas([a, b], size=18, alto=0.38),
                           texto(f"{fr} veces", size=19, color=OK if j == 0 else TINTA))
                r.arrange(RIGHT, buff=0.3).move_to([x_pan, 1.85 - 0.5 * j, 0], aligned_edge=LEFT)
                nuevo_top.add(r)
            self.play(FadeOut(top_g), FadeIn(nuevo_top), run_time=0.6 if lento else 0.3)
            top_g = nuevo_top
            marco_top = SurroundingRectangle(top_g[0], color=OK, buff=0.06)
            # Ocurrencias del par en el corpus
            marcos = VGroup()
            for p in palabras:
                s = estado[p]
                i = 0
                while i < len(s) - 1:
                    if (s[i], s[i + 1]) == par:
                        marcos.add(SurroundingRectangle(VGroup(filas[p][i], filas[p][i + 1]),
                                                        color=OK, buff=0.04))
                        i += 2
                    else:
                        i += 1
            self.play(Create(marco_top), Create(marcos), run_time=0.7 if lento else 0.4)
            # Fusión
            nuevo = par[0] + par[1]
            nuevas = {p: fila(p, v["palabras"][p], nuevo) for p in palabras}
            simbolo = ficha(nuevo, fondo=AMARILLO, tinta="#000000", size=18, alto=0.38)
            voc.add(simbolo)
            self.colocar_vocab(voc, x_pan)
            n_nuevo = texto(f"{len(voc)} símbolos", size=19, color=PROC).move_to(n_voc, aligned_edge=LEFT)
            if k == 0:
                self.decir("«q» y «u» se fusionan en un símbolo nuevo, «qu», en todo el corpus,\n"
                           "y «qu» entra en el vocabulario. Esa es la regla número 1.",
                           voz=NARRACION["fusion"])
            self.play(*[ReplacementTransform(filas[p], nuevas[p]) for p in palabras],
                      FadeOut(marcos), FadeOut(marco_top),
                      FadeIn(simbolo, scale=1.3), ReplacementTransform(n_voc, n_nuevo),
                      run_time=0.9 if lento else 0.5)
            filas, estado, n_voc = nuevas, {p: v["palabras"][p] for p in palabras}, n_nuevo
            if k == len(D["vueltas"]) - 1:
                self.pie(f"Tras {len(D['vueltas'])} fusiones, «bloque» y «parque» ya son un solo símbolo.\n"
                         "Las palabras frecuentes acaban siendo un token entero.",
                 voz=NARRACION["final"])
            else:
                self.wait(0.3)
            # el amarillo marca solo la última fusión
            for f in filas.values():
                for ch in f:
                    if ch[0].get_fill_color().to_hex().lower() == AMARILLO.lower():
                        ch[0].set_fill(CLARO).set_stroke(CLARO)
                        ch[1].set_color("#ffffff")
            simbolo[0].set_fill(CLARO).set_stroke(CLARO)
            simbolo[1].set_color("#ffffff")
        self.pie("Un modelo real hace lo mismo con miles de millones de palabras, hasta\n"
                 f"tener un vocabulario de decenas de miles de tokens ({miles(R['vocab'])} en Qwen2.5).",
                 voz=NARRACION["real_vocab"])
        self.reglas = [tuple(v["par"]) for v in D["vueltas"]]
        self.limpiar(cab_c, frec, *filas.values(), cab_p, top_g, cab_v, voc, n_voc, self.titulo_actual)
        self.titulo_actual = None

    def colocar_vocab(self, voc, x_pan):
        ancho, x, y = 4.9, 0.0, -0.45
        for ch in voc:
            if x + ch.width > ancho:
                x, y = 0.0, y - 0.48
            ch.move_to([x_pan + x, y, 0], aligned_edge=LEFT)
            x += ch.width + 0.08

    # ---- 3. Palabras nuevas ----------------------------------------------------
    def nuevas(self):
        self.titulo("Una palabra que no estaba en el corpus")
        grupos = VGroup()
        for k, (palabra, pasos) in enumerate(D["nuevas"].items()):
            y = 1.2 - 2.0 * k
            lab = texto(f"«{palabra}»", size=26, color=FOCO).move_to([-5.2, y, 0])
            if k == 1:
                self.decir("«toques» se queda en tres trozos: «t» + «oque» + «s». Cuanto menos se parece\n"
                           "una palabra a lo que había en el corpus, en más trozos se parte.",
                           voz=NARRACION["toques"])
            actual = fila_fichas(pasos[0]).move_to([-3.6, y, 0], aligned_edge=LEFT)
            if k == 0:
                self.decir("Para trocear un texto nuevo se aplican las reglas aprendidas,\n"
                           "en el mismo orden en que se aprendieron.",
                           voz=NARRACION["aplicar"])
            self.play(FadeIn(lab), FadeIn(actual))
            for paso in pasos[1:]:
                sig = fila_fichas(paso).move_to([-3.6, y, 0], aligned_edge=LEFT)
                self.play(ReplacementTransform(actual, sig), run_time=0.55)
                actual = sig
            res = texto(" + ".join(f"«{p}»" for p in pasos[-1]), size=24, color=OK)
            res.next_to(actual, RIGHT, buff=0.8)
            self.decir("Se paga por token y el contexto se mide en tokens: el mismo texto en\n"
                   "español cuesta más y ocupa más ventana.",
                   voz=NARRACION["coste"])
            self.play(FadeIn(res))
            grupos.add(VGroup(lab, actual, res))
            if k == 0:
                self.pie("«bloqueo» nunca apareció, pero se escribe con piezas conocidas:\n"
                         "«bloque» + «o». Nunca hay palabras fuera del vocabulario.",
                 voz=NARRACION["bloqueo"])
        self.limpiar(grupos, self.titulo_actual)
        self.titulo_actual = None

    # ---- 4. En un modelo real --------------------------------------------------
    def real(self):
        self.titulo(f"En un modelo real: el tokenizador de {R['modelo']}")
        lab = texto("«bloqueo» →", size=26, color=FOCO)
        chips = fila_fichas(R["bloqueo"])
        g = VGroup(lab, chips).arrange(RIGHT, buff=0.3).move_to([0, 2.1, 0])
        self.decir(f"El tokenizador real de {R['modelo']} hace exactamente lo mismo con «bloqueo»:\n"
                   "«·bloque» + «o». (El «·» es el espacio que va delante.)",
                   voz=NARRACION["qwen"])
        self.play(FadeIn(g))
        filas = VGroup()
        for k, (idioma, piezas) in enumerate([("inglés", R["en"]), ("español", R["es"])]):
            y = 0.6 - 1.25 * k
            l = texto(idioma, size=22, color=TINTA).move_to([-5.9, y, 0])
            c = fila_fichas(piezas, size=19, alto=0.42).move_to([-5.0, y, 0], aligned_edge=LEFT)
            if c.get_right()[0] > 5.6:
                c.scale_to_fit_width(10.6).move_to([-5.0, y, 0], aligned_edge=LEFT)
            n = texto(f"{len(piezas)}", size=28, color=PROC if k == 0 else FOCO).move_to([6.3, y, 0])
            filas.add(VGroup(l, c, n))
        cab = texto("tokens", size=18, color=SUAVE).next_to(filas[0][2], UP, buff=0.25)
        self.decir(f"La misma frase: {len(R['en'])} tokens en inglés y {len(R['es'])} en español. «gustaría» y «leche»\n"
                   "se parten porque el vocabulario se aprendió con más inglés que español.",
                   voz=NARRACION["idiomas"])
        self.play(FadeIn(filas[0]), FadeIn(cab))
        self.play(FadeIn(filas[1]))
        q = round(100 * R["recargo_qwen"])
        gp = round(100 * R["recargo_gpt2"])
        res = texto(f"Experimento 2 (5 frases): el español gasta un {q} % más con {R['modelo']}\n"
                    f"y un {gp} % más con GPT-2, entrenado casi solo en inglés.",
                    size=22, color=TINTA, line_spacing=0.9).move_to([0, -2.0, 0])
        self.play(FadeIn(res))
