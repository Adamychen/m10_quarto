"""
Animación 1/4 de la atención, para bloque1/01a-transformer.qmd.

Idea intuitiva: «era» es un verbo con el sujeto omitido y reparte su atención
entre el resto de la frase para encontrarlo. Después se cambia «grande» por «pequeña» y la atención pasa de
«trofeo» a «maleta»: la atención depende del sentido, no de la posición.

Los pesos son los mismos que la demo interactiva demos/atencion.qmd: son
ilustrativos (diseñados a mano), no salen de un modelo real. Las animaciones 2 y 3
(atencion_busqueda.py, atencion_matrices.py) muestran de dónde salen los pesos.

Render (desde la raíz del proyecto):
    .venv/bin/manim -qm animaciones/atencion.py AtencionEra
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from comun import *  # noqa: E402,F401,F403

PALABRAS_1 = ["El", "trofeo", "no", "cabía", "en", "la", "maleta",
              "porque", "era", "demasiado", "grande"]
PALABRAS_2 = PALABRAS_1[:-1] + ["pequeña"]
ERA = 8
CAMBIA = 10

# Mismos pesos que demos/atencion.qmd: {índice de palabra: peso sin normalizar}
ATT_1 = {1: 6, 10: 3, 6: 1.5, 7: 1.5, 9: 1}
ATT_2 = {6: 6, 10: 3, 1: 1.5, 7: 1.5, 9: 1}


def normalizar(att):
    total = sum(att.values())
    return {j: w / total for j, w in att.items()}


P1, P2 = normalizar(ATT_1), normalizar(ATT_2)
assert P1.keys() == P2.keys()


def pct(p):
    # Un decimal: así los porcentajes mostrados suman exactamente 100 %.
    # Punto decimal, como el resto del sitio y las demás animaciones.
    return f"{100 * p:.1f} %"


def frase(palabras):
    # Un único Text para que todas las palabras compartan la línea base
    # (con Text sueltos, «porque» o «grande» suben por sus descendentes).
    # Text no crea glifos para los espacios: se trocea por longitud.
    t = texto(" ".join(palabras), size=30)
    g, i = VGroup(), 0
    for k, w in enumerate(palabras):
        # Un poco más de aire entre palabras que el espacio normal.
        g.add(VGroup(*t[i:i + len(w)]).shift(RIGHT * 0.1 * k))
        i += len(w)
    return g.center()


# Arcos y etiquetas a una altura fija: no dependen de si la palabra tiene
# letras altas («trofeo») o con descendente («porque»).
Y_ARCO = 0.0
Y_ETIQ = 0.0


def arco(origen, destino, p):
    inicio = np.array([origen.get_center()[0], Y_ARCO, 0])
    fin = np.array([destino.get_center()[0], Y_ARCO, 0])
    altura = 0.35 + 0.28 * abs(fin[0] - inicio[0])
    return CubicBezier(inicio, inicio + UP * altura, fin + UP * altura, fin,
                       color=PROC, stroke_width=2 + 18 * p)


def etiqueta(destino, p):
    return texto(pct(p), size=20, color=PROC).move_to([destino.get_center()[0], Y_ETIQ, 0])


# Guion de la voz en off. El pie en pantalla resume la idea; la voz la explica
# con más calma, como lo contaría un profesor. Cada clave corresponde a un pie,
# en orden.
NARRACION = {
    "sujeto": (
        "Lee esta frase: el trofeo no cabía en la maleta porque era demasiado grande. "
        "Tú sabes al instante qué era lo grande. Pero fíjate en la palabra era: es el verbo "
        "ser, y su sujeto no aparece escrito. Era, ¿quién? Por sí sola no lo dice. Para "
        "saberlo, el modelo tiene que mirar al resto de la frase y encontrar ese sujeto."
    ),
    "pesos": (
        "Eso es justo lo que hace el mecanismo de atención. Desde era, le da a cada palabra "
        "de la frase un peso, que indica cuánto se fija en ella. Cuanto más grueso es el "
        "arco, más atención recibe esa palabra. Y entre todas, los pesos suman siempre el "
        "cien por cien."
    ),
    "trofeo": (
        "La palabra que más atención se lleva es trofeo, casi la mitad del total. Tiene "
        "sentido: si algo no cabía por ser demasiado grande, tenía que ser el trofeo. "
        "Así, la representación de era se llena con información de trofeo."
    ),
    "maleta": (
        "Ahora cambiamos una sola palabra: en vez de grande, decimos pequeña. De repente, "
        "lo que no cabe bien es la maleta, y la atención se va hacia ella. Ninguna palabra "
        "se ha movido de sitio. Lo que ha cambiado es el sentido de la frase, y la atención "
        "lo sigue."
    ),
    "cierre": (
        "Y esto no lo hace solo era: cada palabra de la frase hace lo mismo con todas las "
        "demás, y todas a la vez. La pregunta lógica es de dónde salen estos pesos. "
        "Eso es lo que vamos a ver a continuación."
    ),
}


class AtencionEra(EscenaExplicada):
    def construct(self):
        self.portada("La atención",
                     "¿Qué era demasiado grande?",
                     "Bloque 1 · Transformer · La atención, 1 de 4",
                     voz="La atención, primera de cuatro animaciones. Empezamos con una "
                         "pregunta sencilla: en una frase, ¿qué era demasiado grande?")
        self.contenido()
        self.cierre("La atención depende del sentido, no de la posición.",
                    "de dónde salen consulta, clave y valor")

    def contenido(self):
        # Las dos frases comparten posición: solo cambia la última palabra.
        f2 = frase(PALABRAS_2).move_to(DOWN * 0.3)
        f1 = frase(PALABRAS_1)
        f1.shift(f2[0].get_center() - f1[0].get_center())
        global Y_ARCO, Y_ETIQ
        Y_ARCO = f2.get_top()[1] + 0.12
        Y_ETIQ = f2.get_bottom()[1] - 0.3

        aviso = texto("Pesos ilustrativos", size=18, color=SUAVE)
        aviso.to_corner(UR, buff=0.25)

        # 1. Planteamiento
        self.titulo("¿Qué era demasiado grande?")
        self.decir("«era» es un verbo sin sujeto escrito: no dice qué es lo grande.\n"
                   "Para saberlo tiene que mirar al resto de la frase.",
                   voz=NARRACION["sujeto"])
        self.play(LaggedStart(*[FadeIn(p, shift=UP * 0.1) for p in f1],
                              lag_ratio=0.08), run_time=1.6)
        era = f1[ERA]
        marco = SurroundingRectangle(era, color=FOCO, buff=0.1)
        self.play(era.animate.set_color(FOCO), Create(marco), FadeIn(aviso))

        # 2. Arcos de atención, de mayor a menor peso
        self.decir("La atención da a cada palabra un peso: cuánto se fija «era»\n"
                   "en ella. Arco más grueso = más atención. Los pesos suman 100 %.",
                   voz=NARRACION["pesos"])
        arcos, etiquetas = {}, {}
        for j, p in sorted(P1.items(), key=lambda kv: -kv[1]):
            arcos[j] = arco(era, f1[j], p)
            etiquetas[j] = etiqueta(f1[j], p)
            self.play(Create(arcos[j]), FadeIn(etiquetas[j]),
                      f1[j].animate.set_color(PROC), run_time=0.7)
        resto = [f1[i] for i in range(len(f1)) if i not in P1 and i != ERA]
        self.play(*[w.animate.set_color(SUAVE) for w in resto], run_time=0.5)

        marco_trofeo = SurroundingRectangle(VGroup(f1[1], etiquetas[1]),
                                            color=OK, buff=0.08)
        self.decir(f"«trofeo» se lleva el {pct(P1[1])}: si algo no cabía por ser\n"
                   "demasiado grande, era el trofeo.",
                   voz=NARRACION["trofeo"])
        self.play(Create(marco_trofeo))
        self.esperar_voz()
        self.play(FadeOut(marco_trofeo), run_time=0.4)

        # 3. Cambiar una sola palabra
        self.titulo("¿Y si cambiamos una sola palabra?")
        self.decir(f"Con «pequeña», lo que no cabe es la maleta: ahora «maleta» se\n"
                   f"lleva el {pct(P2[6])}. Nada ha cambiado de sitio; el sentido sí.",
                   voz=NARRACION["maleta"])
        nueva = f2[CAMBIA].copy().set_color(FOCO)
        self.play(FadeOut(f1[CAMBIA], shift=UP * 0.3),
                  FadeIn(nueva, shift=UP * 0.3), run_time=0.8)
        self.wait(0.6)
        self.play(
            *[Transform(arcos[j], arco(era, f1[j] if j != CAMBIA else nueva, p))
              for j, p in P2.items()],
            *[Transform(etiquetas[j], etiqueta(f1[j] if j != CAMBIA else nueva, p))
              for j, p in P2.items()],
            nueva.animate.set_color(PROC),
            run_time=1.5,
        )
        marco_maleta = SurroundingRectangle(VGroup(f1[6], etiquetas[6]),
                                            color=OK, buff=0.08)
        self.play(Create(marco_maleta))
        self.esperar_voz()

        # 4. Cierre y enlace con la animación 2 (búsqueda)
        self.play(FadeOut(marco_maleta), run_time=0.4)
        self.narrar("Cada palabra hace esto con todas las demás, a la vez.\n"
                    "¿De dónde salen los pesos? Lo vemos a continuación.",
                    voz=NARRACION["cierre"])
