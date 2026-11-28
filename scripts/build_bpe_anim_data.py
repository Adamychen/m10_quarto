"""
Datos para la animación de tokenización BPE (animaciones/bpe.py).

1. Entrena BPE sobre un corpus de juguete en español (mismo algoritmo que la
   celda «BPE paso a paso» de bloque1/01b-llms.qmd) y guarda, en cada vuelta,
   los pares más frecuentes y cómo queda troceada cada palabra.
2. Aplica las fusiones aprendidas a palabras que no estaban en el corpus.
3. Con el tokenizador real de Qwen2.5 (el de 01b) trocea una frase de tres
   formas (caracteres, palabras, tokens) y compara inglés y español.

Uso (desde la raíz del proyecto):
    .venv/bin/python scripts/build_bpe_anim_data.py
"""

import json
import statistics
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

RAIZ = Path(__file__).resolve().parent.parent
CORPUS = {"bloque": 4, "bloques": 3, "toque": 3, "parque": 4, "parques": 2, "toco": 2}
VUELTAS = 8
NUEVAS = ["bloqueo", "toques"]

FRASE = "La tokenización trocea el texto."
PAR_EN = "I would like a cup of coffee with milk, please."
PAR_ES = "Me gustaría una taza de café con leche, por favor."
# Los cinco pares del Experimento 2 de 01b
PARES = [
    ("The weather is very nice today and we are going to the park.", "El tiempo está muy bonito hoy y vamos a ir al parque."),
    ("I would like a cup of coffee with milk, please.", "Me gustaría una taza de café con leche, por favor."),
    ("The doctor asked the patient about his medical history.", "El médico preguntó al paciente por su historial médico."),
    ("Unfortunately the train was delayed because of the storm.", "Por desgracia el tren se retrasó a causa de la tormenta."),
    ("Data science combines statistics, programming and domain knowledge.", "La ciencia de datos combina estadística, programación y conocimiento del dominio."),
]


def fusionar(simbolos, par):
    salida, i = [], 0
    while i < len(simbolos):
        if i < len(simbolos) - 1 and (simbolos[i], simbolos[i + 1]) == par:
            salida.append(simbolos[i] + simbolos[i + 1])
            i += 2
        else:
            salida.append(simbolos[i])
            i += 1
    return salida


def entrenar():
    palabras = {p: list(p) for p in CORPUS}
    vueltas = []
    for _ in range(VUELTAS):
        pares = Counter()
        for p, simb in palabras.items():
            for a, b in zip(simb, simb[1:]):
                pares[(a, b)] += CORPUS[p]
        top = pares.most_common(3)          # en empate gana el que apareció antes
        par = top[0][0]
        palabras = {p: fusionar(s, par) for p, s in palabras.items()}
        vueltas.append({"par": list(par), "frecuencia": top[0][1],
                        "top": [[a, b, f] for (a, b), f in top],
                        "palabras": {p: list(s) for p, s in palabras.items()}})
    return vueltas


def aplicar(palabra, vueltas):
    pasos = [list(palabra)]
    for v in vueltas:
        nuevo = fusionar(pasos[-1], tuple(v["par"]))
        if nuevo != pasos[-1]:
            pasos.append(nuevo)
    return pasos


def piezas(tok, texto):
    return [tok.decode([i]) for i in tok.encode(texto)]


def main():
    vueltas = entrenar()
    qwen = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    gpt2 = AutoTokenizer.from_pretrained("distilgpt2")

    def recargo(t):
        en = statistics.mean(len(t.encode(e)) / len(e.split()) for e, _ in PARES)
        es = statistics.mean(len(t.encode(s)) / len(s.split()) for _, s in PARES)
        return round(es / en - 1, 3)

    datos = {
        "corpus": CORPUS,
        "letras": sorted({c for p in CORPUS for c in p}),
        "vueltas": vueltas,
        "nuevas": {p: aplicar(p, vueltas) for p in NUEVAS},
        "real": {
            "modelo": "Qwen2.5",
            "vocab": len(qwen),
            "frase": FRASE,
            "caracteres": len(FRASE),
            "palabras": len(FRASE.split()),
            "tokens": piezas(qwen, FRASE),
            "bloqueo": piezas(qwen, " bloqueo"),
            "en": piezas(qwen, PAR_EN),
            "es": piezas(qwen, PAR_ES),
            "recargo_qwen": recargo(qwen),
            "recargo_gpt2": recargo(gpt2),
        },
    }
    out = RAIZ / "animaciones/datos_bpe.json"
    out.write_text(json.dumps(datos, ensure_ascii=False, indent=1))
    for v in vueltas:
        print(v["par"], v["frecuencia"], v["top"])
    print(datos["nuevas"])
    r = datos["real"]
    print(r["vocab"], r["tokens"], r["bloqueo"])
    print(len(r["en"]), r["en"])
    print(len(r["es"]), r["es"])
    print("recargo", r["recargo_qwen"], r["recargo_gpt2"])


if __name__ == "__main__":
    main()
