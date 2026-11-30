"""
Datos reales para la animación de la historia (animaciones/historia.py).

Con las tres frases de bloque1/00-panorama.qmd calcula:
  1. TF-IDF con el mismo vectorizador que la demo de la página: vocabulario,
     palabras de cada frase, palabras compartidas por cada par y matriz de similitud coseno.
  2. La similitud coseno entre sus embeddings de frase, con el mismo modelo que
     el resto de la serie (paraphrase-multilingual-MiniLM-L12-v2).

Escribe animaciones/datos_historia.json.

Uso (desde la raíz del proyecto):
    .venv/bin/python scripts/build_historia_anim_data.py
"""

import json
from itertools import combinations
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

RAIZ = Path(__file__).resolve().parent.parent
MODELO = "paraphrase-multilingual-MiniLM-L12-v2"
FRASES = [
    "El gato duerme sobre la alfombra.",
    "Un felino descansa en la moqueta.",
    "La bolsa europea cerró al alza.",
]


def redondear(m):
    return [[round(float(x), 3) for x in fila] for fila in m]


def tfidf():
    vec = TfidfVectorizer(lowercase=True, strip_accents="unicode")
    X = vec.fit_transform(FRASES)
    analizar = vec.build_analyzer()
    palabras = [set(analizar(f)) for f in FRASES]
    compartidas = {f"{i}-{j}": sorted(palabras[i] & palabras[j])
                   for i, j in combinations(range(len(FRASES)), 2)}
    return {"vocabulario": sorted(vec.vocabulary_), "palabras": [sorted(p) for p in palabras],
            "compartidas": compartidas,
            "sim": redondear(cosine_similarity(X))}


def embeddings():
    emb = SentenceTransformer(MODELO).encode(FRASES, normalize_embeddings=True)
    return {"modelo": MODELO, "sim": redondear(np.asarray(emb) @ np.asarray(emb).T)}


def main():
    datos = {"frases": FRASES, "tfidf": tfidf(), "embeddings": embeddings()}
    for nombre in ("tfidf", "embeddings"):
        print(nombre)
        for fila in datos[nombre]["sim"]:
            print("  ", fila)
    print("compartidas:", datos["tfidf"]["compartidas"])
    salida = RAIZ / "animaciones" / "datos_historia.json"
    salida.write_text(json.dumps(datos, ensure_ascii=False, indent=2))
    print("escrito", salida.relative_to(RAIZ))


if __name__ == "__main__":
    main()
