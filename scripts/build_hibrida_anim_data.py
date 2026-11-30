"""
Datos reales de la animación de búsqueda híbrida (animaciones/hibrida.py, para 01e).

Reproduce exactamente el código de bloque1/01e-recuperacion.qmd (mismo FAQ,
mismo tokenizador, mismo BM25 con k1=1.5 y b=0.75, mismo modelo de embeddings
y mismo RRF con c=60) y guarda en animaciones/datos_hibrida.json:

1. Para cada consulta del guion: tokens, IDF y aportación de cada término a
   cada documento (BM25), ranking léxico, cosenos y ranking denso, y la
   fusión RRF con la aportación de cada ranking.
2. Las métricas hit@1, hit@3 y MRR de los tres métodos sobre las 12 preguntas
   de prueba de 01e.

Uso (desde la raíz del proyecto):
    .venv/bin/python3 scripts/build_hibrida_anim_data.py
"""

import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

SALIDA = Path(__file__).resolve().parent.parent / "animaciones" / "datos_hibrida.json"
MODELO = "paraphrase-multilingual-MiniLM-L12-v2"
K1, B, C = 1.5, 0.75, 60

# ---- Copia literal de 01e ---------------------------------------------------
PALABRAS_VACIAS = set("el la los las un una unos unas de del al a en y o que qué me mi tu te se es por con para si su sus lo como cuánto cuál cómo cada".split())


def tokenizar(texto):
    palabras = re.findall(r"[a-záéíóúñü0-9\-]+", texto.lower())
    return [p for p in palabras if p not in PALABRAS_VACIAS]


FAQ = [
    "Puedes pagar con tarjeta de crédito o débito en cualquier comercio adherido.",
    "No se admite el pago con tarjeta en operaciones superiores a 3.000 euros; usa transferencia.",
    "Para pedir un reembolso, solicita la devolución en la app en un plazo de 14 días.",
    "La comisión por transferencia SEPA es de 0,50 euros por operación.",
    "Las transferencias internacionales tienen una comisión del 2 % del importe.",
    "Si pierdes tu tarjeta, bloquéala desde la app o llama al teléfono de atención 24 horas.",
    "El IBAN es el código que identifica tu cuenta bancaria en transferencias nacionales e internacionales.",
    "Para cambiar tu contraseña, entra en Ajustes > Seguridad y pulsa «Restablecer».",
    "El límite diario de retirada en cajeros es de 600 euros.",
    "Abrir una cuenta nueva es gratis y se completa en cinco minutos con tu DNI.",
    "Los préstamos personales se conceden en 24 horas si tienes la nómina domiciliada.",
    "La hipoteca a tipo variable se revisa cada seis meses según el Euríbor.",
    "Error E-4021: la operación fue rechazada por saldo insuficiente.",
    "Error E-4012: la tarjeta ha caducado y debe renovarse.",
]

# Etiquetas cortas (las de demos/hibrida.qmd).
ETIQUETAS = [
    "Pagar con tarjeta", "Límite de pago con tarjeta", "Reembolsos", "Comisión SEPA",
    "Transf. internacionales", "Tarjeta perdida", "Qué es el IBAN", "Cambiar contraseña",
    "Límite en cajeros", "Abrir una cuenta", "Préstamos personales", "Hipoteca y Euríbor",
    "Error E-4021", "Error E-4012",
]

PRUEBA = [
    ("¿qué significa el error E-4012?", 13), ("error E-4021", 12),
    ("Quiero que me devuelvan el dinero de una compra", 2), ("he olvidado mi clave de acceso", 7),
    ("¿Cuánto cuesta una transferencia SEPA?", 3), ("¿Cómo bloqueo mi tarjeta si la pierdo?", 5),
    ("¿Qué es el IBAN?", 6), ("¿Cada cuánto se revisa la hipoteca variable?", 11),
    ("comisión del 2 % en transferencias internacionales", 4), ("Euríbor", 11),
    ("rechazo por falta de fondos", 12), ("mi plástico caducó", 13),
]

# Consultas que recorre el vídeo: (consulta, documento correcto).
GUION = [
    ("Euríbor", 11),
    ("he olvidado mi clave de acceso", 7),
    ("¿qué significa el error E-4012?", 13),
]


class BM25:
    def __init__(self, documentos, k1=K1, b=B):
        self.docs = [tokenizar(d) for d in documentos]
        self.k1, self.b = k1, b
        self.N = len(self.docs)
        self.avgdl = sum(len(d) for d in self.docs) / self.N
        self.df = Counter(p for d in self.docs for p in set(d))

    def idf(self, palabra):
        return math.log(1 + (self.N - self.df[palabra] + 0.5) / (self.df[palabra] + 0.5))

    def aportaciones(self, consulta):
        """Matriz términos × documentos con lo que suma cada término (la suma es BM25)."""
        terms = tokenizar(consulta)
        m = np.zeros((len(terms), self.N))
        for i, doc in enumerate(self.docs):
            frecuencias = Counter(doc)
            for t, p in enumerate(terms):
                if p in frecuencias:
                    f = frecuencias[p]
                    norm = f + self.k1 * (1 - self.b + self.b * len(doc) / self.avgdl)
                    m[t, i] = self.idf(p) * f * (self.k1 + 1) / norm
        return terms, m

    def puntuaciones(self, consulta):
        return self.aportaciones(consulta)[1].sum(axis=0)


def main() -> None:
    modelo = SentenceTransformer(MODELO)
    bm25 = BM25(FAQ)
    emb = modelo.encode(FAQ, normalize_embeddings=True)

    def cosenos(q):
        return (modelo.encode([q], normalize_embeddings=True) @ emb.T)[0]

    def r_lex(q):
        p = bm25.puntuaciones(q)
        return [int(i) for i in np.argsort(-p, kind="stable") if p[i] > 0]

    def r_den(q):
        return [int(i) for i in np.argsort(-cosenos(q), kind="stable")]

    def rrf(q):
        puntos = Counter()
        for ranking in (r_lex(q), r_den(q)):
            for pos, doc in enumerate(ranking, start=1):
                puntos[doc] += 1 / (C + pos)
        return puntos

    def r_hib(q):
        return [doc for doc, _ in rrf(q).most_common()]

    consultas = []
    for q, oro in GUION:
        terms, m = bm25.aportaciones(q)
        lex, den, fus = r_lex(q), r_den(q), rrf(q)
        consultas.append({
            "q": q, "oro": oro,
            "terminos": [{"t": t, "df": bm25.df[t], "idf": round(bm25.idf(t), 4)} for t in terms],
            "aport": m.round(4).tolist(),
            "bm25": bm25.puntuaciones(q).round(4).tolist(),
            "cos": cosenos(q).round(4).tolist(),
            "lex": lex, "den": den,
            "rrf": [{"doc": d, "pos_lex": lex.index(d) + 1 if d in lex else None,
                     "pos_den": den.index(d) + 1, "total": round(s, 6)}
                    for d, s in fus.most_common()],
            "hib": r_hib(q),
        })

    def evaluar(f):
        pos = []
        for q, c in PRUEBA:
            r = f(q)
            pos.append(r.index(c) + 1 if c in r else None)
        return {
            "hit1": float(np.mean([p == 1 for p in pos])),
            "hit3": float(np.mean([p is not None and p <= 3 for p in pos])),
            "mrr": round(float(np.mean([1 / p if p else 0 for p in pos])), 4),
            "pos": pos,
        }

    datos = {
        "modelo": MODELO, "k1": K1, "b": B, "c": C, "avgdl": bm25.avgdl,
        "faq": FAQ, "etiquetas": ETIQUETAS,
        "consultas": consultas,
        "prueba": [q for q, _ in PRUEBA],
        "metricas": {"BM25": evaluar(r_lex), "Denso": evaluar(r_den), "Híbrido": evaluar(r_hib)},
    }
    SALIDA.write_text(json.dumps(datos, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Escrito {SALIDA.relative_to(SALIDA.parent.parent)}")
    for c in consultas:
        print(f"\n{c['q']!r}  (correcto: {ETIQUETAS[c['oro']]})")
        print("  términos:", [(t["t"], t["df"], round(t["idf"], 2)) for t in c["terminos"]])
        print("  BM25 :", [(ETIQUETAS[i], round(c["bm25"][i], 2)) for i in c["lex"][:4]] or "nada")
        print("  Denso:", [(ETIQUETAS[i], round(c["cos"][i], 2)) for i in c["den"][:5]])
        print("  RRF  :", [(ETIQUETAS[r["doc"]], r["pos_lex"], r["pos_den"], round(r["total"] * 1000, 3))
                          for r in c["rrf"][:4]])
    for k, v in datos["metricas"].items():
        print(k, {x: v[x] for x in ("hit1", "hit3", "mrr")}, v["pos"])


if __name__ == "__main__":
    main()
