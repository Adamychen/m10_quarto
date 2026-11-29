"""
Datos reales para la animación del índice vectorial (animaciones/indice_vectorial.py).

Con el mismo modelo y el mismo FAQ que bloque1/01d-vectordb.qmd calcula:
  1. El coseno de la consulta «¿Cuánto cobran por enviar dinero al extranjero?»
     con las 14 frases del FAQ, y su top-3.
  2. El benchmark de la sección «El compromiso se mide, no se supone»: búsqueda
     exacta, IVF (nprobe 1/4/16) y HNSW (efSearch 4/16/64/256) sobre 200.000
     vectores sintéticos, con el mismo código y la misma semilla que el capítulo.
     El recall es reproducible; los ms dependen de la máquina.

Escribe animaciones/datos_vectordb.json.

Uso (desde la raíz del proyecto):
    .venv/bin/python scripts/build_vectordb_anim_data.py
"""

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"     # evita un conflicto de OpenMP en macOS
os.environ["OMP_NUM_THREADS"] = "1"

import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import faiss  # noqa: E402
import numpy as np  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

RAIZ = Path(__file__).resolve().parent.parent
MODELO = "paraphrase-multilingual-MiniLM-L12-v2"
CONSULTA = "¿Cuánto cobran por enviar dinero al extranjero?"
CORRECTA = 4  # «Las transferencias internacionales tienen una comisión del 2 %...»

# Copia literal del FAQ de bloque1/01d-vectordb.qmd, en el mismo orden.
FAQ = [
    ("pagos", "Puedes pagar con tarjeta de crédito o débito en cualquier comercio adherido."),
    ("pagos", "No se admite el pago con tarjeta en operaciones superiores a 3.000 euros; usa transferencia."),
    ("pagos", "Para pedir un reembolso, solicita la devolución en la app en un plazo de 14 días."),
    ("transferencias", "La comisión por transferencia SEPA es de 0,50 euros por operación."),
    ("transferencias", "Las transferencias internacionales tienen una comisión del 2 % del importe."),
    ("seguridad", "Si pierdes tu tarjeta, bloquéala desde la app o llama al teléfono de atención 24 horas."),
    ("transferencias", "El IBAN es el código que identifica tu cuenta bancaria en transferencias nacionales e internacionales."),
    ("seguridad", "Para cambiar tu contraseña, entra en Ajustes > Seguridad y pulsa «Restablecer»."),
    ("efectivo", "El límite diario de retirada en cajeros es de 600 euros."),
    ("cuentas", "Abrir una cuenta nueva es gratis y se completa en cinco minutos con tu DNI."),
    ("financiacion", "Los préstamos personales se conceden en 24 horas si tienes la nómina domiciliada."),
    ("financiacion", "La hipoteca a tipo variable se revisa cada seis meses según el Euríbor."),
    ("errores", "Error E-4021: la operación fue rechazada por saldo insuficiente."),
    ("errores", "Error E-4012: la tarjeta ha caducado y debe renovarse."),
]


def cosenos():
    modelo = SentenceTransformer(MODELO)
    emb = modelo.encode([t for _, t in FAQ], normalize_embeddings=True)
    q = modelo.encode([CONSULTA], normalize_embeddings=True)[0]
    cos = emb @ q
    top = [int(i) for i in np.argsort(-cos)[:3]]
    if top[0] != CORRECTA:
        sys.exit(f"El top-1 real no es la frase {CORRECTA}: top-3 = {top} "
                 f"({[FAQ[i][1] for i in top]}). El guion necesita revisarse.")
    faq = [{"tema": t, "texto": x, "cos": round(float(c), 3)} for (t, x), c in zip(FAQ, cos)]
    return faq, top


def benchmark():
    # Mismo código que bloque1/01d-vectordb.qmd (sección sec-benchmark-ann).
    rng = np.random.default_rng(0)
    N, d, C = 200_000, 128, 300
    centros = rng.normal(size=(C, d)).astype("float32")
    X = centros[rng.integers(0, C, size=N)] + 1.1 * rng.normal(size=(N, d)).astype("float32")
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    consultas = centros[rng.integers(0, C, size=200)] + 1.1 * rng.normal(size=(200, d)).astype("float32")
    consultas /= np.linalg.norm(consultas, axis=1, keepdims=True)
    k = 10

    def ms_por_consulta(indice):
        t = time.perf_counter()
        _, I = indice.search(consultas, k)
        return (time.perf_counter() - t) / len(consultas) * 1000, I

    exacto = faiss.IndexFlatIP(d)
    exacto.add(X)
    t_exacto, verdad = ms_por_consulta(exacto)

    def recall(I):
        return float(np.mean([len(set(a) & set(b)) / k for a, b in zip(I, verdad)]))

    ivf = faiss.IndexIVFFlat(faiss.IndexFlatIP(d), d, 512, faiss.METRIC_INNER_PRODUCT)
    ivf.train(X)
    ivf.add(X)
    filas_ivf = []
    for nprobe in (1, 4, 16):
        ivf.nprobe = nprobe
        t, I = ms_por_consulta(ivf)
        filas_ivf.append({"nprobe": nprobe, "ms": round(t, 3), "recall": round(recall(I), 2)})

    hnsw = faiss.IndexHNSWFlat(d, 16, faiss.METRIC_INNER_PRODUCT)
    hnsw.hnsw.efConstruction = 64
    t0 = time.perf_counter()
    hnsw.add(X)
    t_build = time.perf_counter() - t0
    filas_hnsw = []
    for ef in (4, 16, 64, 256):
        hnsw.hnsw.efSearch = ef
        t, I = ms_por_consulta(hnsw)
        filas_hnsw.append({"ef": ef, "ms": round(t, 3), "recall": round(recall(I), 2)})

    return {"n": N, "d": d, "k": k,
            "exacto": {"ms": round(t_exacto, 3), "recall": 1.0, "mb": round(X.nbytes / 1e6)},
            "ivf": filas_ivf, "hnsw": filas_hnsw,
            "construccion_hnsw_s": round(t_build, 1)}


def main():
    faq, top = cosenos()
    print("top-3:", [(i, faq[i]["cos"], faq[i]["texto"][:50]) for i in top])
    b = benchmark()
    print(f"exacto: {b['exacto']}")
    for r in b["ivf"]:
        print("ivf   :", r)
    for r in b["hnsw"]:
        print("hnsw  :", r)
    datos = {"modelo": MODELO, "consulta": CONSULTA, "faq": faq, "top": top, "benchmark": b}
    salida = RAIZ / "animaciones" / "datos_vectordb.json"
    salida.write_text(json.dumps(datos, ensure_ascii=False, indent=1))
    print(f"→ {salida.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
