"""
Datos reales del vídeo 2 de la serie de funciones de pérdida
(animaciones/perdida_contrastiva.py, para bloque1/01c-embeddings.qmd):
pérdida contrastiva (InfoNCE), temperatura τ y tamaño del lote.

Mismo modelo y mismo FAQ que 01c/01e. Pares (pregunta, respuesta correcta)
tomados de las preguntas de 01c y de las de prueba de 01e, cada uno con un
documento distinto. La pérdida es la de 01c:

    L = −(1/N) Σ_i log softmax(S_i / τ)_i

1. Matriz de similitudes de un lote de 6 pares (incluye E-4012 y E-4021, que
   el modelo confunde: un «negativo difícil»).
2. Para la fila de E-4012 y varias τ: probabilidad de cada respuesta, pérdida
   de la fila, pérdida media del lote y reparto del gradiente entre los
   negativos (∂L/∂s_ij = p_ij / τ, que se concentra en el negativo difícil
   cuando τ es pequeña).
3. Tamaño del lote: pérdida media (τ = 0.05) sobre todos los subconjuntos de N
   pares de los 9 disponibles, frente a log N (la de un modelo que no
   distingue nada).

Uso (desde la raíz del proyecto):
    .venv/bin/python3 scripts/build_perdida_contrastiva_anim_data.py
"""

import itertools
import json
import math
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

SALIDA = Path(__file__).resolve().parent.parent / "animaciones" / "datos_perdida_contrastiva.json"
MODELO = "paraphrase-multilingual-MiniLM-L12-v2"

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
ETIQUETAS = [
    "Pagar con tarjeta", "Límite de pago con tarjeta", "Reembolsos", "Comisión SEPA",
    "Transf. internacionales", "Tarjeta perdida", "Qué es el IBAN", "Cambiar contraseña",
    "Límite en cajeros", "Abrir una cuenta", "Préstamos personales", "Hipoteca y Euríbor",
    "Error E-4021", "Error E-4012",
]

# (pregunta, documento correcto). Los 6 primeros forman el lote del vídeo.
PARES = [
    ("¿Cómo bloqueo mi tarjeta si la pierdo?", 5),
    ("¿Cuánto cuesta una transferencia SEPA?", 3),
    ("¿Qué es el IBAN?", 6),
    ("¿qué significa el error E-4012?", 13),
    ("rechazo por falta de fondos", 12),
    ("¿Cada cuánto se revisa la hipoteca variable?", 11),
    ("Quiero que me devuelvan el dinero de una compra", 2),
    ("comisión del 2 % en transferencias internacionales", 4),
    ("he olvidado mi clave de acceso", 7),
]
N_LOTE = 6
FOCO = 3                       # fila de E-4012
TAUS = [1.0, 0.2, 0.05, 0.01]
TAU_SBERT = 0.05               # sentence-transformers: MultipleNegativesRankingLoss, scale = 20


def softmax_filas(S, tau):
    Z = S / tau
    Z = Z - Z.max(axis=1, keepdims=True)
    P = np.exp(Z)
    return P / P.sum(axis=1, keepdims=True)


def perdida(S, tau):
    P = softmax_filas(S, tau)
    return float(-np.log(np.diag(P)).mean())


def main() -> None:
    modelo = SentenceTransformer(MODELO)
    Q = modelo.encode([q for q, _ in PARES], normalize_embeddings=True)
    R = modelo.encode([FAQ[d] for _, d in PARES], normalize_embeddings=True)
    S_todo = Q @ R.T
    S = S_todo[:N_LOTE, :N_LOTE]

    filas = []
    for tau in TAUS:
        P = softmax_filas(S, tau)
        p = P[FOCO]
        neg = [j for j in range(N_LOTE) if j != FOCO]
        reparto = {j: float(p[j] / (1 - p[FOCO])) for j in neg}   # proporción del empujón a cada negativo
        filas.append({
            "tau": tau,
            "p": [round(float(x), 4) for x in p],
            "perdida_fila": round(float(-math.log(p[FOCO])), 4),
            "perdida_lote": round(perdida(S, tau), 4),
            "reparto": {str(j): round(v, 4) for j, v in reparto.items()},
            "p_diag": [round(float(x), 4) for x in np.diag(P)],
        })
        print(f"τ={tau}: p fila E-4012 = {np.round(p, 3)}  L_fila={-math.log(p[FOCO]):.3f}  "
              f"L_lote={perdida(S, tau):.3f}  reparto={ {ETIQUETAS[PARES[j][1]]: round(v, 2) for j, v in reparto.items()} }")

    lote = []
    for n in range(2, len(PARES) + 1):
        ls = [perdida(S_todo[np.ix_(c, c)], TAU_SBERT) for c in itertools.combinations(range(len(PARES)), n)]
        lote.append({"N": n, "media": round(float(np.mean(ls)), 4), "logN": round(math.log(n), 4),
                     "subconjuntos": len(ls)})
        print(f"N={n}: L medio={np.mean(ls):.3f}  log N={math.log(n):.3f}  ({len(ls)} lotes)")

    datos = {
        "modelo": MODELO,
        "preguntas": [q for q, _ in PARES[:N_LOTE]],
        "respuestas": [ETIQUETAS[d] for _, d in PARES[:N_LOTE]],
        "S": np.round(S, 4).tolist(),
        "foco": FOCO,
        "taus": filas,
        "tau_sbert": TAU_SBERT,
        "lote": lote,
    }
    SALIDA.write_text(json.dumps(datos, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Escrito {SALIDA.relative_to(SALIDA.parent.parent)}")
    print(np.round(S, 2))


if __name__ == "__main__":
    main()
