"""
Datos reales para la animación de embeddings (animaciones/embeddings.py).

Con el mismo modelo que bloque1/01c-embeddings.qmd calcula:
  1. Los tokens de una frase, sus vectores de entrada (estáticos), sus estados
     contextuales de la última capa, el mean pooling y el vector normalizado.
  2. La similitud entre los estados de «banco» en dos frases distintas.
  3. La matriz pregunta-respuesta del ejemplo contrastivo de 01c y su softmax.
  4. Los cosenos del caso de la negación.
  5. Una simulación de juguete en 2D de la pérdida contrastiva (InfoNCE): los
     puntos se mueven libremente por descenso de gradiente. No es el modelo
     real; sirve para ver qué hace la pérdida.

Uso (desde la raíz del proyecto):
    .venv/bin/python scripts/build_embedding_anim_data.py
"""

import json
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

RAIZ = Path(__file__).resolve().parent.parent
MODELO = "paraphrase-multilingual-MiniLM-L12-v2"
FRASE = "¿Cómo bloqueo mi tarjeta si la pierdo?"
DIMS = 8  # dimensiones que se dibujan

FAQ_TARJETA = "Si pierdes tu tarjeta, bloquéala desde la app o llama al teléfono de atención 24 horas."
FAQ_SEPA = "La comisión por transferencia SEPA es de 0,50 euros por operación."
FAQ_IBAN = "El IBAN es el código que identifica tu cuenta bancaria en transferencias nacionales e internacionales."
PREGUNTAS = ["¿Cómo bloqueo mi tarjeta si la pierdo?", "¿Cuánto cuesta una transferencia SEPA?", "¿Qué es el IBAN?"]
RESPUESTAS = [FAQ_TARJETA, FAQ_SEPA, FAQ_IBAN]

BANCO = ["El banco aprobó la hipoteca.", "El banco estaba junto al río."]
NEG_BASE = "El banco aprobó la hipoteca."
NEG_OTRAS = ["El banco no aprobó la hipoteca.", "El banco concedió el préstamo hipotecario.",
             "Mañana lloverá en Sevilla."]


def estados(modelo, frase):
    tok = modelo.tokenizer(frase, return_tensors="pt")
    hf = modelo[0].auto_model
    with torch.no_grad():
        entrada = hf.embeddings.word_embeddings(tok["input_ids"])[0]
        ctx = hf(**tok).last_hidden_state[0]
    piezas = modelo.tokenizer.convert_ids_to_tokens(tok["input_ids"][0])
    return piezas, entrada.numpy(), ctx.numpy()


def simulacion(n_pares=4, pasos=300, tau=0.3, lr=0.08, seed=3):
    """InfoNCE en 2D con puntos libres (normalizados al círculo unidad)."""
    rng = np.random.default_rng(seed)
    ang_q = rng.uniform(0, 2 * np.pi, n_pares)
    ang_r = rng.uniform(0, 2 * np.pi, n_pares)
    frames, perdidas = [], []
    for paso in range(pasos + 1):
        q = np.stack([np.cos(ang_q), np.sin(ang_q)], 1)
        r = np.stack([np.cos(ang_r), np.sin(ang_r)], 1)
        s = q @ r.T / tau
        p = np.exp(s - s.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        perdidas.append(float(-np.log(np.diag(p)).mean()))
        if paso % 5 == 0:
            frames.append({"q": ang_q.tolist(), "r": ang_r.tolist(), "perdida": perdidas[-1]})
        g = (p - np.eye(n_pares)) / tau / n_pares       # dL/ds
        dq = g @ r                                       # dL/dq
        dr = g.T @ q
        # gradiente respecto al ángulo: derivada de (cos, sin) es (-sin, cos)
        ang_q -= lr * (dq * np.stack([-np.sin(ang_q), np.cos(ang_q)], 1)).sum(1)
        ang_r -= lr * (dr * np.stack([-np.sin(ang_r), np.cos(ang_r)], 1)).sum(1)
    return frames


def main():
    modelo = SentenceTransformer(MODELO, device="cpu")

    piezas, entrada, ctx = estados(modelo, FRASE)
    ids = modelo.tokenizer(FRASE)["input_ids"]
    pesos = modelo[0].auto_model.embeddings.word_embeddings.weight.detach().numpy()
    vocab = len(modelo.tokenizer)  # 250 002 tokens (la matriz tiene alguna fila de relleno más)
    # Filas de la tabla que se dibujan: las tres primeras, las de algunos
    # tokens de la frase y la última
    elegidos = sorted({0, 1, 2, vocab - 1} | {ids[piezas.index(t)] for t in ("o", "▁mi", "▁tarjeta", "▁si")})
    tabla = [{"id": int(i), "token": modelo.tokenizer.convert_ids_to_tokens(int(i)),
              "valores": pesos[i, :DIMS].round(3).tolist()} for i in elegidos]
    media = ctx.mean(0)
    final = modelo.encode([FRASE], normalize_embeddings=True)[0]
    assert np.allclose(media / np.linalg.norm(media), final, atol=1e-4), "el pooling no coincide"

    # «banco» en dos contextos
    vb = []
    for f in BANCO:
        p, ent, c = estados(modelo, f)
        i = p.index("▁banco")
        vb.append((ent[i], c[i]))
    cos = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))

    Q = modelo.encode(PREGUNTAS, normalize_embeddings=True)
    R = modelo.encode(RESPUESTAS, normalize_embeddings=True)
    S = Q @ R.T

    def softmax(S, tau):
        P = np.exp(S / tau)
        return P / P.sum(1, keepdims=True)

    e_base = modelo.encode([NEG_BASE], normalize_embeddings=True)[0]
    e_otras = modelo.encode(NEG_OTRAS, normalize_embeddings=True)

    datos = {
        "modelo": MODELO, "frase": FRASE, "dim": int(ctx.shape[1]),
        "tokens": piezas,
        "ids": [int(i) for i in ids],
        "vocab": vocab,
        "tabla": tabla,
        "entrada": entrada[:, :DIMS].round(3).tolist(),
        "contexto": ctx[:, :DIMS].round(3).tolist(),
        "media": media[:DIMS].round(3).tolist(),
        "final": final[:DIMS].round(3).tolist(),
        "banco": {"frases": BANCO, "cos_entrada": round(cos(vb[0][0], vb[1][0]), 3),
                  "cos_contexto": round(cos(vb[0][1], vb[1][1]), 3),
                  "entrada": [v[0][:DIMS].round(3).tolist() for v in vb],
                  "contexto": [v[1][:DIMS].round(3).tolist() for v in vb]},
        "contrastivo": {"preguntas": PREGUNTAS, "respuestas": RESPUESTAS,
                        "S": S.round(3).tolist(),
                        "P_tau1": softmax(S, 1.0).round(3).tolist(),
                        "P_tau005": softmax(S, 0.05).round(3).tolist()},
        "negacion": {"base": NEG_BASE, "otras": NEG_OTRAS,
                     "cos": [round(float(e_base @ e), 3) for e in e_otras]},
        "simulacion": simulacion(),
    }
    out = RAIZ / "animaciones/datos_embeddings.json"
    out.write_text(json.dumps(datos, ensure_ascii=False, indent=1))
    print("tokens:", piezas)
    print("banco:", datos["banco"])
    print("S:", np.round(S, 2).tolist())
    print("P(τ=0.05) diag:", np.round(np.diag(softmax(S, 0.05)), 2))
    print("negación:", datos["negacion"]["cos"])
    sim = datos["simulacion"]
    print("simulación: pérdida", round(sim[0]["perdida"], 3), "→", round(sim[-1]["perdida"], 3), len(sim), "frames")


if __name__ == "__main__":
    main()
