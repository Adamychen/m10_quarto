"""
Datos reales del vídeo 1 de la serie de funciones de pérdida
(animaciones/perdida_ce.py, para bloque3/03c-fine-tuning.qmd):
entropía cruzada, learning rate y épocas.

Todo con Qwen/Qwen3-0.6B y los tres ejemplos de entrenamiento del ejemplo de
Colab de 03c (formato «### Instrucción / ### Entrada / ### Respuesta»). La
pérdida es la entropía cruzada solo sobre los tokens de la respuesta (máscara
SFT), con LoRA r = 8, alpha = 16 en q_proj y v_proj, como en 03c.

1. Una posición concreta: tras «Sentimiento:», el token correcto « NEG». Top-5
   de la distribución, su pérdida −log p y el gradiente sobre los logits
   (p − y), que empuja hacia arriba el correcto y hacia abajo el resto.
2. Learning rate: cuatro entrenamientos idénticos que solo cambian la tasa de
   aprendizaje; pérdida de entrenamiento en cada paso.
3. Épocas: con la tasa de 03c (2e-4), pérdida de entrenamiento y de
   validación (cuatro reseñas que el modelo no ve) a lo largo de las épocas.

Uso (desde la raíz del proyecto):
    .venv/bin/python3 scripts/build_perdida_ce_anim_data.py
"""

import json
import math
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

SALIDA = Path(__file__).resolve().parent.parent / "animaciones" / "datos_perdida_ce.json"
MODELO = "Qwen/Qwen3-0.6B"
DEV = "mps" if torch.backends.mps.is_available() else "cpu"

PLANTILLA = ("### Instrucción:\nClasifica el sentimiento de esta reseña.\n\n"
             "### Entrada:\n{}\n\n### Respuesta:\n")

# Los tres ejemplos de 03c (sección «Infraestructura y ejemplo en Colab»).
TRAIN = [
    ("El producto llegó roto y la atención fue pésima.",
     "Sentimiento: NEGATIVO. El cliente expresa insatisfacción con el estado del producto y el servicio recibido."),
    ("Todo perfecto, entrega rápida y bien embalado.",
     "Sentimiento: POSITIVO. El cliente destaca la calidad del envío y el embalaje."),
    ("El paquete llegó ayer por la tarde.",
     "Sentimiento: NEUTRAL. El cliente solo informa de la recepción sin expresar valoración."),
]
# Reseñas nuevas, mismo formato, que el modelo no ve al entrenar.
VAL = [
    ("La batería dura muy poco y el soporte no contesta.",
     "Sentimiento: NEGATIVO. El cliente se queja de la autonomía y de la falta de respuesta del soporte."),
    ("Me encanta, funciona mejor de lo que esperaba.",
     "Sentimiento: POSITIVO. El cliente muestra satisfacción y supera sus expectativas."),
    ("He recibido la factura por correo electrónico.",
     "Sentimiento: NEUTRAL. El cliente solo confirma la recepción de un documento."),
    ("La talla no corresponde y tardaron un mes en enviarlo.",
     "Sentimiento: NEGATIVO. El cliente critica la talla incorrecta y el retraso del envío."),
]

LRS = [2e-5, 2e-4, 2e-3, 2e-2]
PASOS_LR = 20
EPOCAS = 30
LR_03C = 2e-4


def cargar():
    torch.manual_seed(0)
    m = AutoModelForCausalLM.from_pretrained(MODELO, dtype=torch.float32).to(DEV)
    return m


def con_lora(m):
    for p in m.parameters():
        p.requires_grad_(False)
    return get_peft_model(m, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
                                        lora_dropout=0.0, task_type="CAUSAL_LM"))


def codificar(tok, ejemplos):
    out = []
    for entrada, resp in ejemplos:
        p = tok(PLANTILLA.format(entrada), add_special_tokens=False)["input_ids"]
        r = tok(resp, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        ids = torch.tensor([p + r], device=DEV)
        lab = torch.tensor([[-100] * len(p) + r], device=DEV)
        out.append((ids, lab))
    return out


def perdida(m, datos):
    """Media de la entropía cruzada enmascarada sobre los ejemplos."""
    tot = 0.0
    for ids, lab in datos:
        tot = tot + m(input_ids=ids, labels=lab).loss
    return tot / len(datos)


def entrenar(tok, lr, pasos, val=None):
    m = con_lora(cargar())
    tr = codificar(tok, TRAIN)
    va = codificar(tok, val) if val else None
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=lr)
    hist = []
    for paso in range(pasos + 1):
        m.train()
        l = perdida(m, tr)
        fila = {"paso": paso, "train": float(l)}
        if va is not None:
            m.eval()
            with torch.no_grad():
                fila["val"] = float(perdida(m, va))
        hist.append(fila)
        if paso == pasos:
            break
        if not math.isfinite(float(l)):
            continue
        opt.zero_grad()
        l.backward()
        opt.step()
    return hist


def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODELO)

    # ---- 1. Una posición: tras «Sentimiento:» -------------------------------
    m = cargar().eval()
    entrada, resp = TRAIN[0]
    p_ids = tok(PLANTILLA.format(entrada), add_special_tokens=False)["input_ids"]
    r_ids = tok(resp, add_special_tokens=False)["input_ids"]
    ids = p_ids + r_ids
    toks = [tok.decode([i]) for i in r_ids]
    k = toks.index(" NEG")                      # posición del token objetivo en la respuesta
    pos = len(p_ids) + k                        # índice en la secuencia completa
    with torch.no_grad():
        logits = m(torch.tensor([ids], device=DEV)).logits[0, pos - 1].float().cpu()
    probs = logits.softmax(-1)
    objetivo = ids[pos]
    top = torch.topk(probs, 6)
    cands = [int(i) for i in top.indices]
    if objetivo not in cands:
        cands = cands[:5] + [objetivo]
    posicion = {
        "contexto": tok.decode(ids[len(p_ids):pos]),
        "objetivo": tok.decode([objetivo]),
        "p_objetivo": round(float(probs[objetivo]), 4),
        "perdida": round(float(-probs[objetivo].log()), 4),
        "rango": int((probs > probs[objetivo]).sum()) + 1,
        "top": [{"tok": tok.decode([i]), "logit": round(float(logits[i]), 3),
                 "p": round(float(probs[i]), 4),
                 "grad": round(float(probs[i]) - (1.0 if i == objetivo else 0.0), 4)}
                for i in cands],
    }
    print("posición:", posicion)

    # pérdida SFT media de los 3 ejemplos con el modelo base
    tr = codificar(tok, TRAIN)
    with torch.no_grad():
        base_train = float(perdida(m, tr))
        base_val = float(perdida(m, codificar(tok, VAL)))
    del m

    # ---- 2. Learning rate -----------------------------------------------------
    lrs = []
    for lr in LRS:
        h = entrenar(tok, lr, PASOS_LR)
        print(f"lr={lr:g}:", [round(x["train"], 3) for x in h])
        lrs.append({"lr": lr, "hist": [{"paso": x["paso"], "train": round(x["train"], 4)
                                        if math.isfinite(x["train"]) else None} for x in h]})

    # ---- 3. Épocas --------------------------------------------------------------
    h = entrenar(tok, LR_03C, EPOCAS, val=VAL)
    print("épocas train:", [round(x["train"], 3) for x in h])
    print("épocas val:  ", [round(x["val"], 3) for x in h])
    epocas = [{"epoca": x["paso"], "train": round(x["train"], 4), "val": round(x["val"], 4)} for x in h]

    datos = {
        "modelo": MODELO, "plantilla": PLANTILLA, "train": TRAIN, "val": VAL,
        "posicion": posicion, "base_train": round(base_train, 4), "base_val": round(base_val, 4),
        "lrs": lrs, "lr_03c": LR_03C, "epocas": epocas,
    }
    SALIDA.write_text(json.dumps(datos, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Escrito {SALIDA.relative_to(SALIDA.parent.parent)}")


if __name__ == "__main__":
    main()
