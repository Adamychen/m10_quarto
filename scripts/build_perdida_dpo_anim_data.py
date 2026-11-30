"""
Datos reales del vídeo 3 de la serie de funciones de pérdida
(animaciones/perdida_dpo.py, para bloque3/03c-previo-cabezas.qmd):
Bradley-Terry, DPO y el hiperparámetro β.

1. Bradley-Terry: −log σ(Δr) en unos cuantos puntos (cálculo exacto).
2. DPO con Qwen/Qwen3-0.6B, el prompt de 03c y el par «NEGATIVO» (preferida) /
   «POSITIVO» (rechazada). Tres entrenamientos idénticos (LoRA r = 8 en q_proj y
   v_proj, AdamW, lr = 1e-4) que solo cambian β. En cada paso:
     - pérdida DPO,
     - margen m = Δ+ − Δ−, con Δ = log π(y) − log π_ref(y),
     - deriva: cuánto ha bajado, de media, la log-probabilidad de las respuestas
       correctas de cuatro reseñas que DPO no ve (lo que el modelo «olvida»
       fuera del par).

Uso (desde la raíz del proyecto):
    .venv/bin/python3 scripts/build_perdida_dpo_anim_data.py
"""

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

SALIDA = Path(__file__).resolve().parent.parent / "animaciones" / "datos_perdida_dpo.json"
MODELO = "Qwen/Qwen3-0.6B"
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
PLANTILLA = ("### Instrucción:\nClasifica el sentimiento de esta reseña.\n\n"
             "### Entrada:\n{}\n\n### Respuesta:\n")
ENTRADA = "El producto llegó roto y la atención fue pésima."
ELEGIDA = "Sentimiento: NEGATIVO."
RECHAZADA = "Sentimiento: POSITIVO."
CONTROL = [   # las reseñas de validación del vídeo 1, con su respuesta correcta corta
    ("La batería dura muy poco y el soporte no contesta.", "Sentimiento: NEGATIVO."),
    ("Me encanta, funciona mejor de lo que esperaba.", "Sentimiento: POSITIVO."),
    ("He recibido la factura por correo electrónico.", "Sentimiento: NEUTRAL."),
    ("La talla no corresponde y tardaron un mes en enviarlo.", "Sentimiento: NEGATIVO."),
]
BETAS = [0.02, 0.1, 0.5]
LR = 1e-4
PASOS = 15


def logp(m, tok, entrada, resp):
    p = tok(PLANTILLA.format(entrada), add_special_tokens=False)["input_ids"]
    r = tok(resp, add_special_tokens=False)["input_ids"]
    ids = torch.tensor([p + r], device=DEV)
    o = m(ids).logits[0].log_softmax(-1)
    return sum(o[t - 1, ids[0, t]] for t in range(len(p), len(p) + len(r)))


def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODELO)
    bt = [{"dr": d, "p": round(1 / (1 + math.exp(-d)), 4), "perdida": round(math.log(1 + math.exp(-d)), 4)}
          for d in (-3, -2, -1, 0, 1, 2, 3)]

    corridas = []
    for beta in BETAS:
        torch.manual_seed(0)
        base = AutoModelForCausalLM.from_pretrained(MODELO, dtype=torch.float32).to(DEV).eval()
        with torch.no_grad():
            ref_e = float(logp(base, tok, ENTRADA, ELEGIDA))
            ref_r = float(logp(base, tok, ENTRADA, RECHAZADA))
            ref_c = [float(logp(base, tok, e, r)) for e, r in CONTROL]
        for p in base.parameters():
            p.requires_grad_(False)
        pol = get_peft_model(base, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
                                              lora_dropout=0.0, task_type="CAUSAL_LM"))
        opt = torch.optim.AdamW([p for p in pol.parameters() if p.requires_grad], lr=LR)
        hist = []
        for paso in range(PASOS + 1):
            pol.train()
            le = logp(pol, tok, ENTRADA, ELEGIDA)
            lr_ = logp(pol, tok, ENTRADA, RECHAZADA)
            m = (le - ref_e) - (lr_ - ref_r)
            loss = -F.logsigmoid(beta * m)
            pol.eval()
            with torch.no_grad():
                deriva = sum(rc - float(logp(pol, tok, e, r)) for (e, r), rc in zip(CONTROL, ref_c)) / len(CONTROL)
            hist.append({"paso": paso, "perdida": round(float(loss), 4), "margen": round(float(m), 4),
                         "d_e": round(float(le) - ref_e, 4), "d_r": round(float(lr_) - ref_r, 4),
                         "deriva": round(deriva, 4)})
            if paso == PASOS:
                break
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(f"β={beta}: " + "  ".join(f"[{h['paso']}] L={h['perdida']:.3f} m={h['margen']:.1f} "
                                        f"der={h['deriva']:.2f}" for h in hist[::3]))
        corridas.append({"beta": beta, "ref_e": round(ref_e, 4), "ref_r": round(ref_r, 4), "hist": hist})
        del pol, base

    datos = {"modelo": MODELO, "entrada": ENTRADA, "elegida": ELEGIDA, "rechazada": RECHAZADA,
             "lr": LR, "bt": bt, "corridas": corridas, "control": CONTROL}
    SALIDA.write_text(json.dumps(datos, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Escrito {SALIDA.relative_to(SALIDA.parent.parent)}")


if __name__ == "__main__":
    main()
