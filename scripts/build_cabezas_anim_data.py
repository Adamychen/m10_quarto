"""
Datos reales de la animación de cabezas y objetivos (animaciones/cabezas.py,
para bloque3/03c-previo-cabezas.qmd).

Con Qwen/Qwen3-0.6B (el modelo del ejemplo práctico de 03c) y el formato
«### Instrucción / ### Entrada / ### Respuesta» de ese mismo ejemplo:

1. Arquitectura: d, capas, vocabulario y si la LM head comparte pesos con los
   embeddings (weight tying).
2. LM head: top-5 del siguiente token al final del prompt.
3. SFT: tokens del ejemplo, máscara (prompt = -100) y pérdida por token de la
   respuesta; la pérdida SFT es la media de esas pérdidas.
4. Value y reward head: una capa lineal d -> 1 recién creada (semilla fija, sin
   entrenar) aplicada a los estados ocultos reales. Los números no significan
   nada todavía; lo que se enseña es la forma (uno por posición / uno por
   secuencia) y el tamaño de la cabeza.
5. DPO: par preferida (NEGATIVO) / rechazada (POSITIVO). Log-probabilidades de
   cada respuesta con la política y la referencia; pérdida inicial (= ln 2,
   porque al empezar política = referencia) y unos pasos reales de DPO con
   LoRA (r = 8, q_proj y v_proj, como en 03c).

Uso (desde la raíz del proyecto):
    .venv/bin/python3 scripts/build_cabezas_anim_data.py
"""

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

SALIDA = Path(__file__).resolve().parent.parent / "animaciones" / "datos_cabezas.json"
MODELO = "Qwen/Qwen3-0.6B"
BETA = 0.1
PASOS_DPO = 8
LR = 5e-4

PROMPT = ("### Instrucción:\nClasifica el sentimiento de esta reseña.\n\n"
          "### Entrada:\nEl producto llegó roto y la atención fue pésima.\n\n"
          "### Respuesta:\n")
ELEGIDA = "Sentimiento: NEGATIVO."
RECHAZADA = "Sentimiento: POSITIVO."


def main() -> None:
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(MODELO)
    model = AutoModelForCausalLM.from_pretrained(MODELO, torch_dtype=torch.float32)
    model.eval()
    cfg = model.config
    tied = model.get_output_embeddings().weight.data_ptr() == model.get_input_embeddings().weight.data_ptr()
    arq = {
        "nombre": MODELO, "d": cfg.hidden_size, "capas": cfg.num_hidden_layers,
        "vocab": model.get_output_embeddings().weight.shape[0], "tied": bool(tied),
        "total": sum(p.numel() for p in model.parameters()),
    }
    arq["lm_head"] = arq["d"] * arq["vocab"]

    ids_p = tok(PROMPT, add_special_tokens=False)["input_ids"]

    def ids_de(resp):
        return ids_p + tok(resp, add_special_tokens=False)["input_ids"]

    # ---- LM head: siguiente token tras el prompt --------------------------------
    with torch.no_grad():
        out = model(torch.tensor([ids_p]), output_hidden_states=True)
    p = out.logits[0, -1].softmax(-1)
    top = torch.topk(p, 5)
    lm = {"top": [{"tok": tok.decode([int(i)]), "p": round(float(v), 4)}
                  for v, i in zip(top.values, top.indices)],
          "logits_forma": list(out.logits.shape)}

    # ---- SFT: máscara y pérdida por token --------------------------------------
    ids = ids_de(ELEGIDA)
    with torch.no_grad():
        out = model(torch.tensor([ids]), output_hidden_states=True)
    logp = out.logits[0].log_softmax(-1)
    toks = [tok.decode([i]) for i in ids]
    sft = []
    for t in range(len(ids)):
        es_resp = t >= len(ids_p)
        perdida = None
        if es_resp:                      # el token t lo predice la posición t-1
            perdida = round(float(-logp[t - 1, ids[t]]), 4)
        sft.append({"tok": toks[t], "mascara": int(es_resp), "etiqueta": ids[t] if es_resp else -100,
                    "perdida": perdida})
    resp = [x["perdida"] for x in sft if x["mascara"]]
    sft_media = round(sum(resp) / len(resp), 4)

    # ---- Value y reward head: d -> 1, recién creadas ----------------------------
    H = out.hidden_states[-1][0]          # T x d (tras la norma final)
    torch.manual_seed(0)
    value = torch.nn.Linear(arq["d"], 1)
    reward = torch.nn.Linear(arq["d"], 1)
    with torch.no_grad():
        v = value(H)[:, 0]
        r = reward(H[-1])[0]
    cabezas = {
        "params_cabeza": arq["d"] + 1,
        "valores": [round(float(x), 3) for x in v],
        "recompensa": round(float(r), 3),
        "T": len(ids),
    }

    # ---- DPO --------------------------------------------------------------------
    def logp_resp(m, resp_txt):
        ii = ids_de(resp_txt)
        o = m(torch.tensor([ii])).logits[0].log_softmax(-1)
        n = len(ids_p)
        return sum(o[t - 1, ii[t]] for t in range(n, len(ii)))

    with torch.no_grad():
        ref_e = float(logp_resp(model, ELEGIDA))
        ref_r = float(logp_resp(model, RECHAZADA))
    for prm in model.parameters():
        prm.requires_grad_(False)
    pol = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
                                           lora_dropout=0.0, task_type="CAUSAL_LM"))
    pol.train()
    opt = torch.optim.AdamW([q for q in pol.parameters() if q.requires_grad], lr=LR)
    historia = []
    for paso in range(PASOS_DPO + 1):
        le, lr_ = logp_resp(pol, ELEGIDA), logp_resp(pol, RECHAZADA)
        margen = BETA * ((le - ref_e) - (lr_ - ref_r))
        perdida = -F.logsigmoid(margen)
        historia.append({"paso": paso, "perdida": round(float(perdida), 4),
                         "log_e": round(float(le), 4), "log_r": round(float(lr_), 4),
                         "margen": round(float(margen), 4)})
        print(f"  DPO paso {paso}: pérdida {float(perdida):.4f}  "
              f"logπ(y+) {float(le):.3f}  logπ(y-) {float(lr_):.3f}")
        if paso == PASOS_DPO:
            break
        opt.zero_grad()
        perdida.backward()
        opt.step()
    entrenables = sum(q.numel() for q in pol.parameters() if q.requires_grad)

    dpo = {"beta": BETA, "lr": LR, "elegida": ELEGIDA, "rechazada": RECHAZADA,
           "ref_e": round(ref_e, 4), "ref_r": round(ref_r, 4), "ln2": round(math.log(2), 4),
           "historia": historia, "entrenables": entrenables}

    datos = {"arq": arq, "prompt": PROMPT, "lm": lm, "sft": sft, "sft_media": sft_media,
             "n_prompt": len(ids_p), "cabezas": cabezas, "dpo": dpo}
    SALIDA.write_text(json.dumps(datos, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Escrito {SALIDA.relative_to(SALIDA.parent.parent)}")
    print("arq:", arq)
    print("LM top-5:", lm["top"])
    print("tokens:", len(ids), "prompt:", len(ids_p))
    print("SFT respuesta:", [(x["tok"], x["perdida"]) for x in sft if x["mascara"]], "media", sft_media)
    print("ref logp:", ref_e, ref_r)


if __name__ == "__main__":
    main()
