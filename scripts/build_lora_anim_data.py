"""
Datos reales de la animación de LoRA (animaciones/lora.py, para 03c).

1. Qwen3-0.6B (el modelo del ejemplo práctico de 03c), instanciado en el
   dispositivo «meta» desde su config.json, sin descargar pesos: total de
   parámetros, capas y forma de q_proj / v_proj.
2. Parámetros entrenables según `peft` con la configuración del ejemplo del
   capítulo (r=8, alpha=16, q_proj y v_proj), y lo que daría r=8 en una sola
   q_proj.
3. Comprobación de que `peft` inicializa B a cero (en una capa pequeña real):
   al empezar, el modelo adaptado es idéntico al original.
4. La memoria de un 7B (@tbl-qlora-vram) a partir de la regla del capítulo.

Uso (desde la raíz del proyecto):
    .venv/bin/python3 scripts/build_lora_anim_data.py
"""

import json
import sys
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_lora_data import build_model, shapes  # noqa: E402

SALIDA = Path(__file__).resolve().parent.parent / "animaciones" / "datos_lora.json"
MODELO = "Qwen/Qwen3-0.6B"
R, ALPHA, OBJETIVOS = 8, 16, ["q_proj", "v_proj"]


def qwen():
    cfg, model = build_model(MODELO)
    total = sum(p.numel() for p in model.parameters())
    dims = shapes(model)
    _, fresco = build_model(MODELO)
    pm = get_peft_model(fresco, LoraConfig(r=R, lora_alpha=ALPHA, target_modules=OBJETIVOS))
    entrenables = sum(p.numel() for p in pm.parameters() if p.requires_grad)
    q_in, q_out = dims["q_proj"]
    return {
        "nombre": MODELO, "total": total, "capas": cfg.num_hidden_layers,
        "q_proj": dims["q_proj"], "v_proj": dims["v_proj"],
        "r": R, "alpha": ALPHA, "objetivos": OBJETIVOS,
        "q_completo": q_in * q_out, "q_lora": R * (q_in + q_out),
        "entrenables": entrenables,
    }


def b_empieza_en_cero():
    torch.manual_seed(0)
    red = torch.nn.Sequential()
    red.add_module("q_proj", torch.nn.Linear(16, 16))
    x = torch.randn(4, 16)
    antes = red(x)
    pm = get_peft_model(red, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj"]))
    capa = pm.base_model.model.q_proj
    b_cero = bool((capa.lora_B["default"].weight == 0).all())
    a_no_cero = bool((capa.lora_A["default"].weight != 0).any())
    igual = bool(torch.allclose(antes, pm(x)))
    return {"b_cero": b_cero, "a_no_cero": a_no_cero, "salida_igual": igual}


def memoria_7b(n=7e9):
    """@tbl-qlora-vram: 2 bytes por número en 16 bits, 0,5 bytes en 4 bits.

    Los totales de LoRA y QLoRA son los del capítulo (~16 y ~6 GB): suman a
    los pesos y al adaptador las activaciones y buffers, que son estimación.
    """
    gb = n * 2 / 1e9
    return {"pesos": gb, "gradientes": gb, "adam": 2 * gb, "completo": 4 * gb,
            "pesos_4bit": n * 0.5 / 1e9 + 0.5, "lora": 16.0, "qlora": 6.0}


def main():
    datos = {"qwen": qwen(), "init": b_empieza_en_cero(), "mem7b": memoria_7b(),
             "gpus": [["T4", 16], ["RTX 4090", 24]]}
    SALIDA.write_text(json.dumps(datos, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(datos, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
