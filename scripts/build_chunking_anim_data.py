"""
Datos reales para la animación de chunking (animaciones/chunking.py).

Trocea el contrato del banco de bloque1/01e-recuperacion.qmd con varias
configuraciones de RecursiveCharacterTextSplitter y mide, con el mismo modelo
de embeddings que 01e, la similitud de cada chunk con una pregunta. Guarda el
resultado en animaciones/datos_chunking.json, que la animación lee tal cual.

Uso (desde la raíz del proyecto):
    .venv/bin/python scripts/build_chunking_anim_data.py
"""

import json
import re
from pathlib import Path

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

RAIZ = Path(__file__).resolve().parent.parent
MODELO = "paraphrase-multilingual-MiniLM-L12-v2"
PREGUNTA = "¿Cobran un mínimo en las transferencias internacionales?"
EVIDENCIA = "mínimo de 5 euros"
CONFIGS = [(80, 0), (150, 20), (150, 60), (300, 50), (5000, 0)]


def main():
    src = (RAIZ / "bloque1/01e-recuperacion.qmd").read_text()
    contrato = re.search(r'contrato = """(.*?)"""', src, re.S).group(1)
    modelo = SentenceTransformer(MODELO)
    q = modelo.encode([PREGUNTA], normalize_embeddings=True)

    # Párrafos con su posición y su tamaño en tokens
    parrafos, pos = [], 0
    for p in contrato.split("\n\n"):
        ini = contrato.index(p, pos)
        parrafos.append({"titulo": p.split(".")[0], "ini": ini, "fin": ini + len(p),
                         "tokens": len(modelo.tokenizer(p, add_special_tokens=False)["input_ids"])})
        pos = ini + len(p)

    configs = []
    for tam, solape in CONFIGS:
        textos = RecursiveCharacterTextSplitter(chunk_size=tam, chunk_overlap=solape).split_text(contrato)
        emb = modelo.encode(textos, normalize_embeddings=True)
        sims = (q @ emb.T)[0]
        chunks, desde = [], 0
        for t, s in zip(textos, sims):
            ini = contrato.index(t, desde)
            chunks.append({"texto": t, "ini": ini, "fin": ini + len(t), "sim": round(float(s), 3),
                           "contiene": EVIDENCIA in t})
            desde = ini + 1
        top = int(np.argmax(sims))
        configs.append({"tam": tam, "solape": solape, "chunks": chunks, "top": top,
                        "acierto": chunks[top]["contiene"],
                        "car_al_llm": len(textos[top])})

    datos = {
        "modelo": MODELO, "pregunta": PREGUNTA, "evidencia": EVIDENCIA,
        "contrato": contrato, "parrafos": parrafos,
        "limite_tokens": modelo.max_seq_length,
        "tokens_contrato": len(modelo.tokenizer(contrato, add_special_tokens=False)["input_ids"]),
        "configs": configs,
    }
    out = RAIZ / "animaciones/datos_chunking.json"
    out.write_text(json.dumps(datos, ensure_ascii=False, indent=1))
    for c in configs:
        print(c["tam"], c["solape"], len(c["chunks"]), c["chunks"][c["top"]]["sim"], c["acierto"])
    print("tokens contrato:", datos["tokens_contrato"], "límite:", datos["limite_tokens"])


if __name__ == "__main__":
    main()
