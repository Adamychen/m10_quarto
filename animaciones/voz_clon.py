"""
Genera la locución de un pie con una voz clonada (Chatterbox multilingüe).

No se ejecuta con el .venv del proyecto, sino con un entorno aparte que tenga
chatterbox-tts (y setuptools<81). Lo llama comun.locucion() cuando están
definidas VOZ_CLON_PYTHON y VOZ_CLON_REF:

    echo "Texto a leer." | $VOZ_CLON_PYTHON -I animaciones/voz_clon.py ref.wav salida.wav

El texto se parte en frases y cada una se genera por separado: con párrafos
largos el modelo tiende a comerse o repetir palabras. Entre frases deja una
pausa corta.
"""

import re
import sys

import torch
import torchaudio
from chatterbox.mtl_tts import ChatterboxMultilingualTTS

PAUSA = 0.28  # segundos entre frases


def frases(texto):
    partes = re.split(r"(?<=[.?!])\s+(?=[¿¡A-ZÁÉÍÓÚÑ0-9])", texto.strip())
    return [p for p in partes if p]


def main():
    ref, salida = sys.argv[1], sys.argv[2]
    texto = sys.stdin.read()
    dispositivo = "mps" if torch.backends.mps.is_available() else "cpu"
    modelo = ChatterboxMultilingualTTS.from_pretrained(device=dispositivo)
    silencio = torch.zeros(1, int(PAUSA * modelo.sr))
    trozos = []
    for f in frases(texto):
        wav = modelo.generate(f, language_id="es", audio_prompt_path=ref)
        trozos += [wav.cpu(), silencio]
    torchaudio.save(salida, torch.cat(trozos[:-1], dim=1), modelo.sr)


if __name__ == "__main__":
    main()
