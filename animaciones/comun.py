"""
Estilo compartido por todas las animaciones del módulo.

Todas las escenas van sobre el mismo papel, con la misma paleta, las mismas
fuentes (Charter en títulos, Avenir Next en el resto), el mismo título arriba y
el mismo pie narrado abajo. Abren con `portada()` y cierran con `cierre()`.

Paleta (la del sitio, ver AGENTS.md):
    FOCO   naranja  -> la palabra que pregunta («era»)
    PROC   azul     -> pesos de atención, arcos, matrices de pesos
    OK     verde    -> resultado / conclusión
    RIESGO rojo     -> posiciones bloqueadas por la máscara
"""

from manim import *

import asyncio
import hashlib
import os
import re
import subprocess
from pathlib import Path


FONDO = "#f4eee2"    # papel (color medio de la textura, para rellenos que tapan)
TINTA = "#2b2620"    # tinta marrón muy oscura, no negro puro
SUAVE = "#958b7d"    # texto secundario y palabras sin peso
FOCO = "#e65100"     # palabra que pregunta
PROC = "#306998"     # atención / proceso
CLARO = "#4B8BBE"    # entradas
OK = "#2e7d32"       # resultado
RIESGO = "#c62828"   # bloqueado / máscara

T_TITULO = 32
T_PIE = 24
T_TEXTO = 26

# Serif para títulos y frases clave; sans para pies, etiquetas y notas.
F_TITULO = "Charter"
F_TEXTO = "Avenir Next"

SERIE = "MÓDULO 10 · IA GENERATIVA PARA DATA SCIENCE"
CREDITOS = ("Máster Data Science & Big Data · Universidad de Sevilla\n"
            "Adam Leiyi Chen Abolacio · Fernando Sancho Caparrini")

config.background_color = FONDO
# Sin caché de Manim: con segmentos cacheados, el vídeo combinado pierde el audio.
config.disable_caching = True

RAIZ = Path(__file__).resolve().parent.parent
DIR_ESTILO = RAIZ / "media" / "estilo"


# ---- Papel ---------------------------------------------------------------
# Textura generada por código (grano, manchas suaves, fibras horizontales y
# viñeteado) y cacheada en media/estilo/. Es fija, así que apenas engorda el mp4.
def _papel(w=1920, h=1080, semilla=10):
    ruta = DIR_ESTILO / f"papel_{w}x{h}_{semilla}.png"
    if ruta.exists():
        return ruta
    import numpy as np
    from PIL import Image, ImageFilter
    DIR_ESTILO.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(semilla)

    def nube(escala, sigma):
        n = Image.fromarray((rng.random((h // escala, w // escala)) * 255).astype(np.uint8))
        n = n.resize((w, h), Image.BICUBIC).filter(ImageFilter.GaussianBlur(sigma))
        return np.asarray(n, float) / 255 - 0.5

    grano = rng.normal(0, 1, (h, w))
    manchas = nube(40, 30) * 14 + nube(8, 4) * 5.6
    fib = Image.fromarray((rng.random((h // 2, w // 24)) * 255).astype(np.uint8))
    fib = (np.asarray(fib.resize((w, h), Image.BICUBIC), float) / 255 - 0.5) * 4.5
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot((xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2))
    vineta = -np.clip(r - 0.55, 0, None) ** 2 * 28
    d = grano * 0.6 + manchas + fib + vineta
    base = np.array([0xf4, 0xee, 0xe2], float)
    img = np.clip(base + d[..., None] * np.array([1, 1, 1.15]), 0, 255)
    Image.fromarray(img.astype(np.uint8)).save(ruta)
    return ruta


def _logo():
    """Logo US/CFP sin el fondo blanco, para que asiente sobre el papel."""
    ruta = DIR_ESTILO / "logo_cfp.png"
    if ruta.exists():
        return ruta
    import numpy as np
    from PIL import Image
    DIR_ESTILO.mkdir(parents=True, exist_ok=True)
    im = np.asarray(Image.open(RAIZ / "images" / "logo_cfp.png").convert("RGBA")).copy()
    im[..., 3] = np.clip((255 - im[..., :3].min(axis=2).astype(int)) * 4, 0, 255)
    Image.fromarray(im).save(ruta)
    return ruta

# ---- Narración ---------------------------------------------------------------
# Cada pie se lee con edge-tts (voz neuronal de Azure, requiere conexión). Los
# mp3 se cachean por hash del texto en media/voz/, así que re-renderizar no
# vuelve a pedirlos. Sin edge-tts o sin red, cae a `say` de macOS; si tampoco,
# el vídeo sale mudo con los tiempos de siempre. VOZ=0 desactiva la narración.
VOZ = "es-ES-AlvaroNeural"
VELOCIDAD = "+5%"
PAUSA_VOZ = 0.6  # silencio tras cada frase antes de seguir
PAUSA_DECIR = 0.2  # con decir(), la transición siguiente ya hace de pausa
DIR_VOZ = Path(__file__).resolve().parent.parent / "media" / "voz"

_HABLADO = [
    ("→", " pasa a "), ("·", " por "), ("√", "raíz de "), ("×", " por "),
    ("≈", " aproximadamente "), ("W_Q", "W Q"), ("W_K", "W K"), ("W_V", "W V"),
    ("d_k", "d k"), ("«", ""), ("»", ""), ("[", ""), ("]", ""),
    (" = ", ", igual a "), ("\n", " "),
]


def hablado(t):
    """Texto del pie -> texto para leer en voz alta."""
    for a, b in _HABLADO:
        t = t.replace(a, b)
    return re.sub(r"\s+", " ", t).strip()


# Voz clonada (opcional). Con VOZ_CLON_PYTHON (un Python con chatterbox-tts) y
# VOZ_CLON_REF (10-20 s de la voz a imitar, en WAV), cada pie se genera con
# animaciones/voz_clon.py en ese entorno, aparte del .venv del proyecto. Se
# cachea en media/voz/ con la referencia en la clave. Si falla, edge-tts.
def _clon():
    py, ref = os.environ.get("VOZ_CLON_PYTHON"), os.environ.get("VOZ_CLON_REF")
    if not py or not ref:
        return None
    return py, ref


def _locucion_clon(t, py, ref):
    huella = hashlib.sha1(Path(ref).read_bytes()).hexdigest()[:8]
    clave = hashlib.sha1(f"clon|{huella}|{t}".encode()).hexdigest()[:16]
    ruta = DIR_VOZ / f"clon_{clave}.mp3"
    if ruta.exists():
        return ruta
    DIR_VOZ.mkdir(parents=True, exist_ok=True)
    wav = ruta.with_suffix(".wav")
    script = Path(__file__).resolve().parent / "voz_clon.py"
    try:
        subprocess.run([py, "-I", str(script), ref, str(wav)], input=t, text=True,
                       check=True, stdout=subprocess.DEVNULL)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav),
                        "-qscale:a", "2", str(ruta)], check=True)
    except Exception as exc:
        print(f"[voz] {exc}")
        ruta.unlink(missing_ok=True)
        return None
    finally:
        wav.unlink(missing_ok=True)
    return ruta


def _duracion(ruta):
    out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(ruta)], text=True)
    return float(out.strip())


def locucion(t):
    """Devuelve (ruta_mp3, duración) del texto leído, o (None, 0) si no hay voz."""
    if os.environ.get("VOZ", "1") == "0":
        return None, 0.0
    t = hablado(t)
    clon = _clon()
    if clon is not None:
        ruta = _locucion_clon(t, *clon)
        if ruta is not None:
            return ruta, _duracion(ruta)
        print("[voz] la voz clonada falló; uso edge-tts")
    clave = hashlib.sha1(f"{VOZ}|{VELOCIDAD}|{t}".encode()).hexdigest()[:16]
    ruta = DIR_VOZ / f"{clave}.mp3"
    if not ruta.exists():
        DIR_VOZ.mkdir(parents=True, exist_ok=True)
        try:
            import edge_tts
            asyncio.run(edge_tts.Communicate(t, voice=VOZ, rate=VELOCIDAD).save(str(ruta)))
        except Exception as exc:  # sin red o sin edge-tts
            print(f"[voz] edge-tts falló ({exc}); uso say")
            ruta.unlink(missing_ok=True)
            try:
                aiff = ruta.with_suffix(".aiff")
                subprocess.run(["say", "-v", "Jorge", "-r", "185", "-o", str(aiff), t], check=True)
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(aiff),
                                "-qscale:a", "2", str(ruta)], check=True)
                aiff.unlink(missing_ok=True)
            except Exception:
                return None, 0.0
    return ruta, _duracion(ruta)


def texto(t, size=T_TEXTO, color=TINTA, **kw):
    kw.setdefault("font", F_TEXTO)
    return Text(t, font_size=size, color=color, **kw)


def rotulo(t, size=T_TITULO, color=TINTA, **kw):
    """Texto en la serif de títulos."""
    return texto(t, size=size, color=color, font=F_TITULO, **kw)


class EscenaExplicada(Scene):
    """Escena sobre papel, con un título fijo arriba y un pie que se va sustituyendo.

    Empieza con `self.portada(...)` y acaba con `self.cierre(...)` para que todos
    los vídeos abran y cierren igual.
    """

    def setup(self):
        self.titulo_actual = None
        self.pie_actual = None
        self.fin_voz = 0.0
        fondo = ImageMobject(str(_papel())).scale_to_fit_height(config.frame_height)
        fondo.set_z_index(-100)
        self.add(fondo)

    def portada(self, titulo, pregunta=None, serie=None, espera=1.6, voz=None):
        """Tarjeta de inicio: módulo, título, raya naranja, pregunta y lugar en el curso.

        Con `voz`, la locución empieza con la tarjeta y esta se queda hasta que acaba.
        """
        if voz:
            mp3, dur = locucion(voz)
            if mp3 is not None:
                self.add_sound(str(mp3))
                espera = max(espera, dur - 2.6)  # el fundido de salida pisa la cola
        cab = texto(SERIE, size=19, color=SUAVE)
        tit = rotulo(titulo, size=60)
        raya = Line(LEFT * 0.9, RIGHT * 0.9, color=FOCO, stroke_width=4)
        partes = [cab, tit, raya]
        if pregunta:
            partes.append(rotulo(pregunta, size=30, color=SUAVE, slant=ITALIC))
        g = VGroup(*partes).arrange(DOWN, buff=0.35)
        lugar = texto(serie, size=20, color=SUAVE).to_edge(DOWN, buff=0.5) if serie else VGroup()
        self.play(FadeIn(cab, shift=DOWN * 0.1), run_time=0.5)
        self.play(Write(tit), run_time=1.0)
        self.play(GrowFromCenter(raya), *[FadeIn(p, shift=UP * 0.1) for p in partes[3:]],
                  FadeIn(lugar), run_time=0.7)
        self.wait(espera)
        self.play(FadeOut(g), FadeOut(lugar), run_time=0.6)

    def cierre(self, idea, sigue=None, espera=2.5, voz=None):
        """Tarjeta final: la idea que debe quedar, a dónde seguir y créditos.

        Limpia lo que quede en pantalla (salvo el papel) antes de mostrarse.
        """
        self.esperar_voz()
        resto = [m for m in self.mobjects if not isinstance(m, ImageMobject)]
        if resto:
            self.play(*[FadeOut(m) for m in resto], run_time=0.6)
        self.titulo_actual = self.pie_actual = None
        frase = rotulo(idea, size=34, line_spacing=1.1)
        if frase.width > config.frame_width - 2:
            frase.scale_to_fit_width(config.frame_width - 2)
        raya = Line(LEFT * 0.9, RIGHT * 0.9, color=FOCO, stroke_width=4)
        partes = [frase, raya]
        if sigue:
            partes.append(texto(f"Siguiente: {sigue}", size=22, color=SUAVE))
        g = VGroup(*partes).arrange(DOWN, buff=0.35).shift(UP * 0.6)
        logo = ImageMobject(str(_logo())).scale_to_fit_height(0.7)
        cred = texto(CREDITOS, size=17, color=SUAVE, line_spacing=0.9)
        firma = Group(logo, cred).arrange(DOWN, buff=0.25).to_edge(DOWN, buff=0.45)
        mp3, dur = locucion(voz if voz is not None else idea)
        if mp3 is not None:
            self.add_sound(str(mp3))
        self.play(FadeIn(frase, shift=UP * 0.1), run_time=0.7)
        self.play(GrowFromCenter(raya), *[FadeIn(p) for p in partes[2:]], run_time=0.6)
        self.play(FadeIn(firma), run_time=0.6)
        self.wait(max(espera, dur + PAUSA_VOZ - 1.9))

    def titulo(self, t):
        self.esperar_voz()
        nuevo = rotulo(t).to_edge(UP, buff=0.4)
        if self.titulo_actual is None:
            self.play(FadeIn(nuevo, shift=DOWN * 0.2), run_time=0.6)
        else:
            self.play(FadeOut(self.titulo_actual), FadeIn(nuevo), run_time=0.6)
        self.titulo_actual = nuevo

    def pie(self, t, espera=None, voz=None):
        """Pie de dos líneas como máximo, leído en voz alta.

        La escena espera a que acabe la locución (más una pausa corta). Sin
        voz, la espera crece con la longitud. `voz` sustituye al texto leído
        cuando lo escrito no se pronuncia bien (fórmulas, símbolos).
        """
        self.esperar_voz()
        nuevo = texto(t, size=T_PIE, line_spacing=0.9).to_edge(DOWN, buff=0.35)
        mp3, dur = locucion(voz if voz is not None else t)
        if mp3 is not None:
            self.add_sound(str(mp3))
        if self.pie_actual is None:
            self.play(FadeIn(nuevo), run_time=0.5)
        else:
            self.play(FadeOut(self.pie_actual), FadeIn(nuevo), run_time=0.5)
        self.pie_actual = nuevo
        minimo = espera if espera is not None else 1.0 + 0.035 * len(t)
        self.wait(max(minimo, dur + PAUSA_VOZ - 0.5) if mp3 is not None else minimo)

    def decir(self, t, voz=None):
        """Muestra el pie y empieza a leerlo; lo que se anime después corre mientras habla.

        Si aún suena la frase anterior, espera a que acabe para no solaparlas.
        Cierra el tramo con `esperar_voz()` (o con el siguiente `decir`).
        """
        self.esperar_voz()
        nuevo = texto(t, size=T_PIE, line_spacing=0.9).to_edge(DOWN, buff=0.35)
        mp3, dur = locucion(voz if voz is not None else t)
        inicio = self.renderer.time
        if mp3 is not None:
            self.add_sound(str(mp3))
        if self.pie_actual is None:
            self.play(FadeIn(nuevo), run_time=0.5)
        else:
            self.play(FadeOut(self.pie_actual), FadeIn(nuevo), run_time=0.5)
        self.pie_actual = nuevo
        minimo = 1.5 + 0.035 * len(t)
        self.fin_voz = inicio + (dur + PAUSA_DECIR if mp3 is not None else minimo)

    def esperar_voz(self):
        """Espera lo que falte de la locución empezada con `decir`."""
        resto = self.fin_voz - self.renderer.time
        if resto > 0.05:
            self.wait(resto)

    def narrar(self, t, voz=None):
        """Pie leído entero, sin animaciones debajo."""
        self.decir(t, voz)
        self.esperar_voz()

    def quitar_pie(self):
        self.esperar_voz()
        if self.pie_actual is not None:
            self.play(FadeOut(self.pie_actual), run_time=0.4)
            self.pie_actual = None

    def limpiar(self, *objetos):
        self.esperar_voz()
        self.play(*[FadeOut(o) for o in objetos], run_time=0.5)
