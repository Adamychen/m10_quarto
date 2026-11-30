"""
Animación de LoRA, para bloque3/03c-fine-tuning.qmd (@sec-lora).

Idea intuitiva: LoRA no toca W. La congela y aprende un cambio de rango bajo,
ΔW = B·A, con muy pocos números. Por eso entrena una fracción mínima del
modelo, empieza siendo idéntico al original (B = 0) y al acabar se puede
fusionar con W sin coste en inferencia. QLoRA añade una idea: W, que no se
entrena, puede ir a 4 bits.

Cinco partes:
  1. El problema: la memoria del fine-tuning completo de un 7B no cabe.
  2. Bajo rango: ΔW = B·A en una cuadrícula; luego las cifras de Qwen3-0.6B.
  3. Forward: x pasa por W y por A → B, se escala por α/r y se suma.
  4. Fusión: W' = W + (α/r)·B·A, o un modelo base con varios adaptadores.
  5. QLoRA: W a 4 bits; barras de memoria 56 / 16 / 6 GB.

Qué es real y qué es ilustración:
  - Reales (scripts/build_lora_anim_data.py → datos_lora.json): formas y
    total de Qwen3-0.6B, entrenables según peft con r=8 en q_proj y v_proj,
    y la comprobación de que peft inicializa B a cero.
  - Del capítulo (@tbl-qlora-vram): las memorias de un 7B, que son estimación.
  - Ilustración: los valores de W, A y B en las cuadrículas (aleatorios con
    semilla). El producto B·A que se dibuja sí se calcula.

Render (desde la raíz del proyecto):
    .venv/bin/manim -qm animaciones/lora.py LoRA
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ejemplo import EscenaConProgreso  # noqa: E402
from comun import *  # noqa: E402,F401,F403


D = json.loads((Path(__file__).resolve().parent / "datos_lora.json").read_text(encoding="utf-8"))
Q, M = D["qwen"], D["mem7b"]
AMARILLO = "#FFD43B"
GRIS = "#c5ccd3"
MONO = "Menlo"

N = 12          # lado de la cuadrícula ilustrativa
CEL = 0.24      # lado de cada celda
RNG = np.random.default_rng(7)
W_VAL = RNG.normal(size=(N, N))
B_VAL = RNG.normal(size=(N, 2))
A_VAL = RNG.normal(size=(2, N))


def miles(n):
    return f"{int(round(n)):,}".replace(",", ".")


def es(v, dec):
    return f"{v:.{dec}f}".replace(".", ",")


def tono(v, color, escala=2.0):
    """Valor -> color: cerca de 0 casi papel, |v| grande el color pleno."""
    t = min(1.0, abs(v) / escala)
    return interpolate_color(ManimColor(FONDO), ManimColor(color), 0.15 + 0.85 * t)


def cuadricula(valores, color, cel=CEL):
    filas, cols = valores.shape
    g = VGroup()
    for i in range(filas):
        for j in range(cols):
            s = Square(cel, stroke_width=0.6, stroke_color=FONDO,
                       fill_color=tono(valores[i, j], color), fill_opacity=1)
            s.move_to([j * cel, -i * cel, 0])
            g.add(s)
    g.filas, g.cols = filas, cols
    return g.move_to(ORIGIN)


def recolorear(g, valores, color):
    return [g[i * g.cols + j].animate.set_fill(tono(valores[i, j], color))
            for i in range(g.filas) for j in range(g.cols)]


def candado(color=PROC, s=1.0):
    cuerpo = RoundedRectangle(corner_radius=0.04, width=0.32, height=0.24,
                              color=color, fill_color=color, fill_opacity=1, stroke_width=0)
    arco = Arc(radius=0.1, start_angle=0, angle=PI, color=color, stroke_width=4)
    arco.next_to(cuerpo, UP, buff=-0.02)
    return VGroup(cuerpo, arco).scale(s)


def caja(ancho, alto, color, etiqueta, size=26, texto_color=WHITE):
    r = RoundedRectangle(corner_radius=0.1, width=ancho, height=alto, color=color,
                         fill_color=color, fill_opacity=1, stroke_width=0)
    return VGroup(r, rotulo(etiqueta, size=size, color=texto_color).move_to(r))


def trapecio(ancho, alto_izq, alto_der, color):
    p = Polygon([-ancho / 2, alto_izq / 2, 0], [ancho / 2, alto_der / 2, 0],
                [ancho / 2, -alto_der / 2, 0], [-ancho / 2, -alto_izq / 2, 0],
                color=color, fill_color=color, fill_opacity=1, stroke_width=0)
    return p


def columna(k, color, cel=0.22):
    return VGroup(*[Square(cel, stroke_width=0.6, stroke_color=FONDO, fill_color=color,
                           fill_opacity=1) for _ in range(k)]).arrange(DOWN, buff=0)


class LoRA(EscenaConProgreso):
    PASOS = [r"\text{Problema}", r"\text{Bajo rango}", r"\text{Forward}",
             r"\text{Fusión}", r"\text{QLoRA}"]

    def construct(self):
        self.portada("LoRA",
                     "¿Cómo se adapta un modelo sin reentrenarlo entero?",
                     "Bloque 3 · Fine-tuning eficiente",
                     voz="¿Cómo se adapta un modelo de miles de millones de parámetros sin "
                         "reentrenarlo entero? Veremos LoRA, la técnica más usada, y su "
                         "variante QLoRA.")
        self.contenido()
        self.cierre("LoRA congela W y aprende un cambio de rango bajo: B·A.\n"
                    "Entrena menos del 1 % y se fusiona sin coste en inferencia.\n"
                    "Con QLoRA, W viaja a 4 bits y cabe en una GPU modesta.",
                    sigue="el ejemplo práctico con Qwen3-0.6B",
                    voz="LoRA congela W y aprende un cambio de rango bajo, B por A. Entrena "
                        "menos del uno por ciento y se fusiona sin coste en inferencia. Con "
                        "QLoRA, W viaja a cuatro bits y cabe en una GPU modesta.")

    def contenido(self):
        self.barra = self.crear_progreso()
        self.play(FadeIn(self.barra))
        self.paso(0)
        self.problema()
        self.paso(1)
        self.bajo_rango()
        self.cifras_reales()
        self.paso(2)
        self.forward()
        self.paso(3)
        self.fusion()
        self.paso(4)
        self.qlora()

    # ---- Barras de memoria -----------------------------------------------------
    ESC = 0.16      # unidades por GB
    X0 = -4.9

    def segmento(self, gb, color, desde, y, alto=0.55, etq=None, etq_color=WHITE):
        r = Rectangle(width=max(gb * self.ESC, 0.02), height=alto, stroke_width=0,
                      fill_color=color, fill_opacity=1)
        r.move_to([self.X0 + (desde + gb / 2) * self.ESC, y, 0])
        if etq is None:
            return VGroup(r)
        return VGroup(r, texto(etq, size=18, color=etq_color).move_to(r))

    def linea_gpu(self, gb, nombre, y0=-2.3, y1=2.0, lado=UP):
        x = self.X0 + gb * self.ESC
        l = DashedLine([x, y0, 0], [x, y1, 0], color=RIESGO, stroke_width=2.5, dash_length=0.12)
        t = texto(f"{nombre} · {gb} GB", size=18, color=RIESGO).next_to(l, lado, buff=0.08)
        return VGroup(l, t)

    def barra_completo(self, y):
        p = self.segmento(M["pesos"], PROC, 0, y, etq="pesos 14 GB")
        g = self.segmento(M["gradientes"], CLARO, M["pesos"], y, etq="gradientes 14")
        a = self.segmento(M["adam"], AMARILLO, M["pesos"] + M["gradientes"], y,
                          etq="estados de Adam 28", etq_color=TINTA)
        return VGroup(p, g, a)

    # ---- 1. El problema ----------------------------------------------------------
    def problema(self):
        y = 0.3
        cab = rotulo("Fine-tuning completo de un modelo de 7B, en 16 bits", size=26)
        cab.move_to([0, 2.2, 0])
        p, g, a = self.barra_completo(y)
        total = texto(f"{M['completo']:.0f} GB", size=26, color=TINTA, weight=BOLD)
        total.next_to(a, RIGHT, buff=0.2)

        self.decir("Un modelo de siete mil millones de parámetros, en 16 bits,\n"
                   "ocupa 14 GB solo en pesos.",
                   voz="Un modelo de siete mil millones de parámetros, en dieciséis bits, "
                       "ocupa catorce gigas solo en pesos.")
        self.play(FadeIn(cab), GrowFromEdge(p, LEFT), run_time=1.0)
        self.esperar_voz()
        self.decir("Para entrenarlo entero hacen falta además los gradientes, otro tanto,\n"
                   "y los dos estados de Adam por cada peso: el doble.",
                   voz="Para entrenarlo entero hacen falta además los gradientes, otro tanto, "
                       "y los dos estados del optimizador Adam por cada peso: el doble.")
        self.play(GrowFromEdge(g, LEFT), run_time=0.9)
        self.play(GrowFromEdge(a, LEFT), run_time=0.9)
        self.play(FadeIn(total))
        self.esperar_voz()

        (n1, g1), (n2, g2) = D["gpus"]
        t4 = self.linea_gpu(g1, n1, y0=-0.5, y1=1.1)
        rtx = self.linea_gpu(g2, n2, y0=-0.5, y1=1.1, lado=DOWN)
        self.decir("Unos 56 GB. Una T4 de Colab tiene 16; una RTX 4090, 24.\n"
                   "No cabe, y con precisión mixta la cifra real es aún mayor.",
                   voz="Unos cincuenta y seis gigas. Una T4 de Colab tiene dieciséis; una "
                       "RTX 4090, veinticuatro. No cabe, y con precisión mixta la cifra real "
                       "es aún mayor.")
        self.play(Create(t4), Create(rtx), run_time=1.0)
        self.esperar_voz()
        self.narrar("La idea de LoRA: no entrenar W. Congelarla y aprender solo\n"
                    "un cambio pequeño al lado.",
                    voz="La idea de LoRA: no entrenar W. Congelarla y aprender solo un "
                        "cambio pequeño al lado.")
        self.limpiar(cab, p, g, a, total, t4, rtx)

    # ---- 2. Bajo rango -------------------------------------------------------------
    def bajo_rango(self):
        W = cuadricula(W_VAL, PROC).move_to([-4.3, 0.1, 0])
        lw = rotulo("W", size=34).next_to(W, UP, buff=0.2)
        cand = candado().next_to(lw, RIGHT, buff=0.2)
        dw = texto("d × d · congelada", size=20, color=SUAVE).next_to(W, DOWN, buff=0.2)
        ilus = texto("ilustración · d = 12", size=18, color=SUAVE, slant=ITALIC).move_to([5.6, 2.75, 0])

        self.decir("Esta es una matriz de pesos W de una capa: d filas por d columnas.\n"
                   "LoRA la congela: no recibe gradientes y no cambia.",
                   voz="Esta es una matriz de pesos W de una capa: d filas por d columnas. "
                       "LoRA la congela: no recibe gradientes y no cambia.")
        self.play(FadeIn(W, lag_ratio=0.004), FadeIn(lw), FadeIn(ilus), run_time=1.4)
        self.play(FadeIn(cand, scale=1.4), FadeIn(dw))
        self.esperar_voz()

        mas = rotulo("+", size=40).move_to([-1.9, 0.1, 0])
        DW_VAL = B_VAL[:, :1] @ A_VAL[:1, :]
        DW = cuadricula(RNG.normal(size=(N, N)), FOCO).move_to([0.5, 0.1, 0])
        ldw = rotulo("ΔW", size=34, color=FOCO).next_to(DW, UP, buff=0.2)
        cont = self.contador(f"d² = {N * N}", "números que entrenar")
        self.decir("Un fine-tuning completo aprendería un cambio ΔW del mismo tamaño:\n"
                   f"d al cuadrado números, aquí {N * N}.",
                   voz=f"Un fine-tuning completo aprendería un cambio, delta W, del mismo "
                       f"tamaño: d al cuadrado números, aquí {N * N}.")
        self.play(FadeIn(mas), FadeIn(DW, lag_ratio=0.004), FadeIn(ldw), run_time=1.2)
        self.play(FadeIn(cont))
        self.esperar_voz()

        # ΔW = B · A con r = 1
        B1 = cuadricula(B_VAL[:, :1], FOCO).next_to(DW, RIGHT, buff=0.9)
        A1 = cuadricula(A_VAL[:1, :], FOCO).next_to(DW, UP, buff=0.45)
        lb = rotulo("B", size=28, color=FOCO).next_to(B1, UP, buff=0.12)
        la = rotulo("A", size=28, color=FOCO).next_to(A1, LEFT, buff=0.15)
        self.decir("LoRA apuesta a que ese cambio es sencillo, de rango bajo. Lo escribe\n"
                   "como una columna B por una fila A: r = 1.",
                   voz="LoRA apuesta a que ese cambio es sencillo, de rango bajo. Lo escribe "
                       "como una columna B por una fila A. Es rango uno.")
        ldw2 = rotulo("ΔW = B·A", size=30, color=FOCO).next_to(DW, DOWN, buff=0.2)
        self.play(Transform(ldw, ldw2), *recolorear(DW, np.zeros((N, N)), FOCO), run_time=0.8)
        self.play(FadeIn(B1), FadeIn(lb), FadeIn(A1), FadeIn(la), run_time=0.8)
        self.esperar_voz()

        self.decir("Cada casilla es el producto de su número en B por su número en A.\n"
                   f"Con {2 * N} números se rellena la matriz entera.",
                   voz=f"Cada casilla es el producto de su número en B por su número en A. "
                       f"Con {2 * N} números se rellena la matriz entera.")
        anims = []
        for i in range(N):
            fila = [DW[i * N + j].animate.set_fill(tono(DW_VAL[i, j], FOCO)) for j in range(N)]
            anims.append(AnimationGroup(Indicate(B1[i], color=AMARILLO, scale_factor=1.15), *fila))
        self.play(LaggedStart(*anims, lag_ratio=0.35), run_time=3.0)
        self.play(Transform(cont, self.contador(f"2·d·r = {2 * N}", "con r = 1")))
        self.esperar_voz()

        # r = 2
        DW2_VAL = B_VAL @ A_VAL
        B2 = cuadricula(B_VAL, FOCO).move_to(B1, aligned_edge=LEFT)
        A2 = cuadricula(A_VAL, FOCO).move_to(A1, aligned_edge=DOWN)
        self.decir("Con r = 2 hay dos columnas y dos filas, y ΔW es la suma de dos capas así.\n"
                   "r es el rango: cuántas direcciones puede cambiar el adaptador.",
                   voz="Con r igual a dos hay dos columnas y dos filas, y delta W es la suma de "
                       "dos capas así. r es el rango: cuántas direcciones puede cambiar el "
                       "adaptador.")
        self.play(Transform(B1, B2), Transform(A1, A2), lb.animate.next_to(B2, UP, buff=0.12),
                  run_time=0.8)
        self.play(*recolorear(DW, DW2_VAL, FOCO), run_time=1.2)
        self.play(Transform(cont, self.contador(f"2·d·r = {4 * N}", "con r = 2")))
        self.esperar_voz()

        self.narrar(f"Con d = {N} el ahorro es pequeño. Pero d² crece mucho más deprisa\n"
                    "que 2·d·r: en un modelo real la diferencia es enorme.",
                    voz=f"Con d igual a {N} el ahorro es pequeño. Pero d al cuadrado crece "
                        "mucho más deprisa que dos por d por r: en un modelo real la "
                        "diferencia es enorme.")
        self.limpiar(W, lw, cand, dw, ilus, mas, DW, ldw, B1, A1, lb, la, cont)

    def contador(self, valor, nota):
        g = VGroup(texto(valor, size=26, color=TINTA, weight=BOLD),
                   texto(nota, size=18, color=SUAVE)).arrange(DOWN, buff=0.08)
        return g.move_to([4.9, -2.35, 0])

    def cifras_reales(self):
        q_in, q_out = Q["q_proj"]
        frac = Q["q_lora"] / Q["q_completo"]
        lado = 3.4
        grande = Square(lado, stroke_width=0, fill_color=PROC, fill_opacity=1)
        grande.move_to([-3.2, 0.1, 0])
        peque = Square(lado * np.sqrt(frac), stroke_width=0, fill_color=FOCO, fill_opacity=1)
        peque.move_to(grande.get_corner(UL), aligned_edge=UL)
        t_g = texto(f"completo\n{miles(Q['q_completo'])}", size=22, color=WHITE).move_to(grande)
        t_p = texto(f"LoRA r = {Q['r']}: {miles(Q['q_lora'])}", size=22, color=FOCO)
        t_p.next_to(grande, DOWN, buff=0.25)
        cab = rotulo(f"Qwen3-0.6B · una capa q_proj: {q_in} → {q_out}", size=26).move_to([0, 2.35, 0])
        real = texto("cifras reales", size=18, color=SUAVE, slant=ITALIC).move_to([5.6, 2.75, 0])

        self.decir(f"Un modelo real: Qwen3-0.6B, el del ejemplo del capítulo. Su capa q_proj\n"
                   f"va de {q_in} a {q_out}: {miles(Q['q_completo'])} pesos.",
                   voz=f"Un modelo real: Qwen3 de seiscientos millones, el del ejemplo del "
                       f"capítulo. Su capa q proj va de {q_in} a {q_out}: unos dos millones "
                       f"cien mil pesos.")
        self.play(FadeIn(cab), FadeIn(real), GrowFromCenter(grande), FadeIn(t_g))
        self.esperar_voz()
        self.decir(f"Con r = {Q['r']}, LoRA entrena {Q['r']} × ({q_in} + {q_out}) = "
                   f"{miles(Q['q_lora'])} números:\nel {es(100 * frac, 1)} % de esa capa.",
                   voz=f"Con r igual a {Q['r']}, LoRA entrena {Q['r']} por, {q_in} más {q_out}: "
                       f"{miles(Q['q_lora'])} números. El {es(100 * frac, 1)} por ciento de esa capa.")
        self.play(GrowFromEdge(peque, UL), FadeIn(t_p), run_time=1.0)
        self.esperar_voz()

        pct = 100 * Q["entrenables"] / Q["total"]
        filas = VGroup(
            texto(f"r = {Q['r']} en q_proj y v_proj, {Q['capas']} capas", size=22, color=SUAVE),
            texto(f"{miles(Q['entrenables'])} entrenables", size=30, color=FOCO, weight=BOLD),
            texto(f"de {miles(Q['total'])}", size=24, color=TINTA),
            texto(f"= {es(pct, 2)} % del modelo", size=30, color=OK, weight=BOLD),
            texto("(lo cuenta peft)", size=18, color=SUAVE, slant=ITALIC),
        ).arrange(DOWN, buff=0.22, aligned_edge=LEFT).move_to([3.1, 0.0, 0])
        self.decir(f"En el modelo entero, con la configuración del capítulo, peft cuenta\n"
                   f"{miles(Q['entrenables'])} parámetros entrenables: el {es(pct, 2)} %.",
                   voz=f"En el modelo entero, con la configuración del capítulo, peft cuenta "
                       f"un millón ciento cuarenta y siete mil parámetros entrenables: el "
                       f"{es(pct, 2)} por ciento.")
        self.play(LaggedStart(*[FadeIn(f, shift=LEFT * 0.1) for f in filas], lag_ratio=0.25),
                  run_time=1.8)
        self.esperar_voz()
        self.limpiar(grande, peque, t_g, t_p, cab, real, filas)

    # ---- 3. Forward ------------------------------------------------------------------
    def forward(self):
        y_w, y_l = 1.1, -1.0
        x_vec = columna(8, CLARO).move_to([-5.6, 0.05, 0])
        lx = rotulo("x", size=30).next_to(x_vec, UP, buff=0.15)
        Wc = caja(2.2, 1.6, PROC, "W", size=34).move_to([-2.4, y_w, 0])
        cand = candado(WHITE, 0.8).next_to(Wc[1], RIGHT, buff=0.15)
        A_t = trapecio(1.1, 1.3, 0.4, FOCO).move_to([-3.0, y_l, 0])
        B_t = trapecio(1.1, 0.4, 1.3, FOCO).move_to([-0.6, y_l, 0])
        la = rotulo("A", size=28, color=WHITE).move_to(A_t)
        lb = rotulo("B", size=28, color=WHITE).move_to(B_t)
        r_vec = columna(2, AMARILLO, cel=0.18).move_to([-1.8, y_l, 0])
        lr = texto("r números", size=18, color=SUAVE).next_to(r_vec, DOWN, buff=0.35)
        esc = rotulo("× α/r", size=26, color=FOCO).move_to([0.9, y_l, 0])
        suma = VGroup(Circle(0.32, color=OK, fill_color=OK, fill_opacity=1),
                      rotulo("+", size=34, color=WHITE)).move_to([2.6, 0.05, 0])
        h_vec = columna(8, OK).move_to([5.3, 0.05, 0])
        lh = rotulo("h", size=30).next_to(h_vec, UP, buff=0.15)
        t_wx = texto("Wx", size=22, color=PROC).move_to([0.9, y_w + 0.35, 0])
        t_bax = texto("(α/r)·BAx", size=22, color=FOCO).move_to([2.6, y_l - 0.65, 0])

        def flecha(a, b, color=SUAVE):
            return Arrow(a, b, buff=0.08, color=color, stroke_width=3,
                         max_tip_length_to_length_ratio=0.12)

        xr = x_vec.get_right()
        f = VGroup(
            flecha(xr, Wc.get_left()), flecha(xr, A_t.get_left()),
            flecha(A_t.get_right(), r_vec.get_left()), flecha(r_vec.get_right(), B_t.get_left()),
            flecha(B_t.get_right(), esc.get_left()),
            flecha(Wc.get_right(), suma.get_top() + UL * 0.05),
            flecha(esc.get_right(), suma.get_bottom() + DL * 0.05),
            flecha(suma.get_right(), h_vec.get_left()),
        )
        self.decir("Así entra el adaptador en la capa. La entrada x sigue pasando por W,\n"
                   "congelada, como siempre: da Wx.")
        self.play(FadeIn(x_vec), FadeIn(lx), FadeIn(Wc), FadeIn(cand), Create(f[0]), run_time=1.0)
        self.play(FadeIn(t_wx))
        self.esperar_voz()

        self.decir("Y en paralelo, por el adaptador: A comprime x a r números\n"
                   "y B los vuelve a expandir al tamaño de salida.")
        self.play(Create(f[1]), FadeIn(A_t), FadeIn(la), run_time=0.7)
        self.play(Create(f[2]), FadeIn(r_vec), FadeIn(lr), run_time=0.6)
        self.play(Create(f[3]), FadeIn(B_t), FadeIn(lb), run_time=0.7)
        self.esperar_voz()

        a_r = Q["alpha"] / Q["r"]
        self.decir(f"Se escala por α/r y se suma a Wx. En el capítulo, α = {Q['alpha']} y r = {Q['r']}:\n"
                   f"el adaptador pesa {a_r:.0f} veces su salida.",
                   voz=f"Se escala por alfa entre r y se suma a W x. En el capítulo, alfa es "
                       f"{Q['alpha']} y r es {Q['r']}: el adaptador pesa {a_r:.0f} veces su salida.")
        self.play(Create(f[4]), FadeIn(esc), run_time=0.6)
        self.play(Create(f[5]), Create(f[6]), FadeIn(suma), FadeIn(t_bax), run_time=0.8)
        self.play(Create(f[7]), FadeIn(h_vec), FadeIn(lh), run_time=0.7)
        self.esperar_voz()

        # Un pulso recorre los dos caminos
        p1 = Dot(xr, radius=0.09, color=AMARILLO).set_z_index(5)
        p2 = p1.copy()
        camino1 = VMobject().set_points_as_corners([xr, Wc.get_center(), suma.get_center()])
        camino2 = VMobject().set_points_as_corners(
            [xr, A_t.get_center(), r_vec.get_center(), B_t.get_center(), esc.get_center(),
             suma.get_center()])
        self.play(MoveAlongPath(p1, camino1), MoveAlongPath(p2, camino2), run_time=1.6)
        self.play(FadeOut(p1), FadeOut(p2), Indicate(h_vec, color=OK), run_time=0.6)

        # B empieza en cero
        b_cero = texto("B = 0", size=24, color=RIESGO, weight=BOLD).next_to(B_t, UP, buff=0.2)
        self.decir("Un detalle clave: B empieza en cero. Al principio el adaptador suma cero\n"
                   "y el modelo es exactamente el original. Lo hemos comprobado con peft.",
                   voz="Un detalle clave: B empieza en cero. Al principio el adaptador suma cero, "
                       "y el modelo es exactamente el original. Lo hemos comprobado con peft.")
        self.play(FadeIn(b_cero, shift=DOWN * 0.1), B_t.animate.set_fill(GRIS),
                  t_bax.animate.set_opacity(0.3))
        self.esperar_voz()

        # Gradientes
        self.decir("Al entrenar, los gradientes solo actualizan A y B. W no se mueve,\n"
                   "y el optimizador solo guarda estados para esos pocos números.")
        self.play(FadeOut(b_cero), B_t.animate.set_fill(FOCO), t_bax.animate.set_opacity(1))
        brillo = VGroup(*[SurroundingRectangle(m, color=AMARILLO, buff=0.1, stroke_width=4)
                          for m in (A_t, B_t)])
        self.play(Create(brillo), Wiggle(cand), run_time=1.2)
        self.play(FadeOut(brillo))
        self.esperar_voz()
        self.limpiar(x_vec, lx, Wc, cand, A_t, B_t, la, lb, r_vec, lr, esc, suma, h_vec, lh,
                     t_wx, t_bax, f)

    # ---- 4. Fusión ---------------------------------------------------------------------
    def fusion(self):
        W = cuadricula(W_VAL, PROC).move_to([-4.2, 0.1, 0])
        DW_VAL = B_VAL @ A_VAL
        DW = cuadricula(DW_VAL, FOCO).move_to([-0.3, 0.1, 0])
        lw = rotulo("W", size=30).next_to(W, UP, buff=0.2)
        ldw = rotulo("(α/r)·B·A", size=28, color=FOCO).next_to(DW, UP, buff=0.2)
        mas = rotulo("+", size=40).move_to([-2.25, 0.1, 0])
        igual = rotulo("=", size=40).move_to([1.65, 0.1, 0])
        WP_VAL = W_VAL + 0.5 * DW_VAL
        WP = cuadricula(WP_VAL, OK).move_to([3.6, 0.1, 0])
        lwp = rotulo("W'", size=30, color=OK).next_to(WP, UP, buff=0.2)
        forma = texto("misma forma: d × d", size=20, color=SUAVE).next_to(WP, DOWN, buff=0.2)

        self.decir("Al terminar hay dos opciones. La primera: fusionar.\n"
                   "Se calcula B·A una vez y se suma a W.",
                   voz="Al terminar hay dos opciones. La primera: fusionar. Se calcula B por A "
                       "una vez y se suma a W.")
        self.play(FadeIn(W), FadeIn(lw), FadeIn(mas), FadeIn(DW), FadeIn(ldw), run_time=1.0)
        self.play(FadeIn(igual), TransformFromCopy(VGroup(W, DW), WP), FadeIn(lwp), run_time=1.4)
        self.play(FadeIn(forma))
        self.esperar_voz()
        self.narrar("W' tiene la misma forma que W: en inferencia el modelo\n"
                    "cuesta exactamente lo mismo que el original.",
                    voz="W prima tiene la misma forma que W: en inferencia el modelo cuesta "
                        "exactamente lo mismo que el original.")
        self.limpiar(W, lw, mas, DW, ldw, igual, WP, lwp, forma)

        # Adaptadores intercambiables
        mb_base = Q["total"] * 2 / 1e9
        mb_ad = Q["entrenables"] * 2 / 1e6
        base = caja(4.2, 2.2, PROC, "Qwen3-0.6B", size=30).move_to([-2.6, 0.1, 0])
        t_base = texto(f"base · {es(mb_base, 1)} GB en 16 bits", size=20, color=SUAVE)
        t_base.next_to(base, DOWN, buff=0.2)
        nombres = ["soporte", "legal", "médico"]
        fichas = VGroup(*[caja(1.9, 0.6, FOCO, n, size=22) for n in nombres])
        fichas.arrange(DOWN, buff=0.3).move_to([3.4, 0.1, 0])
        t_ad = texto(f"cada adaptador ≈ {es(mb_ad, 1)} MB", size=20, color=SUAVE)
        t_ad.next_to(fichas, DOWN, buff=0.25)
        enchufe = base.get_right() + RIGHT * 0.05
        self.decir("La segunda: dejarlos aparte. Un solo modelo base y varios adaptadores,\n"
                   f"de unos {es(mb_ad, 1)} MB cada uno, que se cambian según la tarea.",
                   voz=f"La segunda: dejarlos aparte. Un solo modelo base y varios adaptadores, "
                       f"de unos {es(mb_ad, 1)} megas cada uno, que se cambian según la tarea.")
        self.play(FadeIn(base), FadeIn(t_base), run_time=0.7)
        self.play(LaggedStart(*[FadeIn(fi, shift=LEFT * 0.2) for fi in fichas], lag_ratio=0.3),
                  FadeIn(t_ad), run_time=1.2)
        for fi in fichas:
            copia = fi.copy()
            self.play(copia.animate.move_to(enchufe + RIGHT * 0.95), run_time=0.6)
            self.play(Indicate(base, color=FOCO, scale_factor=1.03), run_time=0.5)
            self.play(FadeOut(copia), run_time=0.3)
        self.esperar_voz()
        self.limpiar(base, t_base, fichas, t_ad)

    # ---- 5. QLoRA ------------------------------------------------------------------------
    def qlora(self):
        ys = [1.4, 0.0, -1.4]
        nombres = ["completo", "LoRA", "QLoRA"]
        etqs = VGroup(*[texto(n, size=22, color=TINTA) for n in nombres])
        for e, y in zip(etqs, ys):
            e.move_to([self.X0 - 0.25, y, 0], aligned_edge=RIGHT)
        completo = self.barra_completo(ys[0])
        t_comp = texto("56 GB", size=22, weight=BOLD).next_to(completo, RIGHT, buff=0.15)

        resto_lora = M["lora"] - M["pesos"]
        pes_l = self.segmento(M["pesos"], PROC, 0, ys[1], etq="W congelada")
        ad_l = self.segmento(resto_lora, FOCO, M["pesos"], ys[1])
        t_lora = texto("≈ 16 GB", size=22, weight=BOLD).next_to(ad_l, RIGHT, buff=0.15)
        t4 = self.linea_gpu(16, "T4", y0=-2.2, y1=2.0)

        self.decir("Comparemos la memoria del 7B. Con LoRA desaparecen los gradientes\n"
                   "y los estados de Adam de W: quedan sus 14 GB y poco más.",
                   voz="Comparemos la memoria del modelo de siete mil millones. Con LoRA "
                       "desaparecen los gradientes y los estados de Adam de W: quedan sus "
                       "catorce gigas y poco más.")
        self.play(FadeIn(etqs[0]), FadeIn(completo), FadeIn(t_comp), Create(t4), run_time=0.9)
        self.play(FadeIn(etqs[1]), TransformFromCopy(completo[0], pes_l), run_time=0.9)
        self.play(GrowFromEdge(ad_l, LEFT), FadeIn(t_lora), run_time=0.7)
        self.esperar_voz()
        self.narrar("Unos 16 GB: justo el límite de una T4. Pero W no se entrena,\n"
                    "así que no necesita 16 bits.",
                    voz="Unos dieciséis gigas: justo el límite de una T4. Pero W no se "
                        "entrena, así que no necesita dieciséis bits.")

        pes_q = pes_l.copy()
        resto_q = M["qlora"] - M["pesos_4bit"]
        pes_q_fin = self.segmento(M["pesos_4bit"], PROC, 0, ys[2], etq="4 bits")
        ad_q = self.segmento(resto_q, FOCO, M["pesos_4bit"], ys[2])
        t_q = texto("≈ 6 GB", size=22, weight=BOLD, color=OK).next_to(ad_q, RIGHT, buff=0.15)
        self.decir("QLoRA guarda W cuantizada a 4 bits: los 14 GB se quedan en unos 4.\n"
                   "El adaptador sigue en 16 bits, que es lo que se entrena.",
                   voz="QLoRA guarda W cuantizada a cuatro bits: los catorce gigas se quedan "
                       "en unos cuatro. El adaptador sigue en dieciséis bits, que es lo que "
                       "se entrena.")
        self.play(FadeIn(etqs[2]), pes_q.animate.move_to([pes_l.get_center()[0], ys[2], 0]),
                  run_time=0.7)
        self.play(Transform(pes_q, pes_q_fin), run_time=1.2)
        self.play(GrowFromEdge(ad_q, LEFT), FadeIn(t_q), run_time=0.7)
        self.esperar_voz()

        self.narrar("Unos 6 GB: un 7B se puede ajustar en la GPU gratuita de Colab.\n"
                    "La calidad baja algo, poco en la mayoría de los casos.",
                    voz="Unos seis gigas: un modelo de siete mil millones se puede ajustar en "
                        "la GPU gratuita de Colab. La calidad baja algo, poco en la mayoría "
                        "de los casos.")
