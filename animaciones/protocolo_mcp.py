"""
Animación de MCP, para bloque2/02d-mcp.qmd (@sec-mcp-arquitectura).

Idea intuitiva: MCP no da poderes nuevos al LLM; el LLM ni siquiera sabe que
MCP existe. Lo que cambia es dónde viven las herramientas: salen de tu app a
un servidor aparte que se anuncia solo. El cliente le pregunta qué sabe hacer
(tools/list), traduce la lista al formato de herramientas del LLM (el mismo de
02e) y reenvía cada petición (tools/call). Por eso un servidor sirve a
cualquier app, y por eso la seguridad tiene que estar en el servidor.

Continúa la animación de tool calling (agente_tool_calling.py) y reutiliza su
estética. Los mensajes son reales: los genera scripts/build_mcp_anim_data.py
con un servidor FastMCP sobre Chinook (animaciones/datos_mcp.json).

Render (desde la raíz del proyecto):
    env -u VOZ_CLON_PYTHON -u VOZ_CLON_REF .venv/bin/manim -qm animaciones/protocolo_mcp.py MCP
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agente_tool_calling import caja, codigo, mensaje, nota  # noqa: E402
from ejemplo import EscenaConProgreso  # noqa: E402
from comun import *  # noqa: E402,F401,F403

MONO = "Menlo"

D = json.loads((Path(__file__).resolve().parent / "datos_mcp.json").read_text(encoding="utf-8"))
P = D["papeles"]
S = D["sql_directo"]

AMARILLO = "#FFD43B"
OSCURO = "#1e3a5f"
NARANJA_CLARO = "#fdf1e7"

# Disposición (unidades de Manim; el cuadro mide 14,2 × 8)
LLM_P = np.array([-5.0, 1.75, 0])
APP_P = np.array([-5.0, -0.85, 0])
SRV_P = np.array([4.7, -0.3, 0])
CABLE_Y = -0.85
PAPEL_P = np.array([-0.3, 0.55, 0])
PAPEL_MAX_W = 5.6
NOTA_LLM_P = np.array([-1.2, 1.2, 0])

TOOLS = [t["name"] for t in D["tools"]]


def chip(t, borde=FOCO, relleno="#ffffff", ancho=2.9, alto=0.38, size=15, tinta=TINTA):
    c = caja(ancho, alto, relleno, borde)
    return VGroup(c, codigo(t, size=size, color=tinta).move_to(c))


def papel(lineas, borde="#b8860b"):
    """Un mensaje JSON-RPC que viaja por el cable: papel amarillo, tinta negra."""
    t = codigo("\n".join(lineas), size=14, color="#000000")
    fondo = caja(t.width + 0.4, t.height + 0.35, AMARILLO, borde)
    g = VGroup(fondo, t.move_to(fondo))
    if g.width > PAPEL_MAX_W:
        g.scale_to_fit_width(PAPEL_MAX_W)
    return g


def burbuja(rol, contenido, relleno, tinta="#ffffff", borde=None, ancho=6.0):
    """Mensaje de la conversación, más ancho que en 02e y con varias líneas si hace falta."""
    r = Text(rol, font=MONO, font_size=16, color=tinta, weight=BOLD)
    c = codigo(contenido, size=16, color=tinta)
    linea = VGroup(r, c).arrange(RIGHT, buff=0.15, aligned_edge=UP)
    if linea.width > ancho - 0.3:
        linea.scale_to_fit_width(ancho - 0.3)
    fondo = caja(ancho, linea.height + 0.25, relleno, borde or relleno)
    linea.move_to(fondo).align_to(fondo, LEFT).shift(RIGHT * 0.15)
    return VGroup(fondo, linea)


def etiqueta_ilustracion(m):
    e = texto("ilustración", size=15, color=SUAVE, slant=ITALIC)
    return e.next_to(m, DOWN, buff=0.08)


NARRACION = {
    "antes": (
        "En la animación de tool calling vimos que el modelo no ejecuta nada: escribe una "
        "petición y es tu código quien llama a la función. Aquí están las herramientas del "
        "HPD cuatro, sobre la base de datos Chinook, viviendo dentro de tu app."
    ),
    "copias": (
        "El problema aparece cuando otra aplicación quiere lo mismo. Cursor, Claude Desktop "
        "o un compañero con su propio agente tienen que volver a escribir esas tres "
        "funciones, cada uno a su manera. Tres apps por tres herramientas: nueve "
        "integraciones hechas a mano."
    ),
    "mudanza": (
        "MCP propone una mudanza. Las herramientas salen de tu app y se van a un programa "
        "aparte: un servidor MCP. Ahí se ordenan en tres cajones: herramientas que se pueden "
        "llamar, recursos que se pueden leer y plantillas de prompt."
    ),
    "cable": (
        "Tu app pasa a ser un cliente MCP. Lanza el servidor como un subproceso y hablan "
        "por su entrada y su salida estándar. Ese es el transporte stdio. Por este cable "
        "solo viajan mensajes de texto en formato JSON-RPC."
    ),
    "initialize": (
        "Lo primero es presentarse. El cliente envía initialize con la versión del "
        "protocolo, y el servidor responde con su nombre y lo que ofrece: herramientas, "
        "recursos y prompts. Estos son los mensajes reales de un servidor FastMCP."
    ),
    "tools_list": (
        "Después, el cliente pregunta: ¿qué herramientas tienes? El servidor devuelve la "
        "lista, cada una con su nombre, su descripción y el esquema de sus argumentos. "
        "Nadie las ha programado en tu app: se descubren en este momento."
    ),
    "traduce": (
        "Y ahora el detalle importante. El cliente traduce esa lista al formato de "
        "herramientas del modelo, el mismo que vimos en tool calling. El esquema pasa tal "
        "cual."
    ),
    "invisible": (
        "El modelo recibe exactamente lo mismo que antes. No sabe que existe un cable, ni "
        "un servidor, ni MCP. Para él, solo hay una lista de herramientas."
    ),
    "pide": (
        "Ahora, una pregunta: ¿quién es el cliente uno y cuánto ha gastado? El modelo lee la "
        "lista y decide usar cliente por id. Escribe su petición en JSON, exactamente igual "
        "que en tool calling."
    ),
    "envuelve": (
        "El cliente recoge esa petición, la envuelve en un mensaje tools call y la manda "
        "por el cable. Al otro lado, el servidor ejecuta la función de verdad, contra la "
        "base de datos Chinook abierta en solo lectura."
    ),
    "vuelve": (
        "El resultado vuelve por el cable. El cliente lo mete en la conversación como un "
        "mensaje más, y el modelo redacta la respuesta: Luís Gonçalves, siete facturas, "
        "{total} dólares. Son datos reales de Chinook."
    ),
    "otra_app": (
        "Y aquí está la ganancia. Como las herramientas ya no viven en tu app, cualquier "
        "otra aplicación que hable MCP, por ejemplo Cursor, puede enchufar el mismo "
        "servidor. No hay que cambiar ni una línea del servidor."
    ),
    "otro_servidor": (
        "Funciona también al revés. Si añades un servidor nuevo, por ejemplo uno de ficheros "
        "CSV, sus herramientas aparecen en tools list. El modelo pasa a ver cinco "
        "herramientas, y el código de tu agente no ha cambiado."
    ),
    "n_mas_m": (
        "Cada aplicación implementa MCP una sola vez, y cada servidor también. Eso es lo "
        "que en el capítulo llamamos n más m en lugar de n por m. En la demo interactiva "
        "puedes jugar con los números."
    ),
    "peligro": (
        "Pero esto tiene otra cara. Si el modelo pide algo peligroso, la petición viaja "
        "igual. Por ejemplo, una consulta SQL que dice drop table customer: borrar la tabla "
        "de clientes."
    ),
    "sanitiza": (
        "Por eso el servidor no se fía de nadie. Su sanitizador solo deja pasar consultas "
        "select, detecta el drop y devuelve un aviso como resultado. El modelo lo leerá "
        "como cualquier otro mensaje."
    ),
    "solo_lectura": (
        "Y hay una segunda barrera. La base de datos está abierta en solo lectura. Aunque "
        "alguien consiguiera saltarse el filtro, SQLite rechazaría cualquier escritura. "
        "Defensa en profundidad."
    ),
    "terceros": (
        "Queda un último detalle. Los nombres y las descripciones que declara un servidor "
        "llegan tal cual al prompt del modelo. Si enchufas un servidor ajeno, estás "
        "metiendo código y texto de terceros en tu agente. Revísalo como revisarías una "
        "dependencia."
    ),
}


class MCP(EscenaConProgreso):
    PASOS = [r"\text{Problema}", r"\text{Separar}", r"\text{Descubrir}",
             r"\text{Llamar}", r"\text{Enchufar}", r"\text{Seguridad}"]

    def construct(self):
        self.portada("MCP",
                     "¿Cómo se enchufa una herramienta sin tocar el código del agente?",
                     "Bloque 2 · Model Context Protocol",
                     voz="Model Context Protocol. ¿Cómo se enchufa una herramienta a un "
                         "agente sin tocar su código? Veamos qué cambia de verdad cuando "
                         "usamos MCP.")
        self.contenido()
        self.cierre("El LLM sigue pidiendo; MCP solo decide dónde vive quien ejecuta.",
                    sigue="el HPD 4: tu propio servidor MCP",
                    voz="El modelo sigue pidiendo, igual que antes. MCP solo decide dónde "
                        "vive quien ejecuta: en un servidor que cualquier app puede "
                        "enchufar, y que tiene que protegerse a sí mismo.")

    def contenido(self):
        self.barra = self.crear_progreso()
        self.play(FadeIn(self.barra))
        self.paso(0)
        self.problema()
        self.paso(1)
        self.separar()
        self.paso(2)
        self.descubrir()
        self.paso(3)
        self.llamar()
        self.paso(4)
        self.enchufar()
        self.paso(5)
        self.seguridad()

    # ---------- Piezas ----------
    def crear_llm(self):
        c = caja(2.6, 1.2, PROC, OSCURO)
        t = VGroup(texto("LLM", size=32, color="#ffffff", weight=BOLD),
                   texto("texto → texto", size=18, color="#dbe7f3")).arrange(DOWN, buff=0.08)
        return VGroup(c, t.move_to(c)).move_to(LLM_P)

    def crear_app(self, nombre, pos, con_tools=True):
        c = caja(3.1, 2.1, "#eef3f8", CLARO)
        tit = texto(nombre, size=20, color=PROC, weight=BOLD)
        tit.next_to(c.get_top(), DOWN, buff=0.15)
        g = VGroup(c, tit)
        tools = VGroup()
        if con_tools:
            tools = VGroup(*[chip(n + "()", ancho=2.7, size=14) for n in TOOLS])
            tools.arrange(DOWN, buff=0.1).next_to(tit, DOWN, buff=0.18)
        g.add(tools)
        g.move_to(pos)
        return g

    def crear_servidor(self):
        c = caja(3.7, 4.55, NARANJA_CLARO, FOCO)
        tit = texto("Servidor MCP · Chinook", size=20, color=FOCO, weight=BOLD)
        tit.next_to(c.get_top(), DOWN, buff=0.15)

        def cajon(nombre, contenido):
            et = texto(nombre, size=16, color=FOCO, weight=BOLD)
            cont = VGroup(*contenido).arrange(DOWN, buff=0.08)
            cuerpo = VGroup(et, cont).arrange(DOWN, buff=0.08, aligned_edge=LEFT)
            marco = caja(3.35, cuerpo.height + 0.2, "#ffffff", "#f0b98a", opacidad=0.6)
            marco.set_stroke(width=1.5)
            return VGroup(marco, cuerpo.move_to(marco))

        hueco = [chip(n + "()", ancho=2.9, size=14).set_opacity(0) for n in TOOLS]
        tools = cajon("Tools", hueco)
        recursos = cajon("Resources", [codigo("schema://tablas", size=14),
                                       codigo("stats://resumen", size=14)])
        prompts = cajon("Prompts", [codigo("(ninguno en el HPD 4)", size=13, color=SUAVE)])
        cajones = VGroup(tools, recursos, prompts).arrange(DOWN, buff=0.12)
        cajones.next_to(tit, DOWN, buff=0.15)
        bd = VGroup(codigo("Chinook.sqlite", size=14, color=TINTA),
                    texto("solo lectura", size=14, color=OK))
        bd.arrange(RIGHT, buff=0.2).next_to(cajones, DOWN, buff=0.12)
        g = VGroup(c, tit, cajones, bd).move_to(SRV_P)
        self.huecos = VGroup(*hueco)
        self.bd = bd
        self.cajon_tools = tools
        return g

    def papel_en_cable(self, lineas, ida, borde="#b8860b"):
        """Un papel sale de un extremo del cable y se queda en el centro para leerlo."""
        p = papel(lineas, borde).move_to(PAPEL_P)
        x0 = self.cable.get_start() if ida else self.cable.get_end()
        inicio = p.copy().scale(0.15).move_to(x0)
        self.play(ReplacementTransform(inicio, p), run_time=0.9)
        return p

    def recoger_papel(self, p, ida):
        """El papel termina su viaje en el otro extremo del cable."""
        destino = self.cable.get_end() if ida else self.cable.get_start()
        self.play(p.animate.scale(0.15).move_to(destino).set_opacity(0), run_time=0.7)
        self.remove(p)

    # ---------- 1. Problema ----------
    def problema(self):
        self.llm = self.crear_llm()
        self.app = self.crear_app("Tu app", APP_P)
        flecha = Arrow(self.app[0].get_top(), self.llm[0].get_bottom(), buff=0.1,
                       color=PROC, stroke_width=3, max_tip_length_to_length_ratio=0.2)
        self.decir("Como en tool calling: el LLM pide y tu app ejecuta.\n"
                   "Las herramientas del HPD 4 viven dentro de tu código.",
                   voz=NARRACION["antes"])
        self.play(FadeIn(self.llm, shift=DOWN * 0.2), run_time=0.7)
        self.play(FadeIn(self.app, shift=UP * 0.2), GrowArrow(flecha), run_time=0.8)
        self.flecha_llm = flecha

        otras = VGroup(self.crear_app("Cursor", [-0.5, -0.85, 0]),
                       self.crear_app("Claude Desktop", [3.9, -0.85, 0]))
        self.decir("Otra app que quiera usarlas tiene que volver a escribirlas.\n"
                   "3 apps × 3 herramientas = 9 integraciones a mano.",
                   voz=NARRACION["copias"])
        for o in otras:
            self.play(FadeIn(o[0]), FadeIn(o[1]), run_time=0.4)
            self.play(ReplacementTransform(self.app[2].copy(), o[2]), run_time=0.8)
        cuenta = rotulo("3 × 3 = 9 integraciones", size=30, color=RIESGO)
        cuenta.move_to([1.7, 1.75, 0])
        self.play(Write(cuenta), run_time=0.8)
        self.esperar_voz()
        self.play(FadeOut(otras), FadeOut(cuenta), run_time=0.6)

    # ---------- 2. Separar ----------
    def separar(self):
        self.servidor = self.crear_servidor()
        self.decir("MCP muda las herramientas a un programa aparte: un servidor\n"
                   "con tres cajones (Tools, Resources y Prompts).",
                   voz=NARRACION["mudanza"])
        self.play(FadeIn(self.servidor[0]), FadeIn(self.servidor[1]), run_time=0.6)
        self.play(FadeIn(self.servidor[2]), FadeIn(self.servidor[3]), run_time=0.6)
        # Se mueven las piezas de verdad (sacadas antes del grupo de la app) para
        # que sigan en escena como objetos de primer nivel.
        tools_app = self.app[2]
        self.app.remove(tools_app)
        self.add(tools_app)
        self.play(*[t.animate.match_width(h).move_to(h)
                    for t, h in zip(tools_app, self.huecos)], run_time=1.3)
        self.tools_srv = tools_app

        nuevo_tit = texto("Tu app · cliente MCP", size=20, color=PROC, weight=BOLD)
        nuevo_tit.move_to(self.app[1])
        sub = texto("no conoce las tools", size=16, color=SUAVE, slant=ITALIC)
        sub.move_to(self.app[0]).shift(DOWN * 0.2)
        self.cable = Line([self.app[0].get_right()[0], CABLE_Y, 0],
                          [self.servidor[0].get_left()[0], CABLE_Y, 0],
                          color=TINTA, stroke_width=5)
        et = texto("stdio · subproceso (stdin / stdout)", size=17, color=SUAVE)
        et.next_to(self.cable, DOWN, buff=0.12)
        self.decir("Tu app pasa a ser un cliente MCP: lanza el servidor como\n"
                   "subproceso y hablan por stdin y stdout con mensajes JSON-RPC.",
                   voz=NARRACION["cable"])
        self.play(Transform(self.app[1], nuevo_tit), FadeIn(sub), run_time=0.7)
        self.play(Create(self.cable), FadeIn(et), run_time=1.0)
        self.sub_app = sub
        self.et_cable = et
        self.esperar_voz()

    # ---------- 3. Descubrir ----------
    def descubrir(self):
        self.decir("Primero se presentan: initialize y la respuesta del servidor,\n"
                   "con su nombre y lo que ofrece. Mensajes reales de FastMCP.",
                   voz=NARRACION["initialize"])
        p = self.papel_en_cable(P["initialize"], ida=True)
        self.wait(1.2)
        self.recoger_papel(p, ida=True)
        p = self.papel_en_cable(P["initialize_res"], ida=False)
        self.play(Indicate(self.servidor[2], color=FOCO, scale_factor=1.02), run_time=0.8)
        self.esperar_voz()
        self.recoger_papel(p, ida=False)

        self.decir("Luego el cliente pregunta qué herramientas hay. Llegan con nombre,\n"
                   "descripción y esquema: se descubren ahora, no estaban en tu app.",
                   voz=NARRACION["tools_list"])
        p = self.papel_en_cable(P["tools_list"], ida=True)
        self.wait(0.8)
        self.recoger_papel(p, ida=True)
        self.play(Indicate(self.tools_srv, color=FOCO, scale_factor=1.04), run_time=0.8)
        lista = self.papel_en_cable(P["tools_list_res"], ida=False)
        self.esperar_voz()

        self.decir("El cliente traduce la lista al formato de herramientas del LLM,\n"
                   "el mismo de tool calling. El esquema pasa tal cual.",
                   voz=NARRACION["traduce"])
        lineas = ["tools = ["]
        for f in D["tools_llm"]:
            fn = f["function"]
            props = fn["parameters"]["properties"]
            args = ", ".join(f'"{k}": "{v["type"]}"' for k, v in props.items())
            lineas.append(f' {{"name": "{fn["name"]}",')
            lineas.append(f'  "parameters": {{{args}}}}},')
        lineas[-1] = lineas[-1].rstrip(",") + "]"
        para_llm = nota(lineas, PROC).scale(0.8).move_to(NOTA_LLM_P)
        self.play(ReplacementTransform(lista, para_llm), run_time=1.2)
        self.wait(3.0)
        self.play(para_llm.animate.scale(0.25).move_to(self.llm[0]).set_opacity(0),
                  Indicate(self.llm[0], color=CLARO, scale_factor=1.06), run_time=0.9)
        self.remove(para_llm)
        self.esperar_voz()

        velo = Rectangle(width=10.2, height=5.0, stroke_width=0,
                         fill_color=FONDO, fill_opacity=0.82)
        velo.move_to([1.6, -0.3, 0])
        aviso = rotulo("El LLM no ve nada de esto", size=30, color=SUAVE, slant=ITALIC)
        aviso.move_to([-0.3, 0.9, 0])
        igual = texto("recibe lo mismo que en tool calling (02e)", size=22, color=PROC)
        igual.next_to(aviso, DOWN, buff=0.25)
        self.decir("El modelo recibe exactamente lo mismo que antes.\n"
                   "No sabe que existen el cable, el servidor ni MCP.",
                   voz=NARRACION["invisible"])
        self.play(FadeIn(velo), FadeIn(aviso), FadeIn(igual), run_time=0.8)
        self.esperar_voz()
        self.play(FadeOut(velo), FadeOut(aviso), FadeOut(igual), run_time=0.6)

    # ---------- 4. Llamar ----------
    def llamar(self):
        total = f"{S['total']:.2f}".replace(".", ",")
        pregunta = burbuja("user:", D["pregunta"], CLARO).move_to([-0.35, 2.4, 0])
        self.decir("Llega una pregunta. El LLM decide usar cliente_por_id y escribe\n"
                   "su petición: exactamente como en tool calling.",
                   voz=NARRACION["pide"])
        self.play(FadeIn(pregunta, shift=RIGHT * 0.2), run_time=0.6)
        self.play(Indicate(self.llm[0], color=CLARO, scale_factor=1.06), run_time=0.7)
        args = json.dumps(D["call"]["request"]["arguments"])
        peticion = nota(['{"name": "cliente_por_id",', f' "arguments": {args}}}'], FOCO)
        peticion.move_to(NOTA_LLM_P)
        self.play(FadeIn(peticion[0]), AddTextLetterByLetter(peticion[1], time_per_char=0.02))
        self.esperar_voz()

        self.decir("El cliente la envuelve en un tools/call y la manda por el cable.\n"
                   "El servidor ejecuta la función sobre Chinook, en solo lectura.",
                   voz=NARRACION["envuelve"])
        self.play(peticion.animate.scale(0.3).move_to(self.app[0]).set_opacity(0),
                  run_time=0.8)
        self.remove(peticion)
        p = self.papel_en_cable(P["call"], ida=True)
        self.wait(1.5)
        self.recoger_papel(p, ida=True)
        tool = self.tools_srv[1]
        self.play(tool[0].animate.set_fill(FOCO), tool[1].animate.set_color("#ffffff"),
                  run_time=0.4)
        self.play(Indicate(self.bd, color=OK, scale_factor=1.1), run_time=0.9)
        self.play(tool[0].animate.set_fill("#ffffff"), tool[1].animate.set_color(TINTA),
                  run_time=0.4)
        self.esperar_voz()

        self.decir("El resultado vuelve por el cable y entra en la conversación\n"
                   "como un mensaje más. El LLM redacta la respuesta.",
                   voz=NARRACION["vuelve"].format(total=total.replace(",", " con ")))
        p = self.papel_en_cable(P["call_res"], ida=False)
        self.wait(2.0)
        campos = D["call"]["text"].split(" | ")
        res = burbuja("tool:", " | ".join(campos[:3]) + " |\n" + " | ".join(campos[3:]),
                      AMARILLO, tinta="#000000", borde="#c9a400").move_to([-0.35, 1.6, 0])
        self.play(ReplacementTransform(p, res), run_time=0.9)
        self.play(Indicate(self.llm[0], color=CLARO, scale_factor=1.06), run_time=0.7)
        resp = burbuja("assistant:",
                       f"{S['nombre']} (Brasil): {S['facturas']} facturas, {total} $",
                       OK).move_to([-0.35, 0.8, 0])
        self.play(FadeIn(resp, shift=RIGHT * 0.2), run_time=0.6)
        self.esperar_voz()
        self.play(FadeOut(pregunta), FadeOut(res), FadeOut(resp), run_time=0.5)

    # ---------- 5. Enchufar ----------
    def enchufar(self):
        arriba, abajo = 1.3, -1.3
        self.decir("Como las tools ya no viven en tu app, cualquier otra app\n"
                   "puede enchufar el mismo servidor sin cambiar nada.",
                   voz=NARRACION["otra_app"])
        srv_obj = VGroup(self.servidor, self.tools_srv)
        self.play(FadeOut(self.llm), FadeOut(self.flecha_llm), FadeOut(self.et_cable),
                  run_time=0.5)
        self.play(VGroup(self.app, self.sub_app).animate.move_to([-5.0, arriba, 0]),
                  srv_obj.animate.scale(0.62).move_to([4.7, arriba, 0]),
                  run_time=1.0)
        nuevo = Line([self.app[0].get_right()[0], arriba, 0],
                     [self.servidor[0].get_left()[0], arriba, 0],
                     color=TINTA, stroke_width=5)
        self.play(Transform(self.cable, nuevo), run_time=0.5)

        cursor = self.crear_app("Cursor", [-5.0, abajo, 0], con_tools=False)
        sub_c = texto("cliente MCP", size=16, color=SUAVE, slant=ITALIC)
        sub_c.move_to(cursor[0]).shift(DOWN * 0.2)
        il_c = etiqueta_ilustracion(cursor[0])
        cable_c = Line(cursor[0].get_right(), self.servidor[0].get_left() + DOWN * 0.5,
                       color=TINTA, stroke_width=4)
        self.play(FadeIn(cursor), FadeIn(sub_c), FadeIn(il_c), run_time=0.6)
        self.play(Create(cable_c), run_time=0.8)
        self.play(Indicate(self.tools_srv, color=FOCO, scale_factor=1.04), run_time=0.8)
        self.esperar_voz()

        csv = caja(3.1, 1.75, NARANJA_CLARO, FOCO)
        csv_tit = texto("Servidor MCP · CSV", size=19, color=FOCO, weight=BOLD)
        csv_tit.next_to(csv.get_top(), DOWN, buff=0.13)
        csv_tools = VGroup(*[chip(n, ancho=2.6, size=14) for n in ("leer_csv()", "columnas_csv()")])
        csv_tools.arrange(DOWN, buff=0.1).next_to(csv_tit, DOWN, buff=0.15)
        csv_g = VGroup(csv, csv_tit, csv_tools).move_to([4.7, abajo, 0])
        il_s = etiqueta_ilustracion(csv)
        cables_csv = VGroup(
            Line(self.app[0].get_right() + DOWN * 0.5, csv.get_left() + UP * 0.4,
                 color=TINTA, stroke_width=4),
            Line(cursor[0].get_right() + DOWN * 0.2, csv.get_left(), color=TINTA, stroke_width=4))
        ve = texto("el LLM ve 3 tools", size=17, color=PROC)
        ve.move_to(self.sub_app)
        self.decir("Y si añades un servidor nuevo, sus tools aparecen en tools/list.\n"
                   "Tu agente no cambia ni una línea.",
                   voz=NARRACION["otro_servidor"])
        self.play(ReplacementTransform(self.sub_app, ve), run_time=0.5)
        self.play(FadeIn(csv_g), FadeIn(il_s), run_time=0.6)
        self.play(Create(cables_csv), run_time=0.8)
        ve5 = texto("el LLM ve 5 tools", size=17, color=OK).move_to(ve)
        self.play(TransformFromCopy(csv_tools, ve5), FadeOut(ve), run_time=0.9)
        self.esperar_voz()

        regla = VGroup(
            rotulo("Cada app implementa MCP una vez; cada servidor, una vez.", size=26),
            texto("N + M en vez de N × M (lo puedes medir en la demo)", size=20, color=SUAVE))
        regla.arrange(DOWN, buff=0.15).move_to([0.0, -1.0, 0])
        self.decir("Cada app implementa MCP una vez, y cada servidor también.\n"
                   "Eso es el N + M en lugar de N × M.",
                   voz=NARRACION["n_mas_m"])
        self.play(*[FadeOut(m) for m in (cursor, sub_c, il_c, cable_c, csv_g, il_s,
                                         cables_csv)], run_time=0.6)
        self.play(Write(regla[0]), FadeIn(regla[1]), run_time=1.0)
        self.esperar_voz()
        self.play(FadeOut(regla), run_time=0.5)
        ve3 = texto("cliente MCP", size=16, color=SUAVE, slant=ITALIC).move_to(ve5)
        self.play(ReplacementTransform(ve5, ve3), run_time=0.4)
        self.sub_app = ve3

    # ---------- 6. Seguridad ----------
    def seguridad(self):
        self.decir("La otra cara: si el LLM pide algo peligroso, el papel llega igual.\n"
                   "Aquí, un DROP TABLE dentro de consultar_sql.",
                   voz=NARRACION["peligro"])
        q = D["bloqueo"]["request"]["arguments"]["query"]
        pide = nota(['{"name": "consultar_sql",', f' "arguments": {{"query":', f'  "{q}"}}}}'],
                    FOCO).scale(0.85)
        pide.move_to([-4.6, -1.0, 0])
        quien = texto("el LLM pide:", size=17, color=SUAVE).next_to(pide, UP, buff=0.1)
        self.play(FadeIn(quien), FadeIn(pide[0]), AddTextLetterByLetter(pide[1], time_per_char=0.02))
        self.play(pide.animate.scale(0.3).move_to(self.app[0]).set_opacity(0),
                  FadeOut(quien), run_time=0.8)
        self.remove(pide)
        p = self.papel_en_cable(P["bloqueo"], ida=True)
        self.esperar_voz()

        borde = self.servidor[0]
        filtro = Rectangle(width=0.22, height=borde.height * 0.9, stroke_width=0,
                           fill_color=RIESGO, fill_opacity=0.9)
        filtro.next_to(borde, LEFT, buff=0.06)
        et_f = texto("sanitizador", size=17, color=RIESGO, weight=BOLD)
        et_f.next_to(filtro, DOWN, buff=0.12)
        self.decir("El servidor no se fía: su sanitizador solo deja pasar SELECT,\n"
                   "y devuelve el aviso como resultado.",
                   voz=NARRACION["sanitiza"])
        self.play(p.animate.scale(0.5).next_to(filtro, LEFT, buff=0.1), run_time=0.8)
        self.play(FadeIn(filtro), FadeIn(et_f), p[0].animate.set_stroke(RIESGO, width=4),
                  run_time=0.5)
        cruz = Cross(p, stroke_color=RIESGO, stroke_width=6)
        self.play(Create(cruz), run_time=0.5)
        self.play(FadeOut(p), FadeOut(cruz), run_time=0.4)
        r = self.papel_en_cable(P["bloqueo_res"], ida=False, borde=RIESGO)
        r[0].set_stroke(RIESGO, width=3)
        self.esperar_voz()
        self.recoger_papel(r, ida=False)

        ro = texto("2.ª barrera: conexión de solo lectura (mode=ro)", size=18, color=OK)
        ro.next_to(borde, DOWN, buff=0.45).align_to(borde, RIGHT)
        self.decir("Y hay una segunda barrera: la conexión es de solo lectura.\n"
                   "Aunque el filtro fallara, SQLite rechazaría la escritura.",
                   voz=NARRACION["solo_lectura"])
        self.play(Indicate(self.bd, color=OK, scale_factor=1.15), FadeIn(ro), run_time=1.0)
        self.esperar_voz()

        marco = SurroundingRectangle(self.tools_srv, color=RIESGO, buff=0.08, stroke_width=4)
        flecha = Arrow(self.tools_srv.get_left() + LEFT * 0.1,
                       self.app[0].get_right() + DOWN * 0.6 + RIGHT * 0.1,
                       buff=0.1, color=RIESGO, stroke_width=3,
                       max_tip_length_to_length_ratio=0.08)
        aviso = texto("nombres y descripciones → prompt del LLM", size=18, color=RIESGO)
        aviso.next_to(flecha, DOWN, buff=0.1).shift(LEFT * 0.4)
        self.decir("Además, lo que el servidor declara llega tal cual al modelo.\n"
                   "Un servidor ajeno es código y texto de terceros.",
                   voz=NARRACION["terceros"])
        self.play(Create(marco), GrowArrow(flecha), FadeIn(aviso), run_time=1.0)
        self.esperar_voz()
