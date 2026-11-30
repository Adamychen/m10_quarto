"""
Datos reales de la animación de MCP (animaciones/protocolo_mcp.py, para 02d).

1. Un servidor FastMCP mínimo con las tres tools del HPD 4 (las mismas que
   muestra demos/mcp.qmd) sobre Chinook abierto en solo lectura.
2. Un cliente en memoria de fastmcp que hace lo que haría cualquier app:
   initialize, tools/list, tools/call para el cliente 1 y un intento de
   DROP TABLE que el sanitizador del servidor bloquea.
3. La traducción de la lista de tools al formato de herramientas del LLM
   (el mismo que en 02e): el esquema pasa tal cual.
4. Los «papeles»: los mensajes reales recortados a lo que se dibuja.

Uso (desde la raíz del proyecto):
    .venv/bin/python3 scripts/build_mcp_anim_data.py
"""

import asyncio
import json
import os
import sqlite3
import sys
import tempfile
import textwrap
import urllib.request
from pathlib import Path

from fastmcp import Client, FastMCP

SALIDA = Path(__file__).resolve().parent.parent / "animaciones" / "datos_mcp.json"
CHINOOK_URL = ("https://github.com/lerocha/chinook-database/raw/master/"
               "ChinookDatabase/DataSources/Chinook_Sqlite.sqlite")
CHINOOK_PATH = os.path.join(tempfile.gettempdir(), "chinook_cache", "Chinook_Sqlite.sqlite")
PREGUNTA = "¿Quién es el cliente 1 y cuánto ha gastado?"
PROHIBIDAS = ["DROP", "DELETE", "UPDATE", "INSERT", "ALTER", "CREATE", "TRUNCATE"]


def _es_chinook(path) -> bool:
    try:
        con = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)
        try:
            return con.execute("SELECT 1 FROM sqlite_master WHERE type='table' "
                               "AND name='Invoice'").fetchone() is not None
        finally:
            con.close()
    except sqlite3.DatabaseError:
        return False


def descargar_chinook(url=CHINOOK_URL, destino=None, timeout=60) -> str:
    """Como en el HPD 4: descarga una vez y reutiliza la caché del directorio temporal."""
    destino = destino or CHINOOK_PATH
    os.makedirs(os.path.dirname(destino), exist_ok=True)
    tmp = destino + ".part"
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        Path(tmp).write_bytes(resp.read())
    if not _es_chinook(tmp):
        os.remove(tmp)
        raise OSError("el fichero descargado no es Chinook")
    os.replace(tmp, destino)
    return destino


def abrir_chinook() -> sqlite3.Connection:
    if not (os.path.exists(CHINOOK_PATH) and _es_chinook(CHINOOK_PATH)):
        descargar_chinook(destino=CHINOOK_PATH)
    uri = Path(CHINOOK_PATH).resolve().as_uri() + "?mode=ro"
    return sqlite3.connect(uri, uri=True, check_same_thread=False)


def sanitizar_query(query: str) -> str:
    """Solo SELECT. Lanza ValueError con el texto que se ve en la animación."""
    q = query.upper()
    for palabra in PROHIBIDAS:
        if palabra in q.split() or q.startswith(palabra):
            raise ValueError(f"Consulta bloqueada: {palabra} no está permitido (solo SELECT).")
    if not q.lstrip().startswith("SELECT"):
        raise ValueError("Consulta bloqueada: solo se permiten consultas SELECT.")
    return query


def servidor(db: sqlite3.Connection) -> FastMCP:
    mcp = FastMCP("Servidor Facturación Chinook", version="1.0")

    @mcp.tool()
    def consultar_sql(query: str) -> str:
        """Ejecuta una consulta SELECT de solo lectura sobre la base de datos Chinook."""
        try:
            sanitizar_query(query)
        except ValueError as e:
            return str(e)
        cur = db.execute(query)
        return "\n".join(" | ".join(str(v) for v in fila) for fila in cur.fetchmany(20))

    @mcp.tool()
    def cliente_por_id(id_cliente: int) -> str:
        """Busca un cliente por su ID y devuelve su ficha básica y un resumen de compras."""
        fila = db.execute("""
            SELECT c.FirstName || ' ' || c.LastName, c.Country, c.City,
                   COUNT(i.InvoiceId), ROUND(SUM(i.Total), 2)
            FROM Customer c LEFT JOIN Invoice i USING (CustomerId)
            WHERE c.CustomerId = ? GROUP BY c.CustomerId""", (id_cliente,)).fetchone()
        if fila is None:
            return f"No existe el cliente {id_cliente}."
        nombre, pais, ciudad, n, total = fila
        return f"{nombre} | {pais} | {ciudad} | {n} facturas | {total:.2f} total"

    @mcp.tool()
    def resumen_album(id_album: int) -> str:
        """Devuelve título, artista, pistas, unidades vendidas e ingresos de un álbum."""
        fila = db.execute("""
            SELECT al.Title, ar.Name, COUNT(DISTINCT t.TrackId),
                   COALESCE(SUM(il.Quantity), 0), ROUND(COALESCE(SUM(il.Quantity * il.UnitPrice), 0), 2)
            FROM Album al JOIN Artist ar USING (ArtistId)
            JOIN Track t USING (AlbumId) LEFT JOIN InvoiceLine il USING (TrackId)
            WHERE al.AlbumId = ?""", (id_album,)).fetchone()
        if fila is None or fila[0] is None:
            return f"No existe el álbum {id_album}."
        return " | ".join(str(v) for v in fila)

    return mcp


def sql_directo(db: sqlite3.Connection, id_cliente: int = 1) -> dict:
    nombre, apellido, pais, ciudad = db.execute(
        "SELECT FirstName, LastName, Country, City FROM Customer WHERE CustomerId = ?",
        (id_cliente,)).fetchone()
    n, total = db.execute("SELECT COUNT(*), SUM(Total) FROM Invoice WHERE CustomerId = ?",
                          (id_cliente,)).fetchone()
    return {"nombre": f"{nombre} {apellido}", "pais": pais, "ciudad": ciudad,
            "facturas": n, "total": round(total, 2)}


def firma(tool: dict) -> str:
    props = tool["inputSchema"].get("properties", {})
    args = ", ".join(f"{k}: {v.get('type', '?')}" for k, v in props.items())
    return f"{tool['name']}({args})"


def a_llm(tool: dict) -> dict:
    """Lo que el cliente entrega al LLM: el formato de herramientas de 02e."""
    return {"type": "function",
            "function": {"name": tool["name"], "description": tool["description"],
                         "parameters": tool["inputSchema"]}}


def _texto(res) -> str:
    return "".join(c.text for c in res.content if getattr(c, "type", "") == "text")


async def capturar(mcp: FastMCP) -> dict:
    async with Client(mcp) as c:
        ini = c.initialize_result.model_dump(mode="json", exclude_none=True)
        tools = [t.model_dump(mode="json", exclude_none=True)
                 for t in (await c.list_tools_mcp()).tools]
        llamada = {"name": "cliente_por_id", "arguments": {"id_cliente": 1}}
        res = await c.call_tool_mcp(**llamada)
        ataque = {"name": "consultar_sql", "arguments": {"query": "DROP TABLE Customer"}}
        res_b = await c.call_tool_mcp(**ataque)
    tools = [{k: t[k] for k in ("name", "description", "inputSchema")} for t in tools]
    return {
        "initialize": {k: ini[k] for k in ("protocolVersion", "serverInfo", "capabilities")},
        "tools": tools,
        "call": {"request": llamada, "text": _texto(res), "isError": bool(res.isError)},
        "bloqueo": {"request": ataque, "text": _texto(res_b), "isError": bool(res_b.isError)},
    }


def _envolver(t: str, ancho: int = 40, fin: str = "") -> list[str]:
    lineas = textwrap.wrap(t, ancho)
    lineas[-1] += fin
    return ["  " + linea for linea in lineas]


def _por_campos(t: str, ancho: int = 40, fin: str = "") -> list[str]:
    """Envuelve un resultado «a | b | c» sin partir ningún campo."""
    lineas, actual = [], ""
    for campo in t.split(" | "):
        prueba = f"{actual} | {campo}" if actual else campo
        if actual and len(prueba) > ancho:
            lineas.append(actual + " |")
            actual = campo
        else:
            actual = prueba
    lineas.append(actual)
    lineas[0] = '"' + lineas[0]
    lineas[-1] += '"' + fin
    return ["  " + linea for linea in lineas]


def papeles(d: dict) -> dict:
    """Los mensajes reales, recortados a lo que cabe en un papel (≤ 46 caracteres).

    Conservan el anidamiento de JSON-RPC (params, serverInfo, content, isError);
    se quitan "jsonrpc" y los campos que no aportan, marcados con «…».
    """
    ini = d["initialize"]
    srv = ini["serverInfo"]
    call, bloq = d["call"], d["bloqueo"]
    # De las capacidades, las tres primitivas de @tbl-mcp-primitivas
    primitivas = [k for k in ("tools", "resources", "prompts") if k in ini["capabilities"]]
    caps = ", ".join(f'"{k}": {{…}}' for k in primitivas)
    resultado = ['{"id": %d, "result": {"content": [',
                 ' {"type": "text", "text":']

    def res(i, lineas):
        return [resultado[0] % i, resultado[1]] + lineas + [' "isError": false}}']

    return {
        "initialize": ['{"id": 1, "method": "initialize",',
                       ' "params": {',
                       f'  "protocolVersion": "{ini["protocolVersion"]}", …}}}}'],
        "initialize_res": ['{"id": 1, "result": {',
                           f' "serverInfo": {{"name":',
                           f'  "{srv["name"]}", …}},',
                           ' "capabilities": {'] +
                          _envolver(caps + "}}}", ancho=36),
        "tools_list": ['{"id": 2, "method": "tools/list"}'],
        "tools_list_res": ['{"id": 2, "result": {"tools": ['] +
                          [f"  {firma(t)}" for t in d["tools"]] + [']}}'],
        "call": ['{"id": 3, "method": "tools/call",',
                 f' "params": {{"name": "{call["request"]["name"]}",',
                 f'  "arguments": {json.dumps(call["request"]["arguments"])}}}}}'],
        "call_res": res(3, _por_campos(call["text"], ancho=38, fin="}],")),
        "bloqueo": ['{"id": 4, "method": "tools/call",',
                    f' "params": {{"name": "{bloq["request"]["name"]}",',
                    '  "arguments": {"query":',
                    f'   "{bloq["request"]["arguments"]["query"]}"}}}}}}'],
        "bloqueo_res": res(4, _envolver(f'"{bloq["text"]}"', ancho=38, fin="}],")),
    }


def main():
    try:
        db = abrir_chinook()
    except OSError as e:
        sys.exit(f"no se pudo descargar Chinook: {e}")
    d = asyncio.run(capturar(servidor(db)))
    datos = {"pregunta": PREGUNTA, **d,
             "tools_llm": [a_llm(t) for t in d["tools"]],
             "sql_directo": sql_directo(db)}
    datos["papeles"] = papeles(datos)
    SALIDA.write_text(json.dumps(datos, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(datos, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
