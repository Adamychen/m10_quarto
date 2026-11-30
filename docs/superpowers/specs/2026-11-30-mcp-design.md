# Animación de MCP (02d) — diseño

## Intención

Acompaña a la demo Shinylive `demos/mcp.qmd`, que ya cubre el N × M frente a N + M y deja recorrer los mensajes uno a uno, y continúa la animación de tool calling de 02e (`animaciones/agente_tool_calling.py`), que cuenta que el LLM solo escribe JSON y que tu código ejecuta. Esta animación cuenta lo que no enseña ninguna de las dos: qué cambia cuando las herramientas salen de tu código y viven en otro proceso que se anuncia solo.

Idea que debe quedar: MCP no da poderes nuevos al LLM, que ni siquiera sabe que MCP existe. Lo que cambia es dónde viven las herramientas. Antes eran funciones dentro de tu app; ahora están en un servidor aparte. El cliente le pregunta qué sabe hacer (`tools/list`), traduce esa lista al formato de herramientas del LLM y le reenvía cada petición (`tools/call`). Por eso un mismo servidor sirve a cualquier app, y por eso la seguridad tiene que estar en el servidor.

Va en `bloque2/02d-mcp.qmd`, dentro de @sec-mcp-arquitectura, justo después de @fig-mcp-arquitectura.

## Guion (≈5 min)

Pasos de la barra: Problema · Separar · Descubrir · Llamar · Enchufar · Seguridad.

0. **Portada.** «¿Cómo se enchufa una herramienta sin tocar el código del agente?»
1. **El problema.** Se parte del final de la animación de 02e: las herramientas son funciones pegadas al código de tu app (misma estética: conversación a la izquierda, LLM, runtime). Si otra app (Cursor, Claude Desktop) quiere usarlas, tiene que volver a escribirlas. Basta un guiño de pocos segundos al N × M, porque la demo ya lo desarrolla.
2. **Separar.** Las funciones salen de la app y se meten en una caja aparte, «Servidor MCP · Chinook», con tres cajones: Tools, Resources y Prompts (@tbl-mcp-primitivas). Entre la app (que pasa a llamarse cliente MCP) y el servidor aparece un cable con la etiqueta stdio: el cliente lanza el servidor como subproceso y hablan por stdin/stdout (@tbl-mcp-transportes).
3. **Descubrir.** Por el cable viajan papeles JSON-RPC: `initialize` (vuelven el nombre y las capacidades del servidor) y después `tools/list`. Vuelven los esquemas reales de `consultar_sql`, `cliente_por_id` y `resumen_album`. El cliente los traduce al formato de herramientas del LLM. Momento clave, que hay que remarcar en pantalla: el LLM recibe exactamente lo mismo que en 02e. El cable se queda fuera de su vista.
4. **Llamar.** Pregunta: «¿Quién es el cliente 1 y cuánto ha gastado?»
   - El LLM escribe su petición `cliente_por_id(id_cliente=1)`, como en 02e.
   - El cliente la envuelve en `tools/call` y la manda por el cable.
   - El servidor consulta Chinook en solo lectura.
   - El resultado vuelve por el cable, entra en la conversación como un mensaje más y el LLM responde con el nombre y el gasto real.
5. **Enchufar.** Una segunda app se conecta al mismo servidor sin cambiar nada (segundo cable). Luego se añade un segundo servidor (CSV) y sus herramientas aparecen en la lista que ve el LLM sin tocar el código del agente. Un contador de integraciones muestra N + M.
6. **Seguridad.** El LLM pide `consultar_sql("DROP TABLE Customer")`. El papel viaja por el cable y el sanitizador del servidor lo para; además, la conexión es de solo lectura (dos barreras, como en el callout «Defensa en profundidad» del HPD 4). Segunda idea: lo que un servidor declara (nombres, descripciones) llega tal cual al modelo, así que un servidor ajeno es código y texto de terceros. Sirve de puente a @sec-mcp-seguridad y al HPD 4.
7. **Cierre.** «El LLM sigue pidiendo; MCP solo decide dónde vive quien ejecuta.»

## Real e ilustración

- **Reales** (scripts/build_mcp_anim_data.py → animaciones/datos_mcp.json):
  - Un servidor FastMCP mínimo con las tres tools y los mismos esquemas que usa `demos/mcp.qmd` (los del HPD 4), sobre Chinook abierto con `mode=ro`.
  - Se ejecuta con el cliente en memoria de `fastmcp` (3.3.1 en el venv) y se guardan la respuesta de `initialize`, la de `tools/list`, la petición y la respuesta de `tools/call` para el cliente 1 y el error del sanitizador ante `DROP TABLE Customer`.
  - El gasto real del cliente 1 se obtiene con un SQL directo para contrastarlo.
  - Chinook se descarga con la misma URL y la misma caché que el HPD 4.
- **Ilustración:** la disposición de cajas y cables, la segunda app, el servidor CSV (sus herramientas son ficticias) y la respuesta final del LLM, redactada con el dato real.
- **Simplificación declarada en el pie:** se muestran los papeles JSON-RPC recortados a los campos relevantes. Se omiten `notifications/initialized` y la cabecera completa de `jsonrpc`/`id` cuando no aporta nada.

## Restricciones

- API de `comun.py` / `EscenaConProgreso`, narración edge-tts (nunca voz clonada).
- Reutilizar a propósito la estética de `agente_tool_calling.py` (papeles JSON en monoespaciada, colores de la paleta) para que lo único nuevo sea el cable y la caja de al lado.
- Colores según la paleta del sitio: cliente y LLM en azul, servidor y herramientas en naranja, papeles en amarillo, éxito en verde y bloqueo en rojo.
- Vídeo en `images/02d-mcp.mp4`, render `-qm`, incrustado con `{=html}` dentro de `::: {#fig-mcp-animacion}`, con un pie que separa lo real de la ilustración. Copiar el vídeo al `images/` del checkout principal si se renderiza en un worktree.
- Tests en `tests/test_mcp.py` sobre los datos:
  - están las tres tools, con su `inputSchema`;
  - el resultado de `tools/call` coincide con el SQL directo;
  - el `DROP` aparece como bloqueado;
  - los textos caben en la anchura de los papeles.
