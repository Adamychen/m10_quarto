# Animación del índice vectorial (01d) — diseño

## Intención

El módulo tiene dos partes con un mismo hilo: la teoría va en animaciones Manim narradas y la práctica en demos Shinylive. Esta animación cubre el primer hueco del tramo «Cómo encuentra información» del Bloque 1 y va antes de chunking y RAG.

Idea que debe quedar: buscar rápido entre millones de vectores consiste en elegir qué parte se mira. El riesgo es que el vecino correcto quede fuera de esa parte, y cada índice tiene una perilla que cambia velocidad por exactitud. Ese compromiso se mide, no se supone.

Va en `bloque1/01d-vectordb.qmd`, entre @sec-knn-vs-ann y @sec-hnsw (o justo después de @sec-hnsw; lo decide quien lo construya).

## Objetivos

- Que se vea por qué la búsqueda exacta es O(n) y cuándo deja de bastar.
- Que se entiendan **IVF** (celdas + `nprobe`) y **HNSW** (grafo por capas + búsqueda voraz + `efSearch`) como dos maneras de mirar menos.
- Que se vea el **mismo fallo** en los dos (el vecino correcto se queda fuera) y el **mismo arreglo** (subir la perilla).
- Cerrar con los números reales del benchmark del capítulo.

## Lo que no entra

- Métricas de similitud y normalización: el capítulo ya lo trata con código.
- Cómo se construye el grafo HNSW (sorteo de capas, inserción). Basta una línea de pie: «construir el índice también cuesta».
- PQ / cuantización: será otra animación, con la pregunta «no me cabe en memoria».
- LSH, Chroma, FAISS como productos.

## Anti-objetivos

- Que parezca que hay un índice mejor que los demás.
- Hacer pasar geometría inventada por datos reales: lo que sea ilustración lleva la etiqueta, igual que en atención 1.

## Enfoques considerados

1. **Solo HNSW.** Una idea limpia, pero deja fuera IVF, que el capítulo también explica y mide. Descartado.
2. **Serie de dos (Exacto + IVF / HNSW).** Vídeos más cortos, pero el paralelismo entre los dos fallos, que es lo mejor de la animación, se pierde. Descartado.
3. **Una animación Exacto → IVF → HNSW** con fallo y perilla paralelos. **Elegido por Adam.**

## Guion

Hilo con el resto de animaciones: FAQ del banco de 01c/01d, modelo `paraphrase-multilingual-MiniLM-L12-v2`. Consulta: «¿Cuánto cobran por enviar dinero al extranjero?»; respuesta correcta: «Las transferencias internacionales tienen una comisión del 2 % del importe».

0. **Portada.** Con 14 frases, comparar con todas es instantáneo. ¿Y con 10 millones?
1. **Exacto.** Las 14 frases como puntos en 2D (proyección ilustrativa). Llega la consulta, salen 14 líneas, se encienden las 3 más cercanas (cosenos reales) y el contador marca 14 comparaciones. La cámara se aleja: 14 → 10 000 → 10 M puntos, el contador crece en proporción y aparece la nota 10 M × 384 × 4 B ≈ 15 GB. Mensaje: O(n); hasta cientos de miles de vectores basta.
2. **IVF.** El espacio se divide en celdas, cada una con su centroide. La consulta solo se compara con los centroides y luego con los puntos de la celda ganadora, y el contador baja mucho. **Fallo:** la consulta cae junto a una frontera y la respuesta correcta está en la celda vecina; con `nprobe=1` devuelve otra frase. **Arreglo:** `nprobe=2` también mira la celda vecina y acierta, a cambio de más comparaciones.
3. **HNSW.** Grafo de vecinos. Búsqueda voraz: se entra por un nodo, se salta al vecino más cercano a la consulta y se para cuando nadie mejora. Desde lejos hacen falta muchos saltos, de ahí las capas (autopista → carretera → calle). **Fallo:** con `efSearch` bajo se atasca en un mínimo local y devuelve «comisión SEPA 0,50 €» con total seguridad. **Arreglo:** con `efSearch` más alto la lista de candidatos es más ancha y acierta.
4. **Se mide.** Tabla del benchmark del capítulo (200 000 vectores sintéticos): exacto, IVF con `nprobe` 1/4/16 y HNSW con `efSearch` 4/16/64/256, con ms/consulta y recall@10. Mensaje: no hay índice mejor, hay compromiso entre velocidad y recall.
5. **Cierre.** «Qué has visto» en tres líneas y puente a chunking: el índice devuelve lo más parecido, no necesariamente lo correcto.

Duración orientativa: 5–6 min.

## Restricciones

- Estilo y API de `animaciones/comun.py`: `EscenaExplicada`, `portada()`, `pie()`, `cierre()`, papel, fuentes, paleta y locución con voz clonada.
- Datos en un script `scripts/build_vectordb_anim_data.py` que escribe `animaciones/datos_vectordb.json`, siguiendo el patrón de `build_embedding_anim_data.py`:
  - Cosenos reales de la consulta frente a las 14 frases del FAQ.
  - Benchmark reproducido con el mismo código y semilla que el capítulo. Se guardan recall y ms; los ms dependen de la máquina y se presentan como orientativos.
- Vídeo en `images/01d-indice-vectorial.mp4`, incrustado con el bloque `{=html}` `<video>` dentro de `::: {#fig-...}` y un pie que diga qué es real y qué ilustración.
- Escena `IndiceVectorial` en `animaciones/indice_vectorial.py`, con docstring de render como las demás.

## Para quien lo construya

- La geometría 2D de las partes 1–3 (posición de los puntos, celdas, grafo, el mínimo local) es ilustración diseñada a mano, coherente con los cosenos reales (el top-3 real debe ser el top-3 en el dibujo). Los puntos extra que rellenan las celdas y el grafo son de relleno y no llevan texto.
- Qué frase devuelve el IVF fallido (cualquier vecina plausible, p. ej. el IBAN).
- Colocación exacta en el capítulo y el texto del pie de figura.
- Si 5–6 min se queda largo, se recorta primero el zoom de la parte 1.
