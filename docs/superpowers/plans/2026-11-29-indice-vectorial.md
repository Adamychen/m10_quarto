# Animación del índice vectorial — plan de implementación

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Una animación Manim narrada (`IndiceVectorial`) que recorre búsqueda exacta → IVF → HNSW con el mismo fallo y la misma perilla en ambos índices, y la tabla real del benchmark de 01d, incrustada en `bloque1/01d-vectordb.qmd`.

**Architecture:** Tres piezas separadas. (1) Un script de datos reales (cosenos del FAQ + benchmark FAISS) que escribe un JSON. (2) Un módulo de geometría puro numpy con el dibujo 2D diseñado a mano y las búsquedas IVF/HNSW de juguete: los fallos que se ven en pantalla **se calculan** con estas funciones, no se escriben a mano. Los tests fijan que el dibujo cuenta la historia del guion. (3) La escena Manim, que solo dibuja lo que devuelven (1) y (2).

**Tech Stack:** Python 3.14 (`.venv`), Manim CE 0.22, numpy, sentence-transformers, faiss 1.14, pytest 9.

**Spec:** `docs/superpowers/specs/2026-11-29-indice-vectorial-design.md`

## Global Constraints

- Consulta literal: «¿Cuánto cobran por enviar dinero al extranjero?».
- Modelo: `paraphrase-multilingual-MiniLM-L12-v2`, embeddings normalizados.
- FAQ: las 14 frases de `bloque1/01d-vectordb.qmd` (líneas 56-71), en ese orden. Índices clave: **3** = SEPA 0,50 €, **4** = transferencias internacionales 2 % (respuesta correcta), **6** = IBAN.
- Benchmark: mismo código y valores que el capítulo (`N, d, C = 200_000, 128, 300`, ruido 1.1, semilla 0, 200 consultas, `k = 10`, IVF `nlist=512` con `nprobe` 1/4/16, HNSW `M=16`, `efConstruction=64`, `efSearch` 4/16/64/256, `KMP_DUPLICATE_LIB_OK=TRUE`, `OMP_NUM_THREADS=1`).
- Estilo: `EscenaConProgreso` de `animaciones/ejemplo.py` sobre `EscenaExplicada` de `animaciones/comun.py`; `portada()` al inicio y `cierre()` al final; paleta `FOCO/PROC/CLARO/OK/RIESGO/SUAVE/TINTA`; pies de dos líneas como máximo.
- Todo lo que sea geometría inventada lleva en pantalla la etiqueta «ilustración».
- Los ms se presentan como orientativos («en un portátil»); el recall, como medido.
- Vídeo final: `images/01d-indice-vectorial.mp4`, render `-qm` (720p30), como el resto.
- Textos de pantalla y pies en español de España, sin anglicismos innecesarios. `nprobe` y `efSearch` se escriben en código (monoespaciada) y se nombran tal cual.
- Ningún commit sin que Adam lo pida: los cambios se dejan en el árbol de trabajo y el commit es la última tarea.

## Review Focus

1. **El top-1 real no es la frase 4.** Si el modelo no pone la de transferencias internacionales primera para la consulta, todo el guion se cae. El script debe abortar con un mensaje claro (test en la tarea 1).
2. **El dibujo contradice los datos reales.** El top-3 por distancia en 2D tiene que coincidir, en orden, con el top-3 por coseno real (test en la tarea 2).
3. **El fallo de HNSW no ocurre en realidad con la geometría.** Con `ef=1` la búsqueda tiene que acabar en 3 (SEPA) y con `ef` mayor en 4. Si alguien retoca coordenadas, los tests deben romperse (tarea 2).
4. **Las comparaciones de IVF/HNSW no son menores que las del exacto.** El mensaje de la animación es «mirar menos»: hay que fijar con tests que los contadores son menores que `n` (tarea 2).
5. **Pies que desbordan o no se oyen bien.** Más de dos líneas o fórmulas leídas tal cual («O(n)», «×», «4 B»). Hay que usar `voz=` para la locución y revisarlo en el render de baja calidad (tarea 3).

---

### Task 1: Datos reales (cosenos + benchmark)

**Files:**
- Create: `scripts/build_vectordb_anim_data.py`
- Create (generado): `animaciones/datos_vectordb.json`
- Test: `tests/test_indice_vectorial.py`

**Interfaces:**
- Produces: `animaciones/datos_vectordb.json` con esta forma:
  ```json
  {"modelo": str, "consulta": str,
   "faq": [{"tema": str, "texto": str, "cos": float}],   // 14, orden del capítulo
   "top": [int, int, int],                                // índices por coseno desc.
   "benchmark": {"n": 200000, "d": 128, "k": 10,
                 "exacto": {"ms": float, "recall": 1.0, "mb": float},
                 "ivf":  [{"nprobe": int, "ms": float, "recall": float}],
                 "hnsw": [{"ef": int, "ms": float, "recall": float}],
                 "construccion_hnsw_s": float}}
  ```
- Produces: `cargar_datos() -> dict` en `animaciones/geometria_vectordb.py` (se crea aquí, con solo esta función; la tarea 2 lo amplía).

- [ ] **Step 1: Write the failing test** en `tests/test_indice_vectorial.py`:

```python
def test_datos_reales():
    D = cargar_datos()
    assert D["consulta"] == "¿Cuánto cobran por enviar dinero al extranjero?"
    assert len(D["faq"]) == 14
    assert D["top"][0] == 4                      # transferencias internacionales
    cos = [f["cos"] for f in D["faq"]]
    assert D["top"] == sorted(range(14), key=lambda i: -cos[i])[:3]
    b = D["benchmark"]
    assert [r["nprobe"] for r in b["ivf"]] == [1, 4, 16]
    assert [r["ef"] for r in b["hnsw"]] == [4, 16, 64, 256]
    rec = [r["recall"] for r in b["hnsw"]]
    assert rec == sorted(rec) and rec[-1] > rec[0]   # la perilla compra recall
```

(Importa con `sys.path.insert(0, "animaciones")` al principio del fichero de tests.)

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_indice_vectorial.py -v`
Expected: FAIL (no existe `geometria_vectordb` ni el JSON).

- [ ] **Step 3: Implement `scripts/build_vectordb_anim_data.py`** siguiendo el patrón y el docstring de `scripts/build_embedding_anim_data.py`. Copia literal del FAQ y del bloque de benchmark del capítulo. Si `top[0] != 4`, `sys.exit` con un mensaje que diga el top-3 obtenido. Redondea cosenos a 3 decimales, ms a 2 y recall a 2. Crea `animaciones/geometria_vectordb.py` con `cargar_datos()`, que lee el JSON junto al módulo.

- [ ] **Step 4: Generate and test**

Run: `.venv/bin/python scripts/build_vectordb_anim_data.py && .venv/bin/python -m pytest tests/test_indice_vectorial.py -v`
Expected: el script imprime el top-3 y la tabla del benchmark; `test_datos_reales` PASS.

---

### Task 2: Geometría 2D y búsquedas de juguete

**Files:**
- Modify: `animaciones/geometria_vectordb.py`
- Test: `tests/test_indice_vectorial.py`

**Interfaces:**
- Consumes: `cargar_datos()` (tarea 1).
- Produces (todo en `geometria_vectordb.py`, numpy, sin Manim):
  - `PUNTOS: np.ndarray` de forma `(n, 2)`. Las filas 0-13 son el FAQ en el orden del capítulo y las filas ≥ 14 son relleno sin texto (n entre 30 y 45). Coordenadas en unidades de Manim, dentro de `x ∈ [-6, 6]`, `y ∈ [-2.6, 2.6]`.
  - `CONSULTA: np.ndarray` `(2,)`.
  - `CENTROIDES: np.ndarray` `(c, 2)`, con c entre 4 y 6; `celda(i) -> int` = centroide más cercano al punto i.
  - `CAPAS: list[dict[int, list[int]]]`: `CAPAS[0]` tiene todos los nodos y `CAPAS[-1]` es la capa superior (2-3 nodos). Cada dict es nodo → vecinos (lista simétrica). `ENTRADA: int` es el nodo de entrada en la capa superior.
  - `knn(q, k) -> list[int]`: los k índices más cercanos por L2 entre **todos** los puntos.
  - `ivf(q, nprobe) -> Busqueda`
  - `hnsw(q, ef) -> Busqueda`
  - `@dataclass Busqueda: encontrado: int; comparaciones: int; visitados: list[int]; camino: list[tuple[int, int]]`. En `camino`, cada par es `(capa, nodo)` en orden de salto y queda vacío para IVF. En `visitados` van, en orden, los puntos con los que se comparó, para que la escena los encienda.

- [ ] **Step 1: Write the failing tests**

```python
def test_dibujo_coincide_con_coseno_real():
    assert knn(CONSULTA, 3) == cargar_datos()["top"]

def test_relleno_no_gana():
    assert knn(CONSULTA, 1)[0] < 14

def test_ivf_falla_en_la_frontera_y_nprobe_lo_arregla():
    a, b = ivf(CONSULTA, 1), ivf(CONSULTA, 2)
    assert a.encontrado != 4 and a.encontrado < 14
    assert b.encontrado == 4
    assert a.comparaciones < b.comparaciones < len(PUNTOS)
    assert celda(4) != celda(a.encontrado)       # el bueno está en la celda vecina

def test_hnsw_se_atasca_y_ef_lo_arregla():
    a, b = hnsw(CONSULTA, 1), hnsw(CONSULTA, 4)
    assert a.encontrado == 3                     # SEPA, con total seguridad
    assert b.encontrado == 4
    assert a.comparaciones < b.comparaciones < len(PUNTOS)
    assert [c for c, _ in a.camino] == sorted([c for c, _ in a.camino], reverse=True)

def test_grafo_simetrico_y_capas_anidadas():
    for capa in CAPAS:
        for u, vs in capa.items():
            assert all(u in capa[v] for v in vs)
    for sup, inf in zip(CAPAS[1:], CAPAS[:-1]):
        assert set(sup) <= set(inf)
    assert set(CAPAS[0]) == set(range(len(PUNTOS)))
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_indice_vectorial.py -v`
Expected: los 5 tests nuevos FAIL (nombres no definidos).

- [ ] **Step 3: Implement las búsquedas** en `geometria_vectordb.py`:
  - `ivf`: compara con todos los centroides (cuentan como comparaciones), toma los `nprobe` más cercanos y compara con los puntos de esas celdas.
  - `hnsw`: algoritmo estándar de Malkov y Yashunin (2018) simplificado. En cada capa superior hace búsqueda voraz con ef = 1 desde la entrada y baja con el mejor. En la capa 0 hace búsqueda en haz con lista de candidatos de tamaño `ef`. Cada distancia calculada suma una comparación.

- [ ] **Step 4: Diseñar `PUNTOS`, `CONSULTA`, `CENTROIDES` y `CAPAS` a mano** hasta que pasen los tests. Coloca los temas del FAQ en zonas coherentes: transferencias juntas, errores juntos, etc. El mínimo local de HNSW consiste en que el vecino 3 (SEPA) no tenga en la capa 0 ningún vecino más cercano a la consulta que él mismo, y en que el 4 solo sea alcanzable a través de un nodo peor que 3.

- [ ] **Step 5: Run tests**

Run: `.venv/bin/python -m pytest tests/test_indice_vectorial.py -v`
Expected: 6 PASS.

---

### Task 3: Escena `IndiceVectorial`

**Files:**
- Create: `animaciones/indice_vectorial.py`

**Interfaces:**
- Consumes: `cargar_datos`, `PUNTOS`, `CONSULTA`, `CENTROIDES`, `celda`, `CAPAS`, `ENTRADA`, `knn`, `ivf`, `hnsw`, `Busqueda` (tarea 2); `EscenaConProgreso` (`animaciones/ejemplo.py`); `from comun import *`.
- Produces: `class IndiceVectorial(EscenaConProgreso)`, con `PASOS = [r"\text{Exacto}", r"\text{IVF}", r"\text{HNSW}", r"\text{Se mide}"]`.

- [ ] **Step 1: Escribe el docstring del módulo** con el mismo formato que `animaciones/rag.py`: para qué capítulo es, las partes, qué es real y qué es ilustración, y la línea de render `.venv/bin/manim -qm animaciones/indice_vectorial.py IndiceVectorial`.

- [ ] **Step 2: `construct()`**:
  - `portada("El índice vectorial", "¿Cómo se busca entre millones de vectores?", "Bloque 1 · Bases de datos vectoriales")`
  - `contenido()`
  - `cierre("Un índice rápido mira solo una parte.\nSu perilla cambia velocidad por exactitud, y eso se mide.", sigue="chunking")`

- [ ] **Step 3: Implementa un método por parte del guion**, en este orden: `exacto()`, `ivf_parte()`, `hnsw_parte()`, `se_mide()`, cada uno precedido de `self.paso(k)`. El contenido sale del guion del spec (sección «Guion», partes 1-4). Las reglas que no se deducen del spec son estas:
  - Un contador fijo arriba a la derecha («comparaciones: N») que cuenta durante las búsquedas a partir de `Busqueda.comparaciones` y `len(visitados)`.
  - La etiqueta «ilustración» aparece en `SUAVE` mientras haya geometría 2D en pantalla.
  - Los puntos del FAQ llevan la frase abreviada solo cuando importan: el top-3, el devuelto por error y la respuesta correcta. El resto de puntos no lleva texto.
  - En el zoom de la parte 1, los puntos extra son decorativos (nube aleatoria con semilla fija). Las cifras de memoria se calculan en el código: `10_000_000 * 384 * 4 / 1e9`.
  - En la parte 4, la tabla se construye desde `cargar_datos()["benchmark"]` y resalta la fila con el mejor recall por debajo de 1 ms. Si ninguna baja de 1 ms, resalta la de menor ms con recall ≥ 0,9.
  - Usa `voz=` en los pies donde haya símbolos: «O(n)» se lee «orden n», «×» se lee «por» y «4 B» se lee «cuatro bytes».

- [ ] **Step 4: Render rápido sin voz**

Run: `VOZ=0 .venv/bin/manim -ql animaciones/indice_vectorial.py IndiceVectorial`
Expected: termina sin error y genera `media/videos/indice_vectorial/480p15/IndiceVectorial.mp4`. Revisa fotogramas (`ffmpeg -ss <t> -frames:v 1`) en cada parte: no hay solapes de texto, ningún pie pasa de dos líneas y el contador y la etiqueta «ilustración» son visibles.

- [ ] **Step 5: Render final con voz**

Run: `.venv/bin/manim -qm animaciones/indice_vectorial.py IndiceVectorial && cp media/videos/indice_vectorial/720p30/IndiceVectorial.mp4 images/01d-indice-vectorial.mp4`
Expected: el mp4 existe y `ffprobe` da 1280x720 y una duración de entre 4 y 7 min. Si `VOZ_CLON_PYTHON`/`VOZ_CLON_REF` no están definidas, avisa a Adam antes del render final, porque las demás animaciones usan la voz clonada.

---

### Task 4: Incrustar en el capítulo y cerrar

**Files:**
- Modify: `bloque1/01d-vectordb.qmd`, tras la lista «Los dos índices ANN más usados» (después de la viñeta de HNSW, antes de `#### El compromiso se mide, no se supone`).
- Modify: `AGENTS.md` solo si lista animaciones (comprobar; si no las lista, no tocar).

**Interfaces:**
- Consumes: `images/01d-indice-vectorial.mp4` (tarea 3).

- [ ] **Step 1: Inserta el bloque** con el mismo formato que `bloque1/01c-embeddings.qmd:242-251`: `::: {#fig-indice-vectorial-animacion}`, `{=html}` `<video>` con `src="../images/01d-indice-vectorial.mp4"` y un pie que diga lo siguiente. Los cosenos del FAQ son reales (`paraphrase-multilingual-MiniLM-L12-v2`). La posición 2D de los puntos, las celdas y el grafo son una ilustración diseñada a mano y coherente con esos cosenos. La tabla final es el benchmark de esta página, generado con `scripts/build_vectordb_anim_data.py`.

- [ ] **Step 2: Render de la página**

Run: `QUARTO_PYTHON=.venv/bin/python3 quarto render bloque1/01d-vectordb.qmd`
Expected: sin errores ni avisos de cross-ref. En `_site/bloque1/01d-vectordb.html` aparece el `<video>` con la ruta correcta.

- [ ] **Step 3: Suite completa**

Run: `.venv/bin/python -m pytest tests/test_indice_vectorial.py -v`
Expected: 6 PASS.

- [ ] **Step 4: Commit (solo cuando Adam lo pida)**

```bash
git add scripts/build_vectordb_anim_data.py animaciones/geometria_vectordb.py animaciones/datos_vectordb.json animaciones/indice_vectorial.py tests/test_indice_vectorial.py images/01d-indice-vectorial.mp4 bloque1/01d-vectordb.qmd docs/superpowers/
git commit -m "feat(animaciones): índice vectorial (01d): exacto, IVF y HNSW"
```
