# AGENTS — Módulo 10: IA Generativa para Data Science

## Estructura del proyecto

```
m10_quarto/
├── _quarto.yml                  # Configuración del sitio (sidebar, grid, tema)
├── index.qmd                    # Presentación
├── about.qmd                    # Acerca de
├── mod10.md                     # Guía docente pública del módulo
├── bloque1/                     # Fundamentos: Transformers, LLM, embeddings, vector DB
│   ├── 00-panorama.qmd          # Panorama histórico: representaciones y embeddings
│   ├── 01-fundamentos.qmd      # Índice del bloque
│   ├── 01a-transformer.qmd      # Arquitectura Transformer
│   ├── 01b-llms.qmd             # LLM e inferencia
│   ├── 01c-embeddings.qmd       # Modelos de embeddings
│   ├── 01d-vectordb.qmd         # Bases de datos vectoriales
│   ├── 01e-recuperacion.qmd     # Chunking, BM25, búsqueda híbrida y métricas
│   └── hpd1-embeddings.qmd      # HPD 1 — Taller: Pipeline de embeddings
├── bloque2/                     # Orquestación: prompt, frameworks, MCP, agentes
│   ├── 02-orquestacion.qmd      # Índice del bloque
│   ├── 02a-prompt-engineering.qmd
│   ├── 02b-langchain.qmd
│   ├── 02c-llamaindex.qmd
│   ├── 02d-mcp.qmd
│   ├── 02e-agentes.qmd
│   ├── 02f-patrones-agentes.qmd       # Patrones de diseño de agentes
│   ├── hpd2-agente-tool-calling.qmd   # HPD 2
│   ├── hpd3-workflows-langgraph.qmd   # HPD 3 — Taller: Workflows y agentes con LangGraph (no evaluable)
│   └── hpd4-servidor-mcp.qmd          # HPD 4 — Taller: Servidor MCP
├── bloque3/                     # Aplicaciones: RAG, datos sintéticos, fine-tuning
│   ├── 03-aplicaciones.qmd      # Índice del bloque
│   ├── 03a-datos-sinteticos.qmd
│   ├── 03b-rag-avanzado.qmd
│   ├── 03c-previo-cabezas.qmd   # Previo: cabezas de salida, SFT, PPO y DPO
│   └── 03c-fine-tuning.qmd
├── bloque4/                     # Despliegue y gobernanza (CE-6)
│   ├── 04-gobernanza.qmd        # Índice del bloque
│   ├── 04a-evaluacion.qmd       # Métricas + LLM-as-judge + frameworks
│   ├── 04b-alucinaciones.qmd    # Taxonomía + grounding + citation
│   ├── 04c-privacidad.qmd       # PII + datos sintéticos + DP
│   ├── 04d-sesgo.qmd            # Tipos + auditoría de sesgo
│   ├── 04e-documentacion.qmd    # Model Card + System Card
│   └── 04f-despliegue.qmd       # On-prem + observabilidad + caching
├── evaluables/                  # Ejercicios HPD y proyecto final (6 ficheros)
│   ├── hpd1-entregable.qmd          # HPD 1 — Ejercicios: Pipeline de embeddings (no evaluable)
│   ├── hpd2-entregable.qmd          # HPD 2 — Ejercicios: Agente analítico con Tool Calling (no evaluable)
│   ├── hpd4-entregable.qmd          # HPD 4 — Ejercicios: Servidor MCP (no evaluable)
│   ├── hpd5-rag-mixto.qmd           # HPD 5 — Taller: RAG mixto (no evaluable)
│   ├── hpd5-entregable.qmd          # HPD 5 — Ejercicios: RAG con evaluación (no evaluable)
│   └── proyecto-final.qmd           # Proyecto final (única actividad evaluable)
├── 06-herramientas.qmd          # Herramientas y stack recomendado
├── 07-bibliografia.qmd          # Bibliografía y recursos
├── images/                      # Imágenes del sitio
│   ├── diagrama_transformer_original.webp
│   ├── logo_cfp.png
│   ├── multi-head-attention.webp
│   └── sbert_figure_2.png
├── includes/
│   ├── footer.html              # Pie de página
│   ├── mermaid-init.js          # Tema Mermaid del sitio (paleta Python + semánticos)
│   └── setup_keys.py            # Fuente única de la lógica de carga de LLM_API_KEY
├── styles.css                   # Estilos CSS personalizados
├── requirements.txt             # Dependencias Python fijadas
├── generate_notebooks.sh        # Genera .ipynb desde .qmd
├── scripts/
│   └── sync_setup_keys.py       # Pre-render: inyecta setup_keys.py en los .qmd
└── AGENTS.md                    # Este archivo
```

## Sidebar del sitio

| Sección | Páginas |
|---|---|
| **Inicio** | `index.qmd` (Presentación), `about.qmd` (Acerca de), `mod10.md` (Guía docente) |
| **Bloque 1 — Fundamentos** | `bloque1/00-panorama.qmd` (Panorama histórico), `bloque1/01-fundamentos.qmd`, `01a-transformer.qmd`, `01b-llms.qmd`, `01c-embeddings.qmd`, `01d-vectordb.qmd`, `01e-recuperacion.qmd`, `bloque1/hpd1-embeddings.qmd`, `evaluables/hpd1-entregable.qmd` |
| **Bloque 2 — Orquestación** | `bloque2/02-orquestacion.qmd`, `02a-prompt-engineering.qmd`, `02b-langchain.qmd`, `02c-llamaindex.qmd`, `02d-mcp.qmd`, `02e-agentes.qmd`, `02f-patrones-agentes.qmd`, `bloque2/hpd2-agente-tool-calling.qmd`, `evaluables/hpd2-entregable.qmd`, `bloque2/hpd3-workflows-langgraph.qmd`, `bloque2/hpd4-servidor-mcp.qmd`, `evaluables/hpd4-entregable.qmd` |
| **Bloque 3 — Aplicaciones** | `bloque3/03-aplicaciones.qmd`, `03b-rag-avanzado.qmd`, `03a-datos-sinteticos.qmd`, `03c-previo-cabezas.qmd`, `03c-fine-tuning.qmd`, `evaluables/hpd5-rag-mixto.qmd`, `evaluables/hpd5-entregable.qmd` |
| **Bloque 4 — Gobernanza** | `bloque4/04-gobernanza.qmd`, `04a-evaluacion.qmd`, `04b-alucinaciones.qmd`, `04c-privacidad.qmd`, `04d-sesgo.qmd`, `04e-documentacion.qmd`, `04f-despliegue.qmd` |
| **Proyecto final** | `evaluables/proyecto-final.qmd` |
| **Recursos** | `06-herramientas.qmd`, `07-bibliografia.qmd` |

> La fuente de verdad del sidebar es `_quarto.yml` (líneas 12-99). Si este fichero y `_quarto.yml` divergen, prioriza `_quarto.yml`.

## Requisitos

- Python 3.11+
- [Quarto](https://quarto.org/docs/get-started/) 1.6+

## Cómo renderizar

```bash
# Instalar dependencias
pip install -r requirements.txt

# Renderizar sitio (usa QUARTO_PYTHON para usar el venv)
QUARTO_PYTHON=.venv/bin/python3 quarto render

# Ver en local
QUARTO_PYTHON=.venv/bin/python3 quarto preview
```

## Bibliografía (`references.bib`)

Todas las referencias del módulo (papers, Model/System Cards, documentación de herramientas) se centralizan en `references.bib` (raíz del proyecto), en formato BibTeX. La página [07-bibliografia.qmd](07-bibliografia.qmd) los muestra todos con `nocite: | @*`; cada `.qmd` adicional muestra solo las entradas que cita, gracias al heading `# References` que Quarto auto-rellena.

### Configuración global (`_quarto.yml`)

```yaml
project:
  type: website
  bibliography: references.bib
  csl: apa
  ...
```

`csl: apa` aprovecha el estilo APA 7th edition empaquetado con Pandoc; no requiere descargar el CSL.

### Convención de claves

- **kebab-case** descriptivo, sin tildes: `vaswani2017attention`, `lewis2020rag`, `mitchell2019modelcards`.
- Patrón general: `apellidoYYYYprimeraPalabra` para papers; `proveedorYYYYproducto` para Model/System Cards; nombre-del-framework para software (`huggingface_hub`, `langchain`, `mcp`).
- Para preprints arXiv, incluir `eprint = {XXXX.XXXXX}` y `archivePrefix = {arXiv}` para que Pandoc genere el enlace.
- Para Model/System Cards y docs web, usar `@misc` con `howpublished`, `url` y `urldate = {YYYY-MM-DD}` (formato ISO).

### Citar en `.qmd`

| Forma | Resultado en APA |
|---|---|
| `[@vaswani2017attention]` | (Vaswani et al., 2017) |
| `@vaswani2017attention` | Vaswani et al. (2017) |
| `[-@vaswani2017attention]` | 2017 (sin autor) — útil en "sección X (Smith, -@smith2020)" |
| `[@karpukhin2020dpr; @lewis2020rag]` | (Karpukhin et al., 2020; Lewis et al., 2020) |

En las listas de "Lecturas recomendadas" usar la forma con guión para que Pandoc renderice la entrada bibliográfica completa: `- @vaswani2017attention` (sin paréntesis).

### Añadir una nueva referencia

1. Editar `references.bib` y añadir la entrada con la clave apropiada.
2. Citarla en el `.qmd` con `@clave` o `[@clave]`.
3. Verificar con `quarto render` que la entrada aparece al final de la página.

Para una página que necesite mostrar todas las entradas (como la página principal de bibliografía), añadir `nocite: | @*` al frontmatter y un `# References` al final.

## Generar notebooks para Colab

Los `.ipynb` que se enlazan desde los badges "Open in Colab" se generan desde los `.qmd` con `engine: jupyter`:

```bash
./generate_notebooks.sh
```

Esto descubre automáticamente todos los `.qmd` con `engine: jupyter` en `bloque1/..4/` y `evaluables/`, y produce los `.ipynb` correspondientes en `notebooks/` (preservando la estructura de carpetas).

El script elimina antes y después de cada render los intermediarios temporales de Quarto (`*.quarto_ipynb*`). Estos archivos no deben versionarse ni utilizarse como fuente de notebooks.

## API key centralizada (Llamus)

Todos los notebooks que usan Llamus comparten una única lógica de carga de la API key, centralizada en `includes/setup_keys.py`. La fuente de verdad es un solo archivo; los `.qmd` consumen un marcador y un pre-render lo expande.

### Orden de resolución de `LLM_API_KEY`

1. `.env` local (cargado con `python-dotenv`).
2. `os.environ` ya configurado externamente.
3. **Google Colab userdata:** secret `LLAMUS_API_KEY` (preferente) o `LLM_API_KEY`.

### Cómo se inyecta en los `.qmd`

1. El `.qmd` contiene el marcador `"""
Setup compartido para la API key de Llamus en todos los notebooks.
Inyectado en cada .qmd/.ipynb vía scripts/sync_setup_keys.py (pre-render).

Orden de resolución:
  1. .env local (python-dotenv)
  2. os.environ ya configurado externamente
  3. Google Colab userdata: secret "LLAMUS_API_KEY" (preferente) o "LLM_API_KEY"

Las celdas posteriores pueden leer la clave con os.environ.get("LLM_API_KEY").
"""

import os


def _load_llm_api_key():
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    if not os.getenv("LLM_API_KEY"):
        try:
            from google.colab import userdata
            for name in ("LLAMUS_API_KEY", "LLM_API_KEY"):
                try:
                    value = userdata.get(name)
                    if value:
                        os.environ["LLM_API_KEY"] = value
                        break
                except Exception:
                    continue
        except ImportError:
            pass


_load_llm_api_key()

if os.getenv("LLM_API_KEY"):
    print("✓ LLM_API_KEY cargada.")
else:
    print("⚠️  LLM_API_KEY no encontrada.")
    print("    • Local: crea un archivo .env con LLM_API_KEY=tu_clave")
    print("    • Colab: añade un Secret 🔑 con nombre 'LLAMUS_API_KEY'")
` en la celda de setup.
2. `_quarto.yml` declara `pre-render: scripts/sync_setup_keys.py`.
3. Antes de cada `quarto render`, el script reemplaza el marcador por el contenido de `includes/setup_keys.py` (in-place, idempotente).
4. Los `.ipynb` generados ya llevan el código inlinado y funcionan en Colab sin necesidad de clonar el repositorio.

### Configurar la API key en Colab

1. Abrir el icono 🔑 (Secrets) en la barra lateral izquierda.
2. "Add new secret" → nombre: `LLAMUS_API_KEY` (preferente) o `LLM_API_KEY`.
3. Pegar la clave como valor → activar "Notebook access".
4. Re-ejecutar la celda de setup.

### Configurar la API key en local

Crear un archivo `.env` en la raíz del proyecto:

```
LLM_API_KEY=tu_clave_aquí
```

### Actualizar la lógica centralizada

Si cambia el orden de resolución o el formato de los secrets:

1. Editar `includes/setup_keys.py`.
2. Re-añadir el marcador `"""
Setup compartido para la API key de Llamus en todos los notebooks.
Inyectado en cada .qmd/.ipynb vía scripts/sync_setup_keys.py (pre-render).

Orden de resolución:
  1. .env local (python-dotenv)
  2. os.environ ya configurado externamente
  3. Google Colab userdata: secret "LLAMUS_API_KEY" (preferente) o "LLM_API_KEY"

Las celdas posteriores pueden leer la clave con os.environ.get("LLM_API_KEY").
"""

import os


def _load_llm_api_key():
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    if not os.getenv("LLM_API_KEY"):
        try:
            from google.colab import userdata
            for name in ("LLAMUS_API_KEY", "LLM_API_KEY"):
                try:
                    value = userdata.get(name)
                    if value:
                        os.environ["LLM_API_KEY"] = value
                        break
                except Exception:
                    continue
        except ImportError:
            pass


_load_llm_api_key()

if os.getenv("LLM_API_KEY"):
    print("✓ LLM_API_KEY cargada.")
else:
    print("⚠️  LLM_API_KEY no encontrada.")
    print("    • Local: crea un archivo .env con LLM_API_KEY=tu_clave")
    print("    • Colab: añade un Secret 🔑 con nombre 'LLAMUS_API_KEY'")
` en los `.qmd` que lo necesiten (queda oculto tras la primera inyección; buscar con `grep -L "from dotenv" bloque*/evaluables/*.qmd`).
3. Re-ejecutar `./generate_notebooks.sh` o `quarto render`.

### Diagnóstico rápido

Si una celda con LLM devuelve 401, ejecutar en una celda aparte:

```python
import os
print("LLM_API_KEY set:", bool(os.getenv("LLM_API_KEY")))
print("Source:", "env" if "LLM_API_KEY" in os.environ else "missing")
```

## Despliegue (publicación manual con `quarto publish`)

**No hay CI/CD en este repositorio.** Los `push` a `main` no despliegan nada. La publicación se hace en local, desde la máquina del mantenedor, con la CLI de Quarto.

### Procedimiento

```bash
# 1. Renderizar (opcional, para previsualizar antes de publicar)
QUARTO_PYTHON=.venv/bin/python3 quarto preview

# 2. Publicar a GitHub Pages
quarto publish gh-pages
```

`quarto publish gh-pages`:
1. Ejecuta `quarto render` y genera `_site/`.
2. Crea (si no existe) o actualiza la rama `gh-pages` con el contenido de `_site/`.
3. Hace `git push` de esa rama al remoto.

### Configuración requerida en GitHub (una sola vez)

En **Settings → Pages** del repositorio:
- **Source:** `Deploy from a branch`
- **Branch:** `gh-pages` / `(root)`

A partir de ahí, cada `quarto publish gh-pages` actualiza la rama `gh-pages` y GitHub Pages la sirve automáticamente (sin Actions).

### Requisitos en la máquina del mantenedor

- Quarto CLI 1.6+ instalado localmente.
- `git` con permisos de push al repo (escritura sobre la rama `gh-pages`).
- No se necesita `LLM_API_KEY` en local: las celdas con `#| eval: false` se omiten en `quarto render`.

### Limpieza recomendada tras la migración

- En **Settings → Environments**, eliminar el environment `github-pages` (ya no se usa).
- Si existían ejecuciones previas de Actions, quedan en el historial pero dejan de generarse runs nuevos.

## Notas importantes

- Los `.qmd` usan `engine: jupyter` y contienen celdas Python ejecutables.
- Las celdas con `#| eval: true` se ejecutan durante `quarto render`.
- `execute: freeze: auto` en `_quarto.yml`: Quarto guarda en `_freeze/` (local, no versionado) el resultado de cada página y solo re-ejecuta las que cambian. Para forzar la re-ejecución de todo (p. ej. tras cambiar librerías o modelos): `quarto render --cache-refresh`.
- Las celdas con `#| eval: false` (típicamente las que llaman al LLM) NO se ejecutan en render; los notebooks Colab son el vehículo de ejecución real.
- La lógica de carga de `LLM_API_KEY` está centralizada en `includes/setup_keys.py` y se inyecta vía el marcador `"""
Setup compartido para la API key de Llamus en todos los notebooks.
Inyectado en cada .qmd/.ipynb vía scripts/sync_setup_keys.py (pre-render).

Orden de resolución:
  1. .env local (python-dotenv)
  2. os.environ ya configurado externamente
  3. Google Colab userdata: secret "LLAMUS_API_KEY" (preferente) o "LLM_API_KEY"

Las celdas posteriores pueden leer la clave con os.environ.get("LLM_API_KEY").
"""

import os


def _load_llm_api_key():
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    if not os.getenv("LLM_API_KEY"):
        try:
            from google.colab import userdata
            for name in ("LLAMUS_API_KEY", "LLM_API_KEY"):
                try:
                    value = userdata.get(name)
                    if value:
                        os.environ["LLM_API_KEY"] = value
                        break
                except Exception:
                    continue
        except ImportError:
            pass


_load_llm_api_key()

if os.getenv("LLM_API_KEY"):
    print("✓ LLM_API_KEY cargada.")
else:
    print("⚠️  LLM_API_KEY no encontrada.")
    print("    • Local: crea un archivo .env con LLM_API_KEY=tu_clave")
    print("    • Colab: añade un Secret 🔑 con nombre 'LLAMUS_API_KEY'")
` (pre-render automático, ver sección "API key centralizada").
- El grid del sitio está configurado en `_quarto.yml` (sidebar 260px, body 850px, margin 0px).
- Footer con créditos en todas las páginas.
- `solutions/` y `guias/` están en `.gitignore` y excluidos del render (`scripts/` sí se versiona). La corrección se apoya en `solutions/corregir.py <hpd> <cuaderno.ipynb>`, que hace un análisis estático del cuaderno entregado (variables `eval*` sin rellenar, stubs, errores, longitud y palabras clave de los textos) y marca dónde revisar; no pone nota ni ejecuta nada. Admite `--csv` para resumir una tanda de entregas.
- **Evaluación:** la única actividad evaluable es el proyecto final (tema libre, conceptos del curso, entrega hasta el final del curso del máster). Los HPD son prácticas guiadas en clase y las páginas `evaluables/hpdN-entregable.qmd` son ejercicios complementarios sin nota.
- `mod10.md` (raíz) es la guía docente pública del módulo: se renderiza (`*.md` en `_quarto.yml`) y aparece en el sidebar bajo "Inicio".
- Autoría: Adam Leiyi Chen Abolacio, Fernando Sancho Caparrini (Universidad de Sevilla).

## Paleta de colores Mermaid

El sitio usa una paleta de 6 colores con significado semántico fijo. El tema base está definido en `includes/mermaid-init.js` (carga vía `mermaid: init` en `_quarto.yml`) y aplica los azules y amarillo de Python como colores por defecto. El resto se aplica por diagrama con `classDef`.

| Significado              | Hex       | classDef sugerido  | Notas                          |
|--------------------------|-----------|--------------------|--------------------------------|
| Input / fuente           | `#4B8BBE` | `metric` / `input` | Azul Python claro              |
| Proceso / orquestación   | `#306998` | `proc`             | Azul Python oscuro             |
| Resultado intermedio     | `#FFD43B` | `doc`              | Amarillo Python (texto negro)  |
| Aviso / herramienta      | `#e65100` | `obs`              | Naranja                        |
| Éxito / meta final       | `#2e7d32` | `out` / `ready`    | Verde                          |
| Riesgo / error           | `#c62828` | `risk`             | Rojo                           |

Texto blanco (`color:#fff`) sobre los oscuros, negro (`color:#000`) sobre amarillo. Bordes con un tono más oscuro del mismo color (p. ej. `#1e3a5f` para los azules).

**Cómo usar `classDef`** en un diagrama:

```
flowchart LR
    classDef input fill:#4B8BBE,stroke:#1e3a5f,color:#fff,stroke-width:1.5px
    classDef out   fill:#2e7d32,stroke:#0d3010,color:#fff,stroke-width:2px

    A[Pregunta del usuario]:::input
    B[LLM]:::input
    C[Respuesta validada]:::out

    A --> B --> C
```

## Convención de cross-refs nativa de Quarto

Todos los `.qmd` usan cross-references nativas de Quarto en lugar de texto plano ("sección X", "tabla Y") o slugs auto-generados. Esto evita que las referencias se rompan al renombrar un heading.

| Tipo | Prefijo | Cómo añadir el label | Cómo referenciarlo |
|---|---|---|---|
| Sección (heading) | `sec-` | `## 1.4 Embeddings e indexación {#sec-embeddings-chroma}` | `@sec-embeddings-chroma` |
| Tabla | `tbl-` | Insertar `: Caption {#tbl-nombre}` antes de la tabla | `@tbl-nombre` |
| Figura (imagen o Mermaid) | `fig-` | `![Caption](img.png){#fig-nombre}` o `::: {#fig-nombre} \`\`\`{mermaid}…\`\`\` :::` | `@fig-nombre` |

**Reglas de naming (kebab-case, español, sin tildes):**

- `## 1.4 Embeddings e indexación` → `{#sec-embeddings-chroma}` (NO `{#sec-1-4-embeddings}`)
- `### ¿Qué es un prompt?` → `{#sec-que-es-prompt}` (sin tildes, sin signos de puntuación)
- `## De JSON Schema a datos sintéticos` → `{#sec-json-schema-datos-sint}` (sin acentos, sin `:`)

**Rangos de secciones** (cuando se quiere referenciar "sección X a Y"):

```markdown
@sec-inicio--@sec-fin
```

Genera automáticamente "Sección 1 — Sección 3".

**Anclas inter-página:** en sitios Quarto (no libros), las cross-refs entre páginas distintas siguen siendo enlaces Markdown, no `@sec-…`. Usar siempre labels estables en lugar de slugs auto-generados:

```markdown
# ❌ Frágil (slug auto-generado)
[Evaluación](../index.qmd#competencias-específicas)

# ✅ Estable (label manual)
[Evaluación](../index.qmd#sec-competencias-especificas)
```

**Mermaid en div etiquetado:** los bloques Mermaid necesitan envoltorio explícito para tener label:

```markdown
::: {#fig-flujo-evaluacion}
```{mermaid}
flowchart LR
    A --> B
```
:::
```

(El `:::` alrededor es necesario porque los bloques de código no aceptan `#fig-…` en los cell options de Quarto.)

**Excepciones a la convención:**

- Los comentarios Python en celdas pueden seguir diciendo "sección 1.4" como orientación al alumno; no son markdown y no rompen nada.
- Las referencias a secciones de papers externos (Vaswani 2017, LoRA 2022, etc.) se mantienen como texto plano: "Leer Vaswani et al. (2017) secciones 3-5" es una cita bibliográfica, no una cross-ref.
