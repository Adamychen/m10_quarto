# Animación de LoRA (03c) — diseño

## Intención

Primera animación del Bloque 3 tras RAG. Acompaña a la demo Shinylive `demos/lora.qmd` (que deja jugar con r, capas y GPU); la animación cuenta el mecanismo, la demo deja medirlo.

Idea que debe quedar: LoRA no toca W. La congela y aprende un cambio ΔW = B·A con muy pocas columnas (el rango r). Por eso se entrena una fracción mínima de los parámetros, el modelo de partida es idéntico al original (B empieza en cero), y al terminar el cambio se puede fusionar con W sin coste en inferencia. QLoRA añade una sola idea: W, que no se entrena, puede ir comprimida a 4 bits.

Va en `bloque3/03c-fine-tuning.qmd`, justo después de @fig-lora-arquitectura (dentro de @sec-lora).

## Guion (≈5 min)

Pasos de la barra: Problema · Bajo rango · Forward · Fusión · QLoRA.

0. **Portada.** «¿Cómo se adapta un modelo sin reentrenarlo entero?»
1. **El problema.** Barra de memoria del fine-tuning completo de un 7B: pesos 14 GB + gradientes 14 GB + Adam 28 GB = 56 GB (cifras del capítulo, 16 bits). Líneas de una T4 (16 GB) y una RTX 4090 (24 GB): no cabe.
2. **Bajo rango.** W como cuadrícula (ilustración, 12×12) con candado. El fine-tuning completo aprendería un ΔW del mismo tamaño. LoRA lo escribe como B (columna d×r) por A (fila r×d): con r = 1 el producto rellena la cuadrícula entera a partir de 24 números; con r = 2 se suman dos capas. Contador d² frente a 2·d·r. Después, cifras reales de Qwen3-0.6B: `q_proj` 1024→2048 tiene 2.097.152 pesos y con r = 8 entrena 24.576; el modelo entero con r = 8 en `q_proj`/`v_proj` entrena el porcentaje que da `peft`.
3. **Forward.** x se bifurca: por W (congelada) da Wx; por A comprime a r números, B los expande, se escala por α/r y se suma. B empieza a cero: el primer paso del entrenamiento da exactamente el modelo original. Los gradientes solo llegan a A y B.
4. **Fusión.** Al terminar, W' = W + (α/r)·B·A: misma forma, misma velocidad en inferencia. O se dejan separados: un modelo base y varios adaptadores intercambiables (soporte, legal, médico), de unos MB cada uno.
5. **QLoRA.** W no se entrena, así que puede guardarse a 4 bits: los bloques de W encogen. Barras 56 / 16 / 6 GB contra la línea de la T4. Puente: la calidad del dataset importa más que el truco.
6. **Cierre.**

## Real e ilustración

- Reales (scripts/build_lora_anim_data.py → animaciones/datos_lora.json): formas de `q_proj`/`v_proj` y total de parámetros de Qwen3-0.6B (config real, dispositivo «meta»), entrenables según `peft` con r = 8 (la configuración del ejemplo del capítulo), y la comprobación de que `peft` inicializa B a cero.
- Del capítulo (@tbl-qlora-vram): las memorias 56 / 16 / 6 GB de un 7B, que son estimaciones.
- Ilustración: los valores de la cuadrícula W y de A y B (aleatorios con semilla). El producto B·A que se ve sí se calcula.

## Restricciones

- API de `comun.py` / `EscenaConProgreso`, narración edge-tts (nunca voz clonada).
- Vídeo en `images/03c-lora.mp4`, render `-qm`, incrustado con `{=html}` dentro de `::: {#fig-lora-animacion}` y pie que separa real de ilustración.
- Tests en `tests/test_lora.py` sobre los datos.
