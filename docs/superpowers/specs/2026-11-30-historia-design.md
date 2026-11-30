# Animación «Del texto a los agentes» (00-panorama): diseño

## Intención

Es la película de entrada al módulo. Un alumno que no sepa nada de NLP ni de IA generativa debería terminarla entendiendo de dónde sale todo lo que va a ver: por qué el texto tiene que convertirse en números, cómo se pasó de contar palabras a los embeddings, cómo se pasó de predecir la siguiente palabra a los LLM y por qué hoy esas dos historias se juntan en RAG y en los agentes.

Cada etapa se ve en pantalla con un ejemplo concreto y una explicación de alto nivel. No es una enumeración de hitos: al terminar cada etapa tiene que quedar claro qué problema resolvía y qué problema dejaba abierto, porque ese problema abierto es lo que motiva la etapa siguiente.

Va en `bloque1/00-panorama.qmd`, justo después de «Idea guía».

## Objetivos

- Que se vea **por qué** el texto necesita una representación numérica (las tres frases de la página: gato, felino, bolsa).
- Que se vean las **dos líneas** de la página («Dos historias que se encuentran»), *representar* y *generar*, y su punto de encuentro en el Transformer.
- Que cada etapa muestre qué ganó y qué dejó sin resolver.
- Que la llegada a RAG y a los agentes se entienda como la unión de las dos líneas.
- Terminar con un mapa: cada etapa conectada con el bloque del módulo que la desarrolla.

## Lo que no entra

- Fórmulas y mecánica interna: la atención (Q, K, V), BPE, la pérdida contrastiva y los índices vectoriales ya tienen su propio vídeo. Aquí basta la intuición y una mención al vídeo que lo explica.
- Fine-tuning, LoRA, evaluación y gobernanza como etapas propias. Solo aparecen en el mapa final.
- Una historia exhaustiva de la IA (sistemas expertos, visión, etc.). Solo lo que lleva al lenguaje.

## Anti-objetivos

- Una lista de nombres y fechas con dibujos. Si una etapa no se entiende sin saber ya lo que es, ha fallado.
- Que parezca que cada etapa sustituyó por completo a la anterior: TF-IDF y BM25 siguen en uso, y la búsqueda híbrida los recupera en el módulo.
- Presentar como datos reales geometrías o números inventados. Lo que sea ilustración se rotula, igual que en el resto de la serie.
- Ser una presentación de productos (marcas, logotipos, comparativas de modelos comerciales).

## Enfoques considerados

1. **Una sola escena de manim con todo el vídeo.** Sigue el patrón de los demás vídeos. Su coste es que cada render completo es largo y que un fallo a mitad obliga a repetirlo entero. **Elegido por Adam.**
2. **Una escena por capítulo, concatenadas con ffmpeg en un mp4.** Iteración más barata, pero añade una tubería de montaje que el resto de la serie no tiene. Descartado.
3. **Un clip corto por sección de la página.** Encaja con el texto, pero rompe la película seguida y el hilo visual de las vías. Descartado.

## Hilo visual: las dos vías

Todo el vídeo se apoya en un diagrama de dos vías de tren:

```
  REPRESENTAR  ●──────●──────●─────────╮        ╭──●── SBERT/E5 ──╮
               contar contexto word2vec ╲      ╱                   ╲
                                         ● Transformer 2017          ● RAG ── agentes
  GENERAR      ●──────●──────●─────────╱      ╲                   ╱
               n-gramas  RNN  atención         ╰──●── GPT → LLM ──╯
```

- Arriba va la línea A, **representar** (paleta: azul claro `CLARO`). Abajo va la línea B, **generar** (azul oscuro `PROC`).
- Cada parada lleva el nombre corto y el año.
- Entre capítulos, el diagrama vuelve a pantalla con la parada actual resaltada en `FOCO` y las ya vistas marcadas. Luego se hace zoom (o fundido) a la parada y empieza el capítulo.
- Las vías se cruzan en el Transformer y se funden en RAG, que va en verde `OK`, igual que los agentes.

## Guion (capítulos aprobados por Adam)

Cada capítulo lleva un ejemplo visual concreto. Las fechas y autores aparecen en la parada, pero no se recitan todos en la narración.

0. **Portada y pregunta.** Las tres frases de la página: «El gato duerme sobre la alfombra», «Un felino descansa en la moqueta» y «La bolsa europea cerró al alza». ¿Cómo sabe una máquina que las dos primeras se parecen? Después aparecen las dos vías completas, como índice del viaje.
1. **Contar palabras.** One-hot (vectores ortogonales: «gato» queda igual de lejos de «felino» que de «bolsa»), Bag of Words como tabla documento × palabra y TF-IDF como pesos que destacan lo informativo. **Problema que queda:** TF-IDF no distingue lo parecido de lo ajeno. Gato–felino y gato–bolsa dan la misma similitud (0,065), y solo porque las tres frases comparten «la». Es un número real, calculado con las tres frases y el mismo `TfidfVectorizer` que la demo de la página.
2. **La compañía de las palabras.** La hipótesis distribucional (Harris 1954, Firth 1957): las palabras que aparecen en contextos parecidos significan cosas parecidas. Una ventana de contexto se desliza por frases en las que «gato» y «felino» tienen los mismos vecinos.
3. **Embeddings densos.** Bengio (2003), word2vec (2013) y GloVe (2014). Los puntos se agrupan por significado en un plano (ilustración) y aparece la analogía rey − hombre + mujer ≈ reina. **Problema que queda:** un vector por palabra. «Banco» (de sentarse) y «banco» (de dinero) caen en el mismo punto.
4. **Generar lenguaje.** Se cambia a la vía de abajo. N-gramas (Shannon): predecir la siguiente palabra a partir de las anteriores contando. RNN y LSTM leen palabra a palabra con una memoria que se va desvaneciendo. Seq2seq y atención (Bahdanau, 2014) en traducción: la salida «mira» las palabras de entrada que necesita. **Problema que queda:** leer de una en una es lento y olvida lo lejano.
5. **Transformer (2017): el cruce.** Todas las palabras se miran a la vez (intuición; el detalle está en los vídeos de atención de 01a). El diagrama se abre en dos ramas: el **encoder** da BERT (2018) y representaciones contextuales, con lo que los dos «banco» se separan según la frase (también ELMo, 2018, como precedente). El **decoder** da GPT (2018).
6. **De palabras a frases.** Sentence-BERT (2019) y E5 (2022): una frase entera es un punto. Gato y felino quedan juntos y la bolsa lejos, cerrando la pregunta del capítulo 0. Bases de datos vectoriales y búsqueda semántica en un gesto: una consulta encuentra a sus vecinos. Remite a 01c y 01d.
7. **Escalar.** GPT-2 (2019) y GPT-3 (2020): el mismo objetivo, predecir el siguiente token, con muchos más datos y parámetros. Aparecen capacidades que nadie programó (traducir, resumir, responder con pocos ejemplos). Se ve la generación token a token; remite a 01b.
8. **Seguir instrucciones.** InstructGPT y RLHF (2022), y ChatGPT (noviembre de 2022): de autocompletar texto a conversar y obedecer. **Problema que queda:** el modelo solo sabe lo que vio al entrenar, y a veces se lo inventa.
9. **Las vías se unen: RAG.** Lewis et al. (2020): primero buscar con la línea A y después generar con la línea B, apoyándose en lo recuperado. Las dos vías se funden en el diagrama. Remite a 03b.
10. **Herramientas y agentes.** ReAct (2022), tool calling y MCP (2024): el modelo decide qué herramienta usar, observa el resultado y continúa. Remite al Bloque 2.
11. **Mapa del módulo y cierre.** El diagrama completo se ilumina por tramos, asociando cada tramo a su bloque: Bloque 1 (representar, Transformer, LLM, recuperación), Bloque 2 (instrucciones, herramientas, agentes), Bloque 3 (RAG y adaptación del modelo) y Bloque 4 (evaluar y desplegar todo lo anterior). Después, `cierre()` con la idea que debe quedar y el enlace a la siguiente página.

Duración orientativa: 12–15 min, entre 1 y 1,5 min por capítulo.

## Restricciones

- Estilo y API de `animaciones/comun.py`: `EscenaExplicada`, `portada()`, `titulo()`, `pie()`/`decir()`/`narrar()`, `cierre()`, papel, fuentes y paleta del sitio.
- Narración con **edge-tts** (`es-ES-AlvaroNeural`), nunca con la voz clonada: se renderiza sin `VOZ_CLON_PYTHON` ni `VOZ_CLON_REF`.
- **Una sola escena**, `Historia`, en `animaciones/historia.py`, con docstring de render como las demás. Cada capítulo va en un método propio (`cap_contar()`, `cap_contexto()`, …) llamado desde `construct()`, para que el código se lea por capítulos aunque el render sea único.
- Los números que se presentan como reales (similitud TF-IDF del capítulo 1 y, si se muestra, la similitud de frase del capítulo 6) salen de un script `scripts/build_historia_anim_data.py` que escribe `animaciones/datos_historia.json`, siguiendo el patrón de `build_embedding_anim_data.py`. Para el capítulo 6 se usa el mismo modelo de embeddings que el resto de la serie (`paraphrase-multilingual-MiniLM-L12-v2`).
- **Fechas** (decisión mía): en las paradas va el año en que la idea apareció por primera vez, aunque sea como preprint, porque es una línea temporal histórica. Bahdanau es 2014, BERT 2018 y ReAct 2022, aunque `references.bib` registre el año de publicación en congreso (2015, 2019 y 2023). La bib no se toca, porque cita la versión publicada.
- **Referencias** (decisión mía): cada parada con autor o año tiene que estar respaldada por una entrada de `references.bib`. Las que faltan se añaden siguiendo AGENTS.md: Shannon (1948), Harris (1954), Firth (1957), Hochreiter y Schmidhuber (LSTM, 1997), GPT (2018), GPT-2 (2019), GPT-3 (2020), InstructGPT (2022), ChatGPT (2022, `@misc`) y MCP (si no está ya). Se citan en el pie de la figura del vídeo. No se reescriben las secciones de la página.
- En la «Línea B» de `00-panorama.qmd`, el esquema que empieza por «modelos simbolicos» se cambia para que empiece por «n-gramas» y coincida con el vídeo (decisión mía).
- Vídeo en `images/00-historia.mp4`, en el `images/` del checkout principal. Se incrusta con el bloque `{=html}` `<video>` dentro de `::: {#fig-historia}`, con un pie que diga qué es real y qué es ilustración.
- **Índice de capítulos** bajo el vídeo (decisión mía): una lista de enlaces «0:00 Contar palabras…» que salta al minuto correspondiente con un pequeño script. Los tiempos se miden en el render final.
- Enlace al vídeo desde `index.qmd` (sección 1, donde ya se menciona el panorama). Decisión mía.

## Para quien lo construya

- La geometría de los planos de embeddings (capítulos 3, 5 y 6) es ilustración diseñada a mano, coherente con los números reales cuando los haya.
- El diseño exacto de las vías: proporciones, si el paso a cada parada es un zoom de cámara (`MovingCameraScene`) o un fundido, y cuánto se repite el diagrama entre capítulos.
- El texto de cada pie de narración, en el tono del resto de la serie: frases cortas y como máximo dos líneas por pie.
- Para iterar sin renderizar los 15 minutos, previsualizar a baja calidad (`-ql`) y por tramos de animaciones (`-n inicio,fin`).
- Si el vídeo pasa de 15 min, se recorta primero el capítulo 4 (n-gramas y RNN) y después el 7.
- La frase exacta de `cierre()` y el enlace «Siguiente».
