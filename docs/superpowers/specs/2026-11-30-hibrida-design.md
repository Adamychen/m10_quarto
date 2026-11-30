# Animación de búsqueda híbrida (01e) — diseño

## Intención

Completa la otra mitad de 01e. El vídeo de chunking (`animaciones/chunking.py`) cubre el troceado; este cubre «buscar con palabras» frente a «buscar por significado» y cómo se fusionan. Es la versión «para ver» de la demo `demos/hibrida.qmd`.

Idea que debe quedar: cada método falla donde el otro acierta. RRF no suma puntuaciones, que no son comparables, sino posiciones, y se queda con lo mejor de los dos, aunque no puede resolver lo que los dos se contradicen.

Va en `bloque1/01e-recuperacion.qmd`, dentro de @sec-hibrida, tras la fórmula de RRF.

## Guion (≈5 min)

Pasos de la barra: Palabras · Significado · Fusión · Medir.

1. **Palabras (BM25).**
   - «¿qué significa el error E-4012?»: se quitan las palabras vacías y quedan tres términos con su df e IDF («significa» no puntúa).
   - Barras apiladas con lo que aporta cada término: E-4012 gana con 4.31.
   - Después, «Euríbor» (único documento) y «clave de acceso» (lista vacía).
   - Marcador de BM25.
2. **Significado.** Top-5 por coseno de las tres consultas:
   - la contraseña gana con la paráfrasis;
   - E-4021 queda por delante de E-4012;
   - con Euríbor, todo está por debajo de 0.2 y el correcto queda quinto.
   - Marcador de los embeddings.
3. **Fusión.**
   - Dos escalas (BM25 frente a coseno): no se pueden sumar.
   - La fórmula de RRF.
   - Con Euríbor, 1/61 + 1/65 casi duplica al siguiente.
   - Con «clave de acceso», la fusión hereda el orden de los embeddings.
   - Con E-4012, empate exacto (1/61 + 1/62); el código de 01e lo deshace por el orden de la suma.
   - Marcador de la fusión.
4. **Medir.** hit@1, hit@3 y MRR de los tres métodos con las 12 preguntas de 01e, con la advertencia de que son pocas.

## Real e ilustración

Todo es real. `scripts/build_hibrida_anim_data.py` copia el FAQ, el tokenizador, el BM25 y el RRF de 01e, calcula con el mismo modelo y escribe `animaciones/datos_hibrida.json`. Los tests de `tests/test_hibrida.py` comprueban que el FAQ coincide con el de la página y que se cumple cada afirmación del guion (empate, puesto 5, lista vacía, orden de las métricas).

## Restricciones

- `EscenaConProgreso` y narración con edge-tts (nunca voz clonada).
- Render `-qm` en `images/01e-hibrida.mp4`.
