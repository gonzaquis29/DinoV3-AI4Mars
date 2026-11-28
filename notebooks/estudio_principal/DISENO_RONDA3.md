# Ronda 3 — intervenciones para mejorar las métricas (diseño v2)

> **Documento histórico.** Es el plan escrito el 23/11/2026, antes de correr la ronda 3, y se conserva sin cambios. Lo que se ejecutó y sus
> resultados están en el [cuaderno de decisiones](../../DESIGN_LOG.md) y en el [README principal](../../README.md).

**Estado:** 23/11/2026. Código escrito (`r3_lib.py`, `E3_0_inferencia.py`, `E3_entrenar.py`, `G3_ronda3_resultados.py`, `build_kaggle_r3.py`); hipótesis registradas en `hipotesis_ronda3.json` **antes** de correr nada y sin cambios posteriores.
Reemplaza la v1, que priorizaba preguntas de investigación; esta prioriza **qué tiene más probabilidad de subir el mIoU**, sin perder la validación limpia.

> **Correcciones a la v2 inicial (descubiertas al leer `E_ronda2.py`):**
> 1. El control `dec_ce` **ya es multinivel** (bloques 3, 6, 9, 12) y **ya usa aumento** (recorte 50–100 % y volteo). Por eso I4 e I6 se **retiran** como intervenciones: ya están en el control.
> 2. Los **pesos de la ronda 2 existen** (`R2_s{0,1,2}_weights.pt`, en la salida del kernel `ai4mars-v2-e-run` y en tu PC). El experimento R3-0 es solo inferencia: no hay que reentrenar el control.
> 3. Hay **tiempos medidos**: 246 min por semilla con 4 variantes, 16 épocas y 12,997 imágenes de entrenamiento (T4). Las estimaciones de abajo se rehicieron a partir de eso.

## 0. Punto de partida y expectativa realista

| | M1 | M2 | M3 | T |
|---|---|---|---|---|
| Control propio `dec_ce` (decoder 3.5 M, 512 px, CE) | 0.682 | 0.732 | 0.904 | 0.864 |
| Mejor ronda 2 (`lora_lov`, `dec_lov`) | 0.680 / 0.682 | 0.727 / 0.732 | 0.854 / 0.867 | 0.876 / 0.872 |
| Publicados (SegFormer-B3 / UPerNet-Swin-S, 1024 px) | 0.69 / 0.70 | 0.74 / 0.74 | 0.93 / 0.94 | — |

**Techo:** las cuatro variantes de la ronda 2 caen en 0.679–0.682 en M1; el acuerdo entre expertos es 0.862 donde coinciden tres y 0.546 donde etiquetó uno. Gran parte del error restante es ruido de etiquetas, no del modelo. Por eso espero ganancias **pequeñas y parcialmente no aditivas**:

> Estimación mía (no medida): receta combinada de **+0.010 a +0.025** de mIoU en M1 (0.69–0.71). Probabilidad de mejora real (Δ ≥ 0.01) sobre el control en datos sellados: ~55 %. Probabilidad de que M1 puntual llegue a ≥ 0.70: ~35 %. Probabilidad de superar a los publicados con significancia estadística en M1: < 15 % (los IC de 322 imágenes son anchos).

## 1. Intervenciones ordenadas por probabilidad × ganancia ÷ costo

Probabilidad = de que mejore el mIoU en T respecto al control. Son juicios míos con base en la evidencia citada y en la práctica habitual con DINOv2/3; **ninguna está medida en este proyecto salvo donde se indica**.

| # | Intervención | Evidencia / mecanismo | P(mejora) | Ganancia esperada (mIoU) | Costo |
|---|---|---|---|---|---|
| I1 | **Sesgo por clase en los logits**, ajustado en val para maximizar mIoU | `big_rock` está sobreconfiada y 45 % no detectada; Lovász subió su IoU +0.024 pero con más falsos positivos: señal de umbral mal puesto. Medido en nuestros datos | 75 % | +0.003 a +0.010 (más en `big_rock`) | ~0: sin reentrenar |
| I2 | **TTA**: volteo + multiescala (DINOv3 usa RoPE, admite otros tamaños) | Práctica estándar en segmentación densa | 80 % | +0.003 a +0.008 | ~0: solo inferencia |
| I3 | **Ensamble** de semillas (y de variantes ya entrenadas) | Reduce varianza; semillas aportan poco (~0.001), así que la ganancia es baja | 65 % | +0.002 a +0.006 | Bajo; requiere guardar las cabezas |
| I4 | ~~Decoder multinivel~~ | **Ya está en el control** (bloques 3, 6, 9, 12) | — | — | Retirada |
| I5 | **Resolución 768 px** (grilla 48×48) | Los publicados usan 1024; `big_rock` es la clase más pequeña y débil | 65 % | +0.005 a +0.015 en mIoU, `big_rock` +0.02 a +0.04 | Alto: ~2.5× por imagen |
| I6 | ~~Aumento de datos~~ | **Ya está en el control** (recorte 50–100 % y volteo). Solo la ronda 1 no lo usaba | — | — | Retirada |
| I7 | **CE + Lovász** (ya medido en la ronda 2) | T: mIoU +0.006 *equivalente*, `big_rock` +0.024 *real*; M3 bajó 0.904→0.867 | 50 % | +0.005 | Gratis: se reutiliza `dec_lov` |
| I8 | **LoRA tardío ampliado** sobre el mismo DINOv3: bloques 7–12, rango 16 (hoy: 2 bloques, rango 8) | Ronda 2, en T: *late* − *early* +0.033 *real*, *late* − *mid* +0.004 inconcluso → adaptar tarde rinde más. LoRA sobre decoder: +0.006 inconcluso | 60 % | +0.004 a +0.010 | Medio: la caché de tokens a la entrada del bloque 7 sirve |
| I9 | **Ajuste fino parcial de los últimos 4 bloques** con LR decreciente por capa (+ decoder) | Ronda 1: +0.012 *real* sobre la sonda con N=4000 (M1 0.687, M2 0.737, el mejor de la ronda 1) | 60 % | +0.005 a +0.012 | Medio: igual caché desde el bloque 9 |
| I10 | **Ajuste de normalización y sesgos** (LayerNorm + bias, ~0.1 M parámetros; estilo BitFit) | Adaptación mínima; hipótesis: la brecha web→Marte es de estadísticas (escala/offset), no de rasgos | 35 % | +0.002 a +0.006 | Bajo |
| — | Descartadas: GCE/ruido de etiquetas, ignorar bordes al entrenar | Esperado ≈ 0 en mIoU; solo valdrían como análisis | 25 % | ~0 | — |

**Decisión del proyecto:** se mantiene **el mismo DINOv3 ViT-B/16 preentrenado** como modelo; no se cambia de backbone (ViT-L queda fuera). La mejora viene de adaptarlo (I8–I10), de lo que le ponemos encima (I4, I7) y de cómo lo alimentamos y decidimos (I1, I2, I5, I6). Esto mantiene la pregunta del curso: *cómo se transfiere este modelo a Marte*.

**No aditividad:** I1, I2 y I7 atacan lo mismo (umbral de `big_rock`); I4 y I5 atacan lo mismo (detalle fino); I8, I9 e I10 adaptan lo mismo (se elige uno o se compara, no se apilan sin probar). Se espera que juntas den menos que la suma.

**Compatibilidad con la caché (importa para el costo):** adaptar solo bloques tardíos permite cachear los tokens a la entrada del primer bloque adaptado (como `ReplayNet` en la ronda 1) y recalcular solo esos bloques. Las salidas de los bloques posteriores están disponibles para el decoder multinivel (I4) sin cachear varias capas. En cambio, aumento de datos (I6) y resolución nueva (I5) obligan a recalcular todo el backbone.

## 2. Estructura en cuatro intentos

### Intento 0 · Ganancias sin entrenar (I1 sesgo, I2 TTA, I3 ensamble) — `E3_0_inferencia.py`
**Solo inferencia sobre los pesos de la ronda 2.** Para `dec_ce` (control) y `lora_lov` se evalúan todas las combinaciones {none, flip, ms (512/640/768), msflip} × {semilla 0, 1, 2, ensamble} × {sin sesgo, con sesgo}.
- El sesgo y la elección de TTA se hacen **solo en val**; T y M1–M3 no participan.
- **Integridad antes de gastar horas:** «semilla s, sin TTA, sin sesgo» debe reproducir la matriz de confusión de la ronda 2 (mismas imágenes en el mismo orden, |ΔmIoU| < 0.004); se comprueba sobre val justo después de la primera pasada y el script se detiene si falla.
- Hipótesis H0a–H0e en `hipotesis_ronda3.json`.
- Costo: ~21 mil pasadas del tronco (3.5 mil imágenes × 6 vistas); estimado **0.7–1.5 h** (no medido).

### Intento 1 · Resolución 768 px (I5) — `E3_entrenar.py` con `R3_EXP=1`
Variante `dec768`: mismo decoder y receta que `dec_ce`, entrada a 768 px (rejilla 48×48), 2 semillas, 12 épocas (el control tiene 16; ambos eligen la mejor época por val). Comparado con el `dec_ce` de la ronda 2 sobre las mismas imágenes de T_dev. H1: IoU de `big_rock` y mIoU.
- Costo: el tronco a 768 px es ~2.5× el de 512 y aquí no se comparte entre variantes (hay una sola). Se mide con el QUICK (el script imprime «COSTO MEDIDO»).

### Intento 2 · Adaptar el mismo DINOv3 (I8, I9, I10) — `E3_entrenar.py` con `R3_EXP=2`
Tres variantes que **comparten el tronco congelado** de los bloques 1–6, sobre DINOv3 ViT-B/16, decoder del control, CE, 512 px, 2 semillas, 10 épocas:
- **`lora6` (I8):** LoRA rango 16 en los bloques 7–12 (la ronda 2 tenía rango 8 en 11–12).
- **`ft4` (I9):** ajuste fino de los bloques 9–12 con tasa por capa decreciente (1e-4 en el último, ×0.8 por bloque hacia atrás).
- **`lnb6` (I10):** solo LayerNorm y sesgos de los bloques 7–12.
- Las tasas de aprendizaje de la cola **no se barrieron** (se declara como limitación en las hipótesis).
- Las tres colas (6, 4 y 6 bloques con gradiente) cuestan más que las 2 de la ronda 2; estimado **~1.5–2× por semilla que cada variante de la ronda 2** (no medido).

### Intento 3 · Receta combinada y confirmación sellada
- **Regla de inclusión (fijada ahora):** entra al modelo final toda intervención de los intentos 0–2 con Δ puntual ≥ +0.005 en T_dev y cota inferior del IC > −0.005 (es decir, que no empeore de forma creíble). La regla es deliberadamente más laxa que "real": elegir es barato, **afirmar** exige el conjunto sellado.
- 3 semillas. Se reportan: mIoU en **T_conf** y M1–M3, IoU por clase, y la comparación con los publicados (indicativa).
- **Éxito:** Δ(final − control) ≥ 0.01 con veredicto *real* en T_conf. Si sale *inconcluso*, se reporta como tal.

## 3. Marco común (para que lo que suba sea creíble)

- **Partición idéntica a la ronda 2** (`A4M_NBIG=2000`, `SEG=100`, hueco 24 h). Verificar que `auditoria_datos.json` coincide con el de `raw/e`.
- **T_dev** = 14 de los 20 bloques de T (permutación con semilla fijada hoy): decide los intentos 0–2. **T_conf** = 6 bloques (600 imágenes) + **M1–M3**: sellados, solo para el intento 3. Sin esto, optimizar métricas y luego afirmar la mejora sobre el mismo T sería circular. Costo: IC ~20 % más anchos en T_dev.
- **Selección** (época, sesgos, lr) solo en val (500 imágenes).
- **Estadística:** bootstrap pareado por bloques de 10, 2000 remuestras, tol 0.01, reglas real / equivalente / inconcluso, Holm por familia, mitad del IC junto a cada veredicto.
- **Sensibilidad (cierra un hueco del curso):** sobre el control, lr {3e-4, 1e-3, 3e-3} y épocas {8, 16}, 1 semilla, val y T_dev (~1 h).
- **Semillas:** 3 (las semillas aportan ~0.001; la potencia la limitan las imágenes).

## 4. Presupuesto y calendario

Cuota: **30 h GPU**, renueva 28/11 00:00 UTC. Referencia **medida**: 246 min por semilla con 4 variantes en la ronda 2 (T4, 16 épocas). Lo demás son extrapolaciones **no medidas** que el QUICK de cada experimento confirma.

| Bloque | Estimado |
|---|---|
| Piloto QUICK de cada código + medir velocidad | ~2 h |
| Intento 0 (solo inferencia) | ~1 h |
| Intento 1 (768 px, 2 semillas en paralelo) | ~4–6 h |
| Intento 2 (3 variantes, 2 semillas en paralelo) | ~6–8 h |
| Intento 3 (combinada, 3 semillas) | ~5 h |
| **Total** | **~17–21 h** (margen de ~9 h) |

| Día | Qué |
|---|---|
| 24/11 | Código `E_ronda3`, QUICK, registrar hipótesis |
| 24–26/11 | Intentos 0–2 en kernels paralelos |
| 26–27/11 | Intento 3 |
| 28/11 | Análisis y veredictos |
| 28–30/11 | Artículo |

**Plan de recorte** si el piloto mide más lento de lo supuesto: se quita primero 768 px (el más caro), luego I10 y el aumento. I8 e I9 se mantienen porque usan caché y son el centro de la propuesta. El intento 0 y el multinivel son los que más probabilidad de mejora tienen por costo, y se mantienen.

## 5. Cambios de código (archivos nuevos; no se toca lo ya entrenado)
- `E_ronda3.py` sobre `a4m_lib`: extracción al vuelo con `output_hidden_states`, decoder multinivel, aumento, resolución configurable, guardado de logits, sesgo por clase y TTA.
- Partición T_dev / T_conf con semilla guardada en la hipótesis.
- `G_ronda3_resultados.py` (CPU) análogo a F.
- Reutilizar `ReplayNet` y el LoRA de `B_modelo.py` (extender a rango 16 y 6 bloques); añadir el ajuste fino parcial con LR por capa y el modo "solo LayerNorm + bias".

## 6. Riesgos
1. **El techo de etiquetas puede aplastar todo:** si el resultado es "equivalente" en todo, la conclusión del artículo se refuerza, pero la mejora no existe. Hay que aceptarlo.
2. **M3 bajó** de 0.931 (ronda 1) a 0.904 (ronda 2) sin explicación documentada; aclararlo antes de la defensa.
3. **T usa etiquetas de la comunidad** (más ruidosas): sirve para comparar modelos, no como benchmark.
4. **Optimizar sobre M1–M3 está prohibido:** los publicados se usan como referencia, no como objetivo de ajuste.
5. **Adaptar ya se probó y dio poco** (LoRA +0.005 a +0.007 en la ronda 1; +0.006 inconcluso en la ronda 2). Lo nuevo aquí es adaptar más y más tarde, y combinarlo con el decoder multinivel; si el techo es de etiquetas, el resultado puede volver a ser pequeño.
6. **Val y test discreparon en la ronda 1** sobre dónde adaptar; la ronda 2 en T dio *late* mejor. Hay que poder explicar por qué (la tasa de aprendizaje distinta en *early* es la sospecha, no una conclusión).
7. Las ganancias de I1/I2/I7 **pueden solaparse**: no sumarlas al predecir.

## 7. Decisiones pendientes
1. ¿Aceptas T_dev/T_conf? Es lo que permite afirmar la mejora sin trampa.
2. ~~¿Siguen los pesos de la ronda 2?~~ Sí: `R2_s{0,1,2}_weights.pt` existen en la salida de `ai4mars-v2-e-run`.
