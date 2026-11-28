# Las recetas, una por una

Todas usan imágenes de AI4Mars y reportan mIoU. Salvo que se indique, el backbone DINOv3 ViT-B/16 está congelado y la entrada es de 512 px.
**T** es nuestro conjunto interno (T_dev decide, T_conf confirma); **M1, M2, M3** son los test de expertos.

## La receta final, en cuatro pasos

1. Entrenar el **decoder** sobre DINOv3 congelado, tres veces con semillas distintas.
2. Pasar cada imagen en tres tamaños (512, 640 y 768 px): **multiescala**.
3. Promediar las probabilidades de los tres modelos: **ensamble**.
4. Sumar un pequeño **sesgo por clase**, elegido en validación.

Resultado: **0.688 / 0.739 / 0.939** en M1 / M2 / M3. En T_conf gana +0.009 [+0.004, +0.015] sobre un solo decoder: el intervalo excluye 0, pero no llega al 0.01 que habíamos exigido.

## Cabezas sobre el backbone

| Receta | Qué hace | Resultado | Conclusión |
|---|---|---|---|
| **Sonda lineal** (4.6 k parámetros) | Clasifica cada parche con una sola capa sobre la salida final | M1 0.674, M2 0.723 | Referencia muy barata y difícil de superar por mucho |
| **Decoder** (3.5 M) | Combina las salidas de los bloques 3, 6, 9 y 12 y aumenta la resolución | 0.682 / 0.732 / 0.904 | Base de la receta final |

## Adaptar o cambiar el entrenamiento

| Receta | Qué hace | Resultado | Conclusión |
|---|---|---|---|
| **LoRA temprano, medio o tardío** | Añade matrices pequeñas entrenables (rango 8) a dos bloques | En T, tardío − temprano: +0.033 | Conviene adaptar tarde; la tasa de aprendizaje difería por zona y en expertos no se confirma |
| **Decoder + LoRA tardío** | Entrena ambos a la vez | +0.006, inconcluso | No se demostró que compense |
| **Pérdida Lovász** | Añade una pérdida que aproxima el IoU | IoU de `big_rock` +0.024; más falsos positivos | Es un intercambio, no una mejora general |
| **Transformar las imágenes** (ecualización, CLAHE, estandarización, desenfoque) | Cambia solo la apariencia | Ninguna mejora más de 0.004; CLAHE baja 0.010 en T | La apariencia no es el problema |

## Al momento de predecir (sin volver a entrenar)

| Receta | Qué hace | Resultado en T_dev | Conclusión |
|---|---|---|---|
| **Ensamble** | Promedia tres semillas | +0.009 | Aporta casi toda la ganancia; cuesta entrenar tres decoders |
| **Volteo** | Promedia la imagen con su espejo | +0.003, equivalente | No entra |
| **Multiescala** | Promedia tres tamaños | +0.003 junto con volteo; sobre el ensamble, −0.001 (post hoc) | Poco en T_dev, algo más en expertos (M1 de 0.684 a 0.691); triplica el paso por el backbone |
| **Sesgo por clase** | Favorece o penaliza clases | −0.000 | No ayuda solo; está en la receta porque así se registró |

La variante **sin sesgo** da cifras algo mayores en expertos (0.691 / 0.743 / 0.953), pero se destacó después de verlas. Por eso no es el resultado principal.

## Intervenciones que no entraron

| Receta | Qué hace | Resultado | Conclusión |
|---|---|---|---|
| **1024 px** | Duplica la resolución de entrada | −0.008, inconcluso | Sin mejora, con menos épocas y semillas |
| **1024 px + rama convolucional** | Añade detalle fino desde la imagen | +0.001 sobre 1024 px | Equivalente |
| **Aumento de escala 0.5–2** | Acerca y también aleja al entrenar | `big_rock` +0.038; con ensamble, mIoU +0.004 | Prometedor para la clase rara, pero no llegó al umbral de adopción (+0.005) |

## Modelos de comparación

| Modelo | Cómo se entrenó | M1 / M2 / M3 | Conclusión |
|---|---|---|---|
| **DeepLabV3-R50** | Entero, 3 épocas, 1 semilla | 0.667 / 0.713 / 0.815 | No se separa claramente de la sonda |
| **SegFormer-B3** | Entero, 1024 px, 7 épocas | 0.679 / 0.727 / 0.842 | Nuestra ventaja sobre él no es robusta |
| **ViT supervisado** | Mismo decoder y receta de predicción | 0.676 / 0.724 / 0.858 | DINOv3 va delante, sin pasar la prueba corregida |

Quedaron registradas y **sin ejecutar**: entrada de 768 px y otras tres formas de adaptar (LoRA en seis bloques, ajuste fino parcial, solo normalización y sesgos).

El código de cada receta está indicado en la [guía del código](notebooks/GUIA_DEL_CODIGO.md); las decisiones, en el [cuaderno](DESIGN_LOG.md).
