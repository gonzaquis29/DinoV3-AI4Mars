# Guía para entender y explicar el código

Dos niveles de código:

| Nivel | Dónde | Para qué |
|---|---|---|
| **Mínimo** (~100 líneas) | `notebooks/version_simple/` | Entender y explicar el método. **No produjo las cifras del artículo.** |
| **Completo** | `notebooks/estudio_principal/` | Produjo todas las cifras (Kaggle, 2×T4, 3 semillas, caché en disco). |

La versión mínima sigue la misma receta con fines didácticos. No se ha ejecutado contra los datos reales: solo se verificó la sintaxis y
`estadistica_minima.py`, que corre con datos inventados.

## 1. El método en cinco pasos (`sonda_minima.py`)

1. **Preparar datos.** Imagen en gris → 512×512 → 3 canales → normalizar con la media y desviación de ImageNet. Etiqueta: 4 clases, el resto se ignora (255).
2. **Backbone congelado.** DINOv3 ViT-B/16 sin gradientes. Una imagen de 512 px da 32×32 = 1,024 parches de 16 px, cada uno un vector de 768 números.
3. **Se descartan los tokens que no son parches.** El `[CLS]` y 4 tokens de registro van al inicio de la secuencia (`N_PREFIJO = 5`).
4. **Sonda lineal.** BatchNorm + conv 1×1: de 768 canales a 4 clases, por parche. 2·768 + 768·4 + 4 = **4,612 parámetros**, los "4.6 k" del artículo.
5. **Pérdida y evaluación.** Se escalan los logits de 32×32 a la resolución de la etiqueta y se aplica entropía cruzada ignorando 255. La métrica es el mIoU.

Fórmula: `IoU_clase = aciertos / (reales + predichos − aciertos)`. El mIoU promedia las clases presentes. Se calcula sobre la **matriz de confusión acumulada**, no promediando por imagen.

## 2. La estadística (`estadistica_minima.py`)

- Se guarda una matriz de confusión por imagen, porque hace falta remuestrear imágenes.
- **Bootstrap por bloques de 10 imágenes** consecutivas: las vecinas se parecen (mismo lugar y luz), así que remuestrear imágenes sueltas subestimaría la incertidumbre.
- **Pareado**: los dos modelos se evalúan sobre las mismas remuestras.
- **Regla de decisión (escrita antes de correr, umbral 0.01):**
  - *real*: el IC 95 % excluye 0 y |Δ| ≥ 0.01.
  - *equivalente*: todo el IC cae dentro de (−0.01, +0.01).
  - *inconcluso*: cualquier otro caso.
- La versión completa agrega promedio sobre semillas y la corrección de Holm.

## 3. Dónde está cada cosa en el código completo

| Concepto | Archivo → función |
|---|---|
| Partición train/val/test, sin fuga | `a4m_lib.py` → `build_splits`, `audit_splits` |
| Cargar DINOv3 congelado | `a4m_lib.py` → `load_backbone` |
| Tokens → mapa 2D → cabeza lineal | `a4m_lib.py` → `to_map`, `lin_head`, `ReplayNet` |
| Caché de tokens (solo ahorra tiempo) | `a4m_lib.py` → `extract_tokens`, `DiskTokens` |
| Entrenamiento (AdamW, OneCycle, mejor época por validación) | `a4m_lib.py` → `fit` |
| mIoU, banda de bordes, calibración (ECE) | `a4m_lib.py` → `iou_np`, `miou_np`, `per_image_conf`, `calib_bins`, `ece` |
| Bootstrap, reglas, Holm | `a4m_stats.py` |
| P1 apariencia (ecualización, CLAHE…) | `A_datos_y_errores.py` |
| P2 LoRA por profundidad | `B_modelo.py` (explica LoRA en 15 líneas) |
| Baseline DeepLabV3 | `D_baseline.py` |
| Ronda 2 (decoder/LoRA × CE/Lovász) | `E_ronda2.py` |
| Análisis y veredictos (rondas 1 y 2) | `C_resultados.py`, `F_ronda2_resultados.py`, `hipotesis_*.json` |
| Ronda 3: partición T_dev/T_conf, TTA, sesgo por clase | `r3_lib.py` → `t_masks`, `make_views`; `E3_0_inferencia.py` |
| 1024 px, SegFormer-B3, aumento de escala | `E4_1024.py`, `E5_escala.py` |
| ViT supervisado (E6) | `E6_tronco.py` (entrena), `G4_tronco.py` (H6) |
| Veredictos de la ronda 3 y sensibilidad post hoc | `G3_ronda3_resultados.py`, `G5_sensibilidad.py` (escriben en `results/`; ver README) |
| Confirmación de la receta (H3) | `G6_H3.py` (resultado congelado en `H3_ronda3.json`) |
| Fase A: campo receptivo efectivo y PCA | `R7_campo_receptivo.py` |
| Figuras del README y del artículo | `H_figuras.py` |

**Qué es "infraestructura" y qué es "ciencia".** La caché en disco, `pick_tmp`, `find_art`, las variables `A4M_*` y el reparto en 2 GPUs solo
existen para que corra en Kaggle y no cambian ningún resultado. Lo que sí importa para entender el estudio: la partición sin fuga, la receta de
entrenamiento, la métrica, el bootstrap y las hipótesis.
