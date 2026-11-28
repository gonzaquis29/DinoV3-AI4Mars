# Frozen DINOv3 features for Martian terrain segmentation (AI4Mars)

¿Qué tan bien se transfieren las características de un DINOv3 congelado (ViT-B/16, preentrenado en imágenes web) al terreno marciano?
Se estudia sobre **AI4Mars** (Curiosity NavCam; 4 clases: soil, bedrock, sand, big rock) desde tres ángulos:
**apariencia** de la imagen (P1), **dónde adaptar** la red con LoRA (P2) y **dónde y por qué falla** (P3).
Las rondas posteriores añaden un conjunto interno más grande (T), una receta con decoder y la comparación con otras redes.

## Resultado principal

Un decoder sobre el backbone congelado (3.52 M parámetros por modelo, 10.6 M el ensamble), como **ensamble de 3 semillas +
inferencia multiescala + sesgo por clase ajustado en validación** (la combinación registrada H0e, que cumplió la regla de inclusión;
su uso como titular es una **propuesta pendiente de aprobación del equipo**),
obtiene **0.688 / 0.739 / 0.939** de mIoU en M1 / M2 / M3. Es **comparable** a lo publicado (SegFormer-B3 0.69/0.74/0.93 y
UPerNet-Swin-S 0.70/0.74/0.94, 47–81 M parámetros, otro protocolo): las cifras publicadas caen dentro de los IC 95 %. No es una mejora demostrada.

| Modelo (mIoU en test de expertos) | M1 | M2 | M3 | Estatus |
|---|---|---|---|---|
| Sonda lineal, 4.6 k parámetros (ronda 1) | 0.674 | 0.723 | 0.862 | registrada |
| DeepLabV3-R50 ImageNet, 3 épocas, 1 semilla (ronda 1) | 0.667 | 0.713 | 0.815 | registrada |
| Decoder, modelos individuales (control) | 0.682 | 0.732 | 0.904 | registrada |
| Decoder, ensamble | 0.685 | 0.735 | 0.930 | pasa la regla (H0c) |
| **Decoder, ensamble + multiescala + sesgo** | **0.688** | **0.739** | **0.939** | **titular propuesto (H0e)** |
| Decoder, ensamble + multiescala, sin sesgo | 0.691 | 0.743 | 0.953 | post hoc: se fijó como comparador de H5c y H6 después de ver M1–M3 |
| ViT-B/16 supervisado, mismo decoder, ens. + m.e. | 0.676 | 0.724 | 0.858 | H6 |
| SegFormer-B3 propio, 1024 px, 7 épocas | 0.679 | 0.727 | 0.842 | H4c |

Otros resultados (Δ [IC 95 %]):

* **Apariencia:** ninguna transformación sube el mIoU de la sonda en M1, M2 o T más de 0.004.
* **LoRA en T:** bloques tardíos − tempranos +0.033 [+0.023, +0.044] (cumple la regla; la tasa de aprendizaje difiere por zona). En M1/M2: +0.009 y +0.012, descriptivos; no pasan Holm.
* **Sonda − DeepLabV3:** M1 +0.007 [−0.008, +0.025]; T −0.005 [−0.019, +0.010]. Inconcluso en ambos.
* **DINOv3 − ViT supervisado (T):** +0.022 [+0.002, +0.045], p de Holm 0.06. No cumple el criterio.
* **Frente a SegFormer-B3 propio (T_conf):** +0.053, pero **no es robusto** (con bloques de 100: [−0.025, +0.158]).
* **Errores:** sonda 0.862 en píxeles etiquetados por 3 expertos y 0.546 en el resto de M1; en píxeles predichos `big_rock`, la confianza supera al acierto en 0.67.
* **Confirmación de la receta (H3, T_conf):** +0.009 [+0.004, +0.015] sobre el decoder por semillas. El IC excluye 0, pero el criterio registrado (además |Δ| ≥ 0.01) **no se cumple**. M1 +0.006 [+0.002, +0.011], menos de lo esperado. T_conf y M1–M3 ya se habían usado, y el modo de cálculo se fijó después (`hipotesis_ronda3e.json`).
* **Fase A:** parámetros, FLOPs, latencia y memoria (`raw/a/teardown.json`); campo receptivo efectivo y PCA sobre Marte (`fase_a/`). El gradiente en el parche propio cae de 0.30 (bloque 3) a 0.017 (bloque 12).
* **Sin ejecutar al 26/11:** H1 (768 px; sustituida por 1024 px) y H2a–c (otras adaptaciones), registradas.

## Rondas

| Ronda | Entrenamiento / decisión | Contenido | Reglas | Veredictos |
|---|---|---|---|---|
| Estudio por capas (previo) | 15,564 img | Sonda por capa, decoder, ajuste fino, DINOv2, ViT aleatorio | commit `34a2d09`: `results/final_run/` | `results/estudio_principal/posthoc_final_run.csv` (relectura) |
| 1 | 15,564 img; M1–M3 | P1, P2, P3, DeepLabV3 | `hipotesis_registradas.json`, `hipotesis_datos_completos.json` | `veredictos.csv` |
| 2 | 12,997 img; T = 2,000 | Repetición de P1/P2 en T; decoder × LoRA × Lovász; DeepLabV3 más largo | `hipotesis_ronda2.json` | `veredictos_ronda2.csv` |
| 3 | pesos de la ronda 2; T_dev (14 bloques) y T_conf (6) | Sesgo, TTA, ensamble (R3-0); 1024 px y SegFormer-B3 (E4); aumento de escala (E5); confirmación H3 | `hipotesis_ronda3.json`, `…3b.json`, `…3c.json`, `…3e.json` | `veredictos_ronda3.csv`, `H3_ronda3.json`, `H4c_ronda3b.json`, `sensibilidad_bloques100.json` (post hoc) |
| E6 | 12,997 img; T completo | Mismo decoder sobre ViT-B/16 supervisado | `hipotesis_ronda3d.json` | `H6_tronco.json` |

T usa las etiquetas de la comunidad (más ruidosas que las de expertos) y se creó después de ver la ronda 1; sirve para comparar modelos
entre sí, no como benchmark. M1–M3 se inspeccionaron varias veces y motivaron la ronda 3. Las reglas son archivos locales fechados,
escritos antes de cada corrida y con las rondas anteriores ya conocidas; no son un prerregistro externo.

## Entregables

| Entregable | Carpeta |
|---|---|
| E1 · Propuesta, teardown, intervención preliminar y related work | [`entregables/E1_propuesta/`](entregables/E1_propuesta/) |
| E2 · Resumen, póster y presentación para WAIMLAp | [`entregables/E2_poster_waimlap/`](entregables/E2_poster_waimlap/) |
| E3 · Artículo de taller (fuente LaTeX) | [`entregables/E3_articulo/`](entregables/E3_articulo/) |
| Cuaderno de decisiones | [`DESIGN_LOG.md`](DESIGN_LOG.md) |

Detalle de cada archivo y de qué rondas cubre: [`entregables/README.md`](entregables/README.md).

## Estructura del repositorio

```
entregables/       E1, E2 y E3
notebooks/         estudio_principal/: código que produjo los resultados (índice en su README)
                   version_simple/: método mínimo para estudiarlo
                   GUIA_DEL_CODIGO.md: cómo leer el código
results/           estudio_principal/: tablas, veredictos, figuras, matrices de confusión por imagen (raw/) y Fase A (fase_a/)
DESIGN_LOG.md      cuaderno de decisiones
requirements.txt
```

## Reproducir

El entrenamiento corre en Kaggle (2×T4). El análisis corre en CPU a partir de `results/estudio_principal/raw/`.

> **Aviso: los scripts de análisis escriben dentro de `results/` y sobrescriben los archivos versionados** (G3 → `veredictos_ronda3.csv`;
> G4 → `H6_tronco.json`; G5 → `sensibilidad_bloques100.json`; C y F → tablas, veredictos y figuras). Ejecútalos sobre una **copia** del
> repositorio y compara con los originales. `H4c_ronda3b.json` y `H3_ronda3.json` están congelados: G3 y G6 solo los calculan si no existen; no los borres.

```bash
pip install -r requirements.txt                                   # torch CPU basta para el análisis
mkdir -p ../copia_analisis && cp -r notebooks results ../copia_analisis/
cd ../copia_analisis                                              # trabajar sobre una copia

python notebooks/estudio_principal/C_resultados.py                # ronda 1
python notebooks/estudio_principal/F_ronda2_resultados.py         # ronda 2
python notebooks/estudio_principal/G3_ronda3_resultados.py        # ronda 3: veredictos H0, H4, H5   (usa raw/e y raw/r3)
python notebooks/estudio_principal/G4_tronco.py                   # E6: H6                           (usa raw/e y raw/r3)
python notebooks/estudio_principal/G5_sensibilidad.py             # post hoc: bloques de 100 imágenes
python notebooks/estudio_principal/G6_H3.py                       # H3: en la copia, solo muestra el resultado congelado
```

`G3` y `F` admiten `A4M_BASE` para apuntar a otra carpeta de resultados (entrada y salida); `G4`, `G5` y `G6` no.
`C_resultados.py` solo regenera `posthoc_final_run.csv` si existe `results/final_run/`. Esa carpeta no está en el árbol actual; las cifras del estudio
por capas (ViT aleatorio, DINOv2, bloque por bloque, N = 2,000 y 4,000) se reproducen desde el commit `34a2d09`
(`git show 34a2d09:results/final_run/<archivo>`; el cuaderno es `notebooks/ai4mars_dinov3_final.py` en ese commit).

### Entrenamiento (Kaggle)

| Corrida | Script | Salida (`raw/`) |
|---|---|---|
| Rondas 1 y 2 | `A_datos_y_errores`, `B_modelo`, `D_baseline`, `E_ronda2` | `a`, `b`, `d`, `a_T`, `b_T`, `d_T`, `e` |
| R3-0 (solo inferencia) | `E3_0_inferencia.py` | `r3/R30_*` |
| E4: 1024 px y SegFormer-B3 | `E4_1024.py` (`R4_EXP=1` o `2`) | `r3/R41_*`, `r3/R42_*` |
| E5: aumento de escala | `E5_escala.py` | `r3/R51_*` |
| E6: ViT supervisado | `E6_tronco.py` | `r3/R61_*` |
| Fase A: campo receptivo y PCA (CPU, sin entrenar; requiere datos y pesos) | `R7_campo_receptivo.py` | `../fase_a/` |

`build_kaggle_r3.py` genera los cuadernos de la ronda 3. `E3_entrenar.py` (H1, H2) está escrito pero no se ejecutó.
En las corridas completas de E4 se usaron 2 semillas y 7 épocas (enmienda en `hipotesis_ronda3b.json`; para repetirlas, `R4_SEEDS=0,1` y `R4_EPOCHS=7`).

Limitaciones de reproducción: los pesos de DINOv3 requieren aceptar su licencia; los pesos entrenados en la ronda 2, necesarios para
R3-0, no se publican (hay que volver a entrenar con `E_ronda2`); los datos se leyeron de un espejo de AI4Mars en Kaggle.

## Entorno y semillas

* Análisis: `requirements.txt` (versiones mínimas probadas con Python 3.12). Las cifras se recalcularon desde `raw/` con asistencia de IA (Python 3.12.10,
  numpy 2.5.5, torch 2.15.0, CPU); la verificación del equipo está pendiente.
* Entrenamiento: imagen de Kaggle, 2 × Tesla T4. La ronda 1 usó torch 2.11.0+cu128; las versiones de las rondas 2 y 3 no están fijadas en el repositorio.
* Semillas de entrenamiento: 0, 1, 2 (sonda y decoders); 0, 1 (LoRA por zona, 1024 px y SegFormer-B3); 0 (DeepLabV3).
* Particiones: bloques de val y T con `default_rng(12345)`; T_dev/T_conf con `default_rng(20261123)`.
* Fase A: direcciones aleatorias con `torch.Generator().manual_seed(0)`; imágenes equiespaciadas.
* Bootstrap: 2,000 remuestreos, semilla 0; bloques de 10 imágenes (H6: bloques de 100).

## Datos y licencias

No se incluyen datos ni pesos. AI4Mars: CC BY 4.0 en Zenodo (v0.6, DOI 10.5281/zenodo.15995036). DINOv3: DINOv3 License (exige declarar su uso en
publicaciones y restringe, entre otros, usos militares). ViT-B/16 supervisado (`google/vit-base-patch16-384`): Apache 2.0. SegFormer MiT-B3
(`nvidia/mit-b3`): licencia SegFormer de NVIDIA.
