<div align="center">

# ¿Cómo se extienden a Marte las features de DINOv3?

**How Do Web-Pretrained DINOv3 Features Extend to Martian Terrain? Appearance, Adaptation and Errors on AI4Mars**

Gonzalo Quispe · Gustavo Meza · David Rodríguez<br>
Pontificia Universidad Católica del Perú · Deep Learning (INF659), 2026-2

[**Artículo (PDF)**](entregables/E3_articulo/Articulo.pdf) &nbsp;·&nbsp;
[**Póster**](entregables/E2_poster_waimlap/Poster.pdf) &nbsp;·&nbsp;
[**Presentación**](entregables/E2_poster_waimlap/Presentacion.pdf) &nbsp;·&nbsp;
[**Cuaderno de decisiones**](DESIGN_LOG.md) &nbsp;·&nbsp;
[**Guía del código**](notebooks/GUIA_DEL_CODIGO.md)

</div>

![Imágenes de AI4Mars, etiqueta de expertos y predicciones de cuatro variantes sobre DINOv3](results/estudio_principal/figures_ronda2/qualitative_en.png)

<p align="center"><sub>Primeras dos de seis imágenes de M1 elegidas a intervalos regulares, sin mirar resultados (ronda 2, semilla 0).</sub></p>

## Abstract

We study how a frozen DINOv3 ViT-B/16, pretrained on web images, transfers to four-class terrain segmentation on **AI4Mars**
(Curiosity NavCam: soil, bedrock, sand, big rock) from three angles: image **appearance**, **where** to adapt the network with LoRA,
and **where it fails**. A small decoder on the frozen backbone reaches **0.688 / 0.739 / 0.939 mIoU** on the expert test sets M1 / M2 / M3,
comparable to published end-to-end networks of 47–81 M parameters evaluated under a different protocol. No appearance transform improves
a linear probe by more than 0.004 mIoU, adapting late blocks beats adapting early ones on a held-out set, and errors concentrate on the
rare class and on pixels that fewer experts labelled. This is a controlled study with dated decision rules and reported negative results,
not a new method.

## Resultados

### Test de expertos (mIoU)

| Modelo | Parámetros entrenados | M1 | M2 | M3 | Estatus |
|---|---|---|---|---|---|
| Sonda lineal sobre DINOv3 congelado (ronda 1) | 4.6 k | 0.674 | 0.723 | 0.862 | registrada |
| DeepLabV3-R50 ImageNet, 3 épocas, 1 semilla (ronda 1) | 39.6 M | 0.667 | 0.713 | 0.815 | registrada |
| Decoder, modelos individuales | 3.5 M | 0.682 | 0.732 | 0.904 | control |
| Decoder, ensamble de 3 | 10.6 M | 0.684 | 0.735 | 0.930 | pasa la regla (H0c) |
| **Decoder, ensamble + multiescala + sesgo por clase** | **10.6 M** | **0.688** | **0.739** | **0.939** | **resultado principal (H0e)** |
| Decoder, ensamble + multiescala, sin sesgo | 10.6 M | 0.691 | 0.743 | 0.953 | post hoc |
| ViT-B/16 supervisado, mismo decoder, ens. + multiescala | 10.6 M | 0.676 | 0.724 | 0.858 | comparador (H6) |
| SegFormer-B3 entrenado por nosotros, 1024 px, 7 épocas | red completa | 0.679 | 0.727 | 0.842 | comparador (H4c) |
| SegFormer-B3 publicado¹ | red completa | 0.69 | 0.74 | 0.93 | otro protocolo |
| UPerNet-Swin-S publicado¹ | red completa | 0.70 | 0.74 | 0.94 | otro protocolo |

<sub>¹ Mohammad et al., iSpaRo 2025: sin semillas ni intervalos, otro split. Sus cifras caen dentro de nuestros IC 95 %. Leemos nuestro resultado como <b>comparable</b>, no como una mejora demostrada.</sub>

### Qué mueve el mIoU y qué no

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/estudio_principal/figures/resumen_contrastes_oscuro.png">
  <img alt="Diferencias de mIoU con intervalos de confianza del 95 % y veredicto de cada contraste" src="results/estudio_principal/figures/resumen_contrastes_claro.png">
</picture>

<sub>Regla fijada antes de cada corrida: <b>real</b> si el IC 95 % excluye 0 y |Δ| ≥ 0.01; <b>equivalente</b> si todo el IC cae en (−0.01, +0.01); <b>inconcluso</b> en otro caso (con corrección de Holm donde se registró). H6 usa bloques de 100 imágenes; el resto, de 10. No se grafica H4c (frente a SegFormer-B3 propio, +0.053 en T<sub>conf</sub>) porque no es robusta: con bloques de 100 su IC es [−0.025, +0.158].</sub>

### Cinco hallazgos

1. **La apariencia no es el cuello de botella.** Ninguna transformación sube el mIoU de la sonda en M1, M2 o T más de 0.004.
2. **Importa dónde adaptar.** En T, LoRA en los bloques tardíos supera a los tempranos por +0.033 [+0.023, +0.044]. La tasa de aprendizaje difiere por zona y en los conjuntos de expertos la brecha (≈ 0.01) no sobrevive la corrección.
3. **La receta gana poco.** Frente al decoder individual, +0.009 [+0.004, +0.015] en T<sub>conf</sub>: el IC excluye 0, pero no alcanza el criterio registrado de 0.01.
4. **La comparación entre preentrenamientos favorece a DINOv3** por +0.022 [+0.002, +0.045] sobre un ViT supervisado, sin pasar la corrección de Holm (p = 0.06).
5. **Los errores se concentran.** La sonda logra 0.862 en píxeles etiquetados por 3 expertos y 0.546 en el resto de M1; donde predice `big_rock`, su confianza supera al acierto en 0.67.

## Método

```mermaid
flowchart LR
    A["Imagen NavCam<br/>gris, 512 px"] --> B["DINOv3 ViT-B/16<br/>congelado, 12 bloques"]
    L["LoRA rango 8<br/>temprano / medio / tardío"] -. adapta .-> B
    B -->|tokens finales| C["Sonda lineal<br/>4.6 k parámetros"]
    B -->|"bloques 3, 6, 9, 12"| D["Decoder<br/>3.52 M parámetros"]
    D --> E["Ensamble, multiescala<br/>y sesgo por clase"]
    C --> F["mIoU con bootstrap<br/>pareado por bloques"]
    E --> F
```

| Etapa | Entrenamiento / decisión | Contenido | Reglas registradas | Resultados |
|---|---|---|---|---|
| Estudio por capas (previo) | 15,564 imágenes | Sonda por capa, decoder, ajuste fino, DINOv2, ViT aleatorio | commit `34a2d09` | `posthoc_final_run.csv` |
| Ronda 1 | 15,564; M1–M3 | Apariencia (P1), LoRA por profundidad (P2), errores (P3), DeepLabV3 | `hipotesis_registradas.json`, `hipotesis_datos_completos.json` | `veredictos.csv` |
| Ronda 2 | 12,997; T = 2,000 | Repetición en T; decoder × LoRA × pérdida Lovász | `hipotesis_ronda2.json` | `veredictos_ronda2.csv` |
| Ronda 3 | T<sub>dev</sub> (14 bloques) y T<sub>conf</sub> (6) | Sesgo, TTA, ensamble; 1024 px; escala; confirmación H3 | `hipotesis_ronda3.json`, `…3b`, `…3c`, `…3e` | `veredictos_ronda3.csv`, `H3_ronda3.json`, `H4c_ronda3b.json` |
| E6 | 12,997; T completo | Mismo decoder sobre ViT-B/16 supervisado | `hipotesis_ronda3d.json` | `H6_tronco.json` |

El análisis de arquitectura (parámetros, FLOPs, latencia y memoria por bloque, campo receptivo efectivo y PCA de features) está en
`results/estudio_principal/` (`raw/a/teardown.json`, `fase_a/`) y en la sección IV del artículo.

## Entregables

| Entregable | Contenido |
|---|---|
| [**E1 · Propuesta**](entregables/E1_propuesta/) | Propuesta, teardown, intervención preliminar, related work y baselines |
| [**E2 · WAIMLAp**](entregables/E2_poster_waimlap/) | Resumen extendido, póster A0 y presentación |
| [**E3 · Artículo**](entregables/E3_articulo/) | Artículo IEEE de 8 páginas y su fuente LaTeX |

Detalle de cada archivo y de qué rondas cubre: [`entregables/README.md`](entregables/README.md).

## Estructura

```
entregables/       E1, E2 y E3
notebooks/         estudio_principal/  código que produjo los resultados (índice en su README)
                   version_simple/     el método en unas 100 líneas, con fines didácticos
results/           estudio_principal/  tablas, veredictos, figuras, matrices de confusión por imagen (raw/) y fase_a/
DESIGN_LOG.md      cuaderno de decisiones y declaración de uso de IA
requirements.txt
```

## Reproducir el análisis

El análisis corre en CPU a partir de las matrices de confusión por imagen versionadas en `results/estudio_principal/raw/`; no necesita datos ni pesos.

> [!WARNING]
> Los scripts de análisis **sobrescriben** archivos de `results/`. Ejecútalos sobre una copia y compara con los originales.

```bash
pip install -r requirements.txt
mkdir -p ../copia_analisis && cp -r notebooks results ../copia_analisis/
cd ../copia_analisis

python notebooks/estudio_principal/C_resultados.py            # ronda 1
python notebooks/estudio_principal/F_ronda2_resultados.py     # ronda 2
python notebooks/estudio_principal/G3_ronda3_resultados.py    # ronda 3: H0, H4, H5
python notebooks/estudio_principal/G4_tronco.py               # E6: H6
python notebooks/estudio_principal/G5_sensibilidad.py         # post hoc: bloques de 100
python notebooks/estudio_principal/G6_H3.py                   # H3 (muestra el resultado congelado)
python notebooks/estudio_principal/H_figuras.py               # figuras de presentación
```

**Comprobado el 28/11/2026** sobre una copia (Python 3.12.10, CPU, pocos minutos): las 11 tablas y veredictos que los scripts de análisis
regeneran salieron iguales a los versionados (tolerancia 1e-9). `H3_ronda3.json` y `H4c_ronda3b.json` están congelados y no se recalculan;
`R2_table.csv` lo escribe el entrenamiento; `posthoc_final_run.csv` necesita `results/final_run/`, disponible en el commit `34a2d09`
(`git show 34a2d09:results/final_run/<archivo>`).

<details>
<summary><b>Entrenamiento en Kaggle (2 × T4)</b></summary>

<br>

| Corrida | Script | Salida (`raw/`) |
|---|---|---|
| Rondas 1 y 2 | `A_datos_y_errores`, `B_modelo`, `D_baseline`, `E_ronda2` | `a`, `b`, `d`, `a_T`, `b_T`, `d_T`, `e` |
| R3-0 (solo inferencia) | `E3_0_inferencia.py` | `r3/R30_*` |
| 1024 px y SegFormer-B3 | `E4_1024.py` (`R4_EXP=1` o `2`) | `r3/R41_*`, `r3/R42_*` |
| Aumento de escala | `E5_escala.py` | `r3/R51_*` |
| ViT supervisado | `E6_tronco.py` | `r3/R61_*` |
| Campo receptivo y PCA (CPU) | `R7_campo_receptivo.py` | `../fase_a/` |

`build_kaggle.py` y `build_kaggle_r3.py` generan las carpetas de Kaggle. Las corridas de 1024 px usaron 2 semillas y 7 épocas
(enmienda en `hipotesis_ronda3b.json`; para repetirlas, `R4_SEEDS=0,1` y `R4_EPOCHS=7`). `E3_entrenar.py` (H1, H2) está escrito pero no se ejecutó.

**Para reentrenar:** los pesos de DINOv3 requieren aceptar su licencia; los pesos entrenados en la ronda 2, necesarios para R3-0, no se
publican (se obtienen con `E_ronda2`); los datos se leyeron de un espejo de AI4Mars en Kaggle.

</details>

## Entorno y semillas

* **Análisis:** versiones probadas en [`requirements.txt`](requirements.txt).
* **Entrenamiento:** imagen de Kaggle, 2 × Tesla T4. La ronda 1 usó torch 2.11.0+cu128; las versiones de las rondas 2 y 3 no están fijadas en el repositorio.
* **Semillas:** 0, 1, 2 (sonda y decoders); 0, 1 (LoRA por zona, 1024 px y SegFormer-B3); 0 (DeepLabV3).
* **Particiones:** bloques de validación y T con `default_rng(12345)`; T<sub>dev</sub>/T<sub>conf</sub> con `default_rng(20261123)`.
* **Bootstrap:** 2,000 remuestreos, semilla 0; bloques de 10 imágenes (H6: de 100). Campo receptivo: `torch.Generator().manual_seed(0)`.

## Límites y ética

Un solo conjunto de datos, una cámara y un tamaño de DINOv3. Con 322 imágenes de expertos, efectos cercanos a 0.01 de mIoU rara vez se pueden
decidir. T usa etiquetas de voluntarios, más ruidosas que las de expertos, y sirve para comparar modelos, no como benchmark. M1–M3 se
inspeccionaron varias veces y motivaron la ronda 3. Las reglas de decisión son archivos locales fechados antes de cada corrida, no un
prerregistro externo. Como `big_rock` se pierde y se predice en falso con alta confianza, **estos modelos no deben usarse para detectar
peligros sin salvaguardas independientes.** La discusión completa está en la sección V del artículo.

## Datos y licencias

No se redistribuyen datos ni pesos.

| Recurso | Licencia |
|---|---|
| AI4Mars v0.6, Zenodo, [DOI 10.5281/zenodo.15995036](https://doi.org/10.5281/zenodo.15995036) | CC BY 4.0 |
| DINOv3 (Meta) | DINOv3 License: exige declarar su uso en publicaciones y restringe, entre otros, usos militares |
| `google/vit-base-patch16-384` | Apache 2.0 |
| SegFormer MiT-B3 (`nvidia/mit-b3`) | Licencia SegFormer de NVIDIA |

Las imágenes de Marte que aparecen en las figuras proceden de AI4Mars (NASA/JPL). El código de este repositorio no tiene una licencia de uso
publicada: para reutilizarlo, contactar a los autores.

## Uso de IA

El código, las corridas y los borradores se prepararon con asistencia de Claude (Anthropic) a petición del equipo; el detalle por decisión está en el
[cuaderno de decisiones](DESIGN_LOG.md). Los autores son responsables del contenido.
