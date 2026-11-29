<div align="center">

# ¿Cómo se extienden a Marte las features de DINOv3?

**How Do Web-Pretrained DINOv3 Features Extend to Martian Terrain? Appearance, Adaptation and Errors on AI4Mars**

Gonzalo Quispe · Gustavo Meza · David Rodríguez<br>
Pontificia Universidad Católica del Perú · Deep Learning (INF659), 2026-2

[**Artículo**](entregables/E3_articulo/Articulo.pdf) &nbsp;·&nbsp;
[**Póster**](entregables/E2_poster_waimlap/Poster.pdf) &nbsp;·&nbsp;
[**Presentación**](entregables/presentacion_final/Presentacion_final.pptx) &nbsp;·&nbsp;
[**Las recetas explicadas**](RECETAS.md) &nbsp;·&nbsp;
[**Cuaderno de decisiones**](DESIGN_LOG.md)

</div>

![Imágenes de AI4Mars, etiqueta de expertos y predicciones de cuatro variantes sobre DINOv3](results/estudio_principal/figures_ronda2/qualitative_en.png)

## Abstract

We study how a frozen DINOv3 ViT-B/16, pretrained on web images, transfers to terrain segmentation on **AI4Mars**
(soil, bedrock, sand, big rock): whether image **appearance** matters, **where** to adapt the network and **where it fails**.
A small decoder on the frozen backbone is comparable to published end-to-end networks with far fewer trained parameters.

## Resultados

mIoU en los tres conjuntos de test etiquetados por expertos:

| Modelo | Parámetros entrenados | M1 | M2 | M3 |
|---|---|---|---|---|
| Sonda lineal sobre DINOv3 congelado | 4.6 k | 0.674 | 0.723 | 0.862 |
| DeepLabV3-R50, entrenado entero (3 épocas) | 39.6 M | 0.667 | 0.713 | 0.815 |
| **Decoder sobre DINOv3, receta final** | **10.6 M** | **0.688** | **0.739** | **0.939** |
| Mismo decoder sobre ViT supervisado | 10.6 M | 0.676 | 0.724 | 0.858 |
| SegFormer-B3 publicado¹ | red completa | 0.69 | 0.74 | 0.93 |
| UPerNet-Swin-S publicado¹ | red completa | 0.70 | 0.74 | 0.94 |

<sub>¹ Mohammad et al., 2025, con otro protocolo. Leemos nuestro resultado como <b>comparable</b>, no como una mejora demostrada.</sub>

### Qué cambia el resultado

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/estudio_principal/figures/resumen_contrastes_oscuro.png">
  <img alt="Cambio en mIoU de las principales comparaciones, con intervalos de confianza del 95 %" src="results/estudio_principal/figures/resumen_contrastes_claro.png">
</picture>

<sub>Medido en el conjunto interno T o sus particiones. <b>Real</b>: el intervalo excluye 0 y el cambio es de al menos 0.01; <b>equivalente</b>: todo el intervalo cae dentro de ±0.01; <b>inconcluso</b>: lo demás.</sub>

## Hallazgos

1. **Cambiar la apariencia de las imágenes no ayuda.**
2. **Importa dónde adaptar:** en T, los bloques tardíos rinden más que los tempranos; en los conjuntos de expertos no se confirma.
3. **Los errores se concentran** en la clase rara `big_rock` y en píxeles que menos expertos etiquetaron.

## Estructura

```
entregables/       E1 propuesta, E2 póster y E3 artículo  (índice en su README)
notebooks/         código del estudio y guía para leerlo
results/           tablas, veredictos, figuras y resultados crudos
RECETAS.md         cada receta explicada, con su resultado
DESIGN_LOG.md      cuaderno de decisiones
```

## Reproducir

El análisis corre en CPU a partir de los resultados versionados, sin datos ni pesos. Los scripts **sobrescriben** `results/`, así que conviene usar una copia:

```bash
pip install -r requirements.txt
mkdir -p ../copia && cp -r notebooks results ../copia/ && cd ../copia

for s in C_resultados F_ronda2_resultados G3_ronda3_resultados G4_tronco G5_sensibilidad G6_H3 H_figuras; do
  python notebooks/estudio_principal/$s.py
done
```

* **Entorno:** Python 3.12 ([`requirements.txt`](requirements.txt)); entrenamiento en Kaggle con 2 × Tesla T4.
* **Semillas:** 0, 1, 2 (sonda y decoders); 0, 1 (LoRA, 1024 px, SegFormer-B3); 0 (DeepLabV3). Particiones: 12345 y 20261123.
* **Entrenamiento:** scripts y detalles en [`notebooks/estudio_principal/`](notebooks/estudio_principal/).

## Datos, licencias y ética

No se redistribuyen datos ni pesos. [AI4Mars](https://doi.org/10.5281/zenodo.15995036): CC BY 4.0 · DINOv3: DINOv3 License (restringe, entre otros,
usos militares) · ViT-B/16 supervisado: Apache 2.0 · SegFormer MiT-B3: licencia de NVIDIA. El código no tiene una licencia de uso publicada.

Los datos vienen de un solo rover y de etiquetas de voluntarios. **Estos modelos no deben usarse para detectar peligros sin salvaguardas independientes.**

La metodología y el diseño fueron decisión del equipo; el código y las corridas se automatizaron con IA, que también apoyó la redacción. Detalle en el [cuaderno de decisiones](DESIGN_LOG.md).
