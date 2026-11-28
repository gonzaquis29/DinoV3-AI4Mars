# Entregables del curso

Deep Learning (INF659), PUCP, 2026-2. Las fechas son las del enunciado del curso.

| Entregable | Fecha límite | Carpeta |
|---|---|---|
| **E1** · Propuesta, teardown, intervención preliminar, cuaderno de decisiones y related work inicial | 12/10/2026 | [`E1_propuesta/`](E1_propuesta/) |
| **E2** · Registro de póster y presentación en WAIMLAp, con defensa | 16/10/2026 (registro); 18–20/11/2026 (presentación) | [`E2_poster_waimlap/`](E2_poster_waimlap/) |
| **E3** · Entrega del trabajo y artículo de taller (4–8 páginas, IEEE) | 16/11/2026 (trabajo); 30/11/2026 (artículo) | [`E3_articulo/`](E3_articulo/) |

La entrega del trabajo de E3 es este repositorio: ver el [README principal](../README.md).

## E3 · Artículo

| Archivo | Contenido |
|---|---|
| [`Articulo.pdf`](E3_articulo/Articulo.pdf) | **Artículo final**, 8 páginas, formato IEEE (rondas 1–3 y E6) |
| [`main.tex`](E3_articulo/main.tex) | Fuente LaTeX |
| [`IEEEtran.cls`](E3_articulo/IEEEtran.cls) | Clase IEEE |

El PDF se generó con [Tectonic](https://tectonic-typesetting.github.io/). Para compilarlo, desde `E3_articulo/` (las figuras se toman de `results/`):

```bash
tectonic -X compile main.tex
```

En Overleaf, subir `main.tex` e `IEEEtran.cls` junto con `fig_campo_receptivo.png`, `fig_pca_marte.png`, `P3_calibracion.png` y
`qualitative_en.png` (todas en `results/estudio_principal/`), al mismo nivel que `main.tex`.

## E2 · Póster WAIMLAp

| Archivo | Contenido |
|---|---|
| [`Poster.pdf`](E2_poster_waimlap/Poster.pdf) / [`.pptx`](E2_poster_waimlap/Poster.pptx) | Póster A0, versión final del 19/11/2026. Cubre las rondas 1 y 2 |
| [`Abstract.pdf`](E2_poster_waimlap/Abstract.pdf) / [`.docx`](E2_poster_waimlap/Abstract.docx) | Resumen extendido (plantilla WAIMLAp). Cubre la ronda 1 |
| [`Presentacion.pdf`](E2_poster_waimlap/Presentacion.pdf) / [`.pptx`](E2_poster_waimlap/Presentacion.pptx) | Presentación de avance (02/11/2026) |

Los documentos de E2 reflejan el estado del estudio en su fecha. Las cifras vigentes son las del artículo y del README principal.

<p align="center">
  <a href="E2_poster_waimlap/Poster.pdf"><img src="E2_poster_waimlap/Poster_vista.png" alt="Vista previa del póster" width="520"></a>
</p>

## E1 · Propuesta

| Archivo | Contenido |
|---|---|
| [`Propuesta_E1.docx`](E1_propuesta/Propuesta_E1.docx) | Pregunta, método, hipótesis iniciales y plan |
| [`Related_work_E1.docx`](E1_propuesta/Related_work_E1.docx) | Related work inicial: DINO, DINOv2, DINOv3, AI4Mars y trabajos sobre terreno marciano |
| [`Baselines_E1.docx`](E1_propuesta/Baselines_E1.docx) | Baselines publicados sobre AI4Mars y cómo leer sus cifras |
| [`Design_log_E1.docx`](E1_propuesta/Design_log_E1.docx) | Cuaderno de decisiones de E1. La versión vigente es [`DESIGN_LOG.md`](../DESIGN_LOG.md) |
| [`G4_Teardown.ipynb`](E1_propuesta/G4_Teardown.ipynb) | Teardown de la arquitectura, ejecutado (conserva las salidas) |
| [`dinov3-ai4mars-e1.ipynb`](E1_propuesta/dinov3-ai4mars-e1.ipynb) | Intervención preliminar: análisis por capa de DINOv3 congelado. Guardado sin salidas |
