# Entregables del curso

Deep Learning (INF659), PUCP, 2026-2. Las fechas son las del enunciado del curso.

| Entregable | Fecha límite | Carpeta |
|---|---|---|
| **E1** · Propuesta, teardown, intervención preliminar, cuaderno de decisiones y related work inicial | 12/10/2026 | [`E1_propuesta/`](E1_propuesta/) |
| **E2** · Registro de póster y presentación en WAIMLAp, con defensa | 16/10/2026 (registro); 18–20/11/2026 (presentación) | [`E2_poster_waimlap/`](E2_poster_waimlap/) |
| **E3** · Entrega del trabajo y artículo de taller (4–8 páginas, IEEE) | 16/11/2026 (trabajo); 30/11/2026 (artículo) | [`E3_articulo/`](E3_articulo/) |

La entrega del trabajo de E3 es este repositorio: ver el [README principal](../README.md).

## E1 · Propuesta

| Archivo | Contenido |
|---|---|
| `Propuesta_E1.docx` | Pregunta, método, hipótesis iniciales y plan |
| `Related_work_E1.docx` | Related work inicial: DINO, DINOv2, DINOv3, AI4Mars y trabajos sobre terreno marciano |
| `Baselines_E1.docx` | Baselines publicados sobre AI4Mars y cómo leer sus cifras |
| `Design_log_E1.docx` | Cuaderno de decisiones de E1. La versión vigente es [`DESIGN_LOG.md`](../DESIGN_LOG.md) |
| `G4_Teardown.ipynb` | Teardown de la arquitectura, ejecutado (conserva las salidas) |
| `dinov3-ai4mars-e1.ipynb` | Intervención preliminar: análisis por capa de DINOv3 congelado. Guardado sin salidas |

## E2 · Póster WAIMLAp

| Archivo | Contenido |
|---|---|
| `Abstract.pdf` / `.docx` | Resumen extendido (plantilla WAIMLAp). Solo cubre la ronda 1 |
| `Poster.pdf` / `.pptx` | Póster A0, versión final del 19/11/2026. Cubre las rondas 1 y 2 |
| `Presentacion.pdf` / `.pptx` | Presentación de avance (02/11/2026) |

Las cifras de E2 son anteriores a la ronda 3 y a E6. Las más recientes son las del artículo y del README principal.

## E3 · Artículo

| Archivo | Contenido |
|---|---|
| `main.tex` | Fuente vigente del artículo (rondas 1–3 y E6) |
| `IEEEtran.cls` | Clase IEEE |

El PDF se compila en Overleaf: subir `main.tex` e `IEEEtran.cls` junto con estas cuatro figuras (al mismo nivel que `main.tex`):

* `results/estudio_principal/fase_a/fig_campo_receptivo.png`
* `results/estudio_principal/fase_a/fig_pca_marte.png`
* `results/estudio_principal/figures/P3_calibracion.png`
* `results/estudio_principal/figures_ronda2/6d_cualitativo.png`

Compilando localmente desde `E3_articulo/`, las figuras se toman directamente de `results/`.
