# Código del estudio

El entrenamiento corre en Kaggle (2×T4); el análisis corre en CPU. Los `.ipynb` (rondas 1 y 2) se generan desde los `.py` con `build_kaggle.py`; las rondas posteriores están como `.py` (**la fuente es siempre el `.py`**). Cómo leer el código: [`../GUIA_DEL_CODIGO.md`](../GUIA_DEL_CODIGO.md). Cómo reproducir: [README principal](../../README.md).

| Archivo | Qué hace | Salida (`results/estudio_principal/`) |
|---|---|---|
| `a4m_lib.py`, `a4m_stats.py` | Datos, particiones, entrenamiento, métricas; bootstrap pareado y reglas de decisión | — |
| `A_datos_y_errores` | Teardown, P1 (apariencia), datos de P3 | `raw/a`, `raw/a_T` |
| `B_modelo` | P2: LoRA por profundidad (early / mid / late) | `raw/b`, `raw/b_T` |
| `D_baseline` | DeepLabV3-R50 con y sin preentrenamiento | `raw/d`, `raw/d_T` |
| `C_resultados` | Análisis ronda 1 (CPU): tablas, figuras, veredictos | `*_table.csv`, `veredictos.csv`, `figures/` |
| `E_ronda2` | Diseño 2×2 (decoder / LoRA × CE / Lovász) | `raw/e`, `R2_table.csv`, `figures_ronda2/` |
| `F_ronda2_resultados.py` | Análisis ronda 2 (CPU): veredictos | `veredictos_ronda2.csv` |
| `r3_lib.py` | Piezas de la ronda 3: modelo, TTA, sesgo por clase, partición T_dev / T_conf | — |
| `E3_0_inferencia.py` | R3-0: sesgo, TTA y ensamble sobre los pesos de la ronda 2 (solo inferencia) | `raw/r3/R30_*` |
| `E3_entrenar.py` | H1 y H2 (768 px, otras adaptaciones). **Escrito, no ejecutado** | — |
| `E4_1024.py` | DINOv3 a 1024 px y SegFormer-B3 | `raw/r3/R41_*`, `raw/r3/R42_*` |
| `E5_escala.py` | Aumento de escala 0.5–2 | `raw/r3/R51_*` |
| `E6_tronco.py` | Mismo decoder sobre ViT-B/16 supervisado | `raw/r3/R61_*` |
| `R7_campo_receptivo.py` | Fase A: campo receptivo efectivo y PCA | `fase_a/` |
| `G3_ronda3_resultados.py` | Análisis ronda 3 (CPU): veredictos | `veredictos_ronda3.csv`, `H4c_ronda3b.json` |
| `G4_tronco.py` | Análisis de E6 (H6) | `H6_tronco.json` |
| `G5_sensibilidad.py` | Sensibilidad post hoc con bloques de 100 | `sensibilidad_bloques100.json` |
| `G6_H3.py` | Confirmación de la receta (H3) | `H3_ronda3.json` |
| `H_figuras.py` | Figuras de presentación a partir de los veredictos (no recalcula) | `figures/resumen_contrastes_*.png`, `figures_ronda2/qualitative_en.png` |
| `build_kaggle.py`, `build_kaggle_r3.py` | Generan los cuadernos de Kaggle (no suben nada) | — |
| `DISENO_RONDA3.md` | Diseño de la ronda 3, escrito antes de correrla | — |
| `hipotesis_*.json` | Reglas de decisión escritas antes de correr | — |

Antes de ejecutar los scripts de análisis, leer el aviso del README principal: sobrescriben archivos de `results/`.

Sufijo `_T`: ronda 2 (conjunto T). `a4m_lib.py` importa `torch` aunque el análisis no entrene; sirve la versión CPU.
