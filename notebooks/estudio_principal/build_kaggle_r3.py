"""Construye las carpetas de Kaggle de la ronda 3 (no sube nada).

    KAGGLE_USER=<tu usuario> python notebooks/estudio_principal/build_kaggle_r3.py     # -> kaggle_run/v3/{lib, e30, e30-quick, e31, e31-quick, e32, e32-quick}

lib        : dataset privado NUEVO <usuario>/a4m-v3-lib con a4m_lib.py, a4m_stats.py, r3_lib.py y las hipótesis (no toca el a4m-v2-lib de las rondas anteriores)
e30        : R3-0, solo inferencia con los pesos de la ronda 2 (adjunta como fuente la salida del kernel ai4mars-v2-e-run)
e31, e32   : R3-1 (resolución 768) y R3-2 (adaptación), entrenamiento
*-quick    : lo mismo con una celda inicial A4M_QUICK=1 (pocas imágenes, 1 época): corre primero, cuesta minutos

Subir:  kaggle datasets create -p kaggle_run/v3/lib            (la primera vez; después: kaggle datasets version -p ... -m "mensaje")
        kaggle kernels push -p kaggle_run/v3/e30-quick --accelerator NvidiaTeslaT4 -t 3600
        kaggle kernels push -p kaggle_run/v3/e30       --accelerator NvidiaTeslaT4 -t 43200
"""
import json, os, shutil
from pathlib import Path

USER = os.environ.get("KAGGLE_USER", "your-kaggle-user")
here = Path(__file__).resolve().parent
out = here.parents[1] / "kaggle_run" / "v3"
V2_WEIGHTS = "ai4mars-v2-e-run"                                   # salida de la ronda 2: R2_s{0,1,2}_weights.pt y los R2_*.json/npz de referencia
DATA = ["darshannnnnn/ai4mars-raw", f"{USER}/dinov3-vitb16-lvd1689m", f"{USER}/a4m-v3-lib"]

lib = out / "lib"; lib.mkdir(parents=True, exist_ok=True)
for f in ("a4m_lib.py", "a4m_stats.py", "r3_lib.py", "hipotesis_ronda3.json", "hipotesis_ronda3b.json", "hipotesis_ronda3c.json"):
    shutil.copy(here / f, lib / f)
if (here / "final_recipe.json").exists():
    shutil.copy(here / "final_recipe.json", lib / "final_recipe.json")
json.dump({"title": "a4m-v3-lib", "id": f"{USER}/a4m-v3-lib", "licenses": [{"name": "other"}]}, open(lib / "dataset-metadata.json", "w"), indent=1)


def py_to_cells(path):
    """Divide un .py por líneas '# %%' en celdas: '# %% [markdown]' → markdown (se quita el '# ' inicial), el resto → código."""
    cells, cur, kind = [], [], None

    def flush():
        if cur and any(l.strip() for l in cur):
            src = [(l[2:] if l.startswith("# ") else l.lstrip("#")) if kind == "markdown" else l for l in cur]
            cell = {"cell_type": kind or "code", "metadata": {}, "source": src}
            if cell["cell_type"] == "code":
                cell.update(execution_count=None, outputs=[])
            cells.append(cell)
    for line in open(path, encoding="utf-8").read().splitlines(keepends=True):
        if line.startswith("# %%"):
            flush(); cur, kind = [], "markdown" if "[markdown]" in line else "code"
            if kind == "code":
                cur = [line]
        else:
            cur.append(line)
    flush()
    return cells


def setenv(**kv):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": ["import os\n"] + [f"os.environ[{k!r}] = {v!r}\n" for k, v in kv.items()]}


# slug -> (script, variables de entorno, ¿necesita la salida de la ronda 2?)
JOBS = {"e30": ("E3_0_inferencia.py", {}, True),
        "e31": ("E3_entrenar.py", {"R3_EXP": "1"}, False),
        "e32": ("E3_entrenar.py", {"R3_EXP": "2"}, False),
        "e41": ("E4_1024.py", {"R4_EXP": "1", "R4_SEEDS": "0,1", "R4_EPOCHS": "7"}, False),                  # 1024 px (hipotesis_ronda3b.json)
        "e42": ("E4_1024.py", {"R4_EXP": "2", "R4_SEEDS": "0,1", "R4_EPOCHS": "7"}, False),
        "e51": ("E5_escala.py", {}, False),
        "e61": ("E6_tronco.py", {}, False)}
for slug, (src, env, needs_r2) in JOBS.items():
    cells = py_to_cells(here / src)
    for mode in ("", "quick"):
        d = out / (f"{slug}-{mode}" if mode else slug); d.mkdir(exist_ok=True)
        pre = [setenv(**env, **({"A4M_QUICK": "1"} if mode else {}))] if (env or mode) else []
        nb = {"cells": pre + cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
        json.dump(nb, open(d / "notebook.ipynb", "w"), indent=1)
        name = f"ai4mars-v3-{slug}" + (f"-{mode}" if mode else "")
        json.dump({"id": f"{USER}/{name}", "title": name.replace("-", " "), "code_file": "notebook.ipynb", "language": "python", "kernel_type": "notebook",
                   "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True, "dataset_sources": DATA, "competition_sources": [],
                   "kernel_sources": [f"{USER}/{V2_WEIGHTS}"] if needs_r2 else [], "model_sources": [], "machine_shape": "NvidiaTeslaT4"}, open(d / "kernel-metadata.json", "w"), indent=1)
print("construido", out, sorted(p.name for p in out.iterdir()))
