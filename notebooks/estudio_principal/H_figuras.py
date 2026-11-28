"""Figuras de presentación (README y artículo). Solo lee resultados ya versionados; no recalcula nada.

    python notebooks/estudio_principal/H_figuras.py

* figures/resumen_contrastes_{claro,oscuro}.png : Δ mIoU [IC 95 %] y veredicto registrado de los contrastes principales (README).
* figures_ronda2/qualitative_en.png             : dos primeras filas de 6d_cualitativo.png con títulos en inglés y leyenda (artículo).
"""
import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import blended_transform_factory
from PIL import Image

B = Path(__file__).resolve().parents[2] / "results" / "estudio_principal"
NUM = r"([+\-−]\d\.\d+)"


# %% 1. Lectura de los veredictos
def _rows(name):
    with open(B / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def r2(hip, patron):
    """(delta, lo, hi, veredicto) escrito en la columna `evidencia` de veredictos_ronda2.csv, justo después de `patron`."""
    texto = next(r["evidencia"] for r in _rows("veredictos_ronda2.csv") if r["hipótesis"].startswith(hip))
    m = re.search(re.escape(patron) + rf"\s*{NUM} \[{NUM}, {NUM}\] (\w+)", texto)
    if not m:
        raise ValueError(f"no encuentro «{patron}» en {hip}")
    return (*(float(x.replace("−", "-")) for x in m.groups()[:3]), m[4])


def r3(hip, contraste):
    r = next(r for r in _rows("veredictos_ronda3.csv") if r["hip"] == hip and contraste in r["contraste"])
    return float(r["delta"]), float(r["lo"]), float(r["hi"]), r["label_holm"] or r["label"]


def h3():
    d = json.loads((B / "H3_ronda3.json").read_text(encoding="utf-8"))["mIoU"]
    return d["delta"], d["lo"], d["hi"], d["label"]


def h6():
    d = next(r for r in json.loads((B / "H6_tronco.json").read_text(encoding="utf-8")) if r["contraste"] == "semillas")
    return d["delta"], d["lo"], d["hi"], d["label"]


GRUPOS = [
    ("Apariencia de la imagen (P1)", [
        ("CLAHE − original", "T", r2("HRA (", "clahe T")),
        ("Estandarización − original", "T", r2("HRA (", "standardize T")),
        ("Desenfoque − original", "T", r2("HRAb", "blur − original T")),
    ]),
    ("Dónde adaptar y qué entrenar (P2, ronda 2)", [
        ("LoRA tardío − temprano", "T", r2("HRW", "late−early T")),
        ("LoRA tardío − intermedio", "T", r2("HRW", "late−mid T")),
        ("LoRA sobre el decoder", "T", r2("HR2", "T:")),
        ("Pérdida Lovász − entropía cruzada", "T", r2("HR1", "mIoU global T")),
    ]),
    ("Receta e intervenciones (ronda 3)", [
        ("Ensamble de 3 semillas", "T_dev", r3("H0c", "ensamble")),
        ("Receta completa − control (H3)", "T_conf", h3()),
        ("Entrada de 1024 px − 512 px", "T_dev", r3("H4a", "mIoU")),
        ("Aumento de escala (decide H5c)", "T_dev", r3("H5c", "DECIDE")),
    ]),
    ("Comparación entre modelos", [
        ("Sonda lineal − DeepLabV3", "T", r2("HRB", "T:")),
        ("DINOv3 − ViT supervisado (H6)", "T", h6()),
    ]),
]

TEMAS = {
    "claro": dict(fondo="#ffffff", texto="#191919", suave="#666666", rejilla="#e6e6e6", banda="#f0f0f0", real="#257de0", equivalente="#00a383", inconcluso="#7a7a7a"),
    "oscuro": dict(fondo="#0d1117", texto="#efefef", suave="#9c9c9c", rejilla="#262c36", banda="#1b212b", real="#338ced", equivalente="#00a888", inconcluso="#9c9c9c"),
}
MARCA = {"real": ("o", True), "equivalente": ("s", True), "inconcluso": ("o", False)}


# %% 2. Gráfico de contrastes
def contrastes(nombre, c):
    filas = []
    for grupo, items in GRUPOS:
        filas.append((grupo, None))
        filas += [(None, it) for it in items]
    n = len(filas)
    fig, ax = plt.subplots(figsize=(10, 0.36 * n + 1.35), dpi=180)
    fig.patch.set_facecolor(c["fondo"])
    ax.set_facecolor(c["fondo"])
    fig.subplots_adjust(left=0.40, right=0.80, top=1 - 0.42 / fig.get_figheight(), bottom=0.62 / fig.get_figheight())
    ax.axvspan(-0.01, 0.01, color=c["banda"], zorder=0, lw=0)
    ax.axvline(0, color=c["suave"], lw=0.8, zorder=1)
    t = ax.get_yaxis_transform()                                       # x en fracción del eje
    izq = blended_transform_factory(fig.transFigure, ax.transData)     # x en fracción de la figura
    for y, (grupo, it) in enumerate(filas):
        if grupo:
            ax.text(0.015, y, grupo, transform=izq, ha="left", va="center", fontsize=9.5, fontweight="bold", color=c["texto"], clip_on=False)
            continue
        etiqueta, conjunto, (d, lo, hi, v) = it
        marca, llena = MARCA[v]
        ax.plot([lo, hi], [y, y], color=c[v], lw=2, solid_capstyle="round", zorder=2)
        ax.plot(d, y, marca, ms=7, mec=c[v], mew=1.6, mfc=c[v] if llena else c["fondo"], zorder=3)
        ax.text(0.03, y, etiqueta, transform=izq, ha="left", va="center", fontsize=9, color=c["texto"], clip_on=False)
        ax.text(0.367, y, conjunto.replace("_dev", "$_{dev}$").replace("_conf", "$_{conf}$"), transform=izq, ha="center", va="center", fontsize=8, color=c["suave"], clip_on=False)
        ax.text(1.02, y, f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]", transform=t, ha="left", va="center", fontsize=8, color=c["suave"], clip_on=False)
    ax.set_xlim(-0.025, 0.05)
    ax.set_ylim(n - 0.4, -0.6)
    ax.set_yticks([])
    ax.set_xticks(np.arange(-0.02, 0.051, 0.01))
    ax.xaxis.set_major_formatter(lambda x, _: "0" if abs(x) < 1e-9 else f"{x:+.2f}")
    ax.tick_params(axis="x", colors=c["suave"], labelsize=8, length=0)
    ax.grid(axis="x", color=c["rejilla"], lw=0.7)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Δ mIoU (IC 95 %, bootstrap pareado por bloques)", fontsize=8.5, color=c["suave"])
    leyenda = [plt.Line2D([], [], ls="none", marker=MARCA[v][0], ms=7, mec=c[v], mew=1.6, mfc=c[v] if MARCA[v][1] else c["fondo"], label=texto)
               for v, texto in (("real", "real"), ("equivalente", "equivalente"), ("inconcluso", "inconcluso"))]
    leyenda.append(plt.Rectangle((0, 0), 1, 1, color=c["banda"], label="margen ±0.01"))
    fig.legend(handles=leyenda, loc="upper left", bbox_to_anchor=(0.01, 0.995), ncol=4, frameon=False, fontsize=8.5, labelcolor=c["texto"])
    fig.savefig(B / "figures" / f"resumen_contrastes_{nombre}.png", facecolor=c["fondo"])
    plt.close(fig)


# %% 3. Figura cualitativa en inglés
def _tramos(mascara, minimo):
    d = np.diff(np.r_[0, mascara.astype(int), 0])
    return [(a, b) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)) if b - a >= minimo]


def cualitativa():
    """Recorta los paneles de las dos primeras filas de 6d_cualitativo.png (sin modificar sus píxeles) y vuelve a rotularlos."""
    img = np.asarray(Image.open(B / "figures_ronda2" / "6d_cualitativo.png").convert("RGB"))
    tinta = (img < 245).any(2)
    filas = _tramos(tinta.mean(1) > 0.5, 150)[:2]
    cols = _tramos(tinta[filas[0][0]:filas[0][1]].mean(0) > 0.9, 150)
    if len(filas) != 2 or len(cols) != 6:
        raise ValueError(f"paneles detectados: {len(filas)} filas, {len(cols)} columnas")
    titulos = ["Image", "Expert label (M1)", "Decoder, CE", "Decoder, CE + Lovász", "+ late LoRA, CE", "+ late LoRA, CE + Lovász"]
    fig, ax = plt.subplots(2, 6, figsize=(12, 4.55), dpi=200)
    fig.subplots_adjust(left=0.003, right=0.997, top=0.925, bottom=0.095, wspace=0.05, hspace=0.05)
    for r, (y0, y1) in enumerate(filas):
        for j, (x0, x1) in enumerate(cols):
            ax[r, j].imshow(img[y0:y1, x0:x1], aspect="auto", interpolation="nearest")
            ax[r, j].axis("off")
    for j, t in enumerate(titulos):
        ax[0, j].set_title(t, fontsize=10.5)
    clases = [("soil", "#A1887F"), ("bedrock", "#546E7A"), ("sand", "#FFD54F"), ("big rock", "#E53935"), ("unlabelled", "#000000")]
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, label=n) for n, c in clases], loc="lower center", ncol=5, frameon=False, fontsize=11)
    fig.savefig(B / "figures_ronda2" / "qualitative_en.png")
    plt.close(fig)


if __name__ == "__main__":
    for nombre, tema in TEMAS.items():
        contrastes(nombre, tema)
    cualitativa()
    for _, items in GRUPOS:
        for etiqueta, conjunto, (d, lo, hi, v) in items:
            print(f"{etiqueta:36s} {conjunto:7s} {d:+.3f} [{lo:+.3f}, {hi:+.3f}] {v}")
