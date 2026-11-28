"""Fase A: campo receptivo efectivo y visualización de features del DINOv3 ViT-B/16 sobre imágenes de Marte (solo CPU, sin entrenar).

Campo receptivo teórico: con atención global, cada token puede depender de toda la imagen desde el bloque 1. Lo que se mide aquí es el campo
receptivo EFECTIVO (Luo et al., 2016): |gradiente| de la salida del token central del bloque k respecto de cada píxel de entrada, proyectando el
token sobre direcciones aleatorias fijas y promediando sobre direcciones e imágenes de val. Las imágenes se eligen equiespaciadas, sin mirar resultados.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("A4M_NBIG", "2000")
LIB = next((f for d in range(6) for f in Path("/kaggle/input").glob("*/" * d + "a4m_lib.py")), Path.cwd() / "a4m_lib.py")
sys.path.insert(0, str(LIB.parent))
from a4m_lib import *  # noqa: E402,F403

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SIZE = 64 if SMOKE else 512
N_ERF, N_DIR, N_SHOW = (2, 2, 2) if SMOKE else (16, 4, 4)
TAPS = (3, 6, 9, 12)
torch.set_num_threads(os.cpu_count() or 2)
setup_dirs()
dev = torch.device("cpu")
ROOT = make_fake_dataset(OUT / "fake_data") if SMOKE else find_root()
SPLITS = build_splits(ROOT, n_val=6 if SMOKE else 500)
bb = load_backbone(dev)
info = bb_info(bb)
npre, patch = info["n_prefix"], info["patch"]
grid = SIZE // patch
caught = {}
for k in TAPS:
    info["blocks"][k - 1].register_forward_hook(lambda m, a, o, k=k: caught.__setitem__(k, o[0] if isinstance(o, (tuple, list)) else o))
pick = lambda pairs, n: [pairs[i] for i in np.linspace(0, len(pairs) - 1, n).round().astype(int)]
mean, std = torch.tensor(MEAN).view(1, 3, 1, 1), torch.tensor(STD).view(1, 3, 1, 1)

# ---------------------------------------------------------------- 1. campo receptivo efectivo
c = grid // 2
token = npre + c * grid + c
gen = torch.Generator().manual_seed(0)
dirs = torch.randn(N_DIR, info["C"], generator=gen)
dirs /= dirs.norm(dim=1, keepdim=True)
erf = {k: np.zeros((SIZE, SIZE)) for k in TAPS}
for n, (ip, _) in enumerate(pick(SPLITS["val"], N_ERF)):
    g = torch.from_numpy(np.array(load_gray(ip, SIZE))).float().div(255)[None, None].requires_grad_(True)
    x = (g.expand(1, 3, SIZE, SIZE) - mean) / std
    bb(pixel_values=x)
    jobs = [(k, d) for k in TAPS for d in range(N_DIR)]
    for j, (k, d) in enumerate(jobs):
        s = (caught[k][0, token] * dirs[d]).sum()
        grad, = torch.autograd.grad(s, g, retain_graph=j < len(jobs) - 1)
        a = grad[0, 0].abs().numpy().astype(np.float64)
        erf[k] += a / max(a.sum(), 1e-30) / (N_ERF * N_DIR)       # cada gradiente pesa igual: se compara la forma, no la magnitud
    print(f"campo receptivo: imagen {n + 1}/{N_ERF}", flush=True)

yy, xx = np.mgrid[0:SIZE, 0:SIZE] + 0.5
center = c * patch + patch / 2
dist = np.maximum(np.abs(yy - center), np.abs(xx - center))      # medio lado del cuadrado centrado en el parche
order = np.argsort(dist, axis=None)
inside = (np.abs(yy - center) < patch / 2) & (np.abs(xx - center) < patch / 2)


def half_side(m, q):
    cum = np.cumsum(m.ravel()[order]) / m.sum()
    return float(dist.ravel()[order][np.searchsorted(cum, q)])


uniform = np.full((SIZE, SIZE), 1.0 / SIZE ** 2)
stats = {f"bloque_{k}": dict(frac_parche_propio=float(erf[k][inside].sum() / erf[k].sum()), medio_lado_50_px=half_side(erf[k], 0.5),
                             medio_lado_90_px=half_side(erf[k], 0.9)) for k in TAPS}
stats["referencia_uniforme"] = dict(frac_parche_propio=float(inside.sum() / SIZE ** 2), medio_lado_50_px=half_side(uniform, 0.5),
                                    medio_lado_90_px=half_side(uniform, 0.9))
meta = dict(size=SIZE, patch=patch, n_imagenes=N_ERF, n_direcciones=N_DIR, conjunto="val", smoke=bool(SMOKE), stats=stats)
json.dump(meta, open(OUT / "campo_receptivo.json", "w"), indent=1)
np.savez_compressed(OUT / "campo_receptivo.npz", **{f"bloque_{k}": erf[k].astype(np.float32) for k in TAPS})
print(json.dumps(meta, indent=1))

fig, ax = plt.subplots(1, len(TAPS), figsize=(7.1, 2.1), constrained_layout=True)
vmax = max(np.log10(erf[k] * SIZE ** 2 + 1e-12).max() for k in TAPS)
for a, k in zip(ax, TAPS):
    im = a.imshow(np.log10(erf[k] * SIZE ** 2 + 1e-12), vmin=-1, vmax=vmax, cmap="magma")
    a.set_title(f"Block {k}", fontsize=9); a.set_xticks([]); a.set_yticks([])
fig.colorbar(im, ax=ax, shrink=0.8, label="log10 (gradient / uniform)")
fig.savefig(OUT / "fig_campo_receptivo.png", dpi=250)
plt.close(fig)

# ---------------------------------------------------------------- 2. PCA de los tokens de parche sobre Marte (M1)
show = pick(SPLITS["M1"], N_SHOW)
imgs, feats = [], {k: [] for k in TAPS}
for ip, _ in show:
    g = load_gray(ip, SIZE)
    imgs.append(g)
    with torch.no_grad():
        bb(pixel_values=to_input(g)[None])
    for k in TAPS:
        feats[k].append(caught[k][0, npre:].float().numpy())
rgb = {}
for k in TAPS:
    X = np.concatenate(feats[k]); X = X - X.mean(0)
    _, _, vt = np.linalg.svd(X, full_matrices=False)             # PCA conjunta de las imágenes mostradas
    z = X @ vt[:3].T
    lo, hi = np.percentile(z, 1, 0), np.percentile(z, 99, 0)
    rgb[k] = np.clip((z - lo) / (hi - lo + 1e-9), 0, 1).reshape(N_SHOW, grid, grid, 3)
colors = np.array([[0.60, 0.40, 0.20], [0.55, 0.55, 0.55], [0.95, 0.80, 0.30], [0.85, 0.10, 0.10]])
fig, ax = plt.subplots(N_SHOW, 2 + len(TAPS), figsize=(7.1, 1.2 * N_SHOW + 0.3), constrained_layout=True, squeeze=False)
for i, (ip, lp) in enumerate(show):
    y = np.asarray(Image.fromarray(read_label(lp)).resize((SIZE, SIZE), Image.NEAREST))
    lab = np.zeros((SIZE, SIZE, 3))
    for cl in range(NUM_CLASSES):
        lab[y == cl] = colors[cl]
    panels = [imgs[i], lab] + [rgb[k][i] for k in TAPS]
    for j, p in enumerate(panels):
        ax[i, j].imshow(p, cmap="gray" if p.ndim == 2 else None, interpolation="nearest"); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
for j, t in enumerate(["Image", "Expert label"] + [f"PCA, block {k}" for k in TAPS]):
    ax[0, j].set_title(t, fontsize=8)
fig.savefig(OUT / "fig_pca_marte.png", dpi=250)
print("R7 listo")
