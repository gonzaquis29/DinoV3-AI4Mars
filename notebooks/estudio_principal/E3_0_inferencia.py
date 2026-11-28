# %% [markdown]
# # AI4Mars × DINOv3 — Experimento R3-0: sesgo por clase, TTA y ensamble (solo inferencia)
#
# **No entrena nada.** Carga los pesos que dejó la ronda 2 (`R2_s{0,1,2}_weights.pt`, adjuntos como salida del kernel `ai4mars-v2-e-run`) y mide, sobre los
# mismos datos, qué aporta cambiar **cómo se decide** a partir de lo ya aprendido. Es el experimento más barato y el primero del plan.
#
# | Intervención | Qué es |
# |---|---|
# | **I1 sesgo por clase** | se suma un sesgo `b[c]` a las log-probabilidades y se elige el que maximiza el mIoU **de validación** (3 parámetros, rejilla de −2 a 2). Corrige el umbral de `big_rock` sin reentrenar |
# | **I2 TTA** | se promedian las probabilidades de varias vistas de la misma imagen: `flip` = original + volteo; `ms` = 3 escalas (512, 640, 768 px; DINOv3 usa RoPE y admite otros tamaños); `msflip` = las 6 vistas |
# | **I3 ensamble** | se promedian las probabilidades de las 3 semillas de la ronda 2 |
#
# Se evalúan todas las combinaciones {sin TTA, flip, ms, msflip} × {semilla 0, 1, 2, ensamble} × {sin sesgo, con sesgo} para `dec_ce` (el control) y `lora_lov` (la mejor
# de la ronda 2 en T).
#
# ## Reglas (escritas en `hipotesis_ronda3.json` antes de correr)
# * El sesgo **se ajusta solo en val** (500 imágenes). T y M1–M3 no participan en ninguna elección.
# * **T se divide en T_dev (14 bloques) y T_conf (6 bloques, sellado)**; esta corrida guarda las matrices de confusión por imagen de todo T y la partición se aplica al analizar.
#   La decisión de H0 se toma en T_dev. T_conf y M1–M3 se miran en la confirmación (R3-3), no para elegir.
# * **Comprobación de integridad:** la condición «semilla s, sin TTA, sin sesgo» debe **reproducir** la matriz de confusión de la ronda 2 (mismas imágenes en el mismo orden y mIoU
#   casi igual). Si no, los pesos o los datos no son los mismos y la corrida se detiene.
#
# Variables: `A4M_QUICK=1` (24 imágenes por conjunto), `A4M_SMOKE=1` (CPU, datos falsos), `R3_VARIANTS` (por defecto `dec_ce,lora_lov`).

# %% 0. Configuración
import sys, os, json, time, gc
from pathlib import Path

os.environ.setdefault("A4M_NBIG", "2000")                           # debe fijarse antes de importar a4m_lib (misma partición que la ronda 2)
LIB = next((f for d in range(6) for f in Path("/kaggle/input").glob("*/" * d + "a4m_lib.py")), Path.cwd() / "a4m_lib.py")
sys.path.insert(0, str(LIB.parent))
from a4m_lib import *
import a4m_lib
from r3_lib import *
from a4m_stats import contrast, single, fmt

SIZES = dict(base=512, scales=(512, 640, 768))
SPECS = {"dec_ce": dict(mode="frozen"), "lora_lov": dict(mode="lora", start=10, rank=8)}        # igual que la ronda 2 (E_ronda2.py)
VARS = [v for v in os.environ.get("R3_VARIANTS", "dec_ce,lora_lov").split(",") if v]
SEEDS = (0, 1, 2)
if SMOKE:
    SIZES = dict(base=64, scales=(64, 80, 96)); SEEDS = (0, 1)
N_CAP = 24 if SMOKE or QUICK else None
BIAS_GRID = np.arange(-2.0, 2.01, 0.1)
setup_dirs(); DEVS = devices(); DEV = DEVS[0]
TTAS = {"none": make_views((SIZES["base"],), False), "flip": make_views((SIZES["base"],), True),
        "ms": make_views(SIZES["scales"], False), "msflip": make_views(SIZES["scales"], True)}
ALL_VIEWS = TTAS["msflip"]
print("GPU:", DEV, "| variantes", VARS, "| semillas", SEEDS, "| vistas", ALL_VIEWS)
shutil.copy(Path(a4m_lib.__file__).with_name("hipotesis_ronda3.json"), OUT / "hipotesis_ronda3.json")

# %% 1. Datos (solo conjuntos de evaluación; el entrenamiento no se usa)
# Misma partición que la ronda 2: build_splits es determinista. La auditoría de la ronda 2 solo quitó imágenes del ENTRENAMIENTO, así que val/T/M1–M3 coinciden.
ROOT = make_fake_dataset(OUT / "fake_data") if SMOKE else find_root()
SPLITS = build_splits(ROOT, n_val=6 if SMOKE else 500)
SETS = ("val", "T", "M1", "M2", "M3")
PAIRS = {k: SPLITS[k][:N_CAP] if N_CAP else SPLITS[k] for k in SETS}
W = 1 if SMOKE else 8
IMGS, LABS = {}, {}
for s in SIZES["scales"]:
    for k in SETS:
        imgs, labs = load_images(PAIRS[k], s, native_labels=True, workers=W)
        IMGS[(s, k)] = imgs
        if s == SIZES["base"]:
            LABS[k] = labs
print({k: len(LABS[k]) for k in SETS})
# Conjuntos que comparten exactamente las mismas imágenes (M1, M2, M3 son los mismos cuadros con distinto acuerdo): el tronco se corre una vez por grupo.
GROUPS = {}
for k in SETS:
    GROUPS.setdefault(tuple(p[0] for p in PAIRS[k]), []).append(k)
GROUPS = list(GROUPS.values()); print("grupos de imágenes:", GROUPS)

# %% 2. Modelos: backbone congelado + pesos de la ronda 2
ctx = Ctx(DEV)
if SMOKE:                                                           # fabrica pesos con el formato de la ronda 2 para probar la ruta de carga
    for s in SEEDS:
        seed_all(s); torch.save({n: keep_state(Variant(ctx.info, SPECS[n])) for n in SPECS}, RES_DIR / f"R2_s{s}_weights.pt")
MODELS = {}
for n in VARS:
    for s in SEEDS:
        wp = find_art(f"R2_s{s}_weights.pt")
        assert wp, f"no encuentro R2_s{s}_weights.pt: adjunta la salida del kernel ai4mars-v2-e-run como entrada"
        st = torch.load(wp, map_location="cpu", weights_only=True)[n]
        MODELS[(n, s)] = load_variant(ctx, SPECS[n], st, DEV)
print("modelos cargados:", sorted(MODELS))

# %% 3. Inferencia: probabilidades por vista, acumuladas por configuración de TTA
def batch_tensor(size, k, idx):
    return torch.stack([to_input(IMGS[(size, k)][i]) for i in idx])


def batch_labels(k, idx):
    return torch.stack([torch.from_numpy(LABS[k][i].astype(np.int64)) for i in idx])


@torch.no_grad()
def batch_probs(group, idx):
    """Para un lote de imágenes: {(variante, semilla, tta): probabilidades promedio [B,4,H,W]} al tamaño de la etiqueta."""
    k0 = group[0]; H, Wd = LABS[k0][idx[0]].shape
    acc, cnt = {}, {t: len(v) for t, v in TTAS.items()}
    for (size, flip) in ALL_VIEWS:
        x = batch_tensor(size, k0, idx).to(DEV)
        hs = ctx.trunk(x.flip(-1) if flip else x)
        for (n, s), v in MODELS.items():
            lg = ctx.logits(v, hs, size).float()
            if flip:
                lg = lg.flip(-1)
            p = F.interpolate(lg, size=(H, Wd), mode="bilinear", align_corners=False).softmax(1)
            for t, views in TTAS.items():
                if (size, flip) in views:
                    key = (n, s, t); acc[key] = acc[key] + p if key in acc else p.clone()
    return {key: a / cnt[key[2]] for key, a in acc.items()}


def keep_masks(y):
    """Máscaras de píxeles puntuables por radio de borde (dependen solo de la etiqueta: se calculan una vez por lote, no por condición)."""
    yf = y.float().unsqueeze(1); out = []
    for r in RADII:
        keep = y != IGNORE
        if r > 0:
            k = 2 * r + 1
            keep = keep & (F.max_pool2d(yf, k, 1, r) == -F.max_pool2d(-yf, k, 1, r)).squeeze(1)
        out.append(keep)
    return out


def conf_fast(pred, y, keeps):
    """Igual que a4m_lib.per_image_conf (int32 [B,R,4,4]) pero reutilizando las máscaras y con una sola transferencia a CPU."""
    B = y.shape[0]; base = torch.arange(B, device=y.device).view(B, 1, 1) * 16; idx = base + y.clamp(max=3) * 4 + pred
    allidx = torch.cat([(idx + ri * B * 16)[k] for ri, k in enumerate(keeps)])
    c = torch.bincount(allidx, minlength=len(keeps) * B * 16).view(len(keeps), B, 4, 4)
    return c.permute(1, 0, 2, 3).cpu().numpy().astype(np.int32)


def conditions(P):
    """De las probabilidades por semilla a {(variante, tta, agg): log-probabilidades}; agg = s0, s1, s2 o ens (promedio de semillas)."""
    out = {}
    for n in VARS:
        for t in TTAS:
            ps = [P[(n, s, t)] for s in SEEDS]
            for s, p in zip(SEEDS, ps):
                out[(n, t, f"s{s}")] = p
            out[(n, t, "ens")] = sum(ps) / len(ps)
    return {c: p.clamp_min(1e-8).log() for c, p in out.items()}


def run_group(group, bias):
    """Recorre las imágenes de un grupo y devuelve confusiones por imagen {(condición, sesgo, conjunto): [N,R,4,4]} (y, para val, log-probabilidades reducidas)."""
    conf, low, lowy = {}, {}, {}
    n_img = len(LABS[group[0]]); BS = 2 if not SMOKE else 3; t0 = time.time()
    for b0 in range(0, n_img, BS):
        idx = list(range(b0, min(n_img, b0 + BS)))
        C = conditions(batch_probs(group, idx))
        for k in group:
            y = batch_labels(k, idx).to(DEV); keeps = keep_masks(y)
            for c, lp in C.items():
                for use in ((False,) if bias is None else (False, True)):
                    sc = lp + torch.from_numpy(bias[c]).to(DEV).view(1, 4, 1, 1) if use else lp
                    conf.setdefault((c, use, k), []).append(conf_fast(sc.argmax(1), y, keeps))
                if bias is None:                                              # val: guardar versión reducida (÷8) para ajustar el sesgo
                    low.setdefault(c, []).append(F.avg_pool2d(lp, 8).half().cpu())
            if bias is None:                                                  # etiqueta reducida con el mismo paso (÷8), recortada al tamaño de avg_pool2d
                lowy.setdefault(k, []).append(y[:, 4::8, 4::8][:, :y.shape[-2] // 8, :y.shape[-1] // 8].cpu())
        if b0 == 0 or (b0 // BS) % 50 == 0:
            print(f"  {'+'.join(group)}: {min(n_img, b0 + BS)}/{n_img} imágenes, {time.time() - t0:.0f} s")
    conf = {key: np.concatenate(v) for key, v in conf.items()}
    reduced = ({c: torch.cat(v) for c, v in low.items()}, {k: torch.cat(v) for k, v in lowy.items()}) if bias is None else None
    return conf, reduced


def integrity(sets, fatal):
    """Compara «semilla s, sin TTA, sin sesgo» con los resultados guardados de la ronda 2: mismas imágenes en el mismo orden y mIoU casi igual."""
    out = []
    for n in VARS:
        for s in SEEDS:
            r2 = load_result(f"R2_{n}_s{s}")
            if r2 is None:
                print(f"  (sin resultados R2 de {n} s{s} para comparar)"); continue
            for k in sets:
                a = CONF[((n, "none", f"s{s}"), False, k)][:, 0]; b = r2[1][f"{k}__conf"][:, 0]
                m = min(len(a), len(b)); same = bool((a[:m].sum((1, 2)) == b[:m].sum((1, 2))).all())
                d = float(miou_np(a[:m].sum(0)) - miou_np(b[:m].sum(0))); out.append((n, s, k, same, d))
                print(f"  integridad {n} s{s} {k}: mismas imágenes y orden = {same} | Δ mIoU vs ronda 2 = {d:+.4f}")
    if fatal and out:
        assert all(c[3] for c in out), "las imágenes no coinciden con las de la ronda 2: la partición cambió"
        assert max(abs(c[4]) for c in out) < 0.004, "el mIoU no reproduce la ronda 2 (|Δ| ≥ 0.004): revisar pesos, tamaño o precisión"
    return out


# %% 4. Pasada 1 — val: confusiones sin sesgo, integridad y ajuste del sesgo por condición
val_group = next(g for g in GROUPS if "val" in g)
assert val_group == ["val"], "val comparte imágenes con otro conjunto; revisar la partición"
CONF, (LOW, LOWY) = run_group(["val"], None)
CHECK = integrity(["val"], fatal=not (QUICK or SMOKE))            # si falla aquí, se detiene antes de gastar horas en T
BIAS, BIAS_FIT = {}, {}
for c, lp in LOW.items():
    BIAS[c], BIAS_FIT[c] = fit_bias(lp, LOWY["val"], BIAS_GRID, device=DEV)
print("sesgos ajustados en val (log-prob; el de soil es 0), ejemplos:")
for c in list(BIAS)[:4] + [c for c in BIAS if c[1] == "msflip" and c[2] == "ens"]:
    print(" ", c, BIAS[c].round(2), f"mIoU val (reducido) {BIAS_FIT[c]:.4f}")
del LOW; gc.collect()

# %% 5. Pasada 2 — T, M1, M2, M3 con y sin sesgo (el sesgo viene solo de val)
for g in GROUPS:
    if g == ["val"]:
        continue
    cf, _ = run_group(g, BIAS); CONF.update(cf)

# %% 6. Integridad en T y M1 (la de val ya se comprobó antes de gastar horas)
CHECK += integrity(["T", "M1"], fatal=False)

# %% 7. Guardar resultados (una por condición; mismo formato que la ronda 2: `{conjunto}__conf`)
n_saved = 0
for (n, t, agg) in sorted({c for c, _, _ in CONF}):
    for use in (False, True):
        arrays = {f"{k}__conf": CONF[((n, t, agg), use, k)] for k in SETS if ((n, t, agg), use, k) in CONF}
        if not arrays:
            continue
        name = f"R30_{n}_{t}_{agg}_{'bias' if use else 'raw'}"
        save_result(name, dict(part="R3-0", variant=n, tta=t, agg=agg, bias=use, bias_vector=[float(x) for x in BIAS[(n, t, agg)]] if use else None,
                               bias_fit="val (low-res, 1/8)", scales=list(SIZES["scales"]), source="R2 weights", quick=bool(QUICK), smoke=bool(SMOKE),
                               n_T=len(LABS["T"]), integrity=[list(c) for c in CHECK]), arrays)
        n_saved += 1
print("resultados guardados:", n_saved)
if not (QUICK or SMOKE) and CHECK:                                   # tras guardar: no perder las horas de cómputo si la integridad de T/M1 falla
    assert all(c[3] for c in CHECK), "las imágenes no coinciden con las de la ronda 2"
    assert max(abs(c[4]) for c in CHECK) < 0.004, "el mIoU de T/M1 no reproduce la ronda 2 (|Δ| ≥ 0.004)"

# %% 8. Tabla: mIoU por condición y contraste pareado contra el control (T_dev)
import pandas as pd
nT = len(LABS["T"]); DEVM, CONFM = t_masks(nT)
print(f"T: {nT} imágenes | T_dev {DEVM.sum()} | T_conf {CONFM.sum()} (T_conf no se usa en esta tabla)")


def confs(n, t, agg, use, k, mask=None):
    """Lista sobre semillas (agg='seeds') o de un solo elemento (agg='ens') de confusiones [N,4,4] (radio 0)."""
    names = [f"s{s}" for s in SEEDS] if agg == "seeds" else ["ens"]
    out = [CONF[((n, t, a), use, k)][:, 0] for a in names]
    return [c[mask] for c in out] if mask is not None else out


rows = []
for n in VARS:
    ctrl = confs(n, "none", "seeds", False, "T", DEVM)
    for t in TTAS:
        for agg in ("seeds", "ens"):
            for use in (False, True):
                row = dict(variante=n, tta=t, agg=agg, sesgo="sí" if use else "no")
                for k in ("T", "M1", "M2", "M3"):
                    row[f"{k} mIoU"] = f"{single(confs(n, t, agg, use, k))[0]:.3f}"
                r = contrast([confs(n, t, agg, use, "T", DEVM)], [ctrl]); row["Δ T_dev vs control"] = fmt(r)
                rows.append(row)
TABLE = pd.DataFrame(rows); TABLE.to_csv(OUT / "R30_table.csv", index=False)
print(TABLE.to_string(index=False))
print("\nControl = misma variante, sin TTA, sin sesgo, promedio de las 3 semillas. Δ en T_dev (IC 95 % por bloques, tol 0.01).")
print("Los veredictos con Holm y las reglas registradas los calcula G3_ronda3_resultados.py.")
