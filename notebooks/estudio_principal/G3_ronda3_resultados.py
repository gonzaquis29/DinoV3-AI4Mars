# %% [markdown]
# # AI4Mars × DINOv3 — Cuaderno G: ronda 3, veredictos
#
# Solo lee resultados (CPU) y aplica las reglas de `hipotesis_ronda3.json`, escritas **antes** de correr.
#
# * Todo lo de R3-0, R3-1 y R3-2 se decide en **T_dev** (14 de los 20 bloques de T). **T_conf** y M1–M3 están sellados: solo se miran en **H3** (R3-3) y como columnas descriptivas.
# * Cada veredicto va con la mitad del IC (potencia) y, para las intervenciones, con la **regla de inclusión** de la receta final:
#   Δ ≥ +0.005 y cota inferior del IC > −0.005 (decidida antes de ver nada).
# * Holm por familia (F0 sesgo/TTA/ensamble, F1 resolución, F2 adaptación, F3 confirmación).
# * Si falta alguna corrida, esa parte se salta y lo dice.
#
# Entradas: `raw/e` (ronda 2: control `dec_ce`, `lora_ce`, `dec_lov`) y `raw/r3` (`R30_*`, `R31_*`, `R32_*`, `R33_*`). Salida: `veredictos_ronda3.csv`.

# %% 0. Configuración
import os, sys, json
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(globals().get("__file__", "notebooks/estudio_principal/G3_ronda3_resultados.py")).resolve().parent
sys.path.insert(0, str(HERE))
from a4m_lib import miou_np, iou_np
from a4m_stats import contrast, holm, single, fmt, br_iou
from r3_lib import t_masks

BASE = Path(os.environ.get("A4M_BASE", HERE.parents[1] / "results" / "estudio_principal"))
E_DIR, R3_DIR = BASE / "raw" / "e", BASE / "raw" / "r3"
H = json.load(open(HERE / "hipotesis_ronda3.json")); C = H["common"]; TOL, TOL_BR = C["tol"], C["tol_big_rock_iou"]
print("hipótesis de la ronda 3 registradas:", H["registered_at"])


def load(name):
    for d in (R3_DIR, E_DIR):
        j, z = d / f"{name}.json", d / f"{name}.npz"
        if j.exists() and z.exists():
            return json.load(open(j)), dict(np.load(z))
    return None


def confs(names, key, mask=None):
    """Lista sobre semillas de confusiones por imagen [N,4,4] (radio 0); `mask` recorta T a T_dev o T_conf."""
    out = []
    for n in names:
        r = load(n)
        if r is None:
            return None
        a = r[1][f"{key}__conf"][:, 0]; out.append(a if mask is None or key != "T" else a[mask])
    return out


CTRL = [f"R2_dec_ce_s{s}" for s in (0, 1, 2)]
_c = confs(CTRL, "T")
assert _c is not None, "falta la ronda 2 (raw/e): copia R2_dec_ce_s{0,1,2}.json/.npz ahí"
DEV, CONF = t_masks(len(_c[0]))
print(f"T: {len(_c[0])} imágenes | T_dev {DEV.sum()} | T_conf {CONF.sum()} (sellado)")
ROWS = []


def verdict(hid, fam, label, pos, neg, metric=miou_np, tol=TOL, mask=DEV, sets=("T", "M1", "M2")):
    """Contraste pareado pos − neg. Decide en `mask` (T_dev o T_conf); M1/M2 se calculan solo como descriptivos."""
    p, n_ = confs(pos, "T", mask), confs(neg, "T", mask)
    if p is None or n_ is None:
        print(f"  (salto {hid} {label}: faltan resultados)"); return
    r = contrast([p], [n_], metric=metric, tol=tol)
    row = dict(hip=hid, familia=fam, contraste=label, decide_en="T_dev" if mask is DEV else "T_conf", delta=r["delta"], lo=r["lo"], hi=r["hi"], label=r["label"], p=r["p"],
               half_ci=r["half_ci"], incluye=bool(r["delta"] >= 0.005 and r["lo"] > -0.005) if metric is miou_np else None)
    for k in sets[1:]:
        a, b = confs(pos, k), confs(neg, k)
        if a is not None and b is not None:
            q = contrast([a], [b], metric=metric, tol=tol); row[k] = fmt(q)
    ROWS.append(row)


# %% 1. F0 — R3-0: sesgo, TTA, ensamble (solo inferencia sobre los pesos de la ronda 2)
SEEDS = (0, 1, 2)
r30 = lambda v, t, agg, b: [f"R30_{v}_{t}_{a}_{'bias' if b else 'raw'}" for a in (["ens"] if agg == "ens" else [f"s{s}" for s in SEEDS])]
if load("R30_dec_ce_none_ens_raw"):
    ctrl = r30("dec_ce", "none", "seeds", False)
    verdict("H0a", "F0", "dec_ce: sesgo − sin sesgo (sin TTA, semillas)", r30("dec_ce", "none", "seeds", True), ctrl)
    verdict("H0b", "F0", "dec_ce: flip − none (sin sesgo)", r30("dec_ce", "flip", "seeds", False), ctrl)
    verdict("H0b", "F0", "dec_ce: msflip − none (sin sesgo)", r30("dec_ce", "msflip", "seeds", False), ctrl)
    verdict("H0c", "F0", "dec_ce: ensamble − semillas (sin TTA, sin sesgo)", r30("dec_ce", "none", "ens", False), ctrl)
    verdict("H0d", "F0", "dec_ce: IoU big_rock, sesgo − sin sesgo", r30("dec_ce", "none", "seeds", True), ctrl, metric=br_iou, tol=TOL_BR)
    # TTA elegido SOLO en val: el de mayor mIoU de val del ensamble sin sesgo
    val = {t: float(miou_np(load(f"R30_dec_ce_{t}_ens_raw")[1]["val__conf"][:, 0].sum(0))) for t in ("none", "flip", "ms", "msflip")}
    best_t = max(val, key=val.get); print("mIoU de val por TTA (ensamble, sin sesgo):", {k: round(v, 4) for k, v in val.items()}, "→ elegido en val:", best_t)
    verdict("H0e", "F0", f"dec_ce: ensamble + TTA({best_t}) + sesgo − control", r30("dec_ce", best_t, "ens", True), ctrl)
    for v in ("lora_lov",):                                                   # descriptivo (fuera de la familia registrada)
        if load(f"R30_{v}_none_ens_raw"):
            verdict("H0e-lora", "desc", f"{v}: ensamble + TTA({best_t}) + sesgo − {v} sin nada", r30(v, best_t, "ens", True), r30(v, "none", "seeds", False))
else:
    print("(sin R30: falta correr E3_0_inferencia.py)")

# %% 2. F1 — R3-1: resolución 768
r31 = [f"R31_dec768_s{s}" for s in (0, 1)]
if load(r31[0]):
    verdict("H1", "F1", "dec768 − dec_ce: mIoU", r31, CTRL)
    verdict("H1", "F1", "dec768 − dec_ce: IoU big_rock", r31, CTRL, metric=br_iou, tol=TOL_BR)

# %% 3. F2 — R3-2: adaptación del mismo DINOv3
if load("R32_lora6_s0"):
    for v, hid in (("lora6", "H2a"), ("ft4", "H2b"), ("lnb6", "H2c")):
        names = [f"R32_{v}_s{s}" for s in (0, 1)]
        verdict(hid, "F2", f"{v} − dec_ce", names, CTRL)
    verdict("H2a", "F2", "lora6 − lora_ce (más adaptación)", [f"R32_lora6_s{s}" for s in (0, 1)], [f"R2_lora_ce_s{s}" for s in (0, 1, 2)])

# %% 3b. F4 — E4 a 1024 px (adenda hipotesis_ronda3b.json; código escrito antes de ver los resultados)
def r4(tag, v, seeds=(0, 1)):
    """Nombres de las corridas completas (2 semillas, 7 épocas); None si falta alguna o es QUICK/SMOKE."""
    names = [f"{tag}_{v}_s{s}" for s in seeds]; runs = [load(n) for n in names]
    ok = all(r is not None and not r[0]["quick"] and not r[0]["smoke"] and r[0]["epochs"] == 7 for r in runs)
    return names if ok else None


D4, H4, S4 = r4("R41", "dec1024"), r4("R41", "hr1024"), r4("R42", "segformer_b3")
if D4 and H4:
    for hid, label, pos, neg in (("H4a", "dec1024 − dec_ce (512)", D4, CTRL), ("H4b", "hr1024 − dec1024", H4, D4)):
        verdict(hid, "F4", f"{label}: mIoU", pos, neg)
        verdict(hid, "F4", f"{label}: IoU big_rock", pos, neg, metric=br_iou, tol=TOL_BR)
else:
    print("(sin F4: faltan las corridas completas R41)")

# %% 3c. F5 — E5 aumento de escala (hipotesis_ronda3c.json; código escrito antes de ver los resultados)
def full5(n):
    r = load(n); return r is not None and not r[0]["quick"] and not r[0]["smoke"] and r[0]["epochs"] == 16


sc = {v: [f"R51_sc_{v}_s{s}" for s in SEEDS] for v in ("ce", "lov")}
if all(full5(n) for v in sc.values() for n in v) and full5("R51_sc_ce_ms_ens"):
    verdict("H5a", "F5", "sc_ce − dec_ce: mIoU", sc["ce"], CTRL)
    verdict("H5a", "F5", "sc_ce − dec_ce: IoU big_rock", sc["ce"], CTRL, metric=br_iou, tol=TOL_BR)
    verdict("H5b", "F5", "sc_lov − dec_lov: mIoU", sc["lov"], [f"R2_dec_lov_s{s}" for s in SEEDS])
    verdict("H5c", "F5", "ensamble + ms: sc_ce − dec_ce (DECIDE)", ["R51_sc_ce_ms_ens"], ["R30_dec_ce_ms_ens_raw"])
    verdict("H5c-lov", "desc", "ensamble + ms: sc_lov − dec_ce (exploratorio)", ["R51_sc_lov_ms_ens"], ["R30_dec_ce_ms_ens_raw"])
else:
    print("(sin F5: faltan las corridas completas R51)")

# %% 4. Holm por familia y regla de inclusión
tab = pd.DataFrame(ROWS)
if len(tab):
    for fam, g in tab[tab.decide_en == "T_dev"].groupby("familia"):
        rows = [dict(p=r.p, label=r.label) for r in g.itertuples()]
        if fam != "desc":
            holm(rows)
        tab.loc[g.index, "label_holm"] = [r["label"] for r in rows]
        tab.loc[g.index, "p_holm"] = [r.get("p_holm", np.nan) for r in rows]
    tab["Δ [IC 95 %]"] = [f"{r.delta:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]" for r in tab.itertuples()]
    show = tab[["hip", "contraste", "decide_en", "Δ [IC 95 %]", "label", "label_holm", "half_ci", "incluye", "M1", "M2"]]
    tab.to_csv(BASE / "veredictos_ronda3.csv", index=False)
    print(show.to_string(index=False))
    print("\nincluye = Δ ≥ +0.005 y cota inferior > −0.005 (regla de inclusión para R3-3). M1 y M2 son descriptivos: no deciden nada.")
else:
    print("no hay resultados de la ronda 3 todavía")

# %% 5. F3 — R3-3: confirmación sellada (solo si existe R33)
if load("R33_final_s0"):
    fin = [f"R33_final_s{s}" for s in (0, 1, 2)]
    verdict("H3", "F3", "final − dec_ce en T_conf (SELLADO)", fin, CTRL, mask=CONF)
    r = ROWS[-1]; print({k: r[k] for k in ("delta", "lo", "hi", "label", "half_ci")})
    for k in ("M1", "M2", "M3"):
        pt, lo, hi = single(confs(fin, k)); pc, lc, hc = single(confs(CTRL, k)); print(f"  {k}: final {pt:.3f} [{lo:.3f}, {hi:.3f}] | control {pc:.3f} [{lc:.3f}, {hc:.3f}]")
    pd.DataFrame(ROWS).to_csv(BASE / "veredictos_ronda3.csv", index=False)

# %% 6. H4c — elegido en val frente a SegFormer-B3, ensamble contra ensamble, en T_conf UNA sola vez (se congela en H4c_ronda3b.json)
H4C = BASE / "H4c_ronda3b.json"
if H4C.exists():
    print("H4c ya se miró (congelado):", H4C.read_text(encoding="utf-8"))
elif D4 and H4 and S4:
    val4 = {v: float(np.mean([load(n)[0]["val_miou"] for n in ns])) for v, ns in (("dec1024", D4), ("hr1024", H4))}
    best4 = max(val4, key=val4.get); seeds4 = {"dec1024": D4, "hr1024": H4}[best4]; e_, g_ = [f"R41_{best4}_ens"], ["R42_segformer_b3_ens"]
    assert load(e_[0]) and load(g_[0]), "faltan los ensambles de R41/R42"
    q = contrast([confs(e_, "T", CONF)], [confs(g_, "T", CONF)], tol=TOL)
    out = dict(val=val4, elegido=best4, T_conf={k: float(v) if k != "label" else v for k, v in q.items()})
    for k in ("M1", "M2", "M3"):                                              # descriptivo, pareado
        out[k] = dict(ensamble=fmt(contrast([confs(e_, k)], [confs(g_, k)], tol=TOL)), semillas=fmt(contrast([confs(seeds4, k)], [confs(S4, k)], tol=TOL)),
                      elegido_ens=single(confs(e_, k)), segformer_ens=single(confs(g_, k)))
    H4C.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8"); print(json.dumps(out, indent=1, ensure_ascii=False))
else:
    print("(sin H4c: faltan R41 o R42 completas; T_conf sigue sellado)")
