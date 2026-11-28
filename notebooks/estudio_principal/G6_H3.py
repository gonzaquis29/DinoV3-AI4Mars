"""H3 (hipotesis_ronda3.json), calculada según hipotesis_ronda3e.json: receta final − control en T_conf, UNA sola vez (se congela en H3_ronda3.json)."""
import json
from pathlib import Path

import numpy as np

from a4m_stats import contrast, metric_boot, metric_point, miou_np, br_iou, single, fmt
from r3_lib import t_masks

B = Path(__file__).resolve().parents[2] / "results" / "estudio_principal"
OUT = B / "H3_ronda3.json"
REC, CTRL = ["R30_dec_ce_ms_ens_bias"], [f"R2_dec_ce_s{s}" for s in (0, 1, 2)]


def C(n, k):
    f = next(B / "raw" / d / f"{n}.npz" for d in ("r3", "e") if (B / "raw" / d / f"{n}.npz").exists())
    m = json.load(open(f.with_suffix(".json"), encoding="utf-8"))
    assert not m.get("quick") and not m.get("smoke"), n
    return np.load(f)[f"{k}__conf"][:, 0]


if OUT.exists():
    print("H3 ya se calculó (congelada):", OUT.read_text(encoding="utf-8"))
    raise SystemExit
_, CONF = t_masks(2000)
for n in REC + CTRL[1:]:
    assert (C(n, "T").sum(-1) == C(CTRL[0], "T").sum(-1)).all(), "imágenes distintas"
p, n = [C(x, "T")[CONF] for x in REC], [C(x, "T")[CONF] for x in CTRL]
out = dict(receta=REC[0], n_T_conf=int(CONF.sum()))
for met, name in ((miou_np, "mIoU"), (br_iou, "big_rock")):
    r = contrast([p], [n], metric=met, tol=0.01 if name == "mIoU" else 0.02)
    g = len(p[0]) // 100; pick = np.random.default_rng(0).integers(0, g, (2000, g)); idx = (pick[..., None] * 100 + np.arange(100)).reshape(2000, -1)
    d = metric_boot(p, idx, met) - metric_boot(n, idx, met)
    out[name] = dict({k: (v if k == "label" else float(v)) for k, v in r.items()}, receta=metric_point(p, met), control=metric_point(n, met),
                     ic_bloques100_post_hoc=[float(x) for x in np.percentile(d, [2.5, 97.5])])
for k in ("M1", "M2", "M3"):
    a, b = [C(x, k) for x in REC], [C(x, k) for x in CTRL]
    out[k] = dict(delta=fmt(contrast([a], [b])), receta=[float(x) for x in single(a)], control=[float(x) for x in single(b)])
OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(out, indent=1, ensure_ascii=False))
