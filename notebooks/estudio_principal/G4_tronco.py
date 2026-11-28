"""H6 (hipotesis_ronda3d.json): DINOv3 frente a ViT supervisado, ambos congelados y con el mismo decoder. Escrito antes de ver resultados."""
import json
from pathlib import Path

import numpy as np

from a4m_stats import metric_boot, metric_point, miou_np, iou_np, label_of, holm, single

B = Path(__file__).resolve().parents[2] / "results" / "estudio_principal"


def C(n, k):
    f = next(B / "raw" / d / f"{n}.npz" for d in ("r3", "e") if (B / "raw" / d / f"{n}.npz").exists())
    m = json.load(open(f.with_suffix(".json"), encoding="utf-8"))
    assert not m.get("quick") and not m.get("smoke"), n
    return np.load(f)[f"{k}__conf"][:, 0]


def boot100(p, n, G=100):
    """Bootstrap pareado que remuestrea los bloques enteros de 100 imágenes de T."""
    g = len(p[0]) // G; pick = np.random.default_rng(0).integers(0, g, (2000, g))
    idx = (pick[..., None] * G + np.arange(G)).reshape(2000, -1)
    d = metric_boot(p, idx) - metric_boot(n, idx); lo, hi = np.percentile(d, [2.5, 97.5]); dl = metric_point(p) - metric_point(n)
    return dict(delta=dl, lo=float(lo), hi=float(hi), p=float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()))), label=label_of(dl, lo, hi, 0.01))


S = range(3)
PAIRS = {"semillas": ([f"R2_dec_ce_s{s}" for s in S], [f"R61_vit_ce_s{s}" for s in S]),
         "ensamble+ms": (["R30_dec_ce_ms_ens_raw"], ["R61_vit_ce_ms_ens"]),
         "ensamble sin TTA (descriptivo)": (["R30_dec_ce_none_ens_raw"], ["R61_vit_ce_none_ens"])}
if __name__ == "__main__":
    rows = []
    for name, (a, b) in PAIRS.items():
        for x, y in zip(a, b):
            assert (C(x, "T").sum(-1) == C(y, "T").sum(-1)).all(), "imágenes distintas"
        rows.append(dict(contraste=name, **boot100([C(x, "T") for x in a], [C(y, "T") for y in b])))
    holm(rows[:2])
    for r in rows:
        print(r)
    for name, (a, b) in PAIRS.items():
        for k in ("T", "M1", "M2", "M3"):
            for who, l in (("DINOv3", a), ("ViT", b)):
                cs = [C(x, k) for x in l]
                print(f"{name} | {k} | {who} | mIoU {np.round(single(cs), 3)} | IoU clase {np.round(np.mean([iou_np(c.sum(0)) for c in cs], 0), 3)}")
    json.dump(rows, open(B / "H6_tronco.json", "w", encoding="utf-8"), indent=1)
