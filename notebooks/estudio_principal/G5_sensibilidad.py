"""Sensibilidad post hoc de los IC: bloques enteros de 100 imágenes en vez de tramos de 10. Solo lectura; no cambia ningún veredicto registrado."""
import json
from pathlib import Path

import numpy as np

from a4m_stats import contrast, metric_boot, metric_point, miou_np, br_iou, iou_np
from r3_lib import t_masks

B = Path(__file__).resolve().parents[2] / "results" / "estudio_principal"
DEV, CON = t_masks(2000)
ALL = np.ones(2000, bool)


def C(n, k="T"):
    f = next(B.joinpath("raw").rglob(f"{n}.npz"), None) if k != "T" else next((p for p in B.joinpath("raw").rglob(f"{n}.npz") if "T__conf" in np.load(p).files), None)
    if f is None:
        raise FileNotFoundError(n)
    return np.load(f)[f"{k}__conf"][:, 0]


def boot100(p, n, metric, G=100):
    g = len(p[0]) // G; pick = np.random.default_rng(0).integers(0, g, (2000, g)); idx = (pick[..., None] * G + np.arange(G)).reshape(2000, -1)
    d = metric_boot(p, idx, metric) - metric_boot(n, idx, metric)
    return np.percentile(d, [2.5, 97.5])


S3 = lambda v: [f"{v}_s{s}" for s in range(3)]
P2 = lambda z: [f"P2T_{z}_s{s}" for s in (0, 1)]
TESTS = [("HRW late-early", P2("late"), P2("early"), ALL), ("HRW late-mid", P2("late"), P2("mid"), ALL),
         ("HR1 Lovász (dec)", S3("R2_dec_lov"), S3("R2_dec_ce"), ALL), ("HR2 LoRA (ce)", S3("R2_lora_ce"), S3("R2_dec_ce"), ALL),
         ("H0c ensamble", ["R30_dec_ce_none_ens_raw"], S3("R2_dec_ce"), DEV), ("H0 ensamble+ms", ["R30_dec_ce_ms_ens_raw"], S3("R2_dec_ce"), DEV),
         ("H4a 1024", ["R41_dec1024_s0", "R41_dec1024_s1"], S3("R2_dec_ce"), DEV), ("H4c vs SegFormer (T_conf)", ["R41_hr1024_ens"], ["R42_segformer_b3_ens"], CON),
         ("H4c vs SegFormer (T_dev, post hoc)", ["R41_hr1024_ens"], ["R42_segformer_b3_ens"], DEV),
         ("H5a escala", S3("R51_sc_ce"), S3("R2_dec_ce"), DEV), ("H5c escala ens+ms", ["R51_sc_ce_ms_ens"], ["R30_dec_ce_ms_ens_raw"], DEV)]
if __name__ == "__main__":
    out = []
    for name, a, b, m in TESTS:
        try:
            p, n = [C(x)[m] for x in a], [C(x)[m] for x in b]
        except (FileNotFoundError, StopIteration) as e:
            print("falta", name, e); continue
        for met, mn in ((miou_np, "mIoU"), (br_iou, "big_rock")):
            c = contrast([p], [n], metric=met); ci = boot100(p, n, met)
            out.append(dict(contraste=name, metrica=mn, n=int(m.sum()), delta=float(c["delta"]), ic10=[float(c["lo"]), float(c["hi"])], ic100=[float(x) for x in ci]))
            print(f"{name:36s} {mn:9s} {c['delta']:+.4f} L10 [{c['lo']:+.4f},{c['hi']:+.4f}] B100 [{ci[0]:+.4f},{ci[1]:+.4f}]")
    json.dump(out, open(B / "sensibilidad_bloques100.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
