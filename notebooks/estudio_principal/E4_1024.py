# %% [markdown]
# # AI4Mars x DINOv3 — E4: 1024 px frente a SegFormer-B3 (adenda hipotesis_ronda3b.json)
#
# `R4_EXP=1`: DINOv3 congelado a 1024 px, `dec1024` y `hr1024` (rama convolucional de la imagen a 1/4) sobre el mismo tronco.
# `R4_EXP=2`: SegFormer-B3 a 1024 px entrenado entero, mismos datos y selección de época. Derivado de `E3_entrenar.py`.
# Las imágenes se decodifican al vuelo (a 1024 no caben en RAM). Guarda por semilla y el ensamble (`R4x_*_ens`).

# %% 0. Configuración
import sys, os, json, time, shutil, threading, gc, copy, random
from pathlib import Path

os.environ.setdefault("A4M_NBIG", "2000")
LIB = next((f for d in range(6) for f in Path("/kaggle/input").glob("*/" * d + "a4m_lib.py")), Path.cwd() / "a4m_lib.py")
sys.path.insert(0, str(LIB.parent))
from a4m_lib import *
import a4m_lib
from r3_lib import *

from concurrent.futures import ThreadPoolExecutor
EXP = os.environ.get("R4_EXP", "1")
EXPS = {
    "1": dict(size=1024, epochs=12, seeds="0,1,2", tag="R41", micro=8, variants={"dec1024": dict(mode="frozen"), "hr1024": dict(mode="hr")}),
    "2": dict(size=1024, epochs=12, seeds="0,1,2", tag="R42", micro=2, variants={"segformer_b3": dict(mode="segformer")}),
}
E = EXPS[EXP]
CFG = dict(size=E["size"], n_val=500, seeds=tuple(int(s) for s in os.environ.get("R4_SEEDS", E["seeds"]).split(",")),
           epochs=int(os.environ.get("R4_EPOCHS", E["epochs"])), bs=16, micro=E["micro"], head_lr=5e-4,
           clip=1.0)
VARIANTS, TAG = E["variants"], E["tag"]
if SMOKE:
    CFG.update(size=64, n_val=6, seeds=(0, 1), epochs=2, bs=4, micro=2)
if QUICK:
    CFG.update(seeds=(0, 1), epochs=1)
N_POOL_CAP = 24 if SMOKE else 400 if QUICK else None
setup_dirs(); DEVS = devices()
for f in ("hipotesis_ronda3b.json",):
    shutil.copy(Path(a4m_lib.__file__).with_name(f), OUT / f)
print(f"E4-{EXP} | variantes {list(VARIANTS)} | {CFG['size']} px | épocas {CFG['epochs']} | semillas {CFG['seeds']} | GPUs {DEVS}")

# %% 1. Auditoría de datos (idéntica a la ronda 2: ningún archivo en dos conjuntos, hueco de 24 h, casi-duplicados fuera del entrenamiento)
ROOT = make_fake_dataset(OUT / "fake_data") if SMOKE else find_root()
SPLITS = build_splits(ROOT, n_val=CFG["n_val"])
SPLITS, AUDIT = audit_splits(SPLITS, dedup=int(os.environ.get("A4M_DEDUP", 8)))
json.dump(AUDIT, open(OUT / "auditoria_datos.json", "w"), indent=1)

# %% 2. Datos en RAM al tamaño de entrada (uint8); el aumento se hace en la GPU
train_pairs = SPLITS["train"][:N_POOL_CAP] if N_POOL_CAP else SPLITS["train"]
class Lazy:
    """Lista que decodifica al pedir cada elemento (which=0 imagen, 1 etiqueta)."""

    def __init__(self, pairs, which, size, native):
        self.pairs, self.which, self.size, self.native = pairs, which, size, native

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        if i >= len(self.pairs):
            raise IndexError(i)
        if self.which == 0:
            return load_gray(self.pairs[i][0], self.size)
        y = read_label(self.pairs[i][1])
        return y if self.native else np.asarray(Image.fromarray(y).resize((self.size, self.size), Image.NEAREST))


def lazy(pairs, native):
    return Lazy(pairs, 0, CFG["size"], native), Lazy(pairs, 1, CFG["size"], native)


POOL = ThreadPoolExecutor(4)
DATA = {"train": lazy(train_pairs, False)}
for k in EVAL_SETS:
    DATA[k] = lazy(SPLITS[k][:24] if QUICK else SPLITS[k], True)
M3_FOR_M1 = load_m3_labels(SPLITS["M1_m3label"], DATA["M1"][1])
N_TRAIN = len(DATA["train"][0]); print("imágenes de entrenamiento:", N_TRAIN, "|", {k: len(DATA[k][0]) for k in EVAL_SETS})
_MEAN_T, _STD_T = torch.tensor(MEAN).view(1, 3, 1, 1), torch.tensor(STD).view(1, 3, 1, 1)


def make_batch(idx, rng, device):
    imgs, labs = DATA["train"]
    g = torch.from_numpy(np.stack(list(POOL.map(imgs.__getitem__, idx)))).to(device).float().div(255).unsqueeze(1)
    l = torch.from_numpy(np.stack(list(POOL.map(labs.__getitem__, idx)))).to(device).float().unsqueeze(1)
    S = g.shape[-1]; xs, ys = [], []
    for i in range(len(idx)):
        xi, yi = g[i:i + 1], l[i:i + 1]
        if rng.random() < 0.5:
            c = int(S * rng.uniform(0.5, 1.0)); x0, y0 = rng.randint(0, S - c), rng.randint(0, S - c)
            xi = F.interpolate(xi[..., y0:y0 + c, x0:x0 + c], size=(S, S), mode="bilinear", align_corners=False)
            yi = F.interpolate(yi[..., y0:y0 + c, x0:x0 + c], size=(S, S), mode="nearest")
        if rng.random() < 0.5:
            xi, yi = xi.flip(-1), yi.flip(-1)
        xs.append(xi); ys.append(yi)
    x = torch.cat(xs).expand(-1, 3, -1, -1)
    return (x - _MEAN_T.to(device)) / _STD_T.to(device), torch.cat(ys).squeeze(1).long()


# %% 4. Evaluación (mismo formato que la ronda 2)
@torch.no_grad()
def eval_all(ctx, V, key, full):
    ds = ImageSet(*DATA[key], extra=M3_FOR_M1 if key == "M1" else None)
    out = {n: dict(conf=[], calib=[], agree=[]) for n in V}
    for v in V.values():
        v.eval()
    for batch in DataLoader(ds, batch_size=4, shuffle=False, num_workers=0):
        x = batch[0].to(ctx.device); y = batch[1].to(ctx.device).long(); hs = ctx.trunk(x)
        for n, v in V.items():
            lg = F.interpolate(ctx.logits(v, hs, CFG["size"]).float(), size=y.shape[-2:], mode="bilinear", align_corners=False)
            pred = lg.argmax(1)
            out[n]["conf"].append(per_image_conf(pred, y, RADII if full else (0,)))
            if full and key != "val":
                out[n]["calib"].append(calib_bins(lg.softmax(1), y))
                if len(batch) > 2:
                    y3 = batch[2].to(ctx.device).long()
                    hi = torch.where(y3 != IGNORE, y, torch.full_like(y, IGNORE)); lo = torch.where(y3 == IGNORE, y, torch.full_like(y, IGNORE))
                    out[n]["agree"].append(np.stack([per_image_conf(pred, hi, (0,))[:, 0], per_image_conf(pred, lo, (0,))[:, 0]], 1))
    return {n: {k: np.concatenate(v) for k, v in d.items() if v} for n, d in out.items()}


# %% 4b. Modelos de E4: decoder con rama de detalle, SegFormer-B3 y ensamble de semillas
class HRDecoder(Decoder):
    """Decoder de la ronda 2 + rama convolucional de la imagen a 1/4, unida antes de clasificar."""

    def __init__(self, C, n_in, dim=DIM):
        super().__init__(C, n_in, dim); q = dim // 4
        cb = lambda i, o, st: nn.Sequential(nn.Conv2d(i, o, 3, stride=st, padding=1), nn.BatchNorm2d(o), nn.ReLU(True))
        self.stem = nn.Sequential(cb(3, 32, 2), cb(32, q, 2), cb(q, q, 1)); self.mix = cb(2 * q, q, 1)

    def forward(self, maps, x):
        z = self.fuse(torch.cat([p(f.float()) for p, f in zip(self.proj, maps)], 1))
        for up in (self.up1, self.up2):
            z = up(F.interpolate(z, scale_factor=2, mode="bilinear", align_corners=False))
        return self.cls(self.mix(torch.cat([z, self.stem(x)], 1)))


def make_segformer():
    from transformers import SegformerConfig, SegformerForSemanticSegmentation as S
    if SMOKE:
        return S(SegformerConfig(num_labels=NUM_CLASSES, hidden_sizes=[16, 16, 40, 32], depths=[1, 1, 1, 1], decoder_hidden_size=32))
    return S.from_pretrained("nvidia/mit-b3", num_labels=NUM_CLASSES)


class V4(nn.Module):
    def __init__(self, info, spec):
        super().__init__(); self.mode = spec["mode"]
        self.head = make_segformer() if self.mode == "segformer" else (HRDecoder if self.mode == "hr" else Decoder)(info["C"], len(TAPS))

    def tail_params(self):
        return []

    def param_groups(self, cfg, depth):
        if self.mode != "segformer":
            return [{"params": list(self.head.parameters()), "lr": cfg["head_lr"]}]
        enc = [p for n, p in self.named_parameters() if "decode_head" not in n]; dec = [p for n, p in self.named_parameters() if "decode_head" in n]
        return [{"params": enc, "lr": 6e-5}, {"params": dec, "lr": 6e-4}]


class Ens(nn.Module):
    mode = "ens"

    def __init__(self, members):
        super().__init__(); self.members = nn.ModuleList(members)


class Ctx4(Ctx):
    def trunk(self, x):
        self.x = x
        return None if EXP == "2" else super().trunk(x)

    def logits(self, v, hs, size):
        if v.mode == "ens":
            return torch.stack([self.logits(m, hs, size).float().softmax(1) for m in v.members]).mean(0).clamp_min(1e-8).log()
        with autocast(self.device):
            if v.mode == "segformer":
                return v.head(pixel_values=self.x).logits
            g = self.grid_of(hs)
            maps = [to_map(self.norm(hs[t]) if t == self.depth else hs[t], self.npre, g) for t in TAPS]
            return v.head(maps, self.x) if v.mode == "hr" else v.head(maps)


# %% 5. Una semilla = todas las variantes del experimento sobre un tronco congelado compartido
INIT_LOCK = threading.Lock()


def run_seed(seed, device):
    names = {n: f"{TAG}_{n}_s{seed}" for n in VARIANTS}
    if all(have(nm) for nm in names.values()):
        print(f"[seed {seed}] ya está hecha"); return
    ctx = Ctx4(device)
    with INIT_LOCK:
        seed_all(seed); V = {n: V4(ctx.info, s).to(device) for n, s in VARIANTS.items()}
    steps = N_TRAIN // CFG["bs"]; Ep = CFG["epochs"]
    opts, scheds, scalers, params = {}, {}, {}, {}
    for n, v in V.items():
        groups = v.param_groups(CFG, ctx.depth)
        opts[n] = torch.optim.AdamW(groups, weight_decay=1e-4)
        scheds[n] = torch.optim.lr_scheduler.OneCycleLR(opts[n], max_lr=[g["lr"] for g in groups], total_steps=Ep * steps, pct_start=0.1)
        scalers[n] = torch.amp.GradScaler("cuda", enabled=device.type == "cuda"); params[n] = [p for g in groups for p in g["params"]]
        print(f"[seed {seed}] {n}: parámetros entrenables {sum(p.numel() for p in params[n]):,} (decoder {sum(p.numel() for p in v.head.parameters()):,})")
    best = {n: -1.0 for n in V}; best_ep = {n: -1 for n in V}; best_state = {n: None for n in V}
    hist = {n: [] for n in V}; loss_hist = {n: [] for n in V}; start = 0; minutes_before = 0.0
    resume_p = RES_DIR / f"{TAG}_s{seed}_resume.pt"; found = find_art(resume_p.name)
    if found:
        s = torch.load(found, map_location=device, weights_only=False)
        for n, v in V.items():
            v.load_state_dict(s["models"][n], strict=False); opts[n].load_state_dict(s["opts"][n])
            scheds[n].load_state_dict(s["scheds"][n]); scalers[n].load_state_dict(s["scalers"][n])
        best, best_ep, best_state, hist, loss_hist, minutes_before = s["best"], s["best_ep"], s["best_state"], s["hist"], s["loss_hist"], s["minutes"]
        start = s["epoch"] + 1; print(f"[seed {seed}] reanudado en la época {start}")
    t0 = time.time()
    for ep in range(start, Ep):
        for v in V.values():
            v.train()
        order = np.random.default_rng(seed * 100003 + ep).permutation(N_TRAIN); arng = random.Random(seed * 7919 + ep)
        run = {n: 0.0 for n in V}; te = time.time(); n_logged = 0; t_probe = min(24, steps - 1)
        for b in range(steps):
            x, y = make_batch(np.sort(order[b * CFG["bs"]:(b + 1) * CFG["bs"]]), arng, device)
            for n in V:
                opts[n].zero_grad(set_to_none=True)
            valid = (y != IGNORE).sum().clamp_min(1)
            for xm, ym in zip(x.split(CFG["micro"]), y.split(CFG["micro"])):      # gradiente acumulado, normalizado por píxeles válidos del lote entero
                hs = ctx.trunk(xm)
                for n, v in V.items():
                    lo = ctx.logits(v, hs, CFG["size"]).float()
                    loss = F.cross_entropy(F.interpolate(lo, size=ym.shape[-2:], mode="bilinear", align_corners=False), ym, ignore_index=IGNORE, reduction="sum") / valid
                    scalers[n].scale(loss).backward()
                    if b % 20 == 0:
                        run[n] += loss.item()
            for n in V:
                scalers[n].unscale_(opts[n]); nn.utils.clip_grad_norm_(params[n], CFG["clip"]); scalers[n].step(opts[n]); scalers[n].update(); scheds[n].step()
            n_logged += b % 20 == 0
            if ep == start and device.type == "cuda" and b == 4:
                torch.cuda.synchronize(); t_warm = time.time()
            if ep == start and b == t_probe and b > 4 and device.type == "cuda":
                torch.cuda.synchronize(); full_steps = len(SPLITS["train"]) // CFG["bs"]; sps = (time.time() - t_warm) / (b - 4)
                print(f"[seed {seed}] COSTO MEDIDO: {sps:.2f} s/paso ({len(V)} variantes, bs {CFG['bs']}, {CFG['size']} px) (VRAM pico {torch.cuda.max_memory_allocated(device) / 2**30:.1f} GB) → ~{sps * full_steps / 60:.1f} min/época con "
                      f"{full_steps} pasos, ~{sps * full_steps * Ep / 3600:.1f} h para {Ep} épocas por semilla")
        res = eval_all(ctx, V, "val", full=False); line = []
        for n in V:
            vm = float(miou_np(res[n]["conf"][:, 0].sum(0))); hist[n].append(vm); loss_hist[n].append(run[n] / max(1, n_logged))
            if vm > best[n]:
                best[n], best_ep[n], best_state[n] = vm, ep, keep_state(V[n])
            line.append(f"{n} {vm:.4f}")
        print(f"[seed {seed}] ép {ep + 1}/{Ep} ({(time.time() - te) / 60:.1f} min) val: " + " | ".join(line))
        torch.save({"epoch": ep, "models": {n: keep_state(v) for n, v in V.items()}, "opts": {n: o.state_dict() for n, o in opts.items()},
                    "scheds": {n: o.state_dict() for n, o in scheds.items()}, "scalers": {n: o.state_dict() for n, o in scalers.items()},
                    "best": best, "best_ep": best_ep, "best_state": best_state, "hist": hist, "loss_hist": loss_hist,
                    "minutes": minutes_before + (time.time() - t0) / 60}, resume_p)
    minutes = round(minutes_before + (time.time() - t0) / 60, 1)
    for n, v in V.items():
        v.load_state_dict(best_state[n], strict=False)
    arrays = {n: {} for n in V}
    for k in EVAL_SETS:
        r = eval_all(ctx, V, k, full=True)
        for n in V:
            for kk, a in r[n].items():
                arrays[n][f"{k}__{kk}"] = a
    torch.save({n: best_state[n] for n in V}, RES_DIR / f"{TAG}_s{seed}_weights.pt")
    for n, v in V.items():
        meta = dict(part=f"E4-{EXP}", variant=n, spec=VARIANTS[n], seed=seed, epochs=Ep, size=CFG["size"], n=N_TRAIN, n_T=N_BIG, gap_s=GAP_S,
                    cfg={k: CFG[k] for k in ("head_lr", "bs", "micro", "clip")}, val_miou=best[n], best_epoch=best_ep[n],
                    val_hist=hist[n], loss_hist=loss_hist[n], trainable_head=sum(p.numel() for p in v.head.parameters()),
                    trainable_tail=sum(p.numel() for _, p in v.tail_params()), minutes_all_variants=minutes, quick=bool(QUICK), smoke=bool(SMOKE),
                    dedup=AUDIT["dedup"], dedup_removed=AUDIT.get("dedup_removed", 0))
        save_result(names[n], meta, arrays[n])
        print(f"[{names[n]}] mejor época {best_ep[n] + 1}/{Ep}, val {best[n]:.4f}")
    if resume_p.exists():
        resume_p.unlink()
    del V, ctx; gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


# %% 6. Correr: una semilla por GPU
errors = []


def worker(seeds, device):
    for s in seeds:
        try:
            run_seed(s, device)
        except Exception as e:
            import traceback; traceback.print_exc(); errors.append((s, repr(e)))


t0 = time.time()
shards = [CFG["seeds"][i::len(DEVS)] for i in range(len(DEVS))]
threads = [threading.Thread(target=worker, args=(sh, DEVS[i])) for i, sh in enumerate(shards) if sh]
for t in threads:
    t.start()
for t in threads:
    t.join()
print(f"E4-{EXP} terminado en {(time.time() - t0) / 60:.1f} min | errores: {errors or 'ninguno'}")
assert not errors, errors

# %% 7. Ensamble de semillas (mismo procedimiento para DINOv3 y SegFormer)
dev = DEVS[0]; ctx = Ctx4(dev); ens = {}
for n, spec in VARIANTS.items():
    members = []
    for sd in CFG["seeds"]:
        m = V4(ctx.info, spec).to(dev); m.load_state_dict(torch.load(RES_DIR / f"{TAG}_s{sd}_weights.pt", map_location=dev, weights_only=False)[n]); members.append(m.eval())
    ens[n] = Ens(members).to(dev).eval()
arr = {n: {} for n in ens}
for k in EVAL_SETS:
    for n, d in eval_all(ctx, ens, k, full=True).items():
        for kk, a in d.items():
            arr[n][f"{k}__{kk}"] = a
for n in ens:
    save_result(f"{TAG}_{n}_ens", dict(part=f"E4-{EXP}", variant=n, seed="ens", seeds=list(CFG["seeds"]), size=CFG["size"], quick=bool(QUICK), smoke=bool(SMOKE)), arr[n])
print("E4 listo")
