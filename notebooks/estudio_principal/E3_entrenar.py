# %% [markdown]
# # AI4Mars × DINOv3 — Ronda 3: entrenamiento de los experimentos R3-1, R3-2 y R3-3
#
# Un solo script, tres experimentos (variable `R3_EXP`). Mismo DINOv3 ViT-B/16 congelado de la ronda 2, mismo decoder multinivel (bloques 3, 6, 9, 12), mismo aumento
# (recorte 50–100 % y volteo), misma partición (`A4M_NBIG=2000`, hueco de 24 h) y misma receta (AdamW, OneCycle con 10 % de calentamiento, recorte de gradiente 1.0,
# mejor época **por validación**). Lo único que cambia entre experimentos está en `EXPS`.
#
# | `R3_EXP` | Experimento | Variantes | Qué cambia respecto del control `dec_ce` de la ronda 2 |
# |---|---|---|---|
# | `1` | **R3-1 resolución** | `dec768` | entrada a 768 px (rejilla 48×48) en vez de 512 |
# | `2` | **R3-2 adaptación** | `lora6`, `ft4`, `lnb6` | adaptar más y más tarde el mismo DINOv3: LoRA rango 16 en los bloques 7–12; ajuste fino de los bloques 9–12 con tasa decreciente por capa; solo LayerNorm + sesgos de los bloques 7–12 |
# | `3` | **R3-3 receta final** | `final` | la combinación que fije `final_recipe.json` según la regla de inclusión (se escribe tras ver R3-0 a R3-2, usando solo T_dev) |
#
# El control (`dec_ce`, 3 semillas, 16 épocas, 512 px) **no se reentrena**: se lee de la ronda 2. Las comparaciones son pareadas sobre las mismas imágenes de T.
#
# ## Qué se guarda
# `R3{exp}_{variante}_s{semilla}.json/.npz` con el mismo formato que la ronda 2 (`{val,T,M1,M2,M3}__conf` por imagen y radio de borde, `__calib`, `__agree`), y
# `R3{exp}_s{semilla}_weights.pt` (decoder y parámetros adaptados) para poder aplicar sesgo por clase, TTA y ensamble después con `E3_0_inferencia.py`.
#
# ## Qué NO se hace
# No se ajustan hiperparámetros por variante mirando T ni M1–M3. Las tasas de aprendizaje de la cola (`lora_lr`, `ft_lr`, `lnb_lr`) son valores fijados antes de correr y no se
# barrieron (se declara como limitación); la **época** sí se elige en val.
#
# Variables: `R3_EXP`, `R3_EPOCHS`, `R3_SEEDS` (p. ej. `0,1`), `A4M_QUICK=1` (400 imágenes, 1 época, mide el costo por paso), `A4M_SMOKE=1` (CPU, datos falsos).

# %% 0. Configuración
import sys, os, json, time, shutil, threading, gc, copy, random
from pathlib import Path

os.environ.setdefault("A4M_NBIG", "2000")
LIB = next((f for d in range(6) for f in Path("/kaggle/input").glob("*/" * d + "a4m_lib.py")), Path.cwd() / "a4m_lib.py")
sys.path.insert(0, str(LIB.parent))
from a4m_lib import *
import a4m_lib
from r3_lib import *

EXP = os.environ.get("R3_EXP", "1")
EXPS = {
    "1": dict(size=768, epochs=12, seeds="0,1", tag="R31", variants={"dec768": dict(mode="frozen")}),
    "2": dict(size=512, epochs=10, seeds="0,1", tag="R32",
              variants={"lora6": dict(mode="lora", start=6, rank=16), "ft4": dict(mode="ft", start=8), "lnb6": dict(mode="lnbias", start=6)}),
}
if EXP == "3":                                                      # la receta final la escribe el análisis (G3) tras R3-0..R3-2; no se inventa aquí
    EXPS["3"] = {**dict(epochs=12, seeds="0,1,2", tag="R33"), **json.load(open(Path(a4m_lib.__file__).with_name("final_recipe.json")))}
E = EXPS[EXP]
CFG = dict(size=E["size"], n_val=500, seeds=tuple(int(s) for s in os.environ.get("R3_SEEDS", E["seeds"]).split(",")),
           epochs=int(os.environ.get("R3_EPOCHS", E["epochs"])), bs=16, head_lr=5e-4, lora_lr=3e-4, ft_lr=1e-4, ft_decay=0.8, lnb_lr=5e-4,
           lovasz_weight=1.0, clip=1.0)
VARIANTS, TAG = E["variants"], E["tag"]
if SMOKE:
    CFG.update(size=64, n_val=6, seeds=(0, 1), epochs=2, bs=4)
if QUICK:
    CFG.update(seeds=(0,), epochs=1)
N_POOL_CAP = 24 if SMOKE else 400 if QUICK else None
setup_dirs(); DEVS = devices()
for f in ("hipotesis_ronda3.json",):
    shutil.copy(Path(a4m_lib.__file__).with_name(f), OUT / f)
print(f"R3-{EXP} | variantes {list(VARIANTS)} | {CFG['size']} px | épocas {CFG['epochs']} | semillas {CFG['seeds']} | GPUs {DEVS}")

# %% 1. Auditoría de datos (idéntica a la ronda 2: ningún archivo en dos conjuntos, hueco de 24 h, casi-duplicados fuera del entrenamiento)
ROOT = make_fake_dataset(OUT / "fake_data") if SMOKE else find_root()
SPLITS = build_splits(ROOT, n_val=CFG["n_val"])
SPLITS, AUDIT = audit_splits(SPLITS, dedup=int(os.environ.get("A4M_DEDUP", 8)))
json.dump(AUDIT, open(OUT / "auditoria_datos.json", "w"), indent=1)

# %% 2. Datos en RAM al tamaño de entrada (uint8); el aumento se hace en la GPU
train_pairs = SPLITS["train"][:N_POOL_CAP] if N_POOL_CAP else SPLITS["train"]
W = 1 if SMOKE else 8
DATA = {"train": load_images(train_pairs, CFG["size"], native_labels=False, workers=W)}
for k in EVAL_SETS:
    DATA[k] = load_images(SPLITS[k], CFG["size"], native_labels=True, workers=W)
M3_FOR_M1 = load_m3_labels(SPLITS["M1_m3label"], DATA["M1"][1])
N_TRAIN = len(DATA["train"][0]); print("imágenes de entrenamiento:", N_TRAIN, "|", {k: len(DATA[k][0]) for k in EVAL_SETS})
_MEAN_T, _STD_T = torch.tensor(MEAN).view(1, 3, 1, 1), torch.tensor(STD).view(1, 3, 1, 1)


def make_batch(idx, rng, device):
    imgs, labs = DATA["train"]
    g = torch.from_numpy(np.stack([imgs[i] for i in idx])).to(device).float().div(255).unsqueeze(1)
    l = torch.from_numpy(np.stack([labs[i] for i in idx])).to(device).float().unsqueeze(1)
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


# %% 3. Pérdida Lovász (opcional por variante: `lov`), igual que la ronda 2
def lovasz_grad(gt_sorted):
    gts = gt_sorted.sum(); inter = gts - gt_sorted.cumsum(0); union = gts + (1 - gt_sorted).cumsum(0)
    jac = 1.0 - inter / union
    if len(gt_sorted) > 1:
        jac[1:] = jac[1:] - jac[:-1]
    return jac


def lovasz_softmax(prob, y):
    C = prob.shape[1]
    p = prob.permute(0, 2, 3, 1).reshape(-1, C); yy = y.reshape(-1); keep = yy != IGNORE
    p, yy = p[keep], yy[keep]; losses = []
    for c in range(C):
        fg = (yy == c).float()
        if fg.sum() == 0:
            continue
        err_sorted, perm = torch.sort((fg - p[:, c]).abs(), descending=True)
        losses.append(torch.dot(err_sorted, lovasz_grad(fg[perm])))
    return torch.stack(losses).mean() if losses else p.sum() * 0.0


# %% 4. Evaluación (mismo formato que la ronda 2)
@torch.no_grad()
def eval_all(ctx, V, key, full):
    ds = ImageSet(*DATA[key], extra=M3_FOR_M1 if key == "M1" else None)
    out = {n: dict(conf=[], calib=[], agree=[]) for n in V}
    for v in V.values():
        v.eval()
    for batch in DataLoader(ds, batch_size=8, shuffle=False, num_workers=0):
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


# %% 5. Una semilla = todas las variantes del experimento sobre un tronco congelado compartido
INIT_LOCK = threading.Lock()


def run_seed(seed, device):
    names = {n: f"{TAG}_{n}_s{seed}" for n in VARIANTS}
    if all(have(nm) for nm in names.values()):
        print(f"[seed {seed}] ya está hecha"); return
    ctx = Ctx(device)
    with INIT_LOCK:
        seed_all(seed); V = {n: Variant(ctx.info, s).to(device) for n, s in VARIANTS.items()}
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
            x, y = make_batch(np.sort(order[b * CFG["bs"]:(b + 1) * CFG["bs"]]), arng, device); hs = ctx.trunk(x)
            for n, v in V.items():
                lo = ctx.logits(v, hs, CFG["size"]).float()
                loss = F.cross_entropy(F.interpolate(lo, size=y.shape[-2:], mode="bilinear", align_corners=False), y, ignore_index=IGNORE)
                if VARIANTS[n].get("lov"):
                    loss = loss + CFG["lovasz_weight"] * lovasz_softmax(lo.softmax(1), y[:, 2::4, 2::4])
                opts[n].zero_grad(set_to_none=True); scalers[n].scale(loss).backward(); scalers[n].unscale_(opts[n])
                nn.utils.clip_grad_norm_(params[n], CFG["clip"]); scalers[n].step(opts[n]); scalers[n].update(); scheds[n].step()
                if b % 20 == 0:
                    run[n] += loss.item()
            n_logged += b % 20 == 0
            if ep == start and device.type == "cuda" and b == 4:
                torch.cuda.synchronize(); t_warm = time.time()
            if ep == start and b == t_probe and b > 4 and device.type == "cuda":
                torch.cuda.synchronize(); full_steps = len(SPLITS["train"]) // CFG["bs"]; sps = (time.time() - t_warm) / (b - 4)
                print(f"[seed {seed}] COSTO MEDIDO: {sps:.2f} s/paso ({len(V)} variantes, bs {CFG['bs']}, {CFG['size']} px) → ~{sps * full_steps / 60:.1f} min/época con "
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
        meta = dict(part=f"R3-{EXP}", variant=n, spec=VARIANTS[n], seed=seed, epochs=Ep, size=CFG["size"], n=N_TRAIN, n_T=N_BIG, gap_s=GAP_S,
                    cfg={k: CFG[k] for k in ("head_lr", "lora_lr", "ft_lr", "ft_decay", "lnb_lr", "bs", "clip")}, val_miou=best[n], best_epoch=best_ep[n],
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
print(f"R3-{EXP} terminado en {(time.time() - t0) / 60:.1f} min | errores: {errors or 'ninguno'}")
assert not errors, errors
print("Siguiente paso: bajar la salida a results/estudio_principal/raw/r3 y correr G3_ronda3_resultados.py (veredictos).")
