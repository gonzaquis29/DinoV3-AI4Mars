"""r3_lib — piezas compartidas de la ronda 3 (modelo, adaptación, TTA, sesgo por clase, partición T_dev / T_conf).

Reutiliza `a4m_lib` (datos, métricas, resultados) y NO la modifica. Las clases `LoRALinear`, `add_lora` y `Decoder` son copias de E_ronda2.py,
con los mismos nombres de parámetros, para poder cargar los pesos `R2_s*_weights.pt` de la ronda 2 sin reentrenar. `check_r2_keys()` lo comprueba.

Convención de bloques: `hidden_states[k]` es la salida del bloque k (1-based); `hidden_states[0]` son los embeddings. Un modelo con `start=s` copia los
bloques 0-based s..depth-1 (recibe `hidden_states[s]`); los niveles del decoder con t <= s salen del tronco congelado y los demás, de la cola adaptada.
"""
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from a4m_lib import (IGNORE, NUM_CLASSES, RADII, autocast, bb_info, iou_np, miou_np, per_image_conf, rope, to_map, load_backbone)

TAPS = (3, 6, 9, 12)
DIM = 256
T_SEED, T_CONF_BLOCKS, T_SEG = 20261123, 6, 100     # partición de T fijada el 23/11/2026, antes de correr nada de la ronda 3


# ---------------------------------------------------------------- partición T_dev / T_conf
def t_masks(n_T=2000, seg=T_SEG, seed=T_SEED, n_conf_blocks=T_CONF_BLOCKS):
    """Máscaras booleanas sobre las imágenes de T (en su orden): T_dev decide los experimentos, T_conf queda sellado para la confirmación.
    T son bloques de `seg` imágenes consecutivas (orden de reloj); se asigna cada bloque entero, no imágenes sueltas.
    Con el T real (2000 imágenes) son 20 bloques: 14 para T_dev y 6 para T_conf. Con otro tamaño (solo pruebas con datos falsos) se reparte ~30 % a T_conf."""
    if n_T != 2000:
        seg = max(1, n_T // 20); n_conf_blocks = max(1, int(round(0.3 * int(np.ceil(n_T / seg)))))
    nb = int(np.ceil(n_T / seg)); perm = np.random.default_rng(seed).permutation(nb)
    conf_blocks = set(perm[:n_conf_blocks].tolist()); slot = np.arange(n_T) // seg
    conf = np.array([s in conf_blocks for s in slot]); return ~conf, conf


# ---------------------------------------------------------------- modelo (nombres de parámetros idénticos a E_ronda2)
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float = None):
        super().__init__()
        self.base, self.scale = base, (alpha or r) / r
        self.lora_A = nn.Parameter(torch.randn(r, base.in_features) / base.in_features ** 0.5)
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))

    def forward(self, x):
        return self.base(x) + (x @ self.lora_A.T @ self.lora_B.T) * self.scale


def add_lora(block, r):
    for name, mod in list(block.named_modules()):
        for cname, child in list(mod.named_children()):
            if isinstance(child, nn.Linear):
                setattr(mod, cname, LoRALinear(child, r))


class Decoder(nn.Module):
    def __init__(self, C, n_in, dim=DIM):
        super().__init__()
        self.proj = nn.ModuleList([nn.Sequential(nn.BatchNorm2d(C), nn.Conv2d(C, dim, 1)) for _ in range(n_in)])
        self.fuse = nn.Sequential(nn.Conv2d(dim * n_in, dim, 3, padding=1), nn.BatchNorm2d(dim), nn.ReLU(True))
        self.up1 = nn.Sequential(nn.Conv2d(dim, dim // 2, 3, padding=1), nn.BatchNorm2d(dim // 2), nn.ReLU(True))
        self.up2 = nn.Sequential(nn.Conv2d(dim // 2, dim // 4, 3, padding=1), nn.BatchNorm2d(dim // 4), nn.ReLU(True))
        self.cls = nn.Conv2d(dim // 4, NUM_CLASSES, 1)

    def forward(self, maps):                                           # logits a 4x la rejilla de tokens
        z = self.fuse(torch.cat([p(f.float()) for p, f in zip(self.proj, maps)], 1))
        z = self.up1(F.interpolate(z, scale_factor=2, mode="bilinear", align_corners=False))
        z = self.up2(F.interpolate(z, scale_factor=2, mode="bilinear", align_corners=False))
        return self.cls(z)


# spec: mode = frozen | lora | ft | lnbias ; start = primer bloque (0-based) de la cola copiada ; rank = rango de LoRA
class Variant(nn.Module):
    """Decoder + (opcional) copia de la cola del backbone desde el bloque `start`, adaptada según `mode`."""

    def __init__(self, info, spec):
        super().__init__()
        self.spec = dict(spec); self.mode = spec["mode"]; self.start = spec.get("start", info["depth"])
        self.head = Decoder(info["C"], len(TAPS))
        self.blocks, self.norm = None, None
        if self.mode == "frozen":
            return
        self.blocks = nn.ModuleList([copy.deepcopy(b) for b in info["blocks"][self.start:]])
        self.norm = copy.deepcopy(info["norm"])
        for p in list(self.blocks.parameters()) + list(self.norm.parameters()):
            p.requires_grad = False
        if self.mode == "lora":
            for b in self.blocks:
                add_lora(b, spec["rank"])
        elif self.mode == "ft":
            for p in list(self.blocks.parameters()) + list(self.norm.parameters()):
                p.requires_grad = True
        elif self.mode == "lnbias":                                    # solo LayerNorm y sesgos (parámetros de 1 dimensión) de la cola, más la norma final
            for p in list(self.blocks.parameters()) + list(self.norm.parameters()):
                p.requires_grad = p.ndim == 1
        else:
            raise ValueError(self.mode)

    def train(self, mode=True):
        super().train(mode)
        if self.blocks is not None:
            self.blocks.eval(); self.norm.eval()                       # sin dropout en el backbone
        return self

    def tail_params(self):
        return [] if self.blocks is None else [(n, p) for n, p in self.named_parameters() if p.requires_grad and not n.startswith("head.")]

    def param_groups(self, cfg, depth):
        """Grupos de optimización con su tasa de aprendizaje. ft: tasa por bloque decreciente hacia atrás (layer-wise decay)."""
        groups = [{"params": list(self.head.parameters()), "lr": cfg["head_lr"]}]
        tp = self.tail_params()
        if not tp:
            return groups
        if self.mode == "lora":
            groups.append({"params": [p for _, p in tp], "lr": cfg["lora_lr"]})
        elif self.mode == "lnbias":
            groups.append({"params": [p for _, p in tp], "lr": cfg["lnb_lr"]})
        else:                                                           # ft
            for i in range(len(self.blocks)):
                lr = cfg["ft_lr"] * cfg["ft_decay"] ** (depth - 1 - (self.start + i))
                groups.append({"params": [p for n, p in tp if n.startswith(f"blocks.{i}.")], "lr": lr})
            groups.append({"params": [p for n, p in tp if n.startswith("norm.")], "lr": cfg["ft_lr"]})
        return [g for g in groups if g["params"]]


def keep_state(v):
    """Lo que se guarda de una variante: el decoder entero (con las estadísticas de BatchNorm) y los parámetros entrenables de la cola."""
    keep = {n for n, _ in v.tail_params()}
    return {k: x.detach().clone() for k, x in v.state_dict().items() if k.startswith("head.") or k in keep}


class Ctx:
    """Backbone congelado en un dispositivo. `trunk(x)` lo corre UNA vez por lote y devuelve todos los hidden_states; cada variante toma de ahí lo que necesita."""

    def __init__(self, device, bb=None):
        self.device = device; self.bb = bb or load_backbone(device); self.info = bb_info(self.bb)
        self.norm, self.depth, self.npre, self.patch = self.info["norm"], self.info["depth"], self.info["n_prefix"], self.info["patch"]
        assert TAPS[-1] == self.depth, "los niveles del decoder asumen 12 bloques"
        self._pos = {}

    def pos(self, size):
        if size not in self._pos:
            self._pos[size] = rope(self.bb, size, self.device)
        return self._pos[size]

    @torch.no_grad()
    def trunk(self, x):
        with autocast(self.device):
            return self.bb(pixel_values=x, output_hidden_states=True).hidden_states

    def grid_of(self, hs):
        return int(round((hs[0].shape[1] - self.npre) ** 0.5))

    def logits(self, v, hs, size):
        """Logits [B,4,4g,4g] de la variante `v`. Con cola copiada, los niveles t > start salen de la cola adaptada."""
        g = self.grid_of(hs)
        with autocast(self.device):
            tail = {}
            if v.blocks is not None:
                pos, h = self.pos(size), hs[v.start]
                for i, blk in enumerate(v.blocks):
                    o = blk(h, position_embeddings=pos); h = o[0] if isinstance(o, (tuple, list)) else o
                    tail[v.start + i + 1] = h
            maps = []
            for t in TAPS:
                if t in tail:
                    x = v.norm(tail[t]) if t == self.depth else tail[t]
                else:
                    x = self.norm(hs[t]) if t == self.depth else hs[t]
                maps.append(to_map(x, self.npre, g))
            return v.head(maps)


def load_variant(ctx, spec, state, device):
    v = Variant(ctx.info, spec).to(device)
    missing, unexpected = v.load_state_dict(state, strict=False)
    assert not unexpected, f"claves inesperadas al cargar pesos: {unexpected[:4]}"
    kept = [m for m in missing if m.startswith("head.") or ("lora" in m)]
    assert not kept, f"faltan parámetros entrenables al cargar: {kept[:4]}"
    return v.eval()


def check_r2_keys(state_dict_from_file, info):
    """Comprueba (sin GPU) que un estado `lora` de la ronda 2 encaja con `Variant`; levanta AssertionError si no."""
    spec = dict(mode="lora", start=10, rank=8)
    v = Variant(info, spec)
    mine = {k: tuple(x.shape) for k, x in keep_state(v).items()}
    theirs = {k: tuple(x.shape) for k, x in state_dict_from_file.items()}
    assert mine == theirs, f"claves/formas distintas: solo mías {sorted(set(mine) - set(theirs))[:3]}, solo del archivo {sorted(set(theirs) - set(mine))[:3]}"
    return True


# ---------------------------------------------------------------- sesgo por clase
def fit_bias(logp, y, grid=None, passes=3, device="cpu"):
    """Sesgo aditivo b[c] sobre log-probabilidades que maximiza el mIoU de val. b[0]=0 (solo importan las diferencias).
    logp: [N,4,h,w] (fp16, CPU), y: [N,h,w] con IGNORE. Búsqueda por coordenadas (3 pasadas) sobre una rejilla pequeña; 3 parámetros, 500 imágenes."""
    grid = np.arange(-2.0, 2.01, 0.1) if grid is None else grid
    lp = logp.to(device).float(); yy = y.to(device).long(); keep = yy != IGNORE; yk = yy[keep]; lpk = lp.permute(0, 2, 3, 1)[keep]       # [P,4]
    b = torch.zeros(NUM_CLASSES, device=device)

    def score(bv):
        pred = (lpk + bv).argmax(1); conf = torch.bincount(yk * 4 + pred, minlength=16).view(4, 4).cpu().numpy()
        return float(miou_np(conf))
    best = score(b)
    for _ in range(passes):
        for c in range(1, NUM_CLASSES):
            for g in grid:
                bt = b.clone(); bt[c] = float(g); s = score(bt)
                if s > best + 1e-9:
                    best, b = s, bt
    return b.cpu().numpy().astype(np.float32), best


# ---------------------------------------------------------------- vistas de TTA
def make_views(sizes, flip):
    """Lista de (tamaño, volteo). TTA 'none' = [(base, False)]."""
    return [(s, f) for s in sizes for f in ((False, True) if flip else (False,))]
