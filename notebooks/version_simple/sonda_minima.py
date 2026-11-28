"""Sonda lineal sobre DINOv3 congelado, versión mínima (~100 líneas útiles).

Es la MISMA receta que usa el estudio (notebooks/estudio_principal/), sin la infraestructura de Kaggle
(caché en disco, 2 GPUs, resultados por semilla). Sirve para entender y explicar el método; las cifras del
artículo salen del código completo, no de este archivo.

Idea en una frase: congelamos DINOv3, le sacamos un vector por cada parche de 16x16 píxeles, y entrenamos
solo una capa lineal que dice a qué clase pertenece cada parche.

Uso:  python sonda_minima.py RUTA_AI4MARS      (carpeta que contiene msl/ncam/...)
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel

# ------------------------------------------------------------------ 1. constantes
CLASES = ["soil", "bedrock", "sand", "big_rock"]    # etiquetas 0..3 en el PNG
IGNORAR = 255                                       # píxeles sin etiquetar: no cuentan ni en el loss ni en la métrica
TAM = 512                                           # las imágenes se redimensionan a 512x512 -> grilla de 32x32 parches
MEDIA, DESV = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)   # estadísticas de ImageNet (las del preentrenamiento)
SEMILLA = 0
dispositivo = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(SEMILLA); np.random.seed(SEMILLA)


# ------------------------------------------------------------------ 2. datos
def cargar(img_path, lbl_path, nativo):
    """Imagen en gris -> tensor [3,512,512] normalizado. Etiqueta como entero [H,W].
    nativo=True deja la etiqueta a su tamaño original (para evaluar); False la lleva a 512 con vecino más cercano."""
    g = np.asarray(Image.open(img_path).convert("L").resize((TAM, TAM), Image.BILINEAR))
    x = torch.from_numpy(g).float().div(255)[None].expand(3, -1, -1)           # el gris se repite en 3 canales
    x = (x - torch.tensor(MEDIA).view(3, 1, 1)) / torch.tensor(DESV).view(3, 1, 1)
    m = np.array(Image.open(lbl_path)); m = m[..., 0] if m.ndim == 3 else m
    lut = np.full(256, IGNORAR, np.uint8); lut[:4] = np.arange(4)               # cualquier valor distinto de 0..3 -> ignorar
    y = lut[m]
    if not nativo:
        y = np.asarray(Image.fromarray(y).resize((TAM, TAM), Image.NEAREST))
    return x, torch.from_numpy(y.astype(np.int64))


# ------------------------------------------------------------------ 3. modelo: backbone congelado + capa lineal
backbone = AutoModel.from_pretrained("facebook/dinov3-vitb16-pretrain-lvd1689m").to(dispositivo).eval()
for p in backbone.parameters():
    p.requires_grad = False                         # nada del backbone se entrena

C = backbone.config.hidden_size                     # 768 canales por parche
N_PREFIJO = 1 + backbone.config.num_register_tokens # token [CLS] + tokens "registro": no son parches, se descartan
GRILLA = TAM // backbone.config.patch_size          # 512 / 16 = 32

# BatchNorm (2*768 parámetros) + conv 1x1 (768*4 + 4) = 4,612 parámetros entrenables: los "4.6 k" del artículo.
cabeza = nn.Sequential(nn.BatchNorm2d(C), nn.Conv2d(C, len(CLASES), 1)).to(dispositivo)
print("parámetros entrenables:", sum(p.numel() for p in cabeza.parameters()))


def logits(x):
    """[B,3,512,512] -> [B,4,32,32] (una predicción por parche)."""
    with torch.no_grad():                                                      # el backbone no necesita gradientes
        tok = backbone(pixel_values=x).last_hidden_state                       # [B, 5+1024, 768]
    mapa = tok[:, N_PREFIJO:, :].transpose(1, 2).reshape(x.shape[0], C, GRILLA, GRILLA)
    return cabeza(mapa)


# ------------------------------------------------------------------ 4. métrica: mIoU
def matriz_confusion(pred, y):
    """Cuenta cuántos píxeles de la clase real i se predijeron como j (4x4), ignorando los píxeles sin etiqueta."""
    ok = y != IGNORAR
    return torch.bincount(y[ok] * 4 + pred[ok], minlength=16).view(4, 4).cpu().numpy()


def miou(conf):
    """IoU de una clase = aciertos / (reales + predichos - aciertos). mIoU = promedio de las clases que existen."""
    tp = np.diag(conf).astype(float)
    union = conf.sum(0) + conf.sum(1) - tp
    iou = np.where(union > 0, tp / np.maximum(union, 1), np.nan)               # clase ausente -> no entra al promedio
    return np.nanmean(iou), iou


# ------------------------------------------------------------------ 5. entrenar y evaluar
def entrenar(pares_train, epocas=5, bs=16, lr=1e-3):
    opt = torch.optim.AdamW(cabeza.parameters(), lr=lr, weight_decay=1e-4)
    pasos = len(pares_train) // bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epocas * pasos, pct_start=0.1)
    for ep in range(epocas):
        cabeza.train()
        orden = np.random.permutation(len(pares_train))
        for b in range(pasos):
            lote = [cargar(*pares_train[i], nativo=False) for i in orden[b * bs:(b + 1) * bs]]
            x = torch.stack([l[0] for l in lote]).to(dispositivo); y = torch.stack([l[1] for l in lote]).to(dispositivo)
            lg = F.interpolate(logits(x), size=y.shape[-2:], mode="bilinear", align_corners=False)   # 32x32 -> 512x512
            loss = F.cross_entropy(lg, y, ignore_index=IGNORAR)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        print(f"época {ep}: loss {loss.item():.3f}")


@torch.no_grad()
def evaluar(pares_test):
    """Devuelve una matriz de confusión por imagen (se necesita por imagen para el bootstrap, ver estadistica_minima.py)."""
    cabeza.eval(); confs = []
    for ip, lp in pares_test:
        x, y = cargar(ip, lp, nativo=True)
        lg = F.interpolate(logits(x[None].to(dispositivo)), size=y.shape, mode="bilinear", align_corners=False)
        confs.append(matriz_confusion(lg.argmax(1)[0], y.to(dispositivo)))
    return np.stack(confs)                                                     # [N,4,4]


# ------------------------------------------------------------------ 6. punto de entrada
def pares(img_dir, lbl_dir):
    """Empareja cada PNG de etiquetas con su imagen por nombre."""
    imgs = {p.stem.lower(): p for p in Path(img_dir).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    out = []
    for lp in sorted(Path(lbl_dir).glob("*.png")):
        s = lp.stem.lower(); s = s[:-7] if s.endswith("_merged") else s
        if s in imgs:
            out.append((imgs[s], lp))
    return out


if __name__ == "__main__":
    nc = Path(sys.argv[1]) / "msl" / "ncam"
    img_dir = nc / "images" / "edr"
    test = pares(img_dir, nc / "labels" / "test" / "masked-gold-min1-100agree")      # M1: al menos 1 experto etiquetó el píxel
    ids_test = {ip.stem.lower() for ip, _ in test}
    train = [p for p in pares(img_dir, nc / "labels" / "train") if p[0].stem.lower() not in ids_test]  # sin fuga train->test
    print(f"train {len(train)} | test M1 {len(test)}")
    entrenar(train)
    conf = evaluar(test)
    m, por_clase = miou(conf.sum(0))
    print(f"mIoU M1 = {m:.3f}", dict(zip(CLASES, np.round(por_clase, 3))))
