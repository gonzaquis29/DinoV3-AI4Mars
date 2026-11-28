"""Estadística del estudio, versión mínima: ¿la diferencia entre dos modelos es real, equivalente o inconclusa?

Solo necesita numpy. Recibe una matriz de confusión por imagen ([N,4,4]) por modelo, como la que devuelve
`evaluar()` de sonda_minima.py. Misma lógica que notebooks/estudio_principal/a4m_stats.py, sin semillas múltiples,
sin Holm y sin otras métricas.

Por qué bootstrap por BLOQUES: las imágenes de prueba están ordenadas por tiempo y las vecinas se parecen (mismo lugar,
misma luz). Remuestrear imágenes sueltas subestima la incertidumbre; remuestreamos bloques de 10 imágenes seguidas.
"""
import numpy as np

TOL = 0.01          # diferencia mínima que consideramos importante: 0.01 de mIoU (decidida antes de correr)
REMUESTRAS = 2000
BLOQUE = 10


def miou(conf):
    """conf [...,4,4] -> mIoU promediando solo las clases presentes (unión > 0)."""
    tp = np.diagonal(conf, axis1=-2, axis2=-1).astype(float)
    union = conf.sum(-1) + conf.sum(-2) - tp
    return np.nanmean(np.where(union > 0, tp / np.maximum(union, 1), np.nan), axis=-1)


def indices_bloques(n, seed=0):
    """REMUESTRAS remuestras de n imágenes, armadas con bloques de BLOQUE imágenes consecutivas."""
    L = min(BLOQUE, n); rng = np.random.default_rng(seed)
    inicios = rng.integers(0, n - L + 1, (REMUESTRAS, int(np.ceil(n / L))))
    return (inicios[..., None] + np.arange(L)).reshape(REMUESTRAS, -1)[:, :n]


def comparar(conf_a, conf_b, tol=TOL):
    """Diferencia mIoU(A) - mIoU(B) con IC 95 % por bootstrap por bloques PAREADO (A y B usan las mismas remuestras)."""
    idx = indices_bloques(len(conf_a))
    d = miou(conf_a[idx].sum(1)) - miou(conf_b[idx].sum(1))       # una diferencia por remuestra
    delta = float(miou(conf_a.sum(0)) - miou(conf_b.sum(0)))
    lo, hi = np.percentile(d, [2.5, 97.5])
    if (lo > 0 or hi < 0) and abs(delta) >= tol:
        veredicto = "real"                    # el IC excluye 0 y el efecto es al menos tol
    elif lo > -tol and hi < tol:
        veredicto = "equivalente"             # TODO el IC cae dentro de (-tol, +tol): descartamos un efecto relevante
    else:
        veredicto = "inconcluso"              # los datos no permiten decidir
    return dict(delta=delta, lo=float(lo), hi=float(hi), veredicto=veredicto)


if __name__ == "__main__":
    # Prueba con datos inventados: dos modelos casi iguales sobre 300 imágenes.
    rng = np.random.default_rng(0)
    base = rng.integers(50, 500, (300, 4, 4)); base[:, np.arange(4), np.arange(4)] += 3000   # diagonal alta = aciertos
    otro = base.copy(); otro[:, 0, 0] += 20
    print("casi iguales   :", comparar(base, otro))
    peor = base.copy(); peor[:, np.arange(4), np.arange(4)] -= 600
    print("A claramente mejor:", comparar(base, peor))
