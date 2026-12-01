"""#319 V-3 (design/319 4.3, 17.2): surface tension by CSF on Grid3,

    F_f = sigma kappa_f (f_R - f_L) / h          (per unit volume, on the faces where f differs)

with the curvature kappa_f either "exact" (the given value: 1 / R for a circular drop of the heavy phase, with the
sign that pushes the pressure up inside) or "hf" (the library's height-function curvature,
basilisk_cupy.interface.curvature.curvature, NODATA outside the interfacial cells; on a face: the mean of the two
cells' values where both have one, else the one that has -- as the library's interfacial force).
"""

from __future__ import annotations

import importlib

import numpy as np

from prototypes.mac_v3.gravity import _face_value, _lib


def cell_curvature(g, f, sigma=1.0):
    """sigma kappa in the interfacial cells (NaN elsewhere): the library's height-function curvature."""
    from basilisk_cupy.backend import to_numpy

    C = importlib.import_module("basilisk_cupy.interface.curvature")
    H = importlib.import_module("basilisk_cupy.interface.heights")
    grid, bc = _lib(g)
    k = np.asarray(to_numpy(C.curvature(np.clip(f, 0.0, 1.0), bc, grid, sigma=sigma)), float)
    return np.where(k == H.NODATA, np.nan, k)


def tension_force(g, f, sigma, mode="exact", kappa=None, f_old=None):
    """(Fu, Fv) per unit volume on the faces of Grid3. f_old (#445): the corrections' force, phi_bar(sigma kappa(f),
    sigma kappa(f_old)) (f's interfacial cells; design/240 3.2) times the jump of f."""
    sk = np.full_like(f, sigma * float(kappa)) if mode == "exact" else cell_curvature(g, f, sigma)
    if f_old is not None and mode != "exact":
        from prototypes.mac_v3.gravity import phi_bar
        sk = phi_bar(sk, cell_curvature(g, f_old, sigma))
    h = g.h
    out = []
    for ax, per in ((0, g.px), (1, g.py)):
        ff, kk = (f, sk) if ax == 0 else (f.T, sk.T)
        if per:
            fl, fr = np.roll(ff, 1, 0), ff
            kl, kr = np.roll(kk, 1, 0), kk
            F = np.where(fr != fl, _face_value(kl, kr) * (fr - fl), 0.0) / h
        else:
            F = np.zeros((ff.shape[0] + 1,) + ff.shape[1:])
            fl, fr, kl, kr = ff[:-1], ff[1:], kk[:-1], kk[1:]
            F[1:-1] = np.where(fr != fl, _face_value(kl, kr) * (fr - fl), 0.0) / h
        out.append(F if ax == 0 else F.T)
    return out[0], out[1]
