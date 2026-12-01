"""#319 V-3 Y7 / Y0-9 (design/319 17.6a (5)): the perturbation energy in the mass inner product,

    E'(t) = 1/2 sum m |du|^2,   du = u_S - u_U  (the perturbed run minus the unperturbed one),

the masses those of the unperturbed run at that time (the prototype: the dual masses m_F, which include V = h^2).
Also the Y7 initial fields (the perturbations L and S from the node stream function psi', the band of the heavy phase
x in [8 h, 24 h), the base U = (1, 0)) on Grid3 periodic.
"""

from __future__ import annotations

import math

import numpy as np


def eprime(du, dv, mu, mv):
    return 0.5 * float((mu * du * du).sum() + (mv * dv * dv).sum())


def y7_fields(n=64, ic="L", eps=1e-6, my=4, mx=4):
    """(u, v) of the perturbed initial state (u includes U = 1) on Grid3's periodic layout: u[i, j] at the face
    x = i h of row j, v[i, j] at the face y = j h of column i; psi' on the nodes (i h, j h)."""
    h = 1.0 / n
    I, J = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    if ic == "L":
        psi = np.where(I == 25, 1.0, 0.0) * np.cos(2 * math.pi * my * J / n) * eps / (2 * math.pi * my)
    else:
        psi = np.cos(2 * math.pi * mx * I / n) * np.cos(2 * math.pi * my * J / n) * eps / (2 * math.pi * my)
    u = 1.0 + (np.roll(psi, -1, 1) - psi) / h
    v = -(np.roll(psi, -1, 0) - psi) / h
    return u, v


def band_fraction(n=64, off=0):
    f = np.zeros((n, n))
    f[8 + off:24 + off, :] = 1.0
    return f
