"""#319 V-3 (design/319 13.2, 13.3; Y0-1..Y0-3 of 17.3): the error split into the interface-normal and -tangential
components, by region.

Error fields first (13.3): on every face, the velocity minus the exact value of its own variable (the area average of
the normal velocity over the face; the mass-weighted variant may be passed as another "exact"); the error field is
then mapped to the cell centres (the mean of the two faces of each direction; a wall face's error is its own, 0 for a
slip wall's normal velocity) and split by the reference interface's normal n and tangent t = (-n_y, n_x):
e_n = e . n, e_tau = e . t. The face errors themselves (not mapped) are also given per region (13.3, C's minor 2).

Regions (13.2), on the cell centres (and on the face positions for the unmapped errors):
  band_cells   |sd| <= 2.5 h                 (sd: the signed distance to the reference interface, heavy phase < 0)
  band_phys    |sd| <= d0, d0 = 2.5 h of the coarsest grid
  interior_heavy / interior_light   outside band_phys and outside the wall band, by the sign of sd
  wall_band    within w0 = 2 cells of the coarsest grid of a wall (boxes only)
  corner       wall_band and band_phys
Norms: max and L2 = (sum e^2 V)^(1/2) (the integral norm, area weighted); also the region's area.

Reference interfaces: Plane(n, d) (n . x = d, heavy where n . x < d), Circle(centre, R) (heavy inside), with the
periodic images on periodic axes.
"""

from __future__ import annotations

import numpy as np


class Plane:
    def __init__(self, nvec, d):
        nv = np.asarray(nvec, float)
        self.n = nv / np.linalg.norm(nv)
        self.d = float(d) / np.linalg.norm(nv)

    def sd(self, X, Y, px=False, py=False):
        return self.n[0] * X + self.n[1] * Y - self.d

    def normal(self, X, Y, px=False, py=False):
        return np.full_like(X, self.n[0]), np.full_like(X, self.n[1])


class Band:
    """A periodic oblique band (integer n): heavy where (n . x - d) mod 1 < w; two interfaces per period of n . x.
    sd: the signed distance to the nearer of the band's two edges (negative inside the heavy band)."""

    def __init__(self, nvec, d, w=0.5):
        self.nv = np.asarray(nvec, float)
        self.norm = float(np.linalg.norm(self.nv))
        self.d, self.w = float(d), float(w)

    def _s(self, X, Y):
        return np.mod(self.nv[0] * X + self.nv[1] * Y - self.d, 1.0)            # in [0, 1)

    def sd(self, X, Y, px=True, py=True):
        s = self._s(X, Y)
        inside = s < self.w
        d_in = np.minimum(s, self.w - s)                                       # to the edges, in s units
        d_out = np.minimum(s - self.w, 1.0 - s)
        return np.where(inside, -d_in, d_out) / self.norm

    def normal(self, X, Y, px=True, py=True):
        s = self._s(X, Y)
        inside = s < self.w
        near_upper = np.where(inside, s > self.w / 2, s < (1 + self.w) / 2)    # the edge s = w is the nearer
        sign = np.where(near_upper, 1.0, -1.0)                                 # outward of the heavy band
        return sign * self.nv[0] / self.norm, sign * self.nv[1] / self.norm


class Circle:
    """Heavy inside: sd = |x - c| - R (negative inside)."""

    def __init__(self, centre, R):
        self.c = np.asarray(centre, float)
        self.R = float(R)

    def _d(self, X, Y, px, py):
        dx, dy = X - self.c[0], Y - self.c[1]
        if px:
            dx = dx - np.round(dx)
        if py:
            dy = dy - np.round(dy)
        return dx, dy

    def sd(self, X, Y, px=False, py=False):
        dx, dy = self._d(X, Y, px, py)
        return np.hypot(dx, dy) - self.R

    def normal(self, X, Y, px=False, py=False):
        dx, dy = self._d(X, Y, px, py)
        r = np.maximum(np.hypot(dx, dy), 1e-300)
        return dx / r, dy / r


def positions(n, px, py):
    """Cell centres and face positions: (Xc, Yc), (Xu, Yu), (Xv, Yv) for Grid3's shapes."""
    h = 1.0 / n
    xc = (np.arange(n) + 0.5) * h
    xf = np.arange(n if px else n + 1) * h
    yf = np.arange(n if py else n + 1) * h
    Xc, Yc = np.meshgrid(xc, xc, indexing="ij")
    Xu, Yu = np.meshgrid(xf, xc, indexing="ij")
    Xv, Yv = np.meshgrid(xc, yf, indexing="ij")
    return (Xc, Yc), (Xu, Yu), (Xv, Yv)


def regions(n, iface, px, py, n_coarse):
    """{name: mask} on the cell centres, and the same on the face positions ((mask_u, mask_v))."""
    h, hc = 1.0 / n, 1.0 / n_coarse
    d0, w0 = 2.5 * hc, 2.0 * hc

    def masks(X, Y):
        sd = iface.sd(X, Y, px, py)
        wall = np.zeros_like(X, bool)
        if not px:
            wall |= (X <= w0 + 1e-12) | (X >= 1 - w0 - 1e-12)
        if not py:
            wall |= (Y <= w0 + 1e-12) | (Y >= 1 - w0 - 1e-12)
        bp = np.abs(sd) <= d0 + 1e-12
        m = {"band_cells": np.abs(sd) <= 2.5 * h + 1e-12, "band_phys": bp,
             "interior_heavy": ~bp & ~wall & (sd < 0), "interior_light": ~bp & ~wall & (sd >= 0)}
        if not (px and py):
            m["wall_band"] = wall
            m["corner"] = wall & bp
        return m
    (Xc, Yc), (Xu, Yu), (Xv, Yv) = positions(n, px, py)
    cells = masks(Xc, Yc)
    mu, mv = masks(Xu, Yu), masks(Xv, Yv)
    faces = {k: (mu[k], mv[k]) for k in cells}
    return cells, faces


def _to_cells(eu, ev, px, py):
    ex = 0.5 * (eu + np.roll(eu, -1, 0)) if px else 0.5 * (eu[:-1] + eu[1:])
    ey = 0.5 * (ev + np.roll(ev, -1, 1)) if py else 0.5 * (ev[:, :-1] + ev[:, 1:])
    return ex, ey


def _norms(e, m, V):
    x = e[m]
    return {"max": float(np.abs(x).max()) if x.size else 0.0, "L2": float(np.sqrt((x * x).sum() * V)),
            "area": float(m.sum() * V)}


def split(n, u, v, u_ex, v_ex, iface, px, py, n_coarse):
    """The normal / tangential error norms per region (cell-mapped), and the unmapped face errors per region."""
    V = (1.0 / n) ** 2
    eu, ev = u - u_ex, v - v_ex
    ex, ey = _to_cells(eu, ev, px, py)
    (Xc, Yc), _, _ = positions(n, px, py)
    nx, ny = iface.normal(Xc, Yc, px, py)
    en, et = ex * nx + ey * ny, -ex * ny + ey * nx
    cells, faces = regions(n, iface, px, py, n_coarse)
    out = {"mapped": {}, "faces": {}}
    for k, m in cells.items():
        out["mapped"][k] = {"e_n": _norms(en, m, V), "e_tau": _norms(et, m, V)}
    for k, (mu, mv) in faces.items():
        out["faces"][k] = {"e_x": _norms(eu, mu, V), "e_y": _norms(ev, mv, V)}
    return out


def exact_face_averages(n, vel, px, py, q=8):
    """The area averages of the normal velocity over the faces (Gauss-Legendre with q points along each face) of a
    velocity function vel(X, Y) -> (u, v)."""
    g, w = np.polynomial.legendre.leggauss(q)
    g, w = 0.5 * (g + 1), 0.5 * w
    h = 1.0 / n
    _, (Xu, Yu), (Xv, Yv) = positions(n, px, py)
    U = sum(wk * vel(Xu, Yu - 0.5 * h + gk * h)[0] for gk, wk in zip(g, w))
    Vv = sum(wk * vel(Xv - 0.5 * h + gk * h, Yv)[1] for gk, wk in zip(g, w))
    return U, Vv
