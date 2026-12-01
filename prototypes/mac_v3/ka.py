"""#449 (B's decision 2): the carried value K-A of design/180_r2_second_order_transport.md 2.2-2.4, for the prototype's
momentum sweeps on both paths (prototypes.mac_v2.transport.Transport / Transport3: path (i); prototypes.mac_v3.grid3.
_sweep0 / Transport3Box: path (ii)) and for the predictor's rate (advect3.advect_rate_T, grid3.advect_rate3).

  carried value   c_e = q_G + delta_e;   interior face: delta = (1 - C)/6 [(2 - C) a + (1 + C) b],  a = q_D - q_G,
                  b = q_G - q_U, C = |Phi_e| / h^2 (Phi_e: the dual face's volume flux, the same average as its mass
                  flux); band face: delta = 0 (the donor value). The predictor: C = 0, delta = (2 a + b) / 6.
  G, D, U         G: the donor (by the sign of the dual mass flux), D: the receiver, U: G's upstream neighbour along
                  the sweep, all dual control volumes of the same kind.
  the sets        from f^n only (the start of the step; not changed between the two sweeps): a uniform cell has
                  rho(f^n) equal (relative 1e-12) in itself and its 3 x 3 neighbours (wrapped on a periodic axis;
                  A's choice: on a walled axis only the neighbours inside the box are compared); an interior control
                  volume: both its cells uniform (the wall faces never); an interior face: U, G, D all interior.
                  A's addition beyond the design (C's minor 1 on #449): a face whose D is outside / a wall face is a
                  band face, as one whose U is.
Two kinds of dual faces along the sweep axis (axis 0 of the arrays passed):
  "centre"  between the control volumes k and k + 1 of the line (the duals of the sweep-direction velocity, at the
            cell centres): periodic: K = n volumes, faces k = 0..n-1; walled: K = n + 1 (the wall faces included),
            faces k = 0..n-1.
  "face"    at the cell faces of the sweep axis, between the cells k - 1 and k (the duals of the other velocity):
            periodic: n faces; walled: n + 1 faces (the two wall faces with one side outside).
"""

from __future__ import annotations

import numpy as np

REL = 1e-12


def uniform_cells(f, rho1, rho2, px, py):
    rho = rho1 * f + rho2 * (1.0 - f)
    n0, n1 = f.shape
    ok = np.ones_like(f, bool)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == 0 and dj == 0:
                continue
            nb = np.roll(np.roll(rho, -di, 0), -dj, 1)
            same = np.abs(nb - rho) <= REL * np.abs(rho)
            inside = np.ones_like(f, bool)
            if not px:
                i = np.arange(n0)[:, None] + di
                inside &= (i >= 0) & (i < n0)
            if not py:
                j = np.arange(n1)[None, :] + dj
                inside &= (j >= 0) & (j < n1)
            ok &= same | ~inside
    return ok


def cv_masks(U, px, py):
    """Interior control volumes of u (x faces) and v (y faces): both cells uniform; wall faces never."""
    if px:
        mu = U & np.roll(U, 1, 0)
    else:
        mu = np.zeros((U.shape[0] + 1, U.shape[1]), bool)
        mu[1:-1] = U[1:] & U[:-1]
    if py:
        mv = U & np.roll(U, 1, 1)
    else:
        mv = np.zeros((U.shape[0], U.shape[1] + 1), bool)
        mv[:, 1:-1] = U[:, 1:] & U[:, :-1]
    return mu, mv


def _idx(kind, per, K):
    """(iLL, iL, iR, iRR) index arrays along axis 0 for every dual face, with -1 for 'outside'."""
    if kind == "centre":
        k = np.arange(K if per else K - 1)
        if per:
            return (k - 1) % K, k, (k + 1) % K, (k + 2) % K
        bad = lambda x: np.where((x < 0) | (x > K - 1), -1, x)  # noqa: E731
        return bad(k - 1), k, k + 1, bad(k + 2)
    k = np.arange(K if per else K + 1)
    if per:
        return (k - 2) % K, (k - 1) % K, k, (k + 1) % K
    bad = lambda x: np.where((x < 0) | (x > K - 1), -1, x)  # noqa: E731
    return bad(k - 2), bad(k - 1), bad(k), bad(k + 1)


def _take(a, i):
    out = np.take(a, np.clip(i, 0, a.shape[0] - 1), axis=0)
    valid = (i >= 0).reshape((-1,) + (1,) * (a.ndim - 1))
    return out, np.broadcast_to(valid, out.shape)


def carry(q, interior, M, Phi, h, per, kind, rate=False, stats=None, return_inner=False):
    """The carried value on the dual faces of a line along axis 0. q, interior: the control volumes' values and
    interior flags (axis 0 along the sweep); M, Phi: the dual faces' mass and volume fluxes (shape of the faces).
    rate=True: the predictor's C = 0 form. Returns c (shape of M); the donor value where the face is a band face."""
    K = q.shape[0]
    iLL, iL, iR, iRR = _idx(kind, per, K)
    qLL, vLL = _take(q, iLL)
    qL, vL = _take(q, iL)
    qR, vR = _take(q, iR)
    qRR, vRR = _take(q, iRR)
    mLL = _take(interior, iLL)[0] & vLL
    mL = _take(interior, iL)[0] & vL
    mR = _take(interior, iR)[0] & vR
    mRR = _take(interior, iRR)[0] & vRR
    pos = M > 0
    qG = np.where(pos, np.where(vL, qL, 0.0), np.where(vR, qR, 0.0))
    qD = np.where(pos, qR, qL)
    qU = np.where(pos, qLL, qRR)
    inner = np.where(pos, mLL & mL & mR, mL & mR & mRR)
    a, b = qD - qG, qG - qU
    if rate:
        delta = (2.0 * a + b) / 6.0
    else:
        C = np.abs(Phi) / (h * h)
        delta = (1.0 - C) / 6.0 * ((2.0 - C) * a + (1.0 + C) * b)
    if stats is not None:
        stats["faces"] = stats.get("faces", 0) + int(inner.size)
        stats["interior"] = stats.get("interior", 0) + int(inner.sum())
    out = np.where(inner, qG + delta, qG)
    return (out, inner) if return_inner else out


class default_ka:
    """A context in which S1V3 / S1Box / Transport / Transport3Box are built with carry="KA" unless told otherwise
    (so that the existing Y0 drivers run with K-A unchanged). Outside it, nothing is changed."""

    def __enter__(self):
        from prototypes.mac_v2 import transport as T2
        from prototypes.mac_v3 import grid3 as G3
        from prototypes.mac_v3 import s1v3 as S3
        self.saved = [(S3.S1V3, S3.S1V3.__init__), (G3.S1Box, G3.S1Box.__init__),
                      (T2.Transport, T2.Transport.__init__), (G3.Transport3Box, G3.Transport3Box.__init__)]

        def wrap(init):
            def new(self, *a, **k):
                k.setdefault("carry", "KA")
                return init(self, *a, **k)
            return new
        for cls, init in self.saved:
            cls.__init__ = wrap(init)
        return self

    def __exit__(self, *exc):
        for cls, init in self.saved:
            cls.__init__ = init
        return False
