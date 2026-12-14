"""#514 11.4 (order 61, C OK; F 2026-12-03 (a-1)): the MERGED form MA of the transport's carried value -- the prototype's
one-step transport kept, with (1) a weight w per dual face = the share of the step during which the face is interior
(from the sets of m_w volume fractions inside the step) and (2) the carried value centred: a half sweep with the C = 0
carried value c_0 = q_G + w (2a + b)/6 (the conservative form) makes q~, then the sweep carries c = q~_G + w (2a~ + b~)/6.
The mass fluxes are unchanged. Path (i) only (prototypes.mac_v2.transport.Transport's periodic sweeps, through its
``_carried`` hook); the predictor's rate (advect3) and path (ii) (grid3) are NOT changed (C's point 1 on #514).

C's three points (#514, before the implementation):
  1 the callers of uniform_cells / cv_masks: grid3 (path (ii) transport, rate3), advect3 (path (i) predictor's rate),
    mac_v2.transport (path (i) sweeps). MA changes only the last, through ``_carried`` (the other calls unchanged).
  2 the f^{n+1} given to the coupling: (b) -- the volume fraction is carried m_w times ONLY to make the weights; the
    transport's own f^{n+1} (one call, as now) is what the step returns and the coupling uses. So m^2 = face_mass(f1)
    of P1c is unchanged.
  3 the C dependence: MA uses the C = 0 form (as the model L60._sweep_ma). The reduction to the current form is a
    separate switch: centre=False, cform="KA", m_w=1 (the start sets) gives ka.carry exactly (tested bit for bit).
TransportMA(g, m_w, centre, cform): Transport3 with the merged carried value; ``merged_transport(...)`` builds S1V3's
transport as TransportMA inside the context.
"""

from __future__ import annotations

import numpy as np

from prototypes.mac_v3.ka import _idx, _take, cv_masks, uniform_cells
from prototypes.mac_v3.transport3 import Transport3


def _inner(interior, K, per, kind):
    iLL, iL, iR, iRR = _idx(kind, per, K)
    m = [_take(interior, i)[0] & _take(interior, i)[1] for i in (iLL, iL, iR, iRR)]
    return m


def _parts(q, M, per, kind):
    K = q.shape[0]
    iLL, iL, iR, iRR = _idx(kind, per, K)
    qLL, vLL = _take(q, iLL)
    qL, vL = _take(q, iL)
    qR, vR = _take(q, iR)
    qRR, vRR = _take(q, iRR)
    pos = M > 0
    qG = np.where(pos, np.where(vL, qL, 0.0), np.where(vR, qR, 0.0))
    qD = np.where(pos, qR, qL)
    qU = np.where(pos, qLL, qRR)
    return qG, qD - qG, qG - qU, pos


def weights(masks, M, per, kind):
    """w per dual face = the mean over the sets of 'the face is interior' (U, G, D all interior), as ka.carry's inner."""
    K = masks[0].shape[0]
    pos = M > 0
    acc = np.zeros(M.shape)
    for interior in masks:
        mLL, mL, mR, mRR = _inner(interior, K, per, kind)
        acc += np.where(pos, mLL & mL & mR, mL & mR & mRR)
    return acc / len(masks)


def _delta(a, b, Phi, h, cform):
    if cform == "C0":
        return (2.0 * a + b) / 6.0
    C = np.abs(Phi) / (h * h)
    return (1.0 - C) / 6.0 * ((2.0 - C) * a + (1.0 + C) * b)


def _div(F, kind):
    """The flux difference of each control volume along axis 0 (periodic): centre: F[k] - F[k-1]; face: F[k+1] - F[k]."""
    return F - np.roll(F, 1, 0) if kind == "centre" else np.roll(F, -1, 0) - F


def carry_ma(q, masks, M, Phi, h, per, kind, m, Kd, q0, centre=True, cform="C0"):
    if not per:
        raise ValueError("the merged form is built for periodic sweeps only")
    w = weights(masks, M, per, kind)
    qG, a, b, _ = _parts(q, M, per, kind)
    if not centre:
        return qG + w * _delta(a, b, Phi, h, cform)
    c0 = qG + w * (2.0 * a + b) / 6.0                            # the C = 0 carried value of the half sweep
    qt = (m * q - 0.5 * _div(M * c0, kind) + 0.5 * Kd * q0) / (m - 0.5 * _div(M, kind) + 0.5 * Kd)
    tG, ta, tb, _ = _parts(qt, M, per, kind)
    return tG + w * _delta(ta, tb, Phi, h, cform)


class TransportMA(Transport3):
    """Transport3 (path (i), K-A sets) with the merged carried value. m_w: the volume fractions inside the step
    (t_n + j dt / m_w, j = 0..m_w-1) whose sets make the weights; centre / cform: as carry_ma."""

    def __init__(self, g, m_w=16, centre=True, cform="C0", carry="KA"):
        super().__init__(g, carry="KA")
        self.m_w, self.centre, self.cform = int(m_w), bool(centre), cform
        self._ma = None

    def _sets(self, f, cu, cv, dt):
        g = self.g
        fs, fj = [], f
        sub = Transport3(g, carry="donor")                        # the volume fraction only (the momentum unused)
        z = np.zeros_like(cu), np.zeros_like(cv)
        for j in range(self.m_w):
            fs.append(fj)
            if j + 1 < self.m_w:
                fj, _, _ = sub.step(fj, z[0], z[1], cu, cv, dt / self.m_w)
        return [cv_masks(uniform_cells(x, g.rho1, g.rho2, True, not g.walls), True, not g.walls) for x in fs]

    def step(self, f, u, v, cu, cv, dt):
        sets = self._sets(f, cu, cv, dt)
        self._ma = ([s[0] for s in sets], [s[1] for s in sets])
        return super().step(f, u, v, cu, cv, dt)

    def _carried(self, q, which, transposed, M, P, h, per, kind, m, Kd, q0):
        masks = [x.T if transposed else x for x in self._ma[which]]
        st = self._ka[2]
        st["faces"] = st.get("faces", 0) + int(M.size)
        return carry_ma(q, masks, M, P, h, per, kind, m, Kd, q0, self.centre, self.cform)


class merged_transport:
    """Inside: every S1V3 built gets TransportMA(g, m_w, centre, cform) as its transport (path (i))."""

    def __init__(self, m_w=16, centre=True, cform="C0"):
        self.kw = dict(m_w=m_w, centre=centre, cform=cform)

    def __enter__(self):
        from prototypes.mac_v3 import s1v3 as S3
        self.saved = (S3.S1V3, S3.S1V3.__init__)
        kw = self.kw

        def new(obj, *a, **k):
            self.saved[1](obj, *a, **k)
            obj.T = TransportMA(obj.g, **kw)
        S3.S1V3.__init__ = new
        return self

    def __exit__(self, *exc):
        self.saved[0].__init__ = self.saved[1]
        return False
