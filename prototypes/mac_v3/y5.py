"""#319 V-3 Y5 (design/319 17.4, 17.7): the oblique two-layer shear (cases/r0_shear.Shear: the exact solution,
n = (1, 1), (1, 2), density ratio 1000, viscosity ratio 55) on the V-3 prototype (V-2's grid periodic in x and y,
the PLIC transport, the node viscosity from the control-volume area fraction), and the residual R of 17.7:

    R(t) = M_h d/dt u_ex - F_h(u_ex(t)),   F_h(u) = M_h A_c(u) + K(u)   (the pressure of this flow is constant)

u_ex: the exact face averages of the normal velocity (Shear.face_fluxes), d/dt from the solution's formula (each
mode's amplitude times -lambda; not a difference). R enters each S1 stage as the force +R (V F = R): ``where`` all /
outside the physical-width band / inside it (E_band-source / E_interior-source, 13.4).
"""

from __future__ import annotations

import math
import time

import numpy as np

from cases.r0_shear import MODES, MU, RHO, Shear
from prototypes.mac_v2.runs2 import _nsteps
from prototypes.mac_v2.s1 import S1TwoPhase
from prototypes.mac_v2.transport import advect_rate
from prototypes.mac_v3.transport3 import Transport3
from prototypes.mac_v3.viscosity3 import TwoPhaseGridV3

FRACTIONS = (0.25, 0.5, 1.0)


def exact(ex, n, t, rate=False):
    """The exact face averages (periodic shapes (n, n)); rate=True: their time derivative."""
    modes = {k: (-ex.lam[k - 1] * a if rate else a) for k, a in MODES.items()}
    u, v = ex.face_fluxes(n, t, modes=modes)
    if rate:                                                  # the constant parts (U, the mean) have no rate
        u0, v0 = ex.face_fluxes(n, t, modes={})
        u, v = u - (u0 if not rate else u0), v - v0
    return u[:-1, :].copy(), v[:, :-1].copy()


def residual(g, ex, f, t):
    """R(t) = m_F du_ex/dt - (m_F A_c(u_ex) + K(u_ex)) on the faces (force x V)."""
    u, v = exact(ex, g.n, t)
    du, dv = exact(ex, g.n, t, rate=True)
    mu_, mv = g.face_mass(f)
    au, av = advect_rate(g, f, u, v)
    mc, mn = g.viscosities(f)
    ku, kv = g.visc(u, v, mc, mn)
    return mu_ * du - (mu_ * au + ku), mv * dv - (mv * av + kv)


def band_masks(ex, n, d0):
    """The faces within the physical-width band |sd| <= d0 of the interfaces (z - alpha in {0, L_H} mod 1)."""
    a, b = ex.n
    r = math.sqrt(ex.k2)
    h = 1.0 / n
    xf, xc = np.arange(n) * h, (np.arange(n) + 0.5) * h

    def near(X, Y):
        s = np.mod(a * X + b * Y - ex.alpha, 1.0)
        d = np.minimum.reduce([np.abs(s), np.abs(1 - s), np.abs(s - ex.LH)]) / r
        return d <= d0 + 1e-12
    Xu, Yu = np.meshgrid(xf, xc, indexing="ij")
    Xv, Yv = np.meshgrid(xc, xf, indexing="ij")
    return near(Xu, Yu), near(Xv, Yv)


def run(nvec=(1, 2), n=32, dtn=0.125, add=None, n_coarse=32, tol=1e-10, fractions=FRACTIONS):
    """One Y5 run without translation (U = 0); add: None, "all", "outside" (E_band-source), "inside"
    (E_interior-source). Returns the record and the face fields at the three fractions of T = 1 / lambda_1."""
    ex = Shear(n=nvec, U=(0.0, 0.0))
    g = TwoPhaseGridV3(n, "periodic", rho=RHO, mu=MU, shear="area")
    f = np.asarray(ex.fraction_cells(n, 0.0), float)
    u, v = exact(ex, n, 0.0)
    T = ex.period()
    dt = dtn / n
    masks = None
    if add in ("outside", "inside"):
        bu, bv = band_masks(ex, n, 2.5 / n_coarse)
        masks = (~bu, ~bv) if add == "outside" else (bu, bv)

    def force(t):
        Ru, Rv = residual(g, ex, f, t)                         # the interface does not move (U = 0)
        if masks is not None:
            Ru, Rv = Ru * masks[0], Rv * masks[1]
        return Ru / g.V, Rv / g.V
    I = S1TwoPhase(g, force=force if add else None, tol=tol, uref=1.0)
    I.T = Transport3(g)
    fields, rows, blew = {}, [], None
    steps = 0
    status = "DONE"
    t0 = time.time()
    try:
        for fr in fractions:
            target = _nsteps(fr * T, dt)
            while steps < target:
                f, u, v = I.step(f, u, v, steps * dt, dt)
                steps += 1
                if not (np.isfinite(u).all() and np.isfinite(v).all()):
                    status, blew = "NONFINITE", "non-finite at step %d" % steps
                    raise FloatingPointError(blew)
            ue, ve = exact(ex, n, steps * dt)
            fields["t%g" % fr] = (u.copy(), v.copy())
            rows.append({"fraction": fr, "t": steps * dt, "err_u_max": float(np.abs(u - ue).max()),
                         "err_v_max": float(np.abs(v - ve).max())})
    except FloatingPointError:
        pass
    except RuntimeError as exc:
        status, blew = "UNCONVERGED", repr(exc)[:150]
    rec = {"n_vec": list(nvec), "n": n, "dtn": dtn, "dt": dt, "add": add, "T": T, "steps": steps, "status": status,
           "blew": blew, "rows": rows, "seconds": time.time() - t0,
           "margin_min": min((r["margin_min"] for r in I.T.records), default=None),
           "W_min": min((r.get("W_min", np.inf) for r in I.T.records), default=None)}
    return rec, fields
