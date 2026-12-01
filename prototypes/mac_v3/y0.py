"""#319 V-3 Y0 (design/319 17.3): the checks of the tools before the production.

  y06   Y0-6: the free stream with an oblique translation, U = (1, 0.37), a circular drop (radius 0.2) and oblique
        bands n = (1, 1), (1, 2), density ratio 1000, no viscosity, N = 32, 64, dt = 0.25 h, to t = 1 (one crossing
        of the box in x). Pass: the deviation from U <= 1e-8, the phase mass <= 1e-10, the total momentum <= 1e-9
        (R2's values).
"""

from __future__ import annotations

import math
import time

import numpy as np

from prototypes.mac_v2.runs2 import _nsteps
from prototypes.mac_v2.s1 import S1TwoPhase
from prototypes.mac_v2.tp import TwoPhaseGrid
from prototypes.mac_v3.transport3 import Transport3

U = (1.0, 0.37)


def initial_fraction(n, shape, refine=8):
    """The heavy phase's fraction: a circle (radius 0.2 at (0.5, 0.5)) or the periodic band cos(2 pi n.x) > 0."""
    from basilisk_cupy import CartesianGrid
    from basilisk_cupy.backend import to_numpy
    from basilisk_cupy.interface.fractions import fraction

    grid = CartesianGrid((n, n))
    if shape == "drop":
        fun = lambda x, y: 0.2 - ((x - 0.5) ** 2 + (y - 0.5) ** 2) ** 0.5       # noqa: E731
    else:
        a, b = shape
        fun = lambda x, y: np.cos(2 * math.pi * (a * x + b * y))               # noqa: E731
    return np.asarray(to_numpy(fraction(grid, fun, refine=refine)), float)


def y06(n=32, shape="drop", t_end=1.0, tol=1e-10):
    h = 1.0 / n
    g = TwoPhaseGrid(n, "periodic", rho=(1.0, 1e-3), mu=(0.0, 0.0))
    f = initial_fraction(n, shape)
    u, v = g.zeros()
    u += U[0]
    v += U[1]
    I = S1TwoPhase(g, tol=tol, uref=1.0)
    I.T = Transport3(g)
    dt = 0.25 * h
    steps = _nsteps(t_end, dt)
    m0 = f.sum()
    mu0, mv0 = g.face_mass(f)
    P0 = np.array([(mu0 * u).sum(), (mv0 * v).sum()])
    dev = mass = mom = div = 0.0
    blew = None
    t0 = time.time()
    try:
        for s in range(steps):
            f, u, v = I.step(f, u, v, s * dt, dt)
            mu_, mv = g.face_mass(f)
            P = np.array([(mu_ * u).sum(), (mv * v).sum()])
            dev = max(dev, float(max(np.abs(u - U[0]).max(), np.abs(v - U[1]).max())))
            mass = max(mass, float(abs(f.sum() - m0) / m0))
            mom = max(mom, float(np.abs(P - P0).max() / np.abs(P0).max()))
            div = max(div, h * float(np.abs(g.div(u, v)).max()))
            if not np.isfinite(dev) or dev > 1.0:
                blew = "stopped at step %d" % (s + 1)
                break
    except RuntimeError as exc:
        blew = repr(exc)[:150]
    rec = {"n": n, "shape": shape if isinstance(shape, str) else list(shape), "steps": steps, "dev_max": dev,
           "mass_max": mass, "momentum_max": mom, "div_max": div, "blew": blew, "seconds": time.time() - t0,
           "margin_min": min((r["margin_min"] for r in I.T.records), default=None),
           "W_min": min((r.get("W_min", np.inf) for r in I.T.records), default=None),
           "f_min": float(f.min()), "f_max": float(f.max())}
    rec["pass"] = bool(not blew and dev <= 1e-8 and mass <= 1e-10 and mom <= 1e-9)
    return rec


def y07(n=32, kind="couette", position="centre"):
    """Y0-7 (PR #409): V-2's W3 group (viscosity ratio 55, density ratio 1) run with V-3's pieces (the PLIC
    transport, the node viscosity from the control-volume area fraction); compared with V-2's record (relative 1e-6)."""
    from prototypes.mac_v2 import runs2
    from prototypes.mac_v2.s1 import S1TwoPhase as _S1
    from prototypes.mac_v3.viscosity3 import TwoPhaseGridV3

    class S1V3(_S1):
        def __init__(self, g, **kw):
            super().__init__(g, **kw)
            self.T = Transport3(g)

    saved = runs2.TwoPhaseGrid, runs2.S1TwoPhase
    runs2.TwoPhaseGrid, runs2.S1TwoPhase = TwoPhaseGridV3, S1V3
    try:
        return runs2.w3(kind=kind, n=n, ratio=(1.0, 55.0), position=position, shear="area")
    finally:
        runs2.TwoPhaseGrid, runs2.S1TwoPhase = saved


def y07_compare(records, n=32, kind="couette", position="centre"):
    """The V-3 run against V-2's record W3|kind|(1.0, 55.0)|position|n|harmonic_line: the max relative difference of
    the errors (max, L2 at the three fractions)."""
    v3 = y07(n, kind, position)
    v2 = records["W3|%s|(1.0, 55.0)|%s|%d|harmonic_line" % (kind, position, n)]
    rel = max(abs(a[q] - b[q]) / abs(b[q]) for a, b in zip(v3["errors"], v2["errors"]) for q in ("max", "L2"))
    return {"n": n, "kind": kind, "position": position, "v3_errors": v3["errors"], "v2_errors": v2["errors"],
            "max_relative_difference": rel, "pass": bool(rel <= 1e-6), "steps": v3["steps"], "blew": v3["blew"]}
