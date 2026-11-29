"""#178 (design/178_hydrostatic_heights.md, section 5.2): E-B1 (where slivers appear) and E-B2 (do they reach the
force), recorded inside unchanged runs. Every step, before TwoPhase's force: the slivers (0 < f <= 1e-10 or
1 - 1e-10 <= f < 1), how many of them carry a potential, and, for each potential (reduced gravity, surface tension),
the face force a_f = alpha_f phi_f (f_r - f_l) / h made with phi from f and with phi from the decision copy
c~ = 0 (f <= eps), 1 (f >= 1 - eps), f otherwise (eps = 1e-10; candidate B-1); recorded: max|a - a~| / max|a|.
The runs use the library's R0 options (conserving_consistent, slope limit 3, project_start). The library is unchanged.

    python -m cases.r0_178 EB      # docs/figures/r0_178_eb.json
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import sys
import time

import numpy as np

EPS = 1e-10


def _face_force(tp, phi, alpha, f):
    from basilisk_cupy.interface.heights import NODATA, pad_bc

    xp = tp.f.grid.xp
    fc = xp.minimum(xp.maximum(f, 0.0), 1.0)
    fp = pad_bc(fc, tp.f.bc, 1)
    php = pad_bc(phi, tp.f.bc, 1)
    n = phi.shape
    h = float(tp.f.grid.h[0])
    out = []
    for ax in range(2):
        lo = [slice(1, 1 + n[0]), slice(1, 1 + n[1])]
        lo[ax] = slice(0, n[ax] + 1)
        hi = list(lo)
        hi[ax] = slice(1, n[ax] + 2)
        fl, fr = fp[tuple(lo)], fp[tuple(hi)]
        pl, pr = php[tuple(lo)], php[tuple(hi)]
        okl, okr = pl < NODATA, pr < NODATA
        phif = xp.where(okl & okr, (pr + pl) / 2.0, xp.where(okr, pr, xp.where(okl, pl, 0.0)))
        out.append(xp.where(fr != fl, alpha[ax] * phif * (fr - fl) / h, 0.0))
    return out


def recorder(ns, tp, rec):
    from basilisk_cupy.backend import to_numpy
    from basilisk_cupy.interface.heights import NODATA

    xp = tp.f.grid.xp

    def hook(s):
        f = tp.f.interior
        fn = to_numpy(f)
        sliver = ((fn > 0) & (fn <= EPS)) | ((fn >= 1 - EPS) & (fn < 1))
        row = {"t": float(s.clock.t), "slivers": int(sliver.sum())}
        ct = xp.where(f <= EPS, 0.0, xp.where(f >= 1 - EPS, 1.0, f))
        with_phi = np.zeros_like(sliver)
        for k, pot in enumerate(tp.potentials):
            phi = pot(tp)
            saved = tp.f.interior.copy()
            tp.f.interior = ct
            try:
                phit = pot(tp)
            finally:
                tp.f.interior = saved
            pn = to_numpy(phi)
            with_phi |= sliver & (pn < NODATA / 2)
            a = _face_force(tp, phi, s.alpha, f)
            at = _face_force(tp, phit, s.alpha, f)
            amax = max(float(xp.abs(c).max()) for c in a)
            d = max(float(xp.abs(c - ct_).max()) for c, ct_ in zip(a, at))
            row["pot%d" % k] = d / amax if amax > 0 else 0.0
        row["slivers_with_phi"] = int(with_phi.sum())
        rec.append(row)

    ns.on("acceleration", hook)          # before TwoPhase's force (hooks registered later run first)


@contextlib.contextmanager
def recording(rec):
    from basilisk_cupy.interface import two_phase

    init = two_phase.TwoPhase.__init__

    def patched(self, ns, f, **k):
        k.pop("conserving_stale_ghosts", None)
        if k.get("conserving"):
            k.update(conserving_consistent=True, conserving_slope_limit=3.0)
        init(self, ns, f, **k)
        ns.project_start = True
        ns._r178 = (self, rec)

    orig_start = None
    from basilisk_cupy.time import basilisk_centered as bcm

    orig_start = bcm.CenteredNS.start

    def start(self, *a, **k):                        # potentials are added after __init__: hook at start
        if hasattr(self, "_r178"):
            recorder(self, *self._r178)
        return orig_start(self, *a, **k)

    two_phase.TwoPhase.__init__ = patched
    bcm.CenteredNS.start = start
    try:
        yield
    finally:
        two_phase.TwoPhase.__init__ = init
        bcm.CenteredNS.start = orig_start


def moving_drop(n, U=(1.0, 0.37), t_end=1.0, R=0.2):
    """A drop (R = 0.2) carried by a uniform flow through the periodic unit square, sigma = 1, rho 1 / 1e-3,
    mu 1e-2 / (1e-2 / 55), the numerical curvature."""
    from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
    from basilisk_cupy.backend import to_numpy
    from basilisk_cupy.interface.fractions import fraction
    from basilisk_cupy.interface.two_phase import TwoPhase
    from basilisk_cupy.time.basilisk_centered import CenteredNS

    grid = CartesianGrid((n, n))
    ns = CenteredNS(grid, periodic=(0, 1), tolerance=1e-10, mu=1e-2)
    f0 = to_numpy(fraction(grid, lambda x, y: R * R - (x - 0.5) ** 2 - (y - 0.5) ** 2, refine=8))
    tp = TwoPhase(ns, CellField.from_interior(grid, f0, BoundaryConditions.periodic(2)), rho1=1.0, rho2=1e-3,
                  mu1=1e-2, mu2=1e-2 / 55.0, conserving=True)
    tp.add_surface_tension(1.0)
    for k in range(2):
        ns.u[k].interior = U[k] + 0.0 * ns.u[k].interior
    ns.start(events=[t_end])
    while ns.clock.t < t_end - 1e-12:
        ns.step()


def eb_one(a):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import warnings

    warnings.filterwarnings("ignore")
    name, kw = a
    rec = []
    t0 = time.time()
    with recording(rec):
        if name == "wall":
            from cases.r0p2_pressure_momentum import hydrostatic

            hydrostatic("smooth", kw["theta"], "reduced", kw["n"], t_end=kw.get("t_end", 1.0), offset=kw["off"],
                        samples=(0.25, 0.5, 1.0))
        elif name == "static_drop":
            from cases.r0_parts import static_drop

            static_drop(n=kw["n"], curvature="numerical")
        elif name == "capwave":
            from cases.r0_combined_tension import capillary_wave

            capillary_wave("base", n=kw["n"], t_end=1.2)
        elif name == "moving_drop":
            moving_drop(kw["n"])
        elif name == "shear":
            from cases.r0_shear import run

            run(n=(1, 2), boost=True, N=kw["n"])
    steps = len(rec)
    out = {"name": name, "args": kw, "steps": steps, "seconds": time.time() - t0,
           "steps_with_slivers": sum(1 for r in rec if r["slivers"]),
           "max_slivers": max((r["slivers"] for r in rec), default=0),
           "max_slivers_with_phi": max((r["slivers_with_phi"] for r in rec), default=0)}
    for key in ("pot0", "pot1"):
        vals = [r[key] for r in rec if key in r]
        if vals:
            out[key + "_max"] = max(vals)
            out[key + "_max_with_slivers"] = max((r[key] for r in rec if key in r and r["slivers"]), default=0.0)
            out[key + "_max_without_slivers"] = max((r[key] for r in rec if key in r and not r["slivers"]),
                                                    default=0.0)
    out["trace"] = rec[:: max(1, len(rec) // 60)]
    return out


def eb_jobs():
    return [("wall", dict(theta=37.5, off=0.0, n=64)), ("wall", dict(theta=30.0, off=0.40, n=64)),
            ("static_drop", dict(n=32)), ("capwave", dict(n=32)), ("moving_drop", dict(n=32)),
            ("shear", dict(n=32))]


def main():
    import multiprocessing as mp

    which = sys.argv[1] if len(sys.argv) > 1 else "EB"
    if which != "EB":
        raise SystemExit("EB")
    with mp.get_context("spawn").Pool(6) as pool:
        res = pool.map(eb_one, eb_jobs())
    with open(os.path.join("docs", "figures", "r0_178_eb.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    for r in res:
        print({k: v for k, v in r.items() if k != "trace"})


if __name__ == "__main__":
    main()
