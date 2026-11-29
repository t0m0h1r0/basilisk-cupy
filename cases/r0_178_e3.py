"""#178 E-3 (design/178_hydrostatic_heights.md, sections 5.2 and 9.4): the fixed form A-1 + B-1 (cases.r0_178_e2.
fixed_form) must not break the existing results (condition 3). The face density is smooth (F, 2026-11-29).

  E3-0  the first single check (A-1 + B-1 together with surface tension is unverified): the audit's static flat
        interface (audit/d238: x periodic, slip walls, y_i = 1/2 + 0.3 h, sigma = 1, reduced gravity 10, density
        ratio 1000, N = 32, one sliver f = 1e-20 one cell above the interface), the library's TwoPhase as conserving
        and as the r0 configuration (D1 + D2 limited). Prediction (fixed before the run): with A-1 + B-1, max |u| <=
        1e-8 over every step to t = 1; without the sliver, the run is bit-identical to the library's.

    python -m cases.r0_178_e3 E3-0      # docs/figures/r0_178_e3_0.json
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np


def flat_static(fixed, sliver, conf="conserving", n=32, t_end=1.0, gravity=True, tension=True):
    import warnings

    warnings.filterwarnings("ignore")
    from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
    from basilisk_cupy.backend import to_numpy
    from basilisk_cupy.boundary import Neumann, Periodic
    from basilisk_cupy.interface.two_phase import TwoPhase
    from basilisk_cupy.time.basilisk_centered import CenteredNS
    from cases.r0_178_e2 import fixed_form

    h = 1.0 / n
    t0 = time.time()
    with fixed_form(a1=fixed, b1=fixed):
        grid = CartesianGrid((n, n))
        ns = CenteredNS(grid, periodic=(0,), uf_normal={"bottom": 0.0, "top": 0.0}, tolerance=1e-12)
        bc = BoundaryConditions()
        for side in (0, 1):
            bc.set((0, side), Periodic())
            bc.set((1, side), Neumann(0.0))
        yi = 0.5 + 0.3 * h
        f0 = np.tile(np.clip((yi - np.arange(n) * h) / h, 0.0, 1.0), (n, 1))
        if sliver:
            f0[n // 2, int(yi / h) + 1] = 1e-20
        kw = dict(conserving_consistent=True, conserving_slope_limit=3.0) if conf == "r0" else {}
        tp = TwoPhase(ns, CellField.from_interior(grid, f0.copy(), bc), rho1=1.0, rho2=1e-3, conserving=True, **kw)
        if tension:
            tp.add_surface_tension(1.0)
        if gravity:
            tp.add_reduced_gravity(G=(0.0, -10.0), Z=(0.0, 0.0))
        ns.DT = 0.5 * h
        ns.start(events=[t_end])
        series = []
        while ns.clock.t < t_end - 1e-12:
            ns.step()
            series.append(float(max(np.abs(to_numpy(c.interior)).max() for c in ns.u.components)))
    u = np.stack([to_numpy(c.interior) for c in ns.u.components])
    return {"fixed": fixed, "sliver": sliver, "conf": conf, "n": n, "gravity": gravity, "tension": tension,
            "steps": len(series), "umax": max(series), "u_step1": series[0], "u_end": series[-1],
            "series": series, "u": u.tolist(), "f_end": to_numpy(tp.f.interior).tolist(), "seconds": time.time() - t0}


def e30():
    out = []
    for conf in ("conserving", "r0"):
        for sliver in (True, False):
            for fixed in (False, True):
                r = flat_static(fixed, sliver, conf)
                out.append(r)
                print(conf, "sliver" if sliver else "clean", "A-1+B-1" if fixed else "library",
                      "max|u| %.2e (step 1 %.2e, end %.2e, %d steps)" % (r["umax"], r["u_step1"], r["u_end"],
                                                                       r["steps"]), flush=True)
    for conf in ("conserving", "r0"):
        a, b = [r for r in out if r["conf"] == conf and not r["sliver"]]
        same = np.array_equal(np.array(a["u"]), np.array(b["u"])) and np.array_equal(np.array(a["f_end"]),
                                                                                       np.array(b["f_end"]))
        print(conf, "no sliver: A-1+B-1 bit-identical to the library:", same, flush=True)
    return out


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "E3-0"
    if which == "E3-0":
        out = e30()
        with open(os.path.join("docs", "figures", "r0_178_e3_0.json"), "w") as fh:
            json.dump(out, fh, default=float)


if __name__ == "__main__":
    main()
