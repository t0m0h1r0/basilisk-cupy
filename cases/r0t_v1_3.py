"""#240 V1-3 (design/240 section 4 and 15.6; predictions fixed there): S1's steady fixed point in the lid-driven box
(V0-2's set-up: cases.r0t_v0_2.cavity), N = 32, 64, nu = 0.1, 4, CFL 0.5, 0.25, 0.125, 1/64 (dt = CFL h fixed),
each to the steady state (max|u(T) - u(T - 2 dt)| / (2 dt) <= 1e-7), a smaller CFL started from the next larger
one's steady field. Recorded: the 1-step and the 2-step differences at the end (15.6), the field, R_p, the
recorder's separate solves. Readings (cases.r0t_v0_2_read with this JSON, plus the interior max at the physical
distances 0.125 and 0.25 from the walls): size, (i), (ii), (iii); against the current scheme (V0-2,
docs/figures/r0t_v0_2.json): not above it, and (iii) of the mean >= 3.

    python -m cases.r0t_v1_3        # docs/figures/r0t_v1_3.json
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # before numpy (the workers too)
    os.environ.setdefault(_v, "1")

import json
import math
import os
import sys
import time

import numpy as np

CFLS = (0.5, 0.25, 0.125, 1.0 / 64)


def build(nu, n, backend="numpy"):
    import warnings

    warnings.filterwarnings("ignore")
    from basilisk_cupy import CartesianGrid
    from basilisk_cupy.boundary import Dirichlet
    from basilisk_cupy.time.basilisk_centered import CenteredNS

    grid = CartesianGrid((n, n), ghosts=2, backend=backend)
    return CenteredNS(grid, uf_normal={w: 0.0 for w in ("left", "right", "bottom", "top")},
                      tangential={"left": Dirichlet(0.0), "right": Dirichlet(0.0), "bottom": Dirichlet(0.0),
                                  "top": Dirichlet(lambda X, Y: 16.0 * X ** 2 * (1.0 - X) ** 2)}, tolerance=1e-10,
                      mu=nu, coupled_iterations=3000, coupled_tolerance=1e-10, coupled_criterion="residual",
                      coupled_anderson=5, coupled_on_failure="ignore")


def steady(nu, n, cfl, start=None, max_steps=200000, backend="numpy"):
    from cases.r0t_s1 import S1
    from cases.r0t_v0_record import recorded, usable

    h = 1.0 / n
    t0 = time.time()
    with recorded(every_step=False) as rec:
        ns = build(nu, n, backend)
        if start is not None:
            ns.u[0].interior, ns.u[1].interior = ns.grid.xp.asarray(start[0]), ns.grid.xp.asarray(start[1])
        s = S1(ns, pc1=True, inner_rtol=1e-3, rec=rec)
        s.start()
        hist, rate, outer = [], math.inf, []
        while ns.clock.i < max_steps:
            info = s.step(cfl * h)
            outer.append([x["iterations"] for x in info])
            from basilisk_cupy.backend import to_numpy

            hist.append(np.stack([to_numpy(c.interior).copy() for c in ns.u.components]))
            if len(hist) > 3:
                hist.pop(0)
            if len(hist) == 3:
                rate = float(np.abs(hist[-1] - hist[0]).max() / (2.0 * cfl * h))
                if rate <= 1e-7 and ns.clock.i > 20:
                    break
        face, cell = ns.divergence_residuals()
    u = hist[-1]
    return {"case": "cavity", "mode": "s1", "nu": nu, "n": n, "cfl": cfl, "dt": cfl * h, "steps": ns.clock.i,
            "steady_rate": rate, "steady": rate <= 1e-7, "one_step": float(np.abs(hist[-1] - hist[-2]).max()),
            "two_step": float(np.abs(hist[-1] - hist[0]).max()), "R_p": cell, "face_divergence": face,
            "outer_iterations_max": max(max(x) for x in outer), "outer_iterations_mean": float(np.mean(outer)),
            "pc1_inner_mean": float(np.mean(rec["pc1_inner"])) if rec["pc1_inner"] else None,
            "solves": rec["solves"], "usable": usable(rec), "seconds": time.time() - t0, "u": u.tolist()}


def chain(a):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    nu, n = a
    out, start = [], None
    for cfl in CFLS:
        try:
            r = steady(nu, n, cfl, start, backend=os.environ.get("BACKEND", "numpy"))
        except Exception as exc:  # noqa: BLE001
            out.append({"nu": nu, "n": n, "cfl": cfl, "error": repr(exc)[:300]})
            break
        out.append(r)
        start = r["u"]
        print(nu, n, cfl, "steps %d steady %s rate %.1e 1-step %.1e usable %s %.0fs" % (
            r["steps"], r["steady"], r["steady_rate"], r["one_step"], r["usable"], r["seconds"]), flush=True)
    return out


def main():
    import multiprocessing as mp

    res = []
    path = os.path.join("docs", "figures", "r0t_v1_3_%s%s.json" % (os.environ.get("GRIDS", "64,32").replace(",", "_"),
                                                                  "_gpu" if os.environ.get("BACKEND") == "cupy" else ""))
    with mp.get_context("spawn").Pool(4) as pool:
        grids = tuple(int(x) for x in os.environ.get("GRIDS", "64,32").split(","))
        for r in pool.imap_unordered(chain, [(nu, n) for n in grids for nu in (4.0, 0.1)]):
            res += r
            with open(path, "w") as fh:
                json.dump(res, fh, default=float)


if __name__ == "__main__":
    main()
