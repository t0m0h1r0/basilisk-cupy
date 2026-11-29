"""#240 V1-0 (design/240 section 4 and 15.6; the prediction fixed there): the advection stability of S1. Single phase,
inviscid, periodic, N = 64, the uniform oblique velocity (1, 1) plus a random perturbation of every wavenumber
(uniform in [-1e-6, 1e-6] per cell and component, seed 0), CFL (per direction) 0.5, 0.45, 0.4, 1000 steps.
Recorded: the largest ratio max|u - U| / max|u0 - U| over the run, the ratio at the end, and the one-step factor
(A_end / A_0)^(1/steps) of the diagonal Fourier modes (k, k) of both components (the largest over k).
Prediction: CFL 0.45 and 0.4 do not grow (the largest ratio <= 1.1). CFL 0.5: not predicted (above / at the stability
limit; recorded). The reading holds for this set-up only: unlimited gradients, no VOF sweeps.

    python -m cases.r0t_v1_0        # docs/figures/r0t_v1_0.json
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # before numpy (the workers too)
    os.environ.setdefault(_v, "1")

import json
import os
import time

import numpy as np


def run(cfl, n=64, steps=1000, amp=1e-6, seed=0):
    import warnings

    warnings.filterwarnings("ignore")
    from basilisk_cupy import CartesianGrid
    from basilisk_cupy.time.basilisk_centered import CenteredNS
    from cases.r0t_s1 import S1
    from cases.r0t_v0_record import recorded, usable

    h = 1.0 / n
    t0 = time.time()
    with recorded(every_step=False) as rec:
        g = CartesianGrid((n, n), ghosts=2)
        ns = CenteredNS(g, periodic=(0, 1), tolerance=1e-10, coupled_iterations=3000, coupled_tolerance=1e-10,
                        coupled_criterion="residual", coupled_anderson=5, coupled_on_failure="ignore")
        rng = np.random.default_rng(seed)
        p0 = [amp * rng.uniform(-1.0, 1.0, (n, n)) for _ in range(2)]
        ns.u[0].interior, ns.u[1].interior = 1.0 + p0[0], 1.0 + p0[1]
        s = S1(ns, pc1=False, rec=rec)
        s.start()
        q0 = [np.asarray(c.interior) - 1.0 for c in ns.u.components]   # after the start (no projection at start)
        m0 = max(float(np.abs(q).max()) for q in q0)
        F0 = [np.fft.fft2(q) for q in q0]
        ratios, its = [], []
        for _ in range(steps):
            info = s.step(cfl * h)
            its.append([i["iterations"] for i in info])
            ratios.append(max(float(np.abs(np.asarray(c.interior) - 1.0).max()) for c in ns.u.components) / m0)
            if not np.isfinite(ratios[-1]) or ratios[-1] > 1e6:
                break
        q = [np.asarray(c.interior) - 1.0 for c in ns.u.components]
        F = [np.fft.fft2(x) for x in q]
        fac = []
        for k in range(1, n // 2 + 1):
            for c in range(2):
                a0, a1 = abs(F0[c][k, k]), abs(F[c][k, k])
                if a0 > 0:
                    fac.append((k, c, (a1 / a0) ** (1.0 / len(ratios))))
    worst = max(fac, key=lambda x: x[2]) if fac else None
    return {"cfl": cfl, "n": n, "steps": len(ratios), "max_ratio": max(ratios), "end_ratio": ratios[-1],
            "diag_factor_max": worst, "diag_factors": fac, "ratios": ratios[:: 10], "iterations_max": max(max(x) for x in its),
            "usable": usable(rec), "solves": rec["solves"], "seconds": time.time() - t0}


def _job(cfl):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    return run(cfl)


def main():
    import multiprocessing as mp

    with mp.get_context("spawn").Pool(3) as pool:
        res = pool.map(_job, (0.5, 0.45, 0.4))
    with open(os.path.join("docs", "figures", "r0t_v1_0.json"), "w") as fh:
        json.dump(res, fh, default=float)
    for r in res:
        print("CFL", r["cfl"], "steps", r["steps"], "max ratio %.3g end %.3g" % (r["max_ratio"], r["end_ratio"]),
              "diag factor max", r["diag_factor_max"], "its max", r["iterations_max"], "usable", r["usable"],
              "%.0fs" % r["seconds"], flush=True)


if __name__ == "__main__":
    main()
