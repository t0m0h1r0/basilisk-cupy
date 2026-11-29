"""#240 V0-3b (design/240 section 10.2, 4th edition; predictions fixed there): V0-3 (single-phase Taylor-Green +
(1, 0.37), N = 64, events 0.1, 0.1 + gap, 0.25) with the time step bounded by DT = 3.5e-3 at every time (below the
CFL limit), the current scheme and the coupled backward Euler (plain iteration, momentum residual 1e-10),
nu = 0 and 0.05, no event and gaps 1e-3, 1e-5, 1e-7; and the coupled nu = 0.05, gap 1e-7 with the coupled tolerance
1e-8 and 1e-12 (candidate (4)). Every run recorded with cases.r0t_v0_record.

    python -m cases.r0t_v0_3b        # docs/figures/r0t_v0_3b.json
"""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

DT = 3.5e-3


def run(mode, nu, gap=None, n=64, coupled_tol=1e-10):
    import warnings

    warnings.filterwarnings("ignore")
    from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
    from basilisk_cupy.backend import to_numpy
    from basilisk_cupy.interface.two_phase import TwoPhase
    from basilisk_cupy.time.basilisk_centered import CenteredNS
    from cases.r0t_v0 import coupled_kw
    from cases.r0t_v0_record import recorded, usable

    U = (1.0, 0.37)
    kw = coupled_kw(mode)
    if kw:
        kw["coupled_tolerance"] = coupled_tol
    with recorded() as rec:
        grid = CartesianGrid((n, n))
        ns = CenteredNS(grid, periodic=(0, 1), tolerance=1e-10, mu=nu if nu > 0 else None, **kw)
        x = (np.arange(n) + 0.5) / n
        X, Y = np.meshgrid(x, x, indexing="ij")
        TwoPhase(ns, CellField.from_interior(grid, np.zeros((n, n)), BoundaryConditions.periodic(2)), rho1=1.0,
                 rho2=1.0, mu1=nu, mu2=nu, conserving=True)
        ns.DT = DT
        s2 = (math.sin(math.pi / n) / (math.pi / n)) ** 2

        def exact(t):
            d = math.exp(-8 * math.pi ** 2 * nu * t) * s2
            return (U[0] + d * np.sin(2 * np.pi * (X - U[0] * t)) * np.cos(2 * np.pi * (Y - U[1] * t)),
                    U[1] - d * np.cos(2 * np.pi * (X - U[0] * t)) * np.sin(2 * np.pi * (Y - U[1] * t)))

        ns.u[0].interior, ns.u[1].interior = exact(0.0)
        ns.start(events=[0.1, 0.25] if gap is None else [0.1, 0.1 + gap, 0.25])
        errs = []
        while ns.clock.t < 0.25 - 1e-12:
            ns.step()
            ue, ve = exact(ns.clock.t)
            errs.append((float(ns.clock.t), float(np.hypot(to_numpy(ns.u[0].interior) - ue,
                                                           to_numpy(ns.u[1].interior) - ve).max())))
    e = np.array([v for _, v in errs])
    alt = [abs(e[k] - 0.5 * (e[k - 1] + e[k + 1])) / e[k] for k in range(1, len(e) - 1) if e[k] > 0]
    late = [a for (t, _), a in zip(errs[1:-1], alt) if t > 0.1]
    dts = [s["dt"] for s in rec["steps"]]
    return {"mode": mode, "nu": nu, "gap": gap, "n": n, "coupled_tol": coupled_tol if kw else None,
            "err_max": float(e.max()), "err_end": float(e[-1]), "alternation_max_after_0.1": max(late) if late else None,
            "steps": ns.clock.i, "dt_last": dts[-1], "dt_after_events": dts[-5:],
            "sum_dt2": float(sum(d * d for d in dts)), "usable": usable(rec), "solves": rec["solves"],
            "host_reads": rec["host_reads"], "per_step": rec["steps"],
            "field": np.stack([to_numpy(c.interior) for c in ns.u.components]).tolist(), "errors": errs}


def jobs():
    J = [dict(mode=m, nu=nu, gap=g) for m in ("current", "plain") for nu in (0.0, 0.05)
         for g in (None, 1e-3, 1e-5, 1e-7)]
    J += [dict(mode="plain", nu=0.05, gap=1e-7, coupled_tol=t) for t in (1e-8, 1e-12)]
    return J


def _job(kw):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    try:
        return run(**kw)
    except Exception as exc:  # noqa: BLE001
        return dict(kw, error=repr(exc)[:300])


def main():
    import multiprocessing as mp

    path = os.path.join("docs", "figures", "r0t_v0_3b.json")
    res = []
    with mp.get_context("spawn").Pool(int(os.environ.get("NP", "8"))) as pool:
        for r in pool.imap_unordered(_job, jobs()):
            res.append(r)
            print({k: r.get(k) for k in ("mode", "nu", "gap", "coupled_tol", "err_end", "err_max", "steps",
                                          "dt_last", "usable", "error")}, flush=True)
            with open(path, "w") as fh:
                json.dump(res, fh, default=float)


if __name__ == "__main__":
    main()
