"""#240 V0-1b (design/240 section 10.1; predictions fixed there, not changed): the lid-driven box (cases.r0t_v0.cavity's
set-up), N = 32 (kappa = 1.6 / 64) and N = 64 (3.2 / 128), nu = 0.1 and 4, momentum residual 1e-10, 70 steps (the
reading: steps 61-70, where dt has reached its set value; the first 10 steps and their actual kappa recorded).
  PC-1 only, PC-1 + Anderson 2, PC-1 + Anderson 5 (inner BiCGStab, relative 1e-6), PC-1 + Anderson 5 with the inner
  tolerance 1e-3 (recorded); the controls: the plain iteration (nu = 0.1) and Anderson 5 without PC-1 (nu = 4).
  The converged solution against the control's at step 70: <= 1e-8.
Every run recorded with cases.r0t_v0_record (separate solves, costs, R_p) and PC-1's inner iterations.

    python -m cases.r0t_v0_1b        # docs/figures/r0t_v0_1b.json
"""

from __future__ import annotations

import contextlib
import json
import os
import time

import numpy as np

STEPS = 70


def run(nu, n, mode, inner_rtol=1e-6):
    import warnings

    warnings.filterwarnings("ignore")
    from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
    from basilisk_cupy.backend import to_numpy
    from basilisk_cupy.boundary import Dirichlet, Neumann
    from basilisk_cupy.interface.two_phase import TwoPhase
    from basilisk_cupy.time.basilisk_centered import CenteredNS
    from cases.r0t_v0_pc1 import pc1
    from cases.r0t_v0_record import recorded, usable

    use_pc = mode.startswith("pc1")
    depth = {"pc1": 0, "pc1+a2": 2, "pc1+a5": 5, "plain": 0, "a5": 5}[mode]
    h = 1.0 / n
    t0 = time.time()
    with recorded() as rec:
        grid = CartesianGrid((n, n))
        bc = BoundaryConditions()
        ns = CenteredNS(grid, uf_normal={w: 0.0 for w in ("left", "right", "bottom", "top")},
                        tangential={"left": Dirichlet(0.0), "right": Dirichlet(0.0), "bottom": Dirichlet(0.0),
                                    "top": Dirichlet(lambda X, Y: 16.0 * X ** 2 * (1.0 - X) ** 2)}, tolerance=1e-10,
                        mu=nu, coupled_iterations=3000, coupled_tolerance=1e-10, coupled_criterion="residual",
                        coupled_anderson=depth, coupled_on_failure="ignore")
        for ax in (0, 1):
            for side in (0, 1):
                bc.set((ax, side), Neumann(0.0))
        TwoPhase(ns, CellField.from_interior(grid, np.zeros((n, n)), bc), rho1=1.0, rho2=1.0, mu1=nu, mu2=nu,
                 conserving=True)
        ns.cfl = 0.8
        ns.DT = 0.5 * h
        ns.start()
        per = []
        with (pc1(ns, rec, inner_rtol) if use_pc else contextlib.nullcontext()):
            for _ in range(STEPS):
                k0 = len(rec["pc1_inner"])
                ns.step()
                res = list(getattr(ns, "coupled_residuals", []) or [])
                tail = [x for x in res[-6:] if x > 0]
                rate = float(np.exp(np.mean(np.diff(np.log(tail))))) if len(tail) >= 2 else None
                inner = rec["pc1_inner"][k0:]
                per.append({"i": ns.clock.i, "dt_over_set": float(ns.clock.dt) / (0.5 * h),
                            "kappa": nu * float(ns.clock.dt) / h ** 2,
                            "iterations": ns.coupled_info.get("iterations"),
                            "converged": ns.coupled_info.get("converged"), "rate": rate,
                            "residuals": res, "inner_solves": len(inner), "inner_iterations": inner})
    u = np.stack([to_numpy(c.interior) for c in ns.u.components])
    read = [p for p in per if 61 <= p["i"] <= 70]
    rates = [p["rate"] for p in read if p["rate"] is not None]
    return {"nu": nu, "n": n, "mode": mode, "inner_rtol": inner_rtol if use_pc else None,
            "first10": [(p["iterations"], p["kappa"]) for p in per[:10]],
            "read_iterations": [p["iterations"] for p in read], "read_dt_over_set_min": min(p["dt_over_set"] for p in read),
            "read_kappa": [read[0]["kappa"], read[-1]["kappa"]], "read_rate_median": float(np.median(rates)) if rates else None,
            "read_inner_iterations_mean": float(np.mean([x for p in read for x in p["inner_iterations"]]))
            if use_pc else None, "all_converged": all(p["converged"] for p in per), "usable": usable(rec),
            "solves": rec["solves"], "host_reads": rec["host_reads"], "record_steps": rec["steps"], "per_step": per,
            "seconds": time.time() - t0, "u": u.tolist()}


def jobs():
    J = []
    for n in (64, 32):
        for nu in (4.0, 0.1):
            for mode in ("pc1", "pc1+a2", "pc1+a5"):
                J.append(dict(nu=nu, n=n, mode=mode))
            J.append(dict(nu=nu, n=n, mode="pc1+a5", inner_rtol=1e-3))
            J.append(dict(nu=nu, n=n, mode="plain" if nu < 1 else "a5"))
    return J


def _job(kw):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    try:
        return run(**kw)
    except Exception as exc:  # noqa: BLE001
        import traceback

        return dict(kw, error=repr(exc)[:300], traceback=traceback.format_exc()[-1500:])


def main():
    import multiprocessing as mp

    path = os.path.join("docs", "figures", "r0t_v0_1b.json")
    res = []
    with mp.get_context("spawn").Pool(int(os.environ.get("NP", "6"))) as pool:
        for r in pool.imap_unordered(_job, jobs()):
            res.append(r)
            print({k: r.get(k) for k in ("nu", "n", "mode", "inner_rtol", "read_iterations", "read_rate_median",
                                          "read_kappa", "read_dt_over_set_min", "read_inner_iterations_mean",
                                          "all_converged", "usable", "seconds", "error")}, flush=True)
            with open(path, "w") as fh:
                json.dump(res, fh, default=float)


if __name__ == "__main__":
    main()
