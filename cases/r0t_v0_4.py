"""#240 V0-4 (design/240 section 4, the 3rd edition, D-2; a record, no verdict): the coupled step's outer iterations
in two phases, density ratio 1000, viscosity ratio 55, mu1 = 1e-2 (R0's common properties; kappa_L ~ 0.09 N), the
r0 transport (conserving, D1 + D2 limited), momentum residual 1e-10, at most 200 outer iterations; steps 1-80 run,
steps 61-80 read (dt at its set value), the actual dt and kappa_L of every step recorded.
  (a) a two-layer Couette flow: x periodic, no-slip walls at y = 0, 1 moving at -1/2, +1/2, the interface on the
      face y = 1/2 (heavy phase below), at rest at t = 0; N = 32, 64, CFL 0.5. The error against the steady
      piecewise-linear profile is recorded beside the uncoupled scheme's.
  (b) a static drop (periodic, R = 0.2, sigma = 1, centre (0.5, 0.5)), N = 32, 64; the parasitic max|u| beside the
      uncoupled scheme's.
  Modes: uncoupled (the current scheme), plain, Anderson 2, Anderson 5, PC-1 + Anderson 5 (cases.r0t_v0_pc1).
  The viscous multigrid's coarse density is main's (the child average): the record keeps every solve's convergence,
  and a run with an unconverged solve is marked (not a failure of S1: #252).

    python -m cases.r0t_v0_4        # docs/figures/r0t_v0_4.json
"""

from __future__ import annotations

import contextlib
import json
import os
import time

import numpy as np

STEPS = 80
MU1, RATIO_RHO, RATIO_MU = 1e-2, 1000.0, 55.0


def _kw(mode):
    if mode == "current":
        return {}
    depth = {"plain": 0, "a2": 2, "a5": 5, "pc1+a5": 5}[mode]
    return dict(coupled_iterations=200, coupled_tolerance=1e-10, coupled_criterion="residual",
                coupled_anderson=depth, coupled_on_failure="ignore")


def run(case, n, mode):
    import warnings

    warnings.filterwarnings("ignore")
    from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
    from basilisk_cupy.backend import to_numpy
    from basilisk_cupy.boundary import Dirichlet, Neumann, Periodic
    from basilisk_cupy.interface.fractions import fraction
    from basilisk_cupy.interface.two_phase import TwoPhase
    from basilisk_cupy.time.basilisk_centered import CenteredNS
    from cases.r0t_v0_pc1 import pc1
    from cases.r0t_v0_record import recorded, usable

    h = 1.0 / n
    rho1, rho2, mu1, mu2 = 1.0, 1.0 / RATIO_RHO, MU1, MU1 / RATIO_MU
    t0 = time.time()
    with recorded() as rec:
        grid = CartesianGrid((n, n))
        if case == "couette":
            ns = CenteredNS(grid, periodic=(0,), uf_normal={"bottom": 0.0, "top": 0.0},
                            tangential={"bottom": Dirichlet(-0.5), "top": Dirichlet(0.5)}, tolerance=1e-10, mu=mu1,
                            **_kw(mode))
            bc = BoundaryConditions()
            for side in (0, 1):
                bc.set((0, side), Periodic())
                bc.set((1, side), Neumann(0.0))
            f0 = np.tile(np.clip((0.5 - np.arange(n) * h) / h, 0.0, 1.0), (n, 1))
            tp = TwoPhase(ns, CellField.from_interior(grid, f0, bc), rho1=rho1, rho2=rho2, mu1=mu1, mu2=mu2,
                          conserving=True, conserving_consistent=True, conserving_slope_limit=3.0)
            ns.DT = 0.5 * h
        else:
            ns = CenteredNS(grid, periodic=(0, 1), tolerance=1e-10, mu=mu1, **_kw(mode))
            f0 = np.asarray(fraction(grid, lambda x, y: 0.2 ** 2 - (x - 0.5) ** 2 - (y - 0.5) ** 2, refine=8))
            tp = TwoPhase(ns, CellField.from_interior(grid, f0, BoundaryConditions.periodic(2)), rho1=rho1, rho2=rho2,
                          mu1=mu1, mu2=mu2, conserving=True, conserving_consistent=True, conserving_slope_limit=3.0)
            tp.add_surface_tension(1.0)
        ns.start()
        per = []
        with (pc1(ns, rec) if mode == "pc1+a5" else contextlib.nullcontext()):
            for _ in range(STEPS):
                k0 = len(rec["pc1_inner"])
                ns.step()
                info = dict(getattr(ns, "coupled_info", {}) or {})
                res = list(getattr(ns, "coupled_residuals", []) or [])
                hist = list(getattr(ns, "coupled_history", []) or [])
                dt = float(ns.clock.dt)
                per.append({"i": ns.clock.i, "dt": dt, "kappa_L": (mu2 / rho2) * dt / h ** 2,
                            "iterations": info.get("iterations"), "converged": info.get("converged"),
                            "residual_last": res[-1] if res else None,
                            "g_change_last": dt * hist[-1] if hist else None,
                            "inner_iterations": rec["pc1_inner"][k0:],
                            "umax": float(max(np.abs(to_numpy(c.interior)).max() for c in ns.u.components))})
    u = to_numpy(ns.u[0].interior)
    out = {"case": case, "n": n, "mode": mode, "per_step": per, "solves": rec["solves"], "usable": usable(rec),
           "host_reads": rec["host_reads"], "viscous_rho_coarsening": rec["viscous_rho_coarsening"],
           "record_steps": rec["steps"], "seconds": time.time() - t0}
    if case == "couette":
        ui = 0.5 * (mu2 - mu1) / (mu1 + mu2)
        yc = (np.arange(n) + 0.5) * h
        ue = np.where(yc < 0.5, -0.5 + (ui + 0.5) * yc / 0.5, ui + (0.5 - ui) * (yc - 0.5) / 0.5)
        out["error_vs_steady_profile"] = float(np.abs(u - ue[None, :]).max())
    else:
        out["parasitic_max"] = max(p["umax"] for p in per)
    read = [p for p in per if 61 <= p["i"] <= 80]
    its = [p["iterations"] for p in read if p["iterations"] is not None]
    out["read"] = {"iterations": its, "max": max(its) if its else None, "not_converged": sum(
        1 for p in read if p["converged"] is False), "kappa_L": [read[0]["kappa_L"], read[-1]["kappa_L"]] if read else None}
    return out


def jobs():
    return [dict(case=c, n=n, mode=m) for c in ("couette", "drop") for n in (64, 32)
            for m in ("current", "plain", "a2", "a5", "pc1+a5")]


def _job(kw):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    try:
        return run(**kw)
    except Exception as exc:  # noqa: BLE001
        import traceback

        return dict(kw, error=repr(exc)[:300], traceback=traceback.format_exc()[-1500:])


def main():
    import multiprocessing as mp

    path = os.path.join("docs", "figures", "r0t_v0_4.json")
    res = []
    with mp.get_context("spawn").Pool(int(os.environ.get("NP", "4"))) as pool:
        for r in pool.imap_unordered(_job, jobs()):
            res.append(r)
            print({k: r.get(k) for k in ("case", "n", "mode", "read", "usable", "error_vs_steady_profile",
                                          "parasitic_max", "seconds", "error")}, flush=True)
            with open(path, "w") as fh:
                json.dump(res, fh, default=float)


if __name__ == "__main__":
    main()
