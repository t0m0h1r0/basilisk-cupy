"""#240 (design/240 second version, PR #243 b8fd26d, section 4): V0, the coupled stage problem with the library's
coupled step (``CenteredNS(coupled_iterations=K)``: the viscous solve and the projection iterated together, backward
Euler, no new implementation). The library is unchanged.

  V0-1  outer iterations per step until the momentum residual (``coupled_criterion="residual"``) <= 1e-10: the lid-
        driven box of the audit (#233, audit/d233/cav.py: lid 16 x^2 (1 - x)^2, dt = CFL h fixed) N = 32, 64,
        nu = 0.1, 4, CFL 0.5; the periodic mix (nu = 0.05, N = 128, CFL 0.5). Plain iteration and Anderson 2, 5.
        Recorded per step: iterations, convergence, and dt max|g_{k+1} - g_k| of every iteration.
  V0-3  events: single-phase Taylor-Green + (1, 0.37), N = 64, nu = 0, 0.05, no event / gaps 1e-3, 1e-7; the current
        scheme and the coupled backward Euler: the relative change of err_max, the RMS of the field difference at
        t = 0.25, and the step-to-step alternation of the error.

    python -m cases.r0t_v0 V0-1      # docs/figures/r0t_v0_1.json
    python -m cases.r0t_v0 V0-3      # docs/figures/r0t_v0_3.json
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np

KMAX = 3000                      # the outer iterations' cap (convergence is recorded per step)


def coupled_kw(mode):
    if mode == "current":
        return {}
    depth = {"plain": 0, "anderson2": 2, "anderson5": 5}[mode]
    return dict(coupled_iterations=KMAX, coupled_tolerance=1e-10, coupled_criterion="residual",
                coupled_anderson=depth, coupled_on_failure="ignore")


def _record(ns, rec):
    info = ns.coupled_info or {}
    hist = list(getattr(ns, "coupled_history", []) or [])
    dt = float(ns.clock.dt)
    changes = [dt * h for h in hist]
    rate = None
    if len(changes) >= 6:                         # the contraction rate over the last iterations
        tail = [c for c in changes[-6:] if c > 0]
        if len(tail) >= 2:
            rate = float(np.exp(np.mean(np.diff(np.log(tail)))))
    rec.append({"t": float(ns.clock.t), "iterations": info.get("iterations"), "converged": info.get("converged"),
                "residual_last": (ns.coupled_residuals[-1] if getattr(ns, "coupled_residuals", None) else None),
                "change_last": changes[-1] if changes else None, "rate": rate})


def cavity(mode, nu, n, cfl=0.5, T=None):
    """The audit's lid-driven box (#233)."""
    import warnings

    warnings.filterwarnings("ignore")
    from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
    from basilisk_cupy.boundary import Dirichlet, Neumann
    from basilisk_cupy.interface.two_phase import TwoPhase
    from basilisk_cupy.time.basilisk_centered import CenteredNS

    T = T if T is not None else (0.5 if nu >= 1 else 3.0)
    h = 1.0 / n
    grid = CartesianGrid((n, n))
    bc = BoundaryConditions()
    ns = CenteredNS(grid, uf_normal={w: 0.0 for w in ("left", "right", "bottom", "top")},
                    tangential={"left": Dirichlet(0.0), "right": Dirichlet(0.0), "bottom": Dirichlet(0.0),
                                "top": Dirichlet(lambda X, Y: 16.0 * X ** 2 * (1.0 - X) ** 2)}, tolerance=1e-10,
                    mu=nu, **coupled_kw(mode))
    for ax in (0, 1):
        for side in (0, 1):
            bc.set((ax, side), Neumann(0.0))
    TwoPhase(ns, CellField.from_interior(grid, np.zeros((n, n)), bc), rho1=1.0, rho2=1.0, mu1=nu, mu2=nu,
             conserving=True)
    ns.cfl = 0.8
    ns.DT = cfl * h
    ns.start(events=[T])
    rec = []
    t0 = time.time()
    while ns.clock.t < T - 1e-12:
        ns.step()
        _record(ns, rec)
    return {"case": "cavity", "mode": mode, "nu": nu, "n": n, "cfl": cfl, "T": T, "kappa": nu * cfl * h / h ** 2,
            "steps": ns.clock.i, "seconds": time.time() - t0, "u": np.asarray(ns.u[0].interior).tolist(), **_summ(rec)}


def _summ(rec):
    its = [r["iterations"] for r in rec if r["iterations"] is not None]
    conv = [r["converged"] for r in rec]
    rates = [r["rate"] for r in rec if r["rate"] is not None]
    return {"iterations_first10": its[:10], "iterations_last10": its[-10:],
            "iterations_mean": float(np.mean(its)) if its else None, "iterations_max": max(its) if its else None,
            "not_converged_steps": sum(1 for c in conv if c is False),
            "rate_median": float(np.median(rates)) if rates else None, "per_step": rec[:: max(1, len(rec) // 200)]}


def mix(mode, nu=0.05, n=128, cfl=0.5):
    """The periodic manufactured flow mix + boost (cases.r0p1_unsteady_viscous), t = 0.5."""
    import warnings

    warnings.filterwarnings("ignore")
    from basilisk_cupy.time import basilisk_centered as bcm
    from cases.r0p1_unsteady_viscous import run

    rec = []
    kw = coupled_kw(mode)
    orig_init, orig_step = bcm.CenteredNS.__init__, bcm.CenteredNS.step

    def init(self, *a, **k):
        k.update(kw)
        orig_init(self, *a, **k)

    def step(self, *a, **k):
        r = orig_step(self, *a, **k)
        if kw:
            _record(self, rec)
        return r

    bcm.CenteredNS.__init__, bcm.CenteredNS.step = init, step
    t0 = time.time()
    try:
        out = run(n, cfl, flow="mix", nu=nu, boost=True, variant="conserving", level="n", source="none", visc="be",
                  ghost_fix=True)
    finally:
        bcm.CenteredNS.__init__, bcm.CenteredNS.step = orig_init, orig_step
    return {"case": "mix", "mode": mode, "nu": nu, "n": n, "cfl": cfl, "errors": out.get("errors"),
            "failed": out.get("failed"), "seconds": time.time() - t0, **_summ(rec)}


def events(mode, nu, gap=None, n=64):
    """Audit C-5's Taylor-Green + (1, 0.37) with viscosity nu (exact: exp(-8 pi^2 nu t)), events at 0.1, 0.1 + gap,
    0.25: err_max, the error of every step, the field at t = 0.25."""
    import warnings

    warnings.filterwarnings("ignore")
    from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
    from basilisk_cupy.backend import to_numpy
    from basilisk_cupy.interface.two_phase import TwoPhase
    from basilisk_cupy.time.basilisk_centered import CenteredNS

    U = (1.0, 0.37)
    grid = CartesianGrid((n, n))
    ns = CenteredNS(grid, periodic=(0, 1), tolerance=1e-10, mu=nu if nu > 0 else None, **coupled_kw(mode))
    x = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(x, x, indexing="ij")
    TwoPhase(ns, CellField.from_interior(grid, np.zeros((n, n)), BoundaryConditions.periodic(2)), rho1=1.0, rho2=1.0,
             mu1=nu, mu2=nu, conserving=True)
    s2 = (math.sin(math.pi / n) / (math.pi / n)) ** 2

    def exact(t):
        d = math.exp(-8 * math.pi ** 2 * nu * t) * s2
        return (U[0] + d * np.sin(2 * np.pi * (X - U[0] * t)) * np.cos(2 * np.pi * (Y - U[1] * t)),
                U[1] - d * np.cos(2 * np.pi * (X - U[0] * t)) * np.sin(2 * np.pi * (Y - U[1] * t)))

    ns.u[0].interior, ns.u[1].interior = exact(0.0)
    ns.start(events=[0.1, 0.25] if gap is None else [0.1, 0.1 + gap, 0.25])
    errs, rec = [], []
    while ns.clock.t < 0.25 - 1e-12:
        ns.step()
        ue, ve = exact(ns.clock.t)
        errs.append((float(ns.clock.t), float(np.hypot(to_numpy(ns.u[0].interior) - ue,
                                                       to_numpy(ns.u[1].interior) - ve).max())))
        if mode != "current":
            _record(ns, rec)
    e = np.array([v for _, v in errs])
    alt = [abs(e[k] - 0.5 * (e[k - 1] + e[k + 1])) / e[k] for k in range(1, len(e) - 1) if e[k] > 0]
    late = [a for (t, _), a in zip(errs[1:-1], alt) if t > 0.1]
    return {"case": "events", "mode": mode, "nu": nu, "gap": gap, "n": n, "err_max": float(e.max()),
            "alternation_max_after_0.1": max(late) if late else None, "steps": ns.clock.i,
            "field": np.stack([to_numpy(c.interior) for c in ns.u.components]).tolist(), "errors": errs,
            **(_summ(rec) if rec else {})}


def _job(a):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    fn, kw = a
    return {"cavity": cavity, "mix": mix, "events": events}[fn](**kw)


def v01_jobs():
    J = [("cavity", dict(mode=m, nu=nu, n=n)) for m in ("plain", "anderson2", "anderson5") for nu in (0.1, 4.0)
         for n in (64, 32)]
    J += [("mix", dict(mode=m)) for m in ("plain", "anderson2", "anderson5")]
    return J


def v03_jobs():
    return [("events", dict(mode=m, nu=nu, gap=g)) for m in ("current", "plain") for nu in (0.0, 0.05)
            for g in (None, 1e-3, 1e-7)]


def main():
    import multiprocessing as mp

    which = sys.argv[1] if len(sys.argv) > 1 else "V0-1"
    J, path = {"V0-1": (v01_jobs(), "r0t_v0_1.json"), "V0-3": (v03_jobs(), "r0t_v0_3.json")}[which]
    path = os.path.join("docs", "figures", path)
    res = []
    with mp.get_context("spawn").Pool(int(os.environ.get("NP", "6"))) as pool:
        for r in pool.imap_unordered(_job, J):
            res.append(r)
            print({k: r.get(k) for k in ("case", "mode", "nu", "n", "gap", "iterations_mean", "iterations_max",
                                          "not_converged_steps", "rate_median", "err_max", "seconds")}, flush=True)
            with open(path, "w") as fh:
                json.dump(res, fh, default=float)


if __name__ == "__main__":
    main()
