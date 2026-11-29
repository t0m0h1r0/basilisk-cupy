"""#240 V0-2 and V0-2p (design/240 section 4, the 3rd / 4th edition's readings fixed before the measurement).

  V0-2   the lid-driven box of the audit (#233: lid 16 x^2 (1 - x)^2, no-slip walls, cases.r0t_v0.cavity's set-up),
         N = 32, 64, nu = 0.1, 4: the coupled backward Euler (Anderson 5, momentum residual 1e-10) at CFL 0.5, 0.25,
         0.125, 1/64 (DT = CFL h); and the current scheme at N = 32, nu = 0.1 at the same CFLs. Each run to the steady
         state: max|u(T) - u(T - 2 dt)| / (2 dt) <= 1e-7 (checked every step); a smaller CFL starts from the steady
         field of the next larger one (the fixed point does not depend on the start).
  V0-2p  the periodic box, stokes=True, nu = 0.1, the face acceleration a = (1, 0.3) cos(2 pi (x + 2 y)), N = 32,
         64, the same CFLs, coupled and current, to the steady state.

  Output per run: the steady u (both components), the steps, the time, the recorder's separate solves / outer
  iterations / costs / R_p (cases.r0t_v0_record), the steady check. The readings (0), size, (i), (ii), (iii), the
  max and the max per distance from the wall are made from the fields (``readings``).

    python -m cases.r0t_v0_2 V0-2p | V0-2       # docs/figures/r0t_v0_2p.json, r0t_v0_2.json
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np

CFLS = (0.5, 0.25, 0.125, 1.0 / 64)
STEADY = 1e-7


def _coupled(mode):
    if mode == "current":
        return {}
    return dict(coupled_iterations=3000, coupled_tolerance=1e-10, coupled_criterion="residual",
                coupled_anderson=5, coupled_on_failure="ignore")


def _to_steady(ns, max_steps):
    from basilisk_cupy.backend import to_numpy

    hist = []
    rate = math.inf
    while ns.clock.i < max_steps:
        ns.step()
        hist.append(np.stack([to_numpy(c.interior).copy() for c in ns.u.components]))
        if len(hist) > 3:
            hist.pop(0)
        if len(hist) == 3:
            rate = float(np.abs(hist[-1] - hist[0]).max() / (2.0 * float(ns.clock.dt)))
            if rate <= STEADY and ns.clock.i > 20:
                break
    return hist[-1], rate


def cavity(mode, nu, n, cfl, start=None, max_steps=400000):
    import warnings

    warnings.filterwarnings("ignore")
    from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
    from basilisk_cupy.boundary import Dirichlet, Neumann
    from basilisk_cupy.interface.two_phase import TwoPhase
    from basilisk_cupy.time.basilisk_centered import CenteredNS
    from cases.r0t_v0_record import recorded, usable

    h = 1.0 / n
    t0 = time.time()
    with recorded(every_step=False) as rec:
        grid = CartesianGrid((n, n))
        bc = BoundaryConditions()
        ns = CenteredNS(grid, uf_normal={w: 0.0 for w in ("left", "right", "bottom", "top")},
                        tangential={"left": Dirichlet(0.0), "right": Dirichlet(0.0), "bottom": Dirichlet(0.0),
                                    "top": Dirichlet(lambda X, Y: 16.0 * X ** 2 * (1.0 - X) ** 2)}, tolerance=1e-10,
                        mu=nu, **_coupled(mode))
        for ax in (0, 1):
            for side in (0, 1):
                bc.set((ax, side), Neumann(0.0))
        TwoPhase(ns, CellField.from_interior(grid, np.zeros((n, n)), bc), rho1=1.0, rho2=1.0, mu1=nu, mu2=nu,
                 conserving=True)
        ns.cfl = 0.8
        ns.DT = cfl * h
        if start is not None:
            ns.u[0].interior, ns.u[1].interior = np.asarray(start[0]), np.asarray(start[1])
        ns.start()
        u, rate = _to_steady(ns, max_steps)
        face, cell = ns.divergence_residuals()
    return {"case": "cavity", "mode": mode, "nu": nu, "n": n, "cfl": cfl, "dt": float(ns.clock.dt),
            "kappa": nu * float(ns.clock.dt) / h ** 2, "steps": ns.clock.i, "t": float(ns.clock.t),
            "steady_rate": rate, "steady": rate <= STEADY, "R_p": cell, "face_divergence": face,
            "solves": rec["solves"], "usable": usable(rec), "host_reads": rec["host_reads"],
            "seconds": time.time() - t0, "u": u.tolist()}


def periodic(mode, n, cfl, nu=0.1, start=None, max_steps=400000):
    import warnings

    warnings.filterwarnings("ignore")
    from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
    from basilisk_cupy.interface.two_phase import TwoPhase
    from basilisk_cupy.time.basilisk_centered import CenteredNS
    from cases.r0t_v0_record import recorded, usable

    h = 1.0 / n
    t0 = time.time()
    with recorded(every_step=False) as rec:
        grid = CartesianGrid((n, n))
        ns = CenteredNS(grid, periodic=(0, 1), tolerance=1e-10, mu=nu, stokes=True, **_coupled(mode))
        TwoPhase(ns, CellField.from_interior(grid, np.zeros((n, n)), BoundaryConditions.periodic(2)), rho1=1.0,
                 rho2=1.0, mu1=nu, mu2=nu, conserving=True)
        fx, cx = np.arange(n) * h, (np.arange(n) + 0.5) * h
        Xx, Yx = np.meshgrid(fx, cx, indexing="ij")          # x faces (the periodic copy is the first face)
        Xy, Yy = np.meshgrid(cx, fx, indexing="ij")
        ax_, ay_ = np.cos(2 * np.pi * (Xx + 2 * Yx)), 0.3 * np.cos(2 * np.pi * (Xy + 2 * Yy))
        ns.a_is_constant = False

        def force(s):
            a0, a1 = s.a[0], s.a[1]
            a0 = a0 + np.concatenate([ax_, ax_[:1]], axis=0) if a0.shape[0] == n + 1 else a0 + ax_
            a1 = a1 + np.concatenate([ay_, ay_[:, :1]], axis=1) if a1.shape[1] == n + 1 else a1 + ay_
            s.a[0], s.a[1] = a0, a1

        ns.on("acceleration", force)
        ns.DT = cfl * h
        ns.cfl = 0.8
        if start is not None:
            ns.u[0].interior, ns.u[1].interior = np.asarray(start[0]), np.asarray(start[1])
        ns.start()
        u, rate = _to_steady(ns, max_steps)
        face, cell = ns.divergence_residuals()
    return {"case": "periodic", "mode": mode, "nu": nu, "n": n, "cfl": cfl, "dt": float(ns.clock.dt),
            "kappa": nu * float(ns.clock.dt) / h ** 2, "steps": ns.clock.i, "t": float(ns.clock.t),
            "steady_rate": rate, "steady": rate <= STEADY, "R_p": cell, "face_divergence": face,
            "solves": rec["solves"], "usable": usable(rec), "host_reads": rec["host_reads"],
            "seconds": time.time() - t0, "u": u.tolist()}


def chain(kind, mode, n, nu=0.1):
    """The 4 CFLs in order, each started from the previous steady field."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    fn = cavity if kind == "cavity" else periodic
    out, start = [], None
    for cfl in CFLS:
        kw = dict(mode=mode, n=n, cfl=cfl, start=start)
        if kind == "cavity":
            kw["nu"] = nu
        r = fn(**kw)
        out.append(r)
        start = r["u"]
        print(kind, mode, n, nu, cfl, "steps %d t %.3f steady %s rate %.2e usable %s %.0fs" % (
            r["steps"], r["t"], r["steady"], r["steady_rate"], r["usable"], r["seconds"]), flush=True)
    return out


def _chain_job(a):
    try:
        return chain(*a)
    except Exception as exc:  # noqa: BLE001
        return [{"error": repr(exc)[:300], "args": list(a)}]


def main():
    import multiprocessing as mp

    which = sys.argv[1] if len(sys.argv) > 1 else "V0-2p"
    if which == "V0-2p":
        J = [("periodic", m, n) for m in ("plain", "current") for n in (32, 64)]
        path = "r0t_v0_2p.json"
    else:
        J = [("cavity", "coupled", n, nu) for n in (64, 32) for nu in (4.0, 0.1)] + [("cavity", "current", 32, 0.1)]
        path = "r0t_v0_2.json"
    path = os.path.join("docs", "figures", path)
    res = []
    with mp.get_context("spawn").Pool(int(os.environ.get("NP", "5"))) as pool:
        for r in pool.imap_unordered(_chain_job, J):
            res += r
            with open(path, "w") as fh:
                json.dump(res, fh, default=float)


if __name__ == "__main__":
    main()
