"""#240 V0-2c, c3 only (design/240 section 15, F's decision: c1 and c2 are answered by C's controls): the lid-driven
box (cases.r0t_v0_2.cavity), N = 32, nu = 0.1, CFL 0.5, 0.25, 0.125. The coupled scheme is run to its steady state;
from its steady u, p and g (and its step count, so the sweeps' parity is kept) the CURRENT scheme is advanced 200
steps with the time step at its set value (no ramp). Recorded every step: max|u - u_coupled| and max|u - u_current|
(the current scheme's own steady state, run separately from rest), the 1-step change max|u^{n+1} - u^n|.
Prediction (H-period, fixed in the design): the run leaves the coupled solution and moves to the current state
(difference 5.6e-5 at CFL 0.5). If it does not leave: the two states coexist (dependence on the start): recorded,
back to D.

    python -m cases.r0t_v0_2c        # docs/figures/r0t_v0_2c.json
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # before numpy (the workers too)
    os.environ.setdefault(_v, "1")

import json
import os

import numpy as np


def build(mode, nu, n, cfl):
    import warnings

    warnings.filterwarnings("ignore")
    from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
    from basilisk_cupy.boundary import Dirichlet, Neumann
    from basilisk_cupy.interface.two_phase import TwoPhase
    from basilisk_cupy.time.basilisk_centered import CenteredNS
    from cases.r0t_v0_2 import _coupled

    h = 1.0 / n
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
    return ns


def _u(ns):
    return np.stack([np.asarray(c.interior).copy() for c in ns.u.components])


def c3(cfl, nu=0.1, n=32, steps=200):
    from cases.r0t_v0_2 import _to_steady
    from cases.r0t_v0_record import recorded, usable

    with recorded(every_step=False) as rec:
        cur = build("current", nu, n, cfl)
        cur.start()
        u_cur, rate_cur = _to_steady(cur, 400000)
        cpl = build("coupled", nu, n, cfl)
        cpl.start()
        u_cpl, rate_cpl = _to_steady(cpl, 400000)
        p, g = np.asarray(cpl.p.interior).copy(), [np.asarray(c.interior).copy() for c in cpl.g.components]
        i0 = cpl.clock.i
        ns = build("current", nu, n, cfl)
        ns.u[0].interior, ns.u[1].interior = u_cpl[0], u_cpl[1]
        ns.start()
        ns.p.interior = p
        ns.p.fill_ghosts()
        for c, v in zip(ns.g.components, g):
            c.interior = v
        ns.g.fill_ghosts()
        ns.clock.i = i0                                  # the sweeps' parity of the coupled run
        ns.clock.previous = ns.DT                        # no ramp of dt
        series, prev = [], _u(ns)
        for _ in range(steps):
            ns.step()
            u = _u(ns)
            series.append({"step": ns.clock.i - i0, "dt": float(ns.clock.dt),
                           "from_coupled": float(np.abs(u[0] - u_cpl[0]).max()),
                           "from_current": float(np.abs(u[0] - u_cur[0]).max()),
                           "one_step": float(np.abs(u - prev).max())})
            prev = u
    return {"cfl": cfl, "nu": nu, "n": n, "steady_rates": (rate_cur, rate_cpl), "coupled_steps": i0,
            "current_steps": cur.clock.i, "coupled_minus_current": float(np.abs(u_cpl[0] - u_cur[0]).max()),
            "series": series, "usable": usable(rec), "solves": rec["solves"]}


def _job(cfl):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    return c3(cfl)


def main():
    import multiprocessing as mp

    with mp.get_context("spawn").Pool(3) as pool:
        res = pool.map(_job, (0.5, 0.25, 0.125))
    with open(os.path.join("docs", "figures", "r0t_v0_2c.json"), "w") as fh:
        json.dump(res, fh, default=float)
    for r in res:
        s = r["series"]
        print("CFL", r["cfl"], "coupled-current %.2e" % r["coupled_minus_current"],
              "| after 1/10/50/200 steps: from coupled", ["%.2e" % s[k]["from_coupled"] for k in (0, 9, 49, 199)],
              "from current", ["%.2e" % s[k]["from_current"] for k in (0, 9, 49, 199)],
              "1-step change at 200: %.2e" % s[-1]["one_step"], "usable", r["usable"], flush=True)


if __name__ == "__main__":
    main()
