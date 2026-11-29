"""#240 V1-4 (design/240 section 4; predictions fixed there): S1 on the wall-bounded box's manufactured flow
(cases.r0_box_exact, note 129's E-6), nu = 0.05 and 0.18, the fixed CFL 0.5, N = 32, 64, 128, 256, errors (cell
averages, max and L2) at t = 0.5 and 1.0; plus N = 128 at CFL 0.25 and 0.125 (dt only). The force: at each stage's end
time (P: t + dt/2, C1: t + g dt, C2: t + dt; the implementer's choice, as V1-1).
Prediction: the error <= V2-I's (note 129: nu = 0.05, N = 256: 3.2e-4; nu = 0.18: 4.6e-4). The fixed-CFL ratio 3-4 is
expected but 3.5 or more is not predicted. Recorded: the order of the dt refinement at N = 128 for both nu.

    python -m cases.r0t_v1_4        # docs/figures/r0t_v1_4.json
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # before numpy (the workers too)
    os.environ.setdefault(_v, "1")

import json
import time

import numpy as np


def run(nu, n, cfl=0.5, times=(0.5, 1.0)):
    import warnings

    warnings.filterwarnings("ignore")
    from basilisk_cupy import CartesianGrid, FaceField
    from basilisk_cupy.boundary import Dirichlet
    from basilisk_cupy.time.basilisk_centered import CenteredNS
    from basilisk_cupy.time.stepping import Clock, dtnext, timestep
    from cases.r0_box_exact import cell_averages, force
    from cases.r0t_s1 import GAMMA, S1
    from cases.r0t_v0_record import recorded, usable

    h = 1.0 / n
    xf, xc = np.arange(n + 1) * h, (np.arange(n) + 0.5) * h
    Xx, Yx = np.meshgrid(xf, xc, indexing="ij")
    Xy, Yy = np.meshgrid(xc, xf, indexing="ij")
    t0 = time.time()
    with recorded(every_step=False) as rec:
        g = CartesianGrid((n, n), ghosts=2)
        walls = {w: 0.0 for w in ("left", "right", "bottom", "top")}
        ns = CenteredNS(g, periodic=(), uf_normal=walls, tangential={w: Dirichlet(0.0) for w in walls},
                        tolerance=1e-10, mu=nu, coupled_iterations=3000, coupled_tolerance=1e-10,
                        coupled_criterion="residual", coupled_anderson=5, coupled_on_failure="ignore")
        stage_time = {"t": 0.0}
        ns.a_is_constant = False

        def accel(sv):
            fx, _ = force(Xx, Yx, stage_time["t"], nu)
            _, fy = force(Xy, Yy, stage_time["t"], nu)
            sv.a[0] = sv.a[0] + fx
            sv.a[1] = sv.a[1] + fy

        ns.on("acceleration", accel)
        u0, v0 = cell_averages(n, 0.0)
        ns.u[0].interior, ns.u[1].interior = u0, v0
        s = S1(ns, pc1=True, inner_rtol=1e-3, rec=rec)
        orig = s._stage
        k = {"i": 0, "dt": 0.0}

        def stage(rhs, tau, _o=orig):
            frac = (0.5, GAMMA, 1.0)[k["i"]]
            stage_time["t"] = ns.clock.t + frac * k["dt"]
            k["i"] += 1
            return _o(rhs, tau)

        s._stage = stage
        s.start()
        ns.clock = Clock(events=list(times))
        rows, outer = [], []
        for te in times:
            while ns.clock.t < te - 1e-12:
                dt = dtnext(timestep(FaceField(g, [s.uf[0], s.uf[1]], "uf"), 0.5 * h if ns.clock.i == 0 else 1e30,
                                     cfl, ns.clock), ns.clock)
                k["i"], k["dt"] = 0, dt
                outer.append([x["iterations"] for x in s.step(dt)])
                if abs(ns.clock.tnext - ns.clock.t) < 1e-12:
                    ns.clock.t = ns.clock.tnext
            ue, ve = cell_averages(n, te)
            e = np.hypot(np.asarray(ns.u[0].interior) - ue, np.asarray(ns.u[1].interior) - ve)
            rows.append({"t": te, "max": float(e.max()), "L2": float(np.sqrt((e * e).mean())), "steps": ns.clock.i})
        face, cell = ns.divergence_residuals()
    return {"nu": nu, "n": n, "cfl": cfl, "rows": rows, "outer_iterations_max": max(max(x) for x in outer),
            "pc1_inner_mean": float(np.mean(rec["pc1_inner"])) if rec["pc1_inner"] else None, "R_p_end": cell,
            "usable": usable(rec), "solves": rec["solves"], "seconds": time.time() - t0}


def _job(kw):
    try:
        return run(**kw)
    except Exception as exc:  # noqa: BLE001
        import traceback

        return dict(kw, error=repr(exc)[:300], traceback=traceback.format_exc()[-1500:])


def main():
    import multiprocessing as mp

    J = [dict(nu=nu, n=n) for n in (256, 128, 64, 32) for nu in (0.05, 0.18)]
    J += [dict(nu=nu, n=128, cfl=c) for nu in (0.05, 0.18) for c in (0.25, 0.125)]
    path = os.path.join("docs", "figures", "r0t_v1_4.json")
    res = []
    with mp.get_context("spawn").Pool(int(os.environ.get("NP", "4"))) as pool:
        for r in pool.imap_unordered(_job, J):
            res.append(r)
            with open(path, "w") as fh:
                json.dump(res, fh, default=float)
            print(r.get("nu"), r.get("n"), r.get("cfl"), r.get("error") or [("%.3e" % x["max"], "%.3e" % x["L2"])
                                                                          for x in r["rows"]], flush=True)


if __name__ == "__main__":
    main()
