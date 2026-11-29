"""#240 V1-1 (design/240 section 4; predictions fixed there) and the runs V1-6 (b) / V1-7 reuse: S1 on R1's manufactured
flows (cases.r0p1_unsteady_viscous: "tg", "asym", "mix"; the boost U = (1, 0.37)), nu = 0, 0.01, 0.05, N = 64, 128,
256, CFL 0.5, 0.25, 0.125, errors at t = 0.125, 0.25, 0.5 against the exact cell averages. The time step: the
library's rule (``timestep`` with the CFL, ``dtnext`` to the sample times), as the current scheme's R1 runs.
The body force of "mix" (not fixed by the design: the implementer's choice, recorded): P at t^n + dt/2, C1 at
t^n + g dt, C2 at t^n + dt (the stages' end times).
Stage solver: PC-1 + Anderson 5, the inner tolerance 1e-3 (design 15.6; the first configuration also with 1e-6:
``inner_check``). Every run recorded (cases.r0t_v0_record): the separate solves, costs, stage iterations, R_p.

    python -m cases.r0t_v1_1          # docs/figures/r0t_v1_1.json (+ .partial, resumable)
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

FLOWS = ("tg", "asym", "mix")
NUS = (0.0, 0.01, 0.05)
GRIDS = (64, 128, 256)
CFLS = (0.5, 0.25, 0.125)


def run(flow, nu, n, cfl, boost=True, inner_rtol=1e-3, t_ends=(0.125, 0.25, 0.5)):
    import warnings

    warnings.filterwarnings("ignore")
    from basilisk_cupy import CartesianGrid
    from basilisk_cupy.time.basilisk_centered import CenteredNS
    from basilisk_cupy.time.stepping import Clock, dtnext, timestep
    from cases.r0p1_unsteady_viscous import BOOST, exact_cells, mix
    from cases.r0t_s1 import GAMMA, S1
    from cases.r0t_v0_record import recorded, usable

    U = BOOST if boost else (0.0, 0.0)
    h = 1.0 / n
    t0 = time.time()
    with recorded(every_step=False) as rec:
        g = CartesianGrid((n, n), ghosts=2)
        ns = CenteredNS(g, periodic=(0, 1), mu=(nu if nu > 0 else None), tolerance=1e-10, coupled_iterations=3000,
                        coupled_tolerance=1e-10, coupled_criterion="residual", coupled_anderson=5,
                        coupled_on_failure="ignore")
        u0, v0 = exact_cells(flow, n, 0.0, nu, U)
        ns.u[0].interior, ns.u[1].interior = u0, v0
        stage_time = {"t": 0.0}
        if flow == "mix":
            _, _, _, fax, fay = mix(nu, U)
            Xx, Yx = np.meshgrid(np.arange(n + 1) * h, (np.arange(n) + 0.5) * h, indexing="ij")
            Xy, Yy = np.meshgrid((np.arange(n) + 0.5) * h, np.arange(n + 1) * h, indexing="ij")
            ns.a_is_constant = False

            def force(solver):
                tm = stage_time["t"]
                solver.a[0] = solver.a[0] + fax(Xx, Yx, tm)
                solver.a[1] = solver.a[1] + fay(Xy, Yy, tm)

            ns.on("acceleration", force)
        s = S1(ns, pc1=nu > 0, inner_rtol=inner_rtol, rec=rec)
        orig_stage = s._stage
        k = {"i": 0}

        def stage(rhs, tau, _o=orig_stage):
            tn = ns.clock.t
            stage_time["t"] = tn + (0.5 * cur_dt if k["i"] == 0 else (GAMMA * cur_dt if k["i"] == 1 else cur_dt))
            k["i"] += 1
            return _o(rhs, tau)

        s._stage = stage
        s.start()
        ns.clock = Clock(events=sorted(t_ends))
        errors, outer, steps = [], [], 0
        for te in t_ends:
            while ns.clock.t < te - 1e-12:
                from basilisk_cupy import FaceField

                ufF = FaceField(g, [s.uf[0], s.uf[1]], "uf")
                dt = dtnext(timestep(ufF, 1e30, cfl, ns.clock), ns.clock)
                cur_dt = dt
                k["i"] = 0
                info = s.step(dt)
                ns.clock.t = ns.clock.tnext if abs(ns.clock.tnext - ns.clock.t) < 1e-12 * max(1, te) else ns.clock.t
                outer.append([x["iterations"] for x in info])
                steps += 1
            ue, ve = exact_cells(flow, n, te, nu, U)
            e = np.hypot(np.asarray(ns.u[0].interior) - ue, np.asarray(ns.u[1].interior) - ve)
            errors.append({"t": te, "max": float(e.max()), "rms": float(np.sqrt((e * e).mean())), "steps": steps})
        face, cell = ns.divergence_residuals()
    return {"flow": flow, "nu": nu, "n": n, "cfl": cfl, "boost": boost, "inner_rtol": inner_rtol, "errors": errors,
            "outer_iterations_max": max(max(x) for x in outer), "outer_iterations_mean": float(np.mean(outer)),
            "pc1_inner_mean": float(np.mean(rec["pc1_inner"])) if rec["pc1_inner"] else None,
            "R_p_end": cell, "usable": usable(rec), "solves": rec["solves"], "host_reads": rec["host_reads"],
            "seconds": time.time() - t0, "u": np.stack([np.asarray(c.interior) for c in ns.u.components]).tolist()
            if n <= 64 else None}


def jobs():
    J = [dict(flow=f, nu=nu, n=n, cfl=c) for n in (256, 128, 64) for f in FLOWS for nu in NUS for c in CFLS]
    J.append(dict(flow="mix", nu=0.05, n=64, cfl=0.5, inner_rtol=1e-6))       # the inner tolerance check
    return J


def _key(kw):
    return "|".join(str(kw.get(k)) for k in ("flow", "nu", "n", "cfl", "boost", "inner_rtol"))


def _job(kw):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    try:
        return run(**kw)
    except Exception as exc:  # noqa: BLE001
        import traceback

        return dict(kw, error=repr(exc)[:300], traceback=traceback.format_exc()[-1500:])


def main():
    import multiprocessing as mp

    path = os.path.join("docs", "figures", "r0t_v1_1.json")
    part = path + ".partial"
    done = json.load(open(part)) if os.path.exists(part) else {}
    todo = [kw for kw in jobs() if _key(dict({"boost": True, "inner_rtol": 1e-3}, **kw)) not in done]
    print("resumed", len(done), "to run", len(todo), flush=True)
    with mp.get_context("spawn").Pool(int(os.environ.get("NP", "8"))) as pool:
        for r in pool.imap_unordered(_job, todo):
            done[_key(dict({"boost": True, "inner_rtol": 1e-3}, **r))] = r
            with open(part + ".tmp", "w") as fh:
                json.dump(done, fh, default=float)
            os.replace(part + ".tmp", part)
            print(_key(r), r.get("error") or [("%.3e" % e["max"]) for e in r.get("errors", [])],
                  "outer max", r.get("outer_iterations_max"), "%.0fs" % r.get("seconds", 0), flush=True)
    with open(path, "w") as fh:
        json.dump(list(done.values()), fh, default=float)


if __name__ == "__main__":
    main()
