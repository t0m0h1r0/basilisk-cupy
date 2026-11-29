"""#240 V1-5 (design/240 section 4 and 10.2; predictions fixed there): S1 with events. Single-phase Taylor-Green +
(1, 0.37), N = 64, nu = 0, 0.01, 0.05, events 0.1, 0.1 + gap, 0.25 (no event, gaps 1e-3, 1e-7), the time step bounded
by DT = 3.5e-3 at every time (below the CFL limit; the dt after the events is recorded against the run without events).
History test: at the step right after the short step (gap 1e-7), the same step taken with the stage problems'
initial pressure set to 0; the difference of the fields after that step.
Predictions: the relative change of err_max within 1% (with the dt sequences matched); no step-to-step alternation;
the difference with the initial pressure 0 at the level of the coupled tolerance (<= 1e-9).

    python -m cases.r0t_v1_5        # docs/figures/r0t_v1_5.json
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # before numpy (the workers too)
    os.environ.setdefault(_v, "1")

import copy
import json
import math

import numpy as np

DT = 3.5e-3
U = (1.0, 0.37)


def _setup(nu, n):
    import warnings

    warnings.filterwarnings("ignore")
    from basilisk_cupy import CartesianGrid
    from basilisk_cupy.time.basilisk_centered import CenteredNS

    g = CartesianGrid((n, n), ghosts=2)
    return CenteredNS(g, periodic=(0, 1), tolerance=1e-10, mu=nu if nu > 0 else None, coupled_iterations=3000,
                      coupled_tolerance=1e-10, coupled_criterion="residual", coupled_anderson=5,
                      coupled_on_failure="ignore")


def run(nu, gap=None, n=64, history=False):
    from basilisk_cupy.time.stepping import Clock, dtnext
    from cases.r0t_s1 import S1
    from cases.r0t_v0_record import recorded, usable

    x = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(x, x, indexing="ij")
    s2 = (math.sin(math.pi / n) / (math.pi / n)) ** 2

    def exact(t):
        d = math.exp(-8 * math.pi ** 2 * nu * t) * s2
        return (U[0] + d * np.sin(2 * np.pi * (X - U[0] * t)) * np.cos(2 * np.pi * (Y - U[1] * t)),
                U[1] - d * np.cos(2 * np.pi * (X - U[0] * t)) * np.sin(2 * np.pi * (Y - U[1] * t)))

    events = [0.1, 0.25] if gap is None else [0.1, 0.1 + gap, 0.25]
    with recorded(every_step=False) as rec:
        ns = _setup(nu, n)
        ns.u[0].interior, ns.u[1].interior = exact(0.0)
        s = S1(ns, pc1=nu > 0, inner_rtol=1e-3, rec=rec)
        s.start()
        ns.clock = Clock(events=list(events))
        errs, dts, hist_diff = [], [], None
        short_done = False
        while ns.clock.t < 0.25 - 1e-12:
            dt = dtnext(DT, ns.clock)
            if history and short_done and hist_diff is None:      # the step right after the short step
                twin_u = [c.interior.copy() for c in ns.u.components]
                twin_p, twin_uf = ns.p.interior.copy(), [a.copy() for a in s.uf]
                t_before, i_before = ns.clock.t, ns.clock.i
                s.step(dt)
                ua = np.stack([np.asarray(c.interior).copy() for c in ns.u.components])
                for c, v in zip(ns.u.components, twin_u):         # the same step from the same state, p0 = 0
                    c.interior = v
                ns.p.interior = 0.0 * twin_p
                ns.p.fill_ghosts()
                s.uf = twin_uf
                ns.clock.t, ns.clock.i = t_before, i_before
                s.step(dt)
                ub = np.stack([np.asarray(c.interior).copy() for c in ns.u.components])
                hist_diff = float(np.abs(ua - ub).max())
            else:
                s.step(dt)
            if gap is not None and abs(dt - gap) < 1e-12:
                short_done = True
            if abs(ns.clock.tnext - ns.clock.t) < 1e-12:
                ns.clock.t = ns.clock.tnext
            dts.append(dt)
            ue, ve = exact(ns.clock.t)
            errs.append((float(ns.clock.t), float(np.hypot(np.asarray(ns.u[0].interior) - ue,
                                                           np.asarray(ns.u[1].interior) - ve).max())))
    e = np.array([v for _, v in errs])
    alt = [abs(e[k] - 0.5 * (e[k - 1] + e[k + 1])) / e[k] for k in range(1, len(e) - 1) if e[k] > 0]
    late = [a for (t, _), a in zip(errs[1:-1], alt) if t > 0.1]
    return {"nu": nu, "gap": gap, "n": n, "history": history, "err_max": float(e.max()), "err_end": float(e[-1]),
            "alternation_max_after_0.1": max(late) if late else None, "steps": len(dts), "dt_last": dts[-1],
            "dts_tail": dts[-5:], "history_diff": hist_diff, "usable": usable(rec), "solves": rec["solves"],
            "field": np.stack([np.asarray(c.interior) for c in ns.u.components]).tolist(), "errors": errs}


def _job(kw):
    try:
        return run(**kw)
    except Exception as exc:  # noqa: BLE001
        import traceback

        return dict(kw, error=repr(exc)[:300], traceback=traceback.format_exc()[-1500:])


def main():
    import multiprocessing as mp

    J = [dict(nu=nu, gap=g) for nu in (0.0, 0.01, 0.05) for g in (None, 1e-3, 1e-7)]
    J += [dict(nu=nu, gap=1e-7, history=True) for nu in (0.01, 0.05)]
    with mp.get_context("spawn").Pool(int(os.environ.get("NP", "4"))) as pool:
        res = pool.map(_job, J)
    with open(os.path.join("docs", "figures", "r0t_v1_5.json"), "w") as fh:
        json.dump(res, fh, default=float)
    base = {r["nu"]: r for r in res if r.get("gap") is None and not r.get("error")}
    for r in res:
        if r.get("error"):
            print(r)
            continue
        b = base[r["nu"]]
        print("nu", r["nu"], "gap", r["gap"], "hist" if r["history"] else "", "err_max %.4e (%+.2f%%)" % (
            r["err_max"], 100 * (r["err_max"] / b["err_max"] - 1)), "alt %.3f" % (r["alternation_max_after_0.1"] or 0),
            "dt_last %+.2f%%" % (100 * (r["dt_last"] / b["dt_last"] - 1)), "history_diff", r["history_diff"],
            "usable", r["usable"], flush=True)


if __name__ == "__main__":
    main()
