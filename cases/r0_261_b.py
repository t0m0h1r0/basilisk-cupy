"""#261 the refutation experiment (b) (the issue's body section 3, fixed before the measurement; E's checks included):
note 123's E3 band cases (E3band1 / E3band2 x kappa_L = 10 / 20, N = 32, 600 steps; cases.r0_trials.kappa_drop), with
ONE change: the viscous multigrid's coarse density, the child average -> the minimum (#252, PR #274).

  wiring   every ViscosityProblem built (CenteredNS's viscosity(), the hook's direct viscosity() calls and
           ViscosityProblem.reuse in cases/r0_combined.py) gets the run's coarsening; every construction's coarsening
           is recorded and a run with any other one is INVALID.
  runs     "mean" (the baseline: must be bit-identical, step by step, to E's series qa/20261129-i261 e3_*.json),
           "min" (the candidate), "sens" (the baseline with the viscous solves' tolerance 1e-11 only; the pressure's
           stays 1e-10; both recorded).
  record   per step: max|u - U|, the viscous and the pressure solves that miss their tolerance (non-finite counted),
           their largest residual / tolerance; the first steps above 1e-9, 1e-8, 1e-6, 1e-3.

    python -m cases.r0_261_b      # docs/figures/r0_261_b.json
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # before numpy (the workers too)
    os.environ.setdefault(_v, "1")

import importlib
import json
import math
import warnings

import numpy as np

U = (1.0, 0.37)
CASES = (("E3band1", 10.0), ("E3band1", 20.0), ("E3band2", 10.0), ("E3band2", 20.0))


def run(name, kappa, mode):
    warnings.filterwarnings("ignore")
    lv = importlib.import_module("basilisk_cupy.linear.viscosity")
    lp = importlib.import_module("basilisk_cupy.linear.poisson")
    from basilisk_cupy.time.basilisk_centered import CenteredNS

    coarsening = "min" if mode == "min" else "mean"
    used = []
    orig_init = lv.ViscosityProblem.__init__

    def init(self, *a, **k):
        k["rho_coarsening"] = coarsening
        orig_init(self, *a, **k)
        used.append(self.rho_coarsening)

    cur = {}

    def wrap(mod, kind, tol_override=None):
        orig = mod.mg_solve

        def solve(*a, **k):
            if tol_override is not None:
                k["tolerance"] = tol_override
            s = orig(*a, **k)
            c = cur.setdefault(kind, {"solves": 0, "bad": 0, "over": 0.0, "tol": s.tolerance})
            c["solves"] += 1
            fin = math.isfinite(s.resa)
            c["bad"] += not (fin and s.resa <= s.tolerance)
            c["over"] = max(c["over"], (s.resa / s.tolerance) if fin else float("inf"))
            c["tol"] = s.tolerance
            return s

        return orig, solve

    ov, sv = wrap(lv, "viscous", 1e-11 if mode == "sens" else None)
    op, sp = wrap(lp, "pressure")
    series = []
    orig_step = CenteredNS.step

    def step(self, *a, **k):
        cur.clear()
        out = orig_step(self, *a, **k)
        err = max(float(np.abs(np.asarray(self.u[i].interior) - U[i]).max()) for i in range(2))
        series.append({"step": self.clock.i, "t": float(self.clock.t), "err": err,
                       **{kd + "_" + q: cur.get(kd, {}).get(q) for kd in ("viscous", "pressure")
                          for q in ("solves", "bad", "over", "tol")}})
        return out

    lv.ViscosityProblem.__init__ = init
    lv.mg_solve, lp.mg_solve = sv, sp
    CenteredNS.step = step
    failed = None
    try:
        from cases.r0_trials import kappa_drop

        r = kappa_drop(name, kappa)
    except Exception as exc:  # noqa: BLE001
        r, failed = {}, repr(exc)[:200]
    finally:
        lv.ViscosityProblem.__init__ = orig_init
        lv.mg_solve, lp.mg_solve = ov, op
        CenteredNS.step = orig_step
    first = lambda v: next((x["step"] for x in series if x["err"] > v), None)   # noqa: E731
    vb = [x["step"] for x in series if x["viscous_bad"]]
    pb = [x["step"] for x in series if x["pressure_bad"]]
    return {"conf": name, "kappa": kappa, "mode": mode, "steps": len(series), "max_err": r.get("max_err"),
            "failed": failed, "coarsenings_used": sorted(set(used)), "constructions": len(used),
            "invalid_wiring": any(c != coarsening for c in used) or not used,
            "viscous_unconverged_steps": len(vb), "first_viscous_unconverged": vb[0] if vb else None,
            "pressure_unconverged_steps": len(pb), "first_pressure_unconverged": pb[0] if pb else None,
            "viscous_over_max": max((x["viscous_over"] or 0) for x in series) if series else None,
            "pressure_over_max": max((x["pressure_over"] or 0) for x in series) if series else None,
            "viscous_tol": series[0]["viscous_tol"] if series else None,
            "pressure_tol": series[0]["pressure_tol"] if series else None,
            "first_over": {t: first(float(t)) for t in ("1e-9", "1e-8", "1e-6", "1e-3")}, "series": series}


def _job(a):
    return run(*a)


def main():
    import multiprocessing as mp

    J = [(nm, k, m) for nm, k in CASES for m in ("mean", "min", "sens")]
    with mp.get_context("spawn").Pool(int(os.environ.get("NP", "4"))) as pool:
        res = pool.map(_job, J)
    with open(os.path.join("docs", "figures", "r0_261_b.json"), "w") as fh:
        json.dump(res, fh, default=float)
    for r in res:
        print(r["conf"], r["kappa"], r["mode"], "steps", r["steps"], "first_over", r["first_over"], "visc_bad",
              r["viscous_unconverged_steps"], "press_bad", r["pressure_unconverged_steps"], "used",
              r["coarsenings_used"], "invalid", r["invalid_wiring"], r["failed"], flush=True)


if __name__ == "__main__":
    main()
