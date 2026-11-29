"""#261 follow-up: note 123's E3 band cases (E3band1/2 x kappa_L = 10/20): per step, max|u - U| and the viscous
solves that miss their tolerance. Growth readings fixed before running: the first step where max|u - U| exceeds
1e-9, 1e-8 (the free stream's pass level), 1e-6, 1e-3 (all four reported).
    PYTHONPATH=<tree> python e3_series.py <E3band1|E3band2> <kappa> <out.json>   (cwd = tree)"""
import importlib, json, math, os, subprocess, sys, warnings
sys.path.insert(0, os.getcwd())
os.environ.setdefault("OMP_NUM_THREADS", "1")
warnings.filterwarnings("ignore")
import numpy as np
_v = importlib.import_module("basilisk_cupy.linear.viscosity")
from basilisk_cupy.linear.multigrid import NITERMAX
from basilisk_cupy.time.basilisk_centered import CenteredNS

U = (1.0, 0.37)
cur, series = {"solves": 0, "bad": 0, "resid": 0.0, "over": 0.0, "cycles": 0}, []
orig = _v.mg_solve
def solve(*a, **k):
    s = orig(*a, **k)
    cur["solves"] += 1
    cur["cycles"] = max(cur["cycles"], s.i)
    ok = math.isfinite(s.resa) and s.resa <= s.tolerance
    cur["bad"] += not ok
    r = s.resa if math.isfinite(s.resa) else float("inf")
    cur["resid"], cur["over"] = max(cur["resid"], r), max(cur["over"], r / s.tolerance)
    return s
_v.mg_solve = solve
_step = CenteredNS.step
def step(self, *a, **k):
    cur.update(solves=0, bad=0, resid=0.0, over=0.0, cycles=0)
    out = _step(self, *a, **k)
    err = max(float(np.abs(np.asarray(self.u[i].interior) - U[i]).max()) for i in range(2))
    series.append(dict(cur, step=self.clock.i, t=float(self.clock.t), err=err))
    return out
CenteredNS.step = step

from cases.r0_trials import kappa_drop
name, kappa = sys.argv[1], float(sys.argv[2])
r = kappa_drop(name, kappa)
first = lambda cond: next((x["step"] for x in series if cond(x)), None)
bad = [x["step"] for x in series if x["bad"]]
fb = bad[0] if bad else None
summary = {"conf": name, "kappa": kappa, "steps": r["steps"], "max_err": r["max_err"],
           "commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip(),
           "solves": sum(x["solves"] for x in series), "unconverged_solves": sum(x["bad"] for x in series),
           "unconverged_steps": len(bad), "first_unconverged_step": fb, "last_unconverged_step": bad[-1] if bad else None,
           "max_resid_over_tol": max(x["over"] for x in series),
           "first_step_err_over": {t: first(lambda x, v=float(t): x["err"] > v) for t in ("1e-9", "1e-8", "1e-6", "1e-3")},
           "err_before_first_unconverged": max((x["err"] for x in series if fb and x["step"] < fb), default=None)}
json.dump({"summary": summary, "series": series}, open(sys.argv[3], "w"))
print(json.dumps(summary))
