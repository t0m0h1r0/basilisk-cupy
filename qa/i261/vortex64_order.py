"""#261 (a): note 122's viscous vortex (full, N = 64): the step where the total momentum's change first exceeds the
pass level 1e-9, against the steps with solves above tolerance. cwd = tree, PYTHONPATH=."""
import importlib, json, math, os, sys, warnings
sys.path.insert(0, os.getcwd()); warnings.filterwarnings("ignore")
import numpy as np
from basilisk_cupy.time.basilisk_centered import CenteredNS
from basilisk_cupy.interface import two_phase
mods = {k: importlib.import_module("basilisk_cupy.linear." + k) for k in ("viscosity", "poisson")}
step_no, bad, tp, hist = [0], {"viscosity": [], "poisson": []}, [], []
for name, m in mods.items():
    def wrap(orig, name):
        def solve(*a, **k):
            s = orig(*a, **k)
            if not s.resa <= s.tolerance: bad[name].append(step_no[0])
            return s
        return solve
    m.mg_solve = wrap(m.mg_solve, name)
init, step = two_phase.TwoPhase.__init__, CenteredNS.step
two_phase.TwoPhase.__init__ = lambda self, *a, **k: (init(self, *a, **k), tp.append(self))[0]
def st(self, *a, **k):
    step_no[0] = self.clock.i + 1
    t = tp[-1]
    def mom():
        f = np.asarray(t.f.interior); rho = f * (t.rho1 - t.rho2) + t.rho2
        return np.array([(rho * np.asarray(self.u[i].interior)).sum() for i in range(2)])
    if not hist: hist.append(mom())
    r = step(self, *a, **k)
    hist.append(mom())
    return r
CenteredNS.step = st
from cases.r0_combined import _job
r = _job(("vortex", "full", dict(n=64, mu=(1e-2, 1e-2 / 55.0))))
d = [float(np.hypot(*(m - hist[0])) / np.hypot(*hist[0])) for m in hist[1:]]
first = {v: next((i + 1 for i, x in enumerate(d) if x > float(v)), None) for v in ("1e-9", "1e-6", "1e-3", "1e-1")}
print(json.dumps({"momentum_change": r["momentum_change"], "max_E": max(d), "first_step_over": first,
                  "viscous_unconverged_steps": bad["viscosity"], "pressure_unconverged_steps": bad["poisson"],
                  "change_at_step_before_first_unconverged": d[min(bad["viscosity"] + bad["poisson"]) - 2]}))
