"""監修 #252 の条件 3′：同じ 1 回の粘性の求解を、許容誤差 1e-10・1e-11・1e-12・1e-13 で解き、停止した時の残差と、直接法の解
との差を出す（算術平均の粗い密度と、最小値）。系は audit/i252 の probe.py（N = 16、密度比 1000、2 ステップ目の入力）。
  PYTHONPATH=. python audit/i252b/tol_steps.py"""
import contextlib
import importlib.util
import io
import warnings

import numpy as np

from basilisk_cupy import FaceField
from basilisk_cupy.linear import viscosity as V
from basilisk_cupy.linear.multigrid import mg_solve

warnings.filterwarnings("ignore")
s = importlib.util.spec_from_file_location("c", "audit/i252/coarse_rho.py")
c = importlib.util.module_from_spec(s)
s.loader.exec_module(c)
p, it = c.p, c.it
CAP = []
orig_wrapped = p.ORIG


def grab(u, mu, rho, dt, **kw):
    CAP.append((u.copy(), [np.array(m, copy=True) for m in mu.components], np.array(rho, copy=True), dt))
    return orig_wrapped(u, mu, rho, dt, **kw)


p.BC.viscosity = grab
for name in ("viscosity ratio 55", "interface on a face"):
    CAP.clear()
    with contextlib.redirect_stdout(io.StringIO()):
        p.run(steps=3, **p.CASES[name])
    for step in (1, 2):
        u, mus, rho, dt = CAP[step]
        mu = FaceField(u.grid, mus, "mu")
        b = [np.array(x.interior, copy=True) for x in u]
        M, pr0, v = p.matrix(u, mu, rho, dt)
        x = np.linalg.solve(M, np.concatenate([y.ravel() for y in b]))
        for label, mean in (("arithmetic", None), ("minimum", c.MEANS["minimum"])):
            V.ViscosityProblem._coefficients = c.patched(mean)
            out = []
            for tol in (1e-10, 1e-11, 1e-12, 1e-13):
                w = u.copy()
                pr = V.ViscosityProblem(w, mu, rho.copy(), dt)
                st = mg_solve(list(w), [y.copy() for y in b], pr, tolerance=tol, warn=False)
                err = np.abs(np.concatenate([np.asarray(y.interior).ravel() for y in w]) - x).max()
                out.append("tol %.0e: it %3d resa %.1e err %.1e" % (tol, st.i, st.resa, err))
            V.ViscosityProblem._coefficients = c.ORIG
            print("%-20s step %d %-10s | %s | max|u| %.2g" % (name, step + 1, label, " | ".join(out), np.abs(x).max()), flush=True)
