"""Audit (#372, work 2): the time error measured from the differences of solutions at different dt, on the box E-6.

Runs the two discretisations of split.py with fixed dt and saves the error fields (solution - exact) at t = 0.5, 1;
the difference of two error fields is the difference of the two solutions.

    python -I timeerr.py REPO run current|proto N 1/DT OUT.npz [NU]
"""
import importlib.util
import pathlib
import sys

import numpy as np

repo, mode = sys.argv[1], sys.argv[2]
assert mode == "run"
meth, n, inv, out = sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
nu = float(sys.argv[7]) if len(sys.argv) > 7 else 0.05
sys.argv = [sys.argv[0], repo]
spec = importlib.util.spec_from_file_location("sp", pathlib.Path(__file__).with_name("split.py"))
sp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sp)
run = sp.run_current if meth == "current" else sp.run_proto
o = run(n, nu, 1.0 / inv, (0.5, 1.0))
np.savez(out, **{"%s_t%g" % (c, t): e[k] for t, e in o.items() for k, c in enumerate("uv")})
