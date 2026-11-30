"""E: PR 308 — through seeded_loop: which reference each run gets, with a recording one()."""
import sys
sys.path.insert(0, ".")
import numpy as np
from cases import r0_eval_seeded as S
SOL = {"pressure": {"solves": 1, "unconverged": 0, "nonfinite": 0}}
calls = []
def one(eps, ref, tol_scale=1.0):
    calls.append((eps, tol_scale, None if ref is None else ref[2] if len(ref) > 2 else "?"))
    t = np.linspace(0, 20, 2001)
    y = eps * (1 + (50 if eps == 1e-12 and tol_scale == 1.0 else 0) * (t > 1))
    iv = [float(y[(t > 2.5 * k) & (t <= 2.5 * (k + 1))].max()) for k in range(8)]
    run = {"completion": {"reached": True, "nan": False}, "monitor": {}, "solves": SOL, "tolerance": 1e-10 * tol_scale,
           "probe": {"eps": eps, "eps1": eps or None, "eps1_q": {"speed": eps}, "seed": S.SEED if eps else None,
                     "eps1_ref": None if ref is None else ref[2], "intervals": {"speed": iv}, "window_max": {"speed": max(iv)}, "run_max": {"speed": max(iv)}}}
    return run, ("field", "um", ("Ut" if tol_scale != 1.0 else "U") if eps == 0 else None)
rec = {"seeded": True, "row": "R5", "quantities": ["speed"], "abs_quantities": ["speed"], "attempts": []}
S.seeded_loop(rec, one, ["speed"], ["speed"], 0.0, probe_s0=True, rule_e=True)
for c in calls: print("  eps %-8.0e tol x%-4g reference %s" % c)
