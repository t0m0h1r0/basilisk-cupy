"""E: PR 314 — the reading tables on inputs the design speaks about, and on unusable / non-finite data."""
import json, math, os, sys, tempfile
import numpy as np
sys.path.insert(0, ".")
from cases import r0t_v1_c_read as R
g = lambda cls: {"max": {"class": cls, "readable": cls != "unreadable", "r_T": {"T2*": 3.9, "T1*": 2.2, "T12*": 2.8, "unreadable": 3.9}[cls]}}
rh = lambda a, b: {"num": {"max": a}, "den": {"max": b}}
c3 = lambda r, n: {"r_prime": r, "n_over_d_den": n}
print("== table (A)")
for label, args in (("(A-1) shape (control)", (g("T2*"), rh(.05, .1), c3(2.39, .001), 2.385)),
                    ("c1 and c2 in the (A-1) shape, only c3 in the (A-2) shape", (g("T2*"), rh(.05, .1), c3(3.8, .5), 2.385)),
                    ("c1 unreadable, c3 in the (A-2) shape", (g("unreadable"), rh(.05, .1), c3(3.8, .5), 2.385)),
                    ("rho of the denominator is NaN", (g("T2*"), rh(.05, float("nan")), c3(2.39, .001), 2.385))):
    print("  %-58s -> %s" % (label, R.table_a(*args)[:70]))
print("== table (B)")
x = {"max": {"readable": True, "r_T": 3.9}}
for label, args in (("(B-1) shape (control)", (x, rh(.05, .1), 48.0)), ("rho of the denominator is NaN", (x, rh(.05, float("nan")), 48.0)),
                    ("the coarse grid's runs absent (rho None)", (x, {"num": None, "den": None}, 48.0))):
    print("  %-58s -> %s" % (label, R.table_b(*args)[:70]))
print("== the strict runs (c3) unconverged at 1/100 and rerun at 1/10 (design 17.2: use 1/10)")
d = tempfile.mkdtemp(); R.FIELDS = d
rng = np.random.default_rng(0); base = rng.standard_normal((2, 64, 64))
def put(case, nu, n, cfl, t, a, **extra):
    np.savez(os.path.join(d, R._key(R.kw_of(case, nu, n, cfl, **extra)).replace("|", "_").replace("=", "-") + ".npz"), **{"t%g" % t: a})
for scale, amp in ((0.01, 5.0), (0.1, 1.0)):          # 1/100 (unconverged, wrong) and 1/10 (the rerun)
    for k, c in enumerate((0.125, 0.0625, 0.03125)):
        put("mix", 0.1, 64, c, 0.125, base * amp * 4.0 ** -k, tol_scale=scale)
for k, c in enumerate((0.125, 0.0625, 0.03125)):
    put("mix", 0.1, 64, c, 0.125, base * 2.39 ** -k)
r = R.c3(0.1, 0.125, 0.125)
print("  c3 uses tol_scale", r["tol_scale"], "(the reader does not look at the runs' usable flag)")
