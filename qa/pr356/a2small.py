"""E: A2 bookkeeping on an off-list periodic run (not one of the planned 222), and A2-i as implemented."""
import sys, os, tempfile
sys.path.insert(0, os.getcwd())
from prototypes.mac_v1 import controls as K, v1
K.FIELDS = tempfile.mkdtemp()
for n, steps_dt in ((32, 1 / 256), (32, 1 / 1024)):
    j = dict(key="probe|C|nu=0.02|n=%d|dt=1/%d" % (n, round(1 / steps_dt)), conf="C", flow="mix", nu=0.02, n=n, dt=steps_dt, times=(0.125,), tol=1e-12, kw=dict(v1.S1))
    r = K.run_job(j)
    print(j["key"], "steps", r["steps"], "helmholtz/step", r["helmholtz_solves"] / r["steps"], "delta_final %.1e max %.1e" % (r["a2_delta_final"], r["a2_delta_max"]), "A2-ii ratio max %.3f" % r["a2_ii_ratio_max"], "per solve %.1e" % (r["a2_delta_final"] / r["helmholtz_solves"]))
x = v1.a2_i_reading(v1.a2_i())
print("A2-i rows", len(x["rows"]), "over", len(x["over"]), "worst ratio %.1e" % x["worst_ratio"], sorted({r["item"] for r in x["rows"]}))
