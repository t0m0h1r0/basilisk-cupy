"""E: probes of design/checks/319_v2_reading.verdict beyond Q1."""
import sys, importlib.util, numpy as np
sp = importlib.util.spec_from_file_location("r", sys.argv[1]); R = importlib.util.module_from_spec(sp); sp.loader.exec_module(R)
def run(sigma, s, k): return list(R.synthetic(sigma, s, k))
def show(name, r1, r2, n0=1e-11):
    try: v = R.verdict(tuple(r1), tuple(r2), n0)[0]
    except Exception as e: v = "EXCEPTION " + type(e).__name__
    print("%-58s -> %s" % (name, v))
# volume-fraction change alone above the absolute limit
a, b = run(0.0, 1e-9, 1), run(0.0, 1e-8, 2); a[2] = a[2] + 5e-6
show("only df above 1e-6 (xu quiet)", a, b)
# NaN from mid-run / from the first interval (a diverged run)
for t0 in (4.0, 0.3):
    a, b = run(0.0, 1e-9, 1), run(0.0, 1e-8, 2); a[1] = a[1].copy(); a[1][a[0] > t0] = np.nan
    show("NaN after t = %g in one run" % t0, a, b)
# a run that stopped early (t up to 3 of 8)
a, b = run(0.0, 1e-9, 1), run(0.0, 1e-8, 2); k = a[0] <= 3.0; a = [x[k] for x in a]
show("one run ends at t = 3", a, b)
a, b = run(0.0, 1e-9, 1), run(0.0, 1e-8, 2); k = a[0] <= 7.2; a = [x[k] for x in a]
show("one run ends at t = 7.2", a, b)
# noise level above 1e-9: 12.5 says do not run / not confirmed
show("n0 = 5e-9 (above 1e-9), seeds 5e-7", run(0.0, 5e-7, 1), run(0.0, 5e-6, 2), n0=5e-9)
