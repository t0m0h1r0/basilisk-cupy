"""E: further probes of the 4th edition reader (c51d5bd)."""
import sys, importlib.util, numpy as np
sp = importlib.util.spec_from_file_location("r", sys.argv[1]); R = importlib.util.module_from_spec(sp); sp.loader.exec_module(R)
def run(s, k): return R.synthetic(0.0, s, k)
def show(name, r1, r2, n0=1e-11):
    try: v = R.verdict(r1, r2, n0)[0]
    except Exception as e: v = "EXCEPTION " + type(e).__name__
    print("%-62s -> %s" % (name, v))
a, b = run(1e-9, 1), run(1e-8, 2)
for name, mask in (("a hole in t in (3, 5.5) (records missing)", lambda t: (t <= 3) | (t >= 5.5)),
                   ("a hole in one interval only, t in (6.05, 6.95)", lambda t: (t <= 6.05) | (t >= 6.95)),
                   ("only the first and last samples after t = 1", lambda t: (t <= 1) | (t >= 7.999))):
    show(name, tuple(x[mask(a[0])] for x in a), b)
c = 8.0 * (1 - 1e-6); show("one run ends at t = 7.999992", tuple(x[a[0] <= c] for x in a), b)
show("empty run", (np.array([]),) * 3, b)
