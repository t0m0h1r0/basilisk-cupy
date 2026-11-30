"""E: (1) does one constant field survive the Helmholtz solve of the implicit stages?  (2) A1/A2 reading with a
diverged / absent run.  No main-measurement run is made."""
import sys, os
sys.path.insert(0, os.getcwd())
import numpy as np
from prototypes.mac_v1.mac import Grid
from prototypes.mac_v1 import v1
for n in (64, 128):
    g = Grid(n, True)
    tau, nu = 1 / 8192 * 0.29, 0.05
    u = np.ones((n, n)); v = 0.37 * np.ones((n, n))
    a, b = g.helmholtz(u / tau, v / tau, 1 / tau, nu)
    print("N", n, "relative change of the mean by one Helmholtz solve of a constant field: u %.1e v %.1e" % (a.mean() - 1, b.mean() / 0.37 - 1))
    x, y = u.copy(), v.copy()
    for k in range(1000):
        x, y = g.helmholtz(x / tau, y / tau, 1 / tau, nu)
    print("      after 1000 solves: u %.1e v %.1e" % (x.mean() - 1, y.mean() / 0.37 - 1))
ok = {"steps": 1, "divergence_max": 1e-13, "momentum_change": 1e-15}
print("A, all fine        ", v1.a_rows({"a": ok, "b": ok}))
print("A, one diverged    ", v1.a_rows({"a": ok, "b": {"error": "diverged at step 3"}}))
print("A, only one of the planned runs present", v1.a_rows({"a": ok}))
print("conclusion on an empty row list:", {k: v["reading"] for k, v in v1.conclusion([], {}).items()})
