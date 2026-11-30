"""E: A2-i (c) with a discretely divergence-free (projected) random field; (b) and (c) against both normalisations."""
import sys, os
sys.path.insert(0, os.getcwd())
import numpy as np
from prototypes.mac_v1.mac import Grid
eps = 2.2e-16
for n in (64, 128):
    g = Grid(n, True); rng = np.random.default_rng(0)
    worst = {}
    for k in range(10):
        u, v = (rng.uniform(-1, 1, (n, n)) for _ in range(2))
        pu, pv, _ = g.project(u, v)
        s = max(np.abs(pu).max(), np.abs(pv).max()); pu, pv = pu / s, pv / s
        for name, (a, b), vin in (("c transport, projected field", g.advect(pu, pv), 1.0), ("b viscous, uniform random", g.lap(u, v), 1.0)):
            m = max(abs(a.mean()), abs(b.mean())); o = max(np.abs(a).max(), np.abs(b).max())
            w = worst.get(name, (0, 0, 0))
            worst[name] = (max(w[0], m), max(w[1], m / (n * eps * vin)), max(w[2], m / (n * eps * o)))
    for name, (m, i, o) in worst.items():
        print("N %3d %-30s |mean| %.2e  / (N eps max|in|) %6.2f   / (N eps max|out|) %.4f" % (n, name, m, i, o))
