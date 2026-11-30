"""E: design/319 10.13 A2-i on the prototype: mean change of one application to random fields of size 1 (10 draws),
against N eps x max|input| and N eps x max|output|."""
import sys, os
sys.path.insert(0, os.getcwd())
import numpy as np
from prototypes.mac_v1.mac import Grid
eps = 2.2e-16
for n in (64, 128):
    g = Grid(n, True); rng = np.random.default_rng(0)
    out = {}
    for k in range(10):
        u, v, p = (rng.uniform(-1, 1, (n, n)) for _ in range(3))
        def rec(name, val, vin, vout):
            m, i, o = out.get(name, (0.0, 0.0, 0.0))
            out[name] = (max(m, val), max(i, val / (n * eps * vin)), max(o, val / (n * eps * vout)))
        gx, gy = g.grad(p); rec("a grad", max(abs(gx.mean()), abs(gy.mean())), np.abs(p).max(), max(np.abs(gx).max(), np.abs(gy).max()))
        lu, lv = g.lap(u, v); rec("b viscous", max(abs(lu.mean()), abs(lv.mean())), 1.0, max(np.abs(lu).max(), np.abs(lv).max()))
        au, av = g.advect(u, v); rec("c transport", max(abs(au.mean()), abs(av.mean())), 1.0, max(np.abs(au).max(), np.abs(av).max()))
        pu, pv, _ = g.project(u, v); rec("d projection", max(abs(pu.mean() - u.mean()), abs(pv.mean() - v.mean())), 1.0, max(np.abs(pu).max(), np.abs(pv).max()))
        for tag, dt, nu in (("dt=1/512 nu=.05", 1 / 512, 0.05), ("dt=1/8192 nu=.01", 1 / 8192, 0.01), ("stiff nu=1 dt=1/512", 1 / 512, 1.0)):
            a, c = 1 / (0.29 * dt), nu
            x, y = g.helmholtz(u, v, a, c)
            rec("e Helmholtz " + tag, max(abs(a * x.mean() - u.mean()), abs(a * y.mean() - v.mean())), 1.0, a * max(np.abs(x).max(), np.abs(y).max()))
    for name, (m, i, o) in out.items():
        print("N %3d %-34s |mean change| %.2e  / (N eps max|in|) %8.2f   / (N eps max|out|) %.3f" % (n, name, m, i, o))
