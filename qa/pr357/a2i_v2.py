"""E: design/319 10.13 (2nd edition, 0a3e0a0) A2-i exactly as defined: ratio of the mean change to N eps max|reference|;
and a deliberately non-conservative operator must exceed it."""
import sys, os
sys.path.insert(0, os.getcwd())
import numpy as np
from prototypes.mac_v1.mac import Grid
eps = 2.2e-16; gam = 1 - 1 / 2**0.5
mx = lambda *a: max(np.abs(x).max() for x in a)
mn = lambda a, b: max(abs(a.mean()), abs(b.mean()))
for seed in (0, 1, 2):
    for n in (64, 128):
        g = Grid(n, True); rng = np.random.default_rng(seed); w = {}
        r = lambda: rng.uniform(-1, 1, (n, n))
        for k in range(10):
            def rec(name, val, ref): w[name] = max(w.get(name, 0), val / (n * eps * ref))
            gx, gy = g.grad(r()); rec("a", mn(gx, gy), mx(gx, gy))
            lu, lv = g.lap(r(), r()); rec("b", mn(lu, lv), mx(lu, lv))
            cu, cv, _ = g.project(r(), r()); s = mx(cu, cv); cu, cv = cu / s, cv / s
            au, av = g.advect(r(), r(), cu, cv); rec("c", mn(au, av), mx(au, av))
            u, v = r(), r(); pu, pv, _ = g.project(u, v); rec("d", max(abs(pu.mean() - u.mean()), abs(pv.mean() - v.mean())), mx(u, v))
            for dt in (1 / 512, 1 / 8192):
                for nu in (0.01, 0.05):
                    a = 1 / (gam * dt); bu, bv = r(), r(); x, y = g.helmholtz(bu, bv, a, nu)
                    rec("e", max(abs(a * x.mean() - bu.mean()), abs(a * y.mean() - bv.mean())), mx(bu, bv))
        print("seed %d N %3d  ratio to the bound: %s" % (seed, n, "  ".join("(%s) %.1e" % kv for kv in sorted(w.items()))))
    # a non-conservative variant of the transport: the carrier not projected (the u x div term stays)
    n = 128; g = Grid(n, True); rng = np.random.default_rng(seed); r = lambda: rng.uniform(-1, 1, (n, n))
    au, av = g.advect(r(), r(), r(), r())
    print("seed %d non-solenoidal carrier: ratio %.1e (must exceed 1)" % (seed, mn(au, av) / (n * eps * mx(au, av))))
