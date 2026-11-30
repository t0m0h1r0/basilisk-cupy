"""E: discrete divergence of the perturbed initial state on the periodic grid (mix), per-node xi vs. identified nodes."""
import sys, os
sys.path.insert(0, os.getcwd())
import numpy as np
from prototypes.mac_v1.flows import Flow
from prototypes.mac_v1.mac import Grid
for n in (64, 128):
    g = Grid(n, True); fl = Flow("mix", g, 0.0)
    P0 = fl.psi(fl.X, fl.Y, 0.0) + 0.0 * fl.X
    for name in ("unperturbed", "independent xi at every node", "periodic copies share xi"):
        P = P0.copy()
        rng = np.random.default_rng(20261201)
        if name != "unperturbed":
            xi = rng.uniform(-1, 1, P.shape)
            if name.startswith("periodic"):
                xi[-1, :] = xi[0, :]; xi[:, -1] = xi[:, 0]
            P = P * (1 + 2.0**-50 * xi)
        u = ((P[:, 1:] - P[:, :-1]) / g.h + fl.boost[0])[:-1, :]
        v = (-(P[1:, :] - P[:-1, :]) / g.h + fl.boost[1])[:, :-1]
        d = np.abs(g.div(u, v))
        print("N", n, "%-30s max h|DU| %.2e  seam %.2e  inside %.2e" % (name, g.h * d.max(), g.h * max(d[-1].max(), d[:, -1].max()), g.h * d[:-1, :-1].max()), "|psi| max %.2f" % np.abs(P0).max())
