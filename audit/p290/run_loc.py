"""C audit of PR #290: where does the growing component live, and does it scale with eps?"""
import json, sys, os
import numpy as np
from cases import r0_178_p as P
from basilisk_cupy.backend import to_numpy
from basilisk_cupy.time import basilisk_centered as bcm

def main(form, n, eps, out, off):
    base = bcm.CenteredNS.step
    snaps = {}
    st = {"next": 1.0}
    def step(self, *a, **k):
        r = base(self, *a, **k)
        t = float(self.clock.t)
        if t >= st["next"] - 1e-9:
            u = [to_numpy(c.interior) for c in self.u.components]
            snaps[int(round(st["next"]))] = np.array(u)
            st["next"] += 1.0
        return r
    bcm.CenteredNS.step = step
    res = P.run(form, eps=eps, n=n, offset=off)
    bcm.CenteredNS.step = base
    np.savez_compressed(out + ".npz", **{str(k): v for k, v in snaps.items()})
    json.dump({k: res.get(k) for k in ("form", "n", "eps", "sigma", "verdict", "envelope", "eps1", "usable",
                                       "sigma_linear_range")}, open(out + ".json", "w"))

if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4], float(sys.argv[5]))
