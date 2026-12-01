"""#372 (audit, docs/notes/159): continuity of the PLIC face fraction used by A_T. Needs prototypes/mac_v3 of the branch
mac-v3 at a11452e (not on main). Run in that tree: PYTHONPATH=. python 372_face_fraction_jumps.py"""
import numpy as np
from prototypes.mac_v3.advect3 import face_fraction
from prototypes.mac_v3.y0 import initial_fraction
from prototypes.mac_v2.tp import TwoPhaseGrid

for n, pair in [(m, q) for m in (32, 64) for q in ("diag", "morph", "slab")]:
    g = TwoPhaseGrid(n, "periodic", rho=(1000.0, 1.0), mu=(0.0, 0.0))
    fa = initial_fraction(n, "drop", refine=32)
    fb = np.roll(np.roll(fa, 1, 0), 1, 1)
    if pair == "morph":
        fb = initial_fraction(n, (1, 2), refine=32)
    if pair == "slab":                                       # a face-parallel slab moving one cell in x
        fa = np.zeros((n, n)); fa[: n // 2] = 1.0; fb = np.roll(fa, 1, 0)
    vel = np.ones((n, n))
    def cf(s, axis):
        return face_fraction(g, (1 - s) * fa + s * fb, vel, axis)
    for axis in (0, 1):
        ss = np.linspace(0, 1, 2001)
        prev = cf(ss[0], axis); cands = []
        for a, b in zip(ss, ss[1:]):
            cur = cf(b, axis); d = np.abs(cur - prev)
            for idx in zip(*np.nonzero(d > 0.05)):
                cands.append((d[idx], a, b, idx))
            prev = cur
        cands.sort(reverse=True, key=lambda c: c[0])
        res = []
        for _, a, b, idx in cands[:200]:
            lo, hi = a, b; vlo = cf(lo, axis)[idx]; vhi = cf(hi, axis)[idx]
            for _ in range(40):
                m = 0.5 * (lo + hi); vm = cf(m, axis)[idx]
                if abs(vm - vlo) > abs(vhi - vm): hi, vhi = m, vm
                else: lo, vlo = m, vm
            fl = ((1 - lo) * fa + lo * fb)[idx[0] - (1 if axis == 0 else 0), idx[1] - (1 if axis == 1 else 0)]
            res.append((abs(vhi - vlo), hi - lo, fl))
        jumps = [r for r in res if r[0] > 1e-3]
        pure = [r for r in jumps if r[2] < 1e-6 or r[2] > 1 - 1e-6]
        print(f"{pair:5s} n={n} axis={axis}: candidates={len(cands)} true jumps (interval 1e-15) among top {len(res)}: {len(jumps)}"
              f" max jump={max([r[0] for r in jumps], default=0):.2f}; of them at an upwind cell empty/full: {len(pure)}")
