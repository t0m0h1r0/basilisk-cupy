"""監修 #248：GPU で、静止液滴（曲率の早い戻りと当てはめの経路）と、D1 の下限に達する帯を流し、場を保存する。
下限の警告は、rho_floor_hits を読まずに数える。 usage: PYTHONPATH=<ツリー> python cmp.py <out.npz>"""
import sys
import warnings

import numpy as np
import cupy as cp

from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
from basilisk_cupy.interface.fractions import fraction
from basilisk_cupy.interface.two_phase import TwoPhase
from basilisk_cupy.time.basilisk_centered import CenteredNS

out = {}
for n, R in ((64, 0.25), (24, 0.2), (16, 0.12)):
    g = CartesianGrid((n, n), backend="cupy")
    ns = CenteredNS(g, periodic=(0, 1), tolerance=1e-10, mu=1e-3)
    f0 = fraction(g, lambda x, y: R * R - (x - 0.5) ** 2 - (y - 0.5) ** 2, refine=8)
    tp = TwoPhase(ns, CellField.from_interior(g, cp.asarray(f0), BoundaryConditions.periodic(2)), rho1=1.0,
                  rho2=1e-3, mu1=1e-3, mu2=1e-3 / 55, conserving=True, conserving_consistent=True,
                  conserving_slope_limit=3.0)
    tp.add_surface_tension(1.0)
    ns.u[0].interior = 0.3 + 0.0 * ns.u[0].interior
    ns.start()
    for _ in range(30):
        ns.step()
    for name, a in (("u", ns.u[0]), ("v", ns.u[1]), ("f", tp.f), ("p", ns.p)):
        out["%d_%s" % (n, name)] = cp.asnumpy(a.interior)
    print("drop n=%d done, t=%.4f" % (n, ns.clock.t))
# floor case, 250 steps, never reading rho_floor_hits
n = 16
g = CartesianGrid((n, n), backend="cupy")
ns = CenteredNS(g, periodic=(0, 1), tolerance=1e-10)
f0 = np.zeros((n, n))
f0[4:8, :] = 1.0
f0[0, 0] = -0.01
tp = TwoPhase(ns, CellField.from_interior(g, cp.asarray(f0), BoundaryConditions.periodic(2)), rho1=1.0, rho2=1e-3,
              conserving=True, conserving_consistent=True, conserving_slope_limit=3.0)
ns.u[0].interior = 1.0 + 0.0 * ns.u[0].interior
ns.DT = 1e-4
with warnings.catch_warnings(record=True) as rec:
    warnings.simplefilter("always")
    ns.start()
    first = []
    for i in range(250):
        ns.step()
        w = sum("floor" in str(x.message) for x in rec)
        if len(first) < w:
            first += [i + 1] * (w - len(first))
print("rho_floor_hits total", tp.rho_floor_hits)
print("floor warnings (without reading) at steps:", first[:6], "total", len(first), "t=%.4f" % ns.clock.t)
np.savez(sys.argv[1], **out)
