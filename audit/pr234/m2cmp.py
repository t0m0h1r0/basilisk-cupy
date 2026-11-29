"""監修：#198 の候補 (a)（cases/r0_198.candidate_a、PR #234）を、監修の M2 の配置（y も周期の帯、密度比 1000）で。
V = 0.1（面を横切って動く。現行は t = 2.8 で崩れた）と V = 0（面の上で静止。現行は直ちに崩れる）。
usage: PYTHONPATH=. python audit/pr234/m2a.py V T"""
import sys, math, warnings
import numpy as np
warnings.filterwarnings("ignore")
import basilisk_cupy.time.basilisk_centered as bcm
import basilisk_cupy.time.stepping as st
from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
from basilisk_cupy.time.basilisk_centered import CenteredNS
from cases import r0_parts as P
from cases.r0_198 import candidate_a

V, T = float(sys.argv[1]), float(sys.argv[2])
bcm.timestep = st.timestep = lambda uf, dtmax, cfl, clock: dtmax      # fixed dt, as in the audit's M2 (#220)
n, h = 32, 1.0 / 32
rho = (1.0, 1e-3)
grid = CartesianGrid((n, n))
ns = CenteredNS(grid, periodic=(0, 1), tolerance=1e-10, mu=1.0)
ns.DT = 0.1 / n
xc = (np.arange(n) + 0.5) * h
top, bot = 0.75 + 1e-9 * np.cos(2 * math.pi * 8 * xc), 0.25
yb = np.arange(n) * h
f0 = np.clip((np.minimum(yb[None, :] + h, top[:, None]) - np.maximum(yb[None, :], bot)) / h, 0.0, 1.0)
tp = P.two_phase(ns, CellField.from_interior(grid, f0.copy(), BoundaryConditions.periodic(2)), rho, (1.0, 1.0 / 55.0), {"tolerance": 1e-10})
ns.a_is_constant = False


def force(s):
    s.a[0] = s.a[0] + 1.0 * s.alpha[0] - 1.0 / (0.5 * (rho[0] + rho[1]))


ns.on("acceleration", force)
if len(sys.argv) <= 3: candidate_a(ns, tp)
ns.u[1].interior = V + 0.0 * f0
ns.start(events=[T])
i = 0
while ns.clock.t < T - 1e-12:
    ns.step()
    i += 1
    if i % 50 == 0 or i <= 2 or i % 100 in (99, 1):
        u, v, f = np.asarray(ns.u[0].interior), np.asarray(ns.u[1].interior), np.asarray(tp.f.interior)
        dev = max(float(np.abs(u - u.mean(0)).max()), float(np.abs(v - v.mean(0)).max()))
        spec = np.abs(np.fft.rfft(f, axis=0)) * 2 / n
        print("V=%.1f step %d t %.3f xdev %.2e f5-8 %.2e umax %.2f mg %d %d" % (V, i, ns.clock.t, dev, spec[5:9].max(), np.abs(u).max(), ns.mgp.i, ns.mgu.i), flush=True)
        if not np.isfinite(dev) or dev > 1.0:
            print("STOP", flush=True)
            break
print("done", flush=True)
