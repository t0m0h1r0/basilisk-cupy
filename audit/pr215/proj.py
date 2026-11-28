"""監修 #215 第 2 段：せん断波の厳密なセル平均に、ライブラリの近似射影を掛けると何が変わるか。圧力が一定の厳密解でも、
斜めの波の補間した面の速度は離散の発散が 0 でない。(1) 射影の補正の大きさ（1 回、固定点）、(2) ソルバーの計算の中の圧力勾配。
usage: PYTHONPATH=. python audit/pr215/proj.py"""
import warnings
import numpy as np
warnings.filterwarnings("ignore")
from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
from basilisk_cupy.interface.two_phase import TwoPhase
from basilisk_cupy.time.basilisk_centered import CenteredNS
from cases.r0_time179 import _wave_cells, scheme


def one(kind, n, repeat):
    grid = CartesianGrid((n, n))
    ns = CenteredNS(grid, periodic=(0, 1), tolerance=1e-12)
    u0, v0 = _wave_cells(kind, n, 0.0)
    ns.u[0].interior, ns.u[1].interior = u0, v0
    ns.start()
    uf = ns.face_velocity()
    from basilisk_cupy.projection.approximate import project
    div = float(np.abs(ns.ops.div_f(uf, periodic=(0, 1))).max())
    for _ in range(repeat):          # the approximate projection applied to the cells: u <- u + C(-grad p)
        uf = ns.face_velocity()
        project(uf, ns.p, ns.alpha, 1.0, ops=ns.ops, nrelax=4, tolerance=1e-12)
        for ax in range(2):
            ns.a[ax] = 0.0
        ns.centered_gradient()
        ns.correction(1.0)
    du = np.hypot(ns.u[0].interior - u0, ns.u[1].interior - v0)
    return div, float(np.sqrt((du * du).mean())), float(du.max())


for kind in ("axis", "oblique"):
    for rep in (1, 20, 200):
        r = [one(kind, n, rep) for n in (64, 128)]
        print("%-8s projections %3d: face div of exact cells %.2e / %.2e | change of the cells L2 %.3e / %.3e (ratio %.2f)  max %.3e / %.3e"
              % (kind, rep, r[0][0], r[1][0], r[0][1], r[1][1], r[0][1] / max(r[1][1], 1e-300), r[0][2], r[1][2]), flush=True)

for kind in ("axis", "oblique"):       # the pressure gradient inside the run (d1, ccd2, CFL 0.5)
    for n in (64, 128):
        with scheme("d1", {}, gradient="ccd2"):
            grid = CartesianGrid((n, n))
            ns = CenteredNS(grid, periodic=(0, 1), tolerance=1e-10)
            TwoPhase(ns, CellField.from_interior(grid, np.zeros((n, n)), BoundaryConditions.periodic(2)), rho1=1.0,
                     rho2=1.0, conserving=True)
            ns.cfl = 0.5
            u0, v0 = _wave_cells(kind, n, 0.0)
            ns.u[0].interior, ns.u[1].interior = u0, v0
            ns.start(events=[0.5])
            while ns.clock.t < 0.5 - 1e-12:
                ns.step()
        g = np.hypot(ns.g[0].interior, ns.g[1].interior)
        ue, ve = _wave_cells(kind, n, 0.5)
        e = np.hypot(ns.u[0].interior - ue, ns.u[1].interior - ve)
        print("run %-8s N %3d: error L2 %.3e | at t = 0.5: |g| max %.2e" % (kind, n, np.sqrt((e * e).mean()), g.max()), flush=True)
