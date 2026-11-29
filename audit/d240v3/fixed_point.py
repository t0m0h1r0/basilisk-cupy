"""監修：design/checks/240_steady_projection の定常解が、ライブラリの 1 ステップ（stokes=True、蓋が動く箱）の不動点かを調べる。
模型の (u, v, p) を初期値にして、現行の分割と連成（収束まで）を 1 ステップ進め、速度の変化 / Δt を出す。
比較として、Δt の違う模型の解（CFL 1/64）を初期値にした場合の変化も出す（不動点でなければ、この大きさになる）。
  PYTHONPATH=. OMP_NUM_THREADS=1 python audit/d240v3/fixed_point.py <模型の解の npz>"""
import sys
import warnings

import numpy as np

from basilisk_cupy.boundary import Dirichlet
from basilisk_cupy.grid.cartesian import CartesianGrid
from basilisk_cupy.time.basilisk_centered import CenteredNS

warnings.filterwarnings("ignore")
D = np.load(sys.argv[1])


def one(n, nu, cfl, init_cfl, coupled):
    h = 1.0 / n
    grid = CartesianGrid((n, n))
    walls = ("left", "right", "bottom", "top")
    kw = dict(coupled_iterations=500, coupled_tolerance=1e-11, coupled_criterion="residual", coupled_anderson=5) if coupled else {}
    ns = CenteredNS(grid, uf_normal={w: 0.0 for w in walls},
                    tangential={"left": Dirichlet(0.0), "right": Dirichlet(0.0), "bottom": Dirichlet(0.0),
                                "top": Dirichlet(lambda X, Y: 16.0 * X ** 2 * (1.0 - X) ** 2)},
                    tolerance=1e-12, mu=nu, stokes=True, **kw)
    ns.DT = cfl * h
    key = "%g_%d_%g" % (nu, n, init_cfl)
    ns.u[0].interior = D["u_" + key]
    ns.u[1].interior = D["v_" + key]
    ns.u.fill_ghosts()
    ns.p.interior = D["p_" + key]
    ns.p.fill_ghosts()
    ns.start(events=[])
    u0 = np.array(ns.u[0].interior, copy=True)
    ns.step()
    return float(np.abs(np.asarray(ns.u[0].interior) - u0).max()), float(ns.clock.dt) / h


for n in (32, 64):
    for nu in (0.1, 4.0):
        for cfl in (0.5, 0.125):
            out = []
            for coupled in (False, True):
                same, c = one(n, nu, cfl, cfl, coupled)
                other, _ = one(n, nu, cfl, 1.0 / 64, coupled)
                out.append("%s: |du| %.1e (from the CFL-1/64 solution: %.1e)" % ("coupled" if coupled else "current", same, other))
            diff = float(np.abs(D["u_%g_%d_%g" % (nu, n, cfl)] - D["u_%g_%d_%g" % (nu, n, 1 / 64)]).max())
            print("N %d nu %-4g CFL %-6g (used %.3g; model u(CFL) - u(1/64) max %.1e)  %s" % (n, nu, cfl, c, diff, " | ".join(out)),
                  flush=True)
