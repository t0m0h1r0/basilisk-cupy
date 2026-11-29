"""監修：上の発散の切り分け。粘度比・密度比・保存形か・多重格子の反復と残差。N = 16、界面はセルの中央、3 ステップ。
usage: PYTHONPATH=. OMP_NUM_THREADS=1 python audit/r10_visc1/split.py"""
import warnings

import numpy as np

from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
from basilisk_cupy.boundary import Dirichlet, Neumann, Periodic
from basilisk_cupy.interface.two_phase import TwoPhase
from basilisk_cupy.time.basilisk_centered import CenteredNS

warnings.filterwarnings("ignore")


def run(drat=1000.0, vrat=1.0, conserving=True, tol=1e-10, off=0.5, mu1=1.0, force=True, n=16):
    h = 1.0 / n
    grid = CartesianGrid((n, n))
    ns = CenteredNS(grid, periodic=(0,), uf_normal={"bottom": 0.0, "top": 0.0},
                    tangential={"bottom": Dirichlet(0.0), "top": Dirichlet(0.0)}, tolerance=tol, mu=mu1)
    ns.DT = 0.5 * h
    bc = BoundaryConditions()
    for side in (0, 1):
        bc.set((0, side), Periodic())
        bc.set((1, side), Neumann(0.0))
    f0 = np.tile(np.clip((0.5 + off * h - np.arange(n) * h) / h, 0.0, 1.0), (n, 1))
    TwoPhase(ns, CellField.from_interior(grid, f0, bc), rho1=1.0, rho2=1.0 / drat, mu1=mu1, mu2=mu1 / vrat,
             conserving=conserving)
    if force:
        ns.a_is_constant = False
        ns.on("acceleration", lambda s: s.a.__setitem__(0, s.a[0] + s.alpha[0]))
    ns.start(events=[])
    out = []
    for _ in range(3):
        ns.step()
        mgu = ns.mgu
        out.append("|u| %.1e (visc iter %s resa %.1e, p iter %s resa %.1e)" %
                   (float(np.abs(np.asarray(ns.u[0].interior)).max()), getattr(mgu, "i", "?"),
                    float(getattr(mgu, "resa", float("nan"))), getattr(ns.mgp, "i", "?"),
                    float(getattr(ns.mgp, "resa", float("nan")))))
        if float(np.abs(np.asarray(ns.u[0].interior)).max()) > 1e3:
            break
    return out


for kw in (dict(), dict(vrat=1.001), dict(vrat=2.0), dict(vrat=10.0), dict(drat=100.0), dict(drat=10.0),
           dict(conserving=False), dict(force=False), dict(mu1=1e-2), dict(off=0.0), dict(tol=1e-6)):
    print(kw or "base (1000, 1, centre)", flush=True)
    for line in run(**kw):
        print("     " + line, flush=True)
