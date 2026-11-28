"""監修：蓋が動く箱の定常解の、時間刻みへの依存。定常の厳密な離散解は Δt によらないので、CFL を下げたときの差が時間の誤差。
usage: PYTHONPATH=. python audit/pr227/cavity.py"""
import os, sys, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
import multiprocessing as mp
import numpy as np
warnings.filterwarnings("ignore")


def job(a):
    warnings.filterwarnings("ignore")
    name, nu, n, cfl, T = a
    from cases.r0_time179 import scheme
    from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
    from basilisk_cupy.boundary import Dirichlet, Neumann
    from basilisk_cupy.interface.two_phase import TwoPhase
    from basilisk_cupy.time.basilisk_centered import CenteredNS
    h = 1.0 / n
    with scheme(name, {}):
        grid = CartesianGrid((n, n))
        bc = BoundaryConditions()
        ns = CenteredNS(grid, uf_normal={w: 0.0 for w in ("left", "right", "bottom", "top")},
                        tangential={"left": Dirichlet(0.0), "right": Dirichlet(0.0), "bottom": Dirichlet(0.0),
                                    "top": Dirichlet(1.0)}, tolerance=1e-10, mu=nu)
        for ax in (0, 1):
            for side in (0, 1):
                bc.set((ax, side), Neumann(0.0))
        TwoPhase(ns, CellField.from_interior(grid, np.zeros((n, n)), bc), rho1=1.0, rho2=1.0, mu1=nu, mu2=nu, conserving=True)
        ns.cfl = 0.8
        ns.DT = cfl * h          # fixed dt (the lid speed is 1)
        ns.start(events=[T])
        prev, ch = None, 0.0
        while ns.clock.t < T - 1e-12:
            ns.step()
        u = np.array(ns.u[0].interior)
        ns.step()
        ch = float(np.abs(np.asarray(ns.u[0].interior) - u).max() / ns.clock.dt)
    np.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cav_%s_%g_%g.npy' % (name, nu, cfl)), u)
    return a, u, ch


if __name__ == "__main__":
    J = [(nm, nu, 32, c, T) for nu, T in ((4.0, 0.5), (0.1, 3.0)) for nm in ("v2i", "d1", "c") for c in (0.5, 0.25, 0.125, 0.0625, 0.015625)]
    with mp.get_context("spawn").Pool(10, maxtasksperchild=1) as pool:
        out = {a: (u, ch) for a, u, ch in pool.map(job, J, chunksize=1)}
    for nu, T in ((4.0, 0.5), (0.1, 3.0)):
        a, b = out[("v2i", nu, 32, 0.015625, T)][0], out[("d1", nu, 32, 0.015625, T)][0]
        ref = a
        print("nu %g N=32 steady (t = %g): the two schemes at CFL 1/64 differ by %.2e (max)" % (nu, T, np.abs(a - b).max()))
        for nm in ("v2i", "d1"):
            e = [np.abs(out[(nm, nu, 32, c, T)][0] - ref).max() for c in (0.5, 0.25, 0.125, 0.0625)]
            print("   %-4s max |u - ref| at CFL 0.5/0.25/0.125/0.0625: %s  | du/dt left %.1e" % (
                nm, " ".join("%.2e" % x for x in e), out[(nm, nu, 32, 0.5, T)][1]))
