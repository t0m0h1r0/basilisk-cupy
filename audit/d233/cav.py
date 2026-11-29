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
    inc = name.endswith("inc")      # diagnostic only: the viscous stage takes the SAVED g (as the current scheme), not g_P
    with scheme(name[:-3] if inc else name, {}):
        grid = CartesianGrid((n, n))
        bc = BoundaryConditions()
        ns = CenteredNS(grid, uf_normal={w: 0.0 for w in ("left", "right", "bottom", "top")},
                        tangential={"left": Dirichlet(0.0), "right": Dirichlet(0.0), "bottom": Dirichlet(0.0),
                                    "top": Dirichlet(lambda X, Y: 16.0 * X ** 2 * (1.0 - X) ** 2)}, tolerance=1e-10, mu=nu)
        for ax in (0, 1):
            for side in (0, 1):
                bc.set((ax, side), Neumann(0.0))
        TwoPhase(ns, CellField.from_interior(grid, np.zeros((n, n)), bc), rho1=1.0, rho2=1.0, mu1=nu, mu2=nu, conserving=True)
        if inc:
            g0 = {}

            def cap(sv):
                g0["g"] = [c.interior.copy() for c in sv.g.components]

            def restore(sv):
                for c, x in zip(sv.g.components, g0["g"]):
                    c.interior = x
                sv.g.fill_ghosts()

            ns.on("set_dtmax", cap)
            ns.on("viscous_term", restore, after=True)
        ns.cfl = 0.8
        ns.DT = cfl * h          # fixed dt (the lid speed is 1)
        ns.start(events=[T])
        prev, ch = None, 0.0
        while ns.clock.t < T - 1e-12:
            ns.step()
        u = np.array(ns.u[0].interior)
        for _ in range(2):
            ns.step()
        ch = float(np.abs(np.asarray(ns.u[0].interior) - u).max() / (2 * ns.clock.dt))
    np.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'inc_%s_%g_%g.npy' % (name, nu, cfl)), u)
    return a, u, ch


if __name__ == "__main__":
    J = [(nm, nu, 32, c, T) for nu, T in ((4.0, 0.5), (0.1, 3.0)) for nm in ("d1inc", "v2iinc") for c in (0.5, 0.25, 0.125, 0.0625, 0.015625)]
    J.sort(key=lambda a: a[4] / a[3])
    with mp.get_context("spawn").Pool(12, maxtasksperchild=1) as pool:
        for a, u, ch in pool.imap_unordered(job, J, chunksize=1):
            print("done", a, "du/dt after T %.2e" % ch, flush=True)
