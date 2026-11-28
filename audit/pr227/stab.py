"""監修 PR #227：V2-I の安定性を、A の E-2（周期、t = 0.5）の外で確かめる。単相、N = 64、CFL 0.5。
cavity：蓋が動く箱（4 辺が壁）。noise：周期、(1, 0.37) + 乱数の発散 0 でない場。momentum：周期、外力なしの総運動量。
usage: PYTHONPATH=. python audit/pr227/stab.py OUT.log"""
import os, sys, math, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
import multiprocessing as mp
import numpy as np
warnings.filterwarnings("ignore")


def job(a):
    warnings.filterwarnings("ignore")
    case, name, nu, steps = a
    from cases.r0_time179 import scheme
    from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
    from basilisk_cupy.boundary import Dirichlet, Neumann
    from basilisk_cupy.interface.two_phase import TwoPhase
    from basilisk_cupy.time.basilisk_centered import CenteredNS
    n, h = 64, 1.0 / 64
    rec = {}
    with scheme(name, rec):
        grid = CartesianGrid((n, n))
        bc = BoundaryConditions()
        if case == "cavity":
            ns = CenteredNS(grid, uf_normal={w: 0.0 for w in ("left", "right", "bottom", "top")},
                            tangential={"left": Dirichlet(0.0), "right": Dirichlet(0.0), "bottom": Dirichlet(0.0),
                                        "top": Dirichlet(1.0)}, tolerance=1e-10, mu=nu)
            for ax in (0, 1):
                for side in (0, 1):
                    bc.set((ax, side), Neumann(0.0))
        else:
            ns = CenteredNS(grid, periodic=(0, 1), tolerance=1e-10, mu=nu)
            bc = BoundaryConditions.periodic(2)
        TwoPhase(ns, CellField.from_interior(grid, np.zeros((n, n)), bc), rho1=1.0, rho2=1.0, mu1=nu, mu2=nu,
                 conserving=True)
        ns.cfl = 0.5
        ns.DT = 0.5 * h
        if case != "cavity":
            rng = np.random.default_rng(1)
            amp = 0.3
            ns.u[0].interior = 1.0 + amp * rng.standard_normal((n, n))
            ns.u[1].interior = 0.37 + amp * rng.standard_normal((n, n))
        ns.start()
        u0 = [float(np.asarray(c.interior).sum()) for c in ns.u.components]
        hist, prev, change, fail = [], None, None, None
        for i in range(1, steps + 1):
            try:
                ns.step()
            except Exception as exc:  # noqa: BLE001
                fail = repr(exc)[:60]
                break
            u, v = np.asarray(ns.u[0].interior), np.asarray(ns.u[1].interior)
            if case == "cavity":
                m = float(max(np.abs(u).max(), np.abs(v).max()))
                if prev is not None:
                    change = float(np.abs(u - prev).max())
                prev = u.copy()
            else:
                m = float(np.sqrt(((u - u.mean()) ** 2 + (v - v.mean()) ** 2).mean()))
            if i in (1, 10, 50, 100, 200, steps):
                hist.append((i, m))
            if not math.isfinite(m) or m > 50:
                fail = "blow-up at step %d" % i
                break
        mom = [abs(float(np.asarray(c.interior).sum()) - s) / (n * n) for c, s in zip(ns.u.components, u0)]
    s = "%-7s %-4s nu %-5g kappa~%-5.1f steps %d t %.2f | %s" % (case, name, nu, nu * ns.clock.dt / h ** 2, ns.clock.i, ns.clock.t,
                                                         " ".join("%d:%.3e" % x for x in hist))
    if case == "cavity":
        s += " | last-step change %.1e" % (change or float("nan"))
    else:
        s += " | momentum change %.1e %.1e" % tuple(mom)
    return s + (" | FAIL " + fail if fail else "")


if __name__ == "__main__":
    J = [("cavity", nm, nu, 300) for nm in ("v2i", "d1") for nu in (0.01, 1.0, 4.0)]
    J += [("noise", nm, nu, 200) for nm in ("v2i", "d1") for nu in (0.001, 0.0176, 1.0, 4.0)]
    with mp.get_context("spawn").Pool(7, maxtasksperchild=1) as pool, open(sys.argv[1], "w") as fh:
        for line in pool.imap(job, J, chunksize=1):
            print(line, flush=True)
            fh.write(line + "\n")
            fh.flush()
