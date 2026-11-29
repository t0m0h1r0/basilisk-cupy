"""監修：design/198 の 8.1 節の第 2 版（連続な形）を、平らな界面の配置のフックで確かめる（y の面だけ）。
薄片の有無と、Π = (F/ρ_軽) Δt²/h = 0.3（Δt N = 0.098）・2.6（0.29）・7.8（0.5）。粘度比 1（CFL が制限しない）。
usage: PYTHONPATH=<main のツリー> OMP_NUM_THREADS=1 python solver_v2.py"""
import json
import math
import multiprocessing as mp
import warnings

import numpy as np


def hook_v2(ns):
    def hook(s):
        rho, v, dt = s.rho, s.u[1].interior, s.clock.dt
        uf = np.array(s.uf[1], copy=True)
        n = v.shape[1]
        for j in range(2, n - 1):
            ra, rb = rho[:, j - 1], rho[:, j]
            w = (ra - rb) / (ra + rb)
            E = np.where(w >= 0, 1.5 * v[:, j - 1] - 0.5 * v[:, j - 2], 1.5 * v[:, j] - 0.5 * v[:, j + 1])
            uf[:, j] = (1 - np.abs(w)) * 0.5 * (v[:, j - 1] + v[:, j]) + np.abs(w) * E + dt * s.a[1][:, j]
        s.uf[1] = uf
        s._apply_uf_bc(s.uf)

    ns.on("projection", hook, after=True)


def run(a):
    mod, dtn, seed, off, T = a
    warnings.filterwarnings("ignore")
    from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
    from basilisk_cupy.boundary import Dirichlet, Neumann, Periodic
    from basilisk_cupy.time.basilisk_centered import CenteredNS
    from cases import r0_parts as P
    from cases.r0_198 import candidate_a

    n, h = 32, 1.0 / 32
    grid = CartesianGrid((n, n))
    ns = CenteredNS(grid, periodic=(0,), uf_normal={"bottom": 0.0, "top": 0.0},
                    tangential={"bottom": Dirichlet(0.0), "top": Dirichlet(0.0)}, tolerance=1e-10, mu=1.0)
    ns.DT = dtn / n
    bc = BoundaryConditions()
    for side in (0, 1):
        bc.set((0, side), Periodic())
        bc.set((1, side), Neumann(0.0))
    f0 = np.tile(np.clip((0.5 + off * h - np.arange(n) * h) / h, 0.0, 1.0), (n, 1))
    f0[:, 16] += seed * (1.0 + np.cos(2 * math.pi * 8 * (np.arange(n) + 0.5) * h))
    tp = P.two_phase(ns, CellField.from_interior(grid, f0.copy(), bc), (1.0, 1e-3), (1.0, 1.0), {"tolerance": 1e-10})
    ns.a_is_constant = False
    ns.on("acceleration", lambda s: s.a.__setitem__(0, s.a[0] + 1.0 * s.alpha[0]))
    candidate_a(ns, tp) if mod == "a" else hook_v2(ns)
    ns.start(events=[T])
    rec, blew = [], None
    while ns.clock.t < T - 1e-12:
        ns.step()
        u, v = np.asarray(ns.u[0].interior), np.asarray(ns.u[1].interior)
        dev = max(float(np.abs(u - u.mean(0)).max()), float(np.abs(v).max()))
        rec.append((float(ns.clock.t), dev))
        if not np.isfinite(dev) or dev > 1.0:
            blew = "t = %.3f dev %.2e" % (ns.clock.t, dev)
            break
    return {"mod": mod, "dtN": dtn, "Pi": round(1000.0 * dtn**2 / 32, 2), "seed": seed, "offset": off, "blew": blew,
            "xdev_max_to": {t: float("%.3g" % max([r[1] for r in rec if r[0] <= t + 1e-12], default=0.0))
                            for t in (T / 4, T / 2, 3 * T / 4, T)}}


if __name__ == "__main__":
    jobs = [("a2v2", 0.29, 0.0, 0.0, 1.0), ("a2v2", 0.29, 1e-12, 0.0, 1.0), ("a2v2", 0.29, 1e-20, 0.0, 1.0),
            ("a2v2", 0.098, 1e-12, 0.0, 2.0), ("a", 0.098, 1e-12, 0.0, 2.0), ("a2v2", 0.5, 1e-12, 0.0, 1.0),
            ("a2v2", 0.29, 0.0, 0.001, 1.0), ("a2v2", 0.29, 0.0, 0.01, 1.0)]
    with mp.get_context("spawn").Pool(8) as pool:
        for r in pool.imap_unordered(run, jobs):
            print(json.dumps(r), flush=True)
