"""監修：候補 (a) は、Δt N = 0.29 より大きい時間刻みでも増幅しないか（ソルバー、cases.r0_198.candidate_a のフック）。
配置は R10 の Poiseuille の面の上の界面、密度比 1000。粘度比 1（μ = 1, 1）にして定常の最大の速さを 0.125 にし、
CFL 0.5 が Δt N = 0.29・0.5 を制限しないようにする（実際の Δt を記録して確かめる）。F = 1、種 1e-12、N = 32、t = 1。
usage: PYTHONPATH=<main のツリー> OMP_NUM_THREADS=1 python solver_dtn.py"""
import json
import math
import multiprocessing as mp
import warnings

import numpy as np


def run(a):
    mod, dtn, mu2 = a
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
    f0 = np.tile(np.clip((0.5 - np.arange(n) * h) / h, 0.0, 1.0), (n, 1))
    f0[:, 16] += 1e-12 * (1.0 + np.cos(2 * math.pi * 8 * (np.arange(n) + 0.5) * h))
    tp = P.two_phase(ns, CellField.from_interior(grid, f0.copy(), bc), (1.0, 1e-3), (1.0, mu2), {"tolerance": 1e-10})
    ns.a_is_constant = False
    ns.on("acceleration", lambda s: s.a.__setitem__(0, s.a[0] + 1.0 * s.alpha[0]))
    if mod == "a":
        candidate_a(ns, tp)
    ns.start(events=[1.0])
    hist, dts, blew = [], [], None
    while ns.clock.t < 1.0 - 1e-12:
        try:
            ns.step()
        except Exception as exc:  # noqa: BLE001
            blew = repr(exc)[:80]
            break
        u, v = np.asarray(ns.u[0].interior), np.asarray(ns.u[1].interior)
        dev = max(float(np.abs(u - u.mean(0)).max()), float(np.abs(v).max()))
        dts.append(float(ns.clock.dt) * n)
        hist.append((float(ns.clock.t), dev))
        if not np.isfinite(dev) or dev > 1.0:
            blew = "t = %.3f dev %.2e" % (ns.clock.t, dev)
            break
    at = {t: max([d for s, d in hist if s <= t + 1e-12], default=0.0) for t in (0.25, 0.5, 0.75, 1.0)}
    return {"mod": mod, "dtN_asked": dtn, "mu2": mu2, "dtN_median": float(np.median(dts)), "dtN_min": min(dts),
            "xdev_max_to": at, "blew": blew, "f_change": float(np.abs(np.asarray(tp.f.interior) - f0).max())}


if __name__ == "__main__":
    jobs = [(m, d, 1.0) for m in ("base", "a") for d in (0.29, 0.5, 1.0)]
    with mp.get_context("spawn").Pool(8) as pool:
        for r in pool.imap_unordered(run, jobs):
            print(json.dumps(r), flush=True)
