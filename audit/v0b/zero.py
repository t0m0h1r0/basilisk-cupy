"""#240 V0-2 (0)（design/240 15.3 節の H-周期）の独立の切り分け。蓋が動く箱、N = 32、nu = 0.1、CFL 0.5。
transport: "alt" = TwoPhase の保存形（掃過の順をステップの偶奇で入れ替える：main のまま）、"fixed0"/"fixed1" = 同じ輸送で
掃過の順を固定、"single" = TwoPhase なし（単相の CenteredNS の BCG の移流）。current と coupled の定常解の差と、定常での
1 ステップ・2 ステップの差を測る。  PYTHONPATH=. python audit/v0b/zero.py"""
import json
import multiprocessing as mp
import os

import numpy as np


def job(a):
    os.environ["OMP_NUM_THREADS"] = "1"
    import warnings

    warnings.filterwarnings("ignore")
    from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
    from basilisk_cupy.boundary import Dirichlet, Neumann
    from basilisk_cupy.interface import two_phase as tpm
    from basilisk_cupy.time.basilisk_centered import CenteredNS
    from cases.r0t_v0_2 import _coupled

    transport, mode = a
    if transport.startswith("fixed"):
        orig, k = tpm.vof_advection, int(transport[-1])
        tpm.vof_advection = lambda itf, uf, dt, i: orig(itf, uf, dt, k)
    n, nu = 32, 0.1
    h = 1.0 / n
    grid = CartesianGrid((n, n))
    bc = BoundaryConditions()
    ns = CenteredNS(grid, uf_normal={w: 0.0 for w in ("left", "right", "bottom", "top")},
                    tangential={"left": Dirichlet(0.0), "right": Dirichlet(0.0), "bottom": Dirichlet(0.0),
                                "top": Dirichlet(lambda X, Y: 16.0 * X ** 2 * (1.0 - X) ** 2)}, tolerance=1e-10,
                    mu=nu, **_coupled("current" if mode == "current" else "coupled"))
    for ax in (0, 1):
        for side in (0, 1):
            bc.set((ax, side), Neumann(0.0))
    if transport != "single":
        tpm.TwoPhase(ns, CellField.from_interior(grid, np.zeros((n, n)), bc), rho1=1.0, rho2=1.0, mu1=nu, mu2=nu,
                     conserving=True)
    ns.cfl = 0.8
    ns.DT = 0.5 * h
    ns.start()
    hist = []
    while ns.clock.i < 1500:
        ns.step()
        hist.append((np.stack([np.asarray(c.interior).copy() for c in ns.u.components]),
                     np.stack([np.asarray(c.interior).copy() for c in ns.g.components])))
        hist = hist[-3:]
        if len(hist) == 3 and ns.clock.i > 40 and np.abs(hist[2][0] - hist[0][0]).max() / (2 * ns.clock.dt) <= 1e-9:
            break
    d = lambda q, s: float(np.abs(hist[2][q] - hist[2 - s][q]).max())
    return {"transport": transport, "mode": mode, "steps": ns.clock.i, "dt": float(ns.clock.dt),
            "du1": d(0, 1), "du2": d(0, 2), "dg1": d(1, 1), "dg2": d(1, 2),
            "u": [hist[2][0].tolist(), hist[1][0].tolist()]}


if __name__ == "__main__":
    J = [(t, m) for t in ("alt", "fixed0", "fixed1", "single") for m in ("current", "coupled")]
    with mp.get_context("spawn").Pool(8) as p:
        R = {(r["transport"], r["mode"]): r for r in p.map(job, J)}
    for (t, m), r in R.items():
        print("%-7s %-8s steps %4d dt %.5f | |u^n-u^(n-1)| %.2e |u^n-u^(n-2)| %.2e | g 1-step %.2e 2-step %.2e" %
              (t, m, r["steps"], r["dt"], r["du1"], r["du2"], r["dg1"], r["dg2"]))
    for t in ("alt", "fixed0", "fixed1", "single"):
        a, b = np.array(R[(t, "current")]["u"]), np.array(R[(t, "coupled")]["u"])
        diffs = [np.abs(a[i] - b[j]).max() for i in (0, 1) for j in (0, 1)]
        print("%-7s current - coupled: last-last %.2e, min over the two phases %.2e max %.2e" %
              (t, diffs[0], min(diffs), max(diffs)))
