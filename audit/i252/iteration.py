"""#252：probe.py の 2 ステップ目の係数と Δt で、多重格子の反復の行列の固有値（誤差の増幅）を測る。
  (s) 細かい格子の緩和（赤黒の Gauss–Seidel）1 回、(v) 1 サイクル（緩和 4 回）、(2) 2 段だけのサイクル。
  PYTHONPATH=. OMP_NUM_THREADS=1 python audit/i252/iteration.py
"""
import importlib.util
import os
import warnings

import numpy as np

from basilisk_cupy import CellField
from basilisk_cupy.linear.multigrid import mg_cycle
from basilisk_cupy.linear.viscosity import ViscosityProblem

warnings.filterwarnings("ignore")
_s = importlib.util.spec_from_file_location("probe", os.path.join(os.path.dirname(__file__), "probe.py"))
p = importlib.util.module_from_spec(_s)
_s.loader.exec_module(p)
N = p.N
CAP = []


def grab(u, mu, rho, dt, **kw):
    CAP.append((u.copy(), [np.array(m, copy=True) for m in mu.components], np.array(rho, copy=True), dt, mu))
    return p.ORIG(u, mu, rho, dt, **kw)


def operator(u, mu, rho, dt, kind, min_cells=2, nrelax=4):
    v = u.copy()
    pr = ViscosityProblem(v, mu, rho, dt, min_cells=min_cells)
    levels, bcs = pr.levels, pr.correction_bcs
    n = N * N
    zero = [np.zeros((N, N)) for _ in v]
    A = np.zeros((2 * n, 2 * n))
    for k in range(2 * n):
        e = np.zeros(2 * n)
        e[k] = 1.0
        if kind == "s":
            da = [CellField(levels[-1], bc=bc) for bc in bcs]
            for i, c in enumerate(da):
                c.interior = e[i * n:(i + 1) * n].reshape(N, N)
                c.fill_ghosts()
            pr.relax(da, zero, len(levels) - 1)
            A[:, k] = np.concatenate([np.asarray(c.interior).ravel() for c in da])
        else:
            for i, c in enumerate(v):
                c.interior = e[i * n:(i + 1) * n].reshape(N, N)
            v.fill_ghosts()
            res_levels = [None] * len(levels)
            res_levels[-1] = [np.zeros((N, N)) for _ in v]
            da_levels = [[CellField(g, bc=bc) for bc in bcs] for g in levels]
            pr.residual(list(v), zero, res_levels[-1])
            mg_cycle(list(v), res_levels, da_levels, pr, nrelax)
            A[:, k] = np.concatenate([np.asarray(c.interior).ravel() for c in v])
    return float(np.abs(np.linalg.eigvals(A)).max()), [g.n[0] for g in levels]


if __name__ == "__main__":
    p.BC.viscosity = grab
    for name, kw in p.CASES.items():
        CAP.clear()
        import contextlib
        import io

        with contextlib.redirect_stdout(io.StringIO()):
            p.run(steps=2, **kw)
        u, _, rho, dt, mu = CAP[1]
        # mu is overwritten by later steps in place: rebuild a FaceField with the captured values
        from basilisk_cupy import FaceField

        mu2 = FaceField(u.grid, CAP[1][1], "mu")
        s = operator(u, mu2, rho, dt, "s")[0]
        out = ["smoother %.3g" % s]
        for mc in (2, 8):
            for nr in (4, 20):
                r, lv = operator(u, mu2, rho, dt, "v", min_cells=mc, nrelax=nr)
                out.append("cycle (levels %s, %d relax) %.3g" % ("-".join(map(str, lv)), nr, r))
        print("%-34s dt %.2e: %s" % (name, dt, " | ".join(out)), flush=True)
