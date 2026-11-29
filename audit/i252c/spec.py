"""#252 の条件 3 に代わる案 (i)・(ii) の数値の性質（監修）。系は audit/i252 の probe.py の配置（N = 16、密度比 1000）。
  (i) 細かい格子の残差の演算子（乱数の u と b）が mean と min でビット一致するか。
  (ii) 合格の水準の係数：残差の演算子の行列 M の ||M^-1||_inf（誤差の上界 = それ x 残差）と、条件数 ||M||_inf ||M^-1||_inf。
  PYTHONPATH=. python audit/i252c/spec.py"""
import contextlib
import importlib.util
import io
import warnings

import numpy as np

from basilisk_cupy import FaceField
from basilisk_cupy.linear import viscosity as V

warnings.filterwarnings("ignore")
s = importlib.util.spec_from_file_location("p", "audit/i252c/probe.py")
p = importlib.util.module_from_spec(s)
with contextlib.redirect_stdout(io.StringIO()):
    s.loader.exec_module(p) if False else None
src = open("audit/i252c/probe.py").read().split("STAGES = []\nCASES")[0]
exec(compile(src, "probe", "exec"), p.__dict__)
CAP = []
ORIG = p.ORIG


def grab(u, mu, rho, dt, **kw):
    CAP.append((u.copy(), [np.array(m, copy=True) for m in mu.components], np.array(rho, copy=True), dt))
    return ORIG(u, mu, rho, dt, **kw)


p.BC.viscosity = grab
p.STAGES = []
rng = np.random.default_rng(0)
N = p.N
for name, kw in (("ratio 1, centre", {}), ("ratio 55, centre", dict(vrat=55.0)), ("ratio 55, face", dict(vrat=55.0, off=0.0))):
    CAP.clear()
    with contextlib.redirect_stdout(io.StringIO()):
        p.run(steps=2, **kw)
    u, mus, rho, dt = CAP[-1]
    mu = FaceField(u.grid, mus, "mu")
    res = {}
    for mode in ("mean", "min"):
        w = u.copy()
        pr = V.ViscosityProblem(w, mu, rho.copy(), dt, rho_coarsening=mode)
        out = []
        for _ in range(5):
            rr = np.random.default_rng(len(out))
            for c in w:
                c.interior = rr.standard_normal((N, N))
            w.fill_ghosts()
            b = [rr.standard_normal((N, N)) for _ in range(2)]
            r = [np.zeros((N, N)) for _ in range(2)]
            pr.residual(list(w), b, r)
            out.append(np.concatenate([x.ravel() for x in r]))
        res[mode] = (np.array(out), pr.rho[-1].copy(), [np.array(m) for m in pr.mu[-1]])
    same = np.array_equal(res["mean"][0], res["min"][0]) and np.array_equal(res["mean"][1], res["min"][1]) and all(
        np.array_equal(a, b) for a, b in zip(res["mean"][2], res["min"][2]))
    M = p.matrix(u, mu, rho, dt)[0]
    Mi = np.linalg.inv(M)
    ninv = np.abs(Mi).sum(1).max()
    print("%-17s dt %.2e | (i) finest residual and coefficients bit-identical: %s | ||M^-1||_inf %.3g  ||M||_inf %.3g  cond_inf %.3g"
          % (name, dt, same, ninv, np.abs(M).sum(1).max(), ninv * np.abs(M).sum(1).max()), flush=True)
