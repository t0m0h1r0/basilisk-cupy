"""#634 の 3 ケースが「収束しない」理由の切り分け（C の独立の確かめ。記録は変えない）：N = 32・q = 14 の 1 段で、全体の GMRES の
実の相対残差（スケールした系）の履歴を取り、(i) 平らな床か、(ii) ゆっくり減るのか。使い方：PYTHONPATH=<PR 634 の木> python s63_634_floor.py"""
import sys, numpy as np
from prototypes.mac_v3 import band_split as S
hist = []
orig = S.gmres
def spy(matvec, prec, b, resid, tol, maxit=S.MAXIT):
    def r2(x):
        v = resid(x); hist.append(v); return v
    return orig(matvec, prec, b, r2, tol, maxit)
S.gmres = spy
n, C = int(sys.argv[1]), float(sys.argv[2])
B, k, ths, u0, K, R, parts = S.case_system(n, C)
x, info = S.solve_split(K, R, parts, u0, rtol=1e-10)
h = np.array(hist)
print("q", parts["q"], "n_it", info["n_it"], "reached", info["reached"], "最小", h.min(), "最後", h[-1])
for i in (10, 20, 40, 60, 80, 100, 150, 200, 300, 400, 500, 700, 1000):
    if i <= len(h): print("  反復 %4d：実残差 %.3e（それまでの最小 %.3e）" % (i, h[i - 1], h[:i].min()))
imin = int(np.argmin(h)) + 1
print("最小に達した反復：", imin, "／ 残差が 3e-10 以下になった最初の反復：", int(np.argmax(h <= 3e-10)) + 1 if (h <= 3e-10).any() else None,
      "／ 2e-10 以下：", int(np.argmax(h <= 2e-10)) + 1 if (h <= 2e-10).any() else None)
