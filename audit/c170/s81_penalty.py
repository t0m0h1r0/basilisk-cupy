"""S-α2b（B 7705513986 の求め）：θ = ½・h ≈ 0.190 の `H_B`・端の 3 行（私が磨いた物：s80b）で、流入に値 0 の条件を罰則の形で入れた `A = −D − σH⁻¹e_左e_左ᵀ`（σ = 1）の、`HA + AᵀH` と固有値の実部を n = 24・48・96 で。
方式の名：CCD（内部＝ライブラリの 2 行・端＝D の 3 行・計量＝端の塊）。1 つの相・静止の端・1 次元・輸送。"""
import numpy as np, importlib, sys, io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    m = importlib.import_module('s80b_refine')
rows = m.sol.x[:24].reshape(3, 8); Hb = np.array([[m.sol.x[24], m.sol.x[25]], [m.sol.x[25], m.sol.x[26]]])
for n in (24, 48, 96):
    m.n = n; m.iTL, m.iTR, m.iT0R = 2 * n, 2 * n + 1, n + 1; Dm, A = m.build_D(rows)
    H = np.eye(n + 2); H[np.ix_([n, n + 1], [n, n + 1])] = Hb; H[np.ix_([0, 1], [0, 1])] = Hb[::-1, ::-1]
    T = np.zeros((n + 2, n + 2)); T[n + 1, n + 1] = 1; T[0, 0] = -1
    res = np.abs(H @ Dm + Dm.T @ H - T).max()
    eL = np.zeros(n + 2); eL[0] = 1
    Ap = -Dm - np.linalg.solve(H, np.outer(eL, eL))                      # σ = 1
    Q = H @ Ap + Ap.T @ H; target = -np.diag(np.r_[0.0, np.zeros(n), 0.0]); target[0, 0] = -1; target[n + 1, n + 1] = -1
    ev = np.linalg.eigvals(Ap); ev0 = np.linalg.eigvals(-Dm)
    print("n=%d：|HD + DᵀH − T| = %.1e｜罰則つき A：|HA + AᵀH − diag(−1,0,…,0,−1)| = %.1e、固有値の実部 最大 %.3e・最小 %.3f｜罰則なしの −D：実部の最大 %.2e（正の数 %d）" % (
        n, res, np.abs(Q - target).max(), ev.real.max(), ev.real.min(), ev0.real.max(), int((ev0.real > 1e-9).sum())))
