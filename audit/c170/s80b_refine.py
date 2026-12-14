"""S-α2b（続き）：文書の 4 桁の端の係数を出発点に、端の 3 行（24 個）と H_B（3 個）を、`HD + DᵀH − T` と 1 次式の厳密さ（Dx = 1）の残りの最小 2 乗で磨く。1e-12 近くまで落ちれば、D の存在の主張（θ = ½・h ≈ 0.190）を、独立に確認した事になる。"""
import numpy as np
from scipy.optimize import least_squares
n = 24
rows0 = np.array([[-0.938, -0.4081, -0.0544, 0.3905, -0.7287, 0.0902, 0.5475, -0.075],
                  [-0.1522, -0.1999, -0.0453, 0.6852, -0.1031, -0.2438, -0.5331, 0.4173],
                  [0.3184, -0.0912, -0.0442, -0.4797, -0.2638, -0.5666, 0.1613, 0.5927]])
HB0 = np.array([[1.02375, -0.10708], [-0.10708, 0.19042]])
iz1 = lambda i: i - 1; iz2 = lambda i: n + i - 1; iTL, iTR = 2 * n, 2 * n + 1; iu = lambda i: i; iT0L, iT0R = 0, n + 1
def build_D(rows):
    A = np.zeros((2 * n + 2, 2 * n + 2)); B = np.zeros((2 * n + 2, n + 2)); r = 0
    for i in range(2, n):
        A[r, iz1(i)] += 1; A[r, iz1(i - 1)] += 7 / 16; A[r, iz1(i + 1)] += 7 / 16; A[r, iz2(i + 1)] += -1 / 16; A[r, iz2(i - 1)] += 1 / 16
        B[r, iu(i + 1)] += 15 / 16; B[r, iu(i - 1)] += -15 / 16; r += 1
        A[r, iz2(i)] += 1; A[r, iz2(i - 1)] += -1 / 8; A[r, iz2(i + 1)] += -1 / 8; A[r, iz1(i + 1)] += 9 / 8; A[r, iz1(i - 1)] += -9 / 8
        B[r, iu(i + 1)] += 3; B[r, iu(i)] += -6; B[r, iu(i - 1)] += 3; r += 1
    for k in range(3):
        c = rows[k]
        A[r, iz1(n - 1)] += c[1]; A[r, iz2(n - 1)] += c[2]; A[r, iz1(n)] += c[4]; A[r, iz2(n)] += c[5]; A[r, iTR] += c[7]
        B[r, iu(n - 1)] += -c[0]; B[r, iu(n)] += -c[3]; B[r, iT0R] += -c[6]; r += 1
    for k in range(3):
        c = rows[k]
        A[r, iz1(2)] += -c[1]; A[r, iz2(2)] += c[2]; A[r, iz1(1)] += -c[4]; A[r, iz2(1)] += c[5]; A[r, iTL] += -c[7]
        B[r, iu(2)] += -c[0]; B[r, iu(1)] += -c[3]; B[r, iT0L] += -c[6]; r += 1
    Z = np.linalg.solve(A, B); Dm = np.zeros((n + 2, n + 2)); Dm[0] = Z[iTL]; Dm[n + 1] = Z[iTR]
    for i in range(1, n + 1): Dm[i] = Z[iz1(i)]
    return Dm, A
x = np.arange(1, n + 1, dtype=float); w1 = np.concatenate([[x[0] - .5], x, [x[-1] + .5]])
T = np.zeros((n + 2, n + 2)); T[n + 1, n + 1] = 1; T[0, 0] = -1
def resid(p):
    rows = p[:24].reshape(3, 8); Hb = np.array([[p[24], p[25]], [p[25], p[26]]]); Dm, _ = build_D(rows)
    H = np.eye(n + 2); H[np.ix_([n, n + 1], [n, n + 1])] = Hb; H[np.ix_([0, 1], [0, 1])] = Hb[::-1, ::-1]
    return np.concatenate([(H @ Dm + Dm.T @ H - T).ravel(), 10 * (Dm @ w1 - 1), [np.linalg.norm(rows) - np.linalg.norm(rows0)]])
p0 = np.concatenate([rows0.ravel(), [HB0[0, 0], HB0[0, 1], HB0[1, 1]]])
print("出発（文書の 4 桁）：残りの最大 %.2e" % np.abs(resid(p0)[:-1]).max())
sol = least_squares(resid, p0, xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=300)
print("磨いた後：残りの最大 %.2e、H_B = [[%.6f, %.6f], [·, %.6f]]（D：[[1.02375, −0.10708], [·, 0.19042]]）、端の係数の変化の最大 %.1e" % (
    np.abs(sol.fun[:-1]).max(), sol.x[24], sol.x[25], sol.x[26], np.abs(sol.x[:24] - rows0.ravel()).max()))
Hb = np.array([[sol.x[24], sol.x[25]], [sol.x[25], sol.x[26]]]); ev = np.linalg.eigvalsh(Hb); print("H_B の固有値 %s、正定値：%s、連立の条件数 %.1f（D：36）" % (np.round(ev, 4), bool(ev.min() > 0), np.linalg.cond(build_D(sol.x[:24].reshape(3, 8))[1])))
