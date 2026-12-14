"""S-α2b（#640：D が主。C の独立の確かめ：行列で直に測る）：p = 1・塊の幅 2・θ = ½・h = 0.19042 の例（D の文書 α2b.2 節の端の 3 行と `H_B`）で、有限の区間の行列を組み、
HD + DᵀH − (e_右e_右ᵀ − e_左e_左ᵀ) を測る。方式の名：CCD（内部＝ライブラリの 2 行・端＝D の 3 行・計量＝内部は単位・端の 2×2 の塊）。1 つの相・静止の端・1 次元。
w = (τ_左⁰, u_1..u_n, τ_右⁰)、d = (τ_左¹, z¹_1..z¹_n, τ_右¹)。端の 3 行の係数は、4〜5 桁（文書の丸め）。左の端は鏡（x → −x：z¹ → −z¹、τ¹ → −τ¹）。"""
import numpy as np, scipy.linalg as sl
n = 24
rows_R = np.array([[-0.938, -0.4081, -0.0544, 0.3905, -0.7287, 0.0902, 0.5475, -0.075],
                   [-0.1522, -0.1999, -0.0453, 0.6852, -0.1031, -0.2438, -0.5331, 0.4173],
                   [0.3184, -0.0912, -0.0442, -0.4797, -0.2638, -0.5666, 0.1613, 0.5927]])
HB = np.array([[1.02375, -0.10708], [-0.10708, 0.19042]])          # (u_N, τ⁰) の上
# 未知：z¹_1..z¹_n, z²_1..z²_n, τ¹_L, τ¹_R；入力 w = (τ⁰_L, u_1..u_n, τ⁰_R)
iz1 = lambda i: i - 1; iz2 = lambda i: n + i - 1; iTL, iTR = 2 * n, 2 * n + 1
iu = lambda i: i; iT0L, iT0R = 0, n + 1                           # w の添字：u_i → i、τ_L⁰ → 0、τ_R⁰ → n+1
A = np.zeros((2 * n + 2, 2 * n + 2)); B = np.zeros((2 * n + 2, n + 2)); r = 0
for i in range(2, n):                                              # 内部の行（両隣が在る節点）
    A[r, iz1(i)] += 1; A[r, iz1(i - 1)] += 7 / 16; A[r, iz1(i + 1)] += 7 / 16; A[r, iz2(i + 1)] += -1 / 16; A[r, iz2(i - 1)] += 1 / 16
    B[r, iu(i + 1)] += 15 / 16; B[r, iu(i - 1)] += -15 / 16; r += 1
    A[r, iz2(i)] += 1; A[r, iz2(i - 1)] += -1 / 8; A[r, iz2(i + 1)] += -1 / 8; A[r, iz1(i + 1)] += 9 / 8; A[r, iz1(i - 1)] += -9 / 8
    B[r, iu(i + 1)] += 3; B[r, iu(i)] += -6; B[r, iu(i - 1)] += 3; r += 1
for k in range(3):                                                 # 右の端：変数 (u, z¹, z²)_{N−1}, (u, z¹, z²)_N, τ⁰, τ¹ の線形結合 = 0
    c = rows_R[k]
    # u 項は B に（左辺 = 0 → A z + (−B) u の形で：A z = B u）
    A[r, iz1(n - 1)] += c[1]; A[r, iz2(n - 1)] += c[2]; A[r, iz1(n)] += c[4]; A[r, iz2(n)] += c[5]; A[r, iTR] += c[7]
    B[r, iu(n - 1)] += -c[0]; B[r, iu(n)] += -c[3]; B[r, iT0R] += -c[6]; r += 1
for k in range(3):                                                 # 左の端（鏡）：節点 N → 1、N−1 → 2、z¹ → −z¹、τ¹ → −τ¹
    c = rows_R[k]
    A[r, iz1(2)] += -c[1]; A[r, iz2(2)] += c[2]; A[r, iz1(1)] += -c[4]; A[r, iz2(1)] += c[5]; A[r, iTL] += -c[7]
    B[r, iu(2)] += -c[0]; B[r, iu(1)] += -c[3]; B[r, iT0L] += -c[6]; r += 1
print("連立の行数", r, "= 未知数", 2 * n + 2, "｜条件数 cond(A) = %.1f" % np.linalg.cond(A))
Zfull = np.linalg.solve(A, B)                                      # (z¹, z², τ¹_L, τ¹_R) = Zfull · w
Dm = np.zeros((n + 2, n + 2)); Dm[0] = Zfull[iTL]; Dm[n + 1] = Zfull[iTR]
for i in range(1, n + 1): Dm[i] = Zfull[iz1(i)]
H = np.eye(n + 2)
H[np.ix_([n, n + 1], [n, n + 1])] = HB                              # 右：(u_N, τ⁰_R)
H[np.ix_([0, 1], [0, 1])] = HB[::-1, ::-1]                          # 左：(τ⁰_L, u_1)（鏡）
T = np.zeros((n + 2, n + 2)); T[n + 1, n + 1] = 1; T[0, 0] = -1
Rm = H @ Dm + Dm.T @ H - T
print("max|HD + DᵀH − (e_右e_右ᵀ − e_左e_左ᵀ)| = %.2e（端の係数は 4〜5 桁の丸め）、H の固有値の範囲 [%.3f, %.3f]" % (np.abs(Rm).max(), np.linalg.eigvalsh(H).min(), np.linalg.eigvalsh(H).max()))
# H_B を最小 2 乗で振って、残りを最小にする（係数の丸めの影響を見る）
from scipy.optimize import least_squares
def res(p):
    Hb = np.array([[p[0], p[1]], [p[1], p[2]]]); Hh = np.eye(n + 2); Hh[np.ix_([n, n + 1], [n, n + 1])] = Hb; Hh[np.ix_([0, 1], [0, 1])] = Hb[::-1, ::-1]
    return (Hh @ Dm + Dm.T @ Hh - T).ravel()
sol = least_squares(res, [HB[0, 0], HB[0, 1], HB[1, 1]], xtol=1e-14, ftol=1e-14)
print("残りを最小にする H_B = [[%.5f, %.5f], [·, %.5f]]（D：[[1.02375, −0.10708], [·, 0.19042]]）、そのときの最大 |残り| = %.2e" % (sol.x[0], sol.x[1], sol.x[2], np.abs(sol.fun).max()))
# 精度：D x − 1・D x² − 2x
x = np.arange(1, n + 1, dtype=float); th = 0.5; w1 = np.concatenate([[x[0] - th], x, [x[-1] + th]])
print("D x − 1 の最大 %.1e、D x² − 2x（端の近く・内部）：左端 %.3f %.3f／右端 %.3f %.3f／内部の最大 %.1e" % (np.abs(Dm @ w1 - 1).max(), (Dm @ w1 ** 2 - 2 * w1)[0], (Dm @ w1 ** 2 - 2 * w1)[1], (Dm @ w1 ** 2 - 2 * w1)[-2], (Dm @ w1 ** 2 - 2 * w1)[-1], np.abs((Dm @ w1 ** 2 - 2 * w1)[6:-6]).max()))

# 丸めの影響：係数に 5e-5 の乱数の摂動を入れて、Dx − 1 と等式の残りがどの大きさで動くか
rng = np.random.default_rng(0); out = []
base_rows = rows_R.copy()
for trial in range(5):
    rows_R = base_rows + rng.uniform(-5e-5, 5e-5, size=base_rows.shape)
    A[:] = 0; B[:] = 0; r = 0
    exec(open('s80_alpha2b.py').read().split("A = np.zeros")[1].split("print(\"連立の行数\"")[0].replace("((2 * n + 2, 2 * n + 2)); B = np.zeros((2 * n + 2, n + 2)); r = 0", "", 1)) if False else None
