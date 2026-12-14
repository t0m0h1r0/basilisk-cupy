"""S-ε1（#640 問 ε：C の独立の立て直し。D の式は見ていない）。方式の名：比較の模型（1 次元・環・輸送だけ・対角の質量の低次の模型：CCD ではない・CCD のジェットは入れない）。
未知：輸送の行列 C（帯 |i−j| ≤ b の局所）。与える物：計量 M(X)（対角）・物理のセルの運動量を読む W(X)（対角：W u = セルの運動量）。縁の位置 X・速度 U = 1・格子幅 1。
条件（B の定式化を、私が導出し直した形）：エネルギー (E) sym(C + ½Ṁ) ⪰ 0／(M3) W M⁻¹(C + Ṁ) − Ẇ = ΔΦ（Φ が局所 ⇔ 左辺が帯で、列の和が 0）／(K) (C + Ṁ)1 = 0／(A) Σ_j C_ij (j − i) = U M_ii。
判断：アフィンな条件（M3・K・A）の下で、λ_min(sym(C + ½Ṁ)) の最大値 t*（≥ 0 なら (E) を満たす C が在る）。t* は SLSQP（変数 z と t：λ_k(S(z)) ≥ t）で、初期値を変えて 3 回の最大。"""
import math, sys
import numpy as np
from scipy.linalg import null_space
from scipy.optimize import minimize
n = 18
def b2(z):
    a = np.abs(z); return np.where(a <= 0.5, 0.75 - a * a, np.where(a <= 1.5, 0.5 * (1.5 - a) ** 2, 0.0))
def cum(z):
    z = np.asarray(z, float)
    return np.where(z <= -1.5, 0.0, np.where(z <= -0.5, (z + 1.5) ** 3 / 6, np.where(z <= 0.5, 1 / 6 + 0.75 * (z + 0.5) - (z ** 3 + 0.125) / 3, np.where(z <= 1.5, 1 - (1.5 - z) ** 3 / 6, 1.0))))
def masses2(ratio, xb, xf, t=0.0):
    idx = np.arange(n); m = np.ones(n); mu = np.ones(n)
    for x0, sgn in ((xb + t, +1), (xf + t, -1)):
        d = (ratio - 1.0) * sgn
        m += d * np.clip(idx + 0.5 - x0, 0, 1) if True else 0
        mu += d * (1.0 - cum(x0 - idx))
    return m, mu
def centroid(ratio, xb, xf, t=0.0):
    """厳密なセル [i−½, i+½] の質量 m_i と質量の重心 ξ_i（密度：軽い 1・帯 [xb+t, xf+t) で ratio）。"""
    idx = np.arange(n); m = np.zeros(n); mx = np.zeros(n)
    for a, c, rho in ((-1e9, xb + t, 1.0), (xb + t, xf + t, ratio), (xf + t, 1e9, 1.0)):
        lo = np.maximum(idx - 0.5, a); hi = np.minimum(idx + 0.5, c); l = np.maximum(hi - lo, 0)
        m += rho * l; mx += rho * l * 0.5 * (lo + hi) * (l > 0)
    return m, mx / m
def masses_all(ratio, xb, xf):
    e = 1e-6
    m0, mu0 = masses2(ratio, xb, xf, 0.0); m1, mu1 = masses2(ratio, xb, xf, e); m2, mu2 = masses2(ratio, xb, xf, -e)
    return m0, (m1 - m2) / (2 * e), mu0, (mu1 - mu2) / (2 * e)

def band_mask(b):
    mk = np.zeros((n, n), bool)
    for i in range(n):
        for d in range(-b, b + 1): mk[i, (i + d) % n] = True
    return mk
def solve(Mdiag, Mdot, Wdiag, Wdot, b, U=1.0, mode="M3", seeds=3, verbose=False, xi=None, xidot=None, fixed_rows=None, Cfixed=None, drop=()):
    """mode "M3"：M3 を課す（W M⁻¹(C+Ṁ) − Ẇ = ΔΦ）。"flux"：W = M の時の C = ΔΦ（列の和 0）。戻り：t*（λ_min の最大）、C。"""
    mk = band_mask(b); pos = np.argwhere(mk); nv = len(pos); ix = {(i, j): k for k, (i, j) in enumerate(pos)}
    rows, rhs = [], []
    labels = []
    def add(coefs, r, lab=None):
        labels.append(lab)
        v = np.zeros(nv)
        for (i, j), c in coefs: v[ix[(i, j)]] += c
        rows.append(v); rhs.append(r)
    r_ = Wdiag / Mdiag
    for j in range(n):                                  # M3 の列の和：Σ_i r_i (C + Ṁ)_ij = Ẇ_jj
        add([((i, j), r_[i]) for i in range(n) if mk[i, j]], Wdot[j] - r_[j] * Mdot[j], ('M3列', j))
    for i in range(n):                                  # (K)：(C + Ṁ)1 = 0
        add([((i, j), 1.0) for j in range(n) if mk[i, j]], -Mdot[i], ('K行', i))
    # (A')：Σ_j C_ij (ξ_j − ξ_i) = M_ii (U − ξ̇_i)（導出：1 次の場 u(ξ_i,t) の行が d/dt[μ_i u(ξ_i,t)] に厳密。ξ_i = 節点の代表の位置。固定の格子なら ξ_i = i・ξ̇ = 0）
    if xi is None: xi = np.arange(n, dtype=float); xidot = np.zeros(n)
    for i in range(n):
        add([((i, j), float(((xi[j] - xi[i]) + n / 2) % n - n / 2) if abs(j - i) <= n // 2 else 0.0) for j in range(n) if mk[i, j]], Mdiag[i] * (U - xidot[i]), ('A行', i))
    if fixed_rows is not None:                           # 窓の外の行は、基の行に固定（H2）
        for i in fixed_rows:
            for j in range(n):
                if mk[i, j]: add([((i, j), 1.0)], Cfixed[i, j], ('固定', i, j))
    keep = [k for k, l in enumerate(labels) if not (l and l[0] in drop)]
    A = np.array(rows)[keep]; r = np.array(rhs)[keep]; labels = [labels[k] for k in keep]
    th0 = np.linalg.lstsq(A, r, rcond=None)[0]; res = np.linalg.norm(A @ th0 - r); global _last; _last = (A, r, labels, th0)
    if res > 1e-8:
        rr = np.abs(A @ th0 - r); k = np.argsort(rr)[::-1][:4]
        return None, ("線形の条件が矛盾（残り %.1e：%s）" % (res, [(labels[q], round(float(rr[q]), 3)) for q in k]))
    N = null_space(A); nz = N.shape[1]
    def S(z):
        th = th0 + N @ z; C = np.zeros((n, n)); C[pos[:, 0], pos[:, 1]] = th
        return 0.5 * (C + C.T) + 0.5 * np.diag(Mdot), C
    best = (-np.inf, None)
    rng = np.random.default_rng(0)
    for sd in range(seeds):
        z0 = np.zeros(nz) if sd == 0 else rng.normal(size=nz) * 0.3
        def f(zt): return -zt[-1]
        cons = {"type": "ineq", "fun": lambda zt: np.linalg.eigvalsh(S(zt[:-1])[0]) - zt[-1]}
        lm0 = np.linalg.eigvalsh(S(z0)[0]).min()
        r_ = minimize(f, np.append(z0, lm0), constraints=[cons], method="SLSQP", options={"maxiter": 400, "ftol": 1e-12})
        z = r_.x[:-1]; t = np.linalg.eigvalsh(S(z)[0]).min()
        if t > best[0]: best = (t, S(z)[1])
    return best[0], (best[1], nz)


def base_C(rho_local, kind):
    """純相の基（エネルギーを保つ中心の差分の流束の形）：行 i = ρ_i × 係数。2pt：(−½, 0, ½)・4pt：(1/12, −2/3, 0, 2/3, −1/12)（C u = F(û_{i+½} − û_{i−½})、U = 1）。"""
    C = np.zeros((n, n))
    st = {-1: -0.5, 1: 0.5} if kind == "2pt" else {-2: 1 / 12, -1: -2 / 3, 1: 2 / 3, 2: -1 / 12}
    for i in range(n):
        for d, v in st.items(): C[i, (i + d) % n] += rho_local[i] * v
    return C
def windows(xb, xf, w):
    inwin = np.zeros(n, bool)
    for x0 in (xb, xf):
        k = int(round(x0))
        for d in range(-w, w + 1): inwin[(k + d) % n] = True
    return inwin
