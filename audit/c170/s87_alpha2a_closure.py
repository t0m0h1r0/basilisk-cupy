"""S-α2a の (閉)（#640、B の割り当て：p=2・塊の幅 b=3・θ>0 の「解が無い」）の自前の確かめ。D の文書は開かない：設定は B の文と D の α2 の設定の要約だけ。
方式の名：CCD の端の閉じ方（内部＝ライブラリの 2 行・端＝3 行〔節点 N−1,N とトレース τ の 8 変数の 1 次式、(W2)〕・τ⁰ 独立・計量＝内部は単位・端の b×b の塊）。1 相・静止の端・1 次元・輸送。
やり方：有限の区間の行列 D を直に組み（s80 と同じ）、端の 3 行を「次数 p まで厳密」の部分空間の上で助変数にし、H_B（b×b 対称）と一緒に、残り max|HD+DᵀH−(e_右e_右ᵀ−e_左e_左ᵀ)| を最小 2 乗で最小にする（多点の出発）。
既知の答えの行：p=1・b=2・θ=½（D の主張：解が在る→残り ~1e-13）を先に流す。"""
import numpy as np, sys
from scipy.optimize import least_squares
def pi(k, th, p_nodes):
    out = []
    for xi in p_nodes:
        u = xi ** k; z1 = k * xi ** (k - 1) if k >= 1 else 0.0; z2 = k * (k - 1) * xi ** (k - 2) if k >= 2 else 0.0
        out += [u, z1, z2]
    out += [1.0 if k == 0 else 0.0, 1.0 if k == 1 else 0.0]
    return np.array(out)
def setup(p, th, n):
    xi = [-(th + 1), -th]                                   # 節点 N−1, N の ξ（h = 1）
    P = np.array([pi(k, th, xi) for k in range(p + 1)])     # (p+1) × 8
    # 行 k（k=0,1,2）：c[4],c[5],c[7] のうち、自分の列だけ 1・ほかは 0（正則な 3×3 を単位に正規化）；自由な列＝c[0],c[1],c[2],c[3],c[6]
    free = [0, 1, 2, 3, 6]; fixed = {0: 4, 1: 5, 2: 7}
    maps = []
    for k in range(3):
        c0 = np.zeros(8); c0[fixed[k]] = 1.0
        Pf = P[:, free]; rhs = -P @ c0
        # 解空間：c0 + (Pf の零空間) の特解（最小ノルム）
        sol = np.linalg.lstsq(Pf, rhs, rcond=None)[0]; U, S, Vt = np.linalg.svd(Pf)
        rank = int((S > 1e-12).sum()); N0 = Vt[rank:].T
        base = c0.copy(); base[free] += sol
        maps.append((base, N0))
    return maps
def residual(params, maps, b, n):
    rows = []; q = 0
    for (base, N0) in maps:
        m = N0.shape[1]; c = base.copy(); c[[0, 1, 2, 3, 6]] += N0 @ params[q:q + m]; q += m; rows.append(c)
    nb = b * (b + 1) // 2; hb = params[q:q + nb]; Hb = np.zeros((b, b)); t = 0
    for a in range(b):
        for cidx in range(a, b): Hb[a, cidx] = Hb[cidx, a] = hb[t]; t += 1
    iz1 = lambda i: i - 1; iz2 = lambda i: n + i - 1; iTL, iTR = 2 * n, 2 * n + 1; iu = lambda i: i; iT0L, iT0R = 0, n + 1
    A = np.zeros((2 * n + 2, 2 * n + 2)); B = np.zeros((2 * n + 2, n + 2)); r = 0
    for i in range(2, n):
        A[r, iz1(i)] += 1; A[r, iz1(i - 1)] += 7 / 16; A[r, iz1(i + 1)] += 7 / 16; A[r, iz2(i + 1)] += -1 / 16; A[r, iz2(i - 1)] += 1 / 16
        B[r, iu(i + 1)] += 15 / 16; B[r, iu(i - 1)] += -15 / 16; r += 1
        A[r, iz2(i)] += 1; A[r, iz2(i - 1)] += -1 / 8; A[r, iz2(i + 1)] += -1 / 8; A[r, iz1(i + 1)] += 9 / 8; A[r, iz1(i - 1)] += -9 / 8
        B[r, iu(i + 1)] += 3; B[r, iu(i)] += -6; B[r, iu(i - 1)] += 3; r += 1
    for c in rows:
        A[r, iz1(n - 1)] += c[1]; A[r, iz2(n - 1)] += c[2]; A[r, iz1(n)] += c[4]; A[r, iz2(n)] += c[5]; A[r, iTR] += c[7]
        B[r, iu(n - 1)] += -c[0]; B[r, iu(n)] += -c[3]; B[r, iT0R] += -c[6]; r += 1
    for c in rows:
        A[r, iz1(2)] += -c[1]; A[r, iz2(2)] += c[2]; A[r, iz1(1)] += -c[4]; A[r, iz2(1)] += c[5]; A[r, iTL] += -c[7]
        B[r, iu(2)] += -c[0]; B[r, iu(1)] += -c[3]; B[r, iT0L] += -c[6]; r += 1
    try: Z = np.linalg.solve(A, B)
    except np.linalg.LinAlgError: return np.full((n + 2) ** 2, 1e3)
    if not np.isfinite(Z).all() or np.linalg.cond(A) > 1e10: return np.full((n + 2) ** 2, 1e3)
    Dm = np.zeros((n + 2, n + 2)); Dm[0] = Z[iTL]; Dm[n + 1] = Z[iTR]
    for i in range(1, n + 1): Dm[i] = Z[iz1(i)]
    H = np.eye(n + 2)
    idxR = list(range(n + 2 - b, n + 2)); H[np.ix_(idxR, idxR)] = Hb
    idxL = list(range(0, b)); H[np.ix_(idxL, idxL)] = Hb[::-1, ::-1]
    T = np.zeros((n + 2, n + 2)); T[n + 1, n + 1] = 1; T[0, 0] = -1
    return (H @ Dm + Dm.T @ H - T).ravel()
def run(p, b, th, n=14, starts=40, seed=0):
    maps = setup(p, th, n); nfree = sum(m[1].shape[1] for m in maps); nb = b * (b + 1) // 2
    rng = np.random.default_rng(seed); best = (1e9, None); allres = []
    for s in range(starts):
        x0 = np.concatenate([rng.normal(0, 1.0, nfree), np.eye(b)[np.triu_indices(b)] + 0.3 * rng.normal(size=nb)])
        sol = least_squares(residual, x0, args=(maps, b, n), xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=400)
        m = np.abs(sol.fun).max(); allres.append(m)
        if m < best[0]: best = (m, sol.x)
    return nfree, nb, best[0], np.sort(allres)[:5]
if __name__ == '__main__':
    p, b, th = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
    nf, nb, m, top = run(p, b, th)
    print("p=%d b=%d θ=%.3f：端の行の自由 %d・H_B の自由 %d｜残りの最大の最小値 %.2e（上位 5：%s）" % (p, b, th, nf, nb, m, " ".join("%.1e" % t for t in top)))
