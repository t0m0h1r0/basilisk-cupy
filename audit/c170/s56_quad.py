"""B 7686199016 の C の 1：窓の中の閉じ方の自由度の数と、2 次式まで厳密にする条件が sym(K) ⪯ 0 と両立するか（C の独立の導出：階数の数えと、2 次形式の行列 G の固有値）。
設定：s55_dist.Model（B₂ で配った質量・4 点の基・流束 ρ(x_f)U）。窓 W の行が、定数・y・y²（y ＝ x − X、X ＝ 縁）の場に厳密（H3 の 2 次式の版）：(K u)_i ＝ ½μ_i′ u_i ＋ μ_i ∂_t u_i（u ＝ y^m：∂_t u ＝ −m U y^{m−1}）。"""
import math, sys
import numpy as np
import s55_dist as D
D.RHO_H = float(sys.argv[1]) if len(sys.argv) > 1 else 1000.0
def analyse(N, phi, base, wwin, t, edge=0):
    m = D.Model(N, phi, base, wwin=wwin)
    T, mex = m.Tbase(t); Kb = T - 0.5 * np.diag(mex)
    mu, dmu = m.mass(t), m.dmass(t); S = 0.5 * (Kb + Kb.T)
    xe = m.edges(t)[edge]; W, d = m.window(xe); w = W.size; y = d                       # y：全節点（最短距離）
    Nw = S[np.ix_(W, W)]
    out = dict(w=w)
    # 制約の階数：Z（w×w）の、Z1・Zᵀ1・Z y^m（m ＝ 1…p）の線形写像の階数
    for p in (1, 2, 3):
        rows = []
        for m_ in range(0, p + 1):
            ym = (y[W] ** m_)
            for i in range(w):
                e = np.zeros((w, w)); e[i, :] = ym; rows.append(e.ravel())
        for j in range(w):
            e = np.zeros((w, w)); e[:, j] = 1.0; rows.append(e.ravel())
        A = np.array(rows); out["rank%d" % p] = int(np.linalg.matrix_rank(A, tol=1e-9)); out["free%d" % p] = w * w - out["rank%d" % p]
    # 目標 q_m ＝ ½μ′ y^m − m U μ y^{m−1} − (K_b y^m)_W
    def q(mm):
        ym = y ** mm; tgt = 0.5 * dmu * ym - (mm * D.U * mu * y ** (mm - 1) if mm >= 1 else 0.0)
        return (tgt - Kb @ ym)[W]
    V = [y[W], y[W] ** 2]; Q = [q(1), q(2)]
    G = np.zeros((2, 2))
    for a in range(2):
        for b in range(2):
            G[a, b] = V[a] @ Nw @ V[b] + 0.5 * (V[a] @ Q[b] + V[b] @ Q[a])
    out["G"] = G
    # 1 と y も入れた 3×3（定数 c0）：G3[a,b]、a,b ∈ {1, y, y²}
    V3 = [np.ones(w), y[W], y[W] ** 2]; Q3 = [0.5 * dmu[W] - (Kb @ np.ones(N))[W], Q[0], Q[1]]
    G3 = np.zeros((3, 3))
    for a in range(3):
        for b in range(3):
            G3[a, b] = V3[a] @ Nw @ V3[b] + 0.5 * (V3[a] @ Q3[b] + V3[b] @ Q3[a])
    out["G3"] = G3; out["eig3"] = np.linalg.eigvalsh(G3); out["eig2"] = np.linalg.eigvalsh(G)
    return out
if __name__ == "__main__":
    for base, wwin in (("4pt", 2.0), ("4pt", 3.0)):
        for N, phi in ((64, 0.5),):
            print("== 基 %s・窓 ±%g（w は時刻で 4〜7）・N=%d" % (base, wwin, N))
            for t in (0.0123, 0.0157, 0.0190):
                o = analyse(N, phi, base, wwin, t)
                print("t=%.4f：w=%d：自由度（w²−rank）：1 次式まで %d・2 次式まで %d・3 次式まで %d（rank %d・%d・%d）| G の固有値（y, y² の 2×2）%s | G3（1, y, y²）の固有値 %s" % (
                    t, o["w"], o["free1"], o["free2"], o["free3"], o["rank1"], o["rank2"], o["rank3"], np.round(o["eig2"], 4), np.round(o["eig3"], 4)))
