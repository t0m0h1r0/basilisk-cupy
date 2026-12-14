"""D の順 191（#482 7686431484）の確かめ：(1) G₁₂ ＝ −½ m₁・G₂₂ ＝ −m₂（m_k ＝ Σ y^k τ、τ ＝ sym(K)＝0 の閉じ方の、y² への行の打ち切り）の代数と数、(2) 時間平均 m̄₂ ＝ ∓(ρ_h−ρ_l)U h⁴/15（4 点の基・B₂ の質量）、m̄₀・m̄₁ ＝ 0。
C の閉じ方（s55_dist.Model.K：B₂・4 点・窓 ±3・γ ＝ 0 で sym(K) ＝ 0）を使う。y はセル単位。"""
import sys, math
import numpy as np
import s55_dist as D
D.RHO_H = float(sys.argv[1]) if len(sys.argv) > 1 else 1000.0
def moments(m, t, edge):
    N = m.N; h = m.h
    K, mu, dmu, mex, info, Kb = m.K(t, diag=True)
    xe = m.edges(t)[edge]; W, d = m.window(xe); yc = d / h
    inf = info[edge]
    # 全体の K で y² への行の残り（窓の行）：τ ＝ (K y²)_W − [½μ′y² + μ ∂_t y²]、∂_t yc² ＝ −2 U yc / h
    yfull = yc
    tau = (K @ yfull ** 2)[W] - (0.5 * dmu * yfull ** 2 - 2 * D.U / h * mu * yfull)[W]
    m0 = tau.sum(); m1 = (yc[W] * tau).sum(); m2 = (yc[W] ** 2 * tau).sum()
    # G（C の定義：必要条件の行列）
    S = 0.5 * (Kb + Kb.T); Nw = S[np.ix_(W, W)]
    def qv(mm):
        ym = yfull ** mm; tgt = 0.5 * dmu * ym - (mm * D.U / h * mu * yfull ** (mm - 1) if mm >= 1 else 0.0)
        return (tgt - Kb @ ym)[W]
    V = [yc[W], yc[W] ** 2]; Q = [qv(1), qv(2)]
    G = np.array([[V[a] @ Nw @ V[b] + 0.5 * (V[a] @ Q[b] + V[b] @ Q[a]) for b in range(2)] for a in range(2)])
    return m0, m1, m2, G, np.abs(0.5 * (K + K.T)).max()
N, phi = int(sys.argv[2]) if len(sys.argv) > 2 else 64, 0.5
m = D.Model(N, phi, "4pt", wwin=3.0); h = m.h
rows = {0: [], 1: []}
ts = np.linspace(0.0301 * h, 1.0301 * h, 161)[:-1]      # 縁が 1 セル進む間（t は、帯が動く時間）
for edge in (0, 1):
    for t in ts:
        m0, m1, m2, G, symmax = moments(m, t + 0.0, edge)
        rows[edge].append((m0, m1, m2, G[0, 1], G[1, 1], symmax))
    a = np.array(rows[edge]); sc = (D.RHO_H - 1.0) * D.U
    lab = "後ろの縁" if edge == 0 else "前の縁"
    print("%s（ρ_h＝%g・N＝%d・φ＝%.1f・1 セル進む間の 160 点）：" % (lab, D.RHO_H, N, phi))
    print("   代数：max|G₁₂ + ½ m₁| ＝ %.2e、max|G₂₂ + m₂| ＝ %.2e（スケール (ρ_h−ρ_l)U ＝ %.0e）、max|sym(K)| ＝ %.1e" % (np.abs(a[:, 3] + 0.5 * a[:, 1]).max() / sc, np.abs(a[:, 4] + a[:, 2]).max() / sc, sc, a[:, 5].max() / sc))
    print("   時間平均（÷ (ρ_h−ρ_l)U）：m₀ ＝ %+.3e、m₁ ＝ %+.3e、m₂ ＝ %+.5f（D の ∓1/15 ＝ ∓0.06667）、G₁₂ ＝ %+.3e、G₂₂ ＝ %+.5f；瞬間 max|m₀| ＝ %.1e、max|m₁| ＝ %.3f" % (a[:, 0].mean() / sc, a[:, 1].mean() / sc, a[:, 2].mean() / sc, a[:, 3].mean() / sc, a[:, 4].mean() / sc, np.abs(a[:, 0]).max() / sc, np.abs(a[:, 1]).max() / sc))
