"""定理 188-1：(M u)′ = T u、M ＝ 対角（時間の 1 次式）、T ＝ 一定の任意の行列、K = T − ½ M′、ほかの値は区間の時間平均 c（形 P の作り）。
区間のエネルギーの変化 ＝ L (cᵀ K c ＋ Σ K_ii v_i)、v_i ＝ ⟨u_i²⟩ − c_i²。必要性：sym(K) に正の向き x が在れば、始めの値 x・短い区間で増える。補題 188-2：質量一定・K 歪対称で、形 P の作り ＝ 中点則。"""
import numpy as np
rng = np.random.default_rng(3)
def interval(m0, mp, T, u0, L, sub=4000):
    """m_i(θ) = m0_i + mp_i θ L（θ∈[0,1]）。m_i u_i' = (T_ii − m_i') u_i + Σ_{j≠i} T_ij c_j。c_j ＝ u_j の時間平均（未知）。重ね合わせで c を解く。"""
    n = m0.size; h = L / sub
    Y = np.zeros((n + n, 1 + n)); Y[:n, 0] = m0 * u0                          # 状態：q ＝ m u と、時間積分 z_j ＝ ∫ u_j dt
    Toff = T - np.diag(np.diag(T))
    def rhs(t, Y):
        m = m0 + mp * t; u = Y[:n] / m[:, None]
        dq = (np.diag(T) - mp)[:, None] * u + mp[:, None] * u                   # (m u)' = T_ii u + Σ T_ij c_j：下の c の項を別に足す
        dq = np.diag(T)[:, None] * u
        dq[:, 1:] += Toff                                                       # c_j（未知列 1+j）
        dz = u
        return np.vstack([dq, dz])
    for s in range(sub):
        t = s * h
        k1 = rhs(t, Y); k2 = rhs(t + h / 2, Y + h / 2 * k1); k3 = rhs(t + h / 2, Y + h / 2 * k2); k4 = rhs(t + h, Y + h * k3)
        Y = Y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    # c = z / L：未知列の係数
    A = np.eye(n) - Y[n:, 1:] / L; b = Y[n:, 0] / L
    c = np.linalg.solve(A, b)
    yend = Y[:, 0] + Y[:, 1:] @ c
    q1 = yend[:n]; m1 = m0 + mp * L
    # ⟨u²⟩：解いた c で、もう 1 回積分
    Yc = np.zeros(2 * n); Yc[:n] = m0 * u0; u2 = np.zeros(n)
    def rhs2(t, Yv):
        m = m0 + mp * t; u = Yv[:n] / m
        return np.concatenate([np.diag(T) * u + Toff @ c, u * u])
    Z = np.zeros(2 * n); Z[:n] = m0 * u0
    for s in range(sub):
        t = s * h
        k1 = rhs2(t, Z); k2 = rhs2(t + h / 2, Z + h / 2 * k1); k3 = rhs2(t + h / 2, Z + h / 2 * k2); k4 = rhs2(t + h, Z + h * k3)
        Z = Z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    v = Z[n:] / L - c * c
    E0 = 0.5 * np.sum(m0 * u0 ** 2); E1 = 0.5 * np.sum(q1 ** 2 / m1)
    K = T - 0.5 * np.diag(mp)
    pred = L * (c @ K @ c + np.sum(np.diag(K) * v))
    return E1 - E0, pred, c, v, u0, q1 / m1
n = 7
print("== 定理 188-1（式の一致）：乱数の密な T、質量比 約 1000 の制御体積 1 つ")
for kind in ("歪対称", "歪対称＋半負定値", "正の向きつき"):
    for seed in range(3):
        m0 = rng.uniform(0.5, 2, n); mp = rng.uniform(-0.3, 0.3, n); m0[0] = 1e-3; mp[0] = 1.0     # 制御体積 0：1e-3 → 1e-3 + L（L=1 で約 1000 倍）
        S = rng.normal(size=(n, n)); S = S - S.T
        if kind == "歪対称": K = S
        elif kind == "歪対称＋半負定値": G = rng.normal(size=(n, n)); K = S - G @ G.T * 0.2
        else: G = rng.normal(size=(n, n)); K = S + G @ G.T * 0.2 - 0.5 * np.eye(n)
        T = K + 0.5 * np.diag(mp)
        u0 = rng.normal(size=n)
        dE, pred, c, v, _, _ = interval(m0, mp, T, u0, 1.0, sub=4000)
        E0 = 0.5 * np.sum(m0 * u0 ** 2)
        print("%s seed %d：ΔE/E0 ＝ %+.4e、式 ＝ %+.4e、差 ÷ E0 ＝ %.1e、v_i の最小 %.1e、sym(K) の固有値の範囲 [%.2f, %.2f]" % (kind, seed, dE / E0, pred / E0, abs(dE - pred) / E0, v.min(), np.linalg.eigvalsh(0.5 * (K + K.T)).min(), np.linalg.eigvalsh(0.5 * (K + K.T)).max()))
print("== 必要性：sym(K) に正の向き x が在れば、始めの値 x・短い区間（L = 0.01）で増える")
for seed in range(3):
    m0 = rng.uniform(0.5, 2, n); mp = np.zeros(n)
    G = rng.normal(size=(n, n)); K = (G - G.T) + 0.3 * (G @ G.T) - 0.5 * np.eye(n)   # 対称な部分に、正の固有値が在る
    w, V = np.linalg.eigh(0.5 * (K + K.T)); x = V[:, -1]
    T = K
    dE, pred, c, v, _, _ = interval(m0, mp, T, x / np.sqrt(m0) * 0 + x, 0.01, sub=200)
    print("seed %d：sym(K) の最大の固有値 %.3f、ΔE ＝ %+.3e（> 0 なら増える）、式 %+.3e" % (seed, w[-1], dE, pred))
print("== 補題 188-2：質量一定・K 歪対称：形 P の作り ＝ 中点則（Cayley）")
for seed in range(3):
    m0 = rng.uniform(0.5, 2, n); mp = np.zeros(n); S = rng.normal(size=(n, n)); S = S - S.T; T = S; u0 = rng.normal(size=n)
    dE, pred, c, v, _, uend = interval(m0, mp, T, u0, 0.7, sub=400)
    L = 0.7; ucay = np.linalg.solve(np.diag(m0) - 0.5 * L * T, (np.diag(m0) + 0.5 * L * T) @ u0)
    print("seed %d：形 P の作りの終わりの値 − 中点則 ＝ %.1e（最大）、ΔE ＝ %.1e" % (seed, np.abs(uend - ucay).max(), dE))
