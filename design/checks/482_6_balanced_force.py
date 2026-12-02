"""#482 順 6（高次の勾配と両立する表面張力）の自己点検：力を「σ κ × 同じ勾配 G を体積率 c に当てた物」で作る形の、釣り合いと局所性。
2 次元・周期・32 × 32・円（半径 0.25）。小さい行列だけ（数秒）。**予測は、流す前に、このコミットに固定して push する。**

形   速度は面（スタガード）、圧力・体積率 c はセル中心。発散 D = [D_x T_x, D_y T_y]、質量 M = ρ_f h²、勾配 G = −M^{-1} D^T H_p（随伴）。
     表面張力の加速度 a = σ κ_f (G₁ c)、G₁ = −(h²)^{-1} D^T H_p（密度を掛ける前の勾配）、つまり ρ_f u_t = −G₁ p + σ κ_f G₁ c。
     T の 2 通り：(U) 切らない（周期のコンパクトな 6 次）。(C) 界面から k = 3 セル以内の面の行を単位行列の行にする（線ごとに切る）。
     密度：c から面へ算術平均（重い相 1、軽い相 1/r）。r = 1・1e3。
予測（固定）
  (B1) κ が一定（1/R）：力を射影した後の速度が丸め（最大 ≤ 1e-9 × 力の加速度の最大）。(U)・(C)、r = 1・1e3 の全て（強い：構造）
  (B2) 局所性：(C) では、力（G₁ c）は帯の外の面で厳密に 0、帯の中では 2 点の差分 (c_R − c_L)/h に一致（1e-12）。
       (U) では、界面から 4 セル以上離れた面に、最大の 1e-3 倍以上の力が残る（中）
  (B3) κ に滑らかな乱れ（κ_f = (1/R)(1 + 0.01 cos 4θ)、面の位置の角度 θ）を入れた時の、射影の後の加速度の最大（力の加速度の最大で割る）：
       記録（予測：(C) は 0.01 の程度以下。(U) は、軽い相の尾で大きくなりうる：r = 1e3 で (C) の 3 倍以上）（弱い）実行の記録  (B1) 当たり（9.7e-15〜2.0e-12）。(B2)：(C) は当たり（帯の外 5.7e-15、2 点の差分との差 2.3e-16）、**(U) は外れ**（界面から 4 セル以上の
    力は最大の 5.9e-5 倍で、予測の 1e-3 倍より小さい：6 次の A の逆行列の成分は 1 セルごとに約 0.1 倍に減る）。**(B3) は外れ**（(U) 1.96e-3・4.9e-4、
    (C) 2.2e-3・2.6e-3：切った形が良いとは言えない）。D の「切らない形は尾で悪くなる」という見込みは、この確かめでは支持されない。
"""

from __future__ import annotations

import numpy as np

INNER = np.array([-17.0, 308.0, 5178.0, 308.0, -17.0]) / 5760.0
N, R0, SIG = 32, 0.25, 1.0
H = 1.0 / N


def vof_circle(n, sub=16):
    s = (np.arange(n * sub) + 0.5) / (n * sub)
    X, Y = np.meshgrid(s, s, indexing="ij")
    ins = ((X - 0.5) ** 2 + (Y - 0.5) ** 2 < R0 ** 2).astype(float)
    return ins.reshape(n, sub, n, sub).mean(axis=(1, 3))


def line_A(n, cut):
    A = np.zeros((n, n))
    for r in range(n):
        if cut[r]:
            A[r, r] = 1.0
        else:
            for c, k in zip(INNER, (-2, -1, 0, 1, 2)):
                A[r, (r + k) % n] = c
    return A


def build(cutk):
    """Dense D (cells x faces): faces u[i, j] at x = i h (between cells i-1 and i), y centre j; v[i, j] at y = j h."""
    n = N
    xc = (np.arange(n) + 0.5) * H
    xf = np.arange(n) * H
    Xu, Yu = np.meshgrid(xf, xc, indexing="ij")
    Xv, Yv = np.meshgrid(xc, xf, indexing="ij")
    du = np.abs(np.hypot(Xu - 0.5, Yu - 0.5) - R0)
    dv = np.abs(np.hypot(Xv - 0.5, Yv - 0.5) - R0)
    bu = du <= cutk * H if cutk is not None else np.zeros((n, n), bool)
    bv = dv <= cutk * H if cutk is not None else np.zeros((n, n), bool)
    Du = np.zeros((n * n, n * n))
    Dv = np.zeros((n * n, n * n))
    idx = lambda i, j: (i % n) * n + (j % n)                   # noqa: E731
    for j in range(n):                                         # x-lines: T_x for the line of u at y_j
        Tx = np.linalg.inv(line_A(n, bu[:, j]))
        for i in range(n):                                     # cell (i, j): (U_{i+1} - U_i) / h, U = T u
            for m in range(n):
                Du[idx(i, j), idx(m, j)] += (Tx[(i + 1) % n, m] - Tx[i, m]) / H
    for i in range(n):
        Ty = np.linalg.inv(line_A(n, bv[i, :]))
        for j in range(n):
            for m in range(n):
                Dv[idx(i, j), idx(i, m)] += (Ty[(j + 1) % n, m] - Ty[j, m]) / H
    D = np.hstack([Du, Dv])
    dist = np.concatenate([du.ravel(), dv.ravel()])
    ang = np.concatenate([np.arctan2(Yu - 0.5, Xu - 0.5).ravel(), np.arctan2(Yv - 0.5, Xv - 0.5).ravel()])
    return D, dist, ang, np.concatenate([bu.ravel(), bv.ravel()])


def main():
    n = N
    c = vof_circle(n)
    cu = 0.5 * (c + np.roll(c, 1, axis=0))                     # at the u faces (between i-1 and i)
    cv = 0.5 * (c + np.roll(c, 1, axis=1))
    ok = True
    G0c = np.concatenate([((c - np.roll(c, 1, axis=0)) / H).ravel(), ((c - np.roll(c, 1, axis=1)) / H).ravel()])
    rec = {}
    for name, cutk in (("U", None), ("C", 3.0)):
        D, dist, ang, band = build(cutk)
        G1 = -D.T                                              # H_p = h², M/ρ = h²: G₁ = −D^T
        gc = G1 @ c.ravel()
        if name == "C":
            loc = float(np.abs(gc[~band]).max())
            two = float(np.abs(gc - G0c).max() / np.abs(G0c).max())
            b2c = loc <= 1e-12 and two <= 1e-12
            print("(B2) (C)：帯の外の力の最大 %.1e、2 点の差分との相対の差 %.1e" % (loc, two))
        else:
            far = float(np.abs(gc[dist >= 4 * H]).max() / np.abs(gc).max())
            b2u = far >= 1e-3
            print("(B2) (U)：界面から 4 セル以上の面の力の最大 ÷ 全体の最大 = %.2e" % far)
        for r in (1.0, 1e3):
            rho = np.concatenate([(cu + (1 - cu) / r).ravel(), (cv + (1 - cv) / r).ravel()])
            for label, kap in (("一定", np.full(gc.size, 1.0 / R0)), ("乱れ", (1.0 / R0) * (1.0 + 0.01 * np.cos(4 * ang)))):
                a = SIG * kap * gc / rho
                S = (D / rho) @ D.T
                p = np.linalg.lstsq(S, D @ a, rcond=None)[0]
                res = a - (D.T @ p) / rho                      # a − (1/ρ) G₁ p with G₁ = −D^T: sign folded into p
                rec[(name, r, label)] = float(np.abs(res).max() / np.abs(a).max())
    b1 = all(rec[(nm, r, "一定")] <= 1e-9 for nm in ("U", "C") for r in (1.0, 1e3))
    print("(B1) %s  κ 一定：射影の後の加速度 ÷ 力の加速度の最大：(U) %.1e・%.1e、(C) %.1e・%.1e（r = 1・1e3）" % (
        "当たり" if b1 else "外れ", rec[("U", 1.0, "一定")], rec[("U", 1e3, "一定")], rec[("C", 1.0, "一定")], rec[("C", 1e3, "一定")]))
    print("(B2) %s" % ("当たり" if (b2c and b2u) else "外れ"))
    b3 = rec[("C", 1e3, "乱れ")] <= 0.02 and rec[("U", 1e3, "乱れ")] >= 3 * rec[("C", 1e3, "乱れ")]
    print("(B3) %s（記録の行。予測は弱い）  κ に 1 %% の乱れ：(U) %.3e・%.3e、(C) %.3e・%.3e（r = 1・1e3）" % (
        "当たり" if b3 else "外れ", rec[("U", 1.0, "乱れ")], rec[("U", 1e3, "乱れ")], rec[("C", 1.0, "乱れ")], rec[("C", 1e3, "乱れ")]))
    ok = b1 and b2c and b2u
    print("全て当たり（B1・B2）" if ok else "外れあり（B1・B2）")


if __name__ == "__main__":
    main()
