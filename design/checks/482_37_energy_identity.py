"""#482 順 37（1 ステップのエネルギーの厳密な分解）の自己点検。順 35 の模型（`482_35_moving_mass_time.py`：1 次元、動く界面、輸送 + 粘性）で、恒等式が丸めで閉じるかを見る。
E(u; M) = ½ Σ m_i u_i²。恒等式（導出は #518 の 11 節）：
 (I1) 提供側の値の輸送（M → M′）：E′(u′) − E(u) = −D_T、 D_T = ½ Σ_i (α_i β_i / m′_i)(u_i − u_{i−1})² ≥ 0、α_i = m_i − 𝓜_{i+1}、β_i = 𝓜_i。
 (I2) 力（質量を固定）：E(u + τa) − E(u) = τ Σ m a (u + τa/2)。
 (I3) 陰的な粘性の 1 段（(M + cK) U = M w + r。r は解き手の残差）：E(U) − E(w) = −c UᵀKU − ½‖U − w‖²_M + Uᵀr。
 (I4) SDIRK2（硬い極限に正確な形、γ = 1 − 1/√2、係数は凍結、質量 M、一定の力の率 a を含む）：段の率 F_i = (U_i − 入力_i)/(γτ)… を使って
      E(U_2) − E(u) = −τ Σ b_i U_iᵀKU_i + τ Σ b_i ⟨U_i, a⟩_M + ½ γ² τ² (‖F_1‖²_M − ‖F_2‖²_M)、b = (1 − γ, γ)、F_i = −M⁻¹K U_i + a。
 (I5) 鎖の形 (G_d)（C_{τ/2} → T_d → C_{τ/2}）の 1 ステップ：ΔE = −（物理：2 つの段の τ/2 Σ b_i U_iᵀKU_i）+（時間の離散：2 つの段の ½γ²(τ/2)²(‖F_1‖² − ‖F_2‖²)）− D_T。
 (I6) 試作の S1 の写し (P)：E′(U_2) − E(u) = ½ Σ (m′ − m) u²（質量の付け替え）− τ Σ b_i U_iᵀK′U_i + Σ b_i ⟨U_i, us − u⟩_{M′} + ½ γ² τ² (‖F_1‖²_{M′} − ‖F_2‖²_{M′})。

2 段の実行（道具の行を、見込みの固定より前に流す）
  1 段目 `--tools`
    (T1) 重みつきの平均の恒等式（スカラー、乱数 1000 組）：w1 x1² + w2 x2² − (w1 x1 + w2 x2)²/(w1 + w2) = (w1 w2/(w1 + w2))(x1 − x2)²（1e-12）。
    (T2) (1 − γ)(1 − 3γ) = γ²（γ = 1 − 1/√2。1e-15）：代数的な安定の行列が diag(−γ², γ²) になること。
    (T3) 質量が動かない・粘性なしで、(I1) の D_T が、提供側の値の輸送の既知の値（一様な速度で 0、1 点の山で正）を出す。

  1 段目の実行の記録（見込みの固定より前。`--tools`、1 秒未満）
    1 回目：(T3) が外れ。台本の D_T（7.284375e-03）は、エネルギーの差（7.284375e-03）と一致していた。合わなかったのは、D が手で書いた「既知の値」の式（h C (1 − C)/2 = 3.64e-03）の方。
      1 点の山では、山のセルと、その下流のセルの 2 つが、½ h C (1 − C) ずつ散逸するので、正しくは h C (1 − C)。道具の行の式を直して流し直した（台本の計算は変えていない）。
    2 回目：
    (T1) 重みつきの平均の恒等式の食い違い（乱数 1000 組）1.4e-14  当たり
    (T2) (1 − γ)(1 − 3γ) − γ² = 1.8e-16  当たり
    (T3) 提供側の輸送の散逸：一様な速度で 0.0e+00、1 点の山で 7.284375e-03（エネルギーの差 7.284375e-03、式 h C (1 − C) = 7.284375e-03）  当たり
    道具の行：(T1) 当たり  (T2) 当たり  (T3) 当たり

  2 段目（引数なし）の見込み（道具の記録のコミット 9e732ff より後、実行より前に固定）
    乱数の状態・力・残差、密度比 1・10・1e3（粘度比 1）と 1e3（粘度比 55）、界面が動く 40 ステップ。
    (I1)・(I3)・(I4)・(I4r：残差つき)・(I5)・(I6) の全てで、左辺と右辺の食い違い ÷ 始めのエネルギーが 1e-10 以下。
    根拠：どれも代数の恒等式（導出は #518 の 11 節）。1 つでも外れたら、その式の導出か台本が誤り。

  2 段目の実行の記録（f886e29 の後。約 1 秒）
    恒等式の食い違い（相対、乱数の状態、密度比 1〜1e3、動く界面、40 ステップ × 4 組の最大）：(I1) 1.0e-15  (I3) 3.8e-16  (I4) 6.8e-16  (I5) 1.4e-15  (I6) 6.2e-16  (I4r) 8.1e-16
    記録：鎖の形の 1 ステップの内わけ（乱数の状態での平均。ΔE に対する割合）：物理の散逸 0.658、提供側の輸送の散逸 0.351、時間の離散の項 -0.010
    まとめ：(I1) 当たり  (I3) 当たり  (I4) 当たり  (I5) 当たり  (I6) 当たり  (I4r) 当たり
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("m35", os.path.join(_here, "482_35_moving_mass_time.py"))
M35 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M35)
GAMMA = M35.GAMMA
B = (1.0 - GAMMA, GAMMA)


def E(u, m):
    return 0.5 * float((m * u * u).sum())


def donor(md, u, t, tau):
    m, mf, m2 = md.mass(t), md.swept(t, tau), md.mass(t + tau)
    al, be = m - np.roll(mf, -1), mf
    u2 = (al * u + be * np.roll(u, 1)) / m2
    DT = 0.5 * float((al * be / m2 * (u - np.roll(u, 1)) ** 2).sum())
    return u2, DT


def sdirk(md, u, t, tau, a=None, resid=None):
    """凍結した係数（時刻 t）の SDIRK2。戻り値：U_2 と、(物理の散逸、力の仕事、時間の離散の項、残差の仕事)。"""
    m, K = md.mass(t), md.K(t)
    A = np.diag(m) + GAMMA * tau * K
    a = np.zeros_like(u) if a is None else a
    r1 = np.zeros_like(u) if resid is None else resid[0]
    r2 = np.zeros_like(u) if resid is None else resid[1]
    w1 = u + GAMMA * tau * a
    U1 = np.linalg.solve(A, m * w1 + r1)
    F1 = (U1 - u) / (GAMMA * tau)
    w2 = u + (1.0 - GAMMA) * tau * F1 + GAMMA * tau * a
    U2 = np.linalg.solve(A, m * w2 + r2)
    F2 = (U2 - u - (1.0 - GAMMA) * tau * F1) / (GAMMA * tau)
    phys = tau * (B[0] * float(U1 @ K @ U1) + B[1] * float(U2 @ K @ U2))
    work = tau * (B[0] * float((m * U1 * a).sum()) + B[1] * float((m * U2 * a).sum()))
    tdis = 0.5 * GAMMA**2 * tau**2 * (float((m * F1 * F1).sum()) - float((m * F2 * F2).sum()))
    # 残差の仕事：段の率 F_i = −M⁻¹K U_i + a + M⁻¹ r_i /(γτ) とみなすと、τ Σ b_i U_iᵀ r_i /(γτ)
    rwork = (B[0] * float(U1 @ r1) + B[1] * float(U2 @ r2)) / GAMMA
    return U2, phys, work, tdis, rwork


def tools():
    ok = {}
    rng = np.random.default_rng(1)
    w1, w2 = rng.uniform(0.01, 5.0, 1000), rng.uniform(0.01, 5.0, 1000)
    x1, x2 = rng.standard_normal(1000), rng.standard_normal(1000)
    d = np.abs(w1 * x1**2 + w2 * x2**2 - (w1 * x1 + w2 * x2) ** 2 / (w1 + w2) - (w1 * w2 / (w1 + w2)) * (x1 - x2) ** 2).max()
    ok["T1"] = d <= 1e-12
    print("(T1) 重みつきの平均の恒等式の食い違い（乱数 1000 組）%.1e  %s" % (d, "当たり" if ok["T1"] else "外れ"))
    g = abs((1.0 - GAMMA) * (1.0 - 3.0 * GAMMA) - GAMMA**2)
    ok["T2"] = g <= 1e-15
    print("(T2) (1 − γ)(1 − 3γ) − γ² = %.1e  %s" % (g, "当たり" if ok["T2"] else "外れ"))
    md = M35.Model(32, 1.0)
    tau = 0.37 * md.h
    _, d0 = donor(md, np.full(32, 0.7), 0.0, tau)
    spike = np.zeros(32)
    spike[5] = 1.0
    u2, d1 = donor(md, spike, 0.0, tau)
    m = md.mass(0.0)
    exact = E(spike, m) - E(u2, m)
    known = md.h * 0.37 * (1.0 - 0.37)                           # 山のセルと、その下流のセルの 2 つが、½ h C (1 − C) ずつ
    ok["T3"] = abs(d0) <= 1e-15 and d1 > 0.0 and abs(d1 - exact) <= 1e-15 and abs(d1 - known) <= 1e-12
    print("(T3) 提供側の輸送の散逸：一様な速度で %.1e、1 点の山で %.6e（エネルギーの差 %.6e、式 h C (1 − C) = %.6e）  %s" % (
        d0, d1, exact, known, "当たり" if ok["T3"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in ok.items()))


def main():
    hit = {}
    rng = np.random.default_rng(4)
    worst = dict(I1=0.0, I3=0.0, I4=0.0, I5=0.0, I6=0.0, I4r=0.0)
    shares = []
    for ratio, mur in ((1.0, 1.0), (10.0, 1.0), (1e3, 1.0), (1e3, 55.0)):
        md = M35.Model(32, ratio, mu_ratio=mur)
        tau = 0.37 * md.h
        n = md.n
        for k in range(40):
            t = k * tau
            u = rng.standard_normal(n)
            a = rng.standard_normal(n)
            m, m2 = md.mass(t), md.mass(t + tau)
            # (I1)
            u2, DT = donor(md, u, t, tau)
            worst["I1"] = max(worst["I1"], abs(E(u2, m2) - E(u, m) + DT) / E(u, m))
            # (I3) 1 段、残差つき
            K = md.K(t)
            c = GAMMA * tau
            r = 1e-3 * rng.standard_normal(n) * m
            U = np.linalg.solve(np.diag(m) + c * K, m * u + r)
            lhs = E(U, m) - E(u, m)
            rhs = -c * float(U @ K @ U) - 0.5 * float((m * (U - u) ** 2).sum()) + float(U @ r)
            worst["I3"] = max(worst["I3"], abs(lhs - rhs) / E(u, m))
            # (I4) SDIRK2、一定の力の率 a つき（残差なし・残差つき）
            for key, res in (("I4", None), ("I4r", (1e-3 * rng.standard_normal(n) * m, 1e-3 * rng.standard_normal(n) * m))):
                U2, phys, work, tdis, rwork = sdirk(md, u, t, tau, a=a, resid=res)
                if res is None:
                    worst[key] = max(worst[key], abs(E(U2, m) - E(u, m) - (-phys + work + tdis)) / E(u, m))
                else:
                    # 残差つき：段の率に M⁻¹r/(γτ) が入るので、時間の離散の項は、残差を含む率で計算されている。残差の仕事を足す
                    worst[key] = max(worst[key], abs(E(U2, m) - E(u, m) - (-phys + work + tdis + rwork)) / E(u, m))
            # (I5) 鎖の形 G_d
            U_a, p1, _, t1, _ = sdirk(md, u, t, 0.5 * tau)
            U_b, DT5 = donor(md, U_a, t, tau)
            U_c, p2, _, t2, _ = sdirk(md, U_b, t + tau, 0.5 * tau)
            lhs = E(U_c, m2) - E(u, m)
            worst["I5"] = max(worst["I5"], abs(lhs - (-p1 - p2 + t1 + t2 - DT5)) / E(u, m))
            shares.append((p1 + p2, DT5, t1 + t2, lhs))
            # (I6) 試作の S1 の写し
            us, _ = donor(md, u, t, tau)
            mdK = md.K(t + tau)
            A2 = np.diag(m2) + GAMMA * tau * mdK
            au = (us - u) / tau
            U1 = np.linalg.solve(A2, m2 * (u + GAMMA * tau * au))
            F1 = (U1 - u) / (GAMMA * tau)
            Ub = np.linalg.solve(A2, m2 * (u + (1.0 - GAMMA) * tau * F1 + GAMMA * tau * au))
            F2 = (Ub - u - (1.0 - GAMMA) * tau * F1) / (GAMMA * tau)
            switch = 0.5 * float(((m2 - m) * u * u).sum())
            phys6 = tau * (B[0] * float(U1 @ mdK @ U1) + B[1] * float(Ub @ mdK @ Ub))
            trans6 = B[0] * float((m2 * U1 * (us - u)).sum()) + B[1] * float((m2 * Ub * (us - u)).sum())
            tdis6 = 0.5 * GAMMA**2 * tau**2 * (float((m2 * F1 * F1).sum()) - float((m2 * F2 * F2).sum()))
            worst["I6"] = max(worst["I6"], abs(E(Ub, m2) - E(u, m) - (switch - phys6 + trans6 + tdis6)) / E(u, m))
    for k_, v_ in worst.items():
        hit[k_] = v_ <= 1e-10
    print("恒等式の食い違い（相対、乱数の状態、密度比 1〜1e3、動く界面、40 ステップ × 4 組の最大）：" + "  ".join("(%s) %.1e" % kv for kv in worst.items()))
    sh = np.array(shares)
    print("記録：鎖の形の 1 ステップの内わけ（乱数の状態での平均。ΔE に対する割合）：物理の散逸 %.3f、提供側の輸送の散逸 %.3f、時間の離散の項 %.3f" % (
        float((-sh[:, 0] / sh[:, 3]).mean()), float((-sh[:, 1] / sh[:, 3]).mean()), float((sh[:, 2] / sh[:, 3]).mean())))
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in hit.items()))


if __name__ == "__main__":
    if "--tools" in sys.argv:
        tools()
    else:
        main()
