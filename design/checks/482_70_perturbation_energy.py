"""#482 順 70：有限の振幅の摂動のエネルギーの式（Reynolds–Orr の離散版）の確かめ。門つき（`_template.entry3`）。**新しい方式の候補は出さない。** 恒等式と、数値の項の式の確かめだけ。
小さい抽象の系（行列）と、1 次元の周期の格子。**D の小さい模型で、試作ではない。未監修。**

式（本文は #518 の 31 節）
  空間だけ離散した系：M u′ = −N(F(u)) u − K u − G p + f、D u = 0。N(F)：流束 F で運ぶ作用素（F は u の 1 次）。基の流れ U（定常の解）のまわりの摂動 δ = u − U。
  条件 (A1) N(F) が、どの F についても M の内積で歪対称、(A2) G = −M⁻¹Dᵀ（圧力の仕事 = 0）、(A3) K が対称・非負、の下で
    d/dt (½ δᵀMδ) = P_h(δ) − D_h(δ)、 P_h(δ) = −δᵀ N(F(δ)) U（物理の生成）、 D_h(δ) = δᵀKδ（物理の散逸）。非線形の項 δᵀN(F(δ))δ と、基の流れが運ぶ項 δᵀN(F(U))δ は 0。
  1 ステップの数値の項の定義：N_num = ΔE − τ [P_h(δ̄) − D_h(δ̄)]、δ̄ = (δⁿ + δⁿ⁺¹)/2。
    陰的な中点の形：N_num = 0。後退オイラー：ΔE = τ[P_h − D_h](δⁿ⁺¹) − ½‖Δδ‖²_M。
  時間の散逸が、振動しながら育つモード（振動数 ω、成長率 σ）を抑える大きさ：補正の 2 段の形（γ = 1 − 1/√2）は |R(iy)|² = 1 − γ⁴ y⁴ + O(y⁶)：振幅の成長率の欠け ≈ γ⁴ ω⁴ τ³/2。
  歪対称でない（保存の）形：δᵀ N_div(F) δ = ½ Σ δ² (D F)：流束の（運動量の制御体積での）発散が 0 でないと、符号の定まらない項 = 偽の生成（か偽の散逸）。成長率は ½ max|D F| 以下。

2 段の実行
  1 段目 `--tools`
    (T1) 恒等式（空間だけ）：乱数の歪対称な N・対称な K・基の流れで、dE/dt と P_h − D_h の差が 1e-10 以下（数値の微分ではなく、右辺を直接に内積）。
    (T2) 陰的な中点の形で N_num が丸め（|N_num| ≤ 1e-10 × τ|P_h|）。後退オイラーで N_num + ½‖Δδ‖² − τ[(P−D)(δⁿ⁺¹) − (P−D)(δ̄)] が丸め。
    (S1 感度) 判定の量 χ = N_num/(τ P_h) が、形を見分ける：中点で |χ| ≤ 1e-8、後退オイラーで |χ| ≥ 1e-4。
       〔1 回目は「後退オイラーで χ ≤ −1e-4」と置いて外れた（χ = +0.53）：中点で測った収支からのずれ N_num には、散逸 −½‖Δδ‖² のほかに、
        収支を測る時刻のずれ τ[(P − D)(δⁿ⁺¹) − (P − D)(δ̄)]（符号は定まらない）が入る。乱数の系では生成 P_h の符号も定まらない。D が符号を取り違えた。大きさで見分ける行に直した。〕
  1 段目の実行の記録
    1 回目（コミット 26dfd2b。読む行は流していない）：T1 1.3e-15・T2 3.4e-16 は当たり。**S1 感度 外れ**（中点 −3.4e-16、後退オイラー +5.303e-01）：上の注のとおり、行の線の誤り（D）。
    2 回目（コミット c17f80a。`--tools` を単独の命令で、終了の値 0）：
      (T1) 空間だけの恒等式：δᵀ(右辺) と P_h − D_h の差の最大 1.3e-15  当たり
      (T2) 中点の形の N_num（τ|P_h| に対して）と、後退オイラーの恒等式の残りの最大 3.4e-16  当たり
      (S1 感度) 判定の量 χ：中点 -3.4e-16、後退オイラー 5.303e-01  当たり
  2 段目（引数なし）の見込み：下の PRED。
  2 段目の実行の記録
    (W1) 振幅の成長率の欠け ÷ (γ⁴ω⁴τ³/2)：ωτ = 0.4・0.2・0.1 で 4.990・9.170・17.433  外れ
    （記録）後退オイラー：成長率の欠け ÷ σ（ωτ = 0.4・0.2・0.1）3.842・1.995・1.002
    （記録）陰的な中点：成長率の欠け ÷ σ（ωτ = 0.4・0.2・0.1）0.038・0.010・0.002
    (W2) 保存の形の対称な部分の最大の固有値 1.5702、½ max|D F| = 1.5702（比 1.000）。歪対称に分けた形 0.0e+00  当たり
    （記録）振動数 ÷ 成長率 = 3 の時、上流寄りの 3 次の空間の散逸が成長率の 5 % 以下になる 1 波長あたりの点の数 ≥ 10.7
    （記録）振動数 ÷ 成長率 = 10 の時、上流寄りの 3 次の空間の散逸が成長率の 5 % 以下になる 1 波長あたりの点の数 ≥ 16.0
    （記録）振動数 ÷ 成長率 = 30 の時、上流寄りの 3 次の空間の散逸が成長率の 5 % 以下になる 1 波長あたりの点の数 ≥ 23.1
    **W1：外れ**（4.99・9.17・17.43：欠けは τ³ ではなく、主に τ²）。**W2：当たり。**
    W1 の外れの中身（流した後の導出。見込みではない）：log R(z) = z + c₃ z³ + …、c₃ = 3γ² − 2γ³ − 1/6 = 0.0404。z = (σ + iω)τ の実部から、成長率の欠け = 3 c₃ σ ω² τ² + γ⁴ ω⁴ τ³/2。
      D は 1 つ目の項（σ に比例、τ の 2 次）を落としていた。この式での比は 5.12・9.23・17.5 で、記録と 3 % 以内。
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _template import entry3  # noqa: E402

GAM = 1.0 - 1.0 / math.sqrt(2.0)

PRED = {
    "W1 2 段の形が、振動しながら育つモードを抑える大きさ": {
        "線": "2 × 2 の線形の系（成長率 σ = 0.05、振動数 ω = 1）を、補正と同じ 2 段の形で進めた時の、振幅の成長率の欠け（厳密 − 数値）÷（γ⁴ ω⁴ τ³/2）が、ωτ = 0.4・0.2・0.1 で [0.8, 1.2]",
        "見積もり": "安定関数 R(z) = (1 + (1 − 2γ)z)/(1 − γz)²：|R(iy)|² = (1 + (1 − 2γ)² y²)/(1 + γ² y²)²、2γ² = (1 − 2γ)² なので y² の項が消え、1 − γ⁴ y⁴。振幅の率は、その半分 ÷ τ。σ の分の補正は στ = 0.02 以下で 1 割未満",
        "感度": "S1 感度",
        "時刻": "該当しない：線形の系の 1 ステップの倍率（固有値）の読み",
    },
    "W2 歪対称でない（保存の）形の、偽の生成の上界": {
        "線": "1 次元・周期・中心の流束の保存の形 u_t = −D(F ⊙ I u)（N = 64、F = 1 + 0.5 sin(2πx)：離散の発散が 0 でない）：作用素の、内積についての対称な部分の最大の固有値（= エネルギーの成長率の上界 ÷ 2）が、½ max|D F| の [0.9, 1.01] 倍。歪対称に分けた形では 1e-12 以下",
        "見積もり": "δᵀ D(F ⊙ I δ) = ½ Σ δ_i δ_{i+1}(F_{i+1/2} − F_{i−1/2})/h の形：対称な部分は、発散を対角の近くに持つ行列で、最大の固有値は ½ max|D F| に、なめらかな F では h の程度の差で近い",
        "感度": "S1 感度",
        "時刻": "該当しない：作用素の固有値",
    },
}


def system(n=12, seed=1):
    rng = np.random.default_rng(seed)
    S = []
    for _ in range(n):
        A = rng.normal(size=(n, n))
        S.append(0.3 * (A - A.T))                                      # 歪対称
    B = rng.normal(size=(n, n))
    K = 0.2 * (B @ B.T) / n                                            # 対称・非負
    U = rng.normal(size=n)
    N = lambda w: sum(w[i] * S[i] for i in range(n))                   # noqa: E731  N(F(w))：w の 1 次、どの w でも歪対称
    f = N(U) @ U + K @ U                                               # U が定常の解になる力
    rhs = lambda u: -N(u) @ u - K @ u + f                              # noqa: E731
    P = lambda d: float(-d @ (N(d) @ U))                               # noqa: E731
    Dh = lambda d: float(d @ (K @ d))                                  # noqa: E731
    return n, N, K, U, rhs, P, Dh


def newton(G, x0, it=60):
    x = x0.copy()
    for _ in range(it):
        g = G(x)
        if np.abs(g).max() < 1e-14:
            break
        J = np.empty((x.size, x.size))
        for j in range(x.size):
            e = np.zeros(x.size)
            e[j] = 1e-7
            J[:, j] = (G(x + e) - g) / 1e-7
        x = x - np.linalg.solve(J, g)
    return x


def step(kind, u, tau, rhs):
    if kind == "mid":
        return newton(lambda y: y - u - tau * rhs(0.5 * (u + y)), u)
    return newton(lambda y: y - u - tau * rhs(y), u)                    # 後退オイラー


def tools():
    ok = {}
    n, N, K, U, rhs, P, Dh = system()
    rng = np.random.default_rng(4)
    w1 = 0.0
    for _ in range(5):
        d = 0.3 * rng.normal(size=n)
        w1 = max(w1, abs(float(d @ rhs(U + d)) - (P(d) - Dh(d))))
    ok["T1"] = w1 <= 1e-10
    print("(T1) 空間だけの恒等式：δᵀ(右辺) と P_h − D_h の差の最大 %.1e  %s" % (w1, "当たり" if ok["T1"] else "外れ"))
    chi, w2 = {}, 0.0
    tau = 0.05
    for kind in ("mid", "be"):
        d0 = 0.2 * rng.normal(size=n)
        u1 = step(kind, U + d0, tau, rhs)
        d1 = u1 - U
        db = 0.5 * (d0 + d1)
        dE = 0.5 * float(d1 @ d1 - d0 @ d0)
        Nnum = dE - tau * (P(db) - Dh(db))
        chi[kind] = Nnum / (tau * P(db))
        if kind == "mid":
            w2 = max(w2, abs(Nnum) / (tau * abs(P(db))))
        else:
            w2 = max(w2, abs(Nnum + 0.5 * float((d1 - d0) @ (d1 - d0)) - tau * ((P(d1) - Dh(d1)) - (P(db) - Dh(db)))))
    ok["T2"] = w2 <= 1e-9
    print("(T2) 中点の形の N_num（τ|P_h| に対して）と、後退オイラーの恒等式の残りの最大 %.1e  %s" % (w2, "当たり" if ok["T2"] else "外れ"))
    ok["S1 感度"] = abs(chi["mid"]) <= 1e-8 and abs(chi["be"]) >= 1e-4
    print("(S1 感度) 判定の量 χ：中点 %.1e、後退オイラー %.3e  %s" % (chi["mid"], chi["be"], "当たり" if ok["S1 感度"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


def main():
    # W1
    sig, om = 0.05, 1.0
    R = lambda z: (1.0 + (1.0 - 2.0 * GAM) * z) / (1.0 - GAM * z) ** 2   # noqa: E731
    w1 = []
    for y in (0.4, 0.2, 0.1):
        tau = y / om
        num = math.log(abs(R((sig + 1j * om) * tau))) / tau
        w1.append((sig - num) / (GAM**4 * om**4 * tau**3 / 2.0))
    print("(W1) 振幅の成長率の欠け ÷ (γ⁴ω⁴τ³/2)：ωτ = 0.4・0.2・0.1 で %s  %s" % ("・".join("%.3f" % x for x in w1), "当たり" if all(0.8 <= x <= 1.2 for x in w1) else "外れ"))
    for name, Rf in (("後退オイラー", lambda z: 1.0 / (1.0 - z)), ("陰的な中点", lambda z: (1.0 + z / 2) / (1.0 - z / 2))):
        out = []
        for y in (0.4, 0.2, 0.1):
            tau = y / om
            out.append((sig - math.log(abs(Rf((sig + 1j * om) * tau))) / tau) / sig)
        print("    （記録）%s：成長率の欠け ÷ σ（ωτ = 0.4・0.2・0.1）%s" % (name, "・".join("%.3f" % x for x in out)))
    # W2
    n = 64
    h = 1.0 / n
    xf = (np.arange(n) + 0.5) * h                                       # 面 i + 1/2
    F = 1.0 + 0.5 * np.sin(2 * np.pi * xf)
    I = 0.5 * (np.eye(n) + np.roll(np.eye(n), 1, axis=1))               # (I u)_{i+1/2} = (u_i + u_{i+1})/2
    D = (np.eye(n) - np.roll(np.eye(n), -1, axis=1)) / h                # (D g)_i = (g_{i+1/2} − g_{i−1/2})/h
    Ndiv = D @ (F[:, None] * I)
    divF = D @ F
    Nskew = Ndiv - 0.5 * np.diag(divF)                                  # 歪対称に分けた形：½[D(F I u) + (F ⊙ 差)] = N_div − ½ diag(D F)
    lam_div = float(np.linalg.eigvalsh(-0.5 * (Ndiv + Ndiv.T)).max())
    lam_skw = float(np.abs(np.linalg.eigvalsh(-0.5 * (Nskew + Nskew.T))).max())
    bound = 0.5 * float(np.abs(divF).max())
    ok2 = 0.9 <= lam_div / bound <= 1.01 and lam_skw <= 1e-12
    print("(W2) 保存の形の対称な部分の最大の固有値 %.4f、½ max|D F| = %.4f（比 %.3f）。歪対称に分けた形 %.1e  %s" % (lam_div, bound, lam_div / bound, lam_skw, "当たり" if ok2 else "外れ"))
    # 記録：空間の数値の散逸（上流寄りの 3 次）と物理の成長の比（式の値）
    for ratio in (3.0, 10.0, 30.0):
        npw = 2 * np.pi * (ratio / 0.6) ** (1.0 / 3.0)
        print("    （記録）振動数 ÷ 成長率 = %g の時、上流寄りの 3 次の空間の散逸が成長率の 5 %% 以下になる 1 波長あたりの点の数 ≥ %.1f" % (ratio, npw))


if __name__ == "__main__":
    entry3(tools, main, PRED, __file__)
