"""#482 順 45（荷重のかかる主張の、別の方法での確かめ直し）。**前の台本を読み込まない**（この台本だけで閉じる）。門つき（`_template.run_gated`）。

(A) 主張「面ごとに密度を 1 つ持つ射影は、密度が跳び、界面に沿う圧力の勾配が在ると、斜めの界面で内部 1 次」（#513 の 10 節）
    前の方法：2 次元・周期・製造した圧力の場・疎行列の直接解。C の方法：正方形・Dirichlet・30° の界面。
    **ここでの方法**：45° の界面（x + y = 一定）。格子は対角の向きのずらし (i, j) → (i + 1, j − 1) で不変なので、p_{ij} = P(m) e^{iκ(i − j)}（m = i + j）と置くと、
      5 点の式は 1 次元の差分方程式  β_{m+½}(c P_{m+1} − P_m) + β_{m−½}(c P_{m−1} − P_m) = 0、 c = cos κ、κ = k_t h/√2  に**厳密に**帰着する（右辺なし）。
      連続の問題：p = e^{i k_t t} q(n)、q″ = k_t² q、界面で q と β q′ が連続。両端で Dirichlet（正しい値）。読む量：界面から離れた行での |P_m − q(n_m)| の最大と次数。
      面の係数は 2 通り：試作の形（両隣のセルの密度の平均）と、双対のセルの面積の割合。
(B) 主張「界面の位置を δ ずらした時の解の変化は、跳びの条件 [q₁] = −[ρ] F_n、[β q₁′] = ∂_s([β] ∂_s p) で決まる」（定理 27-1）
    **ここでの方法**：(A) の連続の問題の厳密解を記号で書き、界面の位置で微分した物と、定理の跳びの条件から解いた q₁ が一致するかを、記号の計算で（数値の点でも）。
(C) 主張「表し方の切り替えで、発散と運動量が変わらない」（順 14 の定理 1。条件：重み H_v = h Tᵀ1、T が結ぶ点は同じ相）
    **ここでの方法**：代数だけ。乱数の T（相ごとの塊に分かれた物と、相をまたぐ物）で、Σ ρ_v H_v u_v と h Σ ρ_j U_j の差が、式 h Σ_j Σ_v (ρ_v − ρ_j) T_{jv} u_v に等しいこと。
(D) 主張「試作の S1 の形 = Q T + E、‖E‖ ≤ (1 − γ)²/(4γ)、‖S1‖_{M → M′} ≤ 1 + 0.4268 √κ」（順 38）と、提供側の輸送の補題（順 35）
    **ここでの方法**：可換でない記号（R・T）での展開、E の最大の微積分、乱数の一般の例（質量を配り直す輸送・乱数の K・拘束）での上界。
(E) 主張「力を、切れたセルの 2 つの面に配ると、振動数に 1 次の誤差」（順 41）
    **ここでの方法**：遠い壁つきの 3 重対角の解きを使わず、界面の両側で減衰する解 A μ^{|m|} を仮定して、界面のまわりの 3 つのセルの式だけを解く（3 元の連立）。
      記録（PR #523 の `design/checks/482_41_growth_rates.py` の頭の注の「2 段目・3 段目の実行の記録」の (R2)・(R3)・(F1) の行）の値と比べる。

2 段の実行
  1 段目 `--tools`（答えの分かっている行）
    (T1) (A)：密度比 1 で 2 次（[1.9, 2.1]。3 つの界面の位置）。κ = 0 かつ密度比 1 で、線形の解に丸めで一致。
    (T2) (B)：β が跳ばない時、∂q/∂n_Γ ≡ 0（記号）。
    (T3) (C)：T = 単位行列で差が 0。 (D)：R と T が数（可換）の時、S1 = Q T + E が数値で成り立つ（乱数 100 組、1e-12）。
    (T4) (E)：力を界面の面だけに置き、a = 0 の時、閉じた式 K_eff = k̃/√(1 + k̃²/4)（表面張力だけ。密度比 1・10・1e3）に 1e-12 で一致。
    (T5) 通し（値は出さない）：読む行の全ての組を小さい大きさで。

  1 段目の実行の記録（見込みの固定より前。`--tools` を単独の命令で流し、終了の値 0 を確かめた。1 秒未満）
    (T1) (A) 密度比 1：最後の 2 組の次数 2.00/2.00・2.00/2.00・2.00/2.00。κ → 0 での誤差 8.4e-15  当たり
    (T2) (B) β が跳ばない時：差（左・右）= 0・0  当たり
    (T3) (C) T = 単位行列での差 6.8e-21。(D) 数（可換）の時の S1 − (Q T + E) の最大 3.3e-16  当たり
    (T4) (E) a = 0・力は界面の面だけ：閉じた式との差（相対）の最大 6.7e-15  当たり
    (T5) 通し（値は出さない）：有限 True  当たり
    道具の行：(T1) 当たり  (T2) 当たり  (T3) 当たり  (T4) 当たり  (T5) 当たり

  2 段目（引数なし。門を通る）の見込み（道具の記録のコミット 9fb03e9 より後、実行より前に固定。線は動かさない）
    「確かめ直しが、前の主張と合う」ことを見込みにする。**1 つでも外れたら、そこで止めて、食い違いを事実として書く（直すのはその後）。**
    (A1) 45° の界面の 1 次元の帰着、密度比 10・1e3、面の係数 2 通り、界面の位置 3 通り：誤差の次数（N = 128 → 256 → 512 の 2 組）が全て [0.7, 1.3]（前の主張：内部 1 次）。
    (A0) 沿う向きの変化なし（κ → 0）：次数 1.7 以上か、誤差が丸め（前の主張：法線の向きだけの場では、平らな界面で 2 次）。
    (B1) 厳密解の ∂q/∂n_Γ と、定理 27-1 の跳びの条件から解いた q₁ が一致（数値の点での相対の差 1e-20 以下）。感度は 0 でない（1e-3 より大きい）。
    (C1) T が相ごとの塊に分かれていれば、運動量の差は丸め（1e-12）。相をまたぐ T では、差が式 h Σ (ρ_v − ρ_j) T_{jv} u_v に一致し（1e-12）、9 割以上の組で 1e-3 を超える。
    (D1) 可換でない記号で S1 = Q T + E（差が 0）。E の最大が (1 − γ)²/(4γ) = (2 + √2)/8。重みつきの平均の恒等式。乱数の一般の例 2000 組で、‖S1‖ ≤ 上界、‖T‖ ≤ 1、かつ ‖S1‖ の最大が 1.5 を超える。
    (E1) 記録の 5 行（PR #523 の `482_41_growth_rates.py` の頭の注：(R2) の 3 行、(R3) の 1 行目、(F1) の 1 行目）の 5 つの値の全てを、1 %% 以内で再現（記録は 3 桁の表示）。

  2 段目の実行の記録（5fbe930 の後。門を通して流した。約 1 秒）
    (A) 密度比 10、面の係数 両隣のセルの平均：界面の位置 0.05・-0.11・0.137 ごとの誤差（N = 32〜512）と次数：1.14e-03・2.75e-04・6.51e-05・2.42e-05・1.26e-05（2.05・2.08・1.43・0.94） ｜ 9.31e-04・2.35e-04・1.33e-04・6.84e-05・3.77e-05（1.99・0.82・0.95・0.86） ｜ 1.17e-03・2.88e-04・7.04e-05・1.69e-05・6.92e-06（2.02・2.03・2.06・1.29）
    (A) 密度比 10、面の係数 双対のセルの面積：界面の位置 0.05・-0.11・0.137 ごとの誤差（N = 32〜512）と次数：1.14e-03・2.81e-04・6.62e-05・1.96e-05・9.82e-06（2.02・2.08・1.76・1.00） ｜ 9.41e-04・2.01e-04・1.07e-04・5.43e-05・2.46e-05（2.22・0.91・0.99・1.14） ｜ 1.17e-03・2.90e-04・7.14e-05・1.76e-05・5.40e-06（2.01・2.02・2.02・1.70）
    (A) 密度比 1000、面の係数 両隣のセルの平均：界面の位置 0.05・-0.11・0.137 ごとの誤差（N = 32〜512）と次数：1.15e-03・2.86e-04・7.13e-05・1.77e-05・4.40e-06（2.01・2.01・2.01・2.01） ｜ 1.03e-03・2.53e-04・6.16e-05・1.49e-05・3.54e-06（2.03・2.04・2.05・2.07） ｜ 1.17e-03・2.92e-04・7.28e-05・1.82e-05・4.53e-06（2.00・2.00・2.00・2.00）
    (A) 密度比 1000、面の係数 双対のセルの面積：界面の位置 0.05・-0.11・0.137 ごとの誤差（N = 32〜512）と次数：1.15e-03・2.86e-04・7.13e-05・1.78e-05・4.43e-06（2.01・2.01・2.00・2.01） ｜ 1.02e-03・2.52e-04・6.19e-05・1.53e-05・3.75e-06（2.02・2.03・2.02・2.03） ｜ 1.17e-03・2.92e-04・7.28e-05・1.82e-05・4.54e-06（2.00・2.00・2.00・2.00）
    (A0) 沿う向きの変化なし（κ → 0）、密度比 1e3、両隣の平均：4.44e-15・9.10e-15・1.38e-14・3.10e-14（-1.04・-0.60・-1.17） ｜ 1.89e-15・6.77e-15・1.22e-14・1.21e-14（-1.84・-0.85・0.01） ｜ 5.44e-15・1.04e-14・1.40e-14・4.13e-14（-0.94・-0.42・-1.56）
    (B) 厳密解の ∂q/∂n_Γ と、定理 27-1 の跳びの条件から解いた q₁ の差：記号の簡約（左）0、（右）0 でない。数値の点での相対の差の最大 2.8e-16。感度 |∂q/∂n_Γ|（n = 0.3、β の比 40）= 3.849e-05
    (C) 相ごとの塊に分かれた T（200 組）：運動量の差（相対）の最大 5.3e-16 ｜ 相をまたぐ T（200 組）：差と式の食い違いの最大 6.9e-16、差が 1e-3 を超える割合 0.72
    (D) 可換でない記号での S1 − (Q T + E) = 0。E の最大（x = 1/2）= (gamma - 1)**2/(4*gamma)。γ = 1 − 1/√2 での値 − (2 + √2)/8 = 0。重みつきの平均の恒等式の差 = 0
        乱数の一般の例 2000 組：‖S1‖ ÷ 上界 の最大 0.7445、輸送の ‖T‖ の最大 1.000000000000、‖S1‖ の最大 5.491
    (E) R2 毛管波 a=0.5 密度比 1：この台本 -1.957e-01・-9.879e-02・-4.936e-02・-2.463e-02・-1.229e-02 ｜ 記録 -1.96e-01・-9.88e-02・-4.94e-02・-2.46e-02・-1.23e-02 ｜ 相対の差の最大 1.4e-03
    (E) R2 毛管波 a=0.5 密度比 10：この台本 -1.372e-01・-5.493e-02・-2.246e-02・-9.749e-03・-4.475e-03 ｜ 記録 -1.37e-01・-5.49e-02・-2.25e-02・-9.75e-03・-4.48e-03 ｜ 相対の差の最大 1.9e-03
    (E) R2 毛管波 a=0.5 密度比 1e3：この台本 -1.035e-01・-3.107e-02・-8.477e-03・-2.238e-03・-5.923e-04 ｜ 記録 -1.04e-01・-3.11e-02・-8.48e-03・-2.24e-03・-5.92e-04 ｜ 相対の差の最大 4.8e-03
    (E) R3 重力 a=0 密度比 10 力 1/2・1/2：この台本 -1.747e-01・-9.297e-02・-4.783e-02・-2.424e-02・-1.220e-02 ｜ 記録 -1.75e-01・-9.30e-02・-4.78e-02・-2.42e-02・-1.22e-02 ｜ 相対の差の最大 1.8e-03
    (E) F1 重力 a=0 密度比 10 跳びの形 (3/2, −1/2)：この台本 +8.565e-02・+6.757e-02・+4.105e-02・+2.249e-02・+1.175e-02 ｜ 記録 +8.56e-02・+6.76e-02・+4.11e-02・+2.25e-02・+1.18e-02 ｜ 相対の差の最大 4.1e-03
    まとめ：(A1) 外れ  (A0) 当たり  (B1) 外れ  (C1) 外れ  (D1) 当たり  (E1) 当たり
    外れ 3（A1・B1・C1）、当たり 3（A0・D1・E1）。**食い違いの事実（ここで止めて書く。主張・設計は、まだ直さない）**
      (A1) **前の主張（内部 1 次）と、この帰着の読みが合わない**。ポテンシャルの最大の誤差（界面から L/4 以上の行）の次数は、
           密度比 1e3：面の係数 2 通り・界面の位置 3 通りの全てで 2.00〜2.07（N = 32〜512 の 4 組とも）。1 次は見えない。
           密度比 10：粗い側は 2 次（1.99〜2.22）、細かい側で 1 次に近づく（最後の 2 組：1.43・0.94、0.95・0.86、2.06・1.29〔両隣の平均〕、1.76・1.00、0.99・1.14、2.02・1.70〔双対のセル〕）。
           誤差の大きさは、N = 512 で 4e-06〜4e-05（解の大きさは 1）。
           前の読み（#513 の 10.2 節の (H)：傾き 1:2 の界面・製造した圧力の場・流束の誤差で、密度比 10・1e3 とも 0.98〜1.02）とも、C の読み（30°、密度比 1000 で 1.09・1.07）とも違う。
           違う点は 3 つ在る（界面の傾き 45°、右辺なしの問題で端から駆動、読む量がポテンシャルの最大）。**どれが効いているかは、まだ分けていない。**
      (B1) 中身：左の領域の差は記号で 0。右の領域は記号の簡約が 0 にならなかったが、数値の 4 点での相対の差は 2.8e-16（倍精度の丸め）。
           線（1e-20）は、D が点の値を倍精度の数で代入したので、届くはずが無かった（線の置き方の誤り）。感度 3.8e-05 も、線（1e-3 より大きい）の外（大きさを見積もらずに置いた）。
      (C1) 中身：塊に分かれた T では差が丸め（5.3e-16）、相をまたぐ T では差が式に一致（6.9e-16）。「9 割以上の組で 1e-3 を超える」は 0.72 で外れ
           （乱数で、塊の密度が全て同じになる組が在る。D が頻度を見積もらずに置いた線）。
"""

from __future__ import annotations

import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

GAMMA = 1.0 - 1.0 / math.sqrt(2.0)
SQ2 = math.sqrt(2.0)


# ----------------------------------------------------------- (A) -----------------------------------------------------------
def _g(sig):
    """単位の正方形の中の、x + y < σ の面積。"""
    sig = np.asarray(sig, float)
    return np.where(sig <= 0.0, 0.0, np.where(sig <= 1.0, 0.5 * sig**2, np.where(sig <= 2.0, 1.0 - 0.5 * (2.0 - sig) ** 2, 1.0)))


def exact_q(n, n_gam, n_a, n_b, k, r):
    """q″ = k² q、q(n_a) = 1、q(n_b) = 0、界面 n_gam で q と β q′ が連続（β = 1：n < n_gam、β = r：n > n_gam）。"""
    A = np.array([[math.cosh(k * (n_a - n_gam)), math.sinh(k * (n_a - n_gam))],
                  [math.cosh(k * (n_b - n_gam)), math.sinh(k * (n_b - n_gam)) / r]])
    a, b1 = np.linalg.solve(A, np.array([1.0, 0.0]))
    n = np.asarray(n, float)
    return np.where(n < n_gam, a * np.cosh(k * (n - n_gam)) + b1 * np.sinh(k * (n - n_gam)), a * np.cosh(k * (n - n_gam)) + (b1 / r) * np.sinh(k * (n - n_gam)))


def reduced_error(N, r, n_gam, form, k=2.0 * math.pi, L=0.5):
    h = 1.0 / N
    mR = int(math.ceil(L * SQ2 / h))
    ms = np.arange(-mR - 1, mR)                                  # セルの m。中心の n = (m + 1) h / √2
    nm = (ms + 1) * h / SQ2
    s = SQ2 * n_gam / h                                          # 界面：x + y = s h
    fc = _g(s - ms)                                              # セルの重い相の割合
    rho_c = fc + (1.0 - fc) / r
    if form == "proto":
        rho_f = 0.5 * (rho_c[:-1] + rho_c[1:])                   # 面（m と m + 1 の間）
    else:
        fd = _g(s - (ms[:-1] + 0.5))                             # 双対のセル（角の和 m + 1/2）
        rho_f = fd + (1.0 - fd) / r
    bf = 1.0 / rho_f
    c = math.cos(k * h / SQ2)
    q = exact_q(nm, n_gam, nm[0], nm[-1], k, r)
    nn = ms.size
    A = np.zeros((nn, nn))
    b = np.zeros(nn)
    A[0, 0] = A[-1, -1] = 1.0
    b[0], b[-1] = q[0], q[-1]
    for i in range(1, nn - 1):
        A[i, i] = -(bf[i] + bf[i - 1])
        A[i, i + 1] = c * bf[i]
        A[i, i - 1] = c * bf[i - 1]
    P = np.linalg.solve(A, b)
    far = np.abs(nm - n_gam) >= 0.25 * L
    return float(np.abs(P - q)[far].max())


def reduced_orders(r, n_gam, form, Ns=(32, 64, 128, 256, 512)):
    e = [reduced_error(N, r, n_gam, form) for N in Ns]
    return e, [math.log2(e[i] / e[i + 1]) for i in range(len(e) - 1)]


# ----------------------------------------------------------- (B) -----------------------------------------------------------
def sensitivity_symbolic(jump=True):
    """厳密解の ∂q/∂n_Γ と、定理 27-1 の跳びの条件から解いた q₁ の差（記号）。戻り値：2 つの領域での差を簡約した物と、数値の点での差の最大。"""
    import sympy as sp
    n, ng, k, na, nb = sp.symbols("n n_Gamma k n_a n_b", real=True)
    b1, b2 = sp.symbols("beta1 beta2", positive=True)
    if not jump:
        b2 = b1
    a, c1 = sp.symbols("a c1")
    sol = sp.solve([a * sp.cosh(k * (na - ng)) + c1 * sp.sinh(k * (na - ng)) - 1,
                    a * sp.cosh(k * (nb - ng)) + (b1 / b2) * c1 * sp.sinh(k * (nb - ng))], [a, c1], dict=True)[0]
    qL = sol[a] * sp.cosh(k * (n - ng)) + sol[c1] * sp.sinh(k * (n - ng))
    qR = sol[a] * sp.cosh(k * (n - ng)) + (b1 / b2) * sol[c1] * sp.sinh(k * (n - ng))
    dL, dR = sp.diff(qL, ng), sp.diff(qR, ng)
    # 定理 27-1：各相で q₁″ = k² q₁、q₁(n_a) = q₁(n_b) = 0、界面で [q₁] = −[ρ] F_n、[β q₁′] = −k² [β] q(n_Γ)（[·] = 右 − 左、F_n = β q′、ρ = 1/β）
    Fn = b1 * sp.diff(qL, n).subs(n, ng)
    qg = qL.subs(n, ng)
    A1, A2 = sp.symbols("A1 A2")
    q1L = A1 * sp.sinh(k * (n - na))
    q1R = A2 * sp.sinh(k * (n - nb))
    eqs = [(q1R - q1L).subs(n, ng) + (1 / b2 - 1 / b1) * Fn,
           (b2 * sp.diff(q1R, n) - b1 * sp.diff(q1L, n)).subs(n, ng) + k**2 * (b2 - b1) * qg]
    s2 = sp.solve(eqs, [A1, A2], dict=True)[0]
    q1L, q1R = q1L.subs(s2), q1R.subs(s2)
    vals = {k: 2 * sp.pi, na: -sp.Rational(1, 2), nb: sp.Rational(1, 2), ng: sp.Rational(7, 50), b1: 1, b2: 40}
    worst = 0.0
    for nv, (d, q1) in ((-0.3, (dL, q1L)), (-0.05, (dL, q1L)), (0.2, (dR, q1R)), (0.45, (dR, q1R))):
        v = complex((d - q1).subs(vals).subs(n, nv).evalf(30))
        ref = complex(d.subs(vals).subs(n, nv).evalf(30))
        worst = max(worst, abs(v) / max(abs(ref), 1e-300) if abs(ref) > 0 else abs(v))
    return sp.simplify(dL - q1L), sp.simplify(dR - q1R), worst, float(abs(complex(dR.subs(vals).subs(n, 0.3).evalf(30))))


# ----------------------------------------------------------- (C) -----------------------------------------------------------
def carry_defect(rng, blocks, cross):
    """T（流束 = T × 点の値）、H_v = h Tᵀ1。Σ ρ_v H_v u_v − h Σ ρ_j U_j と、式 h Σ_j Σ_v (ρ_v − ρ_j) T_{jv} u_v。"""
    h = 0.1
    sizes = blocks
    nn = sum(sizes)
    T = np.zeros((nn, nn))
    rho = np.zeros(nn)
    o = 0
    for bsz in sizes:
        T[o:o + bsz, o:o + bsz] = np.eye(bsz) + 0.3 * rng.standard_normal((bsz, bsz))
        rho[o:o + bsz] = rng.choice([1.0, 1e-3])
        o += bsz
    if cross:
        T += 0.2 * rng.standard_normal((nn, nn))
    u = rng.standard_normal(nn)
    U = T @ u
    H = h * T.T @ np.ones(nn)
    lhs = float((rho * H * u).sum() - h * (rho * U).sum())
    formula = float(h * sum((rho[v] - rho[j]) * T[j, v] * u[v] for j in range(nn) for v in range(nn)))
    scale = float(h * np.abs(rho * U).sum())
    return lhs / scale, formula / scale


# ----------------------------------------------------------- (D) -----------------------------------------------------------
def s1_symbolic():
    import sympy as sp
    R, T = sp.symbols("R T", commutative=False)
    g = sp.symbols("gamma", positive=True)
    c = (1 - g) / g
    one = sp.Integer(1)
    U1 = R * (one + g * (T - one))
    S1 = R * (one + c * (U1 - one) + g * (T - one))
    Q = g * R * (one + c * R)
    E = ((1 - g) ** 2 / g) * R * (R - one)
    diff = sp.expand(S1 - (Q * T + E))
    x = sp.symbols("x", real=True)
    emax = sp.simplify(sp.Abs(((1 - g) ** 2 / g) * x * (x - 1)).subs(x, sp.Rational(1, 2)))
    gv = 1 - 1 / sp.sqrt(2)
    closed = sp.nsimplify(sp.simplify(((1 - gv) ** 2 / (4 * gv)) - (2 + sp.sqrt(2)) / 8))
    w1, w2, x1, x2 = sp.symbols("w1 w2 x1 x2", positive=True)
    donor = sp.simplify(w1 * x1**2 + w2 * x2**2 - (w1 * x1 + w2 * x2) ** 2 / (w1 + w2) - (w1 * w2 / (w1 + w2)) * (x1 - x2) ** 2)
    return diff, emax, closed, donor


def s1_random(rng, n=8, nc=2):
    """乱数の一般の例：質量を配り直す輸送（列の和 = 元の質量、行の和 = 新しい質量）、乱数の半正定値 K、乱数の拘束。‖S1‖ ÷ 上界 と、‖T‖。"""
    m = rng.uniform(0.001, 1.0, n)
    W = rng.uniform(0.0, 1.0, (n, n)) * (rng.uniform(size=(n, n)) < 0.4)
    W += np.diag(rng.uniform(0.1, 1.0, n))
    W = W / W.sum(axis=0)[None, :] * m[None, :]                  # 列 j の和 = m_j（セル j の質量の行き先）
    m2 = W.sum(axis=1)
    T = W / m2[:, None]                                          # u′_i = Σ_j W_ij u_j / m′_i（凸結合）
    a = rng.standard_normal((n, n))
    K = a @ a.T * 10.0 ** rng.uniform(-2, 2)
    D = rng.standard_normal((nc, n))
    tau = 0.1
    A = np.diag(m2) + GAMMA * tau * K
    Ai = np.linalg.inv(A)
    R = (Ai - Ai @ D.T @ np.linalg.solve(D @ Ai @ D.T, D @ Ai)) @ np.diag(m2)
    eye = np.eye(n)
    au = (T - eye) / tau
    U1 = R @ (eye + GAMMA * tau * au)
    k1 = (U1 - eye) / (GAMMA * tau)
    S1 = R @ (eye + (1.0 - GAMMA) * tau * k1 + GAMMA * tau * au)
    def nrm(X, mi, mo):
        return float(np.linalg.norm((np.sqrt(mo)[:, None] * X) / np.sqrt(mi)[None, :], 2))
    kap = float((m2 / m).max())
    return nrm(S1, m, m2) / (1.0 + (1.0 - GAMMA) ** 2 / (4.0 * GAMMA) * math.sqrt(kap)), nrm(T, m, m2), nrm(S1, m, m2)


# ----------------------------------------------------------- (E) -----------------------------------------------------------
def kx4(th):
    return 2.0 * math.sin(0.5 * th) / (1.0 - (1.0 - math.cos(th)) / 12.0)


def omega2_ansatz(ppw, rho1, rho2, a, wF, kind):
    """界面のまわりの 3 つのセル（J − 1、J、J + 1）の式だけを解く。遠くは減衰する解 A μ^{|m|}。h = 1。戻り値：ω̃²（単位の g か σ）。
    kind："sigma"（力の大きさ = 曲率の 2 階差分の記号）か "grav"（力の大きさ = (ρ1 − ρ2)）。wF：面 J・J + 1 への力の重み。"""
    th = 2.0 * math.pi / ppw
    kt = kx4(th)
    mu = 1.0 + 0.5 * kt * kt - kt * math.sqrt(1.0 + 0.25 * kt * kt)     # e^{−λ}
    rc = a * rho1 + (1.0 - a) * rho2
    bJ, bJ1 = 2.0 / (rho1 + rc), 2.0 / (rc + rho2)
    b1, b2 = 1.0 / rho1, 1.0 / rho2
    amp = (2.0 - 2.0 * math.cos(th)) if kind == "sigma" else (rho1 - rho2)
    FJ, FJ1 = -amp * wF[0], -amp * wF[1]
    # 未知数 (A, pJ, B)：p_{J−1} = A、p_{J−2} = A μ、p_J = pJ、p_{J+1} = B、p_{J+2} = B μ
    # セル m の式：k̃² p_m / ρ_m + β_{m+1}(−(p_{m+1} − p_m) + F_{m+1}) − β_m(−(p_m − p_{m−1}) + F_m) = 0（β_m：セル m − 1 と m の間の面）
    M = np.array([
        [kt * kt * b1 + bJ + b1 * (1.0 - mu), -bJ, 0.0],
        [-bJ, kt * kt / rc + bJ1 + bJ, -bJ1],
        [0.0, -bJ1, kt * kt * b2 + b2 * (1.0 - mu) + bJ1],
    ])
    rhs = np.array([-bJ * FJ, -(bJ1 * FJ1 - bJ * FJ), bJ1 * FJ1])
    A_, pJ, B_ = np.linalg.solve(M, rhs)
    vJ = bJ * (-(pJ - A_) + FJ)
    vJ1 = bJ1 * (-(B_ - pJ) + FJ1)
    return -((1.0 - a) * vJ + a * vJ1), th, kt


def freq_error(ppw, rho2, a, wF, kind):
    w2, th, kt = omega2_ansatz(ppw, 1.0, rho2, a, wF, kind)
    k = th
    exact = (k**3 / (1.0 + rho2)) if kind == "sigma" else ((1.0 - rho2) * k / (1.0 + rho2))
    return math.sqrt(w2 / exact) - 1.0


RECORDED = {      # PR #523 の design/checks/482_41_growth_rates.py の頭の注の記録の行（点の数 8・16・32・64・128）
    "R2 毛管波 a=0.5 密度比 1": ((1.0, 0.5, (0.5, 0.5), "sigma"), (-1.96e-01, -9.88e-02, -4.94e-02, -2.46e-02, -1.23e-02)),
    "R2 毛管波 a=0.5 密度比 10": ((0.1, 0.5, (0.5, 0.5), "sigma"), (-1.37e-01, -5.49e-02, -2.25e-02, -9.75e-03, -4.48e-03)),
    "R2 毛管波 a=0.5 密度比 1e3": ((1e-3, 0.5, (0.5, 0.5), "sigma"), (-1.04e-01, -3.11e-02, -8.48e-03, -2.24e-03, -5.92e-04)),
    "R3 重力 a=0 密度比 10 力 1/2・1/2": ((0.1, 0.0, (0.5, 0.5), "grav"), (-1.75e-01, -9.30e-02, -4.78e-02, -2.42e-02, -1.22e-02)),
    "F1 重力 a=0 密度比 10 跳びの形 (3/2, −1/2)": ((0.1, 0.0, (1.5, -0.5), "grav"), (8.56e-02, 6.76e-02, 4.11e-02, 2.25e-02, 1.18e-02)),
}
NGAMS = (0.05, -0.11, 0.137)


def tools():
    ok = {}
    o1 = [reduced_orders(1.0, ng, "proto")[1][-2:] for ng in NGAMS]
    h = 1.0 / 64
    lin = reduced_error(64, 1.0, 0.05, "proto", k=1e-9)
    ok["T1"] = all(1.9 <= x <= 2.1 for o in o1 for x in o) and lin <= 1e-9
    print("(T1) (A) 密度比 1：最後の 2 組の次数 %s。κ → 0 での誤差 %.1e  %s" % ("・".join("%.2f/%.2f" % tuple(o) for o in o1), lin, "当たり" if ok["T1"] else "外れ"))
    dL, dR, _, _ = sensitivity_symbolic(jump=False)
    import sympy as sp
    nL = sp.simplify(dL + 0)  # 連続な β では、厳密解は界面の位置に依らないはず：dL は q₁ との差なので、別に ∂q/∂n_Γ そのものも見る
    ok["T2"] = (dL == 0) and (dR == 0)
    print("(T2) (B) β が跳ばない時：差（左・右）= %s・%s  %s" % (dL, dR, "当たり" if ok["T2"] else "外れ"))
    rng = np.random.default_rng(0)
    h_ = 0.1
    u = rng.standard_normal(5)
    rho = rng.choice([1.0, 1e-3], 5)
    c0 = abs(float((rho * h_ * u).sum() - h_ * (rho * u).sum()))
    worst = 0.0
    g = GAMMA
    cc = (1 - g) / g
    for _ in range(100):
        R_, T_ = rng.uniform(0, 1), rng.uniform(-1, 1)
        U1 = R_ * (1 + g * (T_ - 1))
        S1 = R_ * (1 + cc * (U1 - 1) + g * (T_ - 1))
        worst = max(worst, abs(S1 - (g * R_ * (1 + cc * R_) * T_ + ((1 - g) ** 2 / g) * R_ * (R_ - 1))))
    ok["T3"] = c0 <= 1e-15 and worst <= 1e-12
    print("(T3) (C) T = 単位行列での差 %.1e。(D) 数（可換）の時の S1 − (Q T + E) の最大 %.1e  %s" % (c0, worst, "当たり" if ok["T3"] else "外れ"))
    d4 = 0.0
    for r in (1.0, 10.0, 1e3):
        for ppw in (8, 32, 128):
            w2, th, kt = omega2_ansatz(ppw, 1.0, 1.0 / r, 0.0, (1.0, 0.0), "sigma")
            closed = (2.0 - 2.0 * math.cos(th)) * kt / math.sqrt(1.0 + 0.25 * kt * kt) / (1.0 + 1.0 / r)
            d4 = max(d4, abs(w2 / closed - 1.0))
    ok["T4"] = d4 <= 1e-12
    print("(T4) (E) a = 0・力は界面の面だけ：閉じた式との差（相対）の最大 %.1e  %s" % (d4, "当たり" if ok["T4"] else "外れ"))
    fin = all(np.isfinite(reduced_error(32, r, ng, f_)) for r in (10.0, 1e3) for ng in NGAMS for f_ in ("proto", "geo"))
    fin = fin and all(np.isfinite(carry_defect(rng, (2, 3), cr)).all() for cr in (False, True)) and np.isfinite(s1_random(rng)[0])
    fin = fin and all(np.isfinite(freq_error(16, *v[0])) for v in RECORDED.values())
    ok["T5"] = bool(fin)
    print("(T5) 通し（値は出さない）：有限 %s  %s" % (fin, "当たり" if ok["T5"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in ok.items()))
    return ok


def main():
    hit = {}
    okA = True
    for r in (10.0, 1e3):
        for form in ("proto", "geo"):
            rows = []
            for ng in NGAMS:
                e, o = reduced_orders(r, ng, form)
                rows.append((e, o))
                okA = okA and all(0.7 <= x <= 1.3 for x in o[-2:])
            print("(A) 密度比 %g、面の係数 %s：界面の位置 %s ごとの誤差（N = 32〜512）と次数：%s" % (
                r, {"proto": "両隣のセルの平均", "geo": "双対のセルの面積"}[form], "・".join("%g" % x for x in NGAMS),
                " ｜ ".join("%s（%s）" % ("・".join("%.2e" % x for x in e), "・".join("%.2f" % x for x in o)) for e, o in rows)), flush=True)
    hit["A1"] = okA
    o0 = []
    for ng in NGAMS:
        e = [reduced_error(N, 1e3, ng, "proto", k=1e-9) for N in (64, 128, 256, 512)]
        o0.append((e, [math.log2(e[i] / e[i + 1]) if e[i + 1] > 0 else float("inf") for i in range(3)]))
    print("(A0) 沿う向きの変化なし（κ → 0）、密度比 1e3、両隣の平均：%s" % " ｜ ".join("%s（%s）" % ("・".join("%.2e" % x for x in e), "・".join("%.2f" % x for x in o)) for e, o in o0))
    hit["A0"] = all(all(x >= 1.7 for x in o[-2:]) or max(e) <= 1e-9 for e, o in o0)
    dL, dR, worst, sens = sensitivity_symbolic(jump=True)
    print("(B) 厳密解の ∂q/∂n_Γ と、定理 27-1 の跳びの条件から解いた q₁ の差：記号の簡約（左）%s、（右）%s。数値の点での相対の差の最大 %.1e。感度 |∂q/∂n_Γ|（n = 0.3、β の比 40）= %.3e" % (
        "0" if dL == 0 else "0 でない", "0" if dR == 0 else "0 でない", worst, sens))
    hit["B1"] = worst <= 1e-20 and sens > 1e-3
    rng = np.random.default_rng(12)
    blk = [carry_defect(rng, (3, 2, 4), False) for _ in range(200)]
    crs = [carry_defect(rng, (3, 2, 4), True) for _ in range(200)]
    b_max = max(abs(x[0]) for x in blk)
    c_gap = max(abs(x[0] - x[1]) for x in crs)
    c_big = sum(abs(x[0]) > 1e-3 for x in crs) / len(crs)
    print("(C) 相ごとの塊に分かれた T（200 組）：運動量の差（相対）の最大 %.1e ｜ 相をまたぐ T（200 組）：差と式の食い違いの最大 %.1e、差が 1e-3 を超える割合 %.2f" % (b_max, c_gap, c_big))
    hit["C1"] = b_max <= 1e-12 and c_gap <= 1e-12 and c_big >= 0.9
    diff, emax, closed, donor = s1_symbolic()
    mc = [s1_random(rng) for _ in range(2000)]
    r_max, t_max, s_max = max(x[0] for x in mc), max(x[1] for x in mc), max(x[2] for x in mc)
    print("(D) 可換でない記号での S1 − (Q T + E) = %s。E の最大（x = 1/2）= %s。γ = 1 − 1/√2 での値 − (2 + √2)/8 = %s。重みつきの平均の恒等式の差 = %s" % (diff, emax, closed, donor))
    print("    乱数の一般の例 2000 組：‖S1‖ ÷ 上界 の最大 %.4f、輸送の ‖T‖ の最大 %.12f、‖S1‖ の最大 %.3f" % (r_max, t_max, s_max))
    hit["D1"] = (diff == 0) and (closed == 0) and (donor == 0) and r_max <= 1.0 + 1e-9 and t_max <= 1.0 + 1e-9 and s_max > 1.5
    okE = True
    for name, (args, recd) in RECORDED.items():
        vals = [freq_error(p_, *args) for p_ in (8, 16, 32, 64, 128)]
        dev = max(abs(v / r_ - 1.0) for v, r_ in zip(vals, recd))
        okE = okE and dev <= 0.01
        print("(E) %s：この台本 %s ｜ 記録 %s ｜ 相対の差の最大 %.1e" % (name, "・".join("%+.3e" % v for v in vals), "・".join("%+.2e" % v for v in recd), dev))
    hit["E1"] = okE
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in hit.items()))


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from _template import run_gated
    if "--tools" in sys.argv:
        sys.exit(0 if all(tools().values()) else 1)
    else:
        run_gated(tools, main)
