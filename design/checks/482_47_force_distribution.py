"""#482 順 47：力・質量の変化を、界面のセルの中の位置で配る形。2 層・非粘性・線形の界面の波（毛管・重力）の、離散の分散関係。門つき（`_template.entry`）。
前の台本（`482_41_growth_rates.py`）は読み込まない。記録の値（その頭の注の行）とは、道具の行で突き合わせる。

模型（h = 1。x は G1 の 4 次の記号 k̃、y は MAC の 2 点。界面は平ら・格子にそろい、セル 0 の下の面から高さ a。下が相 1〔重い〕）
  面 j（セル j の下の面）の式：ρ_f(j) v̇_j = −(p_j − p_{j−1}) + F_j。セル c の式：k̃² [βx_c p_c + t_c] + (v̇_{c+1} − v̇_c) = 0。遠くは、減衰する解で厳密に閉じる。
  界面の動き：η̈ = Σ w^R_j v̇_j（読み）。力：F_j = −f w^F_j η（f = 曲率の 2 階差分の記号〔毛管〕か、ρ1 − ρ2〔重力〕）。ω̃² = −η̈/η。正しい値：k³/(ρ1 + ρ2)、(ρ1 − ρ2)k/(ρ1 + ρ2)。
  読む量：振動数の相対の誤差 e = √(ω̃²/ω²) − 1、1 波長あたりの点の数 8〜128、θ = kh。
  部品の選び方
    面の密度：avg（両隣のセルの平均：試作の形）／ dual（双対のセル〔中心から中心〕の密度の平均）
    切れた行の沿う向き：arith（βx = 1/ρ̄：セルに密度 1 つ）／ beta（βx = a/ρ1 + (1 − a)/ρ2：相ごとの沿う向きの流れ）
    力の重み w^F：hat（面 0・1 に (1 − a, a)：釣り合いの形の CSF）／ sharp3（面 −1・0・1。下の式）／ jump（圧力の跳びを界面の位置に：最も近い面に 1 つ + 切れた行の沿う向きの項）
    読みの重み w^R：hat（体積率の輸送の線形化：セルの 1 つの速度で横に運ぶ）／ sharp3 ／ phase（重い相の横の流束を、重い相の沿う向きの速度で：η̈ = v̇_0 − a k̃² β1 p1）
  形
    V0：avg・arith・hat・hat（試作に近い形。力 = 読みなので、変分の形でもある）
    V1：avg・arith・sharp3・sharp3（変分の形のまま、重みを尖らせる）
    V2：dual・beta・jump・phase（跳びの条件を課す形）
    V3：dual・beta・hat・hat（作用素だけ V2、力と読みは V0）
    V4：dual・beta・相の重み (1 − ã, ã)・同じ（ã = a β1/βx。変分の形）

導出（頭の注に固定する式）
  (D1) 密度比 1 では、面 i に置いた単位の力への、面 j の加速度の応答は (K_eff/2ρ) e^{−λ|i − j|}（2cosh λ − 2 = k̃²、K_eff = 2 tanh(λ/2)）。ゆえに
       ω̃²/ω₀² = Σ_ij w^R_i w^F_j e^{−λ|i − j|} = 1 − λ B(w^R, w^F) + O(λ²)、 B(w, w′) = Σ_ij w_i w′_j |i − j|（ω₀：界面が面の上・力がその面、の値）。
       **1 次の項が消える条件は B(w^R, w^F) = 0。** hat どうしでは B = 2a(1 − a)：振動数の誤差の 1 次の項は −a(1 − a) θ。
  (D2) 重みが非負で和が 1 なら、B(w, w) ≥ 0 で、0 になるのは 1 つの面だけの時。**変分の形（w^F = w^R）は、重みが 2 つ以上の面に正で広がる限り、1 次の誤差を持つ。**
  (D3) sharp3：面 −1・0・1 に (w₋, w₀, w₊)、和 1、1 次のモーメント a、B(w, w) = 0 を満たす物：w₋ = [(1 − a) − √(1 − a²)]/2、w₊ = a + w₋、w₀ = 1 − a − 2w₋。
       w₋ ≤ 0（a = 0.5 で −0.183・0.866・0.317）。読みとしては、重い相の横の流束を、下の純相のセルと切れたセルの速度の凸結合（−w₋ : w₊）で運ぶ事に当たる。

2 段の実行
  1 段目 `--tools`
    (T1) 記録との突き合わせ：PR #523 の `482_41_growth_rates.py` の頭の注の 5 行（R2 の 3 行、R3 の 1 行目、F1 の 1 行目）を、V0 の部品で 0.5 % 以内で再現。
    (T2) a = 0・力は面 0 だけ・読みも面 0：閉じた式 K_eff = k̃/√(1 + k̃²/4)（密度比 1・10・1e3）に 1e-12。窓の大きさ（セル ±4 と ±8）で値が変わらない（1e-12）。
    (T3) 密度比 1 では、V3 ≡ V0、V4 ≡ V0（1e-12）。sharp3 の重み：和 1、1 次のモーメント a、B = 0（1e-13）。
    (T4) (D1) の式：密度比 1 で、乱数の重み（面 −1〜2、和 1）10 組について、ω̃²/ω₀² − Σ w^R_i w^F_j e^{−λ|i−j|} が 1e-12。
    (S1 感度) 1 次の誤差が見える事：a = 0・力は面 0 だけ（2 次）の式で、読みだけを (1 − b, b)、b = 0.1 にずらすと、次数（64 → 128）が [0.9, 1.2]、誤差 ÷ θ（128 点）が −b/2 の 20 % 以内。
    (T5) 通し（値は出さない）：読む行の全ての組を 8 点で。

  1 段目の実行の記録（見込みの固定より前。`--tools` を単独の命令で流し、終了の値 0 を確かめた。1 秒未満）
    (T1) 記録の 5 行との相対の差の最大 4.8e-03  当たり
    (T2) 閉じた式との差（相対）6.7e-15、窓の大きさでの差 3.1e-15  当たり
    (T3) 密度比 1 での V3・V4 と V0 の差 0.0e+00、sharp3 の条件の食い違い 1.9e-16  当たり
    (T4) (D1) の式との差の最大 2.4e-14  当たり
    (S1 感度) 読みを b = 0.1 ずらす：次数 1.10（ずらさない時 2.00）、誤差 ÷ θ = -0.0539（式 −b/2 = -0.0500）  当たり
    (T5) 通し（値は出さない）：有限 True  当たり
    道具の行：(T1) 当たり  (T2) 当たり  (T3) 当たり  (T4) 当たり  (S1 感度) 当たり  (T5) 当たり
    （ここで、B の順 53〔順 47〜50 より先〕に移った。順 53 の後に戻り、下の見込みを固定した。）

  2 段目（引数なし。門を通る）の見込み（道具の記録のコミット 789b496 より後、実行より前に固定。線は動かさない）
    読む量：次数 = log2(|e(64 点)| / |e(128 点)|)、e ÷ θ・e ÷ θ²（128 点）。位置 a = 0・0.2・0.45・0.7・0.9。
    (Q1) 問い (b)：V0（変分の形、力 = 読み = hat）、毛管波、密度比 1、a = 0.2・0.45・0.7・0.9：次数が [0.9, 1.1]、e ÷ θ が −a(1 − a) の 10 % 以内（(D1)・(D2)）。
    (Q2) V1（変分の形のまま、sharp3）、毛管波、密度比 1、5 つの位置の全て：次数が [1.8, 2.2]、|e| ÷ θ² ≤ 0.5。
    (Q3) 問い (a)：V2（跳びの条件を課す形）、毛管波（密度比 1・10・1e3）と重力（密度比 10・1e3）× 5 つの位置の 25 行の全て：次数が [1.8, 2.2]。
    記録だけ（線を置かない）：V1 の密度比 10・1e3、V3・V4 の全て、V0 の密度比 10・1e3 と重力。
    読み方（先に決める）
      Q1 が当たり → 「変分の形（力 = −輸送の転置 × エネルギーの微分）は、自動的には 2 次にならない。重みが 2 つ以上の面に正で広がる限り、1 次の項 −a(1 − a)θ を持つ」。
      Q2 が当たり → 「変分の形のまま 2 次にする重みが在る（密度比 1。重みは符号つき）」。
      Q3 が当たり → 「跳びの条件を課す形（面の質量は双対のセル、切れた行は相ごと、力は界面の位置の跳び、読みは重い相の速度）は、位置・密度比に依らず 2 次」。
                    外れ → 外れた行を事実として書く（式・形は直さない）。
"""

from __future__ import annotations

import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

PPW = (8, 16, 32, 64, 128)
POS = (0.0, 0.2, 0.45, 0.7, 0.9)
RATIOS = (1.0, 10.0, 1e3)


def kx4(th):
    return 2.0 * math.sin(0.5 * th) / (1.0 - (1.0 - math.cos(th)) / 12.0)


def sharp3(a):
    wm = 0.5 * ((1.0 - a) - math.sqrt(1.0 - a * a))
    return {-1: wm, 0: 1.0 - a - 2.0 * wm, 1: a + wm}


def hat(a):
    return {0: 1.0 - a, 1: a}


def omega2(ppw, rho1, rho2, a, kind, face="avg", tang="arith", wF="hat", wR="hat", W=4):
    """ω̃²（単位の σ か g）。wF・wR：名前か、{面: 重み} の辞書。"""
    th = 2.0 * math.pi / ppw
    kt = kx4(th)
    k2 = kt * kt
    mu = 1.0 + 0.5 * k2 - kt * math.sqrt(1.0 + 0.25 * k2)             # e^{−λ}
    b1, b2 = 1.0 / rho1, 1.0 / rho2
    amp = (2.0 - 2.0 * math.cos(th)) if kind == "sigma" else (rho1 - rho2)
    cells = list(range(-W, W + 1))
    fc = {c: (1.0 if c < 0 else (a if c == 0 else 0.0)) for c in range(-W - 1, W + 2)}
    rho_c = {c: fc[c] * rho1 + (1.0 - fc[c]) * rho2 for c in fc}
    bx = {c: (1.0 / rho_c[c] if tang == "arith" else fc[c] * b1 + (1.0 - fc[c]) * b2) for c in cells}
    if face == "avg":
        bf = {j: 2.0 / (rho_c[j - 1] + rho_c[j]) for j in range(-W, W + 2)}
    else:
        bf = {}
        for j in range(-W, W + 2):
            hf = min(1.0, max(0.0, a - (j - 0.5)))
            bf[j] = 1.0 / (hf * rho1 + (1.0 - hf) * rho2)
    Jp = -amp                                                         # 圧力の跳び（上 − 下）。η = 1
    tJ = 0.0
    if wF == "jump":
        jc = 0 if a < 0.5 else 1
        F = {jc: Jp}
        tJ = (-a * b1 * Jp) if a < 0.5 else ((1.0 - a) * b2 * Jp)
    else:
        w = hat(a) if wF == "hat" else (sharp3(a) if wF == "sharp3" else wF)
        F = {j: -amp * wj for j, wj in w.items()}
    n = len(cells)
    M = np.zeros((n, n))
    rhs = np.zeros(n)
    for r, c in enumerate(cells):
        # k̃²(βx p_c + t_c) + bf_{c+1}(−(p_{c+1} − p_c) + F_{c+1}) − bf_c(−(p_c − p_{c−1}) + F_c) = 0
        M[r, r] += k2 * bx[c] + bf[c + 1] + bf[c]
        if c + 1 <= W:
            M[r, r + 1] -= bf[c + 1]
        else:
            M[r, r] -= bf[c + 1] * mu
        if c - 1 >= -W:
            M[r, r - 1] -= bf[c]
        else:
            M[r, r] -= bf[c] * mu
        rhs[r] = -(bf[c + 1] * F.get(c + 1, 0.0) - bf[c] * F.get(c, 0.0)) - (k2 * tJ if c == 0 else 0.0)
    p = np.linalg.solve(M, rhs)
    P = {c: p[r] for r, c in enumerate(cells)}
    P[-W - 1], P[W + 1] = mu * P[-W], mu * P[W]

    def vdot(j):
        return bf[j] * (-(P[j] - P[j - 1]) + F.get(j, 0.0))

    if wR == "phase":
        p1 = P[0] - Jp if (wF == "jump" and a < 0.5) else P[0]
        etadd = vdot(0) - a * k2 * b1 * p1
    else:
        w = hat(a) if wR == "hat" else (sharp3(a) if wR == "sharp3" else wR)
        etadd = sum(wj * vdot(j) for j, wj in w.items())
    return -etadd, th, kt


VARIANTS = {
    "V0": dict(face="avg", tang="arith", wF="hat", wR="hat"),
    "V1": dict(face="avg", tang="arith", wF="sharp3", wR="sharp3"),
    "V2": dict(face="dual", tang="beta", wF="jump", wR="phase"),
    "V3": dict(face="dual", tang="beta", wF="hat", wR="hat"),
    "V4": dict(face="dual", tang="beta", wF="phasew", wR="phasew"),
}


def freq_error(ppw, ratio, a, kind, variant=None, **kw):
    rho1, rho2 = 1.0, 1.0 / ratio
    opt = dict(VARIANTS[variant]) if variant else {}
    opt.update(kw)
    for key in ("wF", "wR"):
        if opt.get(key) == "phasew":
            b1, b2 = 1.0 / rho1, 1.0 / rho2
            at = a * b1 / (a * b1 + (1.0 - a) * b2)
            opt[key] = {0: 1.0 - at, 1: at}
    w2, th, kt = omega2(ppw, rho1, rho2, a, kind, **opt)
    exact = (th**3 / (rho1 + rho2)) if kind == "sigma" else ((rho1 - rho2) * th / (rho1 + rho2))
    return math.sqrt(w2 / exact) - 1.0 if w2 > 0 else float("nan")


RECORDED = {      # PR #523 の design/checks/482_41_growth_rates.py の頭の注の記録の行（点の数 8・16・32・64・128）
    "R2 毛管波 a=0.5 密度比 1": ((1.0, 0.5, "sigma", {}), (-1.96e-01, -9.88e-02, -4.94e-02, -2.46e-02, -1.23e-02)),
    "R2 毛管波 a=0.5 密度比 10": ((10.0, 0.5, "sigma", {}), (-1.37e-01, -5.49e-02, -2.25e-02, -9.75e-03, -4.48e-03)),
    "R2 毛管波 a=0.5 密度比 1e3": ((1e3, 0.5, "sigma", {}), (-1.04e-01, -3.11e-02, -8.48e-03, -2.24e-03, -5.92e-04)),
    "R3 重力 a=0 密度比 10 力 1/2・1/2": ((10.0, 0.0, "grav", dict(wF={0: 0.5, 1: 0.5})), (-1.75e-01, -9.30e-02, -4.78e-02, -2.42e-02, -1.22e-02)),
    "F1 重力 a=0 密度比 10 跳びの形 (3/2, −1/2)": ((10.0, 0.0, "grav", dict(wF={0: 1.5, 1: -0.5})), (8.56e-02, 6.76e-02, 4.11e-02, 2.25e-02, 1.18e-02)),
}


def order(e):
    return math.log2(abs(e[-2]) / abs(e[-1]))


def tools():
    ok = {}
    worst = 0.0
    for name, ((ratio, a, kind, kw), rec) in RECORDED.items():
        v = [freq_error(p_, ratio, a, kind, "V0", **kw) for p_ in PPW]
        worst = max(worst, max(abs(x / r - 1.0) for x, r in zip(v, rec)))
    ok["T1"] = worst <= 5e-3
    print("(T1) 記録の 5 行との相対の差の最大 %.1e  %s" % (worst, "当たり" if ok["T1"] else "外れ"))
    d2, dw = 0.0, 0.0
    one = {0: 1.0}
    for ratio in RATIOS:
        for ppw in (8, 32, 128):
            w2, th, kt = omega2(ppw, 1.0, 1.0 / ratio, 0.0, "sigma", wF=one, wR=one)
            cl = (2.0 - 2.0 * math.cos(th)) * (kt / math.sqrt(1.0 + 0.25 * kt * kt)) / (1.0 + 1.0 / ratio)
            d2 = max(d2, abs(w2 / cl - 1.0))
            for a in (0.2, 0.7):
                for v in VARIANTS:
                    dw = max(dw, abs(freq_error(ppw, ratio, a, "sigma", v, W=4) - freq_error(ppw, ratio, a, "sigma", v, W=8)))
    ok["T2"] = d2 <= 1e-12 and dw <= 1e-12
    print("(T2) 閉じた式との差（相対）%.1e、窓の大きさでの差 %.1e  %s" % (d2, dw, "当たり" if ok["T2"] else "外れ"))
    d3 = max(abs(freq_error(p_, 1.0, a, "sigma", v) - freq_error(p_, 1.0, a, "sigma", "V0")) for p_ in (8, 64) for a in POS for v in ("V3", "V4"))
    m3 = 0.0
    for a in POS + (0.5,):
        w = sharp3(a)
        Bv = sum(w[i] * w[j] * abs(i - j) for i in w for j in w)
        m3 = max(m3, abs(sum(w.values()) - 1.0), abs(sum(j * wj for j, wj in w.items()) - a), abs(Bv))
    ok["T3"] = d3 <= 1e-12 and m3 <= 1e-13
    print("(T3) 密度比 1 での V3・V4 と V0 の差 %.1e、sharp3 の条件の食い違い %.1e  %s" % (d3, m3, "当たり" if ok["T3"] else "外れ"))
    rng = np.random.default_rng(0)
    d4 = 0.0
    for _ in range(10):
        wa = rng.uniform(-0.5, 1.0, 4)
        wb = rng.uniform(-0.5, 1.0, 4)
        wa, wb = wa / wa.sum(), wb / wb.sum()
        dF = {j - 1: float(wa[j]) for j in range(4)}
        dR = {j - 1: float(wb[j]) for j in range(4)}
        for ppw in (8, 64):
            w2, th, kt = omega2(ppw, 1.0, 1.0, 0.0, "sigma", wF=dF, wR=dR)
            w0, _, _ = omega2(ppw, 1.0, 1.0, 0.0, "sigma", wF=one, wR=one)
            lam = -math.log(1.0 + 0.5 * kt * kt - kt * math.sqrt(1.0 + 0.25 * kt * kt))
            d4 = max(d4, abs(w2 / w0 - sum(dR[i] * dF[j] * math.exp(-lam * abs(i - j)) for i in dR for j in dF)))
    ok["T4"] = d4 <= 1e-12
    print("(T4) (D1) の式との差の最大 %.1e  %s" % (d4, "当たり" if ok["T4"] else "外れ"))
    b = 0.1
    e = [freq_error(p_, 1.0, 0.0, "sigma", wF=one, wR={0: 1.0 - b, 1: b}) for p_ in PPW]
    e0 = [freq_error(p_, 1.0, 0.0, "sigma", wF=one, wR=one) for p_ in PPW]
    th = 2.0 * math.pi / PPW[-1]
    ok["S1 感度"] = 0.9 <= order(e) <= 1.2 and abs(e[-1] / th / (-0.5 * b) - 1.0) <= 0.2 and 1.9 <= order(e0) <= 2.1
    print("(S1 感度) 読みを b = 0.1 ずらす：次数 %.2f（ずらさない時 %.2f）、誤差 ÷ θ = %.4f（式 −b/2 = %.4f）  %s" % (
        order(e), order(e0), e[-1] / th, -0.5 * b, "当たり" if ok["S1 感度"] else "外れ"))
    fin = True
    for v in VARIANTS:
        for ratio in RATIOS:
            for a in POS:
                for kind in ("sigma", "grav"):
                    if kind == "grav" and ratio == 1.0:
                        continue
                    fin = fin and math.isfinite(freq_error(8, ratio, a, kind, v))
    ok["T5"] = bool(fin)
    print("(T5) 通し（値は出さない）：有限 %s  %s" % (fin, "当たり" if ok["T5"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in ok.items()))
    return ok


def main():
    res = {}
    rows = {}
    for v in VARIANTS:
        for kind in ("sigma", "grav"):
            for ratio in RATIOS:
                if kind == "grav" and ratio == 1.0:
                    continue
                for a in POS:
                    e = [freq_error(p_, ratio, a, kind, v) for p_ in PPW]
                    th = 2.0 * math.pi / PPW[-1]
                    od = order(e) if all(math.isfinite(x) and x != 0.0 for x in e[-2:]) else float("nan")
                    rows[(v, kind, ratio, a)] = (od, e[-1] / th, e[-1] / th**2, e)
        for kind in ("sigma", "grav"):
            for ratio in RATIOS:
                if kind == "grav" and ratio == 1.0:
                    continue
                print("(%s) %s、密度比 %g：a = %s ｜ 次数 %s ｜ e ÷ θ %s ｜ e ÷ θ² %s" % (
                    v, "毛管" if kind == "sigma" else "重力", ratio, "・".join("%g" % a for a in POS),
                    "・".join("%.2f" % rows[(v, kind, ratio, a)][0] for a in POS),
                    "・".join("%+.4f" % rows[(v, kind, ratio, a)][1] for a in POS),
                    "・".join("%+.3f" % rows[(v, kind, ratio, a)][2] for a in POS)))
    q1 = [rows[("V0", "sigma", 1.0, a)] for a in POS[1:]]
    res["Q1"] = all(0.9 <= r_[0] <= 1.1 for r_ in q1) and all(abs(r_[1] / (-a * (1.0 - a)) - 1.0) <= 0.10 for r_, a in zip(q1, POS[1:]))
    q2 = [rows[("V1", "sigma", 1.0, a)] for a in POS]
    res["Q2"] = all(1.8 <= r_[0] <= 2.2 and abs(r_[2]) <= 0.5 for r_ in q2)
    q3 = [rows[("V2", kind, ratio, a)][0] for kind, rs in (("sigma", RATIOS), ("grav", RATIOS[1:])) for ratio in rs for a in POS]
    res["Q3"] = all(1.8 <= x <= 2.2 for x in q3)
    print("    (Q1) e ÷ θ ÷ (−a(1 − a))：%s" % "・".join("%.3f" % (r_[1] / (-a * (1.0 - a))) for r_, a in zip(q1, POS[1:])))
    print("    (Q3) V2 の次数：最小 %.3f・最大 %.3f（%d 行）" % (min(q3), max(q3), len(q3)))
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in res.items()))


if __name__ == "__main__":
    from _template import entry
    entry(tools, main)
