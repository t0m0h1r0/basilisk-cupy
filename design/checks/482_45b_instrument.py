"""#482 順 45 の続き：(A1) の食い違い（`482_45_recheck.py` の 2 段目の記録）の、**道具の確かめ**。前の台本を読み込まない（この台本だけで閉じる）。門つき（`_template.run_gated`）。

何を確かめるか
  `482_45_recheck.py` の (A) は、45° の界面の 1 次元の帰着で、**重い相の端から駆動**（重い相の端で q = 1、軽い相の端で q = 0）し、**両方の相をまとめた、絶対の誤差の最大**を読んだ。
  読みは「密度比 1e3 で 2 次」で、前の主張（内部 1 次）と合わなかった。直す前に、この読み方が、界面の 1 次の誤差を**見える**読み方だったかを確かめる。
  ここでは、(i) 読む量を、**相ごとの相対の誤差**（その相の領域の |P − q| の最大 ÷ その領域の |q| の最大）に分け、(ii) 駆動を 2 通り（重い相の端から／軽い相の端から）にし、
  (iii) 界面の、セルの中の位置を、格子を変えても固定する（s = 整数 + a。a を 4 通り。前の台本は、物理の位置を固定したので、格子ごとにセルの中の位置が変わっていた）。

模型（前の台本と同じ帰着を、書き直した物）
  45° の界面 x + y = s h。p_{ij} = P(m) e^{iκ(i − j)}（m = i + j）で、5 点の式は  β_{m+½}(c P_{m+1} − P_m) + β_{m−½}(c P_{m−1} − P_m) = 0、c = cos(k h/√2)。
  β = 1/ρ。ρ = 1（n < n_Γ：重い相）、ρ = 1/r（n > n_Γ：軽い相）。面の ρ は 2 通り：両隣のセルの平均（proto）、双対のセルの面積の割合（geo）。
  連続の問題：q″ = k² q、界面で q と β q′ が連続、両端で Dirichlet（q_a・q_b）。k = 2π、領域は n ∈ [−L, L]、L = 0.5。相の領域：界面から L/4 以上。
  感度：S = max|∂q/∂n_Γ| ÷ max|q|（相の領域ごと。厳密解の中心の差分）。格子の床：D(N) = 密度比 1 での、同じ読みの値。h_n = h/√2。

2 段の実行
  1 段目 `--tools`（答えの分かっている行。値は、道具の物だけを出す）
    (U1) 密度比 1：駆動 2 通り × 位置 4 通り × 相の領域 2 つで、最後の 2 組の次数が [1.9, 2.1]。
    (U2) 厳密解：両端の値、界面での q の連続、β q′ の連続（片側の差分）、各相での q″ − k² q（中心の差分）が、差分の誤差の範囲（1e-5）。
    (U3) 感度の答えの分かっている行：密度比 1 で S = 0（1e-8）。r = 1e9・軽い相の端から駆動で、軽い相の ∂q/∂n_Γ が、Neumann の壁の閉じた式
         k sinh(k(n_b − n))/cosh²(k(n_b − n_Γ)) に 1e-5（相対）で一致。
    (U4) 前提の表（読める行を、読む前に決める）：行（駆動 × 密度比 × 相の領域）ごとに、S h_n ÷ D を N = 1024 で出す。**10 以上の行だけを読む**。10 未満の行は「読めない（感度が足りない）」。
    (U5) 見える事の対照（値は出さない。当たり外れだけ）：面の係数 geo の式を解き、**界面を 16 h_n ずらした厳密解**と比べる。読める行の全てで、差 ÷ (16 h_n S) が [0.8, 1.2]（N = 1024）。
    (U6) 通し（値は出さない）：読む行の全ての組を N = 32・64 で。

  1 段目の実行の記録（見込みの固定より前。`--tools` を単独の命令で流し、終了の値 0 を確かめた。約 3 秒）
    (U1) 密度比 1：最後の 2 組の次数の最小 1.999・最大 2.009（16 行）  当たり
    (U2) 厳密解の確かめ（両端・界面の連続・流束の連続・各相の式）の最大の食い違い 2.6e-07  当たり
    (U3) 感度：密度比 1 で S の最大 7.2e-09。r = 1e9・軽い相の端から：Neumann の壁の式との差（相対）2.1e-09  当たり
    (U4) 重い相の端から、密度比 10、重い相：S h_n ÷ D の最小 99.1（位置 4 通り）→ 読める
    (U4) 重い相の端から、密度比 10、軽い相：S h_n ÷ D の最小 2.21（位置 4 通り）→ 読めない（感度が足りない）
    (U4) 重い相の端から、密度比 1000、重い相：S h_n ÷ D の最小 121（位置 4 通り）→ 読める
    (U4) 重い相の端から、密度比 1000、軽い相：S h_n ÷ D の最小 2.69（位置 4 通り）→ 読めない（感度が足りない）
    (U4) 軽い相の端から、密度比 10、重い相：S h_n ÷ D の最小 2.42（位置 4 通り）→ 読めない（感度が足りない）
    (U4) 軽い相の端から、密度比 10、軽い相：S h_n ÷ D の最小 142（位置 4 通り）→ 読める
    (U4) 軽い相の端から、密度比 1000、重い相：S h_n ÷ D の最小 2.95（位置 4 通り）→ 読めない（感度が足りない）
    (U4) 軽い相の端から、密度比 1000、軽い相：S h_n ÷ D の最小 174（位置 4 通り）→ 読める
    (U4) 読める行 4／8  当たり
    (U5) 見える事の対照（界面を 16 h_n ずらした厳密解との差 ÷ (16 h_n S) が [0.8, 1.2]。読める行の全て。値は出さない）  当たり
    (U6) 通し（値は出さない）：有限 True  当たり
    道具の行：(U1) 当たり  (U2) 当たり  (U3) 当たり  (U4) 当たり  (U5) 当たり  (U6) 当たり

  2 段目（引数なし。門を通る）の見込み（道具の記録のコミット 92db0d9 より後、実行より前に固定。線は動かさない）
    読むのは、(U4) で「読める」と決まった 4 行だけ（重い相の端から・重い相、軽い相の端から・軽い相。密度比 10・1e3）。残りの 4 行は、値を記録するだけで、読まない。
    格子は N = 64〜1024 の 5 つ、位置 4 通り、面の係数 2 通り。次数は、位置ごと・最後の 2 組。E = 相の相対の誤差、S = 感度、h_n = h/√2。
    見込みの根拠（D の導出。未監修）：45° の帰着では、面の ρ を足した物が界面の位置の 1 次式になる（帽子の関数の和 = 1）ので、**法線の向きの抵抗は厳密**。
      残るのは、**沿う向きの伝導**（β の面の値に 1/ρ̄ を使う。正しくは β の平均）の欠けで、界面を δ_eff = Σ h_n (β̄_f − 1/ρ̄_f)/(r − 1) だけずらした時の、沿う向きの項と同じ。
      r → ∞ では δ_eff = Σ(1 − f_f) h_n（混ざった面の和）= geo：(1.5 − σ′) h_n（0.5〜1.5）、proto：(2 − σ) h_n（1〜2）。
      軽い相（β が大きい側）が解を運ぶ配置では、これがそのまま 1 次の誤差。重い相が解を運ぶ配置では、1/r 倍に小さい。
    (J1) 軽い相の端から・軽い相、密度比 10・1e3：最後の 2 組の次数が全て [0.8, 1.2]（1 次）。
    (J2) 同、密度比 1e3、N = 1024：E ÷ (S h_n) が、geo で全て [0.4, 1.6]、proto で全て [0.9, 2.1]。
    (J3) 重い相の端から・重い相、密度比 1e3：最後の 2 組の次数が全て 1.8 以上。E ÷ (S h_n)（N = 1024）が全て 0.03 以下。
    (J4) 重い相の端から・重い相、密度比 10：最後の 1 組の次数が全て 1.5 以下。E ÷ (S h_n)（N = 1024）が全て [0.02, 0.4]。
    読み方（先に決める）
      J1 が当たり → 「前の主張（内部 1 次）は、45° でも、感度の在る読みでは成り立つ。`482_45_recheck.py` の (A1) の外れは、読み方（駆動の向きと、両方の相をまとめた絶対の誤差）による」。
      J1 の行の次数が全て 1.7 以上 → 「45° の界面では 1 次が見えない。主張 1 の範囲（斜めの界面の全て）を直す」。
      それ以外 → 「読めない」（もう 1 回だけ、道具から）。
      J2〜J4 は、D の導出（上の根拠）の当たり外れ。外れても、J1 の読みは変えない。
"""

from __future__ import annotations

import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

SQ2 = math.sqrt(2.0)
K = 2.0 * math.pi
L = 0.5
N0 = 0.03                                   # 界面の、名目の物理の位置（格子ごとに、最も近い「整数 + a」に寄せる）
PHASES = (0.1, 0.35, 0.6, 0.85)
NS = (64, 128, 256, 512, 1024)
DRIVES = {"重い相の端から": (1.0, 0.0), "軽い相の端から": (0.0, 1.0)}
RATIOS = (10.0, 1e3)
FORMS = ("proto", "geo")
REGIONS = ("重い相", "軽い相")


def _g(sig):
    """単位の正方形の中の、x + y < σ の面積。"""
    sig = np.asarray(sig, float)
    return np.where(sig <= 0.0, 0.0, np.where(sig <= 1.0, 0.5 * sig**2, np.where(sig <= 2.0, 1.0 - 0.5 * (2.0 - sig) ** 2, 1.0)))


def exact_q(n, n_gam, n_a, n_b, r, qa, qb, k=K):
    """q″ = k² q、q(n_a) = qa、q(n_b) = qb、界面 n_gam で q と β q′ が連続（β = 1：n < n_gam、β = r：n > n_gam）。"""
    A = np.array([[math.cosh(k * (n_a - n_gam)), math.sinh(k * (n_a - n_gam))],
                  [math.cosh(k * (n_b - n_gam)), math.sinh(k * (n_b - n_gam)) / r]])
    a, b1 = np.linalg.solve(A, np.array([qa, qb]))
    n = np.asarray(n, float)
    return np.where(n < n_gam, a * np.cosh(k * (n - n_gam)) + b1 * np.sinh(k * (n - n_gam)), a * np.cosh(k * (n - n_gam)) + (b1 / r) * np.sinh(k * (n - n_gam)))


def grid(N, a):
    h = 1.0 / N
    mR = int(math.ceil(L * SQ2 / h))
    ms = np.arange(-mR - 1, mR)                                  # セルの m。中心の n = (m + 1) h / √2
    nm = (ms + 1) * h / SQ2
    s = round(SQ2 * N0 * N) + a                                  # 界面：x + y = s h。セルの中の位置 a は、格子に依らない
    return h, ms, nm, s, s * h / SQ2


def solve(N, r, a, form, drive, shift=0.0):
    """式を解き、厳密解（界面を shift だけずらした物と比べる時は shift ≠ 0）との差を、相の領域ごとの相対の誤差で返す。"""
    h, ms, nm, s, n_gam = grid(N, a)
    qa, qb = DRIVES[drive]
    fc = _g(s - ms)                                              # セルの重い相の割合
    if form == "proto":
        rho_c = fc + (1.0 - fc) / r
        rho_f = 0.5 * (rho_c[:-1] + rho_c[1:])                   # 面（m と m + 1 の間）
    else:
        fd = _g(s - (ms[:-1] + 0.5))                             # 双対のセル
        rho_f = fd + (1.0 - fd) / r
    bf = 1.0 / rho_f
    c = math.cos(K * h / SQ2)
    nn = ms.size
    A = np.zeros((nn, nn))
    b = np.zeros(nn)
    A[0, 0] = A[-1, -1] = 1.0
    b[0], b[-1] = qa, qb
    idx = np.arange(1, nn - 1)
    A[idx, idx] = -(bf[idx] + bf[idx - 1])
    A[idx, idx + 1] = c * bf[idx]
    A[idx, idx - 1] = c * bf[idx - 1]
    P = np.linalg.solve(A, b)
    q = exact_q(nm, n_gam + shift, nm[0], nm[-1], r, qa, qb)
    out = {}
    for name, mask in (("重い相", nm <= n_gam - 0.25 * L), ("軽い相", nm >= n_gam + 0.25 * L)):
        out[name] = float(np.abs(P - q)[mask].max() / np.abs(q)[mask].max())
    return out


def sensitivity(N, r, a, drive, eps=1e-6):
    """厳密解の界面の位置への感度 S（相の領域ごと。max|∂q/∂n_Γ| ÷ max|q|）。"""
    h, ms, nm, s, n_gam = grid(N, a)
    qa, qb = DRIVES[drive]
    q0 = exact_q(nm, n_gam, nm[0], nm[-1], r, qa, qb)
    dq = (exact_q(nm, n_gam + eps, nm[0], nm[-1], r, qa, qb) - exact_q(nm, n_gam - eps, nm[0], nm[-1], r, qa, qb)) / (2 * eps)
    out = {}
    for name, mask in (("重い相", nm <= n_gam - 0.25 * L), ("軽い相", nm >= n_gam + 0.25 * L)):
        out[name] = float(np.abs(dq)[mask].max() / np.abs(q0)[mask].max())
    return out


def orders(e):
    return [math.log2(e[i] / e[i + 1]) for i in range(len(e) - 1)]


def readable_table(verbose):
    """(U4)：行（駆動 × 密度比 × 相の領域）ごとの S h_n ÷ D（N = 1024。位置 4 通りの最小）。10 以上が「読める」。"""
    N = NS[-1]
    hn = 1.0 / N / SQ2
    tab = {}
    for drive in DRIVES:
        for r in RATIOS:
            for reg in REGIONS:
                vals = []
                for a in PHASES:
                    S = sensitivity(N, r, a, drive)[reg]
                    D = max(solve(N, 1.0, a, f, drive)[reg] for f in FORMS)
                    vals.append(S * hn / D)
                tab[(drive, r, reg)] = min(vals)
                if verbose:
                    print("    (U4) %s、密度比 %g、%s：S h_n ÷ D の最小 %.3g（位置 4 通り）→ %s" % (drive, r, reg, min(vals), "読める" if min(vals) >= 10 else "読めない（感度が足りない）"))
    return tab


def tools():
    ok = {}
    worst = []
    for drive in DRIVES:
        for a in PHASES:
            for reg in REGIONS:
                e = [solve(N, 1.0, a, "proto", drive)[reg] for N in NS]
                worst += orders(e)[-2:]
    ok["U1"] = all(1.9 <= x <= 2.1 for x in worst)
    print("(U1) 密度比 1：最後の 2 組の次数の最小 %.3f・最大 %.3f（16 行）  %s" % (min(worst), max(worst), "当たり" if ok["U1"] else "外れ"))
    w2 = 0.0
    for r in (10.0, 1e3):
        for qa, qb in DRIVES.values():
            ng, na, nb, e = 0.0371, -0.5, 0.5, 1e-4
            f = lambda x: float(exact_q(np.array([x]), ng, na, nb, r, qa, qb)[0])  # noqa: E731
            w2 = max(w2, abs(f(na) - qa), abs(f(nb) - qb), abs(f(ng + 1e-12) - f(ng - 1e-12)))
            fl = (f(ng - e) - f(ng - 2 * e)) / e + 1.5 * e * K**2 * f(ng - 1.5 * e)      # 界面での片側の勾配（1 次の外挿）
            fr = (f(ng + 2 * e) - f(ng + e)) / e - 1.5 * e * K**2 * f(ng + 1.5 * e)
            w2 = max(w2, abs(r * fr - fl) / max(abs(fl), 1e-3))
            for x in (-0.3, 0.3):
                w2 = max(w2, abs((f(x + e) - 2 * f(x) + f(x - e)) / e**2 - K**2 * f(x)) / max(K**2 * abs(f(x)), 1e-3) * 1e-2)
    ok["U2"] = w2 <= 1e-5
    print("(U2) 厳密解の確かめ（両端・界面の連続・流束の連続・各相の式）の最大の食い違い %.1e  %s" % (w2, "当たり" if ok["U2"] else "外れ"))
    s1 = max(sensitivity(256, 1.0, a, d)[reg] for a in PHASES for d in DRIVES for reg in REGIONS)
    h, ms, nm, s, ng = grid(256, 0.35)
    qa, qb = DRIVES["軽い相の端から"]
    eps = 1e-6
    dq = (exact_q(nm, ng + eps, nm[0], nm[-1], 1e9, qa, qb) - exact_q(nm, ng - eps, nm[0], nm[-1], 1e9, qa, qb)) / (2 * eps)
    ref = K * np.sinh(K * (nm[-1] - nm)) / math.cosh(K * (nm[-1] - ng)) ** 2
    mask = nm >= ng + 0.25 * L
    d3 = float(np.abs(dq - ref)[mask].max() / np.abs(ref)[mask].max())
    ok["U3"] = s1 <= 1e-8 and d3 <= 1e-5
    print("(U3) 感度：密度比 1 で S の最大 %.1e。r = 1e9・軽い相の端から：Neumann の壁の式との差（相対）%.1e  %s" % (s1, d3, "当たり" if ok["U3"] else "外れ"))
    tab = readable_table(verbose=True)
    ok["U4"] = any(v >= 10 for v in tab.values())
    print("(U4) 読める行 %d／%d  %s" % (sum(v >= 10 for v in tab.values()), len(tab), "当たり" if ok["U4"] else "外れ（読める行が無い）"))
    N = NS[-1]
    hn = 1.0 / N / SQ2
    good = True
    for (drive, r, reg), v in tab.items():
        if v < 10:
            continue
        for a in PHASES:
            ratio = solve(N, r, a, "geo", drive, shift=16 * hn)[reg] / (16 * hn * sensitivity(N, r, a, drive)[reg])
            good = good and (0.8 <= ratio <= 1.2)
    ok["U5"] = bool(good)
    print("(U5) 見える事の対照（界面を 16 h_n ずらした厳密解との差 ÷ (16 h_n S) が [0.8, 1.2]。読める行の全て。値は出さない）  %s" % ("当たり" if ok["U5"] else "外れ"))
    fin = True
    for drive in DRIVES:
        for r in RATIOS:
            for form in FORMS:
                for a in PHASES:
                    for N in (32, 64):
                        fin = fin and all(math.isfinite(v) and v > 0 for v in solve(N, r, a, form, drive).values())
    ok["U6"] = bool(fin)
    print("(U6) 通し（値は出さない）：有限 %s  %s" % (fin, "当たり" if ok["U6"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k_, "当たり" if v else "外れ") for k_, v in ok.items()))
    return ok


def main():
    tab = readable_table(verbose=False)
    N = NS[-1]
    hn = 1.0 / N / SQ2
    rows = {}
    for drive in DRIVES:
        for r in RATIOS:
            for reg in REGIONS:
                rd = tab[(drive, r, reg)] >= 10
                for form in FORMS:
                    for a in PHASES:
                        e = [solve(n_, r, a, form, drive)[reg] for n_ in NS]
                        o = orders(e)
                        rel = e[-1] / (sensitivity(N, r, a, drive)[reg] * hn)
                        rows[(drive, r, reg, form, a)] = (o, rel)
                        print("(%s) %s、密度比 %g、%s、%s、a = %.2f：E = %s（次数 %s）｜ E ÷ (S h_n)〔N = 1024〕= %.4g" % (
                            "読む" if rd else "記録だけ", drive, r, reg, form, a, "・".join("%.3e" % x for x in e), "・".join("%.2f" % x for x in o), rel))

    def sel(drive, r, reg, form=None):
        return [v for (d_, r_, g_, f_, a_), v in rows.items() if d_ == drive and r_ == r and g_ == reg and (form is None or f_ == form)]

    res = {}
    j1 = [x for r in RATIOS for (o, _) in sel("軽い相の端から", r, "軽い相") for x in o[-2:]]
    res["J1"] = all(0.8 <= x <= 1.2 for x in j1)
    all2 = all(x >= 1.7 for x in j1)
    j2g = [rel for (_, rel) in sel("軽い相の端から", 1e3, "軽い相", "geo")]
    j2p = [rel for (_, rel) in sel("軽い相の端から", 1e3, "軽い相", "proto")]
    res["J2"] = all(0.4 <= x <= 1.6 for x in j2g) and all(0.9 <= x <= 2.1 for x in j2p)
    j3 = sel("重い相の端から", 1e3, "重い相")
    res["J3"] = all(x >= 1.8 for (o, _) in j3 for x in o[-2:]) and all(rel <= 0.03 for (_, rel) in j3)
    j4 = sel("重い相の端から", 10.0, "重い相")
    res["J4"] = all(o[-1] <= 1.5 for (o, _) in j4) and all(0.02 <= rel <= 0.4 for (_, rel) in j4)
    print("    (J1) 最後の 2 組の次数：最小 %.3f・最大 %.3f（%d 個）" % (min(j1), max(j1), len(j1)))
    print("    (J2) E ÷ (S h_n)：geo %s ｜ proto %s" % ("・".join("%.3f" % x for x in j2g), "・".join("%.3f" % x for x in j2p)))
    print("    (J3) 最後の 2 組の次数の最小 %.3f、E ÷ (S h_n) の最大 %.4f" % (min(x for (o, _) in j3 for x in o[-2:]), max(rel for (_, rel) in j3)))
    print("    (J4) 最後の 1 組の次数の最大 %.3f、E ÷ (S h_n) の最小 %.4f・最大 %.4f" % (max(o[-1] for (o, _) in j4), min(rel for (_, rel) in j4), max(rel for (_, rel) in j4)))
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v else "外れ") for k_, v in res.items()))
    print("読み：" + ("前の主張（内部 1 次）は、45° でも、感度の在る読みでは成り立つ。(A1) の外れは読み方による" if res["J1"] else
                    ("45° の界面では 1 次が見えない。主張 1 の範囲を直す" if all2 else "読めない")))


if __name__ == "__main__":
    from _template import run_gated
    if "--tools" in sys.argv:
        sys.exit(0 if all(tools().values()) else 1)
    else:
        run_gated(tools, main)
