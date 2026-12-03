"""#482 順 66：時間とともに変わる質量を持つ系の、時間の精度 ―― 解析的に解ける最小の模型（スカラーと、拘束つきの 2 自由度）。門つき（`_template.entry3`）。
**新しい方式の候補は出さない。** 試作の形（P1c）を最小の模型に落とした物の誤差を、厳密解と比べるだけ。**D の小さい模型で、試作ではない。未監修。**

模型（切れるセル 1 つの運動量の式。本文は PR #514 の 14 節）
  (m u)′ = ṁ u_in − κ (u − g)。m(t)：界面がセルを横切る間（長さ 1 = h/V）に、軽い相の質量 m_l から重い相の質量 m_h = r m_l へ、時間の 1 次で増える。
  u_in：入ってくる流体の速度、g：粘性でつながる隣の速度（どちらも一定に取る）、κ：粘性の結合。無次元の量：s = ṁ τ/m（1 ステップの質量の相対の変化。軽い時に (r − 1) C）、
  d = κ τ/m。T2 の配置に合わせて κ = r/Re_h（Re_h = V h/ν_重：N = 32・64・128 で 2.4・1.2・0.6）。C = 1 ステップに界面が進む割合。
  厳密解（m が 1 次の間）：u − φ = (u_0 − φ)(m_0/m)^{1 + κ/ṁ}、φ = (ṁ u_in + κ g)/(ṁ + κ)。
  P1c をこの模型に落とした 1 ステップ（`prototypes/mac_v3/p1b.py` の `transport_step`・`mac_v2/tp.py` の `StageSolver.solve` の形）：
    運ぶ：u⋆ = (m⁰ u + Δm ū_in)/m¹（質量と運動量の同じ流束。土台は相殺して消える：土台が効くのは 2 自由度以上）。a = (u⋆ − u)/τ。
    補正：2 段の形（γ = 1 − 1/√2）を、U′ = a − (κ/m¹)(U − g) に（係数は終わりの質量 m¹）。
  拘束つきの 2 自由度：切れるセルの面と、純相（重い）の面 n_b 個が、発散 0 で同じ流束 U を持つ：((m + n_b r) U)′ = ṁ u_in − κ(U − g)（圧力が質量を足し合わせる）。
読む量：事象の後の時刻 t = 2 での誤差 e_k（厳密解との差の絶対値）、C_k = 0.25/2^k、見かけの次数 p_k = log₂(e_k/e_{k+1})、s_k = (r − 1) C_k。
  事象の始まりの位相：ステップの境の上（δ = 0）と、ずれた例（δ = 0.0371）。

2 段の実行
  1 段目 `--tools`
    (T1) 厳密な 1 ステップの式が、細かい刻みの 4 次の Runge–Kutta と合う（1e-8）。
    (T2) 答えの分かっている行：質量が動かない（r = 1）時、P1c の模型は 2 次（p ∈ [1.8, 2.2]）。κ = 0 の時、どの r でも厳密（誤差 1e-12 以下）。
    (T3) Prothero–Robinson の式（14 節の導出）：補正の 2 段の形を u′ = −λ(u − φ) + φ′（φ = sin t）に当てた時、τλ = 0.01 で p ∈ [1.8, 2.2]、τλ = 100 で p ∈ [0.8, 1.2]、
         かつ τλ = 100 での誤差が ((1 − γ)/2) τ |φ″|/λ の 0.5〜2 倍。
    (S1 感度) 次数の読み：補正を後退オイラー（1 次と分かっている）に替えると、s ≤ 0.1 で p ≤ 1.3（2 段の形では 1.7 以上）。
    (T5) 通し。
  1 段目の実行の記録：（実行の後に書く）
  2 段目（引数なし）の見込み：下の PRED。記録は実行の後に書く。
"""

from __future__ import annotations

import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _template import entry3  # noqa: E402

GAM = 1.0 - 1.0 / math.sqrt(2.0)
PHASES = ((0.0, "δ = 0（事象の始まりがステップの境）"), (0.0371, "δ = 0.0371（ずれた例）"))
KS = tuple(range(13))

PRED = {
    "K1 密度比の重なり（s = r C の関数か）": {
        "線": "スカラーの模型・Re_h = 1.2・ずれた位相：見かけの次数 p を log₂ s の関数として、密度比 100 の点を密度比 1000 の曲線に 1 次の補間で重ねた時の差の絶対値の平均（s ∈ [0.1, 100] の点）が 0.1 以下",
        "見積もり": "模型は、軽い時の s = (r − 1) C と d = r C/Re_h、重くなった後の κ/m_h = 1/Re_h だけで決まる：r → ∞ で r C の関数。r = 100 と 1000 の違いは (r − 1)/r の 1 % だけ",
        "感度": "S1 感度",
        "時刻": "読む時刻 t = 2（事象の後）。事象の始まりの位相は、ずれた例で読み、境の上の例を並べて出す",
    },
    "K2 見かけの次数と s（順 46 の記録と照らす）": {
        "線": "スカラーの模型・Re_h = 1.2・密度比 1000・位相 2 通り：s ≥ 30 の p の最大が 1.3 以下、s ≤ 0.3 の p の最小が 1.7 以上",
        "見積もり": "s ≫ 1 では、質量が 1 ステップで (1 + s) 倍になる最初のステップの誤差が、刻みに依らない大きさで出る（14 節：厳密解 (1 + s)^{−(1 + d/s)} と、終わりの質量で作った有理式の差）：p は 0〜1。s ≪ 1 では局所 τ³。順 46 の 1 次元の模型の記録（#518 の 15.6 節）：s ≥ 30 で 0.64〜1.04、s ≤ 0.6 で 2",
        "感度": "S1 感度",
        "時刻": "K1 と同じ。位相 2 通りの両方で線を読む",
    },
    "K3 拘束つきの 2 自由度（圧力が質量を足し合わせる）": {
        "線": "純相（重い）の面 1 個と同じ流束を持つ模型（n_b = 1）・Re_h = 1.2・密度比 1000・位相 2 通り：全ての k（s = 250 から）で p ≥ 1.7",
        "見積もり": "有効な質量は m + r：1 ステップの相対の変化は (r − 1) C/(1 + r) ≈ C ≤ 0.25 で、密度比に依らない。s の法則は出ない",
        "感度": "S1 感度",
        "時刻": "K1 と同じ",
    },
}


def exact_step(u, m0, m1, tau, kap, uin=1.0, g=0.0):
    if m1 == m0:
        return g + (u - g) * math.exp(-kap * tau / m0)
    md = (m1 - m0) / tau
    phi = (md * uin + kap * g) / (md + kap)
    return phi + (u - phi) * (m0 / m1) ** (1.0 + kap / md)


def sdirk(u, lam, a, g, tau):
    U1 = (u + GAM * tau * (a + lam * g)) / (1.0 + GAM * tau * lam)
    k1 = (U1 - u) / (GAM * tau)
    return (u + (1.0 - GAM) * tau * k1 + GAM * tau * (a + lam * g)) / (1.0 + GAM * tau * lam)


def be(u, lam, a, g, tau):
    return (u + tau * (a + lam * g)) / (1.0 + tau * lam)


def p1c_step(u, m0, m1, tau, kap, uin=1.0, g=0.0, corr=sdirk):
    us = (m0 * u + (m1 - m0) * uin) / m1
    return corr(u, kap / m1, (us - u) / tau, g, tau)


def mass(t, ts, r, mb=0.0):
    return mb + 1.0 + (r - 1.0) * min(1.0, max(0.0, t - ts))


def run(r, Re, k, delta, nb=0, corr=sdirk, kap_scale=1.0, t_end=2.0):
    """戻り値：(P1c の模型の値, 厳密解)。"""
    C = 0.25 / 2**k
    ts, kap, mb = 0.25 + delta, kap_scale * r / Re, nb * r
    n = int(round(t_end / C))
    u = ue = 0.0
    for i in range(n):
        t0, t1 = i * C, (i + 1) * C
        u = p1c_step(u, mass(t0, ts, r, mb), mass(t1, ts, r, mb), C, kap, corr=corr)
        pts = sorted({t0, t1, *[x for x in (ts, ts + 1.0) if t0 < x < t1]})          # 厳密解は、質量の折れの点で分ける
        for a, b in zip(pts[:-1], pts[1:]):
            ue = exact_step(ue, mass(a, ts, r, mb), mass(b, ts, r, mb), b - a, kap)
    return u, ue


def orders(r, Re, delta, nb=0, corr=sdirk, ks=KS, kap_scale=1.0):
    e = [abs(np.subtract(*run(r, Re, k, delta, nb, corr, kap_scale))) for k in ks]
    p = [math.log2(e[i] / e[i + 1]) if e[i + 1] > 0 and e[i] > 0 else float("nan") for i in range(len(ks) - 1)]
    s = [(r - 1.0) * 0.25 / 2 ** (k + 0.5) for k in ks[:-1]]                            # 2 つの刻みの幾何平均での s
    return np.array(s), np.array(p), np.array(e)


def _r(a):
    return "・".join("%.2f" % x for x in a)


def tools():
    ok = {}
    # (T1) 厳密な式と RK4
    w = 0.0
    for m0, m1, tau, kap in ((1.0, 3.5, 0.2, 2.0), (1.0, 1.0, 0.3, 5.0), (2.0, 40.0, 0.05, 700.0)):
        n, u = 20000, 0.3
        h = tau / n
        f = lambda t, y: ((m1 - m0) / tau * (1.0 - y) - kap * y) / (m0 + (m1 - m0) * t / tau)   # noqa: E731
        t = 0.0
        for _ in range(n):
            k1 = f(t, u)
            k2 = f(t + h / 2, u + h / 2 * k1)
            k3 = f(t + h / 2, u + h / 2 * k2)
            k4 = f(t + h, u + h * k3)
            u, t = u + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4), t + h
        w = max(w, abs(u - exact_step(0.3, m0, m1, tau, kap)))
    ok["T1"] = w <= 1e-8
    print("(T1) 厳密な 1 ステップの式と RK4 の差の最大 %.1e  %s" % (w, "当たり" if ok["T1"] else "外れ"))
    # (T2) r = 1（質量が動かない）で 2 次、κ = 0 で厳密
    C0 = lambda k: 0.25 / 2**k                                          # noqa: E731

    def const_mass(k):
        C, u, ue = C0(k), 1.0, 1.0
        for _ in range(int(round(2.0 / C))):
            u, ue = p1c_step(u, 1.0, 1.0, C, 3.0), exact_step(ue, 1.0, 1.0, C, 3.0)
        return abs(u - ue)
    e = [const_mass(k) for k in range(3, 8)]
    p2 = [math.log2(e[i] / e[i + 1]) for i in range(4)]
    w0 = max(abs(np.subtract(*run(r, 1.2, 2, 0.0371, kap_scale=0.0))) for r in (10.0, 1000.0))
    ok["T2"] = all(1.8 <= x <= 2.2 for x in p2) and w0 <= 1e-12
    print("(T2) 質量が動かない時の p %s、κ = 0 の時の誤差の最大 %.1e  %s" % (_r(p2), w0, "当たり" if ok["T2"] else "外れ"))
    # (T3) Prothero–Robinson
    def pr(lam, tau, T=2.0):
        u, t = 0.0, 0.0
        for _ in range(int(round(T / tau))):
            # u′ = −λ(u − sin t) + cos t：2 段の形（段の時刻 t + γτ、t + τ）
            f = lambda tt: lam * math.sin(tt) + math.cos(tt)             # noqa: E731
            U1 = (u + GAM * tau * f(t + GAM * tau)) / (1.0 + GAM * tau * lam)
            k1 = (U1 - u) / (GAM * tau)
            u = (u + (1.0 - GAM) * tau * k1 + GAM * tau * f(t + tau)) / (1.0 + GAM * tau * lam)
            t += tau
        return abs(u - math.sin(T))
    tau = 2.0 / 64
    pa = math.log2(pr(0.01 / tau, tau) / pr(0.01 / tau, tau / 2))       # 同じ λ で刻みを半分（τλ = 0.01 → 0.005）
    lam_s = 100.0 / tau
    pb = math.log2(pr(lam_s, tau) / pr(lam_s, tau / 2))
    coef = pr(lam_s, tau) / (0.5 * (1.0 - GAM) * tau * abs(math.sin(2.0)) / lam_s)
    ok["T3"] = 1.8 <= pa <= 2.2 and 0.8 <= pb <= 1.2 and 0.5 <= coef <= 2.0
    print("(T3) Prothero–Robinson：τλ = 0.01 で p = %.2f、τλ = 100 で p = %.2f、誤差 ÷ ((1 − γ)/2 · τ|φ″|/λ) = %.2f  %s" % (pa, pb, coef, "当たり" if ok["T3"] else "外れ"))
    # (S1 感度)
    s1, pB, _ = orders(1000.0, 1.2, 0.0371, corr=be)
    s2, pS, _ = orders(1000.0, 1.2, 0.0371)
    small = s1 <= 0.1
    ok["S1 感度"] = bool(np.all(pB[small] <= 1.3) and np.all(pS[small] >= 1.7))
    print("(S1 感度) s ≤ 0.1：補正を後退オイラーに替えた p %s、2 段の形の p %s  %s" % (_r(pB[small]), _r(pS[small]), "当たり" if ok["S1 感度"] else "外れ"))
    fin = all(np.isfinite(orders(r, Re, d, nb)[2]).all() for r in (10.0, 1000.0) for Re in (0.6, 2.4) for d, _ in PHASES for nb in (0, 1))
    ok["T5"] = bool(fin)
    print("(T5) 通し：有限 %s  %s" % (fin, "当たり" if fin else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


def main():
    # 表：見かけの次数 p（スカラーの模型）
    for Re in (2.4, 1.2, 0.6):
        for r in (10.0, 100.0, 1000.0):
            for d, nm in PHASES:
                s, p, e = orders(r, Re, d)
                print("(表) Re_h = %.1f・密度比 %g・%s：s = %s ｜ p = %s ｜ 誤差 %.1e → %.1e" % (Re, r, nm.split("（")[0], "・".join("%.2g" % x for x in s), _r(p), e[0], e[-1]))
    # K1
    sa, pa, _ = orders(100.0, 1.2, 0.0371)
    sb, pb, _ = orders(1000.0, 1.2, 0.0371)
    sel = (sa >= 0.1) & (sa <= 100.0)
    diff = np.abs(pa[sel] - np.interp(np.log2(sa[sel]), np.log2(sb[::-1]), pb[::-1]))
    k1 = float(diff.mean())
    print("    K1 密度比の重なり：差の平均 %.3f（点 %d）  %s" % (k1, int(sel.sum()), "当たり" if k1 <= 0.1 else "外れ"))
    # K2
    k2 = True
    for d, nm in PHASES:
        s, p, _ = orders(1000.0, 1.2, d)
        hi, lo = p[s >= 30.0], p[s <= 0.3]
        print("    K2 %s：s ≥ 30 の p %s、s ≤ 0.3 の p %s" % (nm.split("（")[0], _r(hi), _r(lo)))
        k2 &= bool(hi.max() <= 1.3 and lo.min() >= 1.7)
    print("    K2 見かけの次数と s：%s" % ("当たり" if k2 else "外れ"))
    # K3
    k3 = True
    for d, nm in PHASES:
        s, p, e = orders(1000.0, 1.2, d, nb=1)
        print("    K3 %s（n_b = 1）：p %s ｜ 誤差 %.1e → %.1e" % (nm.split("（")[0], _r(p), e[0], e[-1]))
        k3 &= bool(np.nanmin(p) >= 1.7)
    print("    K3 拘束つきの 2 自由度：%s" % ("当たり" if k3 else "外れ"))
    # 記録だけ：逐次の差の比（試作の読みと同じ形）が、s とともにどう動くか
    for r in (10.0, 100.0, 1000.0):
        u = [run(r, 1.2, k, 0.0371)[0] for k in KS]
        dd = [abs(u[i] - u[i + 1]) for i in range(len(KS) - 1)]
        print("(記録) 逐次の差の比・Re_h = 1.2・密度比 %g：%s" % (r, _r([dd[i] / dd[i + 1] for i in range(len(dd) - 1)])))


if __name__ == "__main__":
    entry3(tools, main, PRED, __file__)
