"""#482 順 67′（順 66 の (b) の残り）：切れるセル 1 つの模型で、質量の立ち上がりが時間の 2 次（角から切れる：斜めの界面）の時の、見かけの次数。**数の確かめは、この 1 回だけ**（B の指示）。
門つき（`_template.entry3`）。順 66 の台本 `482_66_minimal_models.py` の関数を使う。**新しい方式の候補は出さない。D の小さい模型で、試作ではない。未監修。**

模型：(m u)′ = ṁ u_in − κ(u − g)、u_in = 1、g = 0、κ = r/Re_h。質量の履歴 m(t) = 1 + (r − 1) q(t)、t ∈ [0, 1]（事象の始まりは t_s = 0.25）：
  "lin" ：q = t（辺から切れる：格子にそろった界面。順 66 の模型）
  "quad"：q = 2t²（t < 1/2）、1 − 2(1 − t)²（t ≥ 1/2）（角から入り、角から出る）
  どちらも、幅 1/4096 の区分的な 1 次の関数として与える（その関数に対して、厳密解が区間ごとに閉じた式で出る。形の 1 ステップは、ステップの始めと終わりの質量だけを使う）。
読む量：t = 2 での誤差（厳密解との差）、C_k = 0.25/2^k（k = 0〜9）、見かけの次数 p_k = log₂(e_k/e_{k+1})。事象の始まりがステップの境に在る例（δ = 0）で読む。

2 段の実行
  1 段目 `--tools`
    (T1) "lin" の履歴で、順 66 の台本の `orders` と同じ p（差 0.02 以下：区分の幅だけの違い）。
    (T2) 質量が動かない（r = 1）時 p ∈ [1.8, 2.2]。κ = 0 の時、"quad" でも厳密（1e-10）。
    (S1 感度) この読みが、質量の履歴と Re_h の違いを見分ける：既に記録の在る "lin" で、s ≥ 20 の p の平均が、Re_h = 2.4 の方が 1.2 より 0.2 以上小さい（順 66 の記録：1.44〜1.52 と 1.84〜1.86）。
  1 段目の実行の記録
    1 回目（コミット 3a84a0b。読む行は流していない）：T1 0.000・S1 感度（1.46・1.84）は当たり。**T2 外れ**（p が nan）：質量が動かない時の行を、始めの値 0・隣の値 0 で作っていて、解が 0 のまま（誤差 0）だった。
      行の作りの誤り（D）。始めの値 1 から緩む形（順 66 の台本の T2 と同じ）に直した。
    2 回目（コミット f8bd223。`--tools` を単独の命令で、終了の値 0）：
      (T1) "lin" の p と、順 66 の台本の p の差の最大 0.000  当たり
      (T2) 質量が動かない時の p 2.01・2.00・2.00・2.00、κ = 0 の時の誤差 2.1e-15  当たり
      (S1 感度) "lin"・s ≥ 44 の p の平均：Re_h = 2.4 で 1.46、1.2 で 1.84  当たり
  2 段目（引数なし）の見込み：下の PRED。
  2 段目の実行の記録（p は k = 0 → 1 から）
    (表) quad・Re_h = 2.4・δ = 0：p = 2.83・2.10・2.14・2.15・2.07・2.03・1.97・1.80・1.39 ｜ k = 2〜6 の平均 2.07 ｜ 誤差 3.3e-03 → 9.0e-09
    (表) quad・Re_h = 1.2・δ = 0：p = 2.06・2.09・2.12・2.05・2.03・2.01・1.99・1.92・1.71 ｜ k = 2〜6 の平均 2.04 ｜ 誤差 1.7e-03 → 6.6e-09
    (表) quad・Re_h = 0.6・δ = 0：p = 1.99・2.10・2.04・2.03・2.02・2.01・2.03・2.09・2.43 ｜ k = 2〜6 の平均 2.03 ｜ 誤差 7.6e-04 → 1.7e-09
    (表) lin・Re_h = 2.4・δ = 0：p = 1.44・1.45・1.48・1.52・1.59・1.69・1.81・1.91・1.97 ｜ k = 2〜6 の平均 1.62 ｜ 誤差 1.1e-02 → 3.7e-07
    (表) lin・Re_h = 1.2・δ = 0：p = 1.84・1.84・1.85・1.86・1.89・1.92・1.97・2.00・2.01 ｜ k = 2〜6 の平均 1.90 ｜ 誤差 4.9e-03 → 3.3e-08
    (表) lin・Re_h = 0.6・δ = 0：p = 1.68・1.83・1.90・1.94・1.97・1.98・1.99・1.99・2.00 ｜ k = 2〜6 の平均 1.96 ｜ 誤差 5.5e-04 → 3.5e-09
    (記録) quad・Re_h = 2.4・δ = 0.0371：p = 1.39・2.32・2.33・2.16・2.07・2.03・1.98・1.85・1.49
    (記録) quad・Re_h = 1.2・δ = 0.0371：p = 1.68・2.57・2.03・2.06・2.04・2.01・1.99・1.94・1.77
    (記録) quad・Re_h = 0.6・δ = 0.0371：p = 2.40・2.08・2.05・2.03・2.02・2.01・2.02・2.07・2.29
    (記録) quad・Re_h = 1.2・密度比 10・δ = 0：p = 1.94・2.05・2.04・2.02・2.01・2.00・1.98・1.91・1.69
    (記録) quad・Re_h = 1.2・密度比 100・δ = 0：p = 2.01・2.10・2.11・2.06・2.03・2.01・1.99・1.92・1.71
    Q：p̄(0.6)・p̄(1.2)・p̄(2.4) = 2.03・2.04・2.07  外れ
    **Q：外れ**（向きは見込みのとおりだが、差が 0.04 で線 0.10 に届かない。Re_h = 2.4 の k = 8 が 1.39 で、線 1.6 の下）。
    事実：**角から切れる時、この模型の見かけの次数は、どの Re_h でも k = 6 まで 2.0〜2.15**（密度比 10・100、位相をずらした例でも同じ）。次数の低下は出ない。
      k = 7・8 で Re_h = 2.4・1.2 の p が 1.4〜1.9 に下がるのは、刻み（C = 0.002・0.001）が、質量の履歴の区分の幅（1/4096）に近づく所で、区分ごとの折れ（"lin" と同じ型）が見え始めた物と読む（確かめていない）。
    数の確かめは、この 1 回で終わり（B の指示）。
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
_sp = importlib.util.spec_from_file_location("m66", os.path.join(_here, "482_66_minimal_models.py"))
M66 = importlib.util.module_from_spec(_sp)
_sp.loader.exec_module(M66)
from _template import entry3  # noqa: E402

NF = 4096
TS = 0.25
KS = tuple(range(10))

PRED = {
    "Q 角から切れる時の、Re_h への依り方（B の 2 への確かめ）": {
        "線": "密度比 1000・δ = 0・質量の履歴 \"quad\"：k = 2〜6 の p の平均 p̄ が、p̄(Re_h = 0.6) ≤ p̄(1.2) ≤ p̄(2.4)、かつ p̄(2.4) − p̄(0.6) ≥ 0.10（＝格子を細かくすると次数が下がる向き。\"lin\" とは逆）。Re_h = 2.4 の p は、全ての k で 1.6 以上（\"lin\" の 1.44〜1.52 のような、`1 + 1/Re_h` の値に留まる事は無い）",
        "見積もり": "角から切れる時、積分因子は exp((κ/√a) arctan(√a t))（有界）で、解に質量の冪の尾は無い：軽い間は粘性で隣に強く結ばれ（κ/√a ≈ √r/Re_h ≈ 26）、解は ṁ/(ṁ + κ) に従ってなめらかに動く。残るのは、補正の段（段の次数 1）の硬い成分での低下（#514 の 14.1 節：誤差 ≈ c τ² φ″/(1 + x)、x ∝ κ τ/m ∝ r C/Re_h）で、Re_h が小さいほど x が大きく、次数が低い。大きさ：x は 1〜100 の範囲で、p は 1.2〜1.9",
        "感度": "S1 感度",
        "時刻": "事象の始まりがステップの境に在る例（δ = 0）で読む。ずれた例（δ = 0.0371）は、順 66 の事実 4 のとおり粗い刻みで乱れるので、同じ表に記録だけ",
    },
}


def qfun(t, kind):
    t = min(1.0, max(0.0, t))
    if kind == "lin":
        return t
    return 2.0 * t * t if t < 0.5 else 1.0 - 2.0 * (1.0 - t) ** 2


def mass(t, r, kind, delta):
    """幅 1/NF の区分的な 1 次の関数（節点で qfun に一致）。"""
    x = (t - TS - delta) * NF
    i = math.floor(x)
    f = x - i
    q = (1.0 - f) * qfun(i / NF, kind) + f * qfun((i + 1) / NF, kind)
    return 1.0 + (r - 1.0) * q


def run(r, Re, k, kind, delta=0.0, kap_scale=1.0, t_end=2.0):
    C = 0.25 / 2**k
    kap = kap_scale * r / Re
    n = int(round(t_end / C))
    u = 0.0
    for i in range(n):
        u = M66.p1c_step(u, mass(i * C, r, kind, delta), mass((i + 1) * C, r, kind, delta), C, kap)
    # 厳密解：区分ごと（幅 1/NF。δ のずれも節点に入れる）
    ue = 0.0
    nodes = sorted({j / NF + TS + delta for j in range(0, NF + 1)} | {0.0, t_end})
    nodes = [x for x in nodes if 0.0 <= x <= t_end]
    for a, b in zip(nodes[:-1], nodes[1:]):
        ue = M66.exact_step(ue, mass(a, r, kind, delta), mass(b, r, kind, delta), b - a, kap)
    return u, ue


def orders(r, Re, kind, delta=0.0, ks=KS, kap_scale=1.0):
    e = [abs(np.subtract(*run(r, Re, k, kind, delta, kap_scale))) for k in ks]
    p = [math.log2(e[i] / e[i + 1]) if e[i] > 0 and e[i + 1] > 0 else float("nan") for i in range(len(ks) - 1)]
    return np.array(p), np.array(e)


def _r(a):
    return "・".join("%.2f" % x for x in a)


def tools():
    ok = {}
    pa, _ = orders(1000.0, 1.2, "lin")
    _, pb, _ = M66.orders(1000.0, 1.2, 0.0, ks=KS)
    w1 = float(np.abs(pa - pb).max())
    ok["T1"] = w1 <= 0.02
    print("(T1) \"lin\" の p と、順 66 の台本の p の差の最大 %.3f  %s" % (w1, "当たり" if ok["T1"] else "外れ"))
    def const_mass(k):                                                # 質量が動かない時（始めの値 1 から、隣の値 0 へ緩む）
        C, u, ue = 0.25 / 2**k, 1.0, 1.0
        for _ in range(int(round(2.0 / C))):
            u, ue = M66.p1c_step(u, 1.0, 1.0, C, 3.0), M66.exact_step(ue, 1.0, 1.0, C, 3.0)
        return abs(u - ue)
    e1 = [const_mass(k) for k in range(3, 8)]
    p1 = np.array([math.log2(e1[i] / e1[i + 1]) for i in range(4)])
    w0 = max(abs(np.subtract(*run(r, 1.2, 2, "quad", kap_scale=0.0))) for r in (10.0, 1000.0))
    ok["T2"] = bool(np.all((p1 >= 1.8) & (p1 <= 2.2))) and w0 <= 1e-10
    print("(T2) 質量が動かない時の p %s、κ = 0 の時の誤差 %.1e  %s" % (_r(p1), w0, "当たり" if ok["T2"] else "外れ"))
    m = {Re: float(np.mean(orders(1000.0, Re, "lin")[0][:3])) for Re in (2.4, 1.2)}      # k = 0〜2：s = 180〜44
    ok["S1 感度"] = m[2.4] <= m[1.2] - 0.2
    print("(S1 感度) \"lin\"・s ≥ 44 の p の平均：Re_h = 2.4 で %.2f、1.2 で %.2f  %s" % (m[2.4], m[1.2], "当たり" if ok["S1 感度"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


def main():
    pbar = {}
    for kind in ("quad", "lin"):
        for Re in (2.4, 1.2, 0.6):
            p, e = orders(1000.0, Re, kind)
            pbar[(kind, Re)] = float(np.mean(p[2:7]))
            print("(表) %s・Re_h = %.1f・δ = 0：p = %s ｜ k = 2〜6 の平均 %.2f ｜ 誤差 %.1e → %.1e" % (kind, Re, _r(p), pbar[(kind, Re)], e[0], e[-1]))
    for Re in (2.4, 1.2, 0.6):
        p, _ = orders(1000.0, Re, "quad", delta=0.0371)
        print("(記録) quad・Re_h = %.1f・δ = 0.0371：p = %s" % (Re, _r(p)))
    for r in (10.0, 100.0):
        p, _ = orders(r, 1.2, "quad")
        print("(記録) quad・Re_h = 1.2・密度比 %g・δ = 0：p = %s" % (r, _r(p)))
    q = pbar[("quad", 0.6)] <= pbar[("quad", 1.2)] <= pbar[("quad", 2.4)] and pbar[("quad", 2.4)] - pbar[("quad", 0.6)] >= 0.10
    q &= bool(np.all(orders(1000.0, 2.4, "quad")[0] >= 1.6))
    print("    Q：p̄(0.6)・p̄(1.2)・p̄(2.4) = %.2f・%.2f・%.2f  %s" % (pbar[("quad", 0.6)], pbar[("quad", 1.2)], pbar[("quad", 2.4)], "当たり" if q else "外れ"))


if __name__ == "__main__":
    entry3(tools, main, PRED, __file__)
