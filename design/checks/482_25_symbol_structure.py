"""#482 順 25（順 20 の読みを証明にする）の自己点検：1 ステップの形の誤差が h^q F(C) になること、固定の格子で Δt の 1 次の係数が h^{q−1} になること。
記号（フーリエの倍率）だけの計算（時間発展はしない。1 秒未満）。

定理（設計の文の 7 節）  一様な格子・一定の速さ a の移流で、1 ステップの形の倍率を g(θ; C)（θ = kh、C = aΔt/h）とする。
    ε(θ, C) = log(g e^{iCθ}) / C（1 セル進むあたりの誤差の指数）と置くと、時刻 T での、波数 k の成分の相対の誤差は exp((aT/h) ε(kh, C)) − 1。
    q 次の形では ε = E(C) (iθ)^{q+1}(1 + O(θ))、よって誤差 ≈ aT h^q E(C) ∂^{q+1}u：**h^q F(C)** の形。
    固定の格子での Δt の 1 次の係数は a²T h^{q−1} E′(0) ∂^{q+1}u。**E′(0) = 0 の形だけが、固定の格子で Δt の 1 次を持たない。**
    線の方法（空間の記号 λ(θ)、時間積分の安定関数 R）では g = R(Cλ(θ))、ε = (λ + iθ) + c_p C^p λ^{p+1} + …：空間の誤差と時間の誤差が分かれる（交差の項が無い）。

形   donor：運ぶ値 = 提供側。 LW：Lax–Wendroff（2 点の線形の再構成の掃過）。 KA：試作の内部の面の値 c = q_G + (1 − C)/6 [(2 − C) a + (1 + C) b]（`ka.py`）。
     Fromm：c = q_G + (1 − C)/4 (q_D − q_U)。 MOL4：4 次の中心差分 + 古典の RK4。 MOLu3：3 次の上流寄り（(2 − C→0) の KA の値）+ RK4。
読む量  E(C) = lim ε/(iθ)^{q+1}（θ = 1e-2・5e-3 から外挿）、E′(0)（C = ±δ の差分…ではなく、C = 0.02・0.04 の値から）。

2 段の実行（道具の行を、見込みの固定より前に流す）
  1 段目 `--tools`（閉じた式が分かっている物）
    (T1) donor：q = 1、E(C) = (1 − C)/2（C = 0.1・0.3・0.5・0.8 で相対 1e-3）。
    (T2) LW：q = 2、E(C) = −(1 − C²)/6（同）。
    (T3) 全ての形で、C = 1 の倍率が厳密な並進（donor・LW・KA・Fromm：|g − e^{−iθ}| ≤ 1e-12）。
  1 段目の記録（最初の実行で全て当たり）：(T1) 相対の差 8.3e-06、次数 1.00。(T2) 4.8e-05、次数 2.00。(T3) 2.3e-16。

2 段目の見込み（道具の行のコミット `940497c` の後、実行の前に固定）
  (P1) 測った次数が、donor 1、Fromm 2、LW 2、KA 3、MOLu3 3、MOL4 4（C = 0.04・0.25・0.5 で ±0.1）（強）。
  (P2) E′(0) が 0 でない形：|E′(0)/E(0)| が donor・Fromm で 0.5 より大きく、KA で 0.2 より大きい（中：E は donor (1 − C)/2、Fromm ∝ (1 − C)(1 − 2C)、KA ∝ (1 − C²)(2 − C) の見込み）。
  (P3) LW は |E′(0)/E(0)| < 0.05（E ∝ 1 − C²：固定の格子で Δt の 1 次を持たない）（強）。
  (P4) 線の方法（MOL4・MOLu3）は |E′(0)/E(0)| < 0.05（空間の誤差が C に依らない）（強）。
  (P5) donor・Fromm・KA：同じ C（0.25）で格子を倍にした時の、時刻 T の誤差の次数が q（±0.15）（強：h^q F(C)）。
  (P6) donor・Fromm・KA：固定の格子（N = 128）で Δt を半分にした解の差の比が [1.7, 2.3]（C = 0.1 → 0.0125。Δt の 1 次）。同じ Δt での N = 128 ÷ 256 の差の比が 2^{q−1}（±25 %）（中）。
  外れが教えること：(P2)〜(P4) 外れ → E(C) の形の見立ての誤り。(P5)・(P6) 外れ → 「h^q F(C)」「係数 h^{q−1}」は、この形の誤差を表さない。

2 段目の結果（固定 `1af0edd`）：(P2)・(P5)・(P6) 当たり。**(P1)・(P3)・(P4) 外れ**（語は固定のとおり）。外れの中身：
  (P1)：Fromm の C = 0.5 の次数が 3.00（E(0.5) = 0：Fromm は C = 1/2 で 3 次になる。事実で、D の線の置き方が、この特別な C を見ていなかった）。
  (P3)：LW の |E′(0)/E(0)| の見積もりが 0.060（線 0.05）。見積もりは C = 0.02・0.04 の差分で、E′(0.03) = 0.01 を測っている。E = −(1 − C²)/6 なので E′(0) = 0（見積もりの作りの誤り）。
  (P4)：MOL4 の見積もりが 0.333。C = 0.02・θ = 0.01 では、指数が 7e-14 で、丸めが E の虚部に 0.7 % 入った（見積もりの作りの誤り）。MOLu3 は 0.001。
  値：E は、donor (1 − C)/2、Fromm (1 − C)(1 − 2C)/12、KA −(1 − C²)(2 − C)/24 の閉じた式と、表示の桁まで一致（例：KA の C = 0.02・0.25・0.5 で −0.08247・−0.06836・−0.04688）。
  (P5)：同じ C の格子の次数 0.97・0.98（donor）、2.02・2.01（Fromm）、3.00・3.00（KA）。(P6)：Δt を半分にした差の比 2.00・2.00、1.89・1.95、2.24・2.13。同じ Δt での格子の比 0.97・2.05・3.76（2^{q−1} = 1・2・4）。
記録（`--record`。結果の後に足した）：帯の提供側の値を半ステップ進めた形（順 20 の two：c = 1 − (C/2)(1 − z⁻¹)）の E(C)。
"""

from __future__ import annotations

import sys

import numpy as np


def symbol(form, th, C):
    z = np.exp(1j * th)                                        # q_{j+1} = z q_j
    if form in ("donor", "donor2", "LW", "KA", "Fromm"):
        # 面の値 c_{j+1/2}（流れは右向き。提供側 G = j、受け手 D = j+1、上流 U = j−1）を q_j で割った物
        a, b = z - 1.0, 1.0 - 1.0 / z
        c = {"donor": 1.0, "donor2": 1.0 - 0.5 * C * b, "LW": 1.0 + 0.5 * (1.0 - C) * a, "Fromm": 1.0 + 0.25 * (1.0 - C) * (a + b),
             "KA": 1.0 + (1.0 - C) / 6.0 * ((2.0 - C) * a + (1.0 + C) * b)}[form]
        return 1.0 - C * c * (1.0 - 1.0 / z)
    if form == "MOL4":
        lam = -1j * (8.0 * np.sin(th) - np.sin(2.0 * th)) / 6.0
    else:                                                      # MOLu3：面の値 q_G + (2a + b)/6
        c = 1.0 + (2.0 * (z - 1.0) + (1.0 - 1.0 / z)) / 6.0
        lam = -c * (1.0 - 1.0 / z)
    w = C * lam
    return 1.0 + w + w**2 / 2.0 + w**3 / 6.0 + w**4 / 24.0


def eps(form, th, C):
    return np.log(symbol(form, th, C) * np.exp(1j * C * th)) / C


def E_of(form, C, q):
    """E(C) = ε / (iθ)^{q+1} の θ → 0 の極限（2 つの θ から 1 次の外挿）。"""
    t1, t2 = 2e-2, 1e-2
    e1, e2 = eps(form, t1, C) / (1j * t1) ** (q + 1), eps(form, t2, C) / (1j * t2) ** (q + 1)
    return 2.0 * e2 - e1


def order(form, C):
    t1, t2 = 2e-2, 1e-2
    return float(np.log2(abs(eps(form, t1, C)) / abs(eps(form, t2, C)))) - 1.0


def tools():
    ok = {}
    Cs = (0.1, 0.3, 0.5, 0.8)
    d = max(abs(E_of("donor", C, 1) - 0.5 * (1.0 - C)) / (0.5 * (1.0 - C)) for C in Cs)
    ok["T1"] = d <= 1e-3 and all(abs(order("donor", C) - 1.0) <= 0.05 for C in Cs)
    print("(T1) donor：E(C) と (1 − C)/2 の相対の差 %.1e、次数 %s  %s" % (d, "・".join("%.2f" % order("donor", C) for C in Cs), "当たり" if ok["T1"] else "外れ"))
    d = max(abs(E_of("LW", C, 2) + (1.0 - C * C) / 6.0) / ((1.0 - C * C) / 6.0) for C in Cs)
    ok["T2"] = d <= 1e-3 and all(abs(order("LW", C) - 2.0) <= 0.05 for C in Cs)
    print("(T2) LW：E(C) と −(1 − C²)/6 の相対の差 %.1e、次数 %s  %s" % (d, "・".join("%.2f" % order("LW", C) for C in Cs), "当たり" if ok["T2"] else "外れ"))
    th = np.linspace(0.1, 3.0, 30)
    d = max(float(np.abs(symbol(f, th, 1.0) - np.exp(-1j * th)).max()) for f in ("donor", "LW", "KA", "Fromm"))
    ok["T3"] = d <= 1e-12
    print("(T3) C = 1 で厳密な並進との差 %.1e  %s" % (d, "当たり" if ok["T3"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in ok.items()))


def main():
    hit = {}
    print("形ごとの次数 q と E(C)（C = 0.02・0.04・0.25・0.5）、E′(0) の見積もり（(E(0.04) − E(0.02))/0.02）")
    info = {}
    for form, q in (("donor", 1), ("Fromm", 2), ("LW", 2), ("KA", 3), ("MOLu3", 3), ("MOL4", 4)):
        Es = [E_of(form, C, q) for C in (0.02, 0.04, 0.25, 0.5)]
        dE = (Es[1] - Es[0]) / 0.02
        info[form] = (q, Es, dE, [order(form, C) for C in (0.04, 0.25, 0.5)])
        print("  %-6s q = %d（測った次数 %s）：E = %s ｜ E′(0) ≈ %.4f%+.4fi ｜ |E′(0)/E(0)| = %.3f"
              % (form, q, "・".join("%.2f" % o for o in info[form][3]), "  ".join("%.5f%+.5fi" % (e.real, e.imag) for e in Es), dE.real, dE.imag, abs(dE) / abs(Es[0])))
    rel = lambda f: abs(info[f][2]) / abs(info[f][1][0])       # noqa: E731
    hit["P1"] = all(abs(o - info[f][0]) <= 0.1 for f in info for o in info[f][3])
    hit["P2"] = rel("donor") > 0.5 and rel("Fromm") > 0.5 and rel("KA") > 0.2
    hit["P3"] = rel("LW") < 0.05
    hit["P4"] = rel("MOL4") < 0.05 and rel("MOLu3") < 0.05
    # h^q F(C) の形：同じ C で、θ を半分にした時の、時刻 T の誤差の比 = 2^q（θ ∝ h）
    k, aT = 2.0 * np.pi, 0.4
    ratios = {}
    for form, q in (("donor", 1), ("Fromm", 2), ("KA", 3)):
        errs = []
        for n in (64, 128, 256):
            th = k / n
            errs.append(abs(np.exp(aT * n * eps(form, th, 0.25)) - 1.0))
        ratios[form] = (np.log2(errs[0] / errs[1]), np.log2(errs[1] / errs[2]))
        # 固定の格子（N = 128）で Δt を半分に：誤差の差の比（Δt の 1 次なら 2）
        th = k / 128
        e = [np.exp(aT * 128 * eps(form, th, C)) - 1.0 for C in (0.1, 0.05, 0.025, 0.0125)]
        dd = [abs(e[i] - e[i + 1]) for i in range(3)]
        ratios[form] += (dd[0] / dd[1], dd[1] / dd[2])
        # 同じ Δt（C·h 一定）での、格子の向きの比：N = 128・C = 0.025 → 0.0125 の差と、N = 256・C = 0.05 → 0.025 の差
        th2 = k / 256
        e2 = [np.exp(aT * 256 * eps(form, th2, C)) - 1.0 for C in (0.05, 0.025)]
        ratios[form] += (abs(e[2] - e[3]) / abs(e2[0] - e2[1]),)
        print("  %-6s 同じ C = 0.25 の格子の次数 %.2f・%.2f ｜ N = 128 で Δt を半分にした差の比（C = 0.1 → 0.0125）%.2f・%.2f ｜ 同じ Δt での N = 128 ÷ 256 の差の比 %.2f（見込み 2^{q−1} = %d）"
              % ((form,) + ratios[form] + (2 ** (q - 1),)))
    hit["P5"] = all(abs(ratios[f][0] - q) <= 0.15 and abs(ratios[f][1] - q) <= 0.15 for f, q in (("donor", 1), ("Fromm", 2), ("KA", 3)))
    hit["P6"] = all(1.7 <= ratios[f][3] <= 2.3 for f in ("donor", "Fromm", "KA")) and all(abs(ratios[f][4] / 2 ** (q - 1) - 1.0) <= 0.25 for f, q in (("donor", 1), ("Fromm", 2), ("KA", 3)))
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in hit.items()))


def record():
    print("記録：donor2（提供側の値を半ステップ進めた形）の E(C)、q = 1：" + "  ".join("C = %g：%.5f" % (C, E_of("donor2", C, 1).real) for C in (0.05, 0.1, 0.25, 0.5, 0.8))
          + "   donor：" + "  ".join("%.5f" % E_of("donor", C, 1).real for C in (0.05, 0.1, 0.25, 0.5, 0.8)))


if __name__ == "__main__":
    if "--record" in sys.argv:
        record()
    else:
        tools() if "--tools" in sys.argv else main()
