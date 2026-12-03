"""#482 順 72：いまの 1 ステップ全体（P1c：予測・土台・輸送・補正）が、物理の成長率・減衰率をどれだけ変えるか（単相・線形の試験の式）。門つき（`_template.entry3`）。
**既にある方式の解析。新しい方式の候補は出さない。** 閉じた式の値を出すだけ（模型は流さない）。**未監修。**

試験の式：u′ = (−iω + λ) u。−iω = 輸送（一様な速さ a、波数 k：ω = a k）の固有値、λ = 連成の段（粘性・圧力・力）の固有値（実：成長 σ − 減衰 ν k²。虚：段が受け持つ波）。
P1c の 1 ステップを、この式に落とす（`prototypes/mac_v3/s1v3.py` の `step`・`p1b.py` の `transport_step` の形。単相で質量が動かず、発散 0 のフーリエの成分では、圧力の差の項は 0）：
  土台：ũ = u/(1 − z/2)（後退オイラーの半ステップ。z = λτ）。輸送：T ũ = g_T ũ。u⋆ = T ũ + (u − ũ)。a = (u⋆ − u)/τ = (g_T − 1) ũ/τ。
  補正：2 段の形（安定関数 R）を U′ = a + λU に：uⁿ⁺¹ = R(z) u + τ a (R(z) − 1)/z。
  **増幅の関数：G(z, g_T) = R(z) + (g_T − 1) (R(z) − 1)/(z (1 − z/2))**。R(z) = (1 + (1 − 2γ)z)/(1 − γz)²、γ = 1 − 1/√2。
  輸送の倍率 g_T：理想は e^{−iy}（y = ωτ = Cθ、θ = kh、C = クーラン数）。試作の内部の形（`prototypes/mac_v3/ka.py` の頭の注の式）：
    運ぶ値の記号 ĉ = 1 + (1 − C)/6 [(2 − C)(e^{iθ} − 1) + (1 + C)(1 − e^{−iθ})]、g_T = 1 − C ĉ (1 − e^{−iθ})。
読む量：数値の成長率 σ_数 = log|G|/τ。欠け = σ_物理 − σ_数（正：数値が成長を減らす・減衰を増やす）。

2 段の実行
  1 段目 `--tools`
    (T1) 閉じた式 G が、段を順に計算した値と合う（1e-12。乱数の z・g_T）。
    (T2) 答えの分かっている行：z = 0（輸送だけ）で G = g_T。g_T = 1（連成の段だけ）で G = R(z)。試作の内部の形の g_T は、C = 1 で e^{−iθ}（1e-12）。
    (S1 感度) 次数の読み：補正を後退オイラーに替えると、1 ステップの誤差 |G − e^{z − iy}| の、刻みを半分にした時の比が 5 以下（2 段の形では 7 以上）。
  1 段目の実行の記録：（実行の後に書く）
  2 段目（引数なし）の見込み：下の PRED。表は記録（閉じた式の値）。記録は実行の後に書く。
"""

from __future__ import annotations

import cmath
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _template import entry3  # noqa: E402

GAM = 1.0 - 1.0 / math.sqrt(2.0)
C3 = 3.0 * GAM**2 - 2.0 * GAM**3 - 1.0 / 6.0

PRED = {
    "X2 1 ステップ全体は 2 次": {
        "線": "理想の輸送（g_T = e^{−iy}）、σ/ω = 0.1（z = 0.1 y）：1 ステップの誤差 |G − e^{z − iy}| の、y = 0.2 → 0.1 → 0.05 の比が、2 つとも [7, 9]（局所で τ³）",
        "見積もり": "G = 1 + (z − iy) + (z − iy)²/2 + O(3)（手の展開：(g_T − 1)(1 + z/2 + …)(1 + z/2 + …) の 2 次までが e^{z − iy} と一致）。3 次の項が残るので、半分で 1/8",
        "感度": "S1 感度",
        "時刻": "該当しない：1 ステップの倍率の式の値",
    },
    "X3 輸送が無い時（Rayleigh–Taylor の型）の成長率の欠け": {
        "線": "g_T = 1、z = στ（実）：(σ − σ_数)/(−c₃ σ³ τ²)、c₃ = 3γ² − 2γ³ − 1/6 = 0.0404 が、στ = 0.2・0.1・0.05 で [0.7, 1.3]（＝数値の成長は、物理より c₃(στ)² の割合だけ大きい）",
        "見積もり": "g_T = 1 で G = R(z)。log R(z) = z + c₃ z³ + c₄ z⁴ + …：σ_数 = σ + c₃ σ³ τ² + …。次の項の補正は z の程度（στ = 0.2 で 2〜3 割以内）",
        "感度": "S1 感度",
        "時刻": "該当しない",
    },
}


def R(z):
    return (1.0 + (1.0 - 2.0 * GAM) * z) / (1.0 - GAM * z) ** 2


def Rbe(z):
    return 1.0 / (1.0 - z)


def G(z, gT, Rf=R):
    if abs(z) < 1e-9:
        return gT * 1.0 + 0.0 * z if abs(z) == 0 else Rf(z) + (gT - 1.0) * (1.0 + z / 2.0) / (1.0 - z / 2.0)
    return Rf(z) + (gT - 1.0) * (Rf(z) - 1.0) / (z * (1.0 - z / 2.0))


def G_stages(z, gT):
    """段を順に（τ = 1、λ = z）。"""
    u = 1.0 + 0.0j
    ub = u / (1.0 - 0.5 * z)
    us = gT * ub + (u - ub)
    a = us - u
    U1 = (u + GAM * a) / (1.0 - GAM * z)
    k1 = (U1 - u) / GAM
    return (u + (1.0 - GAM) * k1 + GAM * a) / (1.0 - GAM * z)


def gT_ka(theta, C):
    e = cmath.exp(1j * theta)
    chat = 1.0 + (1.0 - C) / 6.0 * ((2.0 - C) * (e - 1.0) + (1.0 + C) * (1.0 - 1.0 / e))
    return 1.0 - C * chat * (1.0 - 1.0 / e)


def tools():
    ok = {}
    rng = np.random.default_rng(2)
    w1 = 0.0
    for _ in range(20):
        z = complex(rng.normal(), rng.normal()) * 0.7
        gT = cmath.exp(complex(0.2 * rng.normal(), rng.normal()))
        w1 = max(w1, abs(G(z, gT) - G_stages(z, gT)))
    ok["T1"] = w1 <= 1e-12
    print("(T1) 閉じた式と、段を順に計算した値の差の最大 %.1e  %s" % (w1, "当たり" if ok["T1"] else "外れ"))
    gT = cmath.exp(-0.3j)
    w2 = max(abs(G_stages(0.0, gT) - gT), abs(G(0.37 + 0.2j, 1.0) - R(0.37 + 0.2j)), max(abs(gT_ka(th, 1.0) - cmath.exp(-1j * th)) for th in (0.3, 1.1, 2.9)))
    ok["T2"] = w2 <= 1e-12
    print("(T2) z = 0 で G = g_T、g_T = 1 で G = R、C = 1 で輸送が厳密：差の最大 %.1e  %s" % (w2, "当たり" if ok["T2"] else "外れ"))
    def err(y, Rf):
        z = 0.1 * y
        return abs(G(z, cmath.exp(-1j * y), Rf) - cmath.exp(z - 1j * y))
    rs, rb = err(0.2, R) / err(0.1, R), err(0.2, Rbe) / err(0.1, Rbe)
    ok["S1 感度"] = rb <= 5.0 and rs >= 7.0
    print("(S1 感度) 1 ステップの誤差の比（y = 0.2 → 0.1）：補正を後退オイラーに替えた時 %.2f、2 段の形 %.2f  %s" % (rb, rs, "当たり" if ok["S1 感度"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


def main():
    e = [abs(G(0.1 * y, cmath.exp(-1j * y)) - cmath.exp(0.1 * y - 1j * y)) for y in (0.2, 0.1, 0.05)]
    x2 = [e[0] / e[1], e[1] / e[2]]
    print("(X2) 1 ステップの誤差の比：%.2f・%.2f  %s" % (x2[0], x2[1], "当たり" if all(7.0 <= x <= 9.0 for x in x2) else "外れ"))
    x3 = []
    for z in (0.2, 0.1, 0.05):
        x3.append((z - math.log(abs(G(z, 1.0)))) / (-C3 * z**3))
    print("(X3) 輸送が無い時：(σ − σ_数)/(−c₃σ³τ²) = %s（c₃ = %.4f）  %s" % ("・".join("%.3f" % x for x in x3), C3, "当たり" if all(0.7 <= x <= 1.3 for x in x3) else "外れ"))
    # 表 A：流れに運ばれて育つモード（輸送 ω、連成の段の成長率 σ。理想の輸送）。欠け ÷ σ
    print("(表 A) 理想の輸送・連成の段が成長 σ を持つ時の、成長率の欠け ÷ σ（正：数値が成長を減らす）")
    for ratio in (0.03, 0.1, 0.3, 1.0):
        row = []
        for y in (0.1, 0.25, 0.5, 1.0):
            z = ratio * y
            row.append((z - math.log(abs(G(z, cmath.exp(-1j * y))))) / z)
        print("    σ/ω = %.2f：ωτ = 0.1・0.25・0.5・1.0 で %s" % (ratio, "・".join("%+.4f" % x for x in row)))
    # 表 B：試作の内部の輸送の形を入れた時（輸送の散逸が加わる）。1 波長あたりの点の数 n、クーラン数 C、σ/ω
    print("(表 B) 試作の内部の輸送の形を入れた時の、成長率の欠け ÷ σ（n = 1 波長あたりの点の数）")
    for ratio in (0.03, 0.1, 0.3):
        for C in (0.1, 0.25, 0.5):
            row = []
            for n in (8, 16, 32, 64):
                th = 2 * math.pi / n
                y = C * th
                z = ratio * y
                row.append((z - math.log(abs(G(z, gT_ka(th, C))))) / z)
            print("    σ/ω = %.2f・C = %.2f：n = 8・16・32・64 で %s" % (ratio, C, "・".join("%+.4f" % x for x in row)))
    # 表 C：連成の段が受け持つ波（λ = iω_c：毛管波・重力波の型。輸送なし）の、1 周期あたりの振幅の変化
    print("(表 C) 連成の段が受け持つ波（λ = iω_c、輸送なし）：1 周期あたりの振幅の変化（|G|^{2π/(ω_c τ)} − 1）と、位相の速さの誤差（数値 ÷ 物理 − 1）")
    for y in (0.1, 0.25, 0.5, 1.0):
        g = G(1j * y, 1.0)
        print("    ω_c τ = %.2f：振幅 %+.5f、位相 %+.5f" % (y, abs(g) ** (2 * math.pi / y) - 1.0, cmath.phase(g) / y - 1.0))
    # 表 D：高い波数の減衰（粘性の段 z = −ν k² τ = −(C/Re_セル) θ²、輸送は試作の内部の形）。1 ステップの |G|
    print("(表 D) 1 ステップの |G|（θ = kh。粘性 z = −(C/Re) θ²、Re = a h/ν。輸送は試作の内部の形）と、物理の値 exp(z)")
    for Re in (float("inf"), 10.0, 1.2):
        for C in (0.1, 0.25, 0.5):
            row = []
            for th in (math.pi / 8, math.pi / 4, math.pi / 2, 3 * math.pi / 4, math.pi):
                z = 0.0 if math.isinf(Re) else -(C / Re) * th * th
                row.append("%.4f（%.4f）" % (abs(G_stages(z, gT_ka(th, C))), math.exp(z)))
            print("    Re = %s・C = %.2f：θ = π/8・π/4・π/2・3π/4・π で %s" % ("∞" if math.isinf(Re) else "%g" % Re, C, "、".join(row)))


if __name__ == "__main__":
    entry3(tools, main, PRED, __file__)
