"""#482 順 71：結合した 1 ステップ（界面の移動 ↔ 表面張力・重力の帰還、粘性）の、成長率と過渡の増幅 ―― 静止した平らな界面のまわりの 1 つのモード（測るだけ）。
門つき（`_template.entry3`）。**既にある方式の解析で、新しい候補は出さない。D の小さい模型で、試作ではない。未監修。**

模型（本文は #518 の 34 節）：界面の変位 η と、界面の法線の向きの速度 w（1 つの波数の成分）。連続：η′ = w、w′ = −Ω² η − d w。
  Ω² > 0：毛管波・重力波（安定な成層）。Ω² = −σ² < 0：Rayleigh–Taylor の向き（重い相が上）。d：粘性の減衰の率。
  **Ω は、空間の離散の振動数として、与える量**（その値と、連続の振動数との比は、順 41：#523 の 2 節〔未監修〕の問い。この台本は、時間の進め方だけを見る）。
  静止した基の状態のまわりの線形化では、質量の変化は 2 次の量で、1 ステップの写像は時刻に依らない（順 38 の「質量が増えるセルの増幅」は、基の流れが界面を動かす時の物で、この模型には入らない）。
1 ステップ（`prototypes/mac_v3/s1v3.py` の `step` の 37〜54 行の形。力の入り方は同 16〜18 行の注：予測は古い界面、補正の 2 段は「古い・新しい界面のポテンシャルの平均」）：
  予測（半ステップ、力は古い界面）：w_h = (w − (τ/2) Ω² η)/(1 + dτ/2)。界面の移動（予測の速度で）：η₁ = η + τ w_h。
  補正（2 段の形、係数は新しい配置。力は F̄ = −Ω² (η + η₁)/2 を 2 段とも）：w₁ = R(z) w + τ F̄ (R(z) − 1)/z、z = −dτ。
  非粘性（d = 0）：(Ωη, w) の座標で、行列は [[1 − y²/2, y], [−y(1 − y²/4), 1 − y²/2]]、y = Ωτ：**行列式 1、跡 2 − y²**（Störmer–Verlet の型）。
読む量：固有値（1 周期あたりの振幅の変化・位相の速さの誤差・成長率の欠け）、エネルギーのノルム（½w² + ½|Ω²|η²）での冪のノルムの最大、数値域の半径。

2 段の実行
  1 段目 `--tools`
    (T1) 非粘性の行列が、行列式 1・跡 2 − y²（1e-13）。段を順に計算した値と、行列が合う（1e-13。粘性つきも）。
    (T2) 答えの分かっている行：Ω = 0（界面の力が無い）で、w の倍率が R(−dτ)。τ → 0 で、固有値が連続の式の値に 2 次で近づく（刻みを半分にして、差が [6, 10] 分の 1）。
    (S1 感度) 偽の成長の読み：補正の力を「古い界面だけ」に替える（F̄ = −Ω²η）と、安定な波（y = 0.5、d = 0）で、固有値の絶対値が 1 + 1e-3 以上になる（元の形では 1 ± 1e-12）。
  1 段目の実行の記録：（実行の後に書く）
  2 段目（引数なし）：見込みは下の 2 本（手の導出の値）。表は測るだけ。記録は実行の後に書く。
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

PRED = {
    "Y1 非粘性の波は、振幅が変わらない（位相だけずれる）": {
        "線": "d = 0、y = Ωτ = 0.1・0.25・0.5・1.0：固有値の絶対値が 1 ± 1e-12。位相の速さの誤差（数値 ÷ 物理 − 1）÷ (y²/24) が、y ≤ 0.5 で [0.9, 1.1]",
        "見積もり": "行列式 1・跡 2 − y² なので、y < 2 で固有値は単位円の上：cos θ = 1 − y²/2、θ = 2 arcsin(y/2) = y(1 + y²/24 + …)（手の導出）",
        "感度": "S1 感度",
        "時刻": "該当しない：時刻に依らない 1 ステップの行列の固有値",
    },
    "Y2 非粘性の Rayleigh–Taylor の向き：成長率の欠け": {
        "線": "d = 0、Ω² = −σ²、s = στ = 0.1・0.25・0.5：(σ − σ_数)/σ ÷ (s²/24) が [0.9, 1.1]（数値の成長率は、物理より s²/24 の割合だけ小さい）",
        "見積もり": "跡 2 + s²：大きい方の固有値は 1 + s²/2 + s√(1 + s²/4)、その対数は 2 asinh(s/2) = s(1 − s²/24 + …)（手の導出）",
        "感度": "S1 感度",
        "時刻": "該当しない",
    },
}


def R(z):
    return (1.0 + (1.0 - 2.0 * GAM) * z) / (1.0 - GAM * z) ** 2


def phi(z):
    return 1.0 if abs(z) < 1e-12 else (R(z) - 1.0) / z


def step_stages(eta, w, Om2, d, tau, old_only=False):
    """段を順に（s1v3.py の step の形）。Om2 = Ω²（負なら Rayleigh–Taylor の向き）。"""
    wh = (w - 0.5 * tau * Om2 * eta) / (1.0 + 0.5 * d * tau)
    eta1 = eta + tau * wh
    Fb = -Om2 * (eta if old_only else 0.5 * (eta + eta1))
    gd, lam = GAM * tau, d
    U1 = (w + gd * Fb) / (1.0 + gd * lam)
    k1 = (U1 - w) / gd
    w1 = (w + (1.0 - GAM) * tau * k1 + gd * Fb) / (1.0 + gd * lam)
    return eta1, w1


def matrix(y2, dt, old_only=False):
    """(√|Ω²| η, w) の座標での 1 ステップの行列。y2 = Ω²τ²（符号つき）、dt = dτ。τ = 1 に取る。"""
    Om2, d, sc = y2, dt, math.sqrt(abs(y2)) if y2 != 0 else 1.0
    cols = []
    for e in ((1.0 / sc, 0.0), (0.0, 1.0)):
        a, b = step_stages(e[0], e[1], Om2, d, 1.0, old_only)
        cols.append((sc * a, b))
    return np.array(cols).T


def exact_eigs(y2, dt):
    disc = cmath.sqrt(dt * dt / 4.0 - y2)
    return (-dt / 2.0 + disc, -dt / 2.0 - disc)


def num_range(Mx, n=720):
    r = 0.0
    for j in range(n):
        H = cmath.exp(1j * 2 * math.pi * j / n) * Mx
        r = max(r, float(np.linalg.eigvalsh(0.5 * (H + H.conj().T)).max()))
    return r


def tools():
    ok = {}
    w1 = 0.0
    for y in (0.1, 0.5, 1.3):
        Mx = matrix(y * y, 0.0)
        w1 = max(w1, abs(np.linalg.det(Mx) - 1.0), abs(np.trace(Mx) - (2.0 - y * y)),
                 float(np.abs(Mx - np.array([[1 - y * y / 2, y], [-y * (1 - y * y / 4), 1 - y * y / 2]])).max()))
    # 粘性つき：閉じた式（w₁ = R w + F̄ φ）と、段の順の計算
    for y2, dt in ((0.3, 0.4), (-0.2, 1.5)):
        eta, w = 0.7, -0.4
        wh = (w - 0.5 * y2 * eta) / (1 + 0.5 * dt)
        e1 = eta + wh
        wc = R(-dt) * w + (-y2 * 0.5 * (eta + e1)) * phi(-dt)
        a, b = step_stages(eta, w, y2, dt, 1.0)
        w1 = max(w1, abs(a - e1), abs(b - wc))
    ok["T1"] = w1 <= 1e-13
    print("(T1) 非粘性の行列（行列式・跡・成分）と、粘性つきの閉じた式：差の最大 %.1e  %s" % (w1, "当たり" if ok["T1"] else "外れ"))
    r0 = abs(matrix(0.0, 0.8)[1, 1] - R(-0.8))
    def gap(tau):                                                      # Ω = 1、d = 0.3 の、1 単位の時間あたりの固有値の指数の誤差
        lam = np.linalg.eigvals(matrix(tau * tau, 0.3 * tau))
        ex = exact_eigs(1.0, 0.3)
        num = sorted([cmath.log(x) / tau for x in lam], key=lambda c: c.imag)
        exs = sorted(ex, key=lambda c: c.imag)
        return max(abs(a - b) for a, b in zip(num, exs))
    g = gap(0.2) / gap(0.1)
    ok["T2"] = r0 <= 1e-14 and 3.5 <= g <= 4.5
    print("(T2) Ω = 0 で w の倍率と R(−dτ) の差 %.1e、固有値の指数の誤差の、刻みを半分にした時の比 %.2f（2 次なら 4）  %s" % (r0, g, "当たり" if ok["T2"] else "外れ"))
    a0 = max(abs(x) for x in np.linalg.eigvals(matrix(0.25, 0.0)))
    a1 = max(abs(x) for x in np.linalg.eigvals(matrix(0.25, 0.0, old_only=True)))
    ok["S1 感度"] = abs(a0 - 1.0) <= 1e-12 and a1 >= 1.0 + 1e-3
    print("(S1 感度) y = 0.5・d = 0：固有値の絶対値の最大。元の形 %.12f、力を古い界面だけにした形 %.6f  %s" % (a0, a1, "当たり" if ok["S1 感度"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


def main():
    # Y1
    y1a, y1b = [], []
    for y in (0.1, 0.25, 0.5, 1.0):
        lam = np.linalg.eigvals(matrix(y * y, 0.0))
        y1a.append(max(abs(abs(x) - 1.0) for x in lam))
        th = max(abs(cmath.phase(x)) for x in lam)
        y1b.append((th / y - 1.0) / (y * y / 24.0))
    ok1 = max(y1a) <= 1e-12 and all(0.9 <= x <= 1.1 for x in y1b[:3])
    print("(Y1) 非粘性の波：|固有値| − 1 の最大 %.1e、位相の誤差 ÷ (y²/24)（y = 0.1・0.25・0.5・1.0）%s  %s" % (max(y1a), "・".join("%.3f" % x for x in y1b), "当たり" if ok1 else "外れ"))
    # Y2
    y2 = []
    for s in (0.1, 0.25, 0.5):
        lam = max(abs(x) for x in np.linalg.eigvals(matrix(-s * s, 0.0)))
        y2.append((1.0 - math.log(lam) / s) / (s * s / 24.0))
    print("(Y2) 非粘性の Rayleigh–Taylor の向き：成長率の欠け ÷ (s²/24)（s = 0.1・0.25・0.5）%s  %s" % ("・".join("%.3f" % x for x in y2), "当たり" if all(0.9 <= x <= 1.1 for x in y2) else "外れ"))
    # 表 1：安定な波（粘性つき）。1 周期あたりの振幅の変化（数値 − 物理）、位相の誤差、冪のノルムの最大、数値域の半径
    print("(表 1) 安定な波：y = Ωτ、d/Ω。1 周期あたりの振幅の比（数値 ÷ 物理）− 1 ｜ 位相の速さの誤差 ｜ エネルギーのノルムでの冪のノルムの最大（n ≤ 4000）｜ 数値域の半径")
    for dr in (0.0, 0.05, 0.3):
        for y in (0.1, 0.25, 0.5, 1.0, 1.5, 1.9):
            Mx = matrix(y * y, dr * y)
            lam = np.linalg.eigvals(Mx)
            ex = exact_eigs(1.0, dr)                                    # Ω = 1 の単位（τ = y）
            per = 2 * math.pi / abs(ex[0].imag) if abs(ex[0].imag) > 0 else float("nan")
            amp_num = max(abs(x) for x in lam) ** (per / y)
            amp_ex = math.exp(ex[0].real * per)
            th = max(abs(cmath.phase(x)) for x in lam) / y
            P, mx = np.eye(2), 1.0
            for _ in range(4000):
                P = Mx @ P
                mx = max(mx, float(np.linalg.norm(P, 2)))
            print("    d/Ω = %.2f・y = %.2f：振幅 %+.5f ｜ 位相 %+.5f ｜ 冪の最大 %.4f ｜ 数値域 %.4f" % (dr, y, amp_num / amp_ex - 1.0, th / abs(ex[0].imag) - 1.0, mx, num_range(Mx)))
    # 表 2：Rayleigh–Taylor の向き（粘性つき）。成長率の欠け ÷ 物理の成長率、1 ステップのノルム ÷ 物理の 1 ステップのノルム
    print("(表 2) Rayleigh–Taylor の向き：s = στ、d/σ。(物理の成長率 − 数値の成長率) ÷ 物理の成長率 ｜ 減衰する側の固有値の絶対値 ｜ n = 50 の冪のノルム ÷ 物理の値")
    for dr in (0.0, 0.3, 1.0):
        for s in (0.1, 0.25, 0.5, 1.0):
            Mx = matrix(-s * s, dr * s)
            lam = sorted(np.linalg.eigvals(Mx), key=abs)
            ex = max(x.real for x in exact_eigs(-1.0, dr))              # σ = 1 の単位
            num = math.log(abs(lam[-1])) / s
            A = np.array([[0.0, 1.0], [1.0, -dr]])                      # (ση, w) の座標の連続の式（σ = 1）
            evals, V = np.linalg.eig(A)
            Pex = (V @ np.diag(np.exp(evals * s * 50)) @ np.linalg.inv(V)).real
            Pn = np.linalg.matrix_power(Mx, 50)
            print("    d/σ = %.1f・s = %.2f：成長率の欠け %+.5f ｜ もう 1 つの固有値 %.4f ｜ 冪のノルムの比 %.4f" % (dr, s, (ex - num) / ex, abs(lam[0]), float(np.linalg.norm(Pn, 2) / np.linalg.norm(Pex, 2))))
    # 表 3：安定の限り（非粘性の波）
    for y in (1.9, 1.99, 2.0, 2.01, 2.1):
        print("    （記録）非粘性の波・y = %.2f：固有値の絶対値の最大 %.4f" % (y, max(abs(x) for x in np.linalg.eigvals(matrix(y * y, 0.0)))))


if __name__ == "__main__":
    entry3(tools, main, PRED, __file__)
