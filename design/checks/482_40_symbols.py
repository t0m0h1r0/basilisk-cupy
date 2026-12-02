"""#482 順 40（数値の分散・散逸の波数の特性。完全離散）の自己点検。記号（Fourier の 1 モードへの作用）の計算だけ。ソルバーは動かさない。
作用素の出どころ（コードから）
  G1 の周期の形（`prototypes/g1/periodic.py`）：面の値 u = T q、T = A⁻¹、A = I + δ²/24（記号 1 − (1 − cos θ)/12）。発散 D0（スタガードの 2 点の差）、勾配 G = T G0。
     → スタガードの 1 階微分の記号（4 次）：k̃h = 2 sin(θ/2) / (1 − (1 − cos θ)/12)。圧力の式 D G：−(k̃)²。
     粘性 L = (δ²/h²)/(1 + δ²/12)（記号 −(2 − 2cos θ)/(1 − (1 − cos θ)/6)/h²）。
  G1 の y の向き（`prototypes/g1/compact_y.py`）：A の内部の行 (−17, 308, 5178, 308, −17)/5760、D = (2 点の差) T / h。
     → スタガードの 1 階微分の記号（6 次）：k̃h = 2 sin(θ/2) / [(5178 + 616 cos θ − 34 cos 2θ)/5760]。壁の閉じ方つきの行列は `compact_y.build(n)`。
  K-A（`prototypes/mac_v3/ka.py`）：運ぶ値 c = q_G + (1 − C)/6 [(2 − C)(q_D − q_G) + (1 + C)(q_G − q_U)]。1 ステップ q′_i = q_i − C (c_{i+½} − c_{i−½})。
  提供側の値：c = q_G。
  代表（G1 の作用素そのものではない。内部の輸送の候補〔順 9：未監修〕の代わりに、同じ点の中心のコンパクトな 1 階微分 2 つ）：
     4 次（Padé）k̃h = 3 sin θ/(2 + cos θ)、6 次（CCD）k̃h = 9 sin θ (4 + cos θ)/(24 + 20 cos θ + cos 2θ)。線の方法で、時間は RK4・SDIRK2。
  時間：RK4、SDIRK2（試作の形）、SDIRK2 の b = (½, ½) の形（順 35 の候補）、中点。安定関数 R(z)。

2 段の実行（道具の行を、見込みの固定より前に流す）
  1 段目 `--tools`
    (T1) 記号の次数（小さい θ での相対の誤差の傾き、±0.15）：スタガード 4 次 4、スタガード 6 次 6、同じ点 4 次 4、同じ点 6 次 6、粘性 4、2 次のスタガード 2。
    (T2) K-A：記号と、格子の上で式をそのまま 1 ステップ作用させた結果が一致（1e-12）。C = 1 で厳密な移動（g = e^{−iθ}）。|g − e^{−iCθ}| の θ への傾きが 4（1 ステップの誤差が 3 次の方式）。
         ナイキストでの |g|（C = 0.4）が、閉じた式 g(π) = 1 − 2C [1 − (1 − C)(1 − 2C)/3] = 0.232 に一致。
    (T3) 安定関数：RK4 は e^z と z⁵ の位で合う（傾き 5）。SDIRK2 の 2 つの形は傾き 3 で、R(−∞) = 0。中点は傾き 3、R(−∞) = −1。RK4 の虚軸の安定の限界 2√2（±1e-3）。
    (T4) 壁つきの行列（`compact_y.build(64)`）：H_c L_u が対称（1e-10）。L_u の真ん中の行の記号が、内部の記号 −(k̃h)²/h² に合う（1e-6）。

  1 段目の実行の記録（見込みの固定より前。`--tools`、1 秒未満）
    1 回目：(T2) が外れ。K-A のナイキストでの |g|（C = 0.4）は 0.2320 で、D が「既知の値」に置いた 0.296 と合わない。台本の記号は、式を格子の上でそのまま作用させた結果と一致していた（9.8e-16）。
      原因：0.296 は、順 13 の模型（G6 の模型の内部の形 "N4c"）の値で、試作の K-A の値ではなかった（D の取り違え）。K-A は閉じた式で g(π) = 1 − 2C [1 − (1 − C)(1 − 2C)/3] = 0.232。
      道具の行の「既知の値」を、この閉じた式に直して流し直した。**#518 の 7・9 節で、順 13 の模型の値（0.296、κ = 0.00245）を K-A の値として書いた所は、誤りなので直す。**
    2 回目：
    (T1) 記号の次数：スタガード 4 次 4.00、スタガード 6 次 6.00、同じ点 4 次 4.01、同じ点 6 次 6.02、2 次 2.00、粘性 4.00  当たり
    (T2) K-A：記号と直接の作用の差 9.8e-16、C = 1 での厳密な移動との差 5.6e-17、1 ステップの誤差の傾き 4.00、ナイキストでの |g|（C = 0.4）0.2320  当たり
    (T3) 安定関数：傾き RK4 4.98、SDIRK2 2.87、b = (½, ½) 2.87、中点 2.86。|R(−∞)| = 4.8e-12・4.8e-12・1.000。RK4 の虚軸の限界 2.8284  当たり
    (T4) 壁つきの行列（n = 64）：H_c L_u の対称からのずれ（相対）9.1e-17、真ん中の行の記号と内部の記号の差（相対）2.1e-15  当たり
    道具の行：(T1) 当たり  (T2) 当たり  (T3) 当たり  (T4) 当たり

  2 段目（引数なし）の見込み（道具の記録のコミット fed6125 より後、実行より前に固定。線は動かさない）
    (P1) 位相の誤差が 1 %・0.1 % になる、1 波長あたりの点の数：スタガード 4 次 [4.2, 5.0]・[7.5, 9.0]、スタガード 6 次 [3.3, 4.0]・[5.0, 6.0]、スタガード 2 次 [12, 13.5]・[39, 42]。
         根拠：誤差の主項（4 次：−0.00295 θ⁴、6 次：−3.8e-4 θ⁶、2 次：−θ²/24）。
    (P2) K-A の 1 ステップの倍率は、C ≤ 1 で全ての波数について 1 以下、C = 1.05 で 1 を超える。
    (P3) 壁の閉じ方つきの −L_u h² の最大の固有値は、内部の記号の最大（6.47）の 0.9〜2.0 倍で、n = 64 と 128 で 5 % 以内に同じ。確からしさは中の下。
    (P5) 2 次元、x が 4 次・y が 6 次、点の数 6：圧力の式の記号の比の、x の向きと y の向きの差が [0.004, 0.009]。
    ほかの表（1 ステップの倍率、刻みの限界）は記録。

  2 段目の実行の記録（cfba5db の後。1 秒未満）
    (A) 1 階微分の記号の相対の誤差 k̃/k − 1（1 波長あたりの点の数 3・4・5・6・8・12・16）
      スタガード 2 次：位相 -1.7e-01・-1.0e-01・-6.5e-02・-4.5e-02・-2.6e-02・-1.1e-02・-6.4e-03 ｜ 群速度 -5.0e-01・-2.9e-01・-1.9e-01・-1.3e-01・-7.6e-02・-3.4e-02・-1.9e-02
      スタガード 4 次（G1 の x）：位相 -5.5e-02・-1.8e-02・-7.4e-03・-3.6e-03・-1.1e-03・-2.2e-04・-7.0e-05 ｜ 群速度 -2.7e-01・-8.8e-02・-3.7e-02・-1.8e-02・-5.6e-03・-1.1e-03・-3.5e-04
      スタガード 6 次（G1 の y）：位相 -2.5e-02・-5.0e-03・-1.4e-03・-4.7e-04・-8.6e-05・-7.7e-06・-1.4e-06 ｜ 群速度 -1.6e-01・-3.4e-02・-9.4e-03・-3.3e-03・-6.0e-04・-5.4e-05・-9.6e-06
      同じ点 4 次：位相 -1.7e-01・-4.5e-02・-1.7e-02・-7.6e-03・-2.3e-03・-4.3e-04・-1.3e-04 ｜ 群速度 -1.0e+00・-2.5e-01・-9.0e-02・-4.0e-02・-1.2e-02・-2.2e-03・-6.8e-04
      同じ点 6 次：位相 -3.5e-02・-3.6e-03・-7.1e-04・-2.0e-04・-3.1e-05・-2.4e-06・-4.1e-07 ｜ 群速度 -3.3e-01・-3.0e-02・-5.6e-03・-1.6e-03・-2.3e-04・-1.7e-05・-2.9e-06
      粘性の記号の相対の誤差：4 次（G1）-8.8e-02・-2.7e-02・-1.1e-02・-5.2e-03・-1.6e-03・-3.2e-04・-1.0e-04 ｜ 2 次 -3.2e-01・-1.9e-01・-1.2e-01・-8.8e-02・-5.0e-02・-2.3e-02・-1.3e-02
      位相の誤差が 1 %%・0.1 %% になる点の数：s2 12.81・40.55 ｜ s4 4.63・8.24 ｜ s6 3.54・5.28 ｜ c4 5.63・9.77 ｜ c6 3.50・4.76
    (B) 1 ステップの増幅率（完全離散）。値は |g| と、位相の相対の誤差（arg g / (−Cθ) − 1）
      C = 0.2、点の数 4・6・8・12・16：K-A |g| 0.9341・0.9847・0.9949・0.9990・0.9997 位相 -8.8e-02・-1.9e-02・-6.2e-03・-1.3e-03・-4.0e-04 ｜ 提供側 |g| 0.8246・0.9165・0.9520・0.9783・0.9877
      C = 0.4、点の数 4・6・8・12・16：K-A |g| 0.8900・0.9755・0.9919・0.9984・0.9995 位相 -2.4e-02・-5.0e-03・-1.6e-03・-3.3e-04・-1.1e-04 ｜ 提供側 |g| 0.7211・0.8718・0.9270・0.9673・0.9816
      C = 0.8、点の数 4・6・8・12・16：K-A |g| 0.9341・0.9847・0.9949・0.9990・0.9997 位相 +2.2e-02・+4.7e-03・+1.6e-03・+3.2e-04・+1.0e-04 ｜ 提供側 |g| 0.8246・0.9165・0.9520・0.9783・0.9877
      線の方法（c4・rk4、C = 0.4）：|g| 0.999691・0.999965・0.999993・0.999999・1.000000 位相 -4.6e-02・-7.8e-03・-2.4e-03・-4.5e-04・-1.4e-04
      線の方法（c4・sdirk、C = 0.4）：|g| 0.999551・0.999893・0.999965・0.999993・0.999998 位相 -5.9e-02・-1.4e-02・-6.2e-03・-2.2e-03・-1.1e-03
      線の方法（c4・half、C = 0.4）：|g| 0.999551・0.999893・0.999965・0.999993・0.999998 位相 -5.9e-02・-1.4e-02・-6.2e-03・-2.2e-03・-1.1e-03
      線の方法（c4・mid、C = 0.4）：|g| 1.000000・1.000000・1.000000・1.000000・1.000000 位相 -7.2e-02・-2.2e-02・-1.0e-02・-4.1e-03・-2.2e-03
      線の方法（c6・rk4、C = 0.4）：|g| 0.999602・0.999963・0.999993・0.999999・1.000000 位相 -4.7e-03・-4.4e-04・-1.1e-04・-1.8e-05・-5.4e-06
      線の方法（c6・sdirk、C = 0.4）：|g| 0.999471・0.999890・0.999965・0.999993・0.999998 位相 -1.9e-02・-7.2e-03・-4.0e-03・-1.8e-03・-1.0e-03
      線の方法（c6・half、C = 0.4）：|g| 0.999471・0.999890・0.999965・0.999993・0.999998 位相 -1.9e-02・-7.2e-03・-4.0e-03・-1.8e-03・-1.0e-03
      線の方法（c6・mid、C = 0.4）：|g| 1.000000・1.000000・1.000000・1.000000・1.000000 位相 -3.4e-02・-1.4e-02・-8.1e-03・-3.6e-03・-2.0e-03
      K-A の散逸：1 − |g| ≈ κ θ^p：p = 3.997・3.998・3.997、κ（θ = 0.1 で）= 0.01438・0.02238・0.01438（C = 0.2・0.4・0.8）
      K-A の max_θ |g|：C = 0.50：1.000000・C = 0.90：1.000000・C = 1.00：1.000000・C = 1.05：1.061500
    (C) 2 次元：圧力の式の記号 (k̃_x² + k̃_y²)/|k|²（波の向き k_x:k_y = 1:0・2:1・1:1・1:2・0:1）
      点の数 4：x・y とも 4 次 0.96464・0.98148・0.99103・0.98148・0.96464 ｜ x 4 次・y 6 次 0.96464・0.98175・0.99485・0.99549・0.98998
      点の数 6：x・y とも 4 次 0.99291・0.99631・0.99822・0.99631・0.99291 ｜ x 4 次・y 6 次 0.99291・0.99636・0.99905・0.99955・0.99905
      点の数 8：x・y とも 4 次 0.99775・0.99883・0.99944・0.99883・0.99775 ｜ x 4 次・y 6 次 0.99775・0.99885・0.99971・0.99991・0.99983
    (D) 記号の最大と、陽的な時間の刻みの限界
      max k̃h：s2 2.0000・s4 2.4000・s6 2.5442・c2 1.0000・c4 1.7321・c6 2.1260 ｜ RK4 の移流の限界 C ≤ 2√2 / max：s2 1.414・s4 1.179・s6 1.112・c2 2.828・c4 1.633・c6 1.330
      粘性：max |L̃ h²| = 6.000（4 次）・4.000（2 次）。RK4 の実軸の限界 2.7853 → ν Δt / h² ≤ 0.4642（4 次、1 方向）・0.2321（4 次、2 方向）・0.3482（2 次、2 方向）
    (E) 壁の閉じ方つきの y の作用素（compact_y.build）：−L_u h² の固有値
      n = 32：最大 6.7717（内部の記号の最大 6.4728 の 1.046 倍）、最小 9.64e-03、最大の固有ベクトルの、壁から 8 セル以内の重み 0.95
      n = 64：最大 6.7714（内部の記号の最大 6.4728 の 1.046 倍）、最小 2.41e-03、最大の固有ベクトルの、壁から 8 セル以内の重み 0.96
      n = 128：最大 6.7714（内部の記号の最大 6.4728 の 1.046 倍）、最小 6.02e-04、最大の固有ベクトルの、壁から 8 セル以内の重み 0.96
    まとめ：(P1) 当たり  (P2) 当たり  (P5) 当たり  (P3) 当たり
"""

from __future__ import annotations

import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
GAMMA = 1.0 - 1.0 / math.sqrt(2.0)


def kh(kind, th):
    """1 階微分の記号 × h。"""
    th = np.asarray(th, float)
    if kind == "s4":
        return 2.0 * np.sin(0.5 * th) / (1.0 - (1.0 - np.cos(th)) / 12.0)
    if kind == "s6":
        return 2.0 * np.sin(0.5 * th) / ((5178.0 + 616.0 * np.cos(th) - 34.0 * np.cos(2.0 * th)) / 5760.0)
    if kind == "s2":
        return 2.0 * np.sin(0.5 * th)
    if kind == "c2":
        return np.sin(th)
    if kind == "c4":
        return 3.0 * np.sin(th) / (2.0 + np.cos(th))
    if kind == "c6":
        return 9.0 * np.sin(th) * (4.0 + np.cos(th)) / (24.0 + 20.0 * np.cos(th) + np.cos(2.0 * th))
    raise ValueError(kind)


def visc(kind, th):
    """2 階微分の記号 × h²（負）。"""
    th = np.asarray(th, float)
    if kind == "L4":
        return -(2.0 - 2.0 * np.cos(th)) / (1.0 - (1.0 - np.cos(th)) / 6.0)
    return -(2.0 - 2.0 * np.cos(th))


def g_ka(th, C):
    e = np.exp(1j * th)
    c = 1.0 + (1.0 - C) / 6.0 * ((2.0 - C) * (e - 1.0) + (1.0 + C) * (1.0 - 1.0 / e))
    return 1.0 - C * c * (1.0 - 1.0 / e)


def g_donor(th, C):
    return 1.0 - C * (1.0 - np.exp(-1j * th))


def R(kind, z):
    z = np.asarray(z, complex)
    if kind == "rk4":
        return 1.0 + z + z**2 / 2.0 + z**3 / 6.0 + z**4 / 24.0
    if kind == "sdirk":                                          # 硬い極限に正確な形
        G1 = 1.0 / (1.0 - GAMMA * z)
        return (1.0 + (1.0 - GAMMA) * z * G1) / (1.0 - GAMMA * z)
    if kind == "half":                                           # b = (½, ½)
        G1 = 1.0 / (1.0 - GAMMA * z)
        G2 = (1.0 + (1.0 - 2.0 * GAMMA) * z * G1) / (1.0 - GAMMA * z)
        return 1.0 + 0.5 * z * (G1 + G2)
    if kind == "mid":
        return (1.0 + 0.5 * z) / (1.0 - 0.5 * z)
    raise ValueError(kind)


def slope(f, exact, t0=0.2):
    e = [abs(f(t) / exact(t) - 1.0) for t in (t0, 0.5 * t0)]
    return math.log2(e[0] / e[1])


def tools():
    ok = {}
    o = {k: slope(lambda t, k=k: kh(k, t), lambda t: t) for k in ("s4", "s6", "c4", "c6", "s2")}
    ov = slope(lambda t: visc("L4", t), lambda t: -t * t)
    ok["T1"] = abs(o["s4"] - 4) <= 0.15 and abs(o["s6"] - 6) <= 0.15 and abs(o["c4"] - 4) <= 0.15 and abs(o["c6"] - 6) <= 0.15 and abs(o["s2"] - 2) <= 0.15 and abs(ov - 4) <= 0.15
    print("(T1) 記号の次数：スタガード 4 次 %.2f、スタガード 6 次 %.2f、同じ点 4 次 %.2f、同じ点 6 次 %.2f、2 次 %.2f、粘性 %.2f  %s" % (o["s4"], o["s6"], o["c4"], o["c6"], o["s2"], ov, "当たり" if ok["T1"] else "外れ"))
    n, C, k = 32, 0.4, 3
    x = np.arange(n)
    q = np.exp(1j * 2 * np.pi * k * x / n)
    qG, qD, qU = q, np.roll(q, -1), np.roll(q, 1)
    c = qG + (1.0 - C) / 6.0 * ((2.0 - C) * (qD - qG) + (1.0 + C) * (qG - qU))
    q2 = q - C * (c - np.roll(c, 1))
    d2 = float(np.abs(q2 / q - g_ka(2 * np.pi * k / n, C)).max())
    ex = abs(g_ka(1.3, 1.0) - np.exp(-1.3j))
    e = [abs(g_ka(t, C) - np.exp(-1j * C * t)) for t in (0.2, 0.1)]
    sl = math.log2(e[0] / e[1])
    ny = abs(g_ka(math.pi, 0.4))
    ny_closed = abs(1.0 - 2.0 * 0.4 * (1.0 - (1.0 - 0.4) * (1.0 - 2.0 * 0.4) / 3.0))      # g(π) = 1 − 2C [1 − (1 − C)(1 − 2C)/3]
    ok["T2"] = d2 <= 1e-12 and ex <= 1e-14 and abs(sl - 4.0) <= 0.15 and abs(ny - ny_closed) <= 1e-12
    print("(T2) K-A：記号と直接の作用の差 %.1e、C = 1 での厳密な移動との差 %.1e、1 ステップの誤差の傾き %.2f、ナイキストでの |g|（C = 0.4）%.4f  %s" % (d2, ex, sl, ny, "当たり" if ok["T2"] else "外れ"))
    sl_r = {}
    for kind in ("rk4", "sdirk", "half", "mid"):
        e = [abs(R(kind, -z) - math.exp(-z)) for z in (0.2, 0.1)]
        sl_r[kind] = math.log2(e[0] / e[1])
    inf = {kind: abs(complex(R(kind, -1e12))) for kind in ("sdirk", "half", "mid")}
    ys = np.linspace(2.5, 3.2, 70001)
    lim = float(ys[np.argmax(np.abs(R("rk4", 1j * ys)) > 1.0 + 1e-12)])
    ok["T3"] = abs(sl_r["rk4"] - 5) <= 0.15 and all(abs(sl_r[k_] - 3) <= 0.15 for k_ in ("sdirk", "half", "mid")) and inf["sdirk"] <= 1e-9 and inf["half"] <= 1e-9 and abs(inf["mid"] - 1.0) <= 1e-9 and abs(lim - 2.0 * math.sqrt(2.0)) <= 1e-3
    print("(T3) 安定関数：傾き RK4 %.2f、SDIRK2 %.2f、b = (½, ½) %.2f、中点 %.2f。|R(−∞)| = %.1e・%.1e・%.3f。RK4 の虚軸の限界 %.4f  %s" % (
        sl_r["rk4"], sl_r["sdirk"], sl_r["half"], sl_r["mid"], inf["sdirk"], inf["half"], inf["mid"], lim, "当たり" if ok["T3"] else "外れ"))
    from prototypes.g1 import compact_y
    nn = 64
    Bd = compact_y.build(nn)
    Lu, Hc = Bd["Lu"], Bd["Hc"]
    symm = float(np.abs(Hc[:, None] * Lu - (Hc[:, None] * Lu).T).max() / np.abs(Hc[:, None] * Lu).max())
    h = 1.0 / nn
    i0 = nn // 2
    worst = 0.0
    for th in (0.3, 1.0, 2.0, 3.0):
        row = sum(Lu[i0, j] * np.exp(1j * th * (j - i0)) for j in range(nn))
        worst = max(worst, abs(row * h * h + kh("s6", th) ** 2) / kh("s6", th) ** 2)
    ok["T4"] = symm <= 1e-10 and worst <= 1e-6
    print("(T4) 壁つきの行列（n = 64）：H_c L_u の対称からのずれ（相対）%.1e、真ん中の行の記号と内部の記号の差（相対）%.1e  %s" % (symm, worst, "当たり" if ok["T4"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in ok.items()))
    return ok


def threshold(kind, tol):
    """相対の位相の誤差 |k̃/k − 1| が tol を超え始める θ を、1 波長あたりの点の数で。"""
    th = np.linspace(1e-3, math.pi, 200001)
    err = np.abs(kh(kind, th) / th - 1.0)
    i = int(np.argmax(err > tol))
    return 2.0 * math.pi / th[i]


def main():
    hit = {}
    ppws = (3, 4, 5, 6, 8, 12, 16)
    print("(A) 1 階微分の記号の相対の誤差 k̃/k − 1（1 波長あたりの点の数 %s）" % "・".join(str(p_) for p_ in ppws))
    for kind, name in (("s2", "スタガード 2 次"), ("s4", "スタガード 4 次（G1 の x）"), ("s6", "スタガード 6 次（G1 の y）"), ("c4", "同じ点 4 次"), ("c6", "同じ点 6 次")):
        th = np.array([2 * math.pi / p_ for p_ in ppws])
        e = kh(kind, th) / th - 1.0
        dth = 1e-5
        vg = (kh(kind, th + dth) - kh(kind, th - dth)) / (2 * dth) - 1.0
        print("  %s：位相 %s ｜ 群速度 %s" % (name, "・".join("%+.1e" % x for x in e), "・".join("%+.1e" % x for x in vg)))
    th = np.array([2 * math.pi / p_ for p_ in ppws])
    print("  粘性の記号の相対の誤差：4 次（G1）%s ｜ 2 次 %s" % ("・".join("%+.1e" % x for x in (visc("L4", th) / (-th * th) - 1.0)), "・".join("%+.1e" % x for x in (visc("L2", th) / (-th * th) - 1.0))))
    thr = {k_: (threshold(k_, 1e-2), threshold(k_, 1e-3)) for k_ in ("s2", "s4", "s6", "c4", "c6")}
    print("  位相の誤差が 1 %%・0.1 %% になる点の数：" + " ｜ ".join("%s %.2f・%.2f" % (k_, v[0], v[1]) for k_, v in thr.items()))
    hit["P1"] = (4.2 <= thr["s4"][0] <= 5.0 and 7.5 <= thr["s4"][1] <= 9.0 and 3.3 <= thr["s6"][0] <= 4.0 and 5.0 <= thr["s6"][1] <= 6.0
                 and 12.0 <= thr["s2"][0] <= 13.5 and 39.0 <= thr["s2"][1] <= 42.0)
    print("(B) 1 ステップの増幅率（完全離散）。値は |g| と、位相の相対の誤差（arg g / (−Cθ) − 1）")
    for C in (0.2, 0.4, 0.8):
        th = np.array([2 * math.pi / p_ for p_ in (4, 6, 8, 12, 16)])
        g = g_ka(th, C)
        gd = g_donor(th, C)
        print("  C = %.1f、点の数 4・6・8・12・16：K-A |g| %s 位相 %s ｜ 提供側 |g| %s" % (
            C, "・".join("%.4f" % abs(x) for x in g), "・".join("%+.1e" % (np.angle(x) / (-C * t) - 1.0) for x, t in zip(g, th)), "・".join("%.4f" % abs(x) for x in gd)))
    th = np.array([2 * math.pi / p_ for p_ in (4, 6, 8, 12, 16)])
    for kind in ("c4", "c6"):
        for tm in ("rk4", "sdirk", "half", "mid"):
            g = R(tm, -1j * 0.4 * kh(kind, th))
            print("  線の方法（%s・%s、C = 0.4）：|g| %s 位相 %s" % (kind, tm, "・".join("%.6f" % abs(x) for x in g), "・".join("%+.1e" % (np.angle(x) / (-0.4 * t) - 1.0) for x, t in zip(g, th))))
    tt = np.array([0.05, 0.1, 0.2])
    kap = [float(np.polyfit(np.log(tt), np.log(1.0 - np.abs(g_ka(tt, C))), 1)[0]) for C in (0.2, 0.4, 0.8)]
    kc = [float((1.0 - abs(g_ka(0.1, C))) / 0.1**4) for C in (0.2, 0.4, 0.8)]
    print("  K-A の散逸：1 − |g| ≈ κ θ^p：p = %s、κ（θ = 0.1 で）= %s（C = 0.2・0.4・0.8）" % ("・".join("%.3f" % x for x in kap), "・".join("%.5f" % x for x in kc)))
    cs = (0.5, 0.9, 1.0, 1.05)
    thf = np.linspace(0.0, math.pi, 20001)
    mx = [float(np.abs(g_ka(thf, C)).max()) for C in cs]
    print("  K-A の max_θ |g|：" + "・".join("C = %.2f：%.6f" % (c_, m_) for c_, m_ in zip(cs, mx)))
    hit["P2"] = all(m_ <= 1.0 + 1e-12 for m_ in mx[:3]) and mx[3] > 1.0 + 1e-6
    print("(C) 2 次元：圧力の式の記号 (k̃_x² + k̃_y²)/|k|²（波の向き k_x:k_y = 1:0・2:1・1:1・1:2・0:1）")
    aniso = {}
    for ppw in (4, 6, 8):
        kk = 2 * math.pi / ppw
        row = {}
        for pair in (("s4", "s4"), ("s4", "s6")):
            vals = []
            for kx, ky in ((1, 0), (2, 1), (1, 1), (1, 2), (0, 1)):
                nrm = math.hypot(kx, ky)
                tx, ty = kk * kx / nrm, kk * ky / nrm
                vals.append(float((kh(pair[0], tx) ** 2 + kh(pair[1], ty) ** 2) / kk**2))
            row[pair] = vals
        aniso[ppw] = row
        print("  点の数 %d：x・y とも 4 次 %s ｜ x 4 次・y 6 次 %s" % (ppw, "・".join("%.5f" % v for v in row[("s4", "s4")]), "・".join("%.5f" % v for v in row[("s4", "s6")])))
    diff = abs(aniso[6][("s4", "s6")][0] - aniso[6][("s4", "s6")][4])
    hit["P5"] = 0.004 <= diff <= 0.009
    print("(D) 記号の最大と、陽的な時間の刻みの限界")
    thf = np.linspace(1e-6, math.pi, 200001)
    mk = {k_: float(np.abs(kh(k_, thf)).max()) for k_ in ("s2", "s4", "s6", "c2", "c4", "c6")}
    print("  max k̃h：" + "・".join("%s %.4f" % kv for kv in mk.items()) + " ｜ RK4 の移流の限界 C ≤ 2√2 / max：" + "・".join("%s %.3f" % (k_, 2 * math.sqrt(2) / v) for k_, v in mk.items()))
    xs = np.linspace(2.0, 3.5, 150001)
    rlim = float(xs[np.argmax(np.abs(R("rk4", -xs)) > 1.0 + 1e-12)])
    print("  粘性：max |L̃ h²| = %.3f（4 次）・%.3f（2 次）。RK4 の実軸の限界 %.4f → ν Δt / h² ≤ %.4f（4 次、1 方向）・%.4f（4 次、2 方向）・%.4f（2 次、2 方向）" % (
        float(np.abs(visc("L4", thf)).max()), 4.0, rlim, rlim / 6.0, rlim / 12.0, rlim / 8.0))
    print("(E) 壁の閉じ方つきの y の作用素（compact_y.build）：−L_u h² の固有値")
    from prototypes.g1 import compact_y
    inner = float(kh("s6", math.pi) ** 2)
    wl = {}
    for n in (32, 64, 128):
        Bd = compact_y.build(n)
        h = 1.0 / n
        sq = np.sqrt(Bd["Hc"])
        S = -(sq[:, None] * Bd["Lu"]) / sq[None, :] * h * h
        w, V = np.linalg.eigh(0.5 * (S + S.T))
        v = V[:, -1] / sq
        wt = Bd["Hc"] * v * v
        loc = float((wt[:8].sum() + wt[-8:].sum()) / wt.sum())
        wl[n] = (float(w[-1]), float(w[0]), loc)
        print("  n = %d：最大 %.4f（内部の記号の最大 %.4f の %.3f 倍）、最小 %.2e、最大の固有ベクトルの、壁から 8 セル以内の重み %.2f" % (n, w[-1], inner, w[-1] / inner, w[0], loc))
    hit["P3"] = all(0.9 <= wl[n][0] / inner <= 2.0 for n in wl) and abs(wl[64][0] / wl[128][0] - 1.0) <= 0.05
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in hit.items()))


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from _template import run_gated                             # 道具の行が通らなければ、読む行を流さない（#422 の F の 7355901870）
    if "--tools" in sys.argv:
        sys.exit(0 if all(tools().values()) else 1)
    else:
        run_gated(tools, main)
