"""#482 順 92：同じ次数の CD と CCD の、精度と波数の特性の比べ（1 階・2 階の修正波数、位相・群速度、打ち切り誤差）。門つき（`_template.entry6`）。
**方式：CCD〔結合〕＝ライブラリの Chu・Fan の系。比べる相手の CD は、次数の条件から台本の中で導く（G1 の作用素を前提にしない）。
ライブラリのコードは、読む・呼ぶだけ。新しい方式の候補は出さない。未監修。**

読んだコード（本文は #518 の 54 節。条件の分岐を 1 行ずつ）
  `basilisk_cupy/discretization/ccd.py`：係数 48〜49 行、`ccd_matrices` 84〜123 行（周期の内部の式 98〜115 行。**分岐：周期でない時の壁の行は前提の外**）。
    `FCCDFaceComplex.grad_f` 356〜360 行：面の勾配。**分岐 `order == 6`**（358 行：`(15/8)(u_R − u_L)/h − (7/16)(p_L + p_R) + (h/32)(q_R − q_L)`、p = f′、q = f″：2 つのセルの
    `(f, f′, f″)` の 5 次の Hermite の、中点の微分）と、既定の 4 次（360 行：`(u_R − u_L)/h − (h/24)(q_R − q_L)`）。**どちらの式も、この台本が写して、ライブラリの `D1`・`D2` の行列に当てる
    （`grad_f` そのものは、場と格子の型が要るので呼んでいない）**。`grad_f_array` 379〜403 行は、次数に依らず 4 次の式だけ（391〜392 行）。
  `prototypes/opclass.py` 100〜105 行（門の参照の式：同じ点の 4 次の Padé `1.5 sin t/(1 + 0.5 cos t)`、スタガードの 4 次の Padé `2 sin(t/2)/(1 − sin²(t/2)/6)`）：比べる相手の 4 次の CD として引く。

式（θ = kh、c = cos θ、s = sin θ、σ = sin(θ/2)、Q = 23 + 20c + 2c²。1 階の修正波数 κ′（= 記号 × h ÷ i）、2 階 κ″（= −記号 × h²）。厳密は θ・θ²）
  同じ点（セルの中心 → セルの中心）
    CCD（結合・6 次）：κ′ = 9s(4 + c)/Q、κ″ = 3(1 − c)(19 + 11c)/Q                                   〔49.2 節。C の確かめ済み〕
    CD6（3 重対角・右辺 5 点・6 次。係数は次数の条件から一意：α = 1/3、a = 14/9、b = 1/9）：κ′ = s(14 + c)/(9 + 6c)
    CD6 の 2 階（α = 2/11、a = 12/11、b = 3/11）：κ″ = 3(1 − c)(9 + c)/(11 + 4c)
    CD4（Padé）：κ′ = 3s/(2 + c)、κ″ = 12(1 − c)/(5 + c)。 2 次の中心差分：κ′ = s、κ″ = 2(1 − c)
  スタガード（セルの中心 → 面）
    FCCD の 4 次（CCD の f″ を使う）：κ′ = 2σ(1 + κ″_CCD/24)
    FCCD の 6 次（CCD の f′・f″ を使う）：κ′ = (15/4)σ − (7/8)κ′_CCD cos(θ/2) − (1/16)κ″_CCD σ
    スタガードの CD6（3 重対角・右辺 4 点。α = 9/62、a = 63/62、b = 17/62）：κ′ = [2aσ + (2b/3) sin(3θ/2)]/(1 + 2αc)
    スタガードの CD4（Padé）：κ′ = 24σ/(11 + c)。 MAC の 2 点：κ′ = 2σ
  位相の誤差 = κ′/θ − 1。群速度の誤差 = dκ′/dθ − 1。解像の限界 θ*(ε)：|κ′/θ − 1| ≤ ε が 0 から続く最大の θ（1 波長あたりの点の数 = 2π/θ*）。

実行（1 回の起動に 1 種類）
  `--tools`
    (T1) 閉じた式の CCD の κ′・κ″ と、ライブラリの周期の `D1`・`D2` の記号（n = 64 の全ての波数）の差が、最大の値の 1e-10 倍以内。
    (T2) FCCD の 4 次・6 次の閉じた式と、ライブラリの `D1`・`D2` に 360 行・358 行の式を当てた物の記号の差が、1e-10 倍以内。
    (T3) 次数の条件から導いた CD の係数が、頭の注の値（1/3・14/9・1/9、2/11・12/11・3/11、9/62・63/62・17/62）と一致（厳密）。
    (S1 感度) 解像の限界の物差し：2 次の中心差分・ε = 1 % で θ* が [0.243, 0.247]（`1 − sin θ/θ = 0.01` の解 0.2453）。
    (S2 感度) 次数の物差し：2 次の中心差分の κ′ の誤差の傾き（θ = 0.1 → 0.2）が 2 ± 0.15、CCD の κ′ が 6 ± 0.15。
  `--read`：見込みは PRED。 `--measure table`：解像の限界・位相・群速度・打ち切りの係数の表（測るだけ）。

実行の記録
  `--tools`（コミット 29694c3）：(T1) 2.4e-14・5.3e-14 ｜ (T2) 3.1e-15・4.5e-15 ｜ (T3) 係数は頭の注のとおり ｜ (S1 感度) 0.2453 ｜ (S2 感度) 2.00・6.02（1.1e-10）。全て当たり。
  `--read`（コミット 29694c3。見込み 3 本とも当たり）
    W1 θ = π：同じ点の κ′ 6.6e-16・5.3e-16・3.7e-16・1.2e-16、群速度 −5.400000・−4.333333・−3.000000・−1.000000 ｜ スタガードの κ′ MAC 2、CD4 2.4、CD6 2.606061、FCCD4 2.8、FCCD6 3.15 ｜ 2 階 9.6・6.857143・6・4
    W2 傾き：1 階 CCD 6.02・CD6 6.01・CD4 4.01・中心差分 2.00・FCCD6 6.01・FCCD4 4.00・スタガードの CD6 6.00・スタガードの CD4 4.00・MAC 2.00 ｜ 2 階 CCD 6.00・CD6 6.00・CD4 4.00・中心差分 2.00（θ = 0.1 の誤差の最小 9.0e-11）
    W3 θ*(0.1 %)：同じ点の 1 階 CCD 1.3204・CD6 1.1042・CD4 0.6433・中心差分 0.0774 ｜ スタガード FCCD6 1.4295・FCCD4 0.9575・CD6 1.3235・CD4 0.7627・MAC 0.1549 ｜ 2 階 CCD 1.2373・CD6 1.2027・CD4 0.6967・中心差分 0.1095
  `--ack 0` の後、`--measure table`（測るだけ）
    1 波長あたりの点の数（ε = 1 %／0.1 %／0.01 %）：同じ点の 1 階 CCD 3.5／4.8／6.7、CD6 4.0／5.7／8.2、CD4 5.6／9.8／17.2、中心差分 25.6／81.2／257.5
      スタガードの 1 階 FCCD6 3.1／4.4／6.3、FCCD4 3.6／6.6／11.7、CD6 3.3／4.7／6.9、CD4 4.6／8.2／14.6、MAC 12.8／40.6／128.5 ｜ 2 階 CCD 3.5／5.1／7.4、CD6 3.6／5.2／7.6、CD4 5.1／9.0／16.0、中心差分 18.1／57.4／181.6
    位相の誤差（θ = π/4・π/2・3π/4・π）：CCD −0.0000・−0.0036・−0.0978・−1 ｜ CD6 −0.0001・−0.0097・−0.1615・−1 ｜ CD4 −0.0023・−0.0451・−0.3036・−1 ｜ 中心差分 −0.0997・−0.3634・−0.6999・−1
      FCCD6 +0.0000・+0.0018・+0.0254・+0.0027 ｜ FCCD4 −0.0005・−0.0067・−0.0253・−0.1087 ｜ スタガードの CD6 −0.0000・−0.0029・−0.0347・−0.1705 ｜ スタガードの CD4 −0.0011・−0.0178・−0.0857・−0.2361 ｜ MAC −0.0255・−0.0997・−0.2158・−0.3634
    群速度の誤差（同）：CCD −0.0002・−0.0302・−0.9639・−6.4 ｜ CD6 −0.0009・−0.0741・−1.3189・−5.3333 ｜ CD4 −0.0117・−0.25・−1.7434・−4 ｜ 中心差分 −0.2929・−1・−1.7071・−2
      FCCD6 +0.0002・+0.0139・+0.1742・−1 ｜ FCCD4 −0.0023・−0.0314・−0.0967・−1 ｜ スタガードの CD6 −0.0003・−0.0206・−0.2419・−1 ｜ スタガードの CD4 −0.0056・−0.0884・−0.4059・−1 ｜ MAC −0.0761・−0.2929・−0.6173・−1
    2 階 κ″/θ² − 1（同）：CCD +0.0001・+0.0044・+0.0501・−0.0273 ｜ CD6 −0.0001・−0.0052・−0.0638・−0.3052 ｜ CD4 −0.0016・−0.0273・−0.1405・−0.3921 ｜ 中心差分 −0.0504・−0.1894・−0.3850・−0.5947
    打ち切りの先頭の項（κ/厳密 − 1）：1 階 CCD −θ⁶/9450、CD6 −θ⁶/2100、CD4 −θ⁴/180、FCCD4 −7θ⁴/5760、FCCD6 +433θ⁶/4838400、スタガードの CD6 −61θ⁶/358400、スタガードの CD4 −17θ⁴/5760
      2 階 CCD +19θ⁶/75600、CD6 −23θ⁶/75600、CD4 −θ⁴/240
"""

from __future__ import annotations

import math
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry6  # noqa: E402

TOOLS = {
    "T1": {"長さ": "該当しない：記号の一致"},
    "T2": {"長さ": "該当しない：記号の一致"},
    "T3": {"長さ": "該当しない：係数の一致（有理数）"},
    "S1 感度": {"長さ": "該当しない：閉じた式"},
    "S2 感度": {"長さ": "該当しない：閉じた式（θ = 0.1・0.2）"},
}

PRED = {
    "W1 同じ点の 1 階は、CCD も CD も、最高の波数で 0。スタガードは 0 にならない": {
        "線": "θ = π で、同じ点の κ′（CCD・CD6・CD4・中心差分）が 1e-12 以下、群速度 dκ′/dθ が −27/5・−13/3・−3・−1（± 1e-6）。"
              "スタガードの κ′(π) が、MAC 2、CD4 2.4、CD6 344/132、FCCD4 2.8、FCCD6 3.15（± 1e-9）。2 階の κ″(π) が、CCD 9.6、CD6 48/7、CD4 6、中心差分 4（± 1e-9）",
        "見積もり": "同じ点の式は、分子に s = sin θ。θ = π での微分は、s′ = −1 に残りを掛けた値。スタガードは σ = 1、cos(θ/2) = 0、sin(3θ/2) = −1 を入れた値",
        "感度": "S1 感度",
        "時刻": "該当しない：作用素の記号",
        "退化": "0 と比べる行は、絶対の値で読む（比を作らない）",
        "床": "該当しない：閉じた式の値（丸めは 1e-15。線は 1e-12・1e-9・1e-6）",
    },
    "W2 次数（修正波数の誤差の先頭の冪）": {
        "線": "相対の誤差 |κ/厳密 − 1| の傾き（θ = 0.1 → 0.2）が、1 階：CCD 6、CD6 6、CD4 4、中心差分 2、FCCD4 4、FCCD6 6、スタガードの CD6 6、スタガードの CD4 4、MAC 2。2 階：CCD 6、CD6 6、CD4 4、中心差分 2。どれも ± 0.15",
        "見積もり": "作り方の次数。FCCD の 6 次は、5 次の Hermite（誤差 h⁶）の微分で、中点の対称から偶数の次数",
        "感度": "S2 感度",
        "時刻": "該当しない",
        "退化": "誤差が 1e-13 より小さい行は「読めない」（当たりにしない）",
        "床": 1e5,       # 最小の読む量：6 次・θ = 0.1 の相対の誤差（CCD の π/2 での誤差 3.6e-3 から、係数 2.4e-4 × 1e-6 = 2.4e-10）÷ 閉じた式の丸め（κ/θ − 1 の桁落ち：2e-15）
    },
    "W3 解像の限界の順（ε = 0.1 %）": {
        "線": "θ*(0.1 %) について、同じ点の 1 階：CCD > CD6 > CD4 > 中心差分。スタガードの 1 階：FCCD6 > FCCD4 > スタガードの CD4 > MAC、スタガードの CD6 > スタガードの CD4。2 階：CCD > CD4 > 中心差分、CD6 > CD4。全ての不等式（**2 階の CCD と CD6 の順、スタガードの FCCD6 と CD6 の順は、見込みを置かない**：θ = π/2 での誤差が +0.44 % と −0.52 % で近い。測るだけ）",
        "見積もり": "θ = π/2・3π/4 での κ′/θ：CCD 0.996・0.902、CD6 0.990・0.839。スタガードは 49.4 節の表（FCCD4 0.993・0.975、CD4 0.982・0.914）",
        "感度": "S1 感度",
        "時刻": "該当しない",
        "退化": "2 つの θ* の差が 1e-3 より小さい組は「読めない」（当たりにしない）",
        "床": "該当しない：θ* は 1e-4 の刻みの走査で読む（線は不等式。差が 1e-3 より小さい組は読まない）",
    },
}


def Q(th):
    c = np.cos(th)
    return 23.0 + 20.0 * c + 2.0 * c * c


# ---- 修正波数（閉じた式）
def k1_ccd(th):
    return 9.0 * np.sin(th) * (4.0 + np.cos(th)) / Q(th)


def k2_ccd(th):
    c = np.cos(th)
    return 3.0 * (1.0 - c) * (19.0 + 11.0 * c) / Q(th)


def k1_cd6(th):
    return np.sin(th) * (14.0 + np.cos(th)) / (9.0 + 6.0 * np.cos(th))


def k2_cd6(th):
    c = np.cos(th)
    return 3.0 * (1.0 - c) * (9.0 + c) / (11.0 + 4.0 * c)


def k1_cd4(th):
    return 3.0 * np.sin(th) / (2.0 + np.cos(th))


def k2_cd4(th):
    c = np.cos(th)
    return 12.0 * (1.0 - c) / (5.0 + c)


def k1_c2(th):
    return np.sin(th)


def k2_c2(th):
    return 2.0 * (1.0 - np.cos(th))


def k1_fccd4(th):
    return 2.0 * np.sin(th / 2) * (1.0 + k2_ccd(th) / 24.0)


def k1_fccd6(th):
    return 3.75 * np.sin(th / 2) - 0.875 * k1_ccd(th) * np.cos(th / 2) - k2_ccd(th) * np.sin(th / 2) / 16.0


def k1_scd6(th):
    al, a, b = 9.0 / 62.0, 63.0 / 62.0, 17.0 / 62.0
    return (2 * a * np.sin(th / 2) + (2 * b / 3) * np.sin(1.5 * th)) / (1 + 2 * al * np.cos(th))


def k1_scd4(th):
    return 24.0 * np.sin(th / 2) / (11.0 + np.cos(th))


def k1_mac(th):
    return 2.0 * np.sin(th / 2)


COLL1 = (("CCD", k1_ccd), ("CD6", k1_cd6), ("CD4", k1_cd4), ("中心差分", k1_c2))
STAG1 = (("FCCD6", k1_fccd6), ("FCCD4", k1_fccd4), ("スタガードの CD6", k1_scd6), ("スタガードの CD4", k1_scd4), ("MAC", k1_mac))
SECOND = (("CCD", k2_ccd), ("CD6", k2_cd6), ("CD4", k2_cd4), ("中心差分", k2_c2))


def resolving(fn, power, eps):
    """|κ/θ^power − 1| ≤ eps が、0 から続く最大の θ（1e-4 の刻み）。"""
    th = np.arange(1e-4, math.pi + 1e-9, 1e-4)
    err = np.abs(fn(th) / th ** power - 1.0)
    bad = np.nonzero(err > eps)[0]
    return float(th[-1]) if bad.size == 0 else float(th[max(bad[0] - 1, 0)])


def order_of(fn, power):
    e1 = abs(float(fn(np.array(0.1))) / 0.1 ** power - 1.0)
    e2 = abs(float(fn(np.array(0.2))) / 0.2 ** power - 1.0)
    return math.log(e2 / e1) / math.log(2.0), e1


def dnum(fn, th, e=1e-6):
    return float((fn(np.array(th + e)) - fn(np.array(th - e))) / (2 * e))


def lib_symbols(n=64):
    from basilisk_cupy.discretization.ccd import ccd_matrices
    h = 1.0 / n
    D1, D2 = ccd_matrices(n, h, "periodic", "periodic")[:2]
    return D1, D2, h


def derive_cd():
    """次数の条件から、3 つの CD の係数を導く（有理数）。返す：{名前: (α, a, b)}。"""
    import sympy as sp
    t, al, a, b = sp.symbols("t al a b")
    out = {}
    # 同じ点の 1 階：α(f′_{−1} + f′_{+1}) + f′_0 = a (f_1 − f_{−1})/(2h) + b (f_2 − f_{−2})/(4h)。記号：(a sin t + (b/2) sin 2t)/(1 + 2α cos t) = t + O(t⁷)
    num = a * sp.sin(t) + b / 2 * sp.sin(2 * t) - t * (1 + 2 * al * sp.cos(t))
    ser = sp.series(num, t, 0, 7).removeO()
    sol = sp.solve([ser.coeff(t, k) for k in (1, 3, 5)], [al, a, b], dict=True)[0]
    out["CD6 1 階"] = (sol[al], sol[a], sol[b])
    # 同じ点の 2 階：α(f″_{−1} + f″_{+1}) + f″_0 = a (f_1 − 2f_0 + f_{−1})/h² + b (f_2 − 2f_0 + f_{−2})/(4h²)。記号：(2a(1 − cos t) + (b/2)(1 − cos 2t))/(1 + 2α cos t) = t² + O(t⁸)
    num = 2 * a * (1 - sp.cos(t)) + b / 2 * (1 - sp.cos(2 * t)) - t ** 2 * (1 + 2 * al * sp.cos(t))
    ser = sp.series(num, t, 0, 8).removeO()
    sol = sp.solve([ser.coeff(t, k) for k in (2, 4, 6)], [al, a, b], dict=True)[0]
    out["CD6 2 階"] = (sol[al], sol[a], sol[b])
    # スタガードの 1 階：α(f′_{−1} + f′_{+1}) + f′_0 = a (f_{1/2} − f_{−1/2})/h + b (f_{3/2} − f_{−3/2})/(3h)。記号：(2a sin(t/2) + (2b/3) sin(3t/2))/(1 + 2α cos t)
    num = 2 * a * sp.sin(t / 2) + 2 * b / 3 * sp.sin(3 * t / 2) - t * (1 + 2 * al * sp.cos(t))
    ser = sp.series(num, t, 0, 7).removeO()
    sol = sp.solve([ser.coeff(t, k) for k in (1, 3, 5)], [al, a, b], dict=True)[0]
    out["スタガードの CD6"] = (sol[al], sol[a], sol[b])
    return out


def tools():
    import sympy as sp
    ok = {}
    D1, D2, h = lib_symbols()
    n = D1.shape[0]
    j = np.arange(n)
    worst1 = worst2 = worstf4 = worstf6 = 0.0
    scale = 0.0
    for m in range(0, n // 2 + 1):
        th = 2 * math.pi * m / n
        mode = np.exp(1j * th * j)
        p = D1 @ mode
        q = D2 @ mode
        s1 = (p[0] / mode[0]) * h / 1j
        s2 = -(q[0] / mode[0]) * h * h
        worst1 = max(worst1, abs(s1 - k1_ccd(th)))
        worst2 = max(worst2, abs(s2 - k2_ccd(th)))
        # 面 j − 1/2（セル j − 1 と j の間）：ccd.py 360 行（4 次）・358 行（6 次）の式を、ライブラリの p・q に当てる
        ul, ur, pl, pr, ql, qr = mode[0], mode[1], p[0], p[1], q[0], q[1]
        g4 = (ur - ul) / h - (h / 24.0) * (qr - ql)
        g6 = (15.0 / 8.0) * (ur - ul) / h - (7.0 / 16.0) * (pl + pr) + (h / 32.0) * (qr - ql)
        face = np.exp(1j * th * 0.5)
        worstf4 = max(worstf4, abs(g4 / face * h / 1j - k1_fccd4(th)))
        worstf6 = max(worstf6, abs(g6 / face * h / 1j - k1_fccd6(th)))
        scale = max(scale, abs(k2_ccd(th)))
    ok["T1"] = max(worst1, worst2) <= 1e-10 * scale
    print("(T1) 閉じた式の CCD の κ′・κ″ と、ライブラリの記号の差の最大 %.1e・%.1e（最大の値 %.2f）  %s" % (worst1, worst2, scale, "当たり" if ok["T1"] else "外れ"))
    ok["T2"] = max(worstf4, worstf6) <= 1e-10 * scale
    print("(T2) FCCD の 4 次・6 次の閉じた式と、ライブラリの D1・D2 に 360・358 行の式を当てた記号の差の最大 %.1e・%.1e  %s" % (worstf4, worstf6, "当たり" if ok["T2"] else "外れ"))

    R = sp.Rational
    want = {"CD6 1 階": (R(1, 3), R(14, 9), R(1, 9)), "CD6 2 階": (R(2, 11), R(12, 11), R(3, 11)), "スタガードの CD6": (R(9, 62), R(63, 62), R(17, 62))}
    got = derive_cd()
    ok["T3"] = all(tuple(got[k]) == want[k] for k in want)
    print("(T3) 次数の条件から導いた係数：%s  %s" % (" ｜ ".join("%s %s" % (k, "・".join(str(v) for v in got[k])) for k in want), "当たり" if ok["T3"] else "外れ"))

    r = resolving(k1_c2, 1, 0.01)
    ok["S1 感度"] = 0.243 <= r <= 0.247
    print("(S1 感度) 中心差分・1 %% の解像の限界 θ* = %.4f  %s" % (r, "当たり" if ok["S1 感度"] else "外れ"))
    o2, _ = order_of(k1_c2, 1)
    o6, e6 = order_of(k1_ccd, 1)
    ok["S2 感度"] = abs(o2 - 2) <= 0.15 and abs(o6 - 6) <= 0.15
    print("(S2 感度) 傾き：中心差分 %.2f、CCD %.2f（θ = 0.1 の誤差 %.1e）  %s" % (o2, o6, e6, "当たり" if ok["S2 感度"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


def main():
    res = {}
    pi = math.pi
    # W1
    v0 = [abs(float(fn(np.array(pi)))) for _, fn in COLL1]
    gv = [dnum(fn, pi) for _, fn in COLL1]
    gv_want = [-27.0 / 5.0, -13.0 / 3.0, -3.0, -1.0]
    st = {nm: float(fn(np.array(pi))) for nm, fn in STAG1}
    st_want = {"MAC": 2.0, "スタガードの CD4": 2.4, "スタガードの CD6": 344.0 / 132.0, "FCCD4": 2.8, "FCCD6": 3.15}
    s2 = [float(fn(np.array(pi))) for _, fn in SECOND]
    s2_want = [9.6, 48.0 / 7.0, 6.0, 4.0]
    okW1 = all(v <= 1e-12 for v in v0) and all(abs(g - w) <= 1e-6 for g, w in zip(gv, gv_want)) \
        and all(abs(st[k] - st_want[k]) <= 1e-9 for k in st_want) and all(abs(a - b) <= 1e-9 for a, b in zip(s2, s2_want))
    print("W1 θ = π：同じ点の κ′ %s ｜ 群速度 %s（見込み −5.4・−4.3333・−3・−1）｜ スタガードの κ′ %s ｜ 2 階の κ″ %s  %s"
          % ("・".join("%.1e" % v for v in v0), "・".join("%.6f" % g for g in gv), "、".join("%s %.6f" % (k, st[k]) for k in st_want),
             "・".join("%.6f" % v for v in s2), "当たり" if okW1 else "外れ"))
    res["W1 同じ点の 1 階は、CCD も CD も、最高の波数で 0。スタガードは 0 にならない"] = okW1

    # W2
    okW2 = True
    want = {"CCD": 6, "CD6": 6, "CD4": 4, "中心差分": 2, "FCCD6": 6, "FCCD4": 4, "スタガードの CD6": 6, "スタガードの CD4": 4, "MAC": 2}
    line = []
    for grp, power, tag in ((COLL1, 1, "1 階"), (STAG1, 1, "1 階"), (SECOND, 2, "2 階")):
        for nm, fn in grp:
            o, e1 = order_of(fn, power)
            hit = e1 >= 1e-13 and abs(o - want[nm]) <= 0.15
            okW2 = okW2 and hit
            line.append("%s %s %.2f（%.1e）%s" % (tag, nm, o, e1, "" if hit else "✗"))
    print("W2 傾き（θ = 0.1 の誤差）：" + " ｜ ".join(line) + "  " + ("当たり" if okW2 else "外れ"))
    res["W2 次数（修正波数の誤差の先頭の冪）"] = okW2

    # W3
    eps = 1e-3
    r1 = {nm: resolving(fn, 1, eps) for nm, fn in COLL1}
    rs = {nm: resolving(fn, 1, eps) for nm, fn in STAG1}
    r2 = {nm: resolving(fn, 2, eps) for nm, fn in SECOND}
    pairs = [(r1, "CCD", "CD6"), (r1, "CD6", "CD4"), (r1, "CD4", "中心差分"),
             (rs, "FCCD6", "FCCD4"), (rs, "FCCD4", "スタガードの CD4"), (rs, "スタガードの CD4", "MAC"), (rs, "スタガードの CD6", "スタガードの CD4"),
             (r2, "CCD", "CD4"), (r2, "CD6", "CD4"), (r2, "CD4", "中心差分")]
    okW3 = all(d[a] - d[b] >= 1e-3 for d, a, b in pairs)
    print("W3 θ*(0.1 %%)：同じ点の 1 階 %s ｜ スタガードの 1 階 %s ｜ 2 階 %s  %s"
          % ("、".join("%s %.4f" % kv for kv in r1.items()), "、".join("%s %.4f" % kv for kv in rs.items()), "、".join("%s %.4f" % kv for kv in r2.items()), "当たり" if okW3 else "外れ"))
    res["W3 解像の限界の順（ε = 0.1 %）"] = okW3
    return res


def main_table():
    import sympy as sp
    print("解像の限界 θ*（1 波長あたりの点の数 2π/θ*）")
    for eps in (1e-2, 1e-3, 1e-4):
        for grp, power, tag in ((COLL1, 1, "同じ点の 1 階"), (STAG1, 1, "スタガードの 1 階"), (SECOND, 2, "2 階")):
            print("  ε = %g %s：" % (eps, tag) + "、".join("%s %.4f（%.1f 点）" % (nm, resolving(fn, power, eps), 2 * math.pi / resolving(fn, power, eps)) for nm, fn in grp))
    print("位相の誤差 κ′/θ − 1 と、群速度の誤差 dκ′/dθ − 1（θ = π/4・π/2・3π/4・π）")
    for grp in (COLL1, STAG1):
        for nm, fn in grp:
            ths = (math.pi / 4, math.pi / 2, 3 * math.pi / 4, math.pi)
            print("  %s：位相 %s ｜ 群速度 %s" % (nm, "・".join("%+.4f" % (float(fn(np.array(t))) / t - 1) for t in ths), "・".join("%+.4f" % (dnum(fn, t) - 1) for t in ths)))
    print("2 階：κ″/θ² − 1（θ = π/4・π/2・3π/4・π）")
    for nm, fn in SECOND:
        ths = (math.pi / 4, math.pi / 2, 3 * math.pi / 4, math.pi)
        print("  %s：%s" % (nm, "・".join("%+.4f" % (float(fn(np.array(t))) / t ** 2 - 1) for t in ths)))
    t = sp.Symbol("t")
    c, s, sg, ch = sp.cos(t), sp.sin(t), sp.sin(t / 2), sp.cos(t / 2)
    Qs = 23 + 20 * c + 2 * c * c
    k1c = 9 * s * (4 + c) / Qs
    k2c = 3 * (1 - c) * (19 + 11 * c) / Qs
    exprs = {"1 階 CCD": (k1c, 1), "1 階 CD6": (s * (14 + c) / (9 + 6 * c), 1), "1 階 CD4": (3 * s / (2 + c), 1),
             "1 階 FCCD4": (2 * sg * (1 + k2c / 24), 1), "1 階 FCCD6": (sp.Rational(15, 4) * sg - sp.Rational(7, 8) * k1c * ch - k2c * sg / 16, 1),
             "1 階 スタガードの CD6": ((2 * sp.Rational(63, 62) * sg + sp.Rational(2 * 17, 3 * 62) * sp.sin(3 * t / 2)) / (1 + sp.Rational(18, 62) * c), 1),
             "1 階 スタガードの CD4": (24 * sg / (11 + c), 1),
             "2 階 CCD": (k2c, 2), "2 階 CD6": (3 * (1 - c) * (9 + c) / (11 + 4 * c), 2), "2 階 CD4": (12 * (1 - c) / (5 + c), 2)}
    print("打ち切りの先頭の項（κ/厳密 − 1 の級数）")
    for nm, (ex, power) in exprs.items():
        ser = sp.series(ex / t ** power - 1, t, 0, 9).removeO()
        lead = [(k, ser.coeff(t, k)) for k in range(1, 9) if ser.coeff(t, k) != 0][:2]
        print("  %s：%s" % (nm, " + ".join("(%s) θ^%d" % (v, k) for k, v in lead)))


if __name__ == "__main__":
    entry6(tools, main, {"table": main_table}, PRED, TOOLS, __file__)
