"""#482 順 98・99 への足し（B 7450562723）：勾配を発散の随伴として定める形に、CCD の `T` を入れた時の、0 次の整合を保つ面の重みの符号。門つき（`_template.entry6`）。
**方式：CCD〔結合〕＝ライブラリの Chu・Fan の系の `D2`。`T = I − (h²/24)D2`（ライブラリの FCCD の面の式 `ccd.py` 360 行・408 行の補正と同じ作用素）。
解く段は組まない（行列の列の和だけ）。ライブラリのコードは、呼ぶだけ。新しい方式の候補は出さない。#550 の数（未監修）は使っていない。未監修。**

読んだコード：`basilisk_cupy/discretization/ccd.py` 48〜49 行、`ccd_matrices` 84〜123 行（周期：98〜115 行。**分岐：`extrapolate` の壁の行 116〜118 行は、見込み K2 だけが使う**）、
  `grad_f` 360 行（`(u_R − u_L)/h − (h/24)(q_R − q_L)`：差に `T` を掛けた形）。

式（59 節。1 次元。u は節点、流束は区間〔節点の間〕ごと。`R_g = ∫_g dx/β`：区間 g の抵抗）
  随伴の対：`L = Δ T b Tᵀ Δᵀ`（Δ：区間 → 節点の差。b：区間ごとの正の係数）。対称・半負定値・保存は、`T` が何であっても、b > 0 なら成り立つ。
  厳密な恒等式：`(Δᵀu)_g = R_g φ_g`、`φ_g` = 流束 `F = βu′` の、区間 g の上の `1/β` の重みつき平均。
  **0 次の整合（一定の流束で厳密）⇔ `b_f = 1/(TᵀR)_f`**。したがって **`(TᵀR)_f > 0`** が要る。
  `T` が並進に対して不変で、隣の成分が負（`T = I − (h²/24)D2` はそうなる）なら、抵抗の小さい相の、界面の隣の区間 f で
  `(TᵀR)_f ≈ T₀ R_f − t₁ R_切 + …` は、比 `R_切/R_f` が `T₀/t₁` の程度を超えると負になる。

実行（1 回の起動に 1 種類）
  `--tools`
    (T1) `T` の行の和が 1（定数の流束を変えない：1e-10）、`T` が対称（1e-10）、対角 `T₀`・隣 `−t₁` の符号（`T₀ > 1`、`t₁ > 0`）。
    (S1 感度) 比 1（界面なし）では `(TᵀR)_f / R_f` が全ての区間で 1（1e-10）：物差しが、界面の無い時に符号を誤らない。
  `--read`：見込みは PRED。

実行の記録
  `--tools`（コミット fbd4ef6）：(T1) 行の和 2.2e-16、対称 1.2e-16、対角 1.1426、隣 −0.0879、2 つ隣 0.0233 ｜ (S1 感度) 2.2e-16。全て当たり。
  `--read`（コミット fbd4ef6。見込み 2 本とも当たり）
    K1 `min (TᵀR)_f/R_f`（r = 1・10・1e3）と r*：a = 0.2：1.0000・0.5165・−52.66、r* = 19.6 ｜ a = 0.5：1.0000・0.7539・−26.32、r* = 37.6 ｜ a = 0.8：1.0000・0.5165・−52.66、r* = 19.6
       （a = 0.2 と 0.8 が同じなのは、2 つの界面が鏡映の組だから。見積もりの「r* ≈ 28/a」は、a = 0.5 の大きさだけ合い、a への依り方は合わなかった：もう 1 つの界面の側が効く）。
    K2 片側で閉じた T の対称からの外れ ÷ 最大の成分 0.3014（行の和 − 1 は 8.9e-16）。
"""

from __future__ import annotations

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

N = 96
G1, G2 = 28, 67                       # 切られた区間の番号（区間 G1+1..G2−1 が相 +）

TOOLS = {
    "T1": {"長さ": "該当しない：行列の成分"},
    "S1 感度": {"長さ": "該当しない：行列の列の和"},
}

PRED = {
    "K1 並進に対して不変な CCD の T では、0 次の整合を保つ面の重みが、物性の比が数十を超えると負になる": {
        "線": "`T = I − (h²/24)D2`（ライブラリの周期の D2、n = 96）、位相 a = 0.2・0.5・0.8：`min_f (TᵀR)_f / R_f` が、比 r = 1・10 で正、r = 1e3 で負。符号が替わる比 r* が 15〜150（a = 0.5）",
        "見積もり": "`(TᵀR)_f/R_f ≈ T₀ − t₁(1 + R_切/R_f) + …`。`T₀ ≈ 1.13`、`t₁ ≈ 0.075`、`R_切/R_f ≈ a r`：r* ≈ (T₀ − t₁)/(t₁ a) ≈ 28/a の程度（2 つ隣の正の成分が少し上げる）",
        "感度": "S1 感度",
        "時刻": "該当しない",
        "退化": "`|min|` が 1e-6 より小さい比は、符号を読まない",
        "床": "該当しない：行列の列の和（丸め 1e-13、線は符号と 1e-6）",
    },
    "K2 相ごとに片側で閉じた CCD の T（ライブラリの extrapolate）は、対称でない": {
        "線": "`T_k = I − (h²/24)D2`（`ccd_matrices(n, h, extrapolate, extrapolate)`、n = 32）：`‖T_k − T_kᵀ‖ ÷ ‖T_k‖`（最大の成分）が 1e-3 以上",
        "見積もり": "50.4 節：この閉じ方の `D2` は、対称な部分に正の固有値を持つ（測った事実）。端の行は内部の行と違う",
        "感度": "S1 感度",
        "時刻": "該当しない",
        "退化": "該当しない",
        "床": "該当しない：行列の成分の差（線 1e-3、丸め 1e-13）",
    },
}


def T_periodic(n=N):
    from basilisk_cupy.discretization.ccd import ccd_matrices
    h = 1.0 / n
    D2 = ccd_matrices(n, h, "periodic", "periodic")[1]
    return np.eye(n) - (h * h / 24.0) * D2, h


def resist(n, h, a, r):
    """区間ごとの抵抗。β = 1（相 −）、β = r（相 +：区間 G1+1..G2−1）。切られた区間 G1（左が −）・G2（左が +）は位相 a。"""
    R = np.full(n, h)
    R[G1 + 1:G2] = h / r
    R[G1] = a * h + (1 - a) * h / r
    R[G2] = a * h / r + (1 - a) * h
    return R


def worst(T, h, a, r):
    R = resist(T.shape[0], h, a, r)
    v = (T.T @ R) / R
    return float(v.min())


def tools():
    ok = {}
    T, h = T_periodic()
    rows = float(np.abs(T.sum(axis=1) - 1.0).max())
    sym = float(np.abs(T - T.T).max())
    T0, t1 = float(T[10, 10]), float(-T[10, 11])
    ok["T1"] = rows <= 1e-10 and sym <= 1e-10 and T0 > 1.0 and t1 > 0.0
    print("(T1) T の行の和 − 1 の最大 %.1e、対称からの外れ %.1e、対角 %.4f、隣 %.4f、2 つ隣 %.4f  %s" % (rows, sym, T0, T[10, 11], T[10, 12], "当たり" if ok["T1"] else "外れ"))
    s1 = abs(worst(T, h, 0.5, 1.0) - 1.0)
    ok["S1 感度"] = s1 <= 1e-10
    print("(S1 感度) 比 1 での min (TᵀR)_f/R_f − 1 = %.1e  %s" % (s1, "当たり" if ok["S1 感度"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


def main():
    res = {}
    T, h = T_periodic()
    okK1 = True
    for a in (0.2, 0.5, 0.8):
        vals = {r: worst(T, h, a, r) for r in (1.0, 10.0, 1e3)}
        rs = np.logspace(0, 4, 4001)
        w = np.array([worst(T, h, a, r) for r in rs])
        neg = np.nonzero(w < 0)[0]
        rstar = float(rs[neg[0]]) if neg.size else float("inf")
        hit = vals[1.0] > 1e-6 and vals[10.0] > 1e-6 and vals[1e3] < -1e-6 and (a != 0.5 or 15.0 <= rstar <= 150.0)
        okK1 = okK1 and hit
        print("K1 a = %.1f：min (TᵀR)_f/R_f = %.4f（r = 1）・%.4f（10）・%.4f（1e3）、符号が替わる比 r* = %.1f  %s" % (a, vals[1.0], vals[10.0], vals[1e3], rstar, "当たり" if hit else "外れ"))
    res["K1 並進に対して不変な CCD の T では、0 次の整合を保つ面の重みが、物性の比が数十を超えると負になる"] = okK1
    from basilisk_cupy.discretization.ccd import ccd_matrices
    n = 32
    hh = 1.0 / n
    D2 = ccd_matrices(n, hh, "extrapolate", "extrapolate")[1]
    Tk = np.eye(n) - (hh * hh / 24.0) * D2
    asym = float(np.abs(Tk - Tk.T).max() / np.abs(Tk).max())
    okK2 = asym >= 1e-3
    print("K2 片側で閉じた T の、対称からの外れ ÷ 最大の成分 = %.3e（行の和 − 1 の最大 %.1e）  %s" % (asym, float(np.abs(Tk.sum(axis=1) - 1.0).max()), "当たり" if okK2 else "外れ"))
    res["K2 相ごとに片側で閉じた CCD の T（ライブラリの extrapolate）は、対称でない"] = okK2
    return res


if __name__ == "__main__":
    entry6(tools, main, {}, PRED, TOOLS, __file__)
