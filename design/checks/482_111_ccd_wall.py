"""#482 順 111（壁：CCD の閉じ方と、随伴・離散の射影の両立。問い 2：射影の対を CCD の次数で）。#518 の 75 節。門つき（`_template.entry8`）。
方式：**CCD の結合の系の 2 階の作用素から導いた `T = I − (h²/24)D₂`**（CCD そのものではない）を、壁の在る向きの、随伴の対に入れる。
      壁の向きの組み方は、main の `design/268_g1_wall_closure.md`（G1 の壁：**CD と陽的な SBP のための結果**）の 1〜2 節・6 節の形：
      頂点 x_j = j h（j = 0..N、壁は 0・N）、セルの中心 x_c = (j + ½) h。状態は頂点の点の値。固定の差分 Δ（N × (N+1)）。
      `D = H_c⁻¹ Δ T`、`G = −H_v⁻¹ Tᵀ Δᵀ`（内部の頂点の上。`H_c`・`H_v` は正の対角）。壁の行は `T_0 = e_0`、`T_N = e_N`（壁を通る流束 0）。
型（見込みを当てる配置の型）
  (L) **ライブラリの閉じ方のまま**：`D₂` = `ccd_matrices(N + 1, h, extrapolate, extrapolate)` の 2 階（頂点 N + 1 個の上）。内部の行 `T_j = e_j − (h²/24) D₂[j, ·]`。
      重みは T から決まる物：`H_c = Δ(T x)`、`H_v = h ×`（T の列の和）。
  (R) **端の行を作り替えた形**：(L) の T の、壁の側の K 行（と鏡像）に、補正 E を足す。条件（端 2 次。壁の文書の 6 節の式を T の言葉で）：
      行の和 0、`Δ(T x²) = H_c · 2x_c`（`H_c = Δ(T x)`）、列の 1 次のモーメント 0（全ての内部の列）。最小ノルムの解を 1 つ。
射影の模型：壁の文書の 5 節と同じ（`268_g1_wall_structure.py` の g・q・K を呼ぶ：x は 1 モード、y に壁。射影の後の速度の最大の誤差）。
問い 2：周期の `T` の記号。`T₄ = 1 + κ₂/24`（いまの形）、**`T₆ = 15/8 − (7/16) κ₁ cot(θ/2) − κ₂/32`**（ライブラリの FCCD の 6 次の面の勾配
      `ccd.py` の `grad_f` 358 行の式を、体積の平均の原始関数に当てた物。κ₁・κ₂ は CCD の 1 階・2 階の記号：1 回の結合の解きの組）。

道具の行（`--tools`）
  (T1) 壁の文書の値の再現：陽的な 4 次の SBP の対（`sbp42`）を、この台本の射影の模型に入れて、最大の誤差が `268_g1_wall_structure.project` と同じ（相対 1e-10）。傾き 128 → 256 が 2.97 ± 0.05。
  (T2) (L) の構造：T の行の和 1、`T x = x`（1e-10）。射影の後の発散 ≤ 1e-10、冪等 ≤ 1e-10、`H` のノルムが増えない。
  (T3) 記号の既知の答え：`T₄` の相対の誤差 ÷ θ⁴ → −7/5760（θ = 2π/128 で 1 % 以内）。`T₄`・`T₆` の記号が、格子の波数 (0, π] の全てで正。
  (S1 感度) 射影の模型が、端の次数を見分ける：2 次の対（`sbp21`：端 1・内部 2）の傾きが 2.0 ± 0.1 で、4 次の対（2.97）と 0.5 以上違う。
  (M0) 型ごとの最小の組の値（印字。見込みの「最小」の欄に写す）。

見込み：下の PRED。**段 1（このコミット）は、恒等式の見込み W0 だけ。型ごとの最小の組（M0）を出した後、段 2 のコミットで、次数の見込みを足して固定する。**

実行の記録
  段 1（3453cce。`--tools`、約 10 秒）：道具の行は全て当たり。
    (T1) 陽的な 4 次の対：8.9824e-06・1.1435e-06（壁の文書の台本と同じ値）、傾き 2.97
    (T2) (L)：行の和 − 1 = 4.4e-16、T x − x = 2.2e-16、H_v/h 0.982〜1.026、H_c/h − 1 = 2.1e-14。射影：発散 8.2e-14、冪等 1.2e-14、ノルムの比 0.8098
    (T3) T₄ の相対の誤差 ÷ θ⁴ = −1.215233e-03（−7/5760 = −1.215278e-03）。T₄・T₆ の最小 1.000
    (S1) 2 次の対 2.00、4 次の対 2.97
    (M0) (L)：k = 2 の端の誤差 ÷ h（D／G）8.33e-02／9.42e-02、k = 3：3.4e-13／0.451。列の 1 次のモーメントの片端の和 −0.050393、Σ(X − x)/h = 0。
         射影の模型 1.200e-03・3.086e-04・7.826e-05（傾き 1.96・1.98）
    (M0) (R)：式の残差 3.5e-14。k = 2：3.6e-14／5.3e-15、k = 3：18.6／0.391。行の 1 次のモーメントの最大 5.55e-02、Σ(X − x)/h = 0.041667、
         H_c/h 0.9583〜1.0555、H_v/h 0.9966〜1.0525。射影の模型 2.450e-03・2.452e-04・3.984e-05（傾き 3.32・2.62）
    (M0) 記号：T₆ の相対の誤差 ÷ θ⁶ = 9.15e-05・9.00e-05・8.96e-05・8.91e-05（θ = 0.39・0.20・0.098・0.049）
  段 2（f96e852。見込み W1・W2 を、M0 の値を「最小」に入れて固定）→ 読む行（`--read`、約 2 分）：見込み 3 本、外れ 1 本（W0）。`--ack … 1`。
    W0 外れ：列の 1 次のモーメントの片端の和 −0.0503929410（N = 64・128 とも）。見込みは −1/12。恒等式は、壁の頂点の列 j = 0 を含めた和で成り立つ
            （D は内部の列だけを数えた）。M0 で先に値が出ていて、W1・W2 には使っていない。
    W1 当たり：(L) の最大の誤差 7.826e-05・1.970e-05・4.943e-06（N = 256・512・1024。傾き 1.99・1.99）。発散 ≤ 3e-11、ノルムの比 0.8097
    W2 当たり：(R) の最大の誤差 3.984e-05・5.906e-06・7.967e-07（傾き 2.75・2.89）。式の残差 2e-14、重みは全て正、Σ(X − x)/h = 0.041667、発散 ≤ 4e-11
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry8  # noqa: E402

_spec = importlib.util.spec_from_file_location("ws", os.path.join(_here, "268_g1_wall_structure.py"))
WS = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(WS)

TYPES = ["ライブラリの閉じ方のまま", "端の行を作り替えた形"]
KROWS, WCOLS = 3, 40

TOOLS = {
    "T1": {"長さ": "N = 128・256（壁の文書の 5 節と同じ格子）"},
    "T2": {"長さ": "N = 64（行列の恒等式と、射影 1 回）"},
    "T3": {"長さ": "該当しない：記号の式（格子の波数 2πm/128、m = 1〜64）"},
    "S1 感度": {"長さ": "N = 128・256"},
    "M0": {"長さ": "N = 64・128・256（印字だけ）"},
}

PRED = {
    "W0 ライブラリの閉じ方のままでは、列の 1 次のモーメントの片端の和が −1/12（定理 100-1 の恒等式。壁の行つき）": {
        "線": "(L)、N = 64・128：`Σ_j Σ_i T_ij (i − j)`（左半分の内部の列 j、行 i は全て）= −1/12 ± 1e-8。行の 1 次のモーメント `Σ_j T_ij (j − i)` は全ての行で 0（1e-10）",
        "見積もり": "定理 100-1（#518 の 61.2 節。C の確かめ済み）：片端で、行の 1 次のモーメントの和 + 列の 1 次のモーメントの和 = 内部の行の 2 次のモーメント `Σ k² t_k = −1/12`。"
                  "`D₂` が 1 次式に厳密なら行の側は 0。壁の行 `T_0 = e_0` は、行・列のどちらのモーメントにも入らない",
        "感度": "S1 感度",
        "時刻": "該当しない：行列の恒等式",
        "退化": "該当しない：N に依らない値",
        "床": "該当しない：値 1/12 に対して丸め 1e-13",
        "型": ["ライブラリの閉じ方のまま"],
        "最小": {"ライブラリの閉じ方のまま": "該当しない：見積もりではなく恒等式（証明済みの定理）の値。この読む行そのものが、この型の最小の組"},
    },
    # ---- 段 2（道具の行 M0〔版 3453cce〕の後に足して固定。W0 は変えていない：M0 で −0.0504 と出ていて、外れる見込み）
    "W1 (L) ライブラリの閉じ方のままでは、全体 2 次（端 1 次 + 1）": {
        "線": "(L)、射影の模型の最大の誤差の傾き：256 → 512、512 → 1024 の両方が [1.8, 2.2]。発散 ≤ 1e-10、ノルムの比 ≤ 1 + 1e-10",
        "見積もり": "`T x = x`（体積が一様）のままなので、壁のセルの発散が 2 次式に厳密でない（`Δ(T x²)` が壁のセルで h²/12 ずれる：M0 で 8.33e-2 h）。勾配も端 1 次（M0：9.42e-2 h）。"
                  "壁の文書の 5 節の読み「全体の最大の誤差の次数 = 端の次数 + 1」を、この型に当てる",
        "感度": "S1 感度",
        "時刻": "該当しない：定常の射影 1 回",
        "退化": "該当しない",
        "床": 1000,
        "型": ["ライブラリの閉じ方のまま"],
        "最小": {"ライブラリの閉じ方のまま": {"組": "この台本の M0：N = 64・128・256 の傾き 1.96・1.98（最大の誤差 1.200e-3・3.086e-4・7.826e-5）", "値": 1.98, "式": 2.0}},
    },
    "W2 (R) 端の行を作り替えると、端 2 次・重みは正で、全体 3 次（端 2 次 + 1）": {
        "線": "(R)（K = 3・W = 40・最小ノルム）、N = 512・1024：式の残差 ≤ 1e-10、H_c・H_v が全て正、片端の Σ(X − x)/h = 1/24 ± 1e-8。"
              "射影の模型の最大の誤差の傾き：256 → 512、512 → 1024 の両方が [2.6, 3.4]",
        "見積もり": "壁の文書の定理 2（2 次以上の対では、流束の点のずれの片端の和は h/24）と、5 節の「端の次数 + 1」。陽的な 4 次の対・コンパクトな対（CD）は 2.97",
        "感度": "S1 感度",
        "時刻": "該当しない：定常の射影 1 回",
        "退化": "重みが正でない格子が在れば「外れ」（存在しない事になる）",
        "床": 1000,
        "型": ["端の行を作り替えた形"],
        "最小": {"端の行を作り替えた形": {"組": "この台本の M0：N = 64・128・256 の傾き 3.32・2.62（最大の誤差 2.450e-3・2.452e-4・3.984e-5）。Σ(X − x)/h = 0.041667、H_c/h 0.958〜1.056、H_v/h 0.997〜1.053", "値": 2.62, "式": 3.0}},
    },
}


# ----------------------------------------------------------- 作用素 -----------------------------------------------------------
def delta(n):
    D = np.zeros((n, n + 1))
    for j in range(n):
        D[j, j], D[j, j + 1] = -1.0, 1.0
    return D


def T_lib(n):
    """(L)：内部の行 e_j − (h²/24) D₂[j, ·]（D₂ はライブラリの CCD、頂点 n + 1 個、extrapolate）。壁の行は単位行列の行。"""
    from basilisk_cupy.discretization.ccd import ccd_matrices
    h = 1.0 / n
    D2 = ccd_matrices(n + 1, h, "extrapolate", "extrapolate")[1]
    T = np.eye(n + 1) - (h * h / 24.0) * D2
    T[0, :] = 0.0
    T[n, :] = 0.0
    T[0, 0] = T[n, n] = 1.0
    return T


def weights(n, T):
    """T から決まる重み：H_c = Δ(T x)、H_v = h ×（内部の行の、列の和）。"""
    h = 1.0 / n
    xv = np.arange(n + 1) * h
    Hc = delta(n) @ (T @ xv)
    Hv = h * T[1:n, 1:n].sum(axis=0)
    return Hc, Hv


def operators(n, T, Hc, Hv):
    Dfull = (delta(n) @ T) / Hc[:, None]
    Dy = Dfull[:, 1:n]
    Gy = -(Dy.T * Hc) / Hv[:, None]
    return Dfull, Dy, Gy


def poly_rows(n, T, Hc, Hv, kmax=3, rows=6):
    """端の行の、k 次式への誤差（D：頂点の x^k → 中心の k x^{k−1}。G：中心の x_c^k → 頂点の k x^{k−1}）。h^{k−1} で割った大きさ。"""
    h = 1.0 / n
    Dfull, Dy, Gy = operators(n, T, Hc, Hv)
    xv, xc = np.arange(n + 1) * h, (np.arange(n) + 0.5) * h
    out = {}
    for k in range(kmax + 1):
        ed = np.abs(Dfull @ xv ** k - (k * xc ** (k - 1) if k else 0 * xc))[:rows].max()
        eg = np.abs(Gy @ xc ** k - (k * xv[1:n] ** (k - 1) if k else 0 * xv[1:n]))[:rows].max()
        sc = h ** max(k - 1, 0)
        out[k] = (float(ed / sc), float(eg / sc))
    return out


def col_moment_sum(n, T):
    """左半分の内部の列の、1 次のモーメント Σ_i T_ij (i − j) の和と、行の 1 次のモーメントの最大。"""
    idx = np.arange(n + 1)
    col = np.array([float(T[:, j] @ (idx - j)) for j in range(1, n // 2)])
    row = np.array([float(T[i, :] @ (idx - i)) for i in range(0, n + 1)])
    return float(col.sum()), float(np.abs(row).max()), col


def project(n, Dy, Gy, Hc, Hv):
    """壁の文書の 5 節の射影の模型（`268_g1_wall_structure.project` の、点の値の枝と同じ式）。"""
    h = 1.0 / n
    K = WS.K
    yc, yv = (np.arange(n) + 0.5) * h, np.arange(1, n) * h
    Ue, Ve = WS.dg(yc), -K * WS.g(yv)
    Wu, Wv = Ue - K * WS.q(yc), Ve + WS.dq(yv)

    def P(wu, wv):
        F = np.linalg.solve(-K * K * np.eye(n) + Dy @ Gy, K * wu + Dy @ wv)
        return wu + K * F, wv - Gy @ F
    U, V = P(Wu, Wv)
    U2, V2 = P(U, V)
    nrm = lambda a, b: math.sqrt(float(Hc @ a ** 2 + Hv @ b ** 2))      # noqa: E731
    return {"max": float(max(np.abs(U - Ue).max(), np.abs(V - Ve).max())),
            "div": float(np.abs(K * U + Dy @ V).max() / max(1.0, np.abs(K * Wu).max())),
            "idem": nrm(U2 - U, V2 - V) / nrm(U, V), "norm_ratio": nrm(U, V) / nrm(Wu, Wv)}


def sbp_ops(n, kind):
    """壁の文書の対（sbp42・sbp21）を、この台本の形（Dy, Gy, Hc, Hv）に。"""
    h = 1.0 / n
    dcv, dvc, hv, hc = (WS.sbp42 if kind == "sbp42" else WS.sbp21)(n)
    Dy = np.array(dvc, float)[:, 1:n] / h
    Hc, Hv = np.array(hc, float) * h, np.array(hv, float)[1:n] * h
    Gy = -(Dy.T * Hc) / Hv[:, None]
    return Dy, Gy, Hc, Hv


def slope(e1, e2):
    return math.log(e1 / e2) / math.log(2.0)


def remake(n, K=KROWS, W=WCOLS):
    """(R)：(L) の T の、壁の側の K 行に補正 E（列 0..W）を足す。端 2 次の条件を満たす最小ノルムの E。添字の単位（h = 1）で解く。"""
    T0 = T_lib(n)
    nun = K * (W + 1)
    col = lambda i, j: (i - 1) * (W + 1) + j                              # noqa: E731  E[i][j]、i = 1..K、j = 0..W
    A, b = [], []
    for i in range(1, K + 1):                                             # 行の和 0
        r = np.zeros(nun)
        r[[col(i, j) for j in range(W + 1)]] = 1.0
        A.append(r); b.append(0.0)
    # Δ(T x²) = Δ(T x) · (x_j + x_{j+1})、セル c = 0..K（添字の単位）。T0 x = x、(T0 x²)_i = i² − 1/12（i ≥ 1）、0（i = 0）
    def lin(i, p):                                                        # (T x^p)_i の、E についての係数と定数
        r = np.zeros(nun)
        const = 0.0 if i == 0 else float(T0[i, :] @ (np.arange(n + 1) ** p)) * 1.0
        if 1 <= i <= K:
            for j in range(W + 1):
                r[col(i, j)] = float(j ** p)
        return r, const
    for c in range(0, K + 1):
        r2a, c2a = lin(c + 1, 2); r2b, c2b = lin(c, 2)
        r1a, c1a = lin(c + 1, 1); r1b, c1b = lin(c, 1)
        A.append((r2a - r2b) - (2 * c + 1) * (r1a - r1b))
        b.append(-((c2a - c2b) - (2 * c + 1) * (c1a - c1b)))
    for j in range(1, W + 1):                                             # 列 j の 1 次のモーメント 0
        r = np.zeros(nun)
        for i in range(1, K + 1):
            r[col(i, j)] = float(i - j)
        const = float(T0[1:n, j] @ (np.arange(1, n) - j))
        A.append(r); b.append(-const)
    A, b = np.array(A), np.array(b)
    # 添字の単位にするため、T0 の x・x² は格子の数で測る（T0 は h に依らない行列）
    e, *_ = np.linalg.lstsq(A, b, rcond=None)
    res = float(np.abs(A @ e - b).max())
    E = e.reshape(K, W + 1)
    T = T0.copy()
    for i in range(1, K + 1):
        T[i, :W + 1] += E[i - 1]
        T[n - i, n - W:][::-1] += E[i - 1]
    return T, res, E


# ----------------------------------------------------------- 記号（問い 2） -----------------------------------------------------------
NSYM = 128


def T_symbols(ms):
    """格子の波数 θ_m = 2π m / NSYM（m は整数の並び）での、厳密な T の記号と、T₄・T₆。κ₁・κ₂ は、ライブラリの周期の CCD の行列（巡回）の 1 行目から（厳密）。"""
    from basilisk_cupy.discretization.ccd import ccd_matrices
    D1, D2 = ccd_matrices(NSYM, 1.0, "periodic", "periodic")[:2]
    k = np.arange(NSYM)
    ms = np.atleast_1d(np.asarray(ms, int))
    theta = 2 * np.pi * ms / NSYM
    k1 = np.array([float((D1[0, :] @ np.exp(1j * th * k)).imag) for th in theta])
    k2 = np.array([float((-(D2[0, :] @ np.exp(1j * th * k))).real) for th in theta])
    ex = (theta / 2) / np.sin(theta / 2)
    t4 = 1.0 + k2 / 24.0
    t6 = 15.0 / 8.0 - (7.0 / 16.0) * k1 / np.tan(theta / 2) - k2 / 32.0
    return theta, ex, t4, t6


# ----------------------------------------------------------- 道具の行 -----------------------------------------------------------
def tools():
    ok = {}
    e = {}
    for n in (128, 256):
        Dy, Gy, Hc, Hv = sbp_ops(n, "sbp42")
        e[n] = (project(n, Dy, Gy, Hc, Hv)["max"], WS.project(n, "sbp42")["max"])
    s42 = slope(e[128][0], e[256][0])
    ok["T1"] = all(abs(a - b) <= 1e-10 * b for a, b in e.values()) and abs(s42 - 2.97) <= 0.05
    print("(T1) 陽的な 4 次の対：この台本の模型 %.4e・%.4e、壁の文書の台本 %.4e・%.4e、傾き %.2f  %s" % (e[128][0], e[256][0], e[128][1], e[256][1], s42, "当たり" if ok["T1"] else "外れ"))
    n = 64
    T = T_lib(n)
    Hc, Hv = weights(n, T)
    xv = np.arange(n + 1) / n
    Dfull, Dy, Gy = operators(n, T, Hc, Hv)
    pr = project(n, Dy, Gy, Hc, Hv)
    ok["T2"] = (abs(T.sum(axis=1) - 1).max() <= 1e-10 and abs(T @ xv - xv).max() <= 1e-10 and Hv.min() > 0 and Hc.min() > 0
                and pr["div"] <= 1e-10 and pr["idem"] <= 1e-10 and pr["norm_ratio"] <= 1 + 1e-10)
    print("(T2) (L)：行の和 − 1 = %.1e、T x − x = %.1e、H_v/h の範囲 %.3f〜%.3f、H_c/h − 1 = %.1e｜射影：発散 %.1e、冪等 %.1e、ノルムの比 %.6f  %s"
          % (abs(T.sum(axis=1) - 1).max(), abs(T @ xv - xv).max(), Hv.min() * n, Hv.max() * n, abs(Hc * n - 1).max(), pr["div"], pr["idem"], pr["norm_ratio"], "当たり" if ok["T2"] else "外れ"))
    th1, ex, t4, t6 = T_symbols([1])
    r4 = float((t4 / ex - 1)[0] / th1[0] ** 4)
    tha, exa, t4a, t6a = T_symbols(np.arange(1, NSYM // 2 + 1))
    ok["T3"] = abs(r4 / (-7.0 / 5760.0) - 1) <= 0.01 and t4a.min() > 0 and t6a.min() > 0
    print("(T3) 記号：T₄ の相対の誤差 ÷ θ⁴ = %.6e（−7/5760 = %.6e）。T₄ の最小 %.3f、T₆ の最小 %.3f（(0, π]）  %s" % (r4, -7.0 / 5760.0, t4a.min(), t6a.min(), "当たり" if ok["T3"] else "外れ"))
    e21 = [project(n_, *sbp_ops(n_, "sbp21"))["max"] for n_ in (128, 256)]
    s21 = slope(e21[0], e21[1])
    ok["S1 感度"] = abs(s21 - 2.0) <= 0.1 and s42 - s21 >= 0.5
    print("(S1 感度) 2 次の対の傾き %.2f、4 次の対の傾き %.2f  %s" % (s21, s42, "当たり" if ok["S1 感度"] else "外れ"))
    # ---- M0：型ごとの最小の組
    for name, make in ((TYPES[0], lambda n_: (T_lib(n_), 0.0)), (TYPES[1], lambda n_: remake(n_)[:2])):
        errs = []
        for n_ in (64, 128, 256):
            T, res = make(n_)
            Hc, Hv = weights(n_, T)
            if Hc.min() <= 0 or Hv.min() <= 0:
                print("(M0) %s：N = %d で重みが正でない（H_c 最小 %.3e、H_v 最小 %.3e）" % (name, n_, Hc.min() * n_, Hv.min() * n_))
                errs.append(float("nan"))
                continue
            Dfull, Dy, Gy = operators(n_, T, Hc, Hv)
            pr = project(n_, Dy, Gy, Hc, Hv)
            errs.append(pr["max"])
            if n_ == 64:
                pol = poly_rows(n_, T, Hc, Hv)
                cs, rm, colv = col_moment_sum(n_, T)
                xv = np.arange(n_ + 1) / n_
                shift = float(((T @ xv - xv) * n_)[: n_ // 2].sum())
                print("(M0) %s（N = 64）：式の残差 %.1e｜k 次式への端の誤差 ÷ h^{k−1}（D／G）：k=1 %.1e／%.1e、k=2 %.2e／%.2e、k=3 %.2e／%.2e"
                      % (name, res, pol[1][0], pol[1][1], pol[2][0], pol[2][1], pol[3][0], pol[3][1]))
                print("      列の 1 次のモーメントの片端の和 %.6f、行の 1 次のモーメントの最大 %.2e、Σ(X − x)/h（片端）%.6f、H_c/h %.4f〜%.4f、H_v/h %.4f〜%.4f、射影：発散 %.1e・ノルムの比 %.6f"
                      % (cs, rm, shift, Hc.min() * n_, Hc.max() * n_, Hv.min() * n_, Hv.max() * n_, pr["div"], pr["norm_ratio"]))
        if all(np.isfinite(errs)):
            print("(M0) %s：射影の模型の最大の誤差 %s、傾き %.2f・%.2f" % (name, "・".join("%.3e" % v for v in errs), slope(errs[0], errs[1]), slope(errs[1], errs[2])))
    thm, exm, t4m, t6m = T_symbols([8, 4, 2, 1])
    for i in range(4):
        print("(M0) 記号 θ = %.4f：T₄ の相対の誤差 ÷ θ⁴ = %.4e、T₆ の相対の誤差 ÷ θ⁶ = %.4e" % (thm[i], (t4m[i] / exm[i] - 1) / thm[i] ** 4, (t6m[i] / exm[i] - 1) / thm[i] ** 6))
    ok["M0"] = True
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


def main():
    res = {}
    good = True
    for n in (64, 128):
        T = T_lib(n)
        cs, rm, _ = col_moment_sum(n, T)
        hit = abs(cs + 1.0 / 12.0) <= 1e-8 and rm <= 1e-10
        good &= hit
        print("W0 N = %d：列の 1 次のモーメントの片端の和 %.10f（−1/12 = %.10f）、行の 1 次のモーメントの最大 %.1e  %s" % (n, cs, -1.0 / 12.0, rm, "当たり" if hit else "外れ"))
    res[[k for k in PRED if k.startswith("W0")][0]] = bool(good)
    out = {}
    for name, make in ((TYPES[0], lambda n_: (T_lib(n_), 0.0)), (TYPES[1], lambda n_: remake(n_)[:2])):
        rows = []
        for n in (256, 512, 1024):
            T, rs = make(n)
            Hc, Hv = weights(n, T)
            pos = bool(Hc.min() > 0 and Hv.min() > 0)
            xv = np.arange(n + 1) / n
            shift = float(((T @ xv - xv) * n)[: n // 2].sum())
            pr = project(n, *operators(n, T, Hc, Hv)[1:], Hc, Hv) if pos else {"max": float("nan"), "div": float("nan"), "norm_ratio": float("nan")}
            rows.append((n, rs, pos, shift, pr["max"], pr["div"], pr["norm_ratio"], Hc.min() * n, Hv.min() * n))
        sl = [slope(rows[i][4], rows[i + 1][4]) for i in range(2)]
        out[name] = (rows, sl)
        print("%s：最大の誤差 %s（傾き %.2f・%.2f）｜式の残差 %s｜重みが正 %s｜Σ(X − x)/h %s｜発散 %s｜ノルムの比 %s｜H_c/h・H_v/h の最小 %s"
              % (name, "・".join("%.3e" % r[4] for r in rows), sl[0], sl[1], "・".join("%.0e" % r[1] for r in rows), "・".join(str(r[2]) for r in rows),
                 "・".join("%.6f" % r[3] for r in rows), "・".join("%.0e" % r[5] for r in rows), "・".join("%.6f" % r[6] for r in rows),
                 "・".join("%.3f／%.3f" % (r[7], r[8]) for r in rows)))
    rL, sL = out[TYPES[0]]
    res[[k for k in PRED if k.startswith("W1")][0]] = bool(all(1.8 <= v <= 2.2 for v in sL) and all(r[5] <= 1e-10 and r[6] <= 1 + 1e-10 for r in rL))
    rR, sR = out[TYPES[1]]
    res[[k for k in PRED if k.startswith("W2")][0]] = bool(all(2.6 <= v <= 3.4 for v in sR) and all(r[1] <= 1e-10 and r[2] and abs(r[3] - 1.0 / 24.0) <= 1e-8 for r in rR[1:]))
    return res


if __name__ == "__main__":
    entry8(tools, main, {}, PRED, TOOLS, __file__)
