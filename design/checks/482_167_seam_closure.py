"""#482 順 167（B の 7534486740。ユーザーの指示その 98 の条件つきの承認。行：G2・G7 → CCD）：条件 (I) を満たす、CCD から導いた輸送の閉じ方は、在るか。#518 の 135 節。門つき（`_template.entry12`）。
**方式（同一性）**：76.1 節の輸送の端の値（原始関数に CCD の 1 階：**CCD から導いた作用素**。結合の系は、ノート 111 の 0 節の Chu・Fan の 3 点・6 次の系）を、1 本の線の上で、
  純相の中の 2 か所（帯の縁）で切った時の、面の値の作り方。**ここで流すのは、記号から作った行列の、小さい線形代数だけ**（線 1 本・一様な流束・制御体積 n 個）。流れの解き手・模型・試作は、流さない。
  端の閉じ方の係数を磨く事・候補を並べて比べる事は、していない（在る・無いの判定に要る、1 つの構成と、その性質の確かめだけ）。
置き方（135.1 節）：線の上の制御体積 i = 0〜n − 1（値 ũ_i）、内部の面 j = 0〜n − 2（制御体積 j と j + 1 の間）、流束 F > 0（一様）。`δ_j = ũ_{j+1} − ũ_j`、`μ_j = ½(ũ_j + ũ_{j+1})`。
  定数に対して厳密な面の値は、`û = μ + Kδ`（K：面 × 面の行列）と書ける。入る側の繋ぎ目の面の値は g（帯から渡された値）、出る側は ŵ。
  条件 (I)（132.2 節）⇔ 全ての ũ で **`δᵀKδ + ½(ŵ − ũ_{n−1})² ≤ 0`**（補題 167-1）。
  構成（命題 167-2）：K ＝ 周期の線の上の、CCD から導いた面の値の行列 `K_per`（歪対称の巡回行列）の、内部の面の小行列。ŵ ＝ ũ_{n−1}（提供側の値）。
    ＝ 内部の値を、切り口の外へ、端の制御体積の値のまま延ばして、CCD から導いた面の値を作るのと同じ。
道具の行（`--tools`）
  (K1) 記号の既知の答え：周期の線の上の、滑らかな関数のセルの平均から作った面の値の誤差が、格子を 2 倍にすると 64 倍の近く（6 次）：N = 16 → 32 → 64 の比 2 つが [50, 80]。
  (K2) 小行列の歪対称：`‖K + Kᵀ‖` の最大の成分 ≤ 1e-13（n = 24・延ばしの長さ 0 と 40 の両方）。
  (K3) 恒等式：乱数の ũ・g（200 組）で、`Σ ũ_i(入る値 − 出る値) − [½g² − ½ŵ²] + ½(g − ũ_0)²` ≤ 1e-12（＝ (I) が、等号つきで成り立つ）。
  (K4) 既知の違反 1（補題 167-3 の向き）：出る側の面の値を、1 次式に対して厳密な外挿 `(3ũ_{n−1} − ũ_{n−2})/2` に替えると、(I) の左辺 − 右辺（g = ũ_0）＝ `⅛(ũ_{n−1} − ũ_{n−2})²`（式との差 ≤ 1e-12、値 > 0）。
  (K5) 既知の違反 2（定理 167-4 の向き）：内部が 4 次の中心の式・端の面が 2 点の平均（全ての面が 1 次式に対して厳密）の時、K の対称な部分の最大の固有値が `1/24`（式との差 ≤ 1e-12：正＝(I) を破る）。
       同じ 4 次の式を、対を落として切った形（歪対称の小行列）では、0（≤ 1e-13）。
  (S1 感度) 物差しが、歪対称でない K を見る：K に `1e-3 × 対称な乱数` を足すと、(K3) の量が 1e-6 を超える。
見込み：下の PRED（命題からの堅い行 1 本）。次数・大きさの見込みは、置かない（測るだけの行）。
"""
from __future__ import annotations

import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry12  # noqa: E402


def kappa1(theta):
    """CCD（Chu・Fan の 3 点・6 次の結合の系）の 1 階の記号 κ₁(θ)（h = 1。`f′ の記号 = i κ₁`）。2 × 2 の連立を、波数ごとに解く。"""
    th = np.atleast_1d(np.asarray(theta, float))
    out = np.empty_like(th)
    for m, t in enumerate(th):
        s, c = math.sin(t), math.cos(t)
        A = np.array([[1.0 + 0.875 * c, -(2j * s) / 16.0], [(9.0 / 8.0) * (2j * s), 1.0 - 0.25 * c]])
        rhs = np.array([(15.0 / 16.0) * (2j * s), 3.0 * (2.0 * c - 2.0)])
        out[m] = (np.linalg.solve(A, rhs)[0] / 1j).real
    return out


def k_per(M):
    """周期の線（面 M 個）の上の、`r = û − μ = K δ` の行列 K（巡回・実・歪対称）。記号 `K̂(θ) = [κ₁/(2 sin(θ/2)) − cos(θ/2)]/(2i sin(θ/2))`、`K̂(0) = 0`。"""
    th = 2.0 * math.pi * np.arange(M) / M
    kh = np.zeros(M, complex)
    s2 = np.sin(th[1:] / 2.0)
    kh[1:] = (kappa1(th[1:]) / (2.0 * s2) - np.cos(th[1:] / 2.0)) / (2j * s2)
    k = np.fft.ifft(kh)
    assert float(np.abs(k.imag).max()) < 1e-12
    k = k.real
    idx = (np.arange(M)[:, None] - np.arange(M)[None, :]) % M
    return k[idx], k


def k_cut(n, pad=40):
    """切った線（制御体積 n 個・内部の面 n − 1 個）の K：周期の線（面 n − 1 + pad 個）の K の、内部の面の小行列。"""
    return k_per(n - 1 + pad)[0][: n - 1, : n - 1]


def k_4th(n, drop=True):
    """4 次の中心の式 `r_f = (δ_{f−1} − δ_{f+1})/12`。drop = True：対を落として切った形（歪対称の小行列）。False：端の面 2 つずつを 2 点の平均（r = 0）にした形（全ての面が 1 次式に厳密）。"""
    m = n - 1
    K = np.zeros((m, m))
    for f in range(m):
        if not drop and (f < 1 or f > m - 2):
            continue
        if f - 1 >= 0:
            K[f, f - 1] = 1.0 / 12.0
        if f + 1 < m:
            K[f, f + 1] = -1.0 / 12.0
    return K


def lhs_minus_rhs(u, g, K, w=None):
    """(I) の左辺 − 右辺（F = 1）。面の値：入る側 g、内部 `μ + Kδ`、出る側 w（省けば、端の制御体積の値）。"""
    d = np.diff(u)
    uh = 0.5 * (u[:-1] + u[1:]) + K @ d
    w = u[-1] if w is None else w
    fin = np.concatenate(([g], uh))
    fout = np.concatenate((uh, [w]))
    return float(u @ (fin - fout) - (0.5 * g * g - 0.5 * w * w))


def per_err(N):
    """周期の線（[0, 1]・N 個）：`u = sin(2πx + 0.3) + 0.5 cos(4πx)` のセルの平均から作った面の値の、誤差の最大。"""
    x = np.arange(N + 1) / N
    P = lambda t: -np.cos(2 * math.pi * t + 0.3) / (2 * math.pi) + 0.5 * np.sin(4 * math.pi * t) / (4 * math.pi)   # noqa: E731
    ub = (P(x[1:]) - P(x[:-1])) * N
    K = k_per(N)[0]
    d = np.roll(ub, -1) - ub                                                      # 面 j：セル j と j + 1 の間
    uh = 0.5 * (ub + np.roll(ub, -1)) + K @ d
    xf = x[1:]
    ex = np.sin(2 * math.pi * xf + 0.3) + 0.5 * np.cos(4 * math.pi * xf)
    return float(np.abs(uh - ex).max())


TOOLS = {
    "K1": {"長さ": "該当しない：周期の線 N = 16・32・64"},
    "K2": {"長さ": "該当しない：n = 24"},
    "K3": {"長さ": "該当しない：n = 24、乱数 200 組"},
    "K4": {"長さ": "該当しない：n = 24、乱数 200 組"},
    "K5": {"長さ": "該当しない：n = 24"},
    "S1 感度": {"長さ": "該当しない：n = 24、乱数 200 組"},
}

TY = "切った線 1 本（一様な流束・制御体積 n 個）の上の、面の値の行列の線形代数"
FIX = {"線": "1 本（1 次元）", "流束": "一様（F = 1）", "面の値": "内部：μ + Kδ（K：周期の線の CCD から導いた行列の小行列）。入る側：与えた値 g。出る側：端の制御体積の値", "乱数": "ũ・g とも標準正規・200 組"}

PRED = {
    "P0（命題 167-2：証明）構成（歪対称の小行列 + 出る側は端の制御体積の値）は、条件 (I) を、等号つきで満たす：`左辺 − 右辺 = −½(g − ũ_0)²`": {
        "線": "n = 8・24・96 × 延ばしの長さ 0・4・40 の 9 組 × 乱数 200 組：`|左辺 − 右辺 + ½(g − ũ_0)²|` ≤ 1e-11",
        "見積もり": "135.1 節の証明（補題 167-1 の式で、K が歪対称なら `δᵀKδ = 0`。歪対称の巡回行列の、主な小行列は歪対称）",
        "感度": "S1 感度",
        "時刻": "該当しない：1 つの時刻の、2 次の量の恒等式",
        "退化": "無い",
        "床": 1e2,
        "型": [TY],
        "固定": FIX,
        "軸": {"制御体積の数": [8, 24, 96], "延ばしの長さ": [0, 4, 40]},
        "最小": {TY: "該当しない：数え上げ・見積もりではなく、命題（証明）"},
        "参照": "無い：2 つの式の差（参照の解を使わない）",
        "切り方": "無い：全ての制御体積・全ての面で読む（切らない）",
    },
}


def tools():
    ok = {}
    e = [per_err(N) for N in (16, 32, 64)]
    r = [e[0] / e[1], e[1] / e[2]]
    ok["K1"] = all(50.0 <= x <= 80.0 for x in r)
    print("(K1) 周期の線：面の値の誤差 %s｜比 %s（6 次なら 64）  %s" % ("・".join("%.3e" % x for x in e), "・".join("%.1f" % x for x in r), "当たり" if ok["K1"] else "外れ"))
    n = 24
    sk = max(float(np.abs(k_cut(n, p) + k_cut(n, p).T).max()) for p in (0, 40))
    ok["K2"] = sk <= 1e-13
    print("(K2) 小行列の歪対称：`K + Kᵀ` の最大の成分（延ばし 0・40）%.1e  %s" % (sk, "当たり" if ok["K2"] else "外れ"))
    K = k_cut(n)
    rng = np.random.default_rng(3)
    w3, w4, v4, s1 = 0.0, 0.0, 0.0, 0.0
    Sy = rng.standard_normal((n - 1, n - 1))
    Kbad = K + 1e-3 * (Sy + Sy.T)
    for _ in range(200):
        u, g = rng.standard_normal(n), float(rng.standard_normal())
        w3 = max(w3, abs(lhs_minus_rhs(u, g, K) + 0.5 * (g - u[0]) ** 2))
        ext = 1.5 * u[-1] - 0.5 * u[-2]
        val = lhs_minus_rhs(u, u[0], K, w=ext)
        w4 = max(w4, abs(val - 0.125 * (u[-1] - u[-2]) ** 2))
        v4 = max(v4, val)
        s1 = max(s1, abs(lhs_minus_rhs(u, g, Kbad) + 0.5 * (g - u[0]) ** 2))
    ok["K3"] = w3 <= 1e-12
    print("(K3) 恒等式：`左辺 − 右辺 + ½(g − ũ_0)²` の最大（乱数 200 組）%.1e  %s" % (w3, "当たり" if ok["K3"] else "外れ"))
    ok["K4"] = w4 <= 1e-12 and v4 > 0
    print("(K4) 既知の違反 1：出る側を 1 次式に厳密な外挿に替えた時、左辺 − 右辺 − `⅛(ũ_{n−1} − ũ_{n−2})²` の最大 %.1e、左辺 − 右辺 の最大 %+.3e（正）  %s" % (w4, v4, "当たり" if ok["K4"] else "外れ"))
    ev = float(np.linalg.eigvalsh(0.5 * (k_4th(n, False) + k_4th(n, False).T)).max())
    ev0 = float(np.abs(np.linalg.eigvalsh(0.5 * (k_4th(n, True) + k_4th(n, True).T))).max())
    ok["K5"] = abs(ev - 1.0 / 24.0) <= 1e-12 and ev0 <= 1e-13
    print("(K5) 既知の違反 2：4 次の中心の式 + 端の面は 2 点の平均：K の対称な部分の最大の固有値 %.6f（式 1/24 = %.6f）。対を落として切った形：%.1e  %s"
          % (ev, 1.0 / 24.0, ev0, "当たり" if ok["K5"] else "外れ"))
    ok["S1 感度"] = s1 > 1e-6
    print("(S1 感度) 歪対称でない K（対称な乱数 × 1e-3 を足す）：(K3) の量の最大 %.1e（物差しが見る）  %s" % (s1, "当たり" if ok["S1 感度"] else "外れ"))
    return ok


def main():
    keys = list(PRED)
    rng = np.random.default_rng(11)
    worst = 0.0
    for n in (8, 24, 96):
        for pad in (0, 4, 40):
            K = k_cut(n, pad)
            w = 0.0
            for _ in range(200):
                u, g = rng.standard_normal(n), float(rng.standard_normal())
                w = max(w, abs(lhs_minus_rhs(u, g, K) + 0.5 * (g - u[0]) ** 2))
            worst = max(worst, w)
            print("    n = %-3d・延ばし %-2d：`|左辺 − 右辺 + ½(g − ũ_0)²|` の最大 %.1e" % (n, pad, w), flush=True)
    res = {keys[0]: worst <= 1e-11}
    print("P0：構成は、条件 (I) を等号つきで満たす  %s" % ("当たり" if res[keys[0]] else "外れ"))
    return res


def cut_err(n, pad=40):
    """切った線（[0, 1] を n 個）：`u = sin(2πx + 0.3) + 0.5 cos(4πx)` のセルの平均（厳密）から、構成の面の値を作る。返す：(面ごとの誤差〔内部の面 n − 1 個〕, 面ごとの h u′, 行ごとの打ち切りの誤差)。"""
    x = np.arange(n + 1) / n
    h = 1.0 / n
    P = lambda t: -np.cos(2 * math.pi * t + 0.3) / (2 * math.pi) + 0.5 * np.sin(4 * math.pi * t) / (4 * math.pi)   # noqa: E731
    U = lambda t: np.sin(2 * math.pi * t + 0.3) + 0.5 * np.cos(4 * math.pi * t)                                    # noqa: E731
    dU = lambda t: 2 * math.pi * np.cos(2 * math.pi * t + 0.3) - 2 * math.pi * np.sin(4 * math.pi * t)             # noqa: E731
    ub = (P(x[1:]) - P(x[:-1])) / h
    uh = 0.5 * (ub[:-1] + ub[1:]) + k_cut(n, pad) @ np.diff(ub)
    xf = x[1:-1]
    err = uh - U(xf)
    fin = np.concatenate(([U(x[0])], uh))                                         # 入る側：厳密な値を渡した時
    fout = np.concatenate((uh, [ub[-1]]))                                         # 出る側：端の制御体積の値
    trunc = (fout - fin) / h - (U(x[1:]) - U(x[:-1])) / h                         # 行ごと：流束の差 ÷ h − u′ のセルの平均
    return err, h * dU(xf), trunc


def measure_acc():
    """測るだけ（見込みは置いていない。135.3 節）：構成（定数の延ばし + CCD から導いた面の値・出る側は端の制御体積の値）の、
    (1) 係数 `γ_k = K_per[f, f − k]` と、隣との比。`Γ_d = Σ_{k > d} γ_k`（端から d 個目の面の、1 次式に対する誤差 ÷ h の、式の値）。
    (2) 面の値の誤差 ÷ (h u′)：入る側の端から d 個目の面（d = 0〜11）。n = 64・128。並べる物：`−Γ_d`。
    (3) 端から離れた面（両方の端から n/4 以上）の誤差の最大：n = 32・64・128・256 と、その比。
    (4) 行ごとの打ち切りの誤差（流束の差 ÷ h − u′ の平均）：入る側の端から 6 行、出る側の端から 3 行（n = 128）。
    (5) 延ばしの長さ（周期の線の余り）を 0・4・40 にした時の、離れた面の誤差の最大（n = 128）。"""
    K, k = k_per(512)
    print("(1) `γ_k`（k = 1〜10）%s" % "・".join("%+.3e" % k[j] for j in range(1, 11)))
    print("    隣との比 `γ_{k+1}/γ_k` %s｜`Γ_d`（d = 0〜8）%s" % ("・".join("%+.4f" % (k[j + 1] / k[j]) for j in range(1, 10)), "・".join("%+.3e" % float(k[d + 1:256].sum()) for d in range(9))))
    for n in (64, 128):
        err, hdu, _t = cut_err(n)
        print("(2) n = %d：入る側の端から d 個目の面の `誤差 ÷ (h u′)`（d = 0〜11）%s" % (n, "・".join("%+.3e" % (err[d] / hdu[d]) for d in range(12))))
    es = []
    for n in (32, 64, 128, 256):
        err, _h, _t = cut_err(n)
        es.append(float(np.abs(err[n // 4: n - 1 - n // 4]).max()))
    print("(3) 両方の端から n/4 以上離れた面の誤差の最大（n = 32・64・128・256）%s｜比 %s" % ("・".join("%.3e" % x for x in es), "・".join("%.1f" % (es[i] / es[i + 1]) for i in range(3))))
    _e, _h, tr = cut_err(128)
    print("(4) n = 128：行ごとの打ち切りの誤差：入る側から 6 行 %s｜出る側から 3 行（端が最後）%s" % ("・".join("%+.3e" % x for x in tr[:6]), "・".join("%+.3e" % x for x in tr[-3:])))
    row = []
    for pad in (0, 4, 40):
        err, _h, _t = cut_err(128, pad)
        row.append(float(np.abs(err[32:95]).max()))
    print("(5) n = 128：延ばしの長さ 0・4・40 の時の、離れた面の誤差の最大 %s" % "・".join("%.3e" % x for x in row), flush=True)


if __name__ == "__main__":
    entry12(tools, main, {"acc": measure_acc}, PRED, TOOLS, __file__)
