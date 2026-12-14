"""#482 順 95：打ち切った逆行列（#510：広い陽的な式）は、CCD のブロックの作用素に広げられるか ―― 逆の減衰の率と、打ち切りの幅。門つき（`_template.entry6`）。
**方式：CCD〔結合〕＝ライブラリの Chu・Fan の系。ライブラリのコードは、呼ぶだけ。GPU での実測は無い（式と、小さい行列）。新しい方式の候補は出さない。未監修。**

読んだコード（本文は #518 の 56 節）
  `basilisk_cupy/discretization/ccd.py` 48〜49 行、`ccd_matrices` 84〜123 行（周期の内部の式 98〜115 行。返す `D1`・`D2` は、2n × 2n のブロックの 3 重対角 M の逆に右辺を掛けた、密な行列）。
    **分岐：周期でない時の壁の行（116〜118 行）は前提の外**。
  `design/482_18_compact_solve_algorithm.md`（PR #510 の枝。頭の 0 節の 2・3・6）：G1 の壁の向きの 5 重対角 `A` の逆は、1 セルごとに 0.0947 倍。誤差 `0.13 ρ^w`、w = 12 で 7e-14。
    輸送の面の値の 3 重対角 `(¼, 1, ¼)` は 0.268 で、「直接法と費用が同じ程度」。

式（56.1 節）
  CCD の `D1`・`D2` の記号の分母は `Q = 23 + 20c + 2c²`（49.2 節）。`z = e^{iθ}` で `2z²Q = z⁴ + 20z³ + 48z² + 20z + 1`。根は `z + 1/z = 2c*`、`c* = −5 ± (3/2)√6`：
  `c* = −1.3258` から **`r₁ = 0.4553`**（と 1/r₁）、`c* = −8.6742` から `r₂ = 0.0578`（と 1/r₂）。
  `D1`・`D2` の成分は、対角から k セルで `r₁^k` の程度：**1 セルごとに 0.4553 倍**。幅 w で打ち切った式の記号の誤差は `C r₁^w`。
  比べ：3 重対角の `(α, 1, α)` の逆は `r = (1 − √(1 − 4α²))/(2α)`：α = 1/4（同じ点の 4 次の Padé の 1 階）で 0.2679、α = 1/22（G1 の `T`）で 0.0455、α = 1/10（Padé の粘性）で 0.1010。

実行（1 回の起動に 1 種類）
  `--tools`
    (T1) 多項式 `z⁴ + 20z³ + 48z² + 20z + 1` の数値の根の、絶対値が 1 より小さい 2 つが、閉じた式の r₁・r₂ と一致（1e-12）。
    (S1 感度) 減衰の率の物差し：巡回の 3 重対角 `(¼, 1, ¼)`（n = 128）の逆の、対角から 10〜20 セルの隣どうしの比が 0.2679 ± 1 %。
  `--read`：見込みは PRED。

実行の記録
  `--tools`（コミット c181e44）：(T1) 根 0.057835・0.455332、差 1.1e-16 ｜ (S1 感度) 0.2679〜0.2679。全て当たり。
  `--read`（コミット c181e44。見込み 2 本とも当たり）
    G1 隣どうしの比（k = 10..20）：h·D1 0.4553〜0.4553、h²·D2 0.4553〜0.4553。k = 20 の成分 2.4e-7・3.5e-7。
    G2 h·D1：e(8)・e(16)・e(24) = 1.64e-3・3.03e-6・5.59e-9（比 541・541）、e ≤ 1e-6 の最小の w = 18、≤ 1e-12 の最小の w = 35、e(12) = 7.04e-5。
       h²·D2：7.75e-4・1.43e-6・2.65e-9（比 541・541）、w = 17・35、e(12) = 3.33e-5。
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

N = 128
CSTAR = (-5.0 + 1.5 * math.sqrt(6.0), -5.0 - 1.5 * math.sqrt(6.0))
R1 = -CSTAR[0] - math.sqrt(CSTAR[0] ** 2 - 1.0)
R2 = -CSTAR[1] - math.sqrt(CSTAR[1] ** 2 - 1.0)

TOOLS = {
    "T1": {"長さ": "該当しない：多項式の根"},
    "S1 感度": {"長さ": "該当しない：行列の成分（n = 128、対角から 10〜20 セル）"},
}

PRED = {
    "G1 CCD の D1・D2 の成分は、1 セルごとに 0.4553 倍で減る": {
        "線": "ライブラリの周期の `D1`・`D2`（n = 128）の 1 行で、対角から k = 10..20 セルの成分の、隣どうしの大きさの比が、全て `r₁ = 0.4553` の ± 1 % 以内",
        "見積もり": "記号の分母 Q の根のうち、単位円に最も近い物。もう 1 つの根 0.0578 の寄与は、k = 10 で (0.0578/0.4553)^10 = 1e-9",
        "感度": "S1 感度",
        "時刻": "該当しない",
        "退化": "成分が 0 の所（`D1` の対角）は使わない：k ≥ 10 だけ",
        "床": 1e8,       # 最小の読む量：h·D1 の k = 20 の成分（0.4553^20 = 1.5e-7 の程度）÷ 逆行列の丸め（1e-15）
    },
    "G2 幅 w で打ち切った式の誤差は r₁^w の程度で、#510 の幅の約 3 倍が要る": {
        "線": "ライブラリの `h·D1`・`h²·D2` を、対角から ±w セルで切った行列の、切った分の行の絶対値の和 ÷ 行の絶対値の和（＝最大ノルムでの相対の誤差の上限）e(w) について："
              "(i) e(8)/e(16) と e(16)/e(24) が `r₁^{−8} = 542` の 1/2〜2 倍。(ii) e(w) ≤ 1e-6 になる最小の w が 14〜22、≤ 1e-12 になる最小の w が 30〜42",
        "見積もり": "切った分の和 ≈ 2C r₁^{w+1}/(1 − r₁)。C を 0.3〜3 と見て、1e-6：ln(1e-6/C)/ln r₁ = 16〜19、1e-12：33〜37。#510 の `A`（0.0947）は、同じ誤差に w = 12",
        "感度": "S1 感度",
        "時刻": "該当しない",
        "退化": "e(w) が 1e-14 より小さい w は読まない",
        "床": 1e2,       # 最小の読む量：e の線 1e-12 ÷ 丸め 1e-14
    },
}


def lib():
    from basilisk_cupy.discretization.ccd import ccd_matrices
    h = 1.0 / N
    D1, D2 = ccd_matrices(N, h, "periodic", "periodic")[:2]
    return h * D1, h * h * D2


def ratios(row, i, ks=range(10, 20)):
    n = row.size
    return [abs(row[(i + k + 1) % n]) / abs(row[(i + k) % n]) for k in ks]


def trunc_err(D, w):
    n = D.shape[0]
    i = n // 2
    row = np.abs(D[i])
    d = np.minimum((np.arange(n) - i) % n, (i - np.arange(n)) % n)
    return float(row[d > w].sum() / row.sum())


def tools():
    ok = {}
    z = np.roots([1.0, 20.0, 48.0, 20.0, 1.0])
    small = sorted(abs(v) for v in z if abs(v) < 1.0)
    t1 = max(abs(small[0] - R2), abs(small[1] - R1))
    ok["T1"] = len(small) == 2 and t1 <= 1e-12
    print("(T1) 根の絶対値（1 より小さい 2 つ）%.6f・%.6f、閉じた式 r₂ = %.6f・r₁ = %.6f、差 %.1e  %s" % (small[0], small[1], R2, R1, t1, "当たり" if ok["T1"] else "外れ"))
    A = np.zeros((N, N))
    for i in range(N):
        A[i, i] = 1.0
        A[i, (i - 1) % N] = A[i, (i + 1) % N] = 0.25
    T = np.linalg.inv(A)
    rs = ratios(T[N // 2], N // 2)
    want = 2.0 - math.sqrt(3.0)
    ok["S1 感度"] = all(abs(v / want - 1.0) <= 0.01 for v in rs)
    print("(S1 感度) (¼, 1, ¼) の逆の比 %.4f〜%.4f（式 %.4f）  %s" % (min(rs), max(rs), want, "当たり" if ok["S1 感度"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


def main():
    res = {}
    D1, D2 = lib()
    i = N // 2
    r1 = ratios(D1[i], i)
    r2 = ratios(D2[i], i)
    okG1 = all(abs(v / R1 - 1.0) <= 0.01 for v in r1 + r2)
    print("G1 隣どうしの比（k = 10..20）：h·D1 %.4f〜%.4f、h²·D2 %.4f〜%.4f（式 r₁ = %.4f）｜ k = 20 の成分 %.1e・%.1e  %s"
          % (min(r1), max(r1), min(r2), max(r2), R1, abs(D1[i, (i + 20) % N]), abs(D2[i, (i + 20) % N]), "当たり" if okG1 else "外れ"))
    res["G1 CCD の D1・D2 の成分は、1 セルごとに 0.4553 倍で減る"] = okG1
    okG2 = True
    for nm, D in (("h·D1", D1), ("h²·D2", D2)):
        e = {w: trunc_err(D, w) for w in range(1, 61)}
        q1, q2 = e[8] / e[16], e[16] / e[24]
        w6 = min(w for w in e if e[w] <= 1e-6)
        w12 = min(w for w in e if e[w] <= 1e-12)
        hit = all(R1 ** -8 / 2 <= q <= R1 ** -8 * 2 for q in (q1, q2)) and 14 <= w6 <= 22 and 30 <= w12 <= 42
        okG2 = okG2 and hit
        print("G2 %s：e(8)・e(16)・e(24) = %.2e・%.2e・%.2e（比 %.0f・%.0f、式 %.0f）｜ e ≤ 1e-6 の最小の w = %d、≤ 1e-12 の最小の w = %d ｜ e(12) = %.2e  %s"
              % (nm, e[8], e[16], e[24], q1, q2, R1 ** -8, w6, w12, e[12], "当たり" if hit else "外れ"))
    res["G2 幅 w で打ち切った式の誤差は r₁^w の程度で、#510 の幅の約 3 倍が要る"] = okG2
    return res


if __name__ == "__main__":
    entry6(tools, main, {}, PRED, TOOLS, __file__)
