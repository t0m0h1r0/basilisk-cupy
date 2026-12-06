"""#482 順 125 の続き（B 7463296612。行：G2・G7）：基準（P1c × KA1）の模型で、`C × 密度比 ≲ 1` まで刻みを細かくした時に、残り (γ) の比が 4 に戻るか。#518 の 88.3 節。門つき（`_template.entry10`）。
模型：順 53・54・57 の T2 の配置の格子の模型（`482_57_switch_time.py` の `L57`：斜めの界面 (1, 2)・運ぶ速度 (1, 0.37)・粘度は一様・時間の段は P1c）。**D の小さい模型で、試作ではない。CCD ではない。**
「残り (γ)」の読み方（#514 の 9.4 節・#518 の 80.3 節のまま）：輸送を「時間について細かい形」F（固定の小さい刻み δ の積。集合も δ ごと）にした時の、**P1c の逐次の差の比**（運ぶ値の時刻 (α)・集合の時刻 (β) を除いた残り）。
  記録（δ = T/(148·64)、t = T/4、重い相の内部、密度比 1000）：N = 64 で 3.53・3.49・3.63・3.57・3.80、N = 128 で 3.17・3.17・3.21・3.29・3.31（k = 0〜5）。
この台本：**δ = T/(148·256)（kf = 8）にして、刻みを τ_0 〜 τ_8 = T/(148·256) まで**（1 ステップに界面が進むセルの数 `C ≈ 1.37 N/(148·2^k)`：N = 32 で 0.30 〜 0.0012）。密度比を振る。
  `C × 密度比`（N = 32）：密度比 10 で 3.0 → 0.012、100 で 30 → 0.12、1000 で 296 → 1.2。
道具の行（`--tools`）
  (T1) 既知の答え：密度比 1・F・P1c の逐次の差の比（k = 0 → 1 → 2 → 3、N = 32、t = T/4）が [3.8, 4.2]（順 57 の T6 と同じ型）。
  (T2) δ に依らない事：密度比 1000・N = 32・a = 0・t = T/4 の F の逐次の差（k = 0〜3、重い相の内部）が、kf = 6 と kf = 8 で、相対 0.1 以内。
  (S1 感度) 次数の物差しが 1 次を見る：輸送を KA1 に替えると、密度比 1000 の比（k = 1 → 2 → 3）が 3 以下。
  (M0) 最小の組（印字）：N = 32、密度比 10、a = 0・a*、k = 0〜8。
見込み：下の PRED。**段 1（このコミット）は、既知の型の見込み G0（密度比 1）だけ。M0 の後、段 2 で、残りを足して固定する。**

実行の記録
  （流した後に書く）
"""
from __future__ import annotations

import importlib.util
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry10  # noqa: E402

_spec = importlib.util.spec_from_file_location("p57", os.path.join(_here, "482_57_switch_time.py"))
P57 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P57)
A_STAR = P57.A_STAR
KF = 8
TY = "T2 の配置の格子の模型（P1c・輸送は時間について細かい形 F）"
FIX = {"配置": "T2（界面の向き (1, 2)・運ぶ速度 (1, 0.37)）1 つ", "粘度": "一様", "時間の段": "P1c", "輸送": "F（小さい刻み T/(148·256) の積。集合も小さい刻みごと）", "帯の運ぶ値": "提供側",
       "読む時刻": "t = T/4", "格子": "N = 32"}

TOOLS = {
    "T1": {"長さ": "N = 32、k = 0〜3、t = T/4"},
    "T2": {"長さ": "N = 32、k = 0〜3、t = T/4"},
    "S1 感度": {"長さ": "N = 32、k = 1〜3、t = T/4"},
    "M0": {"長さ": "N = 32、k = 0〜8、t = T/4（印字だけ）"},
}

PRED = {
    "G0（既知の型）密度比 1 では、F・P1c の逐次の差の比は、k = 0〜8 の全てで 4 の近く": {
        "線": "N = 32・密度比 1・a = 0・t = T/4：比 `d_k/d_{k+1}`（k = 0〜6 の 7 つ。全ての面）が [3.8, 4.2]",
        "見積もり": "単相では、P1c は時間 2 次（順 57 の T6：4.00・4.00）",
        "感度": "S1 感度",
        "時刻": "t = T/4",
        "退化": "逐次の差が 1e-11 より小さい組は読まない",
        "床": "該当しない：既知の型の確かめ",
        "型": [TY],
        "固定": dict(FIX, 密度比="1", 始めの位置="a = 0"),
        "軸": {"刻み k": [0, 1, 2, 3, 4, 5, 6, 7, 8]},
        "最小": {TY: "該当しない：見積もりではなく、既知の型（単相の P1c）"},
    },
}


def run(N, ratio, a, k, mode=("F",), kf=KF):
    return P57.run(N, ratio, a, k, mode, 0.25, kf=kf)


def succ(N, ratio, a, ks, region, mode=("F",), kf=KF):
    xs = [run(N, ratio, a, k, mode, kf) for k in ks]
    reg = xs[0][1]
    mk = reg[region] if region in reg else np.ones(xs[0][0].size, bool)
    return [P57.rms(xs[i][0] - xs[i + 1][0], mk) for i in range(len(ks) - 1)]


def rat(d):
    return [d[i] / d[i + 1] if d[i + 1] > 0 else float("inf") for i in range(len(d) - 1)]


def _r(v):
    return "・".join("%.2f" % x for x in v)


def crho(N, ratio, k):
    return 1.37 * N / (148.0 * 2 ** k) * ratio


KS = tuple(range(9))


def row(N, ratio, a, nm):
    out = {}
    for reg in ("重い相の内部", "帯", "全ての面"):
        d = succ(N, ratio, a, KS, reg)
        out[reg] = (d, rat(d))
        print("N = %d・密度比 %.0f・%s・%s：比（k = 0 → … → 8）%s｜差 %.2e → %.2e" % (N, ratio, nm, reg, _r(rat(d)), d[0], d[-1]))
    print("    `C × 密度比`（k = 0 … 8）：%s" % "・".join("%.2g" % crho(N, ratio, k) for k in KS))
    return out


def tools():
    ok = {}
    d = succ(32, 1.0, 0.0, (0, 1, 2, 3), "全て")
    r = rat(d)
    ok["T1"] = all(3.8 <= x <= 4.2 for x in r)
    print("(T1) 密度比 1・F・P1c の比（k = 0〜3）%s  %s" % (_r(r), "当たり" if ok["T1"] else "外れ"))
    d6, d8 = succ(32, 1000.0, 0.0, (0, 1, 2, 3), "重い相の内部", kf=6), succ(32, 1000.0, 0.0, (0, 1, 2, 3), "重い相の内部", kf=8)
    w = max(abs(d6[i] / d8[i] - 1) for i in range(3))
    ok["T2"] = w <= 0.1
    print("(T2) 小さい刻みを T/(148·64) と T/(148·256) にした時の、F の逐次の差の比 − 1 の最大 %.3f（差：%s と %s）  %s"
          % (w, "・".join("%.3e" % x for x in d6), "・".join("%.3e" % x for x in d8), "当たり" if ok["T2"] else "外れ"))
    dk = succ(32, 1000.0, 0.0, (1, 2, 3), "全ての面", mode="KA1")
    ok["S1 感度"] = dk[0] / dk[1] <= 3.0
    print("(S1 感度) 輸送を KA1 に替えた時の比 %.2f  %s" % (dk[0] / dk[1], "当たり" if ok["S1 感度"] else "外れ"))
    for a, nm in ((0.0, "a = 0"), (A_STAR, "a*")):
        row(32, 10.0, a, nm)
    ok["M0"] = True
    return ok


def main():
    d = succ(32, 1.0, 0.0, KS, "全て")
    r = rat(d)
    hit = min(d) >= 1e-11 and all(3.8 <= x <= 4.2 for x in r)
    print("G0：密度比 1・F・P1c の比（k = 0 → … → 8）%s  %s" % (_r(r), "当たり" if hit else "外れ"))
    return {list(PRED)[0]: hit}


if __name__ == "__main__":
    entry10(tools, main, {}, PRED, TOOLS, __file__)
