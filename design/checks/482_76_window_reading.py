"""#482 順 76：G2 の時間の 1 次の誤差を、大きい収束の試験のほかに識別する方法 ―― 「セル 1 つ分の窓」の読みと、1 ステップの局所の誤差を、答えの分かっている形で確かめる。
門つき（`_template.entry3`）。模型は順 57 の `L57`（T2 に落とした模型。`design/checks/482_57_switch_time.py`）。**D の小さい模型で、試作ではない。仕様の案まで（頼まない）。未監修。**

方法（本文は #518 の 38 節）
  (窓) 細かい刻みで作った同じ状態 x(t₀) から、界面がセル 1 つ分を進む時間 T_c = T/N だけを、τ = T_c/n（n = 4・8・16・32）で進め、逐次の差 D_n = ‖x_n − x_{2n}‖ の比 D_n/D_{2n} を読む。
       窓の中の事象（セルが切れる時刻）の数は、τ に依らず同じ。始めの位相（セルの中の位置）を 3 つ以上。
  (局所) 同じ状態から、1 ステップ（τ）と 2 ステップ（τ/2 ずつ）の差 e₁(τ)。なめらかな 2 次の形では τ³（比 8）。事象を含むステップでは、そうならない。
形（輸送の記号は順 57・58 の台本）：LINa（理想の集合を τ/2 だけ一様に進めた形：厳密に τ の 1 次の項を持つ）、KA1（試作の形）、S0（集合だけステップの始め）、F（理想）、単相 F（密度比 1：厳密に 2 次）。
刻みの基は m0 = 4N（τ_k = T_c/(4·2^k)：窓の刻みが、模型の細かい刻み `delta` の整数倍になる）。

2 段の実行
  1 段目 `--tools`
    (T1) 答えの分かっている行：単相 F（密度比 1、N = 32、始めの位相 0.125・13/32）の窓の比 D_4/D_8・D_8/D_16 が [3.6, 4.4]。
    (T2) 物差し：順 68 の条件数（`482_68_ratio_algebra.cond`）で、次数 (1, 2)・差 3 つ・絶対の重みが [7.3, 7.5]（29 節の 7.4）。
    (S1 感度) 単相 F の窓の列に、合成の 1 次の項（D_8 と同じ大きさ）を足すと、比 D_8/D_16 が 3 以下になる（読みが 1 次の項を見分ける）。
  2 段目（引数なし）：見込みは PRED。`--local`：1 ステップの局所の誤差（測るだけ）。

1 段目の実行の記録（コミット 436568e。`--tools` を単独の命令で、終了の値 0。1 回で全て当たり）
    (T1) 単相 F の窓の比（位相 0.125・13/32）：3.996・3.998・3.996・3.998  当たり
    (T2) 条件数 7.40  当たり ｜ (S1 感度) 合成の 1 次の項を足した比 2.574（足す前 3.998）  当たり
2 段目の実行の記録（コミット 436568e。見込み 3 本：当たり 1〔W2〕、**外れ 2〔W1・W3〕**。手続きの注：最初、読む行と `--local` を 1 つの命令につないで始めてしまい、止めて、読む行だけを流し直した）
    比は D_4/D_8・D_8/D_16。位相 0・0.125・13/32・22/32 の順
    LINa：重い相の内部 1.85・1.91／2.15・1.93／2.11・1.93／1.98・2.11 ‖ 帯 1.78・2.39／1.46・3.44／2.05・2.49／2.45・2.36 ‖ 軽い相の内部 2.14・2.68／1.88・4.87／1.80・2.76／2.08・2.61
    KA1 ：重い相の内部 1.97・1.98／0.39・2.04／6.92・2.16／5.17・0.73 ‖ 帯 2.08・2.06／1.72・2.29／2.10・2.11／2.20・1.98 ‖ 軽い相の内部 2.11・2.01／1.89・2.38／2.04・2.16／2.18・2.05
    S0  ：重い相の内部 2.01・2.00／0.16・2.14／50.86・1.34／30.08・0.13 ‖ 帯 1.99・2.17／1.39・3.18／2.86・2.65／4.14・1.17 ‖ 軽い相の内部 2.27・3.09／1.84・5.08／1.86・2.75／2.01・2.75
    F   ：重い相の内部 3.78・3.92／4.25・4.20／2.84・4.81／4.26・2.70 ‖ 帯 1.81・2.54／1.44・3.54／2.07・2.67／2.72・2.76 ‖ 軽い相の内部 2.20・2.91／1.84・4.93／1.82・2.76／2.06・2.63
    差の例（重い相の内部）：KA1・位相 22/32：1.848e-04・3.577e-05・4.884e-05。F・位相 0.125：1.636e-05・3.845e-06・9.159e-07。LINa・位相 0.125：1.631e-04・7.587e-05・3.933e-05
`--local` の記録（コミット 436568e。測るだけ）
    密度比 1・F：位相 1/32：e₁ 4.485e-08・5.621e-09・7.036e-10（比 7.98・7.99）、15/32：4.450e-08・5.578e-09・6.982e-10（7.98・7.99）
    密度比 1000・LINa：1/32：9.951e-05・4.870e-05・1.950e-05（2.04・2.50）、15/32：5.884e-05・2.345e-05・6.949e-06（2.51・3.38）
    密度比 1000・KA1 ：1/32：1.374e-04・4.879e-05・1.425e-05（2.82・3.42）、15/32：1.063e-04・3.553e-05・1.023e-05（2.99・3.47）
    密度比 1000・F   ：1/32：9.951e-05・4.870e-05・1.950e-05（2.04・2.50）、15/32：5.884e-05・2.345e-05・6.949e-06（2.51・3.38）
    〔注〕LINa と F が 4 桁まで同じ。事象の位相をコードで確かめていないので、この行から事象の跳びは読まない。
    条件数：次数 (1, 2)・差 3 つ：絶対 7.40｜相対 3.99。(2, 3)・3 つ：15.52｜3.99。(1, 2)・4 つ：7.00｜3.12。(2, 3)・4 つ：15.44｜3.12
"""

from __future__ import annotations

import importlib.util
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
from _template import entry3  # noqa: E402


def _load(name, fn):
    sp = importlib.util.spec_from_file_location(name, os.path.join(_here, fn))
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


M57 = _load("m57_for76", "482_57_switch_time.py")
M68 = _load("m68_for76", "482_68_ratio_algebra.py")
T_PER = M57.T_PER
PHASES = (0.125, 13.0 / 32.0, 22.0 / 32.0)
NS = (4, 8, 16, 32)

PRED = {
    "W1 厳密に 1 次の項を持つ形（LINa）は、窓の読みで比 2": {
        "線": "密度比 1000、N = 64、始めの位相 0.125・13/32・22/32、領域 重い相の内部・帯（2 乗平均）：D_4/D_8・D_8/D_16 の 12 個が全て [1.7, 2.3]",
        "見積もり": "1 次の項は厳密に (τ/2) Σ w_j で、窓の中の事象の数は τ に依らない。順 58 の (D) の記録：全体の読みでも、LINa の比は 1.87〜2.05（2 乗平均）",
        "感度": "S1 感度",
        "時刻": "窓は T_c = T/N ちょうど（τ = T_c/n、n = 4〜32 で割り切れる）。始めの位相 3 つは、どの刻みでも事象がステップの途中に来る位置（面の上でない例）。位相 0（面の上の例）は記録だけ",
    },
    "W2 試作の形（KA1）は、帯で比 2 の側": {
        "線": "同じ配置、領域 帯：D_8/D_16 の 3 個（位相 3 つ）が全て [1.6, 2.6]。重い相の内部は記録だけ",
        "見積もり": "順 57：KA1 の Δt の 1 次 = 運ぶ値の時刻 + 集合の時刻。順 58 の (D)：全体の読みで、帯の比 1.91〜2.15（2 乗平均）",
        "感度": "S1 感度",
        "時刻": "W1 と同じ",
    },
    "W3 理想の形（F）は、重い相の内部で比 3 以上": {
        "線": "同じ配置、領域 重い相の内部：D_8/D_16 の 3 個が全て [3.0, 4.6]。帯は記録だけ",
        "見積もり": "輸送の側の 1 次の項が無い。順 58 の (D)：全体の読みで、重い相の内部の比 3.31〜3.84（2 乗平均）。帯は 1.43〜3.63 で、線を置かない",
        "感度": "S1 感度",
        "時刻": "W1 と同じ",
    },
}


def mode_of(form, tau):
    return {"LINa": ("L", -0.5 * tau), "KA1": "KA1", "S0": ("S", 0.0), "F": ("F",)}[form]


def start_state(N, ratio, phase, warm=4):
    L = M57.L57(N, ratio, 0.0, 6, "D", True, 4 * N)
    Tc = T_PER / N
    x, d = L.initial(ratio), L.a * L.h
    L.count = 0
    for _ in range(int(round((warm + phase) * 32))):
        x, d = L.step("P1c", x, d, Tc / 32, ("F",))
    return L, x, d, Tc


def window(N, ratio, form, phase, ns=NS):
    L, x, d, Tc = start_state(N, ratio, phase)
    outs, e = [], d
    for n in ns:
        tau = Tc / n
        L.count = 0
        y, e = x.copy(), d
        for _ in range(n):
            y, e = L.step("P1c", y, e, tau, mode_of(form, tau))
        outs.append(y)
    return outs, L.regions(e), Tc


def ratios_of(outs, mask):
    D = [float(np.sqrt(np.mean((outs[i] - outs[i + 1])[mask] ** 2))) for i in range(len(outs) - 1)]
    return D, [D[i] / D[i + 1] if D[i + 1] > 0 else float("inf") for i in range(len(D) - 1)]


def local(N, ratio, form, phase, ns=(4, 8, 16)):
    """1 ステップ（τ）と 2 ステップ（τ/2 ずつ）の差の 2 乗平均（全ての面）。"""
    L, x, d, Tc = start_state(N, ratio, phase)
    out = []
    for n in ns:
        tau = Tc / n
        L.count = 0
        y1, _ = L.step("P1c", x.copy(), d, tau, mode_of(form, tau))
        L.count = 0
        y2, e2 = L.step("P1c", x.copy(), d, tau / 2, mode_of(form, tau / 2))
        y2, _ = L.step("P1c", y2, e2, tau / 2, mode_of(form, tau / 2))
        out.append(float(np.sqrt(np.mean((y1 - y2) ** 2))))
    return out


def tools():
    ok = {}
    vals = []
    keep = None
    for ph in PHASES[:2]:
        outs, reg, Tc = window(32, 1.0, "F", ph)
        D, r = ratios_of(outs, reg["全て"])
        vals += r
        keep = (outs, reg, Tc, D)
    ok["T1"] = all(3.6 <= v <= 4.4 for v in vals)
    print("(T1) 単相 F の窓の比（位相 0.125・13/32）：%s  %s" % ("・".join("%.3f" % v for v in vals), "当たり" if ok["T1"] else "外れ"))
    c12 = M68.cond((1, 2), 3, "abs")
    ok["T2"] = 7.3 <= c12 <= 7.5
    print("(T2) 条件数（次数 1・2、差 3 つ、絶対の重み）%.2f  %s" % (c12, "当たり" if ok["T2"] else "外れ"))
    outs, reg, Tc, D = keep
    rng = np.random.default_rng(11)
    v = rng.standard_normal(outs[0].size)
    v *= D[1] / (math.sqrt(float(np.mean(v * v))) * (Tc / 8 - Tc / 16))        # 合成の 1 次の項：D_8 と同じ大きさ
    syn = [o + (Tc / n) * v for o, n in zip(outs, NS)]
    _, r2 = ratios_of(syn, reg["全て"])
    ok["S1 感度"] = r2[1] <= 3.0
    print("(S1 感度) 合成の 1 次の項を足した単相 F の比 D_8/D_16：%.3f（足す前 %.3f）  %s" % (r2[1], vals[-1], "当たり" if ok["S1 感度"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v_ else "外れ") for k, v_ in ok.items()))
    return ok


def main():
    if "--local" in sys.argv:
        return main_local()
    N, ratio = 64, 1000.0
    res = {}
    for form in ("LINa", "KA1", "S0", "F"):
        for ph in (0.0,) + PHASES:
            outs, reg, Tc = window(N, ratio, form, ph)
            row = {}
            for name in ("重い相の内部", "帯", "軽い相の内部"):
                row[name] = ratios_of(outs, reg[name])
            res[(form, ph)] = row
            print("    %s・位相 %.5f：重い相の内部 D %s｜比 %s ‖ 帯 D %s｜比 %s ‖ 軽い相の内部 比 %s"
                  % (form, ph, "・".join("%.3e" % v for v in row["重い相の内部"][0]), "・".join("%.2f" % v for v in row["重い相の内部"][1]),
                     "・".join("%.3e" % v for v in row["帯"][0]), "・".join("%.2f" % v for v in row["帯"][1]),
                     "・".join("%.2f" % v for v in row["軽い相の内部"][1])), flush=True)
    w1 = all(1.7 <= v <= 2.3 for ph in PHASES for name in ("重い相の内部", "帯") for v in res[("LINa", ph)][name][1])
    w2 = all(1.6 <= res[("KA1", ph)]["帯"][1][1] <= 2.6 for ph in PHASES)
    w3 = all(3.0 <= res[("F", ph)]["重い相の内部"][1][1] <= 4.6 for ph in PHASES)
    for nm, v in (("W1", w1), ("W2", w2), ("W3", w3)):
        print("(%s)  %s" % (nm, "当たり" if v else "外れ"))


def main_local():
    """測るだけ：1 ステップの局所の誤差 e₁(τ)（τ = T_c/4・/8・/16）と、その比。位相 1/32（最初のステップに事象が無い）と 15/32（どの刻みでも、最初のステップに事象が在る）。"""
    for ratio, forms in ((1.0, ("F",)), (1000.0, ("LINa", "KA1", "F"))):
        for form in forms:
            for ph in (1.0 / 32.0, 15.0 / 32.0):
                e = local(64, ratio, form, ph)
                print("    密度比 %g・%s・位相 %.5f：e₁ %s ｜ 比 %s" % (ratio, form, ph, "・".join("%.3e" % v for v in e),
                      "・".join("%.2f" % (e[i] / e[i + 1]) for i in range(len(e) - 1))), flush=True)
    for pw, K in (((1, 2), 3), ((2, 3), 3), ((1, 2), 4), ((2, 3), 4)):
        print("    条件数：次数 %s、差 %d つ：絶対の重み %.2f ｜ 相対の重み %.2f" % (pw, K, M68.cond(pw, K, "abs"), M68.cond(pw, K, "rel")))


if __name__ == "__main__":
    entry3(tools, main, PRED, __file__)
