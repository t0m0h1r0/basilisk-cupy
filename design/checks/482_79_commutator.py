"""#482 順 79：新旧の射影と輸送の非整合 `K = P₂T − TP₀`（輸送と射影の交換子）。門つき（`_template.entry4`）。
**試作のコードは、読む・呼ぶだけ（`482_74_p1c_specific_term.Mode` を通して `Grid3`・`Transport3Box`）。新しい方式の候補は出さない。未監修。**

式（本文は #518 の 41 節）
  `K = P₂T − TP₀ = K_g − K_d`、`K_g = P₂T(I − P₀)`（古い質量での勾配が、輸送の後に、新しい質量での発散 0 の部分として残る分：順 78 の物）、
  `K_d = (I − P₂)TP₀`（発散 0 の場を運んだ後に出来る、新しい質量での勾配の部分：素の形にも在る。補正の射影が取り除く）。
  連続の式・一様な並進では `K = 0`。一般の運ぶ速度では `K = τ[P, A] + O(τ²)`（なめらかな場で）：15.3 節の P1b の欠け `½PA(I − P)Au` は `K_g` の 1 次の項 × `(τ/2)Au`。
  読んだコード：39.0 節・36.0 節の表と同じ（この台本は、新しい関数を読んでいない）。

実行（1 回の起動に 1 種類）
  `--tools`
    (T1) 答えの分かっている行：単相（密度比 1）・一様な運ぶ速度では、提供側・K-A とも、`‖K_g‖`・`‖K_d‖` ≤ 1e-9（k = 0〜3、m = 4）。一定の係数の作用素は、射影と交換する。
    (S1 感度) 提供側・密度比 1e3・k = 1（縁のセルが混ざっている）で `‖K_g‖` ≥ 1e-6：物差しが、0 と 0 でない物を見分ける。
  `--read`：見込みは PRED。

実行の記録（コミット fea0730。`--tools`・`--read`・`--ack` を、それぞれ別の命令で）
  `--tools`（1 回で全て当たり）：(T1) 単相：‖K_g‖・‖K_d‖ の最大 7.3e-14 ｜ (S1 感度) 提供側・密度比 1e3・k = 1：‖K_g‖ 1.165e-01
  `--read`（見込み 3 本：当たり 2〔C2・C3〕、**外れ 1〔C1〕**）
    提供側・密度比 1e3：‖K_g‖ 1.1298e-12・1.1654e-01・1.1667e-01・3.4905e-01 ｜ ‖K_d‖ 0.349054・0.116674・0.116543・0.000000
    提供側・密度比 1e6：‖K_g‖ 2.8980e-09・1.1675e-01・1.1675e-01・3.5026e-01 ｜ ‖K_d‖ 0.350264・0.116755・0.116755・0.000000
    K-A・密度比 1e3：‖K_g‖ 1.9583e-02・1.1860e-01・1.1874e-01・3.5098e-01 ｜ ‖K_d‖ 0.351659・0.119731・0.119592・0.020175
    K-A・密度比 1e6：‖K_g‖ 1.9582e-02・1.1883e-01・1.1883e-01・3.5220e-01 ｜ ‖K_d‖ 0.352880・0.119831・0.119830・0.020175
    K-A・密度比 1e3・k = 0：‖K_g‖ クーラン数 0.25 → 1.9583e-02、0.125 → 1.1678e-02、比 1.677
    (C1) 外れ：‖K_d‖ ≤ 1 は 8 組とも成り立つ。線の後ろ半分（密度比 1e3 と 1e6 の比が [0.5, 2]）が、k = 3 で両方 0 になり、定まらない（線の作りの誤り：0 になる場合を考えていなかった）。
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
from _template import entry4  # noqa: E402


def _load(name, fn):
    sp = importlib.util.spec_from_file_location(name, os.path.join(_here, fn))
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


M74 = _load("m74_for79", "482_74_p1c_specific_term.py")
Mode = M74.Mode

PRED = {
    "C1 提供側：発散 0 の場を運んで出来る勾配の部分 K_d は、ノルム 1 以下": {
        "線": "N = 64、m = 4、提供側、密度比 1e3・1e6、k = 0〜3 の 8 組の全てで `‖K_d‖_{M_k→M_{k+1}}` ≤ 1 + 1e-9。密度比 1e3 と 1e6 の値の比は、k ごとに [0.5, 2]",
        "見積もり": "`I − P₂` は `M₂` で直交の射影、提供側の輸送は `M₀ → M₂` で非拡大（15.2 節の補題 A・B：未監修）。係数は、縁のセルの質量の比で決まり、密度比 ≫ 1 では頭を打つ",
        "感度": "S1 感度",
        "時刻": "該当しない：1 ステップの作用素（k = 0 は、縁が面の上に在るステップ。k = 1〜3 は、縁がセルの中）",
    },
    "C2 K-A：K_g（k = 0）のノルムは、密度比に依らない": {
        "線": "N = 64、m = 4、K-A、k = 0：`‖K_g‖_{M₀→M₁}` が、密度比 1e3 と 1e6 で、互いに 5 % 以内。値は 1e-3 以上",
        "見積もり": "順 78 の見込み Q3（割合が密度比に依らない：1.3036e-2 と 1.3036e-2）。`K_g` のノルムは、その割合の、勾配の場の全体での上限",
        "感度": "S1 感度",
        "時刻": "該当しない",
    },
    "C3 K-A：K_g（k = 0）は、クーラン数とともに増える": {
        "線": "N = 64、m = 4、K-A、密度比 1e3、k = 0：`‖K_g‖` の、クーラン数 0.25 と 0.125 の比が [1.3, 2.3]",
        "見積もり": "補正の流束は `C(1 − C)/6 × [(2 − C)a + (1 + C)b]`：`C(1 − C)` の比は 1.71",
        "感度": "S1 感度",
        "時刻": "該当しない（k = 0 は、どちらのクーラン数でも、縁が面の上）",
    },
}


def k_parts(md, k):
    P0, P2, Ak, Tk, Gk = md.parts[k]
    I = np.eye(md.nz)
    return P2 @ Tk @ (I - P0), (I - P2) @ Tk @ P0


def norms(md):
    out = []
    for k in range(4):
        Kg, Kd = k_parts(md, k)
        out.append((md.wnorm(Kg, k, k + 1), md.wnorm(Kd, k, k + 1)))
    return out


def kg0_courant(ratio, C, carry="KA", n=64, m=4):
    """k = 0 の `‖K_g‖` を、クーラン数 C で（`Mode` の部品を、刻みだけ替えて呼ぶ）。"""
    md = Mode(n, ratio, m, carry)
    md.dt = C / n
    one, zero = np.ones((n, n)), np.zeros((n, n))
    f1, _, _ = md.T.step(md.f[0], one.copy(), zero.copy(), one.copy(), zero.copy(), md.dt)
    md.f[1] = np.asarray(f1, float)
    P0, P1, T0 = md.P(0), md.P(1), md.Tm(0)
    Kg = P1 @ T0 @ (np.eye(md.nz) - P0)
    w0, w1 = md.mass(0), md.mass(1)
    return float(np.linalg.norm(np.sqrt(w1)[:, None] * Kg / np.sqrt(w0)[None, :], 2))


def tools():
    ok = {}
    w1 = 0.0
    for carry in ("donor", "KA"):
        md = Mode(64, 1.0, 4, carry).build()
        w1 = max(w1, max(max(a, b) for a, b in norms(md)))
    ok["T1"] = w1 <= 1e-9
    print("(T1) 単相・一様な運ぶ速度：‖K_g‖・‖K_d‖ の最大 %.1e  %s" % (w1, "当たり" if ok["T1"] else "外れ"))
    md = Mode(64, 1e3, 4, "donor").build()
    s1 = norms(md)[1][0]
    ok["S1 感度"] = s1 >= 1e-6
    print("(S1 感度) 提供側・密度比 1e3・k = 1：‖K_g‖ %.3e  %s" % (s1, "当たり" if ok["S1 感度"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


def main():
    res = {}
    for carry in ("donor", "KA"):
        for ratio in (1e3, 1e6):
            md = Mode(64, ratio, 4, carry).build()
            res[(carry, ratio)] = norms(md)
            print("    %s・密度比 %g：‖K_g‖（k = 0〜3）%s ｜ ‖K_d‖ %s" % (carry, ratio, "・".join("%.4e" % a for a, _ in res[(carry, ratio)]),
                  "・".join("%.6f" % b for _, b in res[(carry, ratio)])), flush=True)
    c1 = all(b <= 1 + 1e-9 for r in (1e3, 1e6) for _, b in res[("donor", r)]) and \
        all(0.5 <= res[("donor", 1e3)][k][1] / max(res[("donor", 1e6)][k][1], 1e-300) <= 2.0 for k in range(4))
    a3, a6 = res[("KA", 1e3)][0][0], res[("KA", 1e6)][0][0]
    c2 = abs(a3 / a6 - 1.0) <= 0.05 and a3 >= 1e-3
    g25, g125 = kg0_courant(1e3, 0.25), kg0_courant(1e3, 0.125)
    print("    K-A・密度比 1e3・k = 0：‖K_g‖ クーラン数 0.25 → %.4e、0.125 → %.4e、比 %.3f（`Mode` の値 %.4e と同じ事の確かめ：差 %.1e）" % (g25, g125, g25 / g125, a3, abs(g25 - a3)))
    c3 = 1.3 <= g25 / g125 <= 2.3
    out = {"C1 提供側：発散 0 の場を運んで出来る勾配の部分 K_d は、ノルム 1 以下": c1, "C2 K-A：K_g（k = 0）のノルムは、密度比に依らない": c2,
           "C3 K-A：K_g（k = 0）は、クーラン数とともに増える": c3}
    for k, v in out.items():
        print("(%s)  %s" % (k[:2], "当たり" if v else "外れ"))
    return out


if __name__ == "__main__":
    entry4(tools, main, {}, PRED, __file__)
