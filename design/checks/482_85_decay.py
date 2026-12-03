"""#482 順 85：輸送と射影の非整合を抑える為の必要条件 ―― 面の値の式が、質量の重みつきの勾配と交換する条件（代数）と、`g` が縁から離れるとどれだけ小さくなるか（実際の作用素）。
門つき（`_template.entry5`）。**試作のコードは、読む・呼ぶだけ（`482_74_p1c_specific_term.Mode`）。新しい方式の候補・面の値の式の設計は出さない。未監修。**
読んだコード：39.0 節の表と同じ（新しい関数は読んでいない）。

式（本文は #518 の 47 節）
  補題 85-1（補題 78-1 の一般の形）：面の値 `c_e = Σ_k w_k(e) q_{e+k}`、質量の流束 `M_e`。運動量 `p = M₀u`（`q = p/(ρ̄V)`）の上で書くと、流束は `Σ_k [M_e w_k(e)/(ρ̄_{e+k} V)] p_{e+k}`。
    `T M₀⁻¹VG = M₂⁻¹VG S`（S はセルの場の上の作用素）が成り立つ必要十分条件：**`ω_k := M_e w_k(e)/(ρ̄_{e+k} Φ)` が、面 e に依らず、2 つの族で同じ**（運ぶ速度は一様）。
    提供側：`w_0 = 1` なので、補題 78-1 の (H2)。K-A の内部：密度が一様なので成り立つ。切り替えの面：`w_k(e)` が替わるので破れる（45 節）。
  `g` の減衰：一様な密度の領域では、`g = M₀⁻¹VG p_P` の `p_P` は離散の調和関数。y の波数 m の成分は、縁から離れる向きに、**1 セルごとに `e^{−β}`、`cosh β = 2 − cos(2πm/N)`**（5 点の離散のラプラシアンの減衰する解）。

実行（1 回の起動に 1 種類）
  `--tools`
    (T1) 減衰の率の式：N = 64、m = 4 で `β` = 0.3877（±1e-3）。連続の値 `2πm/N` = 0.3927 より少し小さい。
    (S1 感度) 率の読み（列ごとの大きさの比の対数）を、合成の列 `e^{−0.5 d}` に当てると 0.5（±1e-6）：0.39 と見分ける。
  `--read`：見込みは PRED。

実行の記録（コミット d94c816。`--tools`・`--read`・`--ack` を、それぞれ別の命令で。流す前に、β の値の書き間違い〔0.3895・0.7602 → 0.3877・0.7478〕を直した：式は同じ）
  `--tools`（1 回で全て当たり）：(T1) β = 0.3877（連続の値 0.3927）｜ (S1 感度) 0.500000
  `--read`（見込み 2 本とも当たり）
    m = 4・密度比 1e3：列 24〜34 の振幅 1.028e-05・6.960e-06・1.500e-05・1.018e-05・6.907e-06・4.687e-06・3.180e-06・2.158e-06・1.465e-06・9.938e-07・6.744e-07 ｜ 率 0.3878
    m = 4・密度比 1e6：率 0.3877 ｜ m = 8・密度比 1e3：率 0.7480 ｜ m = 8・密度比 1e6：率 0.7478（β = 0.7478）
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
from _template import entry5  # noqa: E402


def _load(name, fn):
    sp = importlib.util.spec_from_file_location(name, os.path.join(_here, fn))
    mod = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(mod)
    return mod


M74 = _load("m74_for85", "482_74_p1c_specific_term.py")
Mode = M74.Mode

TOOLS = {
    "T1": {"長さ": "該当しない：代数の式の値"},
    "S1 感度": {"長さ": "合成の列 8 点：読む行と同じ点の数（列 27〜34）"},
}

PRED = {
    "G1 縁の先の `g` は、1 セルごとに `e^{−β}` で小さくなる": {
        "線": "N = 64、K-A、k = 0、密度比 1e3・1e6、m = 4・8、擾乱 L の型の `g = G₀δu`：縁の先の軽い領域の列 27〜34 で、運動量 `ρ₂ g` の u の成分の大きさ（y についての振幅）の、"
              "隣り合う列の比の対数の平均が、`β`（`cosh β = 2 − cos(2πm/N)`：m = 4 で 0.3877、m = 8 で 0.7478）の ± 5 %。4 組とも",
        "見積もり": "一様な密度の領域では `D M₀⁻¹VG p = 0`（`g` は、射影で引かれる勾配：その発散は、源の在る縁の近くだけ）。5 点のラプラシアンの、y の波数 m の減衰する解",
        "感度": "S1 感度",
        "時刻": "該当しない：1 ステップ（k = 0）の場",
        "退化": "列の大きさが 0（1e-300 以下）になる列が在れば外れ（比が作れない）",
    },
    "G2 減衰の率は、密度比に依らない": {
        "線": "同じ読みの率が、密度比 1e3 と 1e6 で、互いに 1 % 以内（m = 4・8 の 2 組）",
        "見積もり": "軽い領域の中の式は、密度比を含まない",
        "感度": "S1 感度",
        "時刻": "該当しない",
        "退化": "どちらかの率が 0 以下なら外れ",
    },
}


def beta(m, n):
    return math.acosh(2.0 - math.cos(2 * math.pi * m / n))


def rate_of(vals):
    v = np.asarray(vals, float)
    if (v <= 1e-300).any():
        return None
    return float(np.mean(np.log(v[:-1] / v[1:])))


def g_columns(ratio, m, n=64):
    """擾乱 L の型の `g = G₀δu` の、運動量 `m₀ g` の u の成分の、列ごとの振幅（y について）。"""
    md = Mode(n, ratio, m, "KA").build()
    z0 = md.coords(*md.y7_init("L", eps=1.0))
    P0, P2, Ak, Tk, Gk = md.parts[0]
    p = md.mass(0) * (Gk @ z0)
    return np.hypot(p[:n], p[n:2 * n])


def tools():
    ok = {}
    b = beta(4, 64)
    ok["T1"] = abs(b - 0.3877) <= 1e-3 and abs(math.cosh(b) - (2.0 - math.cos(2 * math.pi * 4 / 64))) <= 1e-12
    print("(T1) β（N = 64、m = 4）= %.4f（連続の値 %.4f）  %s" % (b, 2 * math.pi * 4 / 64, "当たり" if ok["T1"] else "外れ"))
    s = rate_of(np.exp(-0.5 * np.arange(8)))
    ok["S1 感度"] = s is not None and abs(s - 0.5) <= 1e-6 and abs(s - b) >= 0.05
    print("(S1 感度) 合成の列の率 %.6f  %s" % (s, "当たり" if ok["S1 感度"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


def main():
    R = {}
    g1 = True
    for m in (4, 8):
        for ratio in (1e3, 1e6):
            cols = g_columns(ratio, m)
            rt = rate_of(cols[27:35])
            R[(m, ratio)] = rt
            b = beta(m, 64)
            hit = rt is not None and abs(rt / b - 1.0) <= 0.05
            g1 &= hit
            print("    m = %d・密度比 %g：列 24〜34 の `m₀ g` の u の成分の振幅 %s ｜ 列 27〜34 の率 %s（β = %.4f）  %s"
                  % (m, ratio, "・".join("%.3e" % v for v in cols[24:35]), ("%.4f" % rt) if rt is not None else "―", b, "○" if hit else "×"), flush=True)
    g2 = all(R[(m, 1e3)] is not None and R[(m, 1e6)] is not None and R[(m, 1e3)] > 0 and R[(m, 1e6)] > 0
             and abs(R[(m, 1e3)] / R[(m, 1e6)] - 1.0) <= 0.01 for m in (4, 8))
    out = {"G1 縁の先の `g` は、1 セルごとに `e^{−β}` で小さくなる": g1, "G2 減衰の率は、密度比に依らない": g2}
    for k, v in out.items():
        print("(%s)  %s" % (k[:2], "当たり" if v else "外れ"))
    return out


if __name__ == "__main__":
    entry5(tools, main, {}, PRED, TOOLS, __file__)
