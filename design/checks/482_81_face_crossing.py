"""#482 順 81：界面が格子の面を通るステップでの、力の時刻の評価の変化 ―― 減衰の量（仮定を外した形）と、成長するモードへの効き方。門つき（`_template.entry4`）。
模型は 35.4 節の物（`482_73_force_linearisation.event_model`：1 つのモード、列ごとに「面を切ったステップは新しい界面だけ」）。表面張力の関数は、実際に呼ぶ。
**試作のコードは、読む・呼ぶだけ。新しい方式の候補は出さない。未監修。**

読んだコード（本文は #518 の 43 節。条件の分岐を 1 行ずつ）
  `prototypes/mac_v3/gravity.py` の `phi_bar` 105〜111 行（110 行：新旧とも値を持つセルは平均。111 行：新しい方だけが値を持つセルは新しい値。古い方だけの値は使わない）。
  `prototypes/mac_v3/surface.py` の `tension_force` 34〜37 行（`σκ` を `phi_bar` に通す。"exact" の形は通さない：35 行の条件）、45 行（`_face_value`：片方のセルだけが値を持てば、その値）。
  `basilisk_cupy/interface/heights.py` の `interfacial` 151〜161 行、`basilisk_cupy/interface/curvature.py` の `curvature` 299〜（305 行：値は `interfacial` のセルだけ）。

式（43.1 節）
  1 ステップは「θ = ½ の 1 ステップ」に、衝撃 `Δw = −(s_n y²/2) w_h` を足した物（厳密）。`s_n = Σ_i χ_i c_i² / Σ_i c_i²`（χ_i：列 i がそのステップで面を切ったか）。
  振動（Ω² > 0）：1 周期のエネルギーの減り `ΔE/E = y² Σ_i (c_i²/Σc²) Σ_{面 z} 2 (1 − ((z − η₀)/(A c_i))²)`（列 i が通る面 z の全てについての和。位相の仮定は無い。前提：減衰が 1 周期で小さい、1 ステップに通る面は列ごとに 1 つ以下）。
    面が密な極限（A ≫ h）で `(64/(9π)) y² A/h`（35.4 節の式）。
  成長（Ω² = −σ²）：θ の 1 ステップの成長の倍率は `1 + s + (½ + θ)s²/2 + …`（s = στ）。θ = 1 のステップは、θ = ½ より `s²/4` だけ速い。
    振幅 a の時の成長率の増分は `Δσ/σ = (2/(3π)) (στ)² (a/h)`：**成長するモードには、散逸でなく、成長を速める向きに働く。**

実行（1 回の起動に 1 種類）
  `--tools`
    (T1) 和の式の、面が密な極限：A/h = 200 で、和 ÷ `(64/(9π)) y² A/h` が [0.99, 1.01]。
    (T2) 成長の模型（事象なし）：1 ステップの成長の倍率が `1 + s²/2 + s√(1 + s²/4)`（1e-10）。
    (S1 感度) 成長の模型で、全ての列を θ = 1 にすると、倍率が `μ² − (3/2)s²μ − s² = 0` の正の根 + 1（1e-10）：θ = ½ の値と 1e-4 以上違う（s = 0.1）。
  `--read`：見込みは PRED。

実行の記録（`--tools`・`--read`・`--ack` を、それぞれ別の命令で）
  `--tools` 1 回目（コミット 13443ed）：(T1)(T2) 当たり、**(S1 感度) 外れ**（全ての列 θ = 1 の倍率 1.10778052、式 1.10778086：46 ステップ目で読んでいて、減る側の成分が残っていた＝組み方の誤り）。
  `--tools` 2 回目（コミット 8c87a0b：S1 を長く流す形に直した。見込みと線は同じ）：(T1) 1.0000 ｜ (T2) 2.2e-16 ｜ (S1 感度) 1.10778086（式 1.10778086）、θ = ½ は 1.10512492  全て当たり
  `--read`（コミット 8c87a0b。見込み 3 本：当たり 2〔D1・D3〕、**外れ 1〔D2〕**）
    D1 A/h = 0.6・1・2・4：減衰 1.1155e-03・2.9826e-03・5.6901e-03・1.1202e-02 ｜ 和の式の半分 1.1185e-03・2.9969e-03・5.7162e-03・1.1334e-02 ｜ 比 0.997・0.995・0.995・0.988 ｜ 極限の式 1.6977e-03・2.8294e-03・5.6588e-03・1.1318e-02
    D2 στ = 0.05・a/h = 4／16：増分 +1.4046e-03／+5.6016e-03（式 2.1221e-03／8.4883e-03、比 0.662／0.660）。στ = 0.10：+5.4104e-03／+1.8932e-02（式 8.4883e-03／3.3953e-02、比 0.637／0.558）
    D3 切った列 2／16。切った列：「新しい曲率だけ」との差 0.0e+00。切らない列：「新旧の平均」との差 0.0e+00、「新しい曲率だけ」との差の最小 1.3e-02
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


M73 = _load("m73_for81", "482_73_force_linearisation.py")

PRED = {
    "D1 振動の減衰は、通る面についての和の式（位相の仮定なし）に合う": {
        "線": "模型（列 64、Ωτ = 0.05、始めの位置 0.37）、A/h = 0.6・1・2・4：1 周期の振幅の減衰の割合 ÷（和の式の ΔE/E の半分）が、4 つとも [0.9, 1.1]",
        "見積もり": "1 ステップの衝撃 `−(s_n y²/2) w_h` は厳密。面を通る時の速さは `w² = Ω²(A² − ((z − η₀)/c_i)²)`。和を積分に替えない（A/h が小さい所でも当たるはず）",
        "感度": "S1 感度",
        "時刻": "1 周期（2π/Ω）に最も近いステップの数。面を通る時刻は、列ごと・面ごとに違う（面の上でない始めの位置 0.37）",
    },
    "D2 成長するモード（Rayleigh–Taylor の向き）では、成長率が上がる": {
        "線": "模型（列 64）、στ = 0.05・0.1、振幅 a/h = 4・16 の 4 組：（事象つきの成長率 − 事象なしの成長率）÷ σ ÷ `(2/(3π))(στ)²(a/h)` が [0.7, 1.3]。符号は正",
        "見積もり": "θ = 1 のステップは `s²/4` だけ速い。列 i が切る割合は `τ σ a |c_i|/h`、モードへの射影 `⟨|c|³⟩/⟨c²⟩ = 8/(3π)`：(s/4)(8/(3π)) s a/h",
        "感度": "S1 感度",
        "時刻": "振幅が a の 0.9〜1.1 倍の間のステップの平均（成長の途中で読む。時刻ではなく振幅で揃える）",
    },
    "D3 表面張力の関数も、面を切った列では、新しい曲率だけ": {
        "線": "`tension_force`（高さ関数）、N = 16、密度比 1000、帯の上の界面 `η⁰ = (j₀ + 0.9)h + 0.3h cos`、`η¹ = η⁰ + 0.25h cos`：切った列の、新しい混ざったセルの上下の面で、"
              "実際の力と「新しい曲率だけ」の力の差 ≤ 1e-10（相対）。切らない列では、実際の力と「新旧の平均」の差 ≤ 1e-10、「新しい曲率だけ」との差は 1e-6 以上",
        "見積もり": "`surface.py` 34〜37 行は、重力と同じ `phi_bar`。新しい混ざったセルは、古い時刻には純セルで、`curvature` は値を返さない（305 行）",
        "感度": "S1 感度",
        "時刻": "面の上でない例（始めの位置 0.9 ± 0.3：16 列のうち 2 列が切る）。界面がちょうど面の上の配置は作らない（35.5 節の「言えない」のまま）",
    },
}


def exact_sum(y, A, off=0.37, ncol=64):
    c = np.cos(2 * math.pi * (np.arange(ncol) + 0.5) / ncol)
    tot = 0.0
    for ci in c:
        r = A * abs(ci)
        if r <= 0:
            continue
        ks = np.arange(math.ceil(off - r), math.floor(off + r) + 1)
        ks = ks[np.abs(ks - off) < r]
        tot += ci * ci * float((2.0 * (1.0 - ((ks - off) / r) ** 2)).sum())
    return y * y * tot / float((c * c).sum())


def rt_run(s, a0, a_stop, ncol=64, mode="event", off=0.37):
    """Ω² = −1 の模型（σ = 1、τ = s、h = 1）。成長する向きから始めて、a_stop を超えるまで。戻り値：(a の列, 1 ステップの成長の倍率の列)。"""
    c = np.cos(2 * math.pi * (np.arange(ncol) + 0.5) / ncol)
    lam = 1.0 + s * s / 2.0 + s * math.sqrt(1.0 + s * s / 4.0)
    a, w = float(a0), float(a0) * (lam - 1.0 - s * s / 2.0) / s          # θ = ½ の行列の、成長する固有ベクトル
    aa, gg = [], []
    while abs(a) < a_stop and len(aa) < 200000:
        wh = w + 0.5 * s * a
        a1 = a + s * wh
        if mode == "event":
            th = np.where(np.floor(off + a * c) != np.floor(off + a1 * c), 1.0, 0.5)
        elif mode == "half":
            th = np.full(ncol, 0.5)
        else:
            th = np.full(ncol, 1.0)
        Fb = float((c * ((1.0 - th) * a * c + th * a1 * c)).sum() / (c * c).sum())
        aa.append(a)
        gg.append(a1 / a)
        a, w = a1, w + s * Fb
    return np.array(aa), np.array(gg)


def tension_event(n=16, ratio=1000.0):
    from prototypes.mac_v3.surface import cell_curvature, tension_force
    g, dn = M73.tens_setup(n, ratio)
    h = 1.0 / n
    x = (np.arange(n) + 0.5) * h
    c = np.cos(2 * math.pi * x)
    j0 = n // 2
    e0 = (j0 + 0.9) * h + 0.3 * h * c
    e1 = e0 + 0.25 * h * c
    ylow = (n // 4 + 0.5) * h
    f0, f1 = M73.band_fraction(n, e0, ylow), M73.band_fraction(n, e1, ylow)
    F = tension_force(g, f1, 1.0, "hf", None, f_old=f0)[1]
    Fn = tension_force(g, f1, 1.0, "hf", None, f_old=None)[1]
    k1, k0 = cell_curvature(g, f1, 1.0), cell_curvature(g, f0, 1.0)
    cross = np.floor(e0 / h) != np.floor(e1 / h)
    sc = float(np.abs(Fn).max())
    d_cross = d_mean = 0.0
    d_new_nc = np.inf
    for i in range(n):
        j = int(math.floor(e1[i] / h))                                   # 新しい混ざったセル
        for kf in (j, (j + 1) % n):                                      # その下・上の面
            if cross[i]:
                d_cross = max(d_cross, abs(F[i, kf] - Fn[i, kf]) / sc)
            else:
                kb = 0.5 * (k1[i, j] + k0[i, j])
                Fm = kb * (f1[i, kf] - f1[i, kf - 1]) / h
                d_mean = max(d_mean, abs(F[i, kf] - Fm) / sc)
                if abs(k1[i, j] - k0[i, j]) > 0:
                    d_new_nc = min(d_new_nc, abs(F[i, kf] - Fn[i, kf]) / sc) if abs(f1[i, kf] - f1[i, kf - 1]) > 1e-3 else d_new_nc
    return int(cross.sum()), d_cross, d_mean, d_new_nc


def tools():
    ok = {}
    y = 0.05
    t1 = exact_sum(y, 200.0) / (64.0 / (9.0 * math.pi) * y * y * 200.0)
    ok["T1"] = 0.99 <= t1 <= 1.01
    print("(T1) 和の式 ÷ 面が密な極限の式（A/h = 200）%.4f  %s" % (t1, "当たり" if ok["T1"] else "外れ"))
    w2 = 0.0
    for s in (0.05, 0.1):
        _, gg = rt_run(s, 1e-3, 1e-1, mode="half")
        w2 = max(w2, float(np.abs(gg - (1.0 + s * s / 2.0 + s * math.sqrt(1.0 + s * s / 4.0))).max()))
    ok["T2"] = w2 <= 1e-10
    print("(T2) 成長の模型（事象なし）の倍率と、閉じた式の差 %.1e  %s" % (w2, "当たり" if ok["T2"] else "外れ"))
    s = 0.1
    _, gg = rt_run(s, 1e-12, 1e3, mode="new")          # 〔直し〕始めは θ = ½ の固有ベクトルなので、減る側の成分が消えるまで長く流す（最初の版は 46 ステップで、3.4e-7 残っていた）
    mu = 0.5 * (1.5 * s * s + math.sqrt((1.5 * s * s) ** 2 + 4 * s * s))
    lam_half = 1.0 + s * s / 2.0 + s * math.sqrt(1.0 + s * s / 4.0)
    ok["S1 感度"] = abs(gg[-1] - (1.0 + mu)) <= 1e-10 and abs(gg[-1] - lam_half) >= 1e-4
    print("(S1 感度) 全ての列 θ = 1 の倍率 %.8f（式 %.8f）、θ = ½ の倍率 %.8f  %s" % (gg[-1], 1.0 + mu, lam_half, "当たり" if ok["S1 感度"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


def main():
    y = 0.05
    d1 = []
    for A in (0.6, 1.0, 2.0, 4.0):
        r, nst = M73.event_model(y, A)
        base, _ = M73.event_model(y, A, mode="half")
        dec, pred = base - r, 0.5 * exact_sum(y, A)
        d1.append(dec / pred if pred > 0 else float("nan"))
        print("    D1 A/h = %g：1 周期の減衰の割合 %.4e ｜ 和の式の半分 %.4e ｜ 比 %.3f ｜ 面が密な極限の式 %.4e" % (A, dec, pred, d1[-1], 32.0 / (9.0 * math.pi) * y * y * A), flush=True)
    d2 = []
    for s in (0.05, 0.1):
        lam_half = 1.0 + s * s / 2.0 + s * math.sqrt(1.0 + s * s / 4.0)
        for a_ in (4.0, 16.0):
            aa, gg = rt_run(s, 0.05, 1.2 * a_)
            sel = (np.abs(aa) >= 0.9 * a_) & (np.abs(aa) <= 1.1 * a_)
            dsig = float(np.mean(np.log(gg[sel]) - math.log(lam_half))) / s
            pred = 2.0 / (3.0 * math.pi) * s * s * a_
            d2.append(dsig / pred)
            print("    D2 στ = %.2f・a/h = %g：成長率の増分 ÷ σ = %+.4e（%d ステップの平均）｜ 式 %.4e ｜ 比 %.3f" % (s, a_, dsig, int(sel.sum()), pred, d2[-1]), flush=True)
    ncr, dc, dm, dnn = tension_event()
    print("    D3 表面張力：切った列 %d／16。切った列で、実際の力と「新しい曲率だけ」の差 %.1e。切らない列で、「新旧の平均」との差 %.1e、「新しい曲率だけ」との差の最小 %.1e" % (ncr, dc, dm, dnn))
    out = {"D1 振動の減衰は、通る面についての和の式（位相の仮定なし）に合う": all(0.9 <= v <= 1.1 for v in d1),
           "D2 成長するモード（Rayleigh–Taylor の向き）では、成長率が上がる": all(0.7 <= v <= 1.3 for v in d2),
           "D3 表面張力の関数も、面を切った列では、新しい曲率だけ": ncr >= 1 and dc <= 1e-10 and dm <= 1e-10 and dnn >= 1e-6}
    for k, v in out.items():
        print("(%s)  %s" % (k[:2], "当たり" if v else "外れ"))
    return out


if __name__ == "__main__":
    entry4(tools, main, {}, PRED, __file__)
