"""#482 順 46 の (II)(III) の外れ（`482_46b_two_phase_1d.py` の 2 段目の記録：LL1・GG1・K1・K4）の後の、**道具の確かめと、原因の切り分けの 1 回**。門つき（`_template.entry`）。
模型は `482_46b_two_phase_1d.py` の `M1D` をそのまま読み込む（同じ順の、同じ模型。式は変えない）。

確かめる仮説（H2。外れを見た後に置いた。**この台本で、当たり外れを決める**）
  界面のセルでは、係数が速く変わる：質量 m_i(t) が ρ_l h から増える時、1/m_i は時間 h/(V r)（r = 密度比）で変わり、抵抗の形の面の伝導は時間 h/(V q)（q = 粘度比）で変わる。
  固定の格子で Δt を半分にしていく読みが 2 次になるのは、刻みがこの時間より十分に小さい時（s = r·Vτ/h = r/(2j) ≲ 1）だけで、
  刻みが粗い間（s ≫ 1）は、形に依らず 1 次に近い。「折れ・跳びがステップの中に入るかどうか」は、主な出所ではない。

2 段の実行
  1 段目 `--tools`
    (V1) 係数が動かない時（密度比 1・粘度比 1、a = 0、n = 16、R2、輸送 dm〔δ = h/4096〕、参照 j = 2048）：j = 1 → 256 の 8 組の次数が全て [1.9, 2.1]。
    (V2) 局所の欠けの測り方（τ を 1/4 にする）が丸めで壊れない事：密度比 10・粘度比 1（`482_46b` で 3.0e-05 以下だった配置）で、τ = 6.25e-8 でも、差 ÷ 物差し ≤ 5e-3
         （読む行の線 0.03 の 1/6）。最初に置いた線 1e-3 は、1 回目の道具の実行で 1.2e-03 と出て外れた：τ を小さくすると丸めの床が 1/τ² で上がる（3.0e-05 → 1.2e-03）。
         読む行の線 0.03 より十分に下であることが要る事なので、線を 5e-3 に置き直した（読む行は、まだ流していない）。
    (V3) 参照の確かめ（値は出さない）：読む行の各配置で、参照（j = 2048）と j = 1024 の差が、j = 256 の誤差の 0.2 倍以下。
    (S1 感度) 速い変化の読み：係数が動かない式（密度比 1・粘度比 1）の粘性の係数に、人工の速い変化を 1 回入れる（t_k から、時間 ε h で 1 → 10 倍に変わる。t_k はステップの境）。
         ε = 1/100（速い）：粗い組（j = 1 → 2）の次数が 1.5 以下、細かい組（j = 128 → 256）が 1.8 以上。ε = 10（遅い）：その 2 組とも [1.8, 2.2]。
    (V4) 通し（値は出さない）：読む行の全ての組を、小さい大きさ（j = 1・2、参照 j = 8）で。

  1 段目の実行の記録（見込みの固定より前。`--tools` を単独の命令で流し、終了の値 0 を確かめた。約 40 秒。(V2) の線を置き直した後の実行）
    (V1) 係数が動かない時の次数（j = 1 → 256）：2.00・2.00・2.00・2.00・2.00・2.00・2.01・2.03  当たり
    (V2) 密度比 10・粘度比 1、τ = 6.25e-8 での、差 ÷ 物差し の最大 1.2e-03  当たり
    (V3) 参照の確かめ（値は出さない）  当たり
    (S1 感度) 人工の速い変化：ε = 1/100 の次数 1.18・1.25・1.36・1.52・1.70・1.86・1.95・2.00 ｜ ε = 10 の次数 2.00・2.00・2.00・2.00・2.00・2.00・2.00・2.01  当たり
    (V4) 通し（値は出さない）：有限 True  当たり
    道具の行：(V1) 当たり  (V2) 当たり  (V3) 当たり  (S1 感度) 当たり  (V4) 当たり

  2 段目（引数なし。門を通る）の見込み（道具の記録のコミット f426c8f より後、実行より前に固定。線は動かさない）
    道具の行から分かっている事：人工の速い変化（時間 h/100）では、次数は j とともに 1.18 → 2.00 と滑らかに上がり、刻み ÷ 変化の時間 ≈ 0.8 で 1.95。
    (X1) 局所の欠けの測り直し：`482_46b` で外れた配置（密度比 1e3・粘度比 1、n = 32、a = 33/256）を、τ = 6.25e-8（と半分）で：5 つの形の全てで、差 ÷ 物差し ≤ 0.03。
    (X2a) 次数と s = r/(2j) の関係（R2、輸送 dm、a = 0、n = 16、粘度比 1、密度比 r = 2・10・100・1000。組は (j, 2j)、j = 1〜128。s は組の粗い側の j で）：
          s ≤ 0.6 の組（r = 2：j = 2〜128 の 7 組、r = 10：j = 16〜128 の 4 組、r = 100：j = 128 の 1 組）の次数が全て [1.8, 2.2]。
    (X2b) s ≥ 30 の組（r = 100：j = 1、r = 1000：j = 1〜16 の 5 組）の次数が全て 1.35 以下。
    (X3a) 粘度の側（密度比 1、粘度比 q = 55）：q/(2j) ≤ 0.6 の組（j = 64・128）の次数が [1.8, 2.2]。
    読み方（先に決める）
      X1 が当たり → `482_46b` の (LL1) の外れは、測る刻みが足りなかった事による。頭の注の式は、4 配置の全てで、この模型の事実として書く。外れ → 密度比 1e3・粘度比 1 では式を使わないまま。
      X2a・X2b が当たり → 「この模型では、固定の格子での時間の次数は、s = r·Vτ/h で決まり、2 次が見えるのは s ≲ 1 の時だけ。順 35 の『1.5〜2.2 の不規則』の主な出所は、
        界面のセルの係数の速い変化（刻みが粗い間の、2 次に届く途中）で、折れがステップの中に入る事ではない」。どちらかが外れ → 仮説 H2 は立たない。事実だけを書く。

  2 段目の実行の記録（4fe56b8 の後。門を通して流した。62 秒）
    (X1) 密度比 1000、粘度比 1、τ = 6.25e-8：plain ‖D‖ 数値 5.546e+06・式 5.542e+06（差 ÷ 物差し 9.5e-04） ｜ P1b ‖D‖ 数値 5.281e+03・式 0.000e+00（差 ÷ 物差し 4.9e-03） ｜ R1 ‖D‖ 数値 5.648e+06・式 5.653e+06（差 ÷ 物差し 9.4e-04） ｜ R1p ‖D‖ 数値 1.075e+06・式 1.075e+06（差 ÷ 物差し 4.9e-03） ｜ R2 ‖D‖ 数値 1.377e+03・式 0.000e+00（差 ÷ 物差し 1.3e-03）
    (X2) 密度比 2、粘度比 1：誤差（j = 1・256）2.81e-04・4.17e-09、次数（j = 1 → 256）：2.01・2.01［s 0.5：○］・2.00［s 0.25：○］・2.00［s 0.12：○］・2.00［s 0.062：○］・2.00［s 0.031：○］・2.00［s 0.016：○］・2.02［s 0.0078：○］
    (X2) 密度比 10、粘度比 1：誤差（j = 1・256）2.09e-03・5.78e-08、次数（j = 1 → 256）：1.49・1.76・1.91・1.97・1.99［s 0.31：○］・2.00［s 0.16：○］・2.00［s 0.078：○］・2.02［s 0.039：○］
    (X2) 密度比 100、粘度比 1：誤差（j = 1・256）2.87e-03・8.46e-07、次数（j = 1 → 256）：0.86［s 50：○］・0.96・1.13・1.37・1.63・1.83・1.94・2.00［s 0.39：○］
    (X2) 密度比 1000、粘度比 1：誤差（j = 1・256）2.07e-03・9.09e-06、次数（j = 1 → 256）：1.04［s 500：○］・0.68［s 250：○］・0.64［s 125：○］・0.76［s 62.5：○］・0.87［s 31.2：○］・1.04・1.27・1.54
    (X2) 密度比 1、粘度比 55：誤差（j = 1・256）8.91e-04・1.01e-07、次数（j = 1 → 256）：1.01・1.22・1.44・1.66・1.83・1.94・1.99［s 0.43：○］・2.01［s 0.21：○］
    まとめ：(X1) 当たり  (X2a) 当たり  (X2b) 当たり  (X3a) 当たり
    当たり 4（X1・X2a・X2b・X3a）。読み（先に決めた語）：
      `482_46b` の (LL1) の外れは、測る刻みが足りなかった事による（τ を 1/4 にすると、差 ÷ 物差し は 1.5e-02〜7.8e-02 → 9.4e-04〜4.9e-03）。頭の注の式は、4 配置の全てで、この模型の事実。
      この模型では、固定の格子での時間の次数は s = r·Vτ/h（粘度の側は q·Vτ/h）で決まり、2 次が見えるのは s ≲ 1 の時だけ（s ≤ 0.6 の 12 組：1.99〜2.02、粘度の側の 2 組：1.99・2.01）。
      s ≥ 30 の 6 組は 0.64〜1.04。順 35 の「1.5〜2.2 の不規則」の主な出所は、界面のセルの係数の速い変化（2 次に届く途中）で、折れがステップの中に入る事ではない。
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

_spec = importlib.util.spec_from_file_location("m46b", os.path.join(os.path.dirname(os.path.abspath(__file__)), "482_46b_two_phase_1d.py"))
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)

NG = 16
MICRO = 4096
JS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
JREF = 2048


class MFast(B.M1D):
    """係数が動かない式に、粘性の係数の人工の速い変化を 1 回入れた物（感度の行）。"""

    def __init__(self, *a, eps=None, tk=None, **k):
        super().__init__(*a, **k)
        self.eps, self.tk = eps, tk

    def K(self, t):
        Km = super().K(t)
        if self.eps is None or t <= self.tk:
            return Km
        return Km * (1.0 + 9.0 * (1.0 - 1.0 / (1.0 + (t - self.tk) / (self.eps * self.h))))


def model(ratio, mur, cls=B.M1D, **kw):
    md = cls(NG, ratio, mur, 0.0, **kw)
    md.delta = md.h / MICRO
    return md


def errs(md, js=JS, jref=JREF):
    ref = md.run("R2", jref, "dm")
    return [md.err(md.run("R2", j, "dm"), ref) for j in js], ref


def tools():
    ok = {}
    e, _ = errs(model(1.0, 1.0))
    o = B.orders(e)
    ok["V1"] = all(1.9 <= x <= 2.1 for x in o)
    print("(V1) 係数が動かない時の次数（j = 1 → 256）：%s  %s" % ("・".join("%.2f" % x for x in o), "当たり" if ok["V1"] else "外れ"))
    md = B.M1D(32, 10.0, 1.0, B.PHASES[1])
    t0 = B.smooth_t0(md)
    fm = B.defect_formulas(md, t0)
    s0 = float(np.linalg.norm(fm["R1p"]))
    w = 0.0
    for f in B.FORMS:
        nf = float(np.linalg.norm(fm[f]))
        w = max(w, float(np.linalg.norm(B.local_defect(md, f, t0, 6.25e-8) - fm[f])) / (nf if nf > 1e-9 * s0 else s0))
    ok["V2"] = w <= 5e-3
    print("(V2) 密度比 10・粘度比 1、τ = 6.25e-8 での、差 ÷ 物差し の最大 %.1e  %s" % (w, "当たり" if ok["V2"] else "外れ"))
    good = True
    for ratio, mur in READ:
        md = model(ratio, mur)
        ref = md.run("R2", JREF, "dm")
        good = good and md.err(md.run("R2", JREF // 2, "dm"), ref) <= 0.2 * md.err(md.run("R2", 256, "dm"), ref)
    ok["V3"] = bool(good)
    print("(V3) 参照の確かめ（値は出さない）  %s" % ("当たり" if ok["V3"] else "外れ"))
    of, _ = errs(model(1.0, 1.0, cls=MFast, eps=0.01, tk=3.0 / NG))
    os_, _ = errs(model(1.0, 1.0, cls=MFast, eps=10.0, tk=3.0 / NG))
    pf, ps = B.orders(of), B.orders(os_)
    ok["S1 感度"] = pf[0] <= 1.5 and pf[-1] >= 1.8 and all(1.8 <= x <= 2.2 for x in (ps[0], ps[-1]))
    print("(S1 感度) 人工の速い変化：ε = 1/100 の次数 %s ｜ ε = 10 の次数 %s  %s" % (
        "・".join("%.2f" % x for x in pf), "・".join("%.2f" % x for x in ps), "当たり" if ok["S1 感度"] else "外れ"))
    fin = True
    for ratio, mur in READ:
        md = model(ratio, mur)
        e, _ = errs(md, js=(1, 2), jref=8)
        fin = fin and all(math.isfinite(x) for x in e)
    ok["V4"] = bool(fin)
    print("(V4) 通し（値は出さない）：有限 %s  %s" % (fin, "当たり" if ok["V4"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k_, "当たり" if v else "外れ") for k_, v in ok.items()))
    return ok


READ = ((2.0, 1.0), (10.0, 1.0), (100.0, 1.0), (1000.0, 1.0), (1.0, 55.0))


def main():
    res = {}
    md = B.M1D(32, 1e3, 1.0, B.PHASES[1])
    t0 = B.smooth_t0(md)
    fm = B.defect_formulas(md, t0)
    s0 = float(np.linalg.norm(fm["R1p"]))
    w, row = 0.0, []
    for f in B.FORMS:
        Dn = B.local_defect(md, f, t0, 6.25e-8)
        nf = float(np.linalg.norm(fm[f]))
        rel = float(np.linalg.norm(Dn - fm[f])) / (nf if nf > 1e-9 * s0 else s0)
        w = max(w, rel)
        row.append("%s ‖D‖ 数値 %.3e・式 %.3e（差 ÷ 物差し %.1e）" % (f, float(np.linalg.norm(Dn)), nf, rel))
    res["X1"] = w <= 0.03
    print("(X1) 密度比 1000、粘度比 1、τ = 6.25e-8：%s" % " ｜ ".join(row))
    a_ok, b_ok, c_ok = True, True, True
    for ratio, mur in READ:
        e, _ = errs(model(ratio, mur))
        o = B.orders(e)
        key = ratio if mur == 1.0 else mur
        marks = []
        for k, j in enumerate(JS[:-1]):
            sv = key / (2.0 * j)
            if sv <= 0.6:
                good = 1.8 <= o[k] <= 2.2
                if mur == 1.0:
                    a_ok = a_ok and good
                else:
                    c_ok = c_ok and good
                marks.append("%.2f［s %.2g：%s］" % (o[k], sv, "○" if good else "×"))
            elif sv >= 30.0 and mur == 1.0:
                good = o[k] <= 1.35
                b_ok = b_ok and good
                marks.append("%.2f［s %.3g：%s］" % (o[k], sv, "○" if good else "×"))
            else:
                marks.append("%.2f" % o[k])
        print("(X2) 密度比 %g、粘度比 %g：誤差（j = 1・256）%.2e・%.2e、次数（j = 1 → 256）：%s" % (ratio, mur, e[0], e[-1], "・".join(marks)))
    res["X2a"], res["X2b"], res["X3a"] = bool(a_ok), bool(b_ok), bool(c_ok)
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v else "外れ") for k_, v in res.items()))


if __name__ == "__main__":
    from _template import entry
    entry(tools, main)
