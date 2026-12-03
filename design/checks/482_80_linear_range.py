"""#482 順 80：線形化が成り立つ範囲 ―― 式の 1 ステップ `L_k` と、試作の 1 ステップ（`S1Box.step`）を、擾乱の大きさを変えて照らす。門つき（`_template.entry4`）。
**試作のコードは、読む・呼ぶだけ。新しい方式の候補は出さない。未監修。**

読んだコード（本文は #518 の 42 節。条件の分岐を 1 行ずつ）
  `prototypes/mac_v3/grid3.py`：`phase_flux` 185〜205 行（193 行：風上の向きは、運ぶ速度の符号 `un > 0`。201 行：風上のセルが純セル〔f ≤ 0 か f ≥ 1〕なら、流束はそのセルの f × 体積の流束＝PLIC を使わない）、
    `_sweep0` 216 行（`f ← f − dφ/V + c dΦ/V`：純セル〔f = 1・c = 1、f = 0・c = 0〕で、風上も同じ純セルなら、f は厳密に変わらない）、`Transport3Box.step` 265 行（`c = (f > 0.5)`）。
  `prototypes/mac_v3/ka.py`：`uniform_cells` 31〜49 行（相対 1e-12 で密度が同じ）、`carry` 102〜106 行（提供側は流束の符号）。
  `prototypes/mac_v3/stage1.py`：`y7_run` 503〜545 行（毎ステップの `r`・`r_step1`・`unperturbed_dev_max` を記録に残す）。

式（42.1 節）
  (L1) 最初の 1 ステップ：擾乱で替わる分岐は、運ぶ速度の符号だけ。予測の速度の擾乱 `δU^h = (I + (τ/2)P₀A)δu` が 1 より十分小さければ、分岐は替わらない：`max|δU^h| ≪ 1`。
  (L2) 2 周期目から：縁が格子の面を通る時刻が、列ごとに `ε h`（ε = 縁の位置のずれ ÷ h）だけずれる。縁の先のセルに重い相が `ε` だけ入ると、その面の質量は `ρ₂(1 + ε r)`。
       `(τ/2)‖A₀‖ = C r/(2(1 + ε r))`：`ε r ≪ 1` の間だけ、同期した基の状態のまわりの線形化が成り立つ。`ε r ≫ 1` では `C/(2ε)`（密度比に依らない）。

実行（1 回の起動に 1 種類）
  `--tools`
    (T1) 答えの分かっている行：N = 32、密度比 1e3、K-A、k = 0、擾乱 L の型、`max|δU^h|` = 1e-3 になる大きさで、片側の差分の応答と `L₀δu` の差 ≤ 1e-2（相対、質量のノルム。36 節の道具の行 T4 は中心差分で 5.5e-5）。
    (S1 感度) 同じ配置で `max|δU^h|` = 3（運ぶ速度の符号が替わる面が出る）にすると、差が 0.1 以上。物差しが、線形の外を見分ける。
  `--read`：見込みは PRED。
  `--measure desync`：縁をずらした基の状態での `‖L₀‖`（測るだけ）。

実行の記録（コミット 1eb22ec の時点の台本。`--tools`・`--read`・`--ack`・`--measure desync` を、それぞれ別の命令で）
  `--tools`（1 回で全て当たり）：(T1) 差 2.38e-05 ｜ (S1 感度) max|δU^h| = 3 で差 1.39e-01
  `--read`（見込み 4 本：当たり 3〔N1・N2・N4〕、**外れ 1〔N3〕**）
    N1 密度比 1e6・max|δU^h| = 1e-3：差 L 7.282e-07（擾乱の速度の最大 1.10e-08）・S 1.023e-06（1.37e-08）
    N2 密度比 1e4・max|δU^h| = 0.02：差 1.478e-04（擾乱の速度の最大 2.19e-05。37.1 節の目安 3.2e-7 の 69 倍）
    N3 密度比 1e4・max|δU^h| = 0.5：差 4.317e-03（擾乱の速度の最大 5.48e-04）：線「5e-2 以上」の外
    N4 密度比 1e6・ε r = 0.01・1・100：(τ/2)‖A₀‖ 1.2376e+05・6.2500e+04・1.2377e+03、× (1 + ε r) ÷ (C r/2) = 1.000・1.000・1.000、‖L₀‖ 4.2078e+02・1.5024e+03・1.0351e+01
  `--measure desync`（測るだけ。ε r = 0・1e-3・1e-2・0.1・1・10・100・1e4）
    密度比 1e4：(τ/2)‖A₀‖ 1.2501e+03・1.2488e+03・1.2377e+03・1.1364e+03・6.2509e+02・1.1371e+02・1.2440e+01・1.2501e+03 ｜ ‖L₀‖ 5.8705・4.1169・4.2103・7.1179・14.931・2.6021・1.0000・5.8705
    密度比 1e6：(τ/2)‖A₀‖ 1.2500e+05・1.2488e+05・1.2376e+05・1.1364e+05・6.2500e+04・1.1364e+04・1.2377e+03・1.2561e+01 ｜ ‖L₀‖ 588.38・408.67・420.78・723.77・1502.4・250.77・10.351・1.0000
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


M74 = _load("m74_for80", "482_74_p1c_specific_term.py")
Mode = M74.Mode

PRED = {
    "N1 式の L₀ は、密度比 1e6 でも、小さい擾乱で、試作の 1 ステップと合う": {
        "線": "N = 32、K-A、P1c、k = 0、密度比 1e6、擾乱 L・S の型、`max|δU^h|` = 1e-3 になる大きさ：片側の差分の応答と `L₀δu` の差（相対、質量のノルム）が、2 本とも 2e-2 以下",
        "見積もり": "(L1)：分岐が替わらなければ、1 ステップは擾乱について滑らか。2 次の項は `max|δU^h|` の程度（1e-3）。解き手の許容 1e-11 による雑音は、擾乱 1e-8 に対して 1e-3 の程度",
        "感度": "S1 感度",
        "時刻": "該当しない：1 ステップ（k = 0 は、縁が面の上に在るステップ）",
    },
    "N2 37.1 節の目安（2/(C r)²）より 2 桁大きい擾乱でも、線形": {
        "線": "N = 32、K-A、P1c、k = 0、密度比 1e4、擾乱 L の型、`max|δU^h|` = 0.02 になる大きさ：差が 5e-2 以下。その時の擾乱の速度の最大は、3.2e-7 の 10 倍以上",
        "見積もり": "(L1)。縁の先のセルは f = 0 のままで（風上が f = 0 なら流束 0）、最初の 1 ステップでは、質量の擾乱は縁のセル（基の質量が重い）にしか出ない",
        "感度": "S1 感度",
        "時刻": "該当しない",
    },
    "N3 予測の速度の擾乱が 1 の程度になると、線形から外れる": {
        "線": "同じ配置で `max|δU^h|` = 0.5：差が 5e-2 以上",
        "見積もり": "2 次の項は `max|δU^h|` の程度",
        "感度": "S1 感度",
        "時刻": "該当しない",
    },
    "N4 縁のずれ ε が、率の大きさを 1/(1 + ε r) に下げる": {
        "線": "N = 32、K-A、密度比 1e6、縁の先の列に f = ε を入れた基の状態（ε r = 0.01・1・100）：`(τ/2)‖A₀‖_{M₀} × (1 + ε r) ÷ (C r/2)` が、3 つとも [0.5, 2]",
        "見積もり": "(L2)：軽い面の質量が `ρ₂(1 + ε r)` になり、入る重い相の質量 `Cρ₁/2` との比が下がる",
        "感度": "S1 感度",
        "時刻": "該当しない（ε = 0 が、縁が面の上に在る配置。ε > 0 は、面からずれた配置）",
    },
}


def one_sided(md, form, k, du, dv, eps, tol=1e-11):
    """試作の `S1Box.step` の、一様な流れのまわりの片側の差分の応答。"""
    from prototypes.mac_v3.grid3 import S1Box
    n = md.n
    one, zero = np.ones((n, n)), np.zeros((n, n))
    I = S1Box(md.g, tol=tol, uref=1.0, carry=md.carry, form=form)
    _, U2, V2 = I.step(md.f[k].copy(), one + eps * du, zero + eps * dv, 0.0, md.dt)
    return (U2 - 1.0) / eps, V2 / eps


def mismatch(md, ic, target):
    """`max|δU^h|` が target になる大きさ eps で、実際の応答と L₀δu の差（相対）。戻り値：(差, eps × 擾乱の速度の最大)。"""
    du, dv = md.y7_init(ic, eps=1.0)
    z0 = md.coords(du, dv)
    P0, P2, Ak, Tk, Gk = md.parts[0]
    zU = z0 + 0.5 * md.dt * (P0 @ (Ak @ z0))
    a1 = float(max(np.abs(f).max() for f in md.fields(zU)))
    eps = target / a1
    au, av = one_sided(md, "P1c", 0, du, dv, eps)
    return M74.rel_m(md, 1, md.Lc[0] @ z0, md.coords(au, av)), eps * float(max(np.abs(du).max(), np.abs(dv).max()))


def desync(n, ratio, eps_f, m=None, carry="KA"):
    """縁の先の列に f = eps_f を入れた基の状態での、(τ/2)‖A₀‖ と ‖L₀‖（P1c）。"""
    m = m or n // 16
    md = Mode(n, ratio, m, carry)
    if eps_f > 0:
        md.f[0] = md.f[0].copy()
        md.f[0][3 * n // 8, :] = eps_f
        one, zero = np.ones((n, n)), np.zeros((n, n))
        f1, _, _ = md.T.step(md.f[0], one.copy(), zero.copy(), one.copy(), zero.copy(), md.dt)
        md.f[1] = np.asarray(f1, float)
    P0, P1, A0, T0 = md.P(0), md.P(1), md.A(0), md.Tm(0)
    w0, w1 = md.mass(0), md.mass(1)
    nrm = lambda B, wi, wo: float(np.linalg.norm(np.sqrt(wo)[:, None] * B / np.sqrt(wi)[None, :], 2))   # noqa: E731
    L0 = P1 @ T0 @ (np.eye(md.nz) - 0.5 * md.dt * (np.eye(md.nz) - P0) @ A0)
    return 0.5 * md.dt * nrm(A0, w0, w0), nrm(L0, w0, w1)


def tools():
    ok = {}
    md = Mode(32, 1e3, 2, "KA").build()
    t1, _ = mismatch(md, "L", 1e-3)
    ok["T1"] = t1 <= 1e-2
    print("(T1) 密度比 1e3・擾乱 L・max|δU^h| = 1e-3：片側の差分の応答と L₀δu の差 %.2e  %s" % (t1, "当たり" if ok["T1"] else "外れ"))
    s1, _ = mismatch(md, "L", 3.0)
    ok["S1 感度"] = s1 >= 0.1
    print("(S1 感度) 同・max|δU^h| = 3：差 %.2e  %s" % (s1, "当たり" if ok["S1 感度"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


def main():
    md6 = Mode(32, 1e6, 2, "KA").build()
    n1 = [mismatch(md6, ic, 1e-3) for ic in ("L", "S")]
    print("    N1 密度比 1e6・max|δU^h| = 1e-3：差 L %.3e（擾乱の速度の最大 %.2e）・S %.3e（%.2e）" % (n1[0][0], n1[0][1], n1[1][0], n1[1][1]), flush=True)
    md4 = Mode(32, 1e4, 2, "KA").build()
    n2 = mismatch(md4, "L", 0.02)
    n3 = mismatch(md4, "L", 0.5)
    print("    N2 密度比 1e4・max|δU^h| = 0.02：差 %.3e（擾乱の速度の最大 %.2e。37.1 節の目安 3.2e-7 の %.0f 倍）" % (n2[0], n2[1], n2[1] / 3.2e-7), flush=True)
    print("    N3 密度比 1e4・max|δU^h| = 0.5：差 %.3e（擾乱の速度の最大 %.2e）" % (n3[0], n3[1]), flush=True)
    vals = []
    for er in (0.01, 1.0, 100.0):
        a0, l0 = desync(32, 1e6, er / 1e6)
        vals.append(a0 * (1.0 + er) / (0.25 * 1e6 / 2.0))
        print("    N4 密度比 1e6・ε r = %g：(τ/2)‖A₀‖ %.4e ｜ × (1 + ε r) ÷ (C r/2) = %.3f ｜ ‖L₀‖ %.4e" % (er, a0, vals[-1], l0), flush=True)
    out = {"N1 式の L₀ は、密度比 1e6 でも、小さい擾乱で、試作の 1 ステップと合う": all(v[0] <= 2e-2 for v in n1),
           "N2 37.1 節の目安（2/(C r)²）より 2 桁大きい擾乱でも、線形": n2[0] <= 5e-2 and n2[1] >= 3.2e-6,
           "N3 予測の速度の擾乱が 1 の程度になると、線形から外れる": n3[0] >= 5e-2,
           "N4 縁のずれ ε が、率の大きさを 1/(1 + ε r) に下げる": all(0.5 <= v <= 2.0 for v in vals)}
    for k, v in out.items():
        print("(%s)  %s" % (k[:2], "当たり" if v else "外れ"))
    return out


def main_desync():
    """測るだけ：縁のずれ ε と、(τ/2)‖A₀‖・‖L₀‖（P1c・K-A、N = 32、m = 2）。"""
    for ratio in (1e4, 1e6):
        for er in (0.0, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0, 1e4):
            a0, l0 = desync(32, ratio, er / ratio)
            print("    密度比 %g・ε r = %g（ε = %.1e）：(τ/2)‖A₀‖ %.4e ｜ ‖L₀‖ %.4e" % (ratio, er, er / ratio, a0, l0), flush=True)


if __name__ == "__main__":
    entry4(tools, main, {"desync": main_desync}, PRED, __file__)
