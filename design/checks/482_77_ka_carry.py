"""#482 順 77・78：K-A の運ぶ値の式（`prototypes/mac_v3/ka.py` の `carry`）と、P1c の `P₂Tg` が提供側で消え、K-A で残る理由。
門つき（`_template.entry4`：1 回の起動に 1 種類の行）。**試作のコードは、読む・呼ぶだけ。新しい方式の候補は出さない。未監修。**

読んだコード（本文は #518 の 39・40 節）
  `prototypes/mac_v3/ka.py`：`carry` 88〜117 行（103〜106 行：G・D・U と、内部の面の条件。107〜112 行：`δ = (1 − C)/6 [(2 − C) a + (1 + C) b]`、`a = q_D − q_G`、`b = q_G − q_U`、
    `C = |Φ|/h²`。116 行：内部の面は `q_G + δ`、帯の面は `q_G`。制限は無い）、`uniform_cells` 31〜49 行（ρ(fⁿ) が 3 × 3 の近傍と相対 1e-12 で同じ）、`cv_masks` 52〜64 行（制御体積は、両側のセルが一様な時だけ内部）。
  `prototypes/mac_v3/grid3.py`：`_sweep0` 209〜246 行（217 行：質量の流束 `M = ρ₁φ + ρ₂(Φ − φ)`。220・237 行：双対の面の流束は、セルの面の流束の平均。222〜226・240〜244 行：運動量の流束 = 流束 × 運ぶ値。
    運ぶ値は、ステップの始めの速度。234 行：`p ← p − dF + K u⁰`）、`Transport3Box.step` 262〜（267〜272 行：集合は fⁿ から 1 回だけ）。

式（40.1 節）
  補題 78-1：運ぶ速度が一様で、全ての双対の面で「双対の質量の流束 = 提供側の制御体積の双対の密度 × 体積の流束」が成り立つ時（Y7 の k = 0：全てのセルが純セル）、提供側の輸送は、
    運動量 `p = M₀u` の上で、一定の係数のずらし `p′ = p − C(p − p_上流)`。ずらしは離散の勾配と交換するので、`T M₀⁻¹VGq = M₂⁻¹VG(q − C(q − q_上流))`：新しい質量での勾配で、`P₂` で消える。
  K-A：内部の面だけに補正 `δ` が掛かる。一様な密度の領域の奥では、やはり一定の係数（3 次の風上寄り）で、勾配と交換する。**帯の面（提供側）と内部の面（K-A）が切り替わる所で、交換しない。**

実行（1 回の起動に 1 種類）
  `--tools`
    (T1) 提供側・k = 0：乱数のセルの場 q で、`T M₀⁻¹VGq` と `M₂⁻¹VG(q − C(q − q_上流))` の差 ≤ 1e-10（相対）。`P₂ T M₀⁻¹VGq` ≤ 1e-10（相対）。密度比 1e3・1e6、m = 4。
    (T2) K-A の式：密度が一様な領域の奥に台を持つ、y に一様な u の場で、試作の `Transport3Box(carry="KA").step` の結果と、`u_i − C(c_i − c_{i−1})`（`c_k = u_k + δ_k`、C = 0.25）の差 ≤ 1e-12。
    (S1 感度) (T1) の物差しを、提供側・k = 1（混ざったセルが在る）に当てると、`P₂ T M₀⁻¹VGq` は 1e-6 以上（相対）。物差しが、交換する・しないを見分ける。
  `--read`：見込みは PRED。
  `--measure norms`：`‖T_KA − T_donor‖`・`‖T_KA‖`（質量のノルム、波数ごと）。

実行の記録（コミット f3af8d2。`--tools`・`--read`・`--ack`・`--measure norms` を、それぞれ別の命令で）
  `--tools`（1 回で全て当たり）
    (T1) 提供側・k = 0：差・残り（相対、最大）4.1e-13  当たり ｜ (T2) K-A の式と試作の輸送の差 2.2e-16  当たり ｜ (S1 感度) 提供側・k = 1 の残り 7.88e-03  当たり
  `--read`（見込み 3 本とも当たり）
    密度比 1e3・K-A・k = 0：離れた q 2.2e-14・1.3e-14・1.3e-14 ｜ 切り替えの近くの q 1.3036e-02・8.7945e-03・3.6196e-03 ｜ 同じ q を提供側で 1.3e-14・1.2e-14・7.4e-15
    密度比 1e6・K-A・k = 0：離れた q 5.5e-13・4.0e-13・4.4e-13 ｜ 切り替えの近くの q 1.3036e-02・8.7946e-03・3.6193e-03 ｜ 同じ q を提供側で 3.5e-13・5.1e-13・2.2e-13
  `--measure norms`（測るだけ）：密度比 1e3・1e6 × m = 1・4・16・31 × k = 0〜3 の 32 組の全てで、‖Δ‖ = 0.1480、‖T_KA‖ = 1.000000、‖T_提供側‖ = 1.000000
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


M74 = _load("m74_for77", "482_74_p1c_specific_term.py")
Mode = M74.Mode

PRED = {
    "Q1 K-A でも、切り替えから離れた所の勾配は、輸送の後も勾配（P₂ で消える）": {
        "線": "N = 64、m = 4、K-A、k = 0、密度比 1e3・1e6：列 36〜56 だけに台を持つ乱数のセルの場 q（3 本ずつ）で、`‖P₂ T M₀⁻¹VGq‖ ÷ ‖M₀⁻¹VGq‖`（質量のノルム）が全て 1e-9 以下",
        "見積もり": "帯の縁は列 8・24。一様でないセルは列 7・8・23・24、切り替えは列 6〜12・22〜28 の中。列 34〜58 の面は全て内部で、K-A は一定の係数：勾配と交換する",
        "感度": "S1 感度",
        "時刻": "該当しない：1 ステップの作用素（k = 0 は、縁が面の上に在るステップ）",
    },
    "Q2 切り替えの近くの勾配は、K-A の輸送の後に、勾配でない部分を残す": {
        "線": "同じ配置：列 24〜27 だけに台を持つ乱数の q（3 本ずつ）で、同じ比が全て 1e-3 以上。提供側では、同じ q で 1e-10 以下",
        "見積もり": "帯の面（提供側の値）と内部の面（K-A の値）の境で、補正の流束 `M δ` が途中で切れる：残りは `(1 − C)/6` × 勾配の差分の程度",
        "感度": "S1 感度",
        "時刻": "該当しない",
    },
    "Q3 残りは、密度比に依らない割合（‖P₂TG₀‖ ∝ ‖G₀‖ ∝ 密度比）": {
        "線": "Q2 の比（列 24〜27 の q、同じ乱数の種）が、密度比 1e3 と 1e6 で、互いに 5 % 以内",
        "見積もり": "軽い側の運動量 `ρ₂ g = (τ/2)Gp` の上の一定の係数の作用素なので、割合は密度比に依らない。36.3 節：0.588/80.4 = 588.5/8.04e4 = 0.0073",
        "感度": "S1 感度",
        "時刻": "該当しない",
    },
}


def cell_shift(md):
    """セルの場の座標（2n）で、上流（x の負の側）の値を取る作用素。"""
    n = md.n
    S = np.zeros((2 * n, 2 * n))
    for b in range(2):
        for i in range(n):
            S[b * n + i, b * n + (i - 1) % n] = 1.0
    return S


def grad_field(md, k, q):
    D, G = md.DG()
    return (md.g.V / md.mass(k)) * (G @ q)


def ratio_after(md, k, q):
    """‖P₂ T M₀⁻¹VGq‖_{M₂} ÷ ‖M₀⁻¹VGq‖_{M₀}。"""
    P0, P2, Ak, Tk, Gk = md.parts[k]
    u = grad_field(md, k, q)
    w0 = md.mass(k)
    w2 = md.mass(k + 1) if k < 3 else md.Sb.T @ md.mass(0)
    out = P2 @ (Tk @ u)
    return math.sqrt(float((w2 * out * out).sum()) / float((w0 * u * u).sum()))


def supported(md, cols, seed):
    n = md.n
    rng = np.random.default_rng(seed)
    q = np.zeros(2 * n)
    for b in range(2):
        q[b * n + np.array(cols)] = rng.standard_normal(len(cols))
    return q


def ka_formula(u, C):
    a = np.roll(u, -1) - u
    b = u - np.roll(u, 1)
    c = u + (1.0 - C) / 6.0 * ((2.0 - C) * a + (1.0 + C) * b)
    return u - C * (c - np.roll(c, 1))


def tools():
    ok = {}
    w1 = 0.0
    s1 = None
    for ratio in (1e3, 1e6):
        md = Mode(64, ratio, 4, "donor").build()
        rng = np.random.default_rng(3)
        q = rng.standard_normal(2 * md.n)
        P0, P2, Ak, Tk, Gk = md.parts[0]
        u = grad_field(md, 0, q)
        D, G = md.DG()
        S = cell_shift(md)
        ref = (md.g.V / md.mass(1)) * (G @ (q - 0.25 * (q - S @ q)))
        w0, w2 = md.mass(0), md.mass(1)
        nu = math.sqrt(float((w0 * u * u).sum()))
        w1 = max(w1, math.sqrt(float((w2 * (Tk @ u - ref) ** 2).sum())) / nu, ratio_after(md, 0, q))
        if ratio == 1e3:
            s1 = ratio_after(md, 1, q)
    ok["T1"] = w1 <= 1e-10
    print("(T1) 提供側・k = 0：勾配の輸送と「ずらした勾配」の差・P₂ の後の残り（相対、最大）%.1e  %s" % (w1, "当たり" if ok["T1"] else "外れ"))
    from prototypes.mac_v3.grid3 import Grid3, Transport3Box
    n = 64
    g = Grid3(n, True, True, rho=(1.0, 1e-3))
    T = Transport3Box(g, carry="KA")
    f = np.zeros((n, n))
    f[n // 8: 3 * n // 8, :] = 1.0
    rng = np.random.default_rng(9)
    prof = np.zeros(n)
    prof[40:53] = rng.standard_normal(13)
    u = np.tile(prof[:, None], (1, n))
    one, zero = np.ones((n, n)), np.zeros((n, n))
    _, tu, _ = T.step(f, u.copy(), zero.copy(), one.copy(), zero.copy(), 0.25 / n)
    w2_ = float(np.abs(tu[:, 0] - ka_formula(prof, 0.25))[36:58].max())
    ok["T2"] = w2_ <= 1e-12
    print("(T2) K-A の式（奥の一様な領域、C = 0.25）と、試作の輸送の結果の差 %.1e  %s" % (w2_, "当たり" if ok["T2"] else "外れ"))
    ok["S1 感度"] = s1 is not None and s1 >= 1e-6
    print("(S1 感度) 提供側・k = 1：P₂ の後の残り（相対）%.2e  %s" % (s1, "当たり" if ok["S1 感度"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


def main():
    far, near = list(range(36, 57)), [24, 25, 26, 27]
    rows = {}
    for ratio in (1e3, 1e6):
        mk = Mode(64, ratio, 4, "KA").build()
        mdn = Mode(64, ratio, 4, "donor").build()
        rows[ratio] = {"far": [ratio_after(mk, 0, supported(mk, far, s)) for s in (1, 2, 3)],
                       "near": [ratio_after(mk, 0, supported(mk, near, s)) for s in (1, 2, 3)],
                       "near_donor": [ratio_after(mdn, 0, supported(mdn, near, s)) for s in (1, 2, 3)]}
        print("    密度比 %g・K-A・k = 0：離れた q %s ｜ 切り替えの近くの q %s ｜ 同じ q を提供側で %s"
              % (ratio, "・".join("%.1e" % v for v in rows[ratio]["far"]), "・".join("%.4e" % v for v in rows[ratio]["near"]),
                 "・".join("%.1e" % v for v in rows[ratio]["near_donor"])), flush=True)
    q1 = all(v <= 1e-9 for r in rows.values() for v in r["far"])
    q2 = all(v >= 1e-3 for r in rows.values() for v in r["near"]) and all(v <= 1e-10 for r in rows.values() for v in r["near_donor"])
    q3 = all(abs(a / b - 1.0) <= 0.05 for a, b in zip(rows[1e3]["near"], rows[1e6]["near"]))
    out = {"Q1 K-A でも、切り替えから離れた所の勾配は、輸送の後も勾配（P₂ で消える）": q1,
           "Q2 切り替えの近くの勾配は、K-A の輸送の後に、勾配でない部分を残す": q2,
           "Q3 残りは、密度比に依らない割合（‖P₂TG₀‖ ∝ ‖G₀‖ ∝ 密度比）": q3}
    for k, v in out.items():
        print("(%s)  %s" % (k[:2], "当たり" if v else "外れ"))
    return out


def main_norms():
    """測るだけ：K-A と提供側の輸送の差 Δ のノルム（M₀ → M₂）と、‖T_KA‖・‖T_donor‖。N = 64、k = 0〜3。"""
    for ratio in (1e3, 1e6):
        for m in (1, 4, 16, 31):
            mk = Mode(64, ratio, m, "KA").build()
            mdn = Mode(64, ratio, m, "donor").build()
            dl = [mk.wnorm(mk.parts[k][3] - mdn.parts[k][3], k, k + 1) for k in range(4)]
            tk = [mk.wnorm(mk.parts[k][3], k, k + 1) for k in range(4)]
            td = [mdn.wnorm(mdn.parts[k][3], k, k + 1) for k in range(4)]
            print("    密度比 %g・m = %2d：‖Δ‖ %s ｜ ‖T_KA‖ %s ｜ ‖T_提供側‖ %s"
                  % (ratio, m, "・".join("%.4f" % v for v in dl), "・".join("%.6f" % v for v in tk), "・".join("%.6f" % v for v in td)), flush=True)


if __name__ == "__main__":
    entry4(tools, main, {"norms": main_norms}, PRED, __file__)
