"""#482 順 98 (i)：界面の条件を入れた CCD の閉じ方（点の値の式）の、保存の破れの h の次数。門つき（`_template.entry6`）。
**方式：CCD〔結合〕＝ライブラリの Chu・Fan の系 + 順 94 の「各側 2 節点・条件 2 つ」の一意な閉じ方（55 節の (a) の 4 本と同じ空間）。
解く段は組まない（微分の作用素を、条件を満たす既知の関数に当てるだけ）。ライブラリのコードは、呼ぶだけ。新しい方式の候補は出さない。未監修。**

読んだコード：`design/checks/482_94_interface_ccd.py`（この台本が関数を読み込む：`with_closures`・`geometry`・`piecewise`・`Plus`・`UM`。その頭の注の「読んだコード」のとおり、
  `basilisk_cupy/discretization/ccd.py` 48〜49・98〜115 行の写し `periodic_MR` と、道具の行 T1〔ライブラリの `D1`・`D2` と一致〕）。**分岐：壁の行は使わない。**

式（57.1 節）
  `g = βu″`（= 右辺 f）。節点の重み h での和 `S = Σ_i h β_i (D₂^Γ u)_i`。周期で流束 `βu′` が連続なら `∫g = 0`。
  節点の和は、区間 `[x_i − h/2, x_i + h/2]` に節点の値を当てる求積。界面（節点 j と j+1 の間、位相 a）で g が跳ぶと、
      **`Σ_i h g(x_i) − ∫g = −h Σ_界面 (½ − a)[g] + O(h²)`**、 `[g]` = 右 − 左。
  `D₂^Γ u = u″ + O(h³)`（界面の両隣の 4 節点。51 節）なので、`S` にも同じ 1 次の項が出る。**`[g] = 0` なら 1 次の項は消える。**

実行（1 回の起動に 1 種類）
  `--tools`
    (T1) 求積の式の確かめ（作用素なし）：厳密な `βu″` の節点の和 ÷ h が、`−Σ(½ − a)[g]` と 5 % 以内（n = 336、位相 3 つ、比 2 組）。
    (S1 感度) 界面の無い滑らかな周期の関数では、`u″` の節点の和 ÷（h × u″ の最大）が 1e-10 以下：物差しが、跳びの有無を見分ける。
  `--read`：見込みは PRED。

実行の記録
  `--tools`（コミット 032d269）：(T1) 2.87e-2 ｜ (S1 感度) 3.3e-14。全て当たり。
  `--read`（コミット 032d269。見込み 2 本とも当たり）
    C1（6 組）：傾き 0.95〜1.02、n = 336 の `S/h ÷ 式` 0.9713〜1.0117（例：a = 0.2・0.6、ρ = (0.02, 15)：S = 23.01・12.71・8.781・6.707、式 2270.8）。
    C2（6 組。`[βu″] = 0`）：傾き 1.84〜2.10。大きさは C1 の 1e-4〜1e-2 倍（同じ位相・ρ₁ の n = 336：6.7e-4 対 6.7、0.17 対 22）。
"""

from __future__ import annotations

import importlib.util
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

_spec = importlib.util.spec_from_file_location("ic94", os.path.join(_here, "482_94_interface_ccd.py"))
IC = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(IC)

GRIDS = IC.GRIDS                      # 96・176・256・336（界面の物理の位置と位相が同じ）
PHASES = IC.PHASES                    # (0.2, 0.6)・(0.4, 0.8)・(0.8, 0.4)
RATIOS = ((0.02, 15.0), (50.0, 0.07))  # (ρ₁, ρ₂)：β⁻ = ρ₁、β⁺ = 1。u⁺″(Γ) = ρ₂ u⁻″(Γ)：`[βu″] = (ρ₂ − ρ₁) u⁻″(Γ) ≠ 0`

TOOLS = {
    "T1": {"長さ": "該当しない：静的な関数の求積（n = 336）"},
    "S1 感度": {"長さ": "該当しない：静的（n = 96）"},
}

PRED = {
    "C1 保存の破れ（節点の重みでの和）は、h の 1 次で、係数は −Σ(½ − a)[βu″]": {
        "線": "条件を満たす区分的に滑らかな関数（`[βu″] ≠ 0`）、位相 3 つ・比 2 組：`S = Σ h β (D₂^Γ u)` について、(i) 傾き（格子 96〜336 の最後の 2 組）が 1 ± 0.15、(ii) n = 336 での `S/h` が `−Σ(½ − a)[βu″]` と 5 % 以内。全ての組で",
        "見積もり": "節点の和は、跳びの在る関数の求積として 1 次。作用素の誤差の寄与は 4 節点 × h × h³ = h⁴",
        "感度": "S1 感度",
        "時刻": "該当しない：静的（界面の物理の位置・位相は、482_94 の道具の行 T5 の格子）",
        "退化": "`Σ(½ − a)[βu″]` の大きさが、個々の項の大きさの 1 % より小さい組（2 つの界面で打ち消す）は「読めない」",
        "床": 1e8,       # 最小の読む量：n = 336 の S（h × 0.1 × 跳び〔数百〕= 0.1 の程度）÷ 和の丸め（1e-12）を、3 桁下げた
    },
    "C2 `[βu″] = 0` の関数では、1 次の項が消える": {
        "線": "界面で `βu″` が連続な関数（ρ₂ = ρ₁）、位相 3 つ・比 2 組：`S` の傾き（最後の 2 組）が 1.6 以上。全ての組で",
        "見積もり": "1 次の項の係数 `[βu″]` が 0。次は `[(βu″)′]` に比例する h² の項（係数は位相の 2 次式で、0 に近い位相が在りうる：その時は傾きが 2 より大きい）",
        "感度": "S1 感度",
        "時刻": "該当しない",
        "退化": "`|S|` が、`h × βu″ の最大` の 1e-11 倍より小さい組は「読めない」",
        "床": 1e4,       # 最小の読む量：h² × 跳び（1e-5 × 1e4 = 0.1 の程度から、位相で 2 桁小さい時 1e-3）÷ 丸め 1e-12、を 5 桁下げた
    },
}


def setup(n, ph, rho, k2=1.0):
    """(節点, β, 厳密な u・u′・u″, 界面の情報)。rho = (1, ρ₁, ρ₂)。k2：u⁺″ の倍率の外し（1 で ρ₂ どおり）。"""
    j1, j2, a1, a2, g1, g2 = IC.geometry(n, ph)
    up = IC.Plus(g1, g2, rho, k2, 0.0)
    x, plus, f = IC.piecewise(n, ph, up)
    beta = np.where(plus, 1.0, rho[1])
    jump1 = float(up.d(g1, 2)) - rho[1] * float(IC.UM.d(g1, 2))      # 界面 1：右が +。[g] = β⁺u⁺″ − β⁻u⁻″
    jump2 = rho[1] * float(IC.UM.d(g2, 2)) - float(up.d(g2, 2))      # 界面 2：右が −
    coef = -((0.5 - a1) * jump1 + (0.5 - a2) * jump2)
    return x, beta, f, coef, (jump1, jump2, a1, a2)


def S_exact(n, ph, rho):
    x, beta, f, coef, info = setup(n, ph, rho)
    return float(np.sum(beta * f[2]) / n), coef, info


def S_op(n, ph, rho):
    x, beta, f, coef, info = setup(n, ph, rho)
    M, R, pw, un = IC.with_closures(n, ph, rho, 2, 2)
    y = np.linalg.solve(M, R @ f[0])
    return float(np.sum(beta * y[1::2]) / n), coef, info, float(np.abs(beta * f[2]).max())


def tools():
    ok = {}
    worst = 0.0
    for ph in PHASES:
        for r12 in RATIOS:
            s, coef, info = S_exact(GRIDS[-1], ph, (1.0,) + r12)
            worst = max(worst, abs(s * GRIDS[-1] / coef - 1.0))
    ok["T1"] = worst <= 0.05
    print("(T1) 厳密な βu″ の節点の和 ÷ h と、−Σ(½ − a)[g] の相対の差の最大 %.2e  %s" % (worst, "当たり" if ok["T1"] else "外れ"))
    n = 96
    x = np.arange(n) / n
    q = IC.UM.d(x, 2)
    s1 = abs(float(np.sum(q) / n)) / (float(np.abs(q).max()) / n)
    ok["S1 感度"] = s1 <= 1e-10
    print("(S1 感度) 滑らかな周期の関数の u″ の節点の和 ÷（h × 最大）%.1e  %s" % (s1, "当たり" if ok["S1 感度"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


def main():
    res = {}
    okC1, okC2 = True, True
    for ph in PHASES:
        for r12 in RATIOS:
            rho = (1.0,) + r12
            vals = [S_op(n, ph, rho) for n in GRIDS]
            S = [v[0] for v in vals]
            coef, info = vals[-1][1], vals[-1][2]
            sl = IC.last_two([abs(v) for v in S])
            ratio = S[-1] * GRIDS[-1] / coef
            unread = abs(coef) < 0.01 * max(abs(0.5 - info[2]) * abs(info[0]), abs(0.5 - info[3]) * abs(info[1]))
            hit = (not unread) and all(abs(v - 1.0) <= 0.15 for v in sl) and abs(ratio - 1.0) <= 0.05
            okC1 = okC1 and hit
            print("C1 a = %.1f・%.1f ρ = (%g, %g)：S = %s、傾き %.2f・%.2f、S/h ÷ 式 = %.4f（式 %.4e、跳び %.3e・%.3e）  %s"
                  % (ph[0], ph[1], r12[0], r12[1], "・".join("%.3e" % v for v in S), sl[0], sl[1], ratio, coef, info[0], info[1], "読めない" if unread else ("当たり" if hit else "外れ")))
            rho0 = (1.0, r12[0], r12[0])                    # ρ₂ = ρ₁：βu″ が連続
            vals = [S_op(n, ph, rho0) for n in GRIDS]
            S = [v[0] for v in vals]
            sl = IC.last_two([abs(v) for v in S])
            unread = min(abs(v) for v in S) < 1e-11 * vals[-1][3] / GRIDS[-1]
            hit = (not unread) and all(v >= 1.6 for v in sl)
            okC2 = okC2 and hit
            print("C2 a = %.1f・%.1f ρ₁ = ρ₂ = %g：S = %s、傾き %.2f・%.2f  %s"
                  % (ph[0], ph[1], r12[0], "・".join("%.3e" % v for v in S), sl[0], sl[1], "読めない" if unread else ("当たり" if hit else "外れ")))
    res["C1 保存の破れ（節点の重みでの和）は、h の 1 次で、係数は −Σ(½ − a)[βu″]"] = okC1
    res["C2 `[βu″] = 0` の関数では、1 次の項が消える"] = okC2
    return res


if __name__ == "__main__":
    entry6(tools, main, {}, PRED, TOOLS, __file__)
