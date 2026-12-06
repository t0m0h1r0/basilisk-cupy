"""#145 その 58 の次の段（F 7450042672、B 7450039982）：A の最小の模型の前に、D が名指す形 (a)・(c) の、係数の確かめ。門つき（`_template.entry6`）。
**方式：(a) は CCD〔結合〕＝ライブラリの Chu・Fan の系 + 界面の両隣の 4 本の行。(c) は CD（2 階の 4 次の Padé）+ 界面の両隣の 2 本の行。
ライブラリのコードは、読むだけ。解く段の模型は組まない（A の仕事）。新しい方式の採用ではない。未監修。**

読んだコード（本文は #518 の 55 節）
  `basilisk_cupy/discretization/ccd_coefficients.py` 28〜33 行：`CCD_WALL["extrapolate"]["I"]`（`f′_0 + (h/6)f″_0 + f′_1 − (h/6)f″_1 = (−2f_0 + 2f_1)/h`。節点 0 が端、1 がその内側。
    上の端では、向きを反転した座標で同じ式：`_closure_rows` 55〜81 行）。**分岐：`dirichlet`・`neumann`・行 II は使わない**。
  `basilisk_cupy/discretization/ccd.py` 48〜49 行・98〜115 行（内部の式：(a) の内部）。
  `prototypes/opclass.py` 100〜105 行（門の参照：(c) の内部の 2 階の Padé の式は、門にはまだ無い）。

名指す形（h = 1 の単位。界面は節点 j と j+1 の間、位置 `(j + a)h`。条件：`u⁺(Γ) = u⁻(Γ)`、`u′⁺(Γ) = ρ₁ u′⁻(Γ)`、ρ₁ = β⁻/β⁺）
  (a) 界面の両隣の 4 本の行 =
      (a-1) 左の側の、ライブラリの `extrapolate` の行 I（節点 j が端、j − 1 が内側。向きを反転）
      (a-2) 右の側の、同じ行 I（節点 j + 1 が端、j + 2 が内側）
      (a-3) 値の条件：`H⁻(Γ) = H⁺(Γ)`
      (a-4) 流束の条件：`β⁻ H⁻′(Γ) = β⁺ H⁺′(Γ)`
      `H^±`：その側の 2 節点の `(u, u′, u″)` を補間する、5 次以下の多項式（Hermite）。
      主張：この 4 本は、順 94 の「m = 2・c = 2 の一意な閉じ方」`W = ℛ_4(V_4^2)` を張る（51.3 節：`dim ℛ_4 = 4`）。
  (c) データを `(u, u″)` だけにした時（CD：未知数が 1 つの式）の関係の空間。各側 2 節点・条件 2 つで、3 次式まで成り立つ関係がちょうど 2 本：界面の両隣の 2 節点の行に使う。

実行（1 回の起動に 1 種類）
  `--tools`
    (T1) 行 I（有理数）は、片側の 4 次以下の多項式の全てで成り立つ（厳密に 0）。5 次では成り立たない。
    (T2) Hermite の補間が、5 次以下の多項式で、界面での値・1 階を厳密に返す（有理数）。
    (S1 感度) 行 I の係数 1/6 を 1/5 に替えた物は、`ℛ_4` から外れる（厳密な階数が 1 上がる）。
  `--read`：見込みは PRED。

実行の記録
  `--tools`（コミット 13b80eb）：(T1) 4 次式で成り立つ True・5 次式で成り立たない True ｜ (T2) 当たり ｜ (S1 感度) 元 True・替えた物 False。全て当たり。
  `--read`（コミット 13b80eb。見込み 2 本とも当たり）
    Q1：3 組とも、4 本が `V_4^2` で成り立つ、階数 4、`dim ℛ_4` = 4。
    Q2：3 組とも、(u, u″) の関係の数：条件 2 つで p = 2・3・4 が 4・2・0、条件なしで 2・0・0。
"""

from __future__ import annotations

import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry6  # noqa: E402

TOOLS = {
    "T1": {"長さ": "該当しない：有理数の恒等式"},
    "T2": {"長さ": "該当しない：有理数の恒等式"},
    "S1 感度": {"長さ": "該当しない：有理数の階数"},
}

PRED = {
    "Q1 (a) の 4 本は、m = 2・c = 2 の一意な閉じ方の空間を張る": {
        "線": "(a, ρ₁) = (1/5, 1)・(2/5, 1/50)・(4/5, 1000) の 3 組で、4 本とも `V_4^2` の全てで成り立ち（データの写像に掛けて厳密に 0）、4 本の階数が 4（有理数の厳密な階数）",
        "見積もり": "行 I は片側の 4 次式で成り立つ。Hermite の 2 本は、条件を満たす区分的な 5 次式で成り立つ（`V_5^2 ⊃ V_4^2`）。`dim ℛ_4 = 4`（定理 94-3）。独立性は見込み",
        "感度": "S1 感度",
        "時刻": "該当しない",
        "退化": "該当しない：厳密な階数",
        "床": "該当しない：有理数",
    },
    "Q2 (c)：データが (u, u″) の時の関係の数": {
        "線": "各側 2 節点、同じ 3 組で、条件 2 つ：3 次式まで成り立つ関係が 2 本、4 次式まででは 0 本。条件なし（片側）：2 次式まで 2 本（各側 1 本）、3 次式まで 0 本",
        "見積もり": "2 節点の `(u, u″)` は 3 次式を一意に決める（`u″` が 1 次式）。写像が単射なら、関係の数 = 8 − 2(p + 1) + c",
        "感度": "S1 感度",
        "時刻": "該当しない",
        "退化": "該当しない：厳密な階数",
        "床": "該当しない：有理数",
    },
}


def polys(p, c, rho):
    """V_p^c の基底：(べき, 左の係数, 右の係数)。条件：右の k 階 = rho[k] × 左の k 階（k < c）。"""
    import sympy as sp
    out = [(k, sp.Integer(1), sp.sympify(rho[k]) if k < c else sp.Integer(0)) for k in range(p + 1)]
    out += [(k, sp.Integer(0), sp.Integer(1)) for k in range(c, p + 1)]
    return out


def jet(coef, k, q):
    import sympy as sp
    w = coef * q ** k
    w1 = coef * k * q ** (k - 1) if k >= 1 else sp.Integer(0)
    w2 = coef * k * (k - 1) * q ** (k - 2) if k >= 2 else sp.Integer(0)
    return w, w1, w2


def datamap(a, p, c, rho, kinds):
    """行 = V_p^c の基底、列 = 節点（左：−a, −a−1。右：1−a, 2−a）ごとの、kinds の量（"f"・"p"・"q" = 値・1 階・2 階）。"""
    import sympy as sp
    nodes = [(-a, 0), (-a - 1, 0), (1 - a, 1), (2 - a, 1)]
    rows = []
    for k, cl, cr in polys(p, c, rho):
        row = []
        for q, side in nodes:
            w, w1, w2 = jet(cr if side else cl, k, q)
            for kd in kinds:
                row.append({"f": w, "p": w1, "q": w2}[kd])
        rows.append(row)
    return sp.Matrix(rows)


def hermite_functionals(s1, s2):
    """節点 s1・s2 の (f, p, q) から、5 次の Hermite の、0 での値・1 階を返す重み（並び：f1 p1 q1 f2 p2 q2）。"""
    import sympy as sp
    V = sp.zeros(6, 6)
    for col in range(6):
        for r, s in enumerate((s1, s2)):
            w, w1, w2 = jet(sp.Integer(1), col, s)
            V[3 * r, col], V[3 * r + 1, col], V[3 * r + 2, col] = w, w1, w2
    Vi = V.inv()
    return Vi[0, :], Vi[1, :]            # 係数 c0（値）、c1（1 階）= データの 1 次の式


def rows_a(a, rho1):
    """(a) の 4 本。列の並び：節点（左 j、左 j−1、右 j+1、右 j+2）ごとの (f, p, q)。各行は「Σ 係数 × データ = 0」。"""
    import sympy as sp
    R = sp.Rational
    z = [sp.Integer(0)] * 12
    # 行 I（端 0・内側 1、外向きの座標 s で）：p0 + p1 + (1/6)(q0 − q1) − (−2 f0 + 2 f1) = 0。左の側は外向きが +x：端 j（s = 0）、内側 j − 1（s = −1）→ 反転：p → −p
    left = list(z)
    left[0], left[1], left[2] = R(2), R(-1), R(1, 6)        # f_j, p_j（反転で符号が逆）, q_j
    left[3], left[4], left[5] = R(-2), R(-1), R(-1, 6)      # f_{j−1}, p_{j−1}, q_{j−1}
    right = list(z)
    right[6], right[7], right[8] = R(2), R(1), R(1, 6)      # f_{j+1}, p_{j+1}, q_{j+1}
    right[9], right[10], right[11] = R(-2), R(1), R(-1, 6)  # f_{j+2}, p_{j+2}, q_{j+2}
    v0m, v1m = hermite_functionals(-a, -a - 1)
    v0p, v1p = hermite_functionals(1 - a, 2 - a)
    val = [v0m[i] for i in range(6)] + [-v0p[i] for i in range(6)]            # H⁻(0) − H⁺(0) = 0
    flux = [rho1 * v1m[i] for i in range(6)] + [-v1p[i] for i in range(6)]    # ρ₁ H⁻′(0) − H⁺′(0) = 0（β⁻H⁻′ = β⁺H⁺′ を β⁺ で割った）
    return sp.Matrix([left, right, val, flux])


SETS = None


def sets():
    import sympy as sp
    R = sp.Rational
    return ((R(1, 5), R(1)), (R(2, 5), R(1, 50)), (R(4, 5), R(1000)))


def tools():
    import sympy as sp
    ok = {}
    R = sp.Rational
    a, r1 = sets()[1]
    W = rows_a(a, r1)
    D4 = datamap(a, 4, 0, (1, 1, 1), "fpq")      # 条件なし：両側が独立な 4 次式
    D5 = datamap(a, 5, 0, (1, 1, 1), "fpq")
    t1a = (D4 * W[0:2, :].T).is_zero_matrix
    t1b = not (D5 * W[0:2, :].T).is_zero_matrix
    ok["T1"] = bool(t1a and t1b)
    print("(T1) 行 I（左・右）：4 次式で厳密に成り立つ %s、5 次式では成り立たない %s  %s" % (t1a, t1b, "当たり" if ok["T1"] else "外れ"))
    v0, v1 = hermite_functionals(-a, -a - 1)
    good = True
    for k in range(6):
        data = []
        for s in (-a, -a - 1):
            data += list(jet(sp.Integer(1), k, s))
        val = sum(v0[i] * data[i] for i in range(6))
        der = sum(v1[i] * data[i] for i in range(6))
        good = good and val == (1 if k == 0 else 0) and der == (1 if k == 1 else 0)
    ok["T2"] = bool(good)
    print("(T2) Hermite の重み：5 次以下の単項式で、0 での値・1 階が厳密  %s" % ("当たり" if ok["T2"] else "外れ"))
    Dc = datamap(a, 4, 2, (1, r1, 1), "fpq")
    bad = W.copy()
    bad[0, 2] = R(1, 5)
    r_good = (Dc * W.T).is_zero_matrix
    r_bad = (Dc * bad.T).is_zero_matrix
    ok["S1 感度"] = bool(r_good and not r_bad)
    print("(S1 感度) 行 I の 1/6 を 1/5 に替えると、`V_4^2` で成り立たなくなる：元 %s、替えた物 %s  %s" % (r_good, r_bad, "当たり" if ok["S1 感度"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


def main():
    res = {}
    okQ1, okQ2 = True, True
    for a, r1 in sets():
        W = rows_a(a, r1)
        Dc = datamap(a, 4, 2, (1, r1, 1), "fpq")
        inside = (Dc * W.T).is_zero_matrix
        rk = W.rank()
        dimR = 12 - Dc.rank()
        hit = bool(inside and rk == 4 and dimR == 4)
        okQ1 = okQ1 and hit
        print("Q1 a = %s、ρ₁ = %s：4 本が `V_4^2` で成り立つ %s、階数 %d、`dim ℛ_4` = %d  %s" % (a, r1, inside, rk, dimR, "当たり" if hit else "外れ"))
        d = {}
        for c in (2, 0):
            for p in (2, 3, 4):
                d[(c, p)] = 8 - datamap(a, p, c, (1, r1, 1), "fq").rank()
        hit2 = d[(2, 3)] == 2 and d[(2, 4)] == 0 and d[(0, 2)] == 2 and d[(0, 3)] == 0
        okQ2 = okQ2 and hit2
        print("Q2 a = %s、ρ₁ = %s：(u, u″) の関係の数 条件 2 つ p = 2・3・4：%d・%d・%d ｜ 条件なし p = 2・3・4：%d・%d・%d  %s"
              % (a, r1, d[(2, 2)], d[(2, 3)], d[(2, 4)], d[(0, 2)], d[(0, 3)], d[(0, 4)], "当たり" if hit2 else "外れ"))
    res["Q1 (a) の 4 本は、m = 2・c = 2 の一意な閉じ方の空間を張る"] = okQ1
    res["Q2 (c)：データが (u, u″) の時の関係の数"] = okQ2
    return res


if __name__ == "__main__":
    entry6(tools, main, {}, PRED, TOOLS, __file__)
