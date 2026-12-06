"""#482 順 100：CCD の対称な片側の閉じ方は在るか ―― 消去した 5 重対角の形での、数え上げと、最も小さい場合の構成。門つき（`_template.entry6`）。
**方式：CCD〔結合〕の 2 階 `D₂` の、消去した形（内部は、ライブラリの `D2` と同じ作用素：道具の行 T1）。端の閉じ方は、この台本が、条件の連立（1 次の式）を
有理数で解いて出す：候補を当てて探していない。結合した未知数 (f′, f″) の系の端の行としては、書いていない（59 節・61 節の「分からない」）。
CD の G1 の壁の閉じ方は使っていない。ライブラリのコードは、呼ぶだけ。未監修。**

読んだコード：`basilisk_cupy/discretization/ccd.py` 48〜49 行、`ccd_matrices` 84〜123 行（周期 98〜115 行：道具の行 T1 が呼ぶ。**分岐：壁の行は使わない**）。

式（61 節。h = 1）
  内部（周期）：`Q f″ = N f`、`Q = [½, 10, 24, 10, ½]`、`N = [33/4, 12, −81/2, 12, 33/4]`（49.2 節の `D₂` の記号 `−3(1 − c)(19 + 11c)/(23 + 20c + 2c²)` から）。
  `T = I − D₂/24 = Q⁻¹A`、`A = Q − N/24 = [5/32, 19/2, 411/16, 19/2, 5/32]`（行の和は Q・A とも 45）。`T` は「区間の平均 → 点の値」：3 次式まで厳密（内部）。
  片側の閉じ方：`Q_b = (Q の打ち切り) + ΔQ`、`A_b = (A の打ち切り) + ΔA`。**ΔQ・ΔA は、端の r × r の対称な塊**。`T_b = Q_b⁻¹A_b`。
  条件（端の r 行。p は多項式、`a_p` は区間の平均、`p_pt` は点の値）
    (行) `A_b a_p = Q_b p_pt`（p の次数 ≤ d）：発散の側の次数。
    (列) `Q_b`・`A_b` の列の和が 45、列の 1 次のモーメントが 0。対称な塊なら、行の同じ条件と同じ：`Q_b 1 = 45·1`、`Q_b x = 45 x`。
        この時 `T_bᵀ1 = 1`、`T_bᵀx = x`：**随伴の側（勾配）が 1 次の流束まで厳密で、0 次の整合を保つ重みは 1（正）**。
  数え上げ：未知数 `r(r + 1)`、式 `(d + 3) r`。**`r ≥ d + 2` で解ける見込み、`r = d + 1` では式が多い。**

実行（1 回の起動に 1 種類）
  `--tools`
    (T1) 周期の `Q⁻¹N`（n = 32）が、ライブラリの周期の `h²D2` と一致（最大の成分の 1e-10 倍）。`Q⁻¹A` の行の和が 1。
    (T2) 内部の行：`A a_p = Q p_pt` が 3 次式まで厳密、4 次式で外れる（有理数）。
    (S1 感度) 連立の解き手：答えの分かっている場合（塊を付けない打ち切りのまま）は、行の和の条件を満たさない（食い違い 21/2 = 10.5 が出る）。
  `--read`：見込みは PRED。 `--measure blocks`：解の係数、`Q_b` の固有値、`T_b` の性質（測るだけ）。

実行の記録
  （まだ流していない）
"""

from __future__ import annotations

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

TOOLS = {
    "T1": {"長さ": "該当しない：行列の一致"},
    "T2": {"長さ": "該当しない：有理数の恒等式"},
    "S1 感度": {"長さ": "該当しない：有理数"},
}

PRED = {
    "X1 数え上げ：r = d + 2 で解が在り、r = d + 1 では無い": {
        "線": "d = 1・2・3 について、有理数の連立（端の r 行の条件）が、r = d + 2 で解を持ち（d = 1 では一意）、r = d + 1 で解を持たない",
        "見積もり": "未知数 r(r + 1)、式 (d + 3) r。r = d + 2 で同じ数、r = d + 1 で式が r 個多い",
        "感度": "S1 感度",
        "時刻": "該当しない",
        "退化": "解が 1 つでない時は、自由度の数を記録する（当たり外れは「解が在るか」だけで読む）",
        "床": "該当しない：有理数",
    },
    "X2 解いた閉じ方は、行・列の条件を、組んだ行列で満たす": {
        "線": "r = d + 2 の解（自由度が残る時は 0 と置く）で、両端を閉じた n = 40 の `T_b = Q_b⁻¹A_b` が、(i) 行：`T_b a_p = p_pt`（次数 ≤ d）、(ii) 列：`T_bᵀ1 = 1`・`T_bᵀx = x`、を 1e-9 で満たす。d = 1・2・3",
        "見積もり": "連立の条件そのもの（内部の行は 3 次式まで厳密、内部の列は対称）",
        "感度": "S1 感度",
        "時刻": "該当しない",
        "退化": "`Q_b` が特異（条件数 > 1e12）な時は「読めない」",
        "床": "該当しない：行列の恒等式（丸め 1e-12、線 1e-9）",
    },
}

QC = ("1/2", "10", "24", "10", "1/2")
NC = ("33/4", "12", "-81/2", "12", "33/4")


def stencils():
    import sympy as sp
    q = [sp.Rational(v) for v in QC]
    nn = [sp.Rational(v) for v in NC]
    a = [q[k] - nn[k] / 24 for k in range(5)]
    return q, nn, a


def trunc(st, n):
    """片側（左の端）で打ち切った n × n の帯行列（有理数）。"""
    import sympy as sp
    M = sp.zeros(n, n)
    for i in range(n):
        for k in range(-2, 3):
            if 0 <= i + k < n:
                M[i, i + k] = st[k + 2]
    return M


def avg_pow(j, k):
    """区間 [j − ½, j + ½] の上の x^k の平均（有理数）。"""
    import sympy as sp
    x = sp.Symbol("x")
    return sp.integrate(x ** k, (x, j - sp.Rational(1, 2), j + sp.Rational(1, 2)))


def solve_blocks(r, d):
    """端の r × r の対称な塊 ΔQ・ΔA を、条件の連立から解く。返す：(解の辞書か None, 自由度の数, 記号)。"""
    import sympy as sp
    q, nn, a = stencils()
    n = r + 4
    Qt, At = trunc(q, n), trunc(a, n)
    sq = {}
    sa = {}
    dQ, dA = sp.zeros(n, n), sp.zeros(n, n)
    for i in range(r):
        for j in range(i, r):
            sq[(i, j)] = sp.Symbol("q%d%d" % (i, j))
            sa[(i, j)] = sp.Symbol("a%d%d" % (i, j))
            dQ[i, j] = dQ[j, i] = sq[(i, j)]
            dA[i, j] = dA[j, i] = sa[(i, j)]
    Qb, Ab = Qt + dQ, At + dA
    eqs = []
    for i in range(r):
        eqs.append(sum(Qb[i, j] for j in range(n)) - 45)
        eqs.append(sum(Qb[i, j] * j for j in range(n)) - 45 * i)
        for k in range(d + 1):
            eqs.append(sum(Ab[i, j] * avg_pow(j, k) for j in range(n)) - sum(Qb[i, j] * sp.Integer(j) ** k for j in range(n)))
    syms = list(sq.values()) + list(sa.values())
    sol = sp.linsolve(eqs, syms)
    if sol == sp.EmptySet:
        return None, 0, syms
    tup = list(sol)[0]
    free = set()
    for e in tup:
        free |= e.free_symbols
    return dict(zip(syms, tup)), len(free), syms


def build(r, d, n=40):
    """両端を（鏡映で）閉じた Q_b・A_b（浮動小数）。自由度は 0 と置く。"""
    sol, nfree, syms = solve_blocks(r, d)
    q, nn, a = stencils()
    Q = np.array(trunc(q, n).tolist(), dtype=float)
    A = np.array(trunc(a, n).tolist(), dtype=float)
    for s, v in sol.items():
        val = float(v.subs({f: 0 for f in v.free_symbols}))
        nm = s.name
        i, j = int(nm[1]), int(nm[2])
        tgt = Q if nm[0] == "q" else A
        for (ii, jj) in {(i, j), (j, i)}:
            tgt[ii, jj] += val
            tgt[n - 1 - ii, n - 1 - jj] += val
    return Q, A, nfree


def tools():
    import sympy as sp
    ok = {}
    from basilisk_cupy.discretization.ccd import ccd_matrices
    n = 32
    h = 1.0 / n
    D2 = ccd_matrices(n, h, "periodic", "periodic")[1] * h * h
    q, nn, a = stencils()
    Qp, Np, Ap = np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, n))
    for i in range(n):
        for k in range(-2, 3):
            Qp[i, (i + k) % n] += float(q[k + 2])
            Np[i, (i + k) % n] += float(nn[k + 2])
            Ap[i, (i + k) % n] += float(a[k + 2])
    t1 = float(np.abs(np.linalg.solve(Qp, Np) - D2).max() / np.abs(D2).max())
    t1b = float(np.abs(np.linalg.solve(Qp, Ap).sum(axis=1) - 1.0).max())
    ok["T1"] = t1 <= 1e-10 and t1b <= 1e-10
    print("(T1) 周期の Q⁻¹N とライブラリの h²D2 の差（相対）%.1e、Q⁻¹A の行の和 − 1 の最大 %.1e  %s" % (t1, t1b, "当たり" if ok["T1"] else "外れ"))
    res = []
    for k in range(5):
        res.append(sum(a[m + 2] * avg_pow(m, k) for m in range(-2, 3)) - sum(q[m + 2] * sp.Integer(m) ** k for m in range(-2, 3)))
    ok["T2"] = all(v == 0 for v in res[:4]) and res[4] != 0
    print("(T2) 内部の行の食い違い（次数 0..4）：%s  %s" % ("・".join(str(v) for v in res), "当たり" if ok["T2"] else "外れ"))
    Qt = trunc(q, 6)
    miss = 45 - sum(Qt[0, j] for j in range(6))
    ok["S1 感度"] = miss == sp.Rational(21, 2)
    print("(S1 感度) 塊を付けない打ち切りの、端の行の和の食い違い %s  %s" % (miss, "当たり" if ok["S1 感度"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


def main():
    res = {}
    okX1, okX2 = True, True
    for d in (1, 2, 3):
        s_ok, nfree, _ = solve_blocks(d + 2, d)
        s_no, _, _ = solve_blocks(d + 1, d)
        hit = s_ok is not None and s_no is None and (d != 1 or nfree == 0)
        okX1 = okX1 and hit
        print("X1 d = %d：r = %d で解 %s（自由度 %d）、r = %d で解 %s  %s" % (d, d + 2, "在り" if s_ok is not None else "無し", nfree, d + 1, "在り" if s_no is not None else "無し", "当たり" if hit else "外れ"))
        if s_ok is None:
            okX2 = False
            continue
        n = 40
        Q, A, _ = build(d + 2, d, n)
        cond = float(np.linalg.cond(Q))
        if cond > 1e12:
            print("X2 d = %d：Q_b の条件数 %.1e：読めない" % (d, cond))
            okX2 = False
            continue
        T = np.linalg.solve(Q, A)
        x = np.arange(n, dtype=float)
        rowd = 0.0
        for k in range(d + 1):
            ap = np.array([float(avg_pow(j, k)) for j in range(n)])
            rowd = max(rowd, float(np.abs(T @ ap - x ** k).max()) / max(1.0, float(np.abs(x ** k).max())))
        cold = max(float(np.abs(T.T @ np.ones(n) - 1.0).max()), float(np.abs(T.T @ x - x).max()) / n)
        hit2 = rowd <= 1e-9 and cold <= 1e-9
        okX2 = okX2 and hit2
        print("X2 d = %d（r = %d、n = %d）：行の条件の食い違い %.1e、列の条件の食い違い %.1e、Q_b の条件数 %.1f  %s" % (d, d + 2, n, rowd, cold, cond, "当たり" if hit2 else "外れ"))
    res["X1 数え上げ：r = d + 2 で解が在り、r = d + 1 では無い"] = okX1
    res["X2 解いた閉じ方は、行・列の条件を、組んだ行列で満たす"] = okX2
    return res


def main_blocks():
    for d in (1, 2, 3):
        r = d + 2
        sol, nfree, syms = solve_blocks(r, d)
        if sol is None:
            print("d = %d：解が無い" % d)
            continue
        print("d = %d、r = %d（自由度 %d）：%s" % (d, r, nfree, "、".join("%s = %s" % (s.name, sol[s]) for s in syms)))
        n = 40
        Q, A, _ = build(r, d, n)
        evQ = np.linalg.eigvalsh(0.5 * (Q + Q.T))
        evA = np.linalg.eigvalsh(0.5 * (A + A.T))
        T = np.linalg.solve(Q, A)
        evT = np.linalg.eigvals(T)
        asym = float(np.abs(T - T.T).max() / np.abs(T).max())
        D2 = 24.0 * (np.eye(n) - T)
        ev2 = np.linalg.eigvals(D2)
        print("  Q_b の固有値 %.3f〜%.3f、A_b の固有値 %.3f〜%.3f ｜ T_b：対称からの外れ ÷ 最大 %.3e、固有値の実部 %.4f〜%.4f、虚部の最大 %.2e ｜ D₂ = 24(I − T_b)：固有値の実部の最大 %.3e、虚部の最大 %.2e ｜ 端の行（T_b の行 0 の先頭 6 成分）%s"
              % (evQ.min(), evQ.max(), evA.min(), evA.max(), asym, evT.real.min(), evT.real.max(), float(np.abs(evT.imag).max()), float(ev2.real.max()), float(np.abs(ev2.imag).max()),
                 " ".join("%.4f" % v for v in T[0, :6])))


if __name__ == "__main__":
    entry6(tools, main, {"blocks": main_blocks}, PRED, TOOLS, __file__)
