"""#268 (G1 の端・H2): スタガードの SBP の対を、固定 MAC の「D0 と T」の形で読む構造と、端の次数と全体の次数の関係。

D の小さい模型（厳密な有理数の行列と、1 モードの射影）。PDE の本ではない。A の試作（prototypes/g1）は読まない：
係数は #268 の C の表（Shashkin ら 2025、付録 A の式 (89)・(91)・(92)）から、この文書に写した。

配置  頂点 x_v = j h（j = 0..N）、セル中心 x_c = (j + 1/2) h（j = 0..N-1）。壁は頂点 0 と N。
      D_cv（中心 → 頂点、勾配）、D_vc（頂点 → 中心、発散）、対角の H_v・H_c、外挿 l・r。
      SBP の関係：H_v D_cv + D_vc^T H_c = e_r r^T - e_l l^T。
      差分 Δ（N×(N+1)、行 j は -1・+1）、S（階段：列 j は「中心 i < j で 1」）。

実行の前に固定した主張と予測（このコミットで固定。実行の後に動かさない）
(A) 厳密（有理数、N = 16。導出は design/268_g1_wall_closure.md の 2 節。ここは導出の検算）
  A1  表の係数は、D_cv・D_vc とも、端の行で 2 次（x^k、k <= 2 を正確に写す）、内部の行で 4 次（k <= 4）。
      H_v・H_c は正。〔転記の誤りがあれば、どれかが破れる〕
  A2  T を「T_0 = e_0、T_{j+1} = T_j + (H_c D_vc)_j」で作ると：T_N = e_N。T は帯状（端から離れた行は
      [-1/24, 26/24, -1/24]）。H_c D_vc = Δ T。T^T の内部の列は -H_v D_cv S に一致。
  A3  T x = X（X_j = Σ_{i<j} H_c,i）。X - x は、各端の 2 点だけで 0 でなく（+h/12・-h/24 と、その鏡像）、
      片端の和は +h/24（左）・-h/24（右）。
  A4  H_c・H_v は、2 次式までの積分を正確に与える（Σ H x^2 = L^3/3）。
  A5  ノート160 の定理の 3 条件（K = h I、H = H_v、T* = H_v^{-1} T^T h）：条件 1（T x = x）は A3 の 2 点で
      破れる。条件 2（内部の頂点の上で T* 1 = 1、T* x = x）は成り立つ。条件 3（内部 μ = -h^2/12）は成り立つ。
  A6  #464 の閉じ方（内部の面の上の T = (I + L_g/24)^{-1}、L_g の端の行は片側、D = D0 T、体積は h）：
      壁のセルの発散は 0 次（D x - 1 が、N を上げても小さくならない定数。大きさは約 1/24）。内部は 4 次。
(B) 射影の模型（x は 1 モード e^{ikx} で、x の微分は厳密。y に壁。k = 2π。N = 16..256）
      厳密解：流れ関数 ψ = sin(kx) g(y)、g = sin(πy) e^y（壁で v = 0、対称性なし）。足す勾配：φ = cos(kx) q(y)、
      q = e^{-y} + y^2（壁で q' != 0）。w = u + grad φ を射影し、u との差を見る（最大値。u・v の全ての未知数）。
      次数は 128 → 256 の傾き。
  B1  2/1 の対（= ふつうの MAC。端 1 次・内部 2 次）：傾き [1.8, 2.2]
  B2  4/2 の対（端 2 次・内部 4 次）：傾き [2.6, 3.4]
  B3  #464 の閉じ方（端 0 次・内部 4 次。状態は y のセル平均・双対の平均）：傾き [0.7, 1.3]
  B4  3 つとも：射影の後の離散の発散は丸め（<= 1e-9 × ノルム）、冪等（P(Pw) = Pw）、
      質量のノルムで増えない（||Pw||_M <= ||w||_M）。
  読み（固定）：B1〜B3 が全て当たり → 「この模型では、全体の最大の誤差の次数 = 端の次数 + 1」。
      1 つでも外れ → その行を外れと書き、この決まりは模型で成り立つと書かない。
  記録だけ（予測なし）：壁から N/4 以上離れた所の誤差とその傾き、H のノルムの誤差の傾き。
"""

from __future__ import annotations

import json
import math
import sys
from fractions import Fraction as Fr

import numpy as np

ROWS = [[-2, 3, -1], [-1, 1], [Fr(1, 24), Fr(-9, 8), Fr(9, 8), Fr(-1, 24)],
        [Fr(-1, 71), Fr(6, 71), Fr(-83, 71), Fr(81, 71), Fr(-3, 71)]]
HV = [Fr(7, 18), Fr(9, 8), Fr(1), Fr(71, 72)]
HC = [Fr(13, 12), Fr(7, 8), Fr(25, 24)]
LEXT = [Fr(15, 8), Fr(-10, 8), Fr(3, 8)]


def zeros(r, c):
    return [[Fr(0)] * c for _ in range(r)]


def sbp42(n):
    """Exact (h = 1): D_cv ((n+1) x n), D_vc (n x (n+1)), h_v, h_c (lists)."""
    dcv = zeros(n + 1, n)
    for i, row in enumerate(ROWS):
        for j, v in enumerate(row):
            dcv[i][j] = Fr(v)
    for i in range(4, n - 3):
        for j, v in enumerate(ROWS[2]):
            dcv[i][i - 2 + j] = Fr(v)
    for i, row in enumerate(ROWS):
        for j, v in enumerate(row):
            dcv[n - i][n - 1 - j] = -Fr(v)
    hv = [Fr(1)] * (n + 1)
    hc = [Fr(1)] * n
    for i, v in enumerate(HV):
        hv[i] = hv[n - i] = v
    for i, v in enumerate(HC):
        hc[i] = hc[n - 1 - i] = v
    dvc = zeros(n, n + 1)
    for i in range(n):
        for j in range(n + 1):
            b = (LEXT[n - 1 - i] if (j == n and n - 1 - i < 3) else 0) - (LEXT[i] if (j == 0 and i < 3) else 0)
            dvc[i][j] = (b - dcv[j][i] * hv[j]) / hc[i]
    return dcv, dvc, hv, hc


def sbp21(n):
    dcv = zeros(n + 1, n)
    for i in range(n + 1):
        if i < n:
            dcv[i][i] += 1
        if i > 0:
            dcv[i][i - 1] -= 1
    dcv[0] = [Fr(0)] * n
    dcv[0][0], dcv[0][1] = Fr(-1), Fr(1)                  # not used with walls (the wall rows of the gradient)
    dcv[n] = [Fr(0)] * n
    dcv[n][n - 2], dcv[n][n - 1] = Fr(-1), Fr(1)
    hv = [Fr(1)] * (n + 1)
    hv[0] = hv[n] = Fr(1, 2)
    hc = [Fr(1)] * n
    dvc = zeros(n, n + 1)
    for i in range(n):
        dvc[i][i], dvc[i][i + 1] = Fr(-1), Fr(1)
    return dcv, dvc, hv, hc


def order_rows(mat, src, dst, kmax=6):
    """Per row: the largest K with mat @ src^k == k dst^(k-1) for all k <= K (exact)."""
    out = []
    for i, row in enumerate(mat):
        K = -1
        for k in range(kmax + 1):
            lhs = sum(c * s ** k for c, s in zip(row, src) if c)
            rhs = k * dst[i] ** (k - 1) if k else 0
            if lhs != rhs:
                break
            K = k
        out.append(K)
    return out


def exact_part(n=16):
    res = {}
    dcv, dvc, hv, hc = sbp42(n)
    xv = [Fr(j) for j in range(n + 1)]
    xc = [Fr(2 * j + 1, 2) for j in range(n)]
    og, od = order_rows(dcv, xc, xv), order_rows(dvc, xv, xc)
    res["A1"] = {"Dcv_rows_exact_degree": og, "Dvc_rows_exact_degree": od,
                 "end_min": min(og[:4] + og[-4:] + od[:4] + od[-4:]), "interior_min": min(og[5:-5] + od[5:-5]),
                 "H_positive": all(v > 0 for v in hv + hc)}
    res["A1"]["hit"] = res["A1"]["end_min"] >= 2 and res["A1"]["interior_min"] >= 4 and res["A1"]["H_positive"]
    T = [[Fr(0)] * (n + 1) for _ in range(n + 1)]
    T[0][0] = Fr(1)
    for j in range(n):
        T[j + 1] = [T[j][c] + hc[j] * dvc[j][c] for c in range(n + 1)]
    last = all(T[n][c] == (1 if c == n else 0) for c in range(n + 1))
    band = max(abs(r - c) for r in range(n + 1) for c in range(n + 1) if T[r][c] != 0)
    inner = all([T[r][r - 1], T[r][r], T[r][r + 1]] == [Fr(-1, 24), Fr(26, 24), Fr(-1, 24)]
                and sum(1 for c in range(n + 1) if T[r][c] != 0) == 3 for r in range(6, n - 5))
    # T^T columns vs -H_v D_cv S (S_j = indicator of centres i < j), for the rows j >= 3 and j <= n - 3
    step = True
    for j in range(3, n - 2):
        col = [-hv[v] * sum(dcv[v][i] for i in range(j)) for v in range(n + 1)]
        step &= col == T[j]
    res["A2"] = {"T_last_row_is_eN": last, "bandwidth": band, "interior_rows": inner, "step_formula": step,
                 "T_rows_0_4": [[str(v) for v in T[r][:7]] for r in range(5)]}
    res["A2"]["hit"] = last and inner and step and band <= 4
    Tx = [sum(T[r][c] * xv[c] for c in range(n + 1)) for r in range(n + 1)]
    X = [sum(hc[:j], Fr(0)) for j in range(n + 1)]
    dev = [X[j] - xv[j] for j in range(n + 1)]
    res["A3"] = {"Tx_equals_X": Tx == X, "X_minus_x_left": [str(v) for v in dev[:5]],
                 "X_minus_x_right": [str(v) for v in dev[-5:]],
                 "sum_left": str(sum(dev[:n // 2], Fr(0))), "sum_right": str(sum(dev[n // 2:], Fr(0)))}
    res["A3"]["hit"] = (Tx == X and dev[1] == Fr(1, 12) and dev[2] == Fr(-1, 24)
                        and all(v == 0 for v in dev[3:n - 2]) and sum(dev[:n // 2], Fr(0)) == Fr(1, 24)
                        and sum(dev[n // 2:], Fr(0)) == Fr(-1, 24))
    qc = [sum(h * x ** k for h, x in zip(hc, xc)) - Fr(n) ** (k + 1) / (k + 1) for k in range(5)]
    qv = [sum(h * x ** k for h, x in zip(hv, xv)) - Fr(n) ** (k + 1) / (k + 1) for k in range(5)]
    res["A4"] = {"Hc_quadrature_defect_deg0_4": [str(v) for v in qc], "Hv_quadrature_defect_deg0_4": [str(v) for v in qv]}
    res["A4"]["hit"] = all(v == 0 for v in qc[:3] + qv[:3])
    # note 160's three conditions, K = h I, H = H_v, T* = H_v^{-1} T^T (interior vertices 1..n-1)
    c1_bad = [j for j in range(n + 1) if Tx[j] != xv[j]]
    ones = [sum(T[r]) for r in range(n + 1)]
    ts1 = [sum(T[r][c] for r in range(1, n)) / hv[c] for c in range(1, n)]
    tsx = [sum(T[r][c] * xv[r] for r in range(1, n)) / hv[c] for c in range(1, n)]
    c2 = all(v == 1 for v in ts1) and tsx == xv[1:n]
    x2 = [sum(T[r][c] * xv[c] ** 2 for c in range(n + 1)) - xv[r] ** 2 for r in range(n + 1)]
    res["A5"] = {"cond1_rows_violated": c1_bad, "T_row_sums_all_one": all(v == 1 for v in ones),
                 "cond2_holds_on_interior_vertices": c2, "mu_interior": str(x2[n // 2]),
                 "mu_left_rows": [str(v) for v in x2[:5]]}
    res["A5"]["hit"] = c1_bad == [1, 2, n - 2, n - 1] and c2 and x2[n // 2] == Fr(-1, 12)
    res["A6"] = closure464_consistency()
    return res


def closure464(n):
    """#464's y closure: T on the n - 1 interior faces, D = D0 T (cell volume h), G = -D^T (M = I). Float, h = 1/n."""
    h = 1.0 / n
    m = n - 1
    Lg = np.zeros((m, m))
    for a in range(m):
        if a > 0:
            Lg[a, a - 1] += 1.0
            Lg[a, a] -= 1.0
        if a < m - 1:
            Lg[a, a + 1] += 1.0
            Lg[a, a] -= 1.0
    T = np.linalg.inv(np.eye(m) + Lg / 24.0)
    D0 = np.zeros((n, m))
    for j in range(n):
        if j + 1 <= n - 1:
            D0[j, j] += 1.0 / h
        if j >= 1:
            D0[j, j - 1] -= 1.0 / h
    return T, D0 @ T


def closure464_consistency():
    out = {}
    for n in (16, 32, 64, 128):
        h = 1.0 / n
        T, D = closure464(n)
        yv = np.arange(1, n) * h
        # the state is the dual-cell average: of v = y it is y itself (linear); of y^2: y^2 + h^2/12
        d1 = D @ yv - 1.0
        d2 = D @ (yv ** 2 + h * h / 12.0) - 2 * (np.arange(n) + 0.5) * h
        out["n%d" % n] = {"wall_cell_Dx_minus_1": float(d1[0]), "second_cell": float(d1[1]),
                          "interior_max_Dx": float(np.abs(d1[n // 4: 3 * n // 4]).max()),
                          "interior_max_Dx2": float(np.abs(d2[n // 4: 3 * n // 4]).max()),
                          "T_x_minus_x_first_row_over_h": float((T @ yv - yv)[0] / h)}
    w = [abs(out["n%d" % n]["wall_cell_Dx_minus_1"]) for n in (16, 32, 64, 128)]
    out["hit"] = bool(min(w) > 0.02 and max(w) / min(w) < 1.2
                      and out["n128"]["interior_max_Dx"] < 1e-9 and out["n128"]["interior_max_Dx2"] < 1e-9)
    return out


K = 2 * math.pi


def g(y):
    return np.sin(math.pi * y) * np.exp(y)


def dg(y):
    return (math.pi * np.cos(math.pi * y) + np.sin(math.pi * y)) * np.exp(y)


def Ig(y):                                                 # antiderivative of g
    return np.exp(y) * (np.sin(math.pi * y) - math.pi * np.cos(math.pi * y)) / (1 + math.pi ** 2)


def q(y):
    return np.exp(-y) + y ** 2


def dq(y):
    return -np.exp(-y) + 2 * y


def Iq(y):
    return -np.exp(-y) + y ** 3 / 3


def project(n, kind):
    """Amplitudes: u = sin(kx) U(y), v = cos(kx) V(y), phi = cos(kx) F(y). D (U, V) = K U + Dy V; G F = (-K F, Gy F)."""
    h = 1.0 / n
    yc, yv = (np.arange(n) + 0.5) * h, np.arange(1, n) * h
    if kind in ("sbp42", "sbp21"):
        dcv, dvc, hv, hc = (sbp42 if kind == "sbp42" else sbp21)(n)
        Dy = np.array(dvc, float)[:, 1:n] / h
        Hc, Hv = np.array(hc, float) * h, np.array(hv, float)[1:n] * h
        Gy = -(Dy.T * Hc) / Hv[:, None]
        Ue, Ve = dg(yc), -K * g(yv)
        Wu, Wv = Ue - K * q(yc), Ve + dq(yv)
    else:
        _, Dy = closure464(n)
        Hc, Hv = np.full(n, h), np.full(n - 1, h)
        Gy = -Dy.T
        edges = np.arange(n + 1) * h
        Ue = (g(edges[1:]) - g(edges[:-1])) / h                              # cell average of g'
        Ve = -K * (Ig(yv + h / 2) - Ig(yv - h / 2)) / h                      # dual average of -K g
        Wu = Ue - K * (Iq(edges[1:]) - Iq(edges[:-1])) / h
        Wv = Ve + (q(yv + h / 2) - q(yv - h / 2)) / h

    def P(wu, wv):
        F = np.linalg.solve(-K * K * np.eye(n) + Dy @ Gy, K * wu + Dy @ wv)
        return wu + K * F, wv - Gy @ F
    U, V = P(Wu, Wv)
    U2, V2 = P(U, V)
    nrm = lambda a, b: math.sqrt(float(Hc @ a ** 2 + Hv @ b ** 2))
    eu, ev = np.abs(U - Ue), np.abs(V - Ve)
    far_c, far_v = (yc > 0.25) & (yc < 0.75), (yv > 0.25) & (yv < 0.75)
    return {"max": float(max(eu.max(), ev.max())), "max_u": float(eu.max()), "max_v": float(ev.max()),
            "far": float(max(eu[far_c].max(), ev[far_v].max())), "l2H": nrm(U - Ue, V - Ve),
            "div": float(np.abs(K * U + Dy @ V).max() / max(1.0, np.abs(K * Wu).max())),
            "idem": nrm(U2 - U, V2 - V) / nrm(U, V), "norm_ratio": nrm(U, V) / nrm(Wu, Wv),
            "argmax_v_row": int(ev.argmax()) + 1, "argmax_u_row": int(eu.argmax())}


def model_part():
    res = {}
    lines = {"sbp21": (1.8, 2.2), "sbp42": (2.6, 3.4), "c464": (0.7, 1.3)}
    ns = (16, 32, 64, 128, 256)
    for kind in ("sbp21", "sbp42", "c464"):
        r = {n: project(n, kind) for n in ns}
        sl = lambda key: [math.log2(r[a][key] / r[b][key]) for a, b in zip(ns[:-1], ns[1:])]
        lo, hi = lines[kind]
        s = sl("max")
        res[kind] = {"max": [r[n]["max"] for n in ns], "slopes_max": s, "slopes_far": sl("far"), "slopes_l2H": sl("l2H"),
                     "far": [r[n]["far"] for n in ns], "l2H": [r[n]["l2H"] for n in ns],
                     "argmax_rows_n256": [r[256]["argmax_u_row"], r[256]["argmax_v_row"]],
                     "div_max": max(r[n]["div"] for n in ns), "idem_max": max(r[n]["idem"] for n in ns),
                     "norm_ratio_max": max(r[n]["norm_ratio"] for n in ns),
                     "line": [lo, hi], "hit_order": bool(lo <= s[-1] <= hi)}
        res[kind]["hit_B4"] = bool(res[kind]["div_max"] <= 1e-9 and res[kind]["idem_max"] <= 1e-9
                                   and res[kind]["norm_ratio_max"] <= 1 + 1e-12)
    allhit = all(res[k]["hit_order"] for k in lines)
    res["reading"] = ("この模型では、全体の最大の誤差の次数 = 端の次数 + 1" if allhit
                      else "外れあり：端の次数 + 1 の決まりは、この模型で成り立つと書かない")
    return res


def main():
    res = {"exact": exact_part(), "model": model_part()}
    json.dump(res, sys.stdout, indent=1, ensure_ascii=False)
    print()
    for k in ("A1", "A2", "A3", "A4", "A5", "A6"):
        print(k, "当たり" if res["exact"][k]["hit"] else "外れ")
    for k in ("sbp21", "sbp42", "c464"):
        m = res["model"][k]
        print(k, "slope %.2f" % m["slopes_max"][-1], "当たり" if m["hit_order"] else "外れ", "B4",
              "当たり" if m["hit_B4"] else "外れ")
    print(res["model"]["reading"])


if __name__ == "__main__":
    main()
