"""#268 (G1 の端。F・B の問い 2026-12-02：壁の向きにもコンパクトな作用素を使い、端の閉じ方だけで随伴の対を保てるか)

存在の確かめ 1 つ（候補を増やす設計ではない。採用する係数を決めない）。design/268_g1_wall_closure.md の 6 節の式を、
内部 4 次のコンパクトな T = A^{-1}（A の内部の行 (1/24, 22/24, 1/24)）について解く。

形    D = H_c^{-1} Δ T、G = -H_v^{-1} T^T Δ^T（随伴の対は、どの T・正の対角の重みでも構造から成り立つ：定理 1）。
      問いは精度だけ：端の行で D・G とも 2 次（s = 2）にできるか、重みが正か。
未知数  各端：A の行 1..3（列 0..4 の 5 成分。B = H_v A として 15）、H_v の 3、H_c の 3。
条件    発散：B X^(k) = H_v x^k（k = 0, 1, 2、行 1..3）：9。 勾配：列 1..4 で Σ_r B[r][c] = 1、Σ_r B[r][c] r = c：8。
        H_c：Σ H_c = 3、Σ H_c x_c = 9/2 - 1/24（内部の行と、定理 2 から）：2（H_c の自由度 1 = t）。
        t を与えると、(B, H_v) について線形（17 式・18 未知数）。
選び方（固定）  t = H_c,0 を [0.80, 1.30] の 0.01 刻みで走査。各 t で、内部の行の延長（B0、H_v = 1）からの
        最小ノルムの解を取る。H_v・H_c が全て正で、A が正則（条件数 <= 1e3、N = 32 と 64 で 10 % 以内）の物のうち、
        延長からのずれが最小の t を 1 つ選ぶ。
実行の前に固定した語
  「存在する（この形で 1 つ確認）」：選んだ解が、(E1) D・G の端の行で 2 次式まで正確（1e-10）、内部で 4 次式まで
        正確な行がある、(E2) 重みが正・A が正則、(E3) design/checks/268_g1_wall_structure.py の射影の模型で、
        最大の誤差の傾き（128 → 256）が [2.6, 3.4]、発散・冪等が 1e-9 以下、ノルムが増えない、を全て満たす。
  「この 3 行の形では見つからない」：走査の全ての t で、線形の式が解けない（残差 > 1e-10）か、重みが正でない。
        一般の不可能とは書かない。
  それ以外（解はあるが E1〜E3 のどれかを外す）：外した項目を書く。語は付けない。
予測（弱い。数えただけ）：存在する。
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys

import numpy as np

_spec = importlib.util.spec_from_file_location("ws", os.path.join(os.path.dirname(os.path.abspath(__file__)), "268_g1_wall_structure.py"))
WS = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(WS)

R = 3
INNER = (1 / 24, 22 / 24, 1 / 24)


def hc_from(t):
    """H_c,0 = t; the two moment conditions fix the other two (h = 1)."""
    # h0 + h1 + h2 = 3;  0.5 h0 + 1.5 h1 + 2.5 h2 = 4.5 - 1/24
    m = 4.5 - 1 / 24
    h2 = m - 4.5 + t                     # from (second) - 1.5 (first): -h0 + h2 = m - 4.5
    h1 = 3 - t - h2
    return np.array([t, h1, h2])


def solve_end(t):
    hc = hc_from(t)
    ncol = R + 2
    # columns 0..R+2 are needed for X; X^(k)_j for j <= R + 2
    J = R + 3
    hcx = np.concatenate([hc, np.ones(J)])
    xc = np.arange(len(hcx)) + 0.5
    X = [np.ones(J + 1), np.array([hcx[:j].sum() for j in range(J + 1)]),
         np.array([(2 * hcx[:j] * xc[:j]).sum() for j in range(J + 1)])]
    nb = R * ncol
    nu = nb + R                                           # B (rows 1..R, cols 0..R+1), then H_v (1..R)
    idx = lambda r, c: (r - 1) * ncol + c                 # noqa: E731
    Aeq, beq = [], []
    for r in range(1, R + 1):
        for k in range(3):
            row = np.zeros(nu)
            for c in range(ncol):
                row[idx(r, c)] = X[k][c]
            row[nb + r - 1] = -float(r) ** k
            Aeq.append(row)
            beq.append(0.0)
    for c in range(1, R + 2):
        fix0 = fix1 = 0.0                                 # the interior rows' entries in column c
        for r in (R + 1, R + 2):
            for o, v in zip((-1, 0, 1), INNER):
                if r + o == c:
                    fix0 += v
                    fix1 += v * r
        row = np.zeros(nu)
        for r in range(1, R + 1):
            row[idx(r, c)] = 1.0
        Aeq.append(row)
        beq.append(1.0 - fix0)
        row = np.zeros(nu)
        for r in range(1, R + 1):
            row[idx(r, c)] = float(r)
        Aeq.append(row)
        beq.append(float(c) - fix1)
    Aeq, beq = np.array(Aeq), np.array(beq)
    x0 = np.zeros(nu)
    for r in range(1, R + 1):
        for o, v in zip((-1, 0, 1), INNER):
            x0[idx(r, r + o)] = v
    x0[nb:] = 1.0
    dx, *_ = np.linalg.lstsq(Aeq, beq - Aeq @ x0, rcond=None)
    x = x0 + dx
    res = float(np.abs(Aeq @ x - beq).max())
    B = x[:nb].reshape(R, ncol)
    hv = x[nb:]
    return {"t": t, "hc": hc, "hv": hv, "B": B, "residual": res, "deviation": float(np.linalg.norm(dx))}


def build(n, sol):
    """Full operators on [0, 1] with n cells: A ((n+1) x (n+1)), H_v, H_c (h = 1/n), D (n x (n-1)), G ((n-1) x n)."""
    h = 1.0 / n
    A = np.zeros((n + 1, n + 1))
    A[0, 0] = A[n, n] = 1.0
    hv = np.ones(n + 1)
    hc = np.ones(n)
    for r in range(1, n):
        for o, v in zip((-1, 0, 1), INNER):
            A[r, r + o] = v
    for r in range(1, R + 1):
        A[r, :] = 0.0
        A[n - r, :] = 0.0
        for c in range(R + 2):
            A[r, c] = sol["B"][r - 1, c] / sol["hv"][r - 1]
            A[n - r, n - c] = sol["B"][r - 1, c] / sol["hv"][r - 1]
        hv[r] = hv[n - r] = sol["hv"][r - 1]
    for i in range(R):
        hc[i] = hc[n - 1 - i] = sol["hc"][i]
    hv[0] = hv[n] = 0.5                                   # the wall vertices are not unknowns; value not used
    T = np.linalg.inv(A)
    Dl = np.zeros((n, n + 1))
    for j in range(n):
        Dl[j, j], Dl[j, j + 1] = -1.0, 1.0
    Dfull = (Dl @ T) / (hc[:, None] * h)
    Dy = Dfull[:, 1:n]
    Hc, Hv = hc * h, hv[1:n] * h
    Gy = -(Dy.T * Hc) / Hv[:, None]
    return A, T, Dfull, Dy, Gy, Hc, Hv


def accuracy(n, sol):
    h = 1.0 / n
    A, T, Dfull, Dy, Gy, Hc, Hv = build(n, sol)
    xv, xc = np.arange(n + 1) * h, (np.arange(n) + 0.5) * h
    out = {}
    for k in range(5):
        ed = np.abs(Dfull @ xv ** k - (k * xc ** (k - 1) if k else 0 * xc))
        eg = np.abs(Gy @ xc ** k - (k * xv[1:n] ** (k - 1) if k else 0 * xv[1:n]))
        out["k%d" % k] = {"D_end": float(ed[:5].max()), "D_in": float(ed[n // 2 - 2:n // 2 + 2].max()),
                          "G_end": float(eg[:5].max()), "G_in": float(eg[n // 2 - 2:n // 2 + 2].max())}
    out["cond_A"] = float(np.linalg.cond(A))
    return out


def project(n, sol):
    h = 1.0 / n
    _, _, _, Dy, Gy, Hc, Hv = build(n, sol)
    K = WS.K
    yc, yv = (np.arange(n) + 0.5) * h, np.arange(1, n) * h
    Ue, Ve = WS.dg(yc), -K * WS.g(yv)
    Wu, Wv = Ue - K * WS.q(yc), Ve + WS.dq(yv)

    def P(wu, wv):
        F = np.linalg.solve(-K * K * np.eye(n) + Dy @ Gy, K * wu + Dy @ wv)
        return wu + K * F, wv - Gy @ F
    U, V = P(Wu, Wv)
    U2, V2 = P(U, V)
    nrm = lambda a, b: math.sqrt(float(Hc @ a ** 2 + Hv @ b ** 2))      # noqa: E731
    return {"max": float(max(np.abs(U - Ue).max(), np.abs(V - Ve).max())), "l2H": nrm(U - Ue, V - Ve),
            "div": float(np.abs(K * U + Dy @ V).max() / max(1.0, np.abs(K * Wu).max())),
            "idem": nrm(U2 - U, V2 - V) / nrm(U, V), "norm_ratio": nrm(U, V) / nrm(Wu, Wv)}


def main():
    scan = []
    for t in np.arange(0.80, 1.3001, 0.01):
        s = solve_end(float(t))
        ok = s["residual"] <= 1e-10 and s["hv"].min() > 0 and s["hc"].min() > 0
        if ok:
            c32, c64 = (float(np.linalg.cond(build(n, s)[0])) for n in (32, 64))
            ok = c32 <= 1e3 and abs(c64 - c32) <= 0.1 * c32
        scan.append((ok, s["deviation"], s))
    solvable = sum(1 for o, _, s in scan if s["residual"] <= 1e-10)
    good = [(d, s) for o, d, s in scan if o]
    res = {"scan_points": len(scan), "linear_system_solvable": solvable, "admissible": len(good)}
    if not good:
        res["word"] = "この 3 行の形では見つからない"
        json.dump(res, sys.stdout, indent=1, ensure_ascii=False)
        print()
        return
    _, s = min(good, key=lambda z: z[0])
    res["chosen"] = {"t": s["t"], "H_c": s["hc"].tolist(), "H_v": s["hv"].tolist(),
                     "A_rows_1_3": (s["B"] / s["hv"][:, None]).tolist(), "deviation": s["deviation"], "residual": s["residual"]}
    acc = accuracy(64, s)
    res["accuracy_n64"] = acc
    e1 = all(acc["k%d" % k][key] <= 1e-10 for k in range(3) for key in ("D_end", "G_end", "D_in", "G_in")) \
        and all(acc["k%d" % k][key] <= 1e-8 for k in (3, 4) for key in ("D_in", "G_in"))
    ns = (16, 32, 64, 128, 256)
    r = {n: project(n, s) for n in ns}
    sl = [math.log2(r[a]["max"] / r[b]["max"]) for a, b in zip(ns[:-1], ns[1:])]
    sl2 = [math.log2(r[a]["l2H"] / r[b]["l2H"]) for a, b in zip(ns[:-1], ns[1:])]
    e3 = 2.6 <= sl[-1] <= 3.4 and max(r[n]["div"] for n in ns) <= 1e-9 and max(r[n]["idem"] for n in ns) <= 1e-9 \
        and max(r[n]["norm_ratio"] for n in ns) <= 1 + 1e-12
    res["projection"] = {"max": [r[n]["max"] for n in ns], "slopes_max": sl, "slopes_l2H": sl2,
                         "div_max": max(r[n]["div"] for n in ns), "idem_max": max(r[n]["idem"] for n in ns),
                         "norm_ratio_max": max(r[n]["norm_ratio"] for n in ns)}
    res["E1"], res["E2"], res["E3"] = bool(e1), True, bool(e3)
    res["word"] = "存在する（この形で 1 つ確認）" if (e1 and e3) else "語なし：外した項目 " + ", ".join(
        k for k, v in (("E1", e1), ("E3", e3)) if not v)
    json.dump(res, sys.stdout, indent=1, ensure_ascii=False)
    print()
    print(res["word"])


if __name__ == "__main__":
    main()
