"""#268（G1。F の依頼 2026-12-02）：内部 6 次・端 3 次の、コンパクトな（T = A^{-1}）スタガードの閉じ方が、正の対角の重みで
存在するか。design/268_g1_wall_closure.md の 6・6.1 節と同じ式を、大きい塊で解く。存在の確かめ 1 つ（採用する係数を決めない。
候補を増やさない）。**問い・選び方・語は、流す前に、このコミットに固定して push する。**

形    D = H_c^{-1} Δ T、G = -H_v^{-1} T^T Δ^T、T = A^{-1}。A の内部の行は 5 点 (-17, 308, 5178, 308, -17)/5760
      （点の値 → 双対の平均の 6 次の式。記号は 1 - θ²/24 + θ⁴/1920：T が 6 次）。随伴の対は構造から成り立つ（定理 1）。
      問いは精度と正値：端の行で D・G とも 3 次式まで正確（s = 3）、重みが正。
H_c   端の K 点。D・G が端まで 3 次式まで正確なら、SBP の関係から、H_c・H_v は 4 次式までの求積を正確に与える（定理 2 と同じ
      導出を (x^i, x_c^j)、i ≠ j、i + j <= 5 に当てる）。中点の公式の端の補正（Euler–Maclaurin：-(h²/24)[f'] + (7h⁴/5760)[f''']）
      から、片端のモーメントは Σd = 0、Σdξ = -1/24、Σdξ² = 0、Σdξ³ = 7/960、Σdξ⁴ = 0（d = H_c - 1、ξ は端からの距離、h = 1）。
      K = 5 なら一意。
未知数  各端：B = H_v A の行 1..R（R = K + 1 = 6。列 0..R+2）、H_v の R 個。
条件    発散：B X^(k) = H_v x^k（k = 0..3、行 1..R。X^(0) = 1、X^(k)_j = Σ_{i<j} H_c,i k x_c,i^{k-1}）。
        勾配：列 1..R+2 で Σ_r B[r][c] = 1、Σ_r B[r][c] r = c、Σ_r B[r][c] 3r² = 3c² + 1/4（内部の行の分を含めて）。
        (B, H_v) について線形（48 式・60 未知数）。
選び方（固定）  (1) K = 5 の一意の H_c。全て正でなければ (2) へ。 (2) K = 6：6 番目の重みのずれ t を [-0.5, 0.5] の 0.02 刻みで
        走査（K = 6 では、どの t でも 5 つのモーメントを満たす H_c がある）。H_c が全て正の t のうち、下の最小ノルムの解のずれが
        最小の物。 どちらでも、(B, H_v) は、内部の行の延長（H_v = 1）からの最小ノルムの解を 1 つ。
固定した語
  「存在する（この形で 1 つ確認）」：(E1) D・G が端の行で 3 次式まで正確（1e-9）、中央の行で 5 次式まで正確（1e-7）。
        (E2) H_v・H_c が全て正、A の条件数が 1e3 以下で、N = 32 と 64 で 10 % 以内。
        (E3) `268_g1_wall_structure.py` の射影の模型で、最大の誤差の傾き（128 → 256）が [3.6, 4.4]、発散・冪等が 1e-9 以下、
        ノルムが増えない。 を全て満たす。
  「この塊の形では見つからない」：線形の式が解けない（残差 > 1e-10）か、選び方 (1)(2) のどちらでも重みが正でない。
        一般の不可能とは書かない。
  それ以外：外した項目を書く。語は付けない。
予測（弱い〜中：数と、内部 4 次の場合の結果から）：存在する。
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

INNER = np.array([-17.0, 308.0, 5178.0, 308.0, -17.0]) / 5760.0
MOM = np.array([0.0, -1 / 24, 0.0, 7 / 960, 0.0])


def hc_block(K, t=None):
    xi = np.arange(K) + 0.5
    V = np.vstack([xi ** m for m in range(5)])
    if K == 5:
        return 1.0 + np.linalg.solve(V, MOM)
    rhs = MOM - V[:, 5] * t
    return 1.0 + np.concatenate([np.linalg.solve(V[:, :5], rhs), [t]])


def solve_end(hc):
    K = len(hc)
    R = K + 1
    ncol = R + 3
    J = R + 6
    hcx = np.concatenate([hc, np.ones(J)])
    xc = np.arange(len(hcx)) + 0.5
    X = [np.ones(J + 1)] + [np.array([(k * hcx[:j] * xc[:j] ** (k - 1)).sum() for j in range(J + 1)]) for k in (1, 2, 3)]
    nb = R * ncol
    nu = nb + R
    idx = lambda r, c: (r - 1) * ncol + c                 # noqa: E731
    Aeq, beq = [], []
    for r in range(1, R + 1):
        for k in range(4):
            row = np.zeros(nu)
            for c in range(ncol):
                row[idx(r, c)] = X[k][c]
            row[nb + r - 1] = -float(r) ** k
            Aeq.append(row)
            beq.append(0.0)
    wts = (lambda r: 1.0, lambda r: float(r), lambda r: 3.0 * r * r)
    rhs = (lambda c: 1.0, lambda c: float(c), lambda c: 3.0 * c * c + 0.25)
    for c in range(1, R + 3):
        for w, g in zip(wts, rhs):
            fix = sum(INNER[c - r + 2] * w(r) for r in range(R + 1, R + 5) if abs(c - r) <= 2)
            row = np.zeros(nu)
            for r in range(1, R + 1):
                row[idx(r, c)] = w(r)
            Aeq.append(row)
            beq.append(g(c) - fix)
    Aeq, beq = np.array(Aeq), np.array(beq)
    x0 = np.zeros(nu)
    for r in range(1, R + 1):
        for o in range(-2, 3):
            if 0 <= r + o < ncol:
                x0[idx(r, r + o)] = INNER[o + 2]
    x0[nb:] = 1.0
    dx, *_ = np.linalg.lstsq(Aeq, beq - Aeq @ x0, rcond=None)
    x = x0 + dx
    return {"hc": hc, "hv": x[nb:], "B": x[:nb].reshape(R, ncol), "residual": float(np.abs(Aeq @ x - beq).max()),
            "deviation": float(np.linalg.norm(dx)), "R": R, "n_eq": len(beq), "n_unknown": nu,
            "rank": int(np.linalg.matrix_rank(Aeq))}


def build(n, sol):
    h = 1.0 / n
    R, K = sol["R"], len(sol["hc"])
    A = np.zeros((n + 1, n + 1))
    A[0, 0] = A[n, n] = 1.0
    hv, hc = np.ones(n + 1), np.ones(n)
    for r in range(R + 1, n - R):
        A[r, r - 2:r + 3] = INNER
    for r in range(1, R + 1):
        for c in range(R + 3):
            A[r, c] = A[n - r, n - c] = sol["B"][r - 1, c] / sol["hv"][r - 1]
        hv[r] = hv[n - r] = sol["hv"][r - 1]
    for i in range(K):
        hc[i] = hc[n - 1 - i] = sol["hc"][i]
    T = np.linalg.inv(A)
    Dl = np.zeros((n, n + 1))
    for j in range(n):
        Dl[j, j], Dl[j, j + 1] = -1.0, 1.0
    Dfull = (Dl @ T) / (hc[:, None] * h)
    Dy = Dfull[:, 1:n]
    Hc, Hv = hc * h, hv[1:n] * h
    Gy = -(Dy.T * Hc) / Hv[:, None]
    return A, Dfull, Dy, Gy, Hc, Hv


def accuracy(n, sol):
    h = 1.0 / n
    A, Dfull, Dy, Gy, Hc, Hv = build(n, sol)
    xv, xc = np.arange(n + 1) * h, (np.arange(n) + 0.5) * h
    out = {}
    for k in range(7):
        ed = np.abs(Dfull @ xv ** k - (k * xc ** (k - 1) if k else 0 * xc))
        eg = np.abs(Gy @ xc ** k - (k * xv[1:n] ** (k - 1) if k else 0 * xv[1:n]))
        out["k%d" % k] = {"D_end": float(ed[:9].max()), "D_mid": float(ed[n // 2 - 2:n // 2 + 2].max()),
                          "G_end": float(eg[:9].max()), "G_mid": float(eg[n // 2 - 2:n // 2 + 2].max())}
    return out


def project(n, sol):
    h = 1.0 / n
    _, _, Dy, Gy, Hc, Hv = build(n, sol)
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
    res = {}
    hc = hc_block(5)
    res["H_c_K5"] = hc.tolist()
    sol = None
    if hc.min() > 0:
        sol = solve_end(hc)
        res["route"] = "K = 5"
    else:
        best = None
        for t in np.arange(-0.5, 0.5001, 0.02):
            h6 = hc_block(6, float(t))
            if h6.min() <= 0:
                continue
            s = solve_end(h6)
            if s["residual"] <= 1e-10 and s["hv"].min() > 0 and (best is None or s["deviation"] < best["deviation"]):
                best = s
        sol = best
        res["route"] = "K = 6（走査）"
    if sol is None or sol["residual"] > 1e-10 or sol["hv"].min() <= 0:
        res["word"] = "この塊の形では見つからない"
        if sol is not None:
            res["residual"], res["H_v"] = sol["residual"], sol["hv"].tolist()
        json.dump(res, sys.stdout, indent=1, ensure_ascii=False)
        print()
        return
    res.update({"H_c": sol["hc"].tolist(), "H_v": sol["hv"].tolist(), "residual": sol["residual"], "deviation": sol["deviation"],
                "n_eq": sol["n_eq"], "n_unknown": sol["n_unknown"], "rank": sol["rank"],
                "A_rows": (sol["B"] / sol["hv"][:, None]).tolist()})
    c32, c64 = (float(np.linalg.cond(build(n, sol)[0])) for n in (32, 64))
    res["cond_A_n32_n64"] = [c32, c64]
    e2 = bool(c32 <= 1e3 and abs(c64 - c32) <= 0.1 * c32)
    acc = accuracy(64, sol)
    res["accuracy_n64"] = acc
    e1 = all(acc["k%d" % k][key] <= 1e-9 for k in range(4) for key in ("D_end", "G_end", "D_mid", "G_mid")) \
        and all(acc["k%d" % k][key] <= 1e-7 for k in (4, 5) for key in ("D_mid", "G_mid"))
    ns = (16, 32, 64, 128, 256)
    r = {n: project(n, sol) for n in ns}
    sl = [math.log2(r[a]["max"] / r[b]["max"]) for a, b in zip(ns[:-1], ns[1:])]
    sl2 = [math.log2(r[a]["l2H"] / r[b]["l2H"]) for a, b in zip(ns[:-1], ns[1:])]
    e3 = bool(3.6 <= sl[-1] <= 4.4 and max(r[n]["div"] for n in ns) <= 1e-9 and max(r[n]["idem"] for n in ns) <= 1e-9
              and max(r[n]["norm_ratio"] for n in ns) <= 1 + 1e-12)
    res["projection"] = {"max": [r[n]["max"] for n in ns], "slopes_max": sl, "slopes_l2H": sl2,
                         "div_max": max(r[n]["div"] for n in ns), "idem_max": max(r[n]["idem"] for n in ns),
                         "norm_ratio_max": max(r[n]["norm_ratio"] for n in ns)}
    res["E1"], res["E2"], res["E3"] = bool(e1), e2, e3
    res["word"] = "存在する（この形で 1 つ確認）" if (e1 and e2 and e3) else "語なし：外した項目 " + ", ".join(
        k for k, v in (("E1", e1), ("E2", e2), ("E3", e3)) if not v)
    json.dump(res, sys.stdout, indent=1, ensure_ascii=False)
    print()
    print(res["word"])


if __name__ == "__main__":
    main()
