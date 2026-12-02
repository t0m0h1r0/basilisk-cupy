"""#482 順 13（相の区間に切った高次の作用素の、端の閉じ方と帯との結合）の自己点検。1 次元・周期・1 モードの定常の射影の模型（数秒）。
**形・予測は、流す前に、このコミットに固定して push する。**

配置  y 周期、頂点 n 個・中心 n 個。帯 = y = 0.5 を中心に 12 セル（頂点 13 個：A の行は単位行列の行）。それ以外は、コンパクトな 6 次の
      T = A^{-1}（A は 5 重対角）。セルの体積は一様（H_c = h）：2 次元の階段状の境でも圧力の内積が一様に取れる形（設計の 2 節）。
      発散 D = Δ T / h、勾配 G = −H_v^{-1} D^T h（随伴）。
帯の境の形（3 通り）
   cut   区間の行はコンパクトな式のまま（帯の頂点の値を使う）、帯の行は単位行列の行。重みは一様（H_v = h）。閉じ方なし
   J1    帯の境から区間の側の 3 行と、その重み H_v（境の頂点の重みを含む）を作り替える：T 1 = 1、T x = x（面の値が 1 次式まで正確）と、
         T* 1 = 1（随伴の勾配が定数まで正確。T* = H_v^{-1} T^T h）。線形の式の、内部の行の延長からの最小ノルムの解
   none  帯なし（全て高次：基準）
模型  x は 1 モード（k = 2π、微分は厳密）。ψ = sin(kx) g(y)、g = sin 2π(y − 0.1) exp(cos 2π(y − 0.3))、足す勾配 φ = cos(kx) exp(sin 2πy)。
      w = u + grad φ を射影して u との差の最大。N = 32・64・128・256、次数は 128 → 256。
予測（固定）
  (J0) 道具：3 通りとも、射影の後の発散・冪等が 1e-9 以下、質量のノルムが増えない。none の次数が 5.5 以上（6 次。丸めの床に当たらない範囲で）。
       J1 の線形の式の残差 1e-10 以下、重みが正、A の条件数 10 以下。
  (J1a) cut：帯の境の隣の頂点で、一次式の圧力に対する勾配の誤差が、格子に依らない大きさ（相対 1e-3 以上。N = 64 と 128 で 10 % 以内）（中〜強：
        T の列の和が 1 でない）。全体の最大の誤差の次数が [0.7, 1.3]（中）。
  (J1b) J1：一次式の圧力に対する勾配、一次式の速度に対する発散が、全ての行で丸め（1e-10）。全体の最大の誤差の次数が [1.7, 2.4]（中：
        端の次数 1 + 1）。
  記録：帯から 16 セル以上離れた所の誤差の次数（cut・J1）。実行の記録（消さない）  1 回目：離れた所の印が N = 32 で空になり、値を出す前に落ちた（作りの誤り。直した）。
    2 回目：(J0)・(J1a) 当たり（cut：一次式の勾配の誤差 5.66e-2 で格子に依らない、次数 1.16）。**(J1b) 外れ**：J1 の一次式の勾配の誤差が 5.7e-2 のまま、
    次数 0.90。調べると、J1 の線形の式の列の条件に、内部の行 R+3・R+4 の分が抜けていて、A^T H_v = 1 が 1 つの列で 5 % 破れていた
    （**確かめの作りの誤り**。J1 の形そのものの結果ではない）。列の条件を直して流し直す。予測と線は変えていない。
"""

from __future__ import annotations

import math

import numpy as np

INNER = np.array([-17.0, 308.0, 5178.0, 308.0, -17.0]) / 5760.0
K = 2 * math.pi
R = 3


def j1_rows():
    """h = 1, junction vertex 0, segment vertices 1.. : B = H_v A rows 1..R (columns 0..R+2), hv_1..R, hv_0."""
    ncol = R + 3
    nb = R * ncol
    nu = nb + R + 1
    idx = lambda r, c: (r - 1) * ncol + c                     # noqa: E731
    A, b = [], []
    for r in range(1, R + 1):
        for k in (0, 1):
            row = np.zeros(nu)
            for c in range(ncol):
                row[idx(r, c)] = float(c) ** k
            row[nb + r - 1] = -float(r) ** k
            A.append(row)
            b.append(0.0)
    for c in range(ncol):
        fix = sum(INNER[c - r + 2] for r in range(R + 1, R + 5) if abs(c - r) <= 2)   # 直し：最初の版は行 R+1・R+2 だけで、列 R+1・R+2 に入る行 R+3・R+4 の分が抜けていた
        row = np.zeros(nu)
        for r in range(1, R + 1):
            row[idx(r, c)] = 1.0
        if c == 0:
            row[-1] = 1.0
        if 1 <= c <= R:
            row[nb + c - 1] = 0.0                              # hv_c enters through B rows only (B = H_v A)
        A.append(row)
        b.append(1.0 - fix)
    A, b = np.array(A), np.array(b)
    x0 = np.zeros(nu)
    for r in range(1, R + 1):
        for o in range(-2, 3):
            if 0 <= r + o < ncol:
                x0[idx(r, r + o)] = INNER[o + 2]
    x0[nb:] = 1.0
    dx, *_ = np.linalg.lstsq(A, b - A @ x0, rcond=None)
    x = x0 + dx
    return x[:nb].reshape(R, ncol), x[nb:nb + R], float(x[-1]), float(np.abs(A @ x - b).max())


def build(n, kind):
    h = 1.0 / n
    A = np.zeros((n, n))
    hv = np.ones(n)
    for r in range(n):
        for c, k in zip(INNER, (-2, -1, 0, 1, 2)):
            A[r, (r + k) % n] = c
    res = 0.0
    if kind != "none":
        lo, hi = n // 2 - 6, n // 2 + 6                        # band vertices lo..hi (junction vertices lo and hi)
        for r in range(lo, hi + 1):
            A[r, :] = 0.0
            A[r, r] = 1.0
        if kind == "J1":
            B, hvr, hv0, res = j1_rows()
            for r in range(1, R + 1):
                A[hi + r, :] = 0.0
                A[lo - r, :] = 0.0
                for c in range(R + 3):
                    A[hi + r, (hi + c) % n] = B[r - 1, c] / hvr[r - 1]
                    A[lo - r, (lo - c) % n] = B[r - 1, c] / hvr[r - 1]
                hv[hi + r] = hv[lo - r] = hvr[r - 1]
            hv[hi] = hv[lo] = hv0
    T = np.linalg.inv(A)
    Dl = np.roll(np.eye(n), 1, axis=1) - np.eye(n)             # centre j: U_{j+1} - U_j
    Dy = Dl @ T / h
    Hv = hv * h
    Gy = -(Dy.T * h) / Hv[:, None]
    return A, Dy, Gy, Hv, res


def g(y):
    return np.sin(2 * np.pi * (y - 0.1)) * np.exp(np.cos(2 * np.pi * (y - 0.3)))


def dg(y):
    a, b = 2 * np.pi * (y - 0.1), 2 * np.pi * (y - 0.3)
    return 2 * np.pi * np.exp(np.cos(b)) * (np.cos(a) - np.sin(a) * np.sin(b))


def q(y):
    return np.exp(np.sin(2 * np.pi * y))


def dq(y):
    return 2 * np.pi * np.cos(2 * np.pi * y) * q(y)


def project(n, kind):
    h = 1.0 / n
    A, Dy, Gy, Hv, res = build(n, kind)
    yc, yv = (np.arange(n) + 0.5) * h, np.arange(n) * h
    Ue, Ve = dg(yc), -K * g(yv)
    Wu, Wv = Ue - K * q(yc), Ve + dq(yv)

    def P(wu, wv):
        F = np.linalg.solve(-K * K * np.eye(n) + Dy @ Gy, K * wu + Dy @ wv)
        return wu + K * F, wv - Gy @ F
    U, V = P(Wu, Wv)
    U2, V2 = P(U, V)
    nrm = lambda a, b: math.sqrt(float(h * (a ** 2).sum() + Hv @ b ** 2))      # noqa: E731
    eu, ev = np.abs(U - Ue), np.abs(V - Ve)
    far_c, far_v = np.abs(yc - 0.5) >= 16 * h, np.abs(yv - 0.5) >= 16 * h     # 直し：最初の版は 22 h（文と違う）で、N = 32 で空になり、値を出す前に落ちた
    # consistency on linear functions near the junctions (local coordinate, no periodic wrap issue: use a window)
    win = np.arange(n // 2 - 14, n // 2 + 15)
    lin_g = float(np.abs((Gy @ (yc - 0.5))[win] - 1.0).max()) if kind != "none" else 0.0
    lin_d = float(np.abs((Dy @ (yv - 0.5))[win[:-1]] - 1.0).max()) if kind != "none" else 0.0
    far = float(max(eu[far_c].max(), ev[far_v].max())) if far_c.any() and far_v.any() else float("nan")
    return {"max": float(max(eu.max(), ev.max())), "far": far,
            "div": float(np.abs(K * U + Dy @ V).max() / np.abs(K * Wu).max()), "idem": nrm(U2 - U, V2 - V) / nrm(U, V),
            "nr": nrm(U, V) / nrm(Wu, Wv), "lin_g": lin_g, "lin_d": lin_d, "res": res, "hv_min": float(Hv.min() / h),
            "cond": float(np.linalg.cond(A))}


def main():
    ns = (32, 64, 128, 256)
    out = {k: {n: project(n, k) for n in ns} for k in ("none", "cut", "J1")}
    sl = lambda k, key: [math.log2(out[k][a][key] / out[k][b][key]) for a, b in zip(ns[:-1], ns[1:])]      # noqa: E731
    tools = all(out[k][n]["div"] <= 1e-9 and out[k][n]["idem"] <= 1e-9 and out[k][n]["nr"] <= 1 + 1e-12 for k in out for n in ns)
    j0 = tools and max(sl("none", "max")[:2]) >= 5.5 and out["J1"][64]["res"] <= 1e-10 and out["J1"][64]["hv_min"] > 0 and out["J1"][64]["cond"] <= 10
    print("(J0) %s  none の次数 %s（誤差 %s）。J1：残差 %.1e、重みの最小 %.4f、cond(A) %.3f" % (
        "当たり" if j0 else "外れ", "・".join("%.2f" % x for x in sl("none", "max")), " ".join("%.2e" % out["none"][n]["max"] for n in ns),
        out["J1"][64]["res"], out["J1"][64]["hv_min"], out["J1"][64]["cond"]))
    c64, c128 = out["cut"][64]["lin_g"], out["cut"][128]["lin_g"]
    s_cut = sl("cut", "max")
    ja = c64 >= 1e-3 and abs(c128 - c64) <= 0.1 * c64 and 0.7 <= s_cut[-1] <= 1.3
    print("(J1a) %s  cut：一次式の勾配の誤差 %.3e・%.3e（N = 64・128）、発散 %.1e。最大の誤差 %s、次数 %s。離れた所の次数 %s" % (
        "当たり" if ja else "外れ", c64, c128, out["cut"][64]["lin_d"], " ".join("%.2e" % out["cut"][n]["max"] for n in ns),
        "・".join("%.2f" % x for x in s_cut), "・".join("%.2f" % x for x in sl("cut", "far")[1:])))
    s_j = sl("J1", "max")
    jb = out["J1"][64]["lin_g"] <= 1e-10 and out["J1"][64]["lin_d"] <= 1e-10 and 1.7 <= s_j[-1] <= 2.4
    print("(J1b) %s  J1：一次式の勾配の誤差 %.1e、発散 %.1e。最大の誤差 %s、次数 %s。離れた所の次数 %s" % (
        "当たり" if jb else "外れ", out["J1"][64]["lin_g"], out["J1"][64]["lin_d"], " ".join("%.2e" % out["J1"][n]["max"] for n in ns),
        "・".join("%.2f" % x for x in s_j), "・".join("%.2f" % x for x in sl("J1", "far")[1:])))


if __name__ == "__main__":
    main()
