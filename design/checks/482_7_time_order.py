"""#482 順 7（射影つきの時間積分の高次化）の自己点検。小さい常微分・微分代数の模型だけ（数秒）。**予測は、流す前に、このコミットに固定して push する。**

(O1) D が記憶から書いた IMEX の係数（Ascher・Ruuth・Spiteri 1997 の (4,4,3) の組）が、加法の Runge–Kutta の 3 次の条件
     （b・c・A を 2 つの表のどちらから取っても：Σb = 1、Σb c = 1/2、Σb c c' = 1/3、Σb A c = 1/6）を全て満たす（1e-13）。
     満たさなければ、「係数の記憶が誤り：原著から取る」と書き、(O4) は読まない。予測：満たす（中：記憶）。
(O2) 陽的な部分の、虚軸の上の安定の限界（|R(iy)| ≤ 1 + 1e-12 となる最大の y）：古典の RK4 は 2.82〜2.84（強い）。
     (4,4,3) の陽的な部分：記録（移流が歪対称〔純虚の固有値〕なので、虚軸を含まない方式は使えない）。予測：0.5 以上（弱い）。
(O3) 拘束が時間に依らない微分代数の模型 u' = f(u, t) − G p、D u = 0（10 次元、D は 3 × 10 の乱数、G = D^T、f は 2 次の非線形 + 時間に依る強制）：
     各段で射影する古典の RK4 の、速度の次数（Δt を半分ずつ 4 本）が 3.8 以上（強い：射影した常微分方程式の RK と同じ）。
     圧力：u^{n+1} から 1 回の求解で作り直した圧力の次数が 3.8 以上（強い）。最後の段の乗数をそのまま圧力と読んだ物の次数は 3 未満（弱い）。
(O4) 同じ模型に硬い線形の項（−κ S、S は対称正定値、κ = 1 と 1e4）を足し、(4,4,3) の IMEX（硬い項を陰的、各段で射影）で解く：
     κ = 1 の速度の次数が 2.8〜3.2（中）。κ = 1e4 の次数：記録（陰的な部分の段の次数が 1 なので、時間に依る強制で 2 の近くに落ちうる）。
"""

from __future__ import annotations

import itertools

import numpy as np

AI = np.array([[0, 0, 0, 0, 0], [0, 1 / 2, 0, 0, 0], [0, 1 / 6, 1 / 2, 0, 0], [0, -1 / 2, 1 / 2, 1 / 2, 0], [0, 3 / 2, -3 / 2, 1 / 2, 1 / 2]])
BI = np.array([0, 3 / 2, -3 / 2, 1 / 2, 1 / 2])
AE = np.array([[0, 0, 0, 0, 0], [1 / 2, 0, 0, 0, 0], [11 / 18, 1 / 18, 0, 0, 0], [5 / 6, -5 / 6, 1 / 2, 0, 0], [1 / 4, 7 / 4, 3 / 4, -7 / 4, 0]])
BE = np.array([1 / 4, 7 / 4, 3 / 4, -7 / 4, 0])
RK4A = np.array([[0, 0, 0, 0], [0.5, 0, 0, 0], [0, 0.5, 0, 0], [0, 0, 1, 0]])
RK4B = np.array([1 / 6, 1 / 3, 1 / 3, 1 / 6])
OK = [True]


def expect(name, good, text):
    OK[0] = OK[0] and bool(good)
    print("%s %s  %s" % (name, "当たり" if good else "外れ", text), flush=True)


def order3_defect():
    tabs = [(AI, BI), (AE, BE)]
    worst = 0.0
    for (_, b) in tabs:
        worst = max(worst, abs(b.sum() - 1))
        for (A1, _) in tabs:
            c1 = A1.sum(1)
            worst = max(worst, abs(b @ c1 - 0.5))
            for (A2, _) in tabs:
                c2 = A2.sum(1)
                worst = max(worst, abs(b @ (c1 * c2) - 1 / 3), abs(b @ (A1 @ c2) - 1 / 6))
    return worst


def imag_limit(A, b):
    s = len(b)
    one = np.ones(s)
    last = 0.0
    for y in np.arange(0.01, 6.0, 0.01):
        z = 1j * y
        R = 1 + z * (b @ np.linalg.solve(np.eye(s) - z * A, one))
        if abs(R) > 1 + 1e-12:
            break
        last = y
    return last


rng = np.random.default_rng(7)
ND, NC = 10, 3
D = rng.standard_normal((NC, ND))
G = D.T
P = np.eye(ND) - G @ np.linalg.solve(D @ G, D)
Am = 0.5 * rng.standard_normal((ND, ND))
Bm = 0.3 * rng.standard_normal((ND, ND))
Q = rng.standard_normal((ND, ND))
S = Q @ Q.T / ND + np.eye(ND)
s0 = rng.standard_normal(ND)
U0 = P @ rng.standard_normal(ND)


def f(u, t):
    return Am @ u + Bm @ (u * u) + s0 * np.sin(3.0 * t)


def pressure(u, t, kappa=0.0):
    return np.linalg.solve(D @ G, D @ (f(u, t) - kappa * (S @ u)))


def herk4(steps, T=1.0):
    tau = T / steps
    u, t = U0.copy(), 0.0
    lam = None
    for _ in range(steps):
        ks, Us = [], [u]
        for i in range(4):
            if i > 0:
                w = u + tau * sum(RK4A[i, j] * ks[j] for j in range(i))
                Us.append(P @ w)
            ks.append(f(Us[i], t + RK4A[i].sum() * tau))
        w = u + tau * sum(RK4B[j] * ks[j] for j in range(4))
        phi = np.linalg.solve(D @ G, D @ w)                    # multiplier of the last projection (= tau x a weighted pressure)
        u = w - G @ phi
        lam = phi / tau
        t += tau
    return u, lam, pressure(u, t)


def imex443(steps, kappa, T=1.0):
    tau = T / steps
    u, t = U0.copy(), 0.0
    L = -kappa * S
    PL = P @ L
    for _ in range(steps):
        Us, Ne, Li = [u], [f(u, t)], [PL @ u]
        for i in range(1, 5):
            rhs = u + tau * sum(AE[i, j] * (P @ Ne[j]) for j in range(i)) + tau * sum(AI[i, j] * Li[j] for j in range(1, i))
            Ui = np.linalg.solve(np.eye(ND) - tau * AI[i, i] * PL, rhs)
            Us.append(P @ Ui)
            Ne.append(f(Us[i], t + AE[i].sum() * tau))
            Li.append(PL @ Us[i])
        u = u + tau * sum(BE[j] * (P @ Ne[j]) for j in range(5)) + tau * sum(BI[j] * Li[j] for j in range(5))
        u = P @ u
        t += tau
    return u


def slopes(errs):
    return [float(np.log2(errs[k] / errs[k + 1])) for k in range(len(errs) - 1)]


def main():
    d = order3_defect()
    o1 = d <= 1e-13
    expect("(O1)", o1, "(4,4,3) の 3 次の条件の残差の最大 %.1e" % d)
    y4, y3 = imag_limit(RK4A, RK4B), imag_limit(AE, BE)
    expect("(O2)", 2.82 <= y4 <= 2.84 and y3 >= 0.5, "虚軸の安定の限界：RK4 %.2f、(4,4,3) の陽的な部分 %.2f" % (y4, y3))
    ref_u, _, ref_p = herk4(6400)
    eu, ep, el = [], [], []
    for n in (25, 50, 100, 200):
        u, lam, p = herk4(n)
        eu.append(np.abs(u - ref_u).max())
        ep.append(np.abs(p - ref_p).max())
        el.append(np.abs(lam - ref_p).max())
    su, sp, sl = slopes(eu), slopes(ep), slopes(el)
    expect("(O3)", su[-1] >= 3.8 and sp[-1] >= 3.8 and sl[-1] < 3.0,
           "射影つきの RK4：速度の次数 %s、作り直した圧力 %s、最後の段の乗数 %s" % (
               "・".join("%.2f" % x for x in su), "・".join("%.2f" % x for x in sp), "・".join("%.2f" % x for x in sl)))
    if o1:
        out = {}
        for kappa in (1.0, 1e4):
            ref = imex443(3200, kappa)
            e = [np.abs(imex443(n, kappa) - ref).max() for n in (25, 50, 100, 200)]
            out[kappa] = (e, slopes(e))
        expect("(O4)", 2.8 <= out[1.0][1][-1] <= 3.2, "(4,4,3) の IMEX：κ = 1 の次数 %s。κ = 1e4（記録）：誤差 %s、次数 %s" % (
            "・".join("%.2f" % x for x in out[1.0][1]), "・".join("%.2e" % x for x in out[1e4][0]), "・".join("%.2f" % x for x in out[1e4][1])))
    else:
        print("(O4) 読まない（係数の記憶が誤り：原著から取る）")
    print("全て当たり" if OK[0] else "外れあり")


if __name__ == "__main__":
    main()
