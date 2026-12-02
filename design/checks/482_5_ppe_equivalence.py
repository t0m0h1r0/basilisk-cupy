"""#482 順 5（高次の圧力の方程式の解法）の自己点検：コンパクトな `T = A^{-1}` の圧力の式 S = (ΔT) (ρ H_v)^{-1} (ΔT)^T と、
2 次の作用素 S₂ = Δ (ρ H_v)^{-1} Δ^T のスペクトルの同値性。小さい行列だけ（数秒）。**予測は、流す前に、このコミットに固定して push する。**

(P1) 一様な密度：一般化固有値 λ（S p = λ S₂ p、一定の圧力を除く）の範囲。
     1 次元・壁（G1 のコンパクトな閉じ方 S-acc、N = 32・64・128）と、2 次元（x 周期・y 壁、24 × 24）。
     予測：λ_min ≥ 0.95、λ_max ≤ 2.0、N に依らない（N = 64 と 128 で 2 % 以内）（中：内部の記号は 1 ≤ λ ≤ 1/A(π)² = 1.62）。
(P2) 密度の跳び（1 次元・壁、N = 64、重い相 [0.25, 0.625)、密度比 1・1e3・1e6）：
     切らない T：条件数 κ = λ_max/λ_min が密度比とともに増える（1e6 で、密度比 1 の 10 倍を超える）（中）。
     界面から 2 頂点以内の A の行を単位行列の行に替えた形（T を相の区間に切る）：κ ≤ 2.5、密度比 1e3・1e6 で同じ（5 % 以内）（中）。
(P3) 前処理つきの共役勾配法（前処理 = S₂ の厳密な逆。2 次元・一様な密度、(P1) の系）：相対の残差 1e-10 までの反復の回数 ≤ 20（中）。
     記録：前処理なしの回数。
(P4) 拡大系：流束の変数 U = T u で書いた鞍点の系 [[A^T M A, Δ^T], [Δ, 0]] の Schur の補行列が S に一致（相対 1e-10）。
"""

from __future__ import annotations

import importlib.util
import os

import numpy as np
from scipy.linalg import eigh

_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("cs", os.path.join(_here, "268_g1_compact_selection.py"))
CS = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CS)
OK = [True]


def expect(name, good, text):
    OK[0] = OK[0] and bool(good)
    print("%s %s  %s" % (name, "当たり" if good else "外れ", text), flush=True)


def wall_1d(n, cut=None):
    """(ΔT) and Δ on the interior vertices, H_v (interior), H_c, A; cut = boolean mask of vertices whose A row becomes identity."""
    sol = CS.select(CS.C6.hc_block(5), "acc")
    O = CS.build(n, sol)
    A = O["A"].copy()
    if cut is not None:
        for r in np.where(cut)[0]:
            A[r, :] = 0.0
            A[r, r] = 1.0
    Dl = np.zeros((n, n + 1))
    for j in range(n):
        Dl[j, j], Dl[j, j + 1] = -1.0, 1.0
    DT = Dl @ np.linalg.inv(A)
    return DT[:, 1:n], Dl[:, 1:n], O["Hv"][1:n], O["Hc"], A


def gen_eigs(S, S2):
    n = S.shape[0]
    J = np.ones((n, n)) / n
    lam = eigh(S + J * np.trace(S2) / n, S2 + J * np.trace(S2) / n, eigvals_only=True)
    return float(lam.min()), float(lam.max())


def p1_1d(n, rho=None, cut=None):
    DT, Dl, Hv, Hc, A = wall_1d(n, cut)
    w = 1.0 / ((rho if rho is not None else 1.0) * Hv)
    return gen_eigs((DT * w) @ DT.T, (Dl * w) @ Dl.T)


def ops_2d(nx, ny):
    hx = 1.0 / nx
    E = np.roll(np.eye(nx), 1, axis=1)
    Ax = sum(c * np.linalg.matrix_power(E, k) for c, k in zip(CS.INNER, (-2, -1, 0, 1, 2)))
    dx = E - np.eye(nx)
    DTy, Dly, Hv, Hc, _ = wall_1d(ny)
    Iy, Ix = np.eye(ny), np.eye(nx)
    # symmetric forms (Δ T) K ... : weights: x uniform (hx), y the SBP weights
    Bu, Bu2 = np.kron(dx @ np.linalg.inv(Ax), np.diag(Hc)), np.kron(dx, np.diag(Hc))          # x-difference of the u-fluxes times the y cell weight
    Bv, Bv2 = np.kron(hx * Ix, DTy), np.kron(hx * Ix, Dly)
    Mu, Mv = np.kron(hx * np.ones(nx), Hc), np.kron(hx * np.ones(nx), Hv)
    S = (Bu / Mu) @ Bu.T + (Bv / Mv) @ Bv.T
    S2 = (Bu2 / Mu) @ Bu2.T + (Bv2 / Mv) @ Bv2.T
    return S, S2


def pcg(S, rhs, Minv=None, tol=1e-10, maxit=2000):
    x = np.zeros_like(rhs)
    r = rhs.copy()
    z = Minv @ r if Minv is not None else r.copy()
    p = z.copy()
    rz = float(r @ z)
    r0 = np.linalg.norm(r)
    for it in range(1, maxit + 1):
        Sp = S @ p
        al = rz / float(p @ Sp)
        x += al * p
        r -= al * Sp
        if np.linalg.norm(r) <= tol * r0:
            return it
        z = Minv @ r if Minv is not None else r
        rz_new = float(r @ z)
        p = z + (rz_new / rz) * p
        rz = rz_new
    return maxit


def main():
    e = {n: p1_1d(n) for n in (32, 64, 128)}
    S, S2 = ops_2d(24, 24)
    e2 = gen_eigs(S, S2)
    p1 = all(v[0] >= 0.95 and v[1] <= 2.0 for v in list(e.values()) + [e2]) and abs(e[128][1] - e[64][1]) <= 0.02 * e[64][1]
    expect("(P1)", p1, "1 次元・壁：" + "、".join("N = %d：[%.4f, %.4f]" % (n, *e[n]) for n in e) + "。2 次元：[%.4f, %.4f]" % e2)
    n = 64
    xv = np.arange(1, n) / n
    heavy = (xv >= 0.25) & (xv < 0.625)
    xa = np.arange(n + 1) / n
    dist = np.minimum(np.abs(xa - 0.25), np.abs(xa - 0.625)) * n
    cutmask = dist <= 2.0 + 1e-9
    kap = {}
    for r in (1.0, 1e3, 1e6):
        rho = np.where(heavy, 1.0, 1.0 / r)
        for name, cut in (("切らない", None), ("切る", cutmask)):
            lo, hi = p1_1d(n, rho, cut)
            kap[(name, r)] = (lo, hi, hi / lo)
    p2 = kap[("切らない", 1e6)][2] > 10 * kap[("切らない", 1.0)][2] and all(kap[("切る", r)][2] <= 2.5 for r in (1.0, 1e3, 1e6)) \
        and abs(kap[("切る", 1e6)][2] - kap[("切る", 1e3)][2]) <= 0.05 * kap[("切る", 1e3)][2]
    expect("(P2)", p2, "κ（密度比 1・1e3・1e6）：切らない %s、切る %s" % (
        "・".join("%.3g" % kap[("切らない", r)][2] for r in (1.0, 1e3, 1e6)), "・".join("%.4f" % kap[("切る", r)][2] for r in (1.0, 1e3, 1e6))))
    rng = np.random.default_rng(0)
    rhs = rng.standard_normal(S.shape[0])
    rhs -= rhs.mean()
    one = np.ones(S.shape[0]) / np.sqrt(S.shape[0])
    Minv = np.linalg.pinv(S2)
    Pz = np.eye(S.shape[0]) - np.outer(one, one)
    it_p = pcg(Pz @ S @ Pz, rhs, Pz @ Minv @ Pz)
    it_0 = pcg(Pz @ S @ Pz, rhs, None)
    expect("(P3)", it_p <= 20, "反復の回数：前処理つき %d、前処理なし %d（24 × 24）" % (it_p, it_0))
    DT, Dl, Hv, Hc, A = wall_1d(32)
    Ai = A[1:32, 1:32]
    K = Ai.T @ np.diag(Hv) @ Ai
    schur = Dl @ np.linalg.solve(K, Dl.T)
    full = wall_1d(32)[0]
    S1 = (full / Hv) @ full.T
    d4 = float(np.abs(schur - S1).max() / np.abs(S1).max())
    expect("(P4)", d4 <= 1e-10, "拡大系の Schur の補行列と S の相対の差 %.1e" % d4)
    print("全て当たり" if OK[0] else "外れあり")


if __name__ == "__main__":
    main()
