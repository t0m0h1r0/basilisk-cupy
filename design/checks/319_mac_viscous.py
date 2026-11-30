"""design/319 の 3 節の確認：固定 MAC 型の粘性の項（応力の形）、壁、密度・粘度の不連続。小さい行列だけ（ソルバーは動かさない）。

配置（2 次元、格子幅 h）
  x の面の速度 u[i, j]：位置 (i h, (j + 1/2) h)。y の面の速度 v[i, j]：位置 ((i + 1/2) h, j h)。壁の面は 0 で、未知数に入れない
  伸びのひずみ e_xx・e_yy：セルの中心（面の速度の、隣どうしの差）
  ずりのひずみ γ = ∂_y u + ∂_x v：格子の節点 (i h, j h)。壁の上の節点では、壁の接線の速度（0）との片側の差（幅 h/2）
  散逸 Φ(u) = Σ_セル 2 μ_c h² (e_xx² + e_yy²) + Σ_節点 μ_n A_n γ²（A_n = h²、壁の上の節点は h²/2）。 K = Φ の行列（対称）
  粘性の力（双対の制御体積の運動量に入る）= −K u

確かめること
  (V1) K は対称で半正定値（μ がセル・節点ごとに乱数でも）。 u^T K u = Φ
  (V2) 周期：粘性の力の総和は 0。零空間は並進だけ
  (V4) μ が一様：K u = −μ h² (Δ_h u + G_0 D_0 u)（周期でも、壁でも）。D_0 u = 0 なら 5 点のラプラシアンと同じ
  (V5) 後退 Euler (M + Δt K) u' = M u で、運動エネルギー u^T M u / 2 が増えない（密度比 1000、粘度比 1000 の乱数）
  (V6) 一様密度で、発散なしの u の粘性の加速度の発散 D_0 M^{-1} K u：周期では 0、壁では壁に接するセルにだけ残る
  (L1) 1 次元（壁に平行な成分）：一様な粘度の Poiseuille の、壁の閉じ方（反射）の誤差の次数
  (L2) 1 次元の二層の Couette・Poiseuille：ずりの粘度の作り方（算術・調和 × セルの体積率の平均・速度の点の間の実際の割合）の誤差の次数

実行：python design/checks/319_mac_viscous.py        （numpy。数秒）
"""

import numpy as np


class Grid:
    """Unknown numbering and the strain operator on an n x n grid, periodic or with walls on all four sides."""

    def __init__(self, n, periodic):
        self.n, self.periodic, self.h = n, periodic, 1.0 / n
        self.iu, self.iv = {}, {}
        k = 0
        for i in range(n if periodic else n + 1):
            for j in range(n):
                if periodic or 0 < i < n:
                    self.iu[(i, j)] = k
                    k += 1
        for i in range(n):
            for j in range(n if periodic else n + 1):
                if periodic or 0 < j < n:
                    self.iv[(i, j)] = k
                    k += 1
        self.nf = k

    def u(self, i, j):
        """(index, sign) of the x-face (i, j), or None for a wall face (value 0)."""
        n = self.n
        if self.periodic:
            return self.iu[(i % n, j % n)]
        return self.iu.get((i, j))

    def v(self, i, j):
        n = self.n
        if self.periodic:
            return self.iv[(i % n, j % n)]
        return self.iv.get((i, j))

    def strain(self):
        """Rows: e_xx, e_yy at the cells, then gamma at the nodes. Returns E, the kinds, the positions, the areas / h^2."""
        n, h = self.n, self.h
        rows, kind, pos, area = [], [], [], []

        def add(entries, k, p, a):
            r = np.zeros(self.nf)
            for idx, c in entries:
                if idx is not None:
                    r[idx] += c
            rows.append(r)
            kind.append(k)
            pos.append(p)
            area.append(a)

        for i in range(n):
            for j in range(n):
                add([(self.u(i + 1, j), 1 / h), (self.u(i, j), -1 / h)], "xx", (i, j), 1.0)
                add([(self.v(i, j + 1), 1 / h), (self.v(i, j), -1 / h)], "yy", (i, j), 1.0)
        nodes = [(i, j) for i in range(n) for j in range(n)] if self.periodic else \
                [(i, j) for i in range(n + 1) for j in range(n + 1)]
        for i, j in nodes:
            if self.periodic:
                add([(self.u(i, j), 1 / h), (self.u(i, j - 1), -1 / h), (self.v(i, j), 1 / h), (self.v(i - 1, j), -1 / h)], "xy", (i, j), 1.0)
                continue
            on_x, on_y = i in (0, n), j in (0, n)
            if on_x and on_y:
                continue                                   # the corner nodes touch wall faces only: never used
            if on_y:                                       # wall y = 0 or 1: one-sided difference of u over h / 2, d(v)/dx = 0
                s = 1.0 if j == 0 else -1.0
                add([(self.u(i, 0 if j == 0 else n - 1), s * 2 / h)], "xy", (i, j), 0.5)
            elif on_x:
                s = 1.0 if i == 0 else -1.0
                add([(self.v(0 if i == 0 else n - 1, j), s * 2 / h)], "xy", (i, j), 0.5)
            else:
                add([(self.u(i, j), 1 / h), (self.u(i, j - 1), -1 / h), (self.v(i, j), 1 / h), (self.v(i - 1, j), -1 / h)], "xy", (i, j), 1.0)
        return np.array(rows), kind, pos, np.array(area)

    def div(self):
        n, h = self.n, self.h
        D = np.zeros((n * n, self.nf))
        for i in range(n):
            for j in range(n):
                for idx, c in ((self.u(i + 1, j), 1 / h), (self.u(i, j), -1 / h), (self.v(i, j + 1), 1 / h), (self.v(i, j), -1 / h)):
                    if idx is not None:
                        D[i * n + j, idx] += c
        return D

    def laplacian(self):
        """The 5-point Laplacian of each component; walls: the normal neighbour is the wall face (0), the tangential ghost is -u."""
        n, h = self.n, self.h
        L = np.zeros((self.nf, self.nf))
        for (i, j), k in self.iu.items():
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                L[k, k] -= 1 / h**2
                if not self.periodic and not 0 <= j + dj < n:
                    L[k, k] -= 1 / h**2                     # ghost = -u
                    continue
                idx = self.u(i + di, j + dj)
                if idx is not None:
                    L[k, idx] += 1 / h**2
        for (i, j), k in self.iv.items():
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                L[k, k] -= 1 / h**2
                if not self.periodic and not 0 <= i + di < n:
                    L[k, k] -= 1 / h**2
                    continue
                idx = self.v(i + di, j + dj)
                if idx is not None:
                    L[k, idx] += 1 / h**2
        return L

    def dual_mass(self, rho):
        n, h = self.n, self.h
        m = np.zeros(self.nf)
        for (i, j), k in self.iu.items():
            m[k] = 0.5 * (rho[(i - 1) % n, j] + rho[i % n, j]) * h * h
        for (i, j), k in self.iv.items():
            m[k] = 0.5 * (rho[i, (j - 1) % n] + rho[i, j % n]) * h * h
        return m


def stiffness(g, mu_cell, mu_node):
    E, kind, pos, area = g.strain()
    w = np.array([(2.0 * mu_cell[p] if k != "xy" else mu_node[p]) * a * g.h**2 for k, p, a in zip(kind, pos, area)])
    return E.T @ (w[:, None] * E), E, w


def two_dim(n, periodic, seed):
    rng = np.random.default_rng(seed)
    g = Grid(n, periodic)
    h = g.h
    out = {}
    mu_c = 10.0 ** rng.uniform(-3, 0, (n, n))
    mu_n = {(i, j): 10.0 ** rng.uniform(-3, 0) for i in range(n + 1) for j in range(n + 1)}
    K, E, w = stiffness(g, mu_c, mu_n)
    u = rng.standard_normal(g.nf)
    ev = np.linalg.eigvalsh(K)
    out["V1 対称性"] = np.abs(K - K.T).max() / np.abs(K).max()
    out["V1 最小の固有値 / 最大"] = ev[0] / ev[-1]
    out["V1 u^T K u − Φ"] = abs(u @ K @ u - (w * (E @ u) ** 2).sum()) / (u @ K @ u)
    if periodic:
        f = -K @ u
        nx = len(g.iu)
        out["V2 粘性の力の総和（x・y）"] = max(abs(f[:nx].sum()), abs(f[nx:].sum())) / np.abs(f).sum()
        out["V2 零空間の次元 − 2"] = float((ev < 1e-12 * ev[-1]).sum() - 2)
    else:
        out["V2 壁：零空間の次元"] = float((ev < 1e-12 * ev[-1]).sum())
    # V4: uniform viscosity
    K1, _, _ = stiffness(g, np.ones((n, n)), {k: 1.0 for k in mu_n})
    D = g.div()
    G0 = -D.T                                               # (p_R - p_L) / h on the faces
    L = g.laplacian()
    out["V4 K + h²(Δ_h + G_0 D_0)（μ 一様）"] = np.abs(K1 + h * h * (L + G0 @ D)).max() / np.abs(K1).max()
    # V5: backward Euler, density and viscosity ratios 1000
    rho = np.where(rng.random((n, n)) < 0.5, 1.0, 1e-3)
    m = g.dual_mass(rho)
    worst = -np.inf
    for dt in (1e-4, 1e-2, 1.0, 1e2):
        u1 = np.linalg.solve(np.diag(m) + dt * K, m * u)
        worst = max(worst, (m * u1 * u1).sum() / (m * u * u).sum() - 1.0)
    out["V5 後退 Euler：運動エネルギーの比 − 1 の最大（負なら減る）"] = worst
    # V6: the divergence of the viscous acceleration of a divergence-free field, uniform density
    _, _, Vt = np.linalg.svd(D)
    z = Vt[np.linalg.matrix_rank(D):].T @ rng.standard_normal(g.nf - np.linalg.matrix_rank(D))
    assert np.abs(D @ z).max() < 1e-9
    d = (D @ (K1 @ z) / (h * h)).reshape(n, n)
    ref = np.abs(L @ z).max() / h
    if periodic:
        out["V6 周期：発散なしの場の粘性の加速度の発散"] = np.abs(d).max() / ref
    else:
        inner = np.abs(d[1:-1, 1:-1]).max() / ref
        edge = d.copy()
        edge[1:-1, 1:-1] = 0.0
        out["V6 壁：同、壁に接しないセル"] = inner
        out["V6 壁：同、壁に接するセル（残る）"] = np.abs(edge).max() / ref
    return out


def layered(n, y_int, mu1, mu2, force, mean, fraction):
    """x-momentum of a flow uniform in x between the walls y = 0 (u = 0) and y = 1 (u = 1 for Couette, 0 with a force):
    -d/dy(mu du/dy) = force, phase 1 below y_int. Returns the max error against the exact piecewise solution."""
    h = 1.0 / n
    y = (np.arange(n) + 0.5) * h
    f = np.clip((y_int - np.arange(n) * h) / h, 0.0, 1.0)             # the cells' volume fractions of phase 1
    mu = np.zeros(n + 1)                                              # at the nodes y = j h
    for j in range(1, n):
        if fraction == "cells":
            th = 0.5 * (f[j - 1] + f[j])
        else:                                                         # the true share of the segment [y_{j-1}, y_j]
            th = float(np.clip((y_int - y[j - 1]) / h, 0.0, 1.0))
        mu[j] = th * mu1 + (1 - th) * mu2 if mean == "arithmetic" else 1.0 / (th / mu1 + (1 - th) / mu2)
    mu[0], mu[n] = mu1, mu2
    top = 0.0 if force else 1.0
    A = np.zeros((n, n))
    b = np.full(n, force * h)
    for j in range(n):
        lo = mu[j] / h * (2.0 if j == 0 else 1.0)
        hi = mu[j + 1] / h * (2.0 if j == n - 1 else 1.0)
        A[j, j] = lo + hi
        if j > 0:
            A[j, j - 1] = -lo
        if j < n - 1:
            A[j, j + 1] = -hi
        else:
            b[j] += hi * top
    u = np.linalg.solve(A, b)
    # exact: mu u' = tau0 - force y, u(0) = 0, continuous at y_int, u(1) = top
    def exact(tau0, yy):
        low = (tau0 * yy - 0.5 * force * yy**2) / mu1
        ui = (tau0 * y_int - 0.5 * force * y_int**2) / mu1
        return np.where(yy <= y_int, low, ui + (tau0 * (yy - y_int) - 0.5 * force * (yy**2 - y_int**2)) / mu2)
    e0, e1 = exact(0.0, np.array([1.0]))[0], exact(1.0, np.array([1.0]))[0]
    tau0 = (top - e0) / (e1 - e0)
    ue = exact(tau0, y)
    return float(np.abs(u - ue).max() / np.abs(ue).max())


def orders(vals):
    return [float(np.log2(vals[i] / vals[i + 1])) if vals[i + 1] > 1e-13 else float("nan") for i in range(len(vals) - 1)]


if __name__ == "__main__":
    worst = {}
    for n, periodic, seed in ((6, True, 0), (8, True, 1), (6, False, 2), (8, False, 3)):
        for k, v in two_dim(n, periodic, seed).items():
            worst[k] = max(worst.get(k, -np.inf), v)
    for k, v in worst.items():
        print("%-56s %.2e" % (k, v))
        if "残る" in k:
            assert v > 1e-3
        elif "固有値" in k or "V5" in k:
            assert v > -1e-12 if "固有値" in k else v < 1e-12
        elif "零空間" in k:
            assert v == 0.0
        else:
            assert abs(v) < 1e-10, k
    ns = (16, 32, 64, 128, 256)
    print("\n(L1) 一様な粘度の Poiseuille（壁は反射）：最大の誤差（相対）と次数")
    e = [layered(n, 2.0, 1.0, 1.0, 1.0, "arithmetic", "cells") for n in ns]
    print("   誤差 " + " ".join("%.2e" % x for x in e) + "   次数 " + " ".join("%.2f" % o for o in orders(e)))
    assert abs(orders(e)[-1] - 2.0) < 0.05
    pos = (0.3183, 0.3433, 0.2971, 0.3527, 0.3711)
    print("\n(L2) 二層（粘度比 55）。界面の位置 %s の最大。最大の誤差（相対）、N = %s" % (pos, ns))
    print("   （最初の版は y = 0.3711 だけで測った。この位置は、N が 8 の倍数のとき面 y = 0.375 から一定の距離 0.0039 にあり、")
    print("     「調和 + セルの体積率の平均」の誤差 = 応力 × (面からの距離 / 2) × (1/μ2 − 1/μ1) が h に依らず 3.0e-3 で一定に見えた。位置を増やした）")
    table = {}
    for name, force in (("Couette", 0.0), ("Poiseuille", 1.0)):
        for mean in ("arithmetic", "harmonic"):
            for fraction in ("cells", "segment"):
                e = [max(layered(n, yi, 1.0, 1.0 / 55.0, force, mean, fraction) for yi in pos) for n in ns]
                table[(name, mean, fraction)] = e
                label = "%s、%s、%s" % (name, {"arithmetic": "算術", "harmonic": "調和"}[mean],
                                      {"cells": "セルの体積率の平均", "segment": "速度の点の間の実際の割合"}[fraction])
                print("   %-46s %s   次数 %s" % (label, " ".join("%.1e" % x for x in e), " ".join("%.2f" % o for o in orders(e))))
    assert max(table[("Couette", "harmonic", "segment")]) < 1e-10
    assert abs(orders(table[("Poiseuille", "harmonic", "segment")])[-1] - 2.0) < 0.2
    for key in (("Couette", "arithmetic", "cells"), ("Couette", "arithmetic", "segment"), ("Couette", "harmonic", "cells")):
        o = np.log2(table[key][0] / table[key][-1]) / (len(ns) - 1)
        assert 0.6 < o < 1.4, (key, o)                               # first order over the whole range
    print("\n(L2') 界面が格子の面の上（y = 0.375、N は 8 の倍数）：調和 + セルの体積率の平均（= 実際の割合）")
    e = [layered(n, 0.375, 1.0, 1.0 / 55.0, 0.0, "harmonic", "cells") for n in ns]
    print("   Couette " + " ".join("%.1e" % x for x in e))
    assert max(e) < 1e-10
    print("ok")
