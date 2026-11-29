"""design/240 の 10 節の確認：連成の外側の反復（粘性の求解 → 近似射影 → 圧力勾配の作り直し）の反復の写像と、前処理 PC-1。

反復は圧力の不動点の反復 p_{k+1} = T p_k（線形の部分）で、
    T = L⁻¹ M,   M = -D I (A - 1) C α G,   A = (ρ - τ L_μ)⁻¹ ρ,   L = D α G（射影の Poisson の作用素）
（I：セル → 面の平均、C：面 → セルの平均、D：面の発散、G：面の勾配。壁の面では G = 0、I = 0）。
前処理は、射影の出した圧力の増分 φ = p_new - p_k に F を掛けて足す：p_{k+1} = p_k + F φ。
    cc    F = 1 - τμ L                         （連続の式の形：圧力に -μ div u を足す「回転形」）
    PC-1  F = (1 - τμ (L - L_w))⁻¹ (1 - τμ L)   （L_w = D I C α G：近似射影の幅の広い Laplacian）
小さい格子（N = 16・32）の密行列で、T のスペクトル半径を出す。ソルバーは動かさない。

A. 一様な密度・壁のある箱：素朴 / cc / PC-1。実測（ノート133：素朴の収縮率 κ = 1.6 で 0.68、κ = 64 で 0.94）と比べる。
B. 二層（面に揃った界面、密度比 1000、粘度比 55・1）：素朴 / PC-1。
C. （引数に、ノート133 の docs/figures/r0t_v0_3.json を渡した場合）事象の計算の時刻の列から、スカラーの後退 Euler の
   振幅の誤差の変化を出す（V0-3 の差のうち、Δt の列の変化で説明できる分）。

実行：python design/checks/240_coupled_iteration.py [r0t_v0_3.json]     （numpy。約 2 分）
"""

import json
import sys

import numpy as np


def ops1d(n):
    h = 1.0 / n
    interp = np.zeros((n + 1, n)); grad = np.zeros((n + 1, n))
    for k in range(1, n):
        interp[k, k] = interp[k, k - 1] = 0.5
        grad[k, k], grad[k, k - 1] = 1.0 / h, -1.0 / h
    gd = grad.copy(); gd[0, 0] = 2.0 / h; gd[n, n - 1] = -2.0 / h     # Dirichlet wall faces (viscous operator)
    f2c = np.zeros((n, n + 1)); div = np.zeros((n, n + 1))
    for k in range(n):
        f2c[k, k] = f2c[k, k + 1] = 0.5
        div[k, k + 1], div[k, k] = 1.0 / h, -1.0 / h
    return interp, grad, gd, f2c, div


def maps(n, kappa_l, ratio_rho=1.0, ratio_mu=1.0, nu_l=0.18):
    """Two layers (heavy below y = 1/2, light above; the interface on a face). kappa_l = nu_l tau / h^2 of the light
    phase. Returns the iteration maps {name: T} on the mean-free pressures."""
    h = 1.0 / n
    interp, grad, gd, f2c, div = ops1d(n)
    eye, E = np.eye(n), np.eye(n * n)
    kx = lambda a: np.kron(a, eye)  # noqa: E731
    ky = lambda a: np.kron(eye, a)  # noqa: E731
    y = (np.arange(n) + 0.5) * h
    rho_l = 1.0 / ratio_rho
    mu_l = nu_l * rho_l
    rho1 = np.where(y < 0.5, 1.0, rho_l)
    mu1 = np.where(y < 0.5, mu_l * ratio_mu, mu_l)
    rho, mu = np.tile(rho1, n), np.tile(mu1, n)                       # cell (i, j) -> i n + j
    tau = kappa_l * h * h / nu_l

    def yface(c):                                                     # arithmetic mean on the y faces
        f = np.empty(n + 1)
        f[1:-1], f[0], f[-1] = 0.5 * (c[:-1] + c[1:]), c[0], c[-1]
        return f
    rho_fx, mu_fx = np.tile(rho1, n + 1), np.tile(mu1, n + 1)
    rho_fy, mu_fy = np.tile(yface(rho1), n), np.tile(yface(mu1), n)
    Gx, Gy, Gdx, Gdy, Cx, Cy = kx(grad), ky(grad), kx(gd), ky(gd), kx(f2c), ky(f2c)
    Ix, Iy, Dx, Dy = kx(interp), ky(interp), kx(div), ky(div)
    Lmu = Dx @ (mu_fx[:, None] * Gdx) + Dy @ (mu_fy[:, None] * Gdy)
    A = np.linalg.solve(np.diag(rho) - tau * Lmu, np.diag(rho))
    aGx, aGy = Gx / rho_fx[:, None], Gy / rho_fy[:, None]
    L = Dx @ aGx + Dy @ aGy
    Lw = Dx @ Ix @ Cx @ aGx + Dy @ Iy @ Cy @ aGy
    M = -(Dx @ Ix @ (A - E) @ Cx @ aGx + Dy @ Iy @ (A - E) @ Cy @ aGy)
    Q = E - 1.0 / (n * n)
    T = Q @ np.linalg.pinv(L) @ M @ Q
    S = tau * mu[:, None]
    out = {"plain": T}
    for name, F in (("cc", E - S * L), ("pc1", np.linalg.solve(E - S * (L - Lw), E - S * L))):
        out[name] = Q @ (E + F @ (T - E)) @ Q
    return out


def eig(T):
    return np.sort(np.abs(np.linalg.eigvals(T)))[::-1]


def uniform_table():
    print("A. 一様な密度、壁のある箱：反復の写像のスペクトル半径（素朴 / cc / PC-1）。括弧は 0.5 を超える固有値の数（素朴 / PC-1）")
    for n in (16, 32):
        row = []
        for k in (1.6, 10.0, 20.0, 64.0, 256.0):
            o = {a: eig(b) for a, b in maps(n, k).items()}
            row.append("κ=%-4g %.3f / %.1f / %.3f (%d / %d)" % (k, o["plain"][0], o["cc"][0], o["pc1"][0], (o["plain"] > 0.5).sum(), (o["pc1"] > 0.5).sum()))
            if n == 32 and k in (1.6, 64.0):
                measured = {1.6: 0.68, 64.0: 0.94}[k]                 # note 133, the median contraction of the plain iteration
                assert abs(o["plain"][0] - measured) < 0.05
            assert o["pc1"][0] < 0.7 and (k < 2 or o["cc"][0] > 1.0)
        print("  N = %-3d " % n + "   ".join(row))


def layered_table():
    print("B. 二層（界面は面の上）、κ は軽い相：素朴 / PC-1（0.5 を超える固有値の数）")
    for ratio in ((1000.0, 55.0), (1000.0, 1.0)):
        for n in (16, 32):
            row = []
            for k in (1.6, 2.9, 5.8, 20.0, 64.0):
                o = {a: eig(b) for a, b in maps(n, k, *ratio).items()}
                row.append("κ=%-4g %.3f / %.3f (%d)" % (k, o["plain"][0], o["pc1"][0], (o["pc1"] > 0.5).sum()))
                assert o["pc1"][0] < 0.8
            print("  密度比 %g・粘度比 %-3g N = %-3d " % (ratio + (n,)) + "   ".join(row))


def event_sequences(path):
    print("C. V0-3 の時刻の列（ノート133）から：スカラーの後退 Euler の振幅の誤差 |Π 1/(1 + λΔt_i) − exp(−λT)|、λ = 8π²ν")
    runs = {(r["mode"], r["nu"], r["gap"]): r for r in json.load(open(path))}
    nu = 0.05
    base = None
    for gap in (None, 1e-3, 1e-7):
        e = np.array(runs["plain", nu, gap]["errors"])
        dt = np.diff(np.r_[0.0, e[:, 0]])
        amp = abs(np.prod(1.0 / (1.0 + 8 * np.pi ** 2 * nu * dt)) - np.exp(-8 * np.pi ** 2 * nu * e[-1, 0]))
        if base is None:
            base = (amp, e[-1, 1], (dt ** 2).sum())
        print("  間隔 %-6s 最後の Δt %.3e  ΣΔt² %+.2f%%  スカラーの誤差 %.4e（%+.2e）  実測の誤差（連成、終わり）%.4e（%+.2e）" % (
            gap, dt[-2], 100 * ((dt ** 2).sum() / base[2] - 1), amp, amp - base[0], e[-1, 1], e[-1, 1] - base[1]))


def gmres_iterations(A, b, tol):
    """Full GMRES (no restart) on A x = b from x = 0: the number of iterations to |r| <= tol |b| (dense Arnoldi)."""
    n = len(b)
    beta = np.linalg.norm(b)
    Qm = np.zeros((n, 201)); H = np.zeros((202, 201))
    Qm[:, 0] = b / beta
    for k in range(200):
        w = A @ Qm[:, k]
        for j in range(k + 1):
            H[j, k] = Qm[:, j] @ w
            w = w - H[j, k] * Qm[:, j]
        H[k + 1, k] = np.linalg.norm(w)
        e1 = np.zeros(k + 2); e1[0] = beta
        y, res = np.linalg.lstsq(H[:k + 2, :k + 1], e1, rcond=None)[:2]
        r = np.linalg.norm(H[:k + 2, :k + 1] @ y - e1)
        if r <= tol * beta or H[k + 1, k] < 1e-14:
            return k + 1
        Qm[:, k + 1] = w / H[k + 1, k]
    return 200


def stationary_iterations(T, b, tol):
    x = np.zeros_like(b); r0 = np.linalg.norm(b)
    for k in range(1, 3001):
        x = T @ x + b
        if np.linalg.norm(b - (x - T @ x)) <= tol * r0:
            return k
    return 3000


def krylov_table():
    """The outer iteration is the stationary iteration for (1 - T) p = c. The same operator in GMRES: how many
    iterations a Krylov method needs with the plain map (the projection as the preconditioner) and with PC-1."""
    print("D. 反復の回数（残差を 1e-7 倍にするまで。右辺は乱数、平均 0）：素朴な定常反復 / 素朴 + GMRES / PC-1 の定常反復 / PC-1 + GMRES")
    rng = np.random.default_rng(0)
    for name, ratio, kappas in (("一様", (1.0, 1.0), (1.6, 20.0, 64.0, 256.0)), ("二層・密度比 1000・粘度比 55", (1000.0, 55.0), (2.9, 20.0, 64.0))):
        for n in (16, 32):
            row = []
            for k in kappas:
                o = maps(n, k, *ratio)
                E = np.eye(n * n)
                Qp = E - 1.0 / (n * n)
                b = Qp @ rng.standard_normal(n * n)
                c = [stationary_iterations(o["plain"], b, 1e-7), gmres_iterations(E - o["plain"], b, 1e-7),
                     stationary_iterations(o["pc1"], b, 1e-7), gmres_iterations(E - o["pc1"], b, 1e-7)]
                row.append("κ=%-4g %d / %d / %d / %d" % ((k,) + tuple(c)))
                if name == "一様" and n == 32 and k == 64.0:
                    assert c[3] <= 20 and c[1] > 20
            print("  %s N = %-3d " % (name, n) + "   ".join(row))


if __name__ == "__main__":
    uniform_table()
    layered_table()
    krylov_table()
    if len(sys.argv) > 1:
        event_sequences(sys.argv[1])
    print("ok")
