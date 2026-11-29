"""design/240 の 5.3 節・V0-2 の読み（D-1）の確認：近似射影つきの連成の後退 Euler の「定常の不動点」が、Δt にどう依るか。

連成して解いた 1 ステップ（ライブラリの `_coupled_step` の収束した形）の定常の不動点は、移流を除くと、線形の問題
    ν L U + C G = 0,    G = -∇_f p（壁の面では 0）,    div_f[ I(U - τ C G) + τ G ] = 0（壁の面の速度は 0）
である（I：セル → 面の平均、C：面 → セルの平均、τ = Δt）。Δt は拘束の式にだけ入る。これを、蓋が動く箱（監修 #233 の
滑らかな蓋 16 x²(1-x)²、4 辺が壁）と、周期の箱（滑らかな外力）で、疎行列の直接法で解く。時間発展はしない。
ライブラリは動かさない（離散の形は basilisk_cupy の fd2・Dirichlet・centered_gradient を読んで合わせた）。

実行：python design/checks/240_steady_projection.py          （numpy・scipy。約 1 分。表 A〜F）
      python design/checks/240_steady_projection.py walls    （表 G・H：壁のセルの圧力勾配の作り方。約 2 分）
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def ops1d(n, closure="library"):
    h = 1.0 / n
    e = np.ones(n)
    lap = sp.diags([e[:-1], -2 * e, e[:-1]], [-1, 0, 1], (n, n), format="lil")
    lap[0, 0] = lap[n - 1, n - 1] = -3.0                  # Dirichlet: ghost = 2 v - inner
    lap = lap.tocsr() / h ** 2
    interp = sp.lil_matrix((n + 1, n)); grad = sp.lil_matrix((n + 1, n))
    for k in range(1, n):                                  # wall faces: normal velocity 0, net acceleration 0
        interp[k, k] = interp[k, k - 1] = 0.5
        grad[k, k], grad[k, k - 1] = 1.0 / h, -1.0 / h
    f2c = sp.lil_matrix((n, n + 1)); div = sp.lil_matrix((n, n + 1))
    for k in range(n):
        f2c[k, k] = f2c[k, k + 1] = 0.5
        div[k, k + 1], div[k, k] = 1.0 / h, -1.0 / h
    if closure == "extrapolated":     # wall cells: the face acceleration extrapolated linearly from the two inner faces
        f2c[0, :] = 0.0; f2c[0, 1], f2c[0, 2] = 1.5, -0.5              # (instead of the average with the wall face's zero)
        f2c[n - 1, :] = 0.0; f2c[n - 1, n - 1], f2c[n - 1, n - 2] = 1.5, -0.5
    return lap, interp.tocsr(), grad.tocsr(), f2c.tocsr(), div.tocsr()


def steady(n, nu, tau, force=None, exact_projection=False, lid=True, closure="library"):
    """Steady fixed point. Returns (u, v, p) as (n, n) arrays (axis 0 = x)."""
    h = 1.0 / n
    lap, interp, grad, f2c, div = ops1d(n, closure)
    eye = sp.identity(n, format="csr")
    kx = lambda a: sp.kron(a, eye, format="csr")  # noqa: E731   operator along x
    ky = lambda a: sp.kron(eye, a, format="csr")  # noqa: E731   operator along y
    L = kx(lap) + ky(lap)
    Gx, Gy, Cx, Cy, Ix, Iy, Dx, Dy = kx(grad), ky(grad), kx(f2c), ky(f2c), kx(interp), ky(interp), kx(div), ky(div)
    x = (np.arange(n) + 0.5) * h
    X, Y = np.meshgrid(x, x, indexing="ij")
    bu, bv = np.zeros((n, n)), np.zeros((n, n))
    if lid:
        bu[:, -1] = 2.0 * nu * 16.0 * x ** 2 * (1.0 - x) ** 2 / h ** 2     # the lid (top), Dirichlet ghost
    if force is not None:
        fx, fy = force(X, Y)
        bu, bv = bu + fx, bv + fy
    Z = sp.csr_matrix((n * n, n * n))
    if exact_projection:        # reference: the constraint without the tau term (div I(U) = 0)
        cu, cv, cp = Dx @ Ix, Dy @ Iy, Z
    else:
        cu, cv = Dx @ Ix, Dy @ Iy
        cp = tau * (Dx @ (Ix @ Cx @ Gx - Gx) + Dy @ (Iy @ Cy @ Gy - Gy))
    A = sp.bmat([[nu * L, Z, -Cx @ Gx], [Z, nu * L, -Cy @ Gy], [cu, cv, cp]], format="lil")
    rhs = np.concatenate([-bu.ravel(), -bv.ravel(), np.zeros(n * n)])
    row = 2 * n * n                       # the gauge: replace one (redundant) constraint row by p[0] = 0
    A[row, :] = 0.0
    A[row, 2 * n * n] = 1.0
    sol = spla.spsolve(A.tocsc(), rhs)
    m = n * n
    return sol[:m].reshape(n, n), sol[m:2 * m].reshape(n, n), sol[2 * m:].reshape(n, n)


MEASURED = {  # 監修 #233（現行の方式、N = 32、滑らかな蓋、移流あり）：同じ方式の CFL 1/64 との差の平均
    0.1: (2.4e-4, 1.4e-4, 8.2e-5, 4.5e-5), 4.0: (1.68e-3, 1.05e-3, 6.20e-4, 3.28e-4)}
CFLS = (0.5, 0.25, 0.125, 0.0625)


def cavity_table():
    print("A. 蓋が動く箱（Stokes の模型、滑らかな蓋）。u の、同じ格子の CFL 1/64 の解との差。Δt = CFL h。CFL 0.5 / 0.25 / 0.125 / 0.0625")
    sol = {}
    for nu in (4.0, 0.1):
        for n in (32, 64):
            for cfl in CFLS + (1.0 / 64,):
                sol[nu, n, cfl] = steady(n, nu, cfl / n)[0]
            d = [np.abs(sol[nu, n, c] - sol[nu, n, 1.0 / 64]) for c in CFLS]
            print("  ν = %-4g N = %-3d 平均 " % (nu, n) + " / ".join("%.2e" % x.mean() for x in d) + "   最大 "
                  + " / ".join("%.2e" % x.max() for x in d) + "   壁から 4 セル以上の最大 " + " / ".join("%.2e" % x[4:-4, 4:-4].max() for x in d))
            if n == 32:
                print("       実測（監修 #233、現行、移流あり） 平均 " + " / ".join("%.2e" % x for x in MEASURED[nu]))
                for x, y, c in zip(d, MEASURED[nu], CFLS):
                    if nu == 0.1 or c <= 0.125:      # ν = 4 の CFL 0.5・0.25 の実測は、定常に届いていない（本文）
                        assert 0.7 < x.mean() / y < 1.35, (nu, c, x.mean(), y)
    print("B. 判別の読み（測れる量で）。d(a, b) = 同じ格子の CFL a と CFL b の解の差の平均")
    for nu in (4.0, 0.1):
        m = lambda n, a, b: np.abs(sol[nu, n, a] - sol[nu, n, b]).mean()  # noqa: E731
        x = lambda n, a, b: np.abs(sol[nu, n, a] - sol[nu, n, b]).max()  # noqa: E731
        i1 = [m(n, 0.5, 1 / 64) / m(n, 0.25, 1 / 64) for n in (32, 64)] + [m(n, 0.25, 1 / 64) / m(n, 0.125, 1 / 64) for n in (32, 64)]
        ii = (m(32, 0.25, 0.125) / m(64, 0.5, 0.25), x(32, 0.25, 0.125) / x(64, 0.5, 0.25))
        iii = [m(32, c, 1 / 64) / m(64, c, 1 / 64) for c in (0.5, 0.25, 0.125)]
        iiix = [x(32, c, 1 / 64) / x(64, c, 1 / 64) for c in (0.5, 0.25, 0.125)]
        print("  ν = %-4g (i) 格子を固定、Δt を半分：比 %s（Δt に比例なら 2.07・2.14）" % (nu, " ".join("%.2f" % r for r in i1)))
        print("           (ii) Δt を固定（1/128 と 1/256 の差）、N = 32 → 64：平均の比 %.2f、最大の比 %.2f（Δt h² なら 4、h に依らなければ 1）" % ii)
        print("           (iii) CFL を固定、N = 32 → 64：平均の比 %s、最大の比 %s（Δt h² なら 8、Δt だけなら 2）" % (
            " ".join("%.2f" % r for r in iii), " ".join("%.2f" % r for r in iiix)))
        assert all(1.5 < r < 1.85 for r in i1) and 2.2 < ii[0] < 3.1 and all(3.5 < r < 5.2 for r in iii)
    return sol


def exponent_table():
    print("C. 指数（Δt → 0 の極限 div I(U) = 0 の解との差。s = νΔt、κ = s/h² が 0.3〜300、N = 16〜128）")
    rows = []
    for n in (16, 32, 64, 128):
        ref = steady(n, 1.0, 0.0, exact_projection=True)[0]
        for s in 10.0 ** np.arange(-5, 0.01, 0.5):
            if 0.3 <= s * n * n <= 300:
                d = np.abs(steady(n, 1.0, s)[0] - ref)
                rows.append((np.log(s), np.log(1.0 / n), np.log(d.mean()), np.log(d.max())))
    R = np.array(rows)
    A = np.c_[np.ones(len(R)), R[:, 0], R[:, 1]]
    for j, name in ((2, "平均"), (3, "最大")):
        c = np.linalg.lstsq(A, R[:, j], rcond=None)[0]
        print("  %s：差 ∝ (νΔt)^%.2f h^%.2f（%d 点）" % (name, c[1], c[2], len(R)))
        if j == 2:
            assert 0.45 < c[1] < 0.7 and 1.3 < c[2] < 1.7


def body_force_table():
    print("D. 壁のある箱、蓋なし、滑らかな体積力（回転のある力）。Δt → 0 の極限との差の平均。s = νΔt = 1e-3")
    force = lambda X, Y: (np.sin(np.pi * X) ** 2 * np.sin(2 * np.pi * Y), -np.sin(2 * np.pi * X) * np.sin(np.pi * Y) ** 2)  # noqa: E731
    prev = None
    for n in (16, 32, 64, 128):
        ref = steady(n, 1.0, 0.0, force=force, exact_projection=True, lid=False)[0]
        d = [np.abs(steady(n, 1.0, s, force=force, lid=False)[0] - ref).mean() for s in (1e-3, 5e-4)]
        print("  N = %-4d 差 %.2e（|u| の最大 %.2e）  s を半分にした比 %.2f" % (n, d[0], np.abs(ref).max(), d[0] / d[1])
              + ("" if prev is None else "  N を倍にした比 %.2f" % (prev / d[0])))
        prev = d[0]


def periodic_formula():
    """Periodic box, one Fourier mode of a face acceleration a: U_d = c_d (a_d - i s_d p) / (nu S2),
    p from sum_d i s_d w_d (a_d - i s_d p) = 0, w_d = c_d^2 / (nu S2) + tau (1 - c_d^2); s_d = (2/h) sin(theta_d/2),
    c_d = cos(theta_d/2) (symbols of the face difference and of the two averages)."""
    print("E. 周期の箱、滑らかな力（1 つの Fourier モード (1, 2)）：|U(τ) − U(0)| / |U(0)| と、式 ντ k²·(h²/4)·（形の係数）")
    def sol(n, s, kx=1, ky=2, a=(1.0, 0.3)):
        h = 1.0 / n
        th = 2 * np.pi * np.array([kx, ky]) * h
        sd, cd = 2 * np.sin(th / 2) / h, np.cos(th / 2)
        S2 = (sd ** 2).sum()
        w = cd ** 2 / S2 + s * (1 - cd ** 2)            # nu = 1, s = nu tau
        a = np.array(a, dtype=complex)
        p = -1j * (sd * w * a).sum() / (sd ** 2 * w).sum()
        return cd * (a - 1j * sd * p) / S2
    prev = None
    for n in (16, 32, 64, 128):
        u0 = sol(n, 0.0)
        d = [np.abs(sol(n, s) - u0).max() / np.abs(u0).max() for s in (1e-3, 5e-4)]
        print("  N = %-4d 相対の差 %.3e  s を半分にした比 %.2f" % (n, d[0], d[0] / d[1]) + ("" if prev is None else "  N を倍にした比 %.2f" % (prev / d[0])))
        if prev is not None and n >= 64:
            assert 3.8 < prev / d[0] < 4.2 and 1.95 < d[0] / d[1] < 2.05
        prev = d[0]


def periodic_mode(n, s, kx=1, ky=2, a=(1.0, 0.3)):
    """The steady periodic Stokes response to one Fourier mode of a face acceleration (see periodic_formula). s = nu tau."""
    h = 1.0 / n
    th = 2 * np.pi * np.array([kx, ky]) * h
    sd, cd = 2 * np.sin(th / 2) / h, np.cos(th / 2)
    S2 = (sd ** 2).sum()
    w = cd ** 2 / S2 + s * (1 - cd ** 2)
    a = np.array(a, dtype=complex)
    p = -1j * (sd * w * a).sum() / (sd ** 2 * w).sum()
    return cd * (a - 1j * sd * p) / S2


def periodic_v02_table(nu=0.1):
    print("F. 周期の V0-2（V0-2p）の予測：力のモード (1, 2)・振幅 (1, 0.3)、ν = %g、Δt = CFL h。CFL 1/64 の解との相対の差" % nu)
    out = {}
    for n in (32, 64):
        ref = periodic_mode(n, nu * (1.0 / 64) / n)
        out[n] = [np.abs(periodic_mode(n, nu * c / n) - ref).max() / np.abs(ref).max() for c in (0.5, 0.25, 0.125)]
        print("  N = %-3d CFL 0.5 / 0.25 / 0.125： " % n + " / ".join("%.3e" % x for x in out[n])
              + "   比（Δt を半分）%.2f %.2f" % (out[n][0] / out[n][1], out[n][1] / out[n][2]))
    same_dt = (abs(periodic_mode(32, nu * 0.25 / 32) - periodic_mode(32, nu * 0.125 / 32)).max()
               / abs(periodic_mode(64, nu * 0.5 / 64) - periodic_mode(64, nu * 0.25 / 64)).max())
    print("  (ii) Δt を固定（1/128 と 1/256 の差）、N = 32 → 64：比 %.2f   (iii) CFL を固定：比 %s" % (
        same_dt, " ".join("%.2f" % (a / b) for a, b in zip(out[32], out[64]))))
    assert 3.8 < same_dt < 4.5 and all(7.5 < a / b < 9.0 for a, b in zip(out[32], out[64]))


def manufactured_table():
    """A steady Stokes solution in the box with walls (u = 0 on the walls, d p / d n != 0 there): the error of the
    steady fixed point against the exact cell-centre values, for the library's wall closure of the cell pressure
    gradient (average with the wall face's zero) and for the linear extrapolation from the two inner faces."""
    print("G. 壁のある箱の製造解（Stokes、ν = 1）：定常の不動点の誤差（u の平均 / 最大）と、壁のセルの圧力勾配の作り方")
    pi = np.pi
    def exact(X, Y):
        u = np.sin(pi * X) ** 2 * np.sin(2 * pi * Y)            # psi = sin^2(pi x) sin^2(pi y) / pi
        v = -np.sin(2 * pi * X) * np.sin(pi * Y) ** 2
        return u, v
    def force(X, Y):                                              # f = -lap u + grad p, p = cos(pi x) cos(pi y) + x y
        lu = 2 * pi ** 2 * np.cos(2 * pi * X) * np.sin(2 * pi * Y) - 4 * pi ** 2 * np.sin(pi * X) ** 2 * np.sin(2 * pi * Y)
        lv = 4 * pi ** 2 * np.sin(2 * pi * X) * np.sin(pi * Y) ** 2 - 2 * pi ** 2 * np.sin(2 * pi * X) * np.cos(2 * pi * Y)
        px = -pi * np.sin(pi * X) * np.cos(pi * Y) + Y
        py = -pi * np.cos(pi * X) * np.sin(pi * Y) + X
        return -lu + px, -lv + py
    res = {}
    for closure in ("library", "extrapolated"):
        for label, cfl in (("Δt → 0", None), ("νΔt = 0.5 h", 0.5)):
            row = []
            for n in (16, 32, 64, 128):
                x = (np.arange(n) + 0.5) / n
                X, Y = np.meshgrid(x, x, indexing="ij")
                ue = exact(X, Y)[0]
                u = steady(n, 1.0, 0.0 if cfl is None else cfl / n, force=force, lid=False, closure=closure,
                           exact_projection=cfl is None)[0]
                d = np.abs(u - ue)
                row.append((d.mean(), d.max()))
            res[closure, label] = row
            print("  %-12s %-12s N = 16 / 32 / 64 / 128： " % (closure, label) + "  ".join("%.1e / %.1e" % r for r in row)
                  + "   64 → 128 の比 %.2f / %.2f" % (row[2][0] / row[3][0], row[2][1] / row[3][1]))
    return res


def closure_exponents():
    print("H. 壁のセルの圧力勾配を外挿で作った場合の、Δt への依存（蓋が動く箱。C と同じ読み）")
    rows = []
    for n in (16, 32, 64, 128):
        ref = steady(n, 1.0, 0.0, exact_projection=True, closure="extrapolated")[0]
        for s_ in 10.0 ** np.arange(-5, 0.01, 0.5):
            if 0.3 <= s_ * n * n <= 300:
                d = np.abs(steady(n, 1.0, s_, closure="extrapolated")[0] - ref)
                rows.append((np.log(s_), np.log(1.0 / n), np.log(d.mean()), np.log(d.max())))
    R = np.array(rows)
    A = np.c_[np.ones(len(R)), R[:, 0], R[:, 1]]
    for j, name in ((2, "平均"), (3, "最大")):
        c = np.linalg.lstsq(A, R[:, j], rcond=None)[0]
        print("  %s：差 ∝ (νΔt)^%.2f h^%.2f" % (name, c[1], c[2]))


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "walls":     # 第 4 版：壁の閉じ方（G・H）。約 2 分
        manufactured_table()
        closure_exponents()
        sys.exit(0)
    cavity_table()
    exponent_table()
    body_force_table()
    periodic_formula()
    periodic_v02_table()
    print("ok")
