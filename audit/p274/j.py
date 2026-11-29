"""#252 / PR #274 の J1・J2 の独立の再現。A が保存していない配置の粘性の求解の入力を取り、粘性の方程式の行列 M を、
自分で書いた残差の式（res = b - u + dt/rho div(mu (grad u + grad u^T)) の viscosity.h の形。ゴーストだけライブラリの境界条件）
から組み、最小値の多重格子の解の独立の残差 <= 2 tol（tol 1e-8, 1e-9, 1e-10）を確かめる。直接解との差 d も出す。
  PYTHONPATH=. python audit/p274/j.py"""
import multiprocessing as mp
import os
import warnings

import numpy as np

TOLS = (1e-8, 1e-9, 1e-10)


def capture(name, steps, kw):
    import cases.r0_252 as R
    from basilisk_cupy import FaceField
    from basilisk_cupy.time import basilisk_centered as bcm

    saved, n = [], {"k": 0}
    orig = bcm.viscosity

    def grab(u, mu, rho, dt, **k):
        n["k"] += 1
        if n["k"] in steps:
            saved.append((n["k"], u.copy(), FaceField(u.grid, [np.array(c) for c in mu.components], "mu"),
                          np.array(rho), float(dt)))
        return orig(u, mu, rho, dt, **k)

    bcm.viscosity = grab
    try:
        if name == "drop":
            R.static_drop("min", steps=max(steps))
        else:
            R.layers(**kw)
    finally:
        bcm.viscosity = orig
    return saved


def my_residual(v, b, mu, rho, dt, h):
    """自分の式。v は VectorField（fill_ghosts 済み）。"""
    g = v[0].grid.ghosts
    U = [np.asarray(c.data) for c in v]
    n0, n1 = b[0].shape

    def at(a, i=0, j=0):
        return a[g + i:g + i + n0, g + j:g + j + n1]

    u, w = U
    m0, m1 = np.asarray(mu[0]), np.asarray(mu[1])            # x 面 (n0+1, n1)、y 面 (n0, n1+1)
    xl, xr = m0[:-1, :], m0[1:, :]
    yl, yr = m1[:, :-1], m1[:, 1:]
    ax = (2 * xr * (at(u, 1) - at(u)) - 2 * xl * (at(u) - at(u, -1))
          + yr * (at(u, 0, 1) - at(u) + (at(w, 1, 0) + at(w, 1, 1)) / 4 - (at(w, -1, 0) + at(w, -1, 1)) / 4)
          - yl * (at(u) - at(u, 0, -1) + (at(w, 1, -1) + at(w, 1, 0)) / 4 - (at(w, -1, -1) + at(w, -1, 0)) / 4))
    ay = (2 * yr * (at(w, 0, 1) - at(w)) - 2 * yl * (at(w) - at(w, 0, -1))
          + xr * (at(w, 1) - at(w) + (at(u, 0, 1) + at(u, 1, 1)) / 4 - (at(u, 0, -1) + at(u, 1, -1)) / 4)
          - xl * (at(w) - at(w, -1) + (at(u, -1, 1) + at(u, 0, 1)) / 4 - (at(u, -1, -1) + at(u, 0, -1)) / 4))
    return [b[0] - at(u) + dt / rho * ax / h ** 2, b[1] - at(w) + dt / rho * ay / h ** 2]


def job(a):
    os.environ["OMP_NUM_THREADS"] = "1"
    warnings.filterwarnings("ignore")
    from basilisk_cupy.linear.viscosity import viscosity

    name, steps, kw = a
    out = []
    for call, u0, mu, rho, dt in capture(name, steps, kw):
        b = [np.array(c.interior) for c in u0]
        sh = b[0].shape
        m = sh[0] * sh[1]
        h = u0[0].grid.h[0]
        w = u0.copy()

        def F(x):
            for i, c in enumerate(w):
                c.interior = x[i * m:(i + 1) * m].reshape(sh)
            w.fill_ghosts()
            return np.concatenate([r.ravel() for r in my_residual(w, b, mu, rho, dt, h)])

        f0 = F(np.zeros(2 * m))
        M = np.empty((2 * m, 2 * m))
        e = np.zeros(2 * m)
        for k in range(2 * m):
            e[k] = 1.0
            M[:, k] = f0 - F(e)
            e[k] = 0.0
        xd = np.linalg.solve(M, f0)
        res = []
        for mode in ("min", "mean"):
            for tol in TOLS:
                v = u0.copy()
                st = viscosity(v, mu, rho, dt, tolerance=tol, rho_coarsening=mode)
                x = np.concatenate([np.array(c.interior).ravel() for c in v])
                r = np.abs(f0 - M @ x).max()
                res.append((mode, tol, st.i, float(r), float(np.abs(x - xd).max())))
        mins = [r for r in res if r[0] == "min"]
        out.append("%-24s call %3d | min: r/tol %s cycles %s d_max %.1e | J1/J2 %s | mean: r/tol %s" % (
            name if name == "drop" else "(%g,%g) %s N%d" % (kw["ratio"] + (kw["position"], kw["n"])), call,
            " ".join("%.2f" % (r[3] / r[1]) for r in mins), " ".join(str(r[2]) for r in mins), max(r[4] for r in mins),
            "ok" if all(r[3] <= 2 * r[1] and r[2] < 100 for r in mins) else "NG",
            " ".join("%.1e" % (r[3] / r[1]) for r in res if r[0] == "mean")))
    return out


def L(ratio, position, n):
    return dict(kind="poiseuille", drive="force", ratio=ratio, position=position, n=n, mode="min")


if __name__ == "__main__":
    J = [("l", (2, 4, 7), L((1000.0, 1.0), "centre", 32)), ("l", (2, 4, 7), L((1000.0, 1.0), "0.3h", 16)),
         ("l", (2, 4, 7), L((1000.0, 1.0), "0.3h", 32)), ("l", (2, 4, 7), L((1000.0, 55.0), "0.3h", 16)),
         ("l", (2, 4, 7), L((100.0, 1.0), "centre", 32)), ("drop", (5, 45), {})]
    with mp.get_context("spawn").Pool(6) as p:
        for r in p.map(job, J):
            print("\n".join(r), flush=True)
