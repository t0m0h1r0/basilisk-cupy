"""監修：design/240 の 10 節の前処理 PC-1 を、ライブラリの粘性の作用素（viscosity の残差：div(2 mu D)、2 成分の結合、
壁の扱い）と二相の係数（界面の円も）で確かめる。反復の写像は T = -L^-1 D I (A - 1) C alpha G（設計の模型と同じ形で、
A = (1 - tau/rho div 2 mu D)^-1 だけをライブラリの作用素にする）。F は設計のまま（mu はセルの値、L = D alpha G）。
  PYTHONPATH=. python audit/v0/pc1_library.py   （numpy。N = 16・32）"""
import warnings

import numpy as np

from basilisk_cupy import BoundaryConditions
from basilisk_cupy.boundary import Dirichlet
from basilisk_cupy.fields import FaceField
from basilisk_cupy.grid.cartesian import CartesianGrid
from basilisk_cupy.linear.viscosity import ViscosityProblem
from basilisk_cupy.time.basilisk_centered import CenteredNS

warnings.filterwarnings("ignore")
WALLS = ("left", "right", "bottom", "top")


def ops1d(n):
    h = 1.0 / n
    interp = np.zeros((n + 1, n)); grad = np.zeros((n + 1, n))
    for k in range(1, n):
        interp[k, k] = interp[k, k - 1] = 0.5
        grad[k, k], grad[k, k - 1] = 1.0 / h, -1.0 / h
    f2c = np.zeros((n, n + 1)); div = np.zeros((n, n + 1))
    for k in range(n):
        f2c[k, k] = f2c[k, k + 1] = 0.5
        div[k, k + 1], div[k, k] = 1.0 / h, -1.0 / h
    return interp, grad, f2c, div


def faces(c):
    n = len(c)
    fx = np.empty((n + 1, n)); fy = np.empty((n, n + 1))
    fx[1:-1], fx[0], fx[-1] = 0.5 * (c[1:] + c[:-1]), c[0], c[-1]
    fy[:, 1:-1], fy[:, 0], fy[:, -1] = 0.5 * (c[:, 1:] + c[:, :-1]), c[:, 0], c[:, -1]
    return fx, fy


def library_L(n, mux, muy, rho, tau):
    """The matrix of (1/rho) div(2 mu D) of the library (zero wall values)."""
    grid = CartesianGrid((n, n))
    ns = CenteredNS(grid, uf_normal={w: 0.0 for w in WALLS}, tangential={w: Dirichlet(0.0) for w in WALLS}, mu=1.0)
    ns.start(events=[])
    mu = FaceField(grid, [mux, muy], "mu")
    pr = ViscosityProblem(ns.u, mu, rho.copy(order="C"), 1.0)
    zero = [np.zeros((n, n)) for _ in range(2)]
    M = np.zeros((2 * n * n, 2 * n * n))
    for comp in range(2):
        for a in range(3):
            for b in range(3):
                e = [np.zeros((n, n)), np.zeros((n, n))]
                e[comp][a::3, b::3] = 1.0
                for c, f in zip(ns.u, e):
                    c.interior = f
                ns.u.fill_ghosts()
                res = [np.zeros((n, n)) for _ in range(2)]
                pr.residual(list(ns.u), zero, res)
                out = [r + f for r, f in zip(res, e)]
                for k in range(2):
                    for i, j in zip(*np.nonzero(np.abs(out[k]) > 1e-12 * np.abs(out[k]).max() if np.abs(out[k]).max() else out[k])):
                        ii = [p for p in (i - 1, i, i + 1) if 0 <= p < n and p % 3 == a]
                        jj = [p for p in (j - 1, j, j + 1) if 0 <= p < n and p % 3 == b]
                        M[k * n * n + i * n + j, comp * n * n + ii[0] * n + jj[0]] = out[k][i, j]
    # check against a random field
    rng = np.random.default_rng(1)
    e = [rng.standard_normal((n, n)) for _ in range(2)]
    for c, f in zip(ns.u, e):
        c.interior = f
    ns.u.fill_ghosts()
    res = [np.zeros((n, n)) for _ in range(2)]
    pr.residual(list(ns.u), zero, res)
    got = M @ np.concatenate([x.ravel() for x in e])
    want = np.concatenate([(r + f).ravel() for r, f in zip(res, e)])
    assert np.abs(got - want).max() < 1e-9 * np.abs(want).max()
    return M


def radius(n, f, kappa, rho12=(1.0, 1.0), mu12=(1.0, 1.0), laplacian=False):
    """f: the volume fraction of phase 1. kappa = nu_2 tau / h^2 (phase 2, the lighter)."""
    h = 1.0 / n
    rho = f * rho12[0] + (1 - f) * rho12[1]
    fx, fy = faces(f)
    rfx, rfy = fx * rho12[0] + (1 - fx) * rho12[1], fy * rho12[0] + (1 - fy) * rho12[1]
    mux, muy = fx * mu12[0] + (1 - fx) * mu12[1], fy * mu12[0] + (1 - fy) * mu12[1]
    mu = f * mu12[0] + (1 - f) * mu12[1]
    tau = kappa * h * h / (mu12[1] / rho12[1])
    interp, grad, f2c, div = ops1d(n)
    eye = np.eye(n)
    kx = lambda a: np.kron(a, eye)  # noqa: E731
    ky = lambda a: np.kron(eye, a)  # noqa: E731
    Gx, Gy, Cx, Cy, Ix, Iy, Dx, Dy = kx(grad), ky(grad), kx(f2c), ky(f2c), kx(interp), ky(interp), kx(div), ky(div)
    aGx, aGy = Gx / rfx.ravel()[:, None], Gy / rfy.ravel()[:, None]
    L = Dx @ aGx + Dy @ aGy
    Lw = Dx @ Ix @ Cx @ aGx + Dy @ Iy @ Cy @ aGy
    Lv = library_L(n, mux, muy, rho, tau)
    m = n * n
    A = np.linalg.inv(np.eye(2 * m) - tau * Lv)
    CG = np.vstack([Cx @ aGx, Cy @ aGy])
    DI = np.hstack([Dx @ Ix, Dy @ Iy])
    M = -DI @ (A - np.eye(2 * m)) @ CG
    E = np.eye(m)
    Q = E - 1.0 / m
    T = Q @ np.linalg.pinv(L) @ M @ Q
    S = tau * mu.ravel()[:, None]
    F = np.linalg.solve(E - S * (L - Lw), E - S * L)
    P = Q @ (E + F @ (T - E)) @ Q
    ev, evp = np.linalg.eigvals(T), np.linalg.eigvals(P)
    return np.abs(ev).max(), np.abs(evp).max(), int((np.abs(evp) > 0.5).sum()), float(evp.real.min())


def shapes(n):
    x = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(x, x, indexing="ij")
    sub = (np.arange(8) + 0.5) / 8 - 0.5
    def frac(inside):
        return sum(inside(X + a / n, Y + b / n) for a in sub for b in sub) / 64.0
    return {"uniform": np.ones((n, n)), "flat (on a face)": frac(lambda x, y: (y < 0.5) * 1.0),
            "inclined plane": frac(lambda x, y: (y < 0.3 + 0.37 * x) * 1.0),
            "drop R 0.25": frac(lambda x, y: ((x - 0.5) ** 2 + (y - 0.5) ** 2 < 0.0625) * 1.0)}


if __name__ == "__main__":
    print("spectral radius: plain / PC-1 (number of PC-1 eigenvalues > 0.5; smallest real part)")
    for n in (16, 32):
        s = shapes(n)
        for name, f in s.items():
            props = [((1.0, 1.0), (1.0, 1.0))] if name == "uniform" else [((1.0, 1e-3), (1.0, 1.0 / 55.0)), ((1.0, 1e-3), (1.0, 1.0))]
            ks = (1.6, 64.0) if name == "uniform" else (2.9, 5.8, 64.0)
            for rho12, mu12 in props:
                row = []
                for k in ks:
                    r = radius(n, f, k, rho12, mu12)
                    row.append("κ=%-4g %.3f / %.3f (%d; %.2f)" % (k, *r))
                print("N %d %-17s rho %g:1 mu %g:1  " % (n, name, rho12[0] / rho12[1], mu12[0] / mu12[1]) + "   ".join(row), flush=True)
