"""模型（design/checks/240_steady_projection）の粘性の項だけを、ライブラリの作用素（viscosity の残差：div(2 mu D)）に
差し替えて、定常解を直接法で解き、V0-2 の読み (i)〜(iii) と平均の差を出す。面の勾配と拘束は模型のまま（ライブラリと一致を確認済み）。
  PYTHONPATH=. python audit/d240v3/library_operator.py   （numpy・scipy）"""
import importlib.util
import sys
import warnings

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from basilisk_cupy.boundary import Dirichlet
from basilisk_cupy.grid.cartesian import CartesianGrid
from basilisk_cupy.linear.viscosity import ViscosityProblem
from basilisk_cupy.time.basilisk_centered import CenteredNS

warnings.filterwarnings("ignore")
s = importlib.util.spec_from_file_location("m", "design/checks/240_steady_projection.py")
m = importlib.util.module_from_spec(s)
s.loader.exec_module(m)
WALLS = ("left", "right", "bottom", "top")
CACHE = {}


def solver(n, nu, cfl, coupled):
    kw = dict(coupled_iterations=800, coupled_tolerance=1e-11, coupled_criterion="residual", coupled_anderson=5) if coupled else {}
    ns = CenteredNS(CartesianGrid((n, n)), uf_normal={w: 0.0 for w in WALLS},
                    tangential={"left": Dirichlet(0.0), "right": Dirichlet(0.0), "bottom": Dirichlet(0.0),
                                "top": Dirichlet(lambda X, Y: 16.0 * X ** 2 * (1.0 - X) ** 2)}, tolerance=1e-12, mu=nu,
                    stokes=True, **kw)
    ns.DT = cfl / n
    return ns


def viscous_matrix(n, nu):
    """(A, c): the library's (1/rho) div(2 mu D) u = A u + c (c: the lid), from the residual on 3x3 colours."""
    if (n, nu) in CACHE:
        return CACHE[n, nu]
    ns = solver(n, nu, 0.5, False)
    ns.start(events=[])
    pr = ViscosityProblem(ns.u, ns.mu, ns.rho, 1.0)
    zero = [np.zeros((n, n)) for _ in range(2)]

    def apply(fields):
        for c, f in zip(ns.u, fields):
            c.interior = f
        ns.u.fill_ghosts()
        res = [np.zeros((n, n)) for _ in range(2)]
        pr.residual(list(ns.u), zero, res)
        return [r + f for r, f in zip(res, fields)]          # res = -u + L u

    c = apply(zero)
    rows, cols, vals = [], [], []
    idx = np.arange(n * n).reshape(n, n)
    for comp in range(2):
        for a in range(3):
            for b in range(3):
                e = [np.zeros((n, n)), np.zeros((n, n))]
                e[comp][a::3, b::3] = 1.0
                out = apply(e)
                for k in range(2):
                    d = out[k] - c[k]
                    for i, j in zip(*np.nonzero(np.abs(d) > 1e-9 * nu)):
                        ii = [p for p in (i - 1, i, i + 1) if 0 <= p < n and p % 3 == a]
                        jj = [p for p in (j - 1, j, j + 1) if 0 <= p < n and p % 3 == b]
                        assert len(ii) == 1 and len(jj) == 1
                        rows.append(k * n * n + idx[i, j])
                        cols.append(comp * n * n + idx[ii[0], jj[0]])
                        vals.append(d[i, j])
    A = sp.csr_matrix((vals, (rows, cols)), (2 * n * n, 2 * n * n))
    CACHE[n, nu] = (A, np.concatenate([x.ravel() for x in c]))
    return CACHE[n, nu]


def steady(n, nu, tau):
    A, c = viscous_matrix(n, nu)
    lap, interp, grad, f2c, div = m.ops1d(n)
    eye = sp.identity(n, format="csr")
    kx, ky = (lambda a: sp.kron(a, eye, format="csr")), (lambda a: sp.kron(eye, a, format="csr"))
    Gx, Gy, Cx, Cy, Ix, Iy, Dx, Dy = kx(grad), ky(grad), kx(f2c), ky(f2c), kx(interp), ky(interp), kx(div), ky(div)
    cp = tau * (Dx @ (Ix @ Cx @ Gx - Gx) + Dy @ (Iy @ Cy @ Gy - Gy))
    Z = sp.csr_matrix((n * n, n * n))
    mom = sp.hstack([A, sp.vstack([-Cx @ Gx, -Cy @ Gy])])
    con = sp.hstack([Dx @ Ix, Dy @ Iy, cp])
    M = sp.vstack([mom, con]).tolil()
    rhs = np.concatenate([-c, np.zeros(n * n)])
    row = 2 * n * n
    M[row, :] = 0.0
    M[row, 2 * n * n] = 1.0
    sol = spla.spsolve(M.tocsc(), rhs)
    k = n * n
    return sol[:k].reshape(n, n), sol[k:2 * k].reshape(n, n), sol[2 * k:].reshape(n, n)


def one_step_change(n, nu, cfl, coupled, sol):
    ns = solver(n, nu, cfl, coupled)

    def put():
        ns.u[0].interior, ns.u[1].interior = sol[0], sol[1]
        ns.u.fill_ghosts()
        ns.p.interior = sol[2]
        ns.p.fill_ghosts()

    put()
    ns.start(events=[])
    put()
    ns.centered_gradient()
    ns.step()
    return float(np.abs(np.asarray(ns.u[0].interior) - sol[0]).max())


if __name__ == "__main__":
    cfls = (0.5, 0.25, 0.125, 1 / 64)
    print("one library step from the direct solution (N 32):")
    for nu in (0.1, 4.0):
        sol = steady(32, nu, 0.5 / 32)
        print("  nu %-4g CFL 0.5: current |du| %.1e   coupled |du| %.1e" %
              (nu, one_step_change(32, nu, 0.5, False, sol), one_step_change(32, nu, 0.5, True, sol)), flush=True)
    for label, fn in (("model (scalar Laplacian)", lambda n, nu, c: m.steady(n, nu, c / n)[0]),
                      ("library viscous operator", lambda n, nu, c: steady(n, nu, c / n)[0])):
        print(label)
        for nu in (0.1, 4.0):
            u = {(n, c): fn(n, nu, c) for n in (32, 64) for c in cfls}
            d = lambda n, a, b: np.abs(u[n, a] - u[n, b])  # noqa: E731
            print("  nu %-4g mean |u(CFL) - u(1/64)|, CFL .5/.25/.125: N32 %s   N64 %s" %
                  ((nu,) + tuple(" / ".join("%.2e" % d(n, c, 1 / 64).mean() for c in cfls[:3]) for n in (32, 64))))
            print("           (i) %s   (ii) mean %.2f   (iii) mean %s" %
                  (" ".join("%.2f" % (d(n, a, 1 / 64).mean() / d(n, a / 2, 1 / 64).mean()) for n in (32, 64) for a in (0.5, 0.25)),
                   d(32, 0.25, 0.125).mean() / d(64, 0.5, 0.25).mean(),
                   " ".join("%.2f" % (d(32, c, 1 / 64).mean() / d(64, c, 1 / 64).mean()) for c in cfls[:3])), flush=True)
