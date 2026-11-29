"""監修：design/240 の 11 節の回数（PC-1 + GMRES が κ に依らず 7〜15 回）を、ライブラリの粘性の作用素と、二相の形
（面に揃った界面、斜めの平面、円）で確かめる。V0-1b の条件に当たる Anderson 5（ライブラリの _anderson と同じ型 II、
減衰なし）の回数も、同じ線形の写像で測る。右辺は乱数、残差を 1e-7 倍にするまで。
  PYTHONPATH=. python audit/d240v4/krylov_library.py"""
import importlib.util
import warnings

import numpy as np

warnings.filterwarnings("ignore")
s = importlib.util.spec_from_file_location("p", "audit/d240v4/pc1_library.py")
p = importlib.util.module_from_spec(s)
s.loader.exec_module(p)


def maps(n, f, kappa, rho12, mu12):
    h = 1.0 / n
    rho = f * rho12[0] + (1 - f) * rho12[1]
    fx, fy = p.faces(f)
    rfx, rfy = fx * rho12[0] + (1 - fx) * rho12[1], fy * rho12[0] + (1 - fy) * rho12[1]
    mux, muy = fx * mu12[0] + (1 - fx) * mu12[1], fy * mu12[0] + (1 - fy) * mu12[1]
    mu = f * mu12[0] + (1 - f) * mu12[1]
    tau = kappa * h * h / (mu12[1] / rho12[1])
    interp, grad, f2c, div = p.ops1d(n)
    eye = np.eye(n)
    kx = lambda a: np.kron(a, eye)  # noqa: E731
    ky = lambda a: np.kron(eye, a)  # noqa: E731
    Gx, Gy, Cx, Cy, Ix, Iy, Dx, Dy = kx(grad), ky(grad), kx(f2c), ky(f2c), kx(interp), ky(interp), kx(div), ky(div)
    aGx, aGy = Gx / rfx.ravel()[:, None], Gy / rfy.ravel()[:, None]
    L = Dx @ aGx + Dy @ aGy
    Lw = Dx @ Ix @ Cx @ aGx + Dy @ Iy @ Cy @ aGy
    Lv = p.library_L(n, mux, muy, rho, tau)
    m = n * n
    A = np.linalg.inv(np.eye(2 * m) - tau * Lv)
    CG = np.vstack([Cx @ aGx, Cy @ aGy])
    DI = np.hstack([Dx @ Ix, Dy @ Iy])
    E = np.eye(m)
    Q = E - 1.0 / m
    T = Q @ np.linalg.pinv(L) @ (-DI @ (A - np.eye(2 * m)) @ CG) @ Q
    S = tau * mu.ravel()[:, None]
    F = np.linalg.solve(E - S * (L - Lw), E - S * L)
    return T, Q @ F @ Q, Q


def gmres(A, b, tol=1e-7, maxit=200):
    nb = np.linalg.norm(b)
    V = [b / nb]
    H = np.zeros((maxit + 1, maxit))
    for k in range(maxit):
        w = A @ V[k]
        for j in range(k + 1):
            H[j, k] = V[j] @ w
            w = w - H[j, k] * V[j]
        H[k + 1, k] = np.linalg.norm(w)
        e = np.zeros(k + 2)
        e[0] = nb
        y = np.linalg.lstsq(H[: k + 2, : k + 1], e, rcond=None)[0]
        if np.linalg.norm(H[: k + 2, : k + 1] @ y - e) <= tol * nb:
            return k + 1
        V.append(w / H[k + 1, k])
    return maxit


def anderson(G, c, depth=5, tol=1e-7, maxit=400):
    """x_{k+1} = Anderson(x_k + r_k) with r = G x + c - x (type II, no damping, the last ``depth`` differences)."""
    x = np.zeros_like(c)
    X, R = [], []
    r0 = None
    for k in range(1, maxit + 1):
        r = G @ x + c - x
        nr = np.linalg.norm(r)
        r0 = r0 or nr
        if nr <= tol * r0:
            return k - 1
        X.append(x + r)
        R.append(r)
        if len(R) > depth + 1:
            X.pop(0)
            R.pop(0)
        if len(R) == 1:
            x = x + r
        else:
            dR = np.array([R[i + 1] - R[i] for i in range(len(R) - 1)]).T
            dX = np.array([X[i + 1] - X[i] for i in range(len(X) - 1)]).T
            gam = np.linalg.lstsq(dR, r, rcond=None)[0]
            x = X[-1] - dX @ gam
    return maxit


rng = np.random.default_rng(3)
for n in (16, 32):
    for name, f in p.shapes(n).items():
        cases = [((1.0, 1.0), (1.0, 1.0), (1.6, 64.0))] if name == "uniform" else [((1.0, 1e-3), (1.0, 1.0 / 55.0), (5.8, 64.0))]
        for rho12, mu12, ks in cases:
            for k in ks:
                T, F, Q = maps(n, f, k, rho12, mu12)
                m = n * n
                c = Q @ rng.standard_normal(m)
                E = np.eye(m)
                # fixed point (1 - T) x = c; PC-1: x <- x + F (T x + c - x)
                Gp = Q @ (E + F @ (T - E))
                cp = Q @ F @ c
                gm = gmres(F @ (E - T) + (E - Q), F @ c)
                gmp = gmres((E - T) + (E - Q), c)
                print("N %d %-17s kappa %-4g | plain+GMRES %3d  PC-1+GMRES %3d | Anderson5: plain %3d  PC-1 %3d | PC-1 stationary %3d" %
                      (n, name, k, gmp, gm, anderson(Q @ T @ Q, c), anderson(Gp, cp), anderson(Gp, cp, depth=0)), flush=True)
