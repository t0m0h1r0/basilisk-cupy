"""design/319 15.2 E-7: E-6 with the parities about the walls swapped, psi = S(x) S(y) A(t), S(s) = sin^3(pi s),
A = 1 + 0.5 sin(OMEGA t), OMEGA = 3, in the unit box with no-slip walls; u = psi_y, v = -psi_x, p = 0, and the body
force f = u_t + (u . grad) u - nu lap u (by hand below; ``check`` compares it with finite differences). The wall-
parallel component is even about the wall, d^2 u_t / dn^2 = 6 pi^3 S A on the wall (E-6: 0).

API as cases.r0_box_exact (velocity, force, cell_averages) plus the face averages of the force (``force_face_avg``,
4 Gauss points along the face: design/319 15.3).
"""

from __future__ import annotations

import math

import numpy as np

PI = math.pi
OMEGA = 3.0


def _A(t):
    return 1.0 + 0.5 * np.sin(OMEGA * t), 0.5 * OMEGA * np.cos(OMEGA * t)


def _S(s):
    sn, cs = np.sin(PI * s), np.cos(PI * s)
    S = sn ** 3
    S1 = 3 * PI * sn ** 2 * cs
    S2 = 3 * PI ** 2 * sn * (2 - 3 * sn ** 2)
    S3 = 3 * PI ** 3 * cs * (2 - 9 * sn ** 2)
    return S, S1, S2, S3


def velocity(x, y, t):
    A, _ = _A(t)
    Sx, S1x, _, _ = _S(x)
    Sy, S1y, _, _ = _S(y)
    return A * Sx * S1y, -A * S1x * Sy


def laplacian(x, y, t):
    """(lap u, lap v) of the exact velocity (design/319 15.2)."""
    A, _ = _A(t)
    Sx, S1x, S2x, S3x = _S(x)
    Sy, S1y, S2y, S3y = _S(y)
    return A * (S2x * S1y + Sx * S3y), -A * (S3x * Sy + S1x * S2y)


def psi(x, y, t):
    return _S(x)[0] * _S(y)[0] * _A(t)[0]


def force(x, y, t, nu):
    A, dA = _A(t)
    Sx, S1x, S2x, S3x = _S(x)
    Sy, S1y, S2y, S3y = _S(y)
    u, v = A * Sx * S1y, -A * S1x * Sy
    ut, vt = dA * Sx * S1y, -dA * S1x * Sy
    ux, uy = A * S1x * S1y, A * Sx * S2y
    vx, vy = -A * S2x * Sy, -A * S1x * S1y
    lu = A * (S2x * S1y + Sx * S3y)
    lv = -A * (S3x * Sy + S1x * S2y)
    return ut + u * ux + v * uy - nu * lu, vt + u * vx + v * vy - nu * lv


def cell_averages(n, t, q=4):
    g, w = np.polynomial.legendre.leggauss(q)
    g, w = 0.5 * (g + 1), 0.5 * w
    h = 1.0 / n
    c = np.arange(n) * h
    U = np.zeros((n, n))
    V = np.zeros((n, n))
    for a, wa in zip(g, w):
        for b, wb in zip(g, w):
            X, Y = np.meshgrid(c + a * h, c + b * h, indexing="ij")
            u, v = velocity(X, Y, t)
            U += wa * wb * u
            V += wa * wb * v
    return U, V


def force_face_avg(n, t, nu, q=4):
    """design/319 15.3: the force averaged along each face (q Gauss points): fx on the x faces (n+1, n), averaged
    over y in the face; fy on the y faces (n, n+1), averaged over x."""
    g, w = np.polynomial.legendre.leggauss(q)
    g, w = 0.5 * (g + 1), 0.5 * w
    h = 1.0 / n
    xf, c = np.arange(n + 1) * h, np.arange(n) * h
    FX = np.zeros((n + 1, n))
    FY = np.zeros((n, n + 1))
    for a, wa in zip(g, w):
        X, Y = np.meshgrid(xf, c + a * h, indexing="ij")
        FX += wa * force(X, Y, t, nu)[0]
        X, Y = np.meshgrid(c + a * h, xf, indexing="ij")
        FY += wa * force(X, Y, t, nu)[1]
    return FX, FY


def check(nu=0.05, eps=1e-5):
    """The force against finite differences of the velocity at random points; max relative difference."""
    rng = np.random.default_rng(0)
    x, y, t = rng.random(50), rng.random(50), rng.random(50)

    def d(k, e=eps):
        a = [x, y, t]
        p = [v.copy() for v in a]
        m = [v.copy() for v in a]
        p[k] = p[k] + e
        m[k] = m[k] - e
        return [(fp - fm) / (2 * e) for fp, fm in zip(velocity(*p), velocity(*m))]

    def d2(k, e=1e-4):
        a = [x, y, t]
        p = [v.copy() for v in a]
        m = [v.copy() for v in a]
        p[k] = p[k] + e
        m[k] = m[k] - e
        c = velocity(x, y, t)
        return [(fp - 2 * fc + fm) / e ** 2 for fp, fc, fm in zip(velocity(*p), c, velocity(*m))]

    u, v = velocity(x, y, t)
    ut, vt = d(2)
    ux, vx = d(0)
    uy, vy = d(1)
    lxx, lyy = d2(0), d2(1)
    fu = ut + u * ux + v * uy - nu * (lxx[0] + lyy[0])
    fv = vt + u * vx + v * vy - nu * (lxx[1] + lyy[1])
    Fu, Fv = force(x, y, t, nu)
    div = ux + vy
    return {"force": float(max(np.abs(Fu - fu).max(), np.abs(Fv - fv).max()) / max(np.abs(Fu).max(), 1.0)),
            "divergence": float(np.abs(div).max())}


if __name__ == "__main__":
    print(check(0.05), check(0.18))
