"""design/214 E-6: a manufactured flow in a box with no-slip walls, psi = sin^2(pi x) sin^2(pi y) A(t),
A = 1 + 0.5 sin(OMEGA t), OMEGA = 3 (u = psi_y, v = -psi_x vanish on the walls), p = 0, and the body force
f = u_t + (u . grad) u - nu lap u (derived by hand below; ``check`` compares it with finite differences)."""

from __future__ import annotations

import math

import numpy as np

PI = math.pi


OMEGA = 3.0     # design/240 17.3 (V1-4c d2): the time factor's frequency, A = 1 + 0.5 sin(OMEGA t); 3 is E-6


def _A(t):
    return 1.0 + 0.5 * np.sin(OMEGA * t), 0.5 * OMEGA * np.cos(OMEGA * t)


def velocity(x, y, t):
    A, _ = _A(t)
    return (PI * A * np.sin(PI * x) ** 2 * np.sin(2 * PI * y), -PI * A * np.sin(2 * PI * x) * np.sin(PI * y) ** 2)


def force(x, y, t, nu):
    A, dA = _A(t)
    s2, S2 = np.sin(PI * x) ** 2, np.sin(PI * y) ** 2
    sx2, sy2, cx2, cy2 = np.sin(2 * PI * x), np.sin(2 * PI * y), np.cos(2 * PI * x), np.cos(2 * PI * y)
    u, v = PI * A * s2 * sy2, -PI * A * sx2 * S2
    ut, vt = PI * dA * s2 * sy2, -PI * dA * sx2 * S2
    ux, uy = PI ** 2 * A * sx2 * sy2, 2 * PI ** 2 * A * s2 * cy2
    vx, vy = -2 * PI ** 2 * A * cx2 * S2, -PI ** 2 * A * sx2 * sy2
    lu = 2 * PI ** 3 * A * sy2 * (1 - 4 * s2)
    lv = 2 * PI ** 3 * A * sx2 * (4 * S2 - 1)
    return ut + u * ux + v * uy - nu * lu, vt + u * vx + v * vy - nu * lv


def cell_averages(n, t, q=4):
    g, w = np.polynomial.legendre.leggauss(q)
    g, w = 0.5 * (g + 1), 0.5 * w
    h = 1.0 / n
    c = np.arange(n) * h
    U = np.zeros((n, n))
    V = np.zeros((n, n))
    for i, (a, wa) in enumerate(zip(g, w)):
        for j, (b, wb) in enumerate(zip(g, w)):
            X, Y = np.meshgrid(c + a * h, c + b * h, indexing="ij")
            u, v = velocity(X, Y, t)
            U += wa * wb * u
            V += wa * wb * v
    return U, V


def check(nu=0.05, eps=1e-5):
    """The force against finite differences of the velocity (u_t + u.grad u - nu lap u) at random points."""
    rng = np.random.default_rng(0)
    x, y, t = rng.random(50), rng.random(50), rng.random(50)

    def d(f, k, e=eps):
        a = [x, y, t]
        p = [v.copy() for v in a]
        m = [v.copy() for v in a]
        p[k] = p[k] + e
        m[k] = m[k] - e
        return [(fp - fm) / (2 * e) for fp, fm in zip(f(*p), f(*m))]

    u, v = velocity(x, y, t)
    ut, vt = d(velocity, 2)
    ux, vx = d(velocity, 0)
    uy, vy = d(velocity, 1)
    lap = []
    for comp in (0, 1):
        tot = 0.0
        for k in (0, 1):
            a = [x, y, t]
            p = [w.copy() for w in a]
            m = [w.copy() for w in a]
            p[k] = p[k] + 1e-4
            m[k] = m[k] - 1e-4
            tot = tot + (velocity(*p)[comp] - 2 * velocity(*a)[comp] + velocity(*m)[comp]) / 1e-8
        lap.append(tot)
    fx = ut + u * ux + v * uy - nu * lap[0]
    fy = vt + u * vx + v * vy - nu * lap[1]
    gx, gy = force(x, y, t, nu)
    return float(np.abs(fx - gx).max()), float(np.abs(fy - gy).max()), float(np.abs(gx).max())


if __name__ == "__main__":
    print(check())
