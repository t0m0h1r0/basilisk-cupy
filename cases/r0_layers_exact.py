"""design/168 R10: the exact unsteady flow of two layers between walls (x periodic, y in [0, 1], walls at y = 0 and 1),
phase 1 (rho1, mu1) below y = yi, started at rest:
  Couette     walls moving at -1/2 (bottom) and +1/2 (top)
  Poiseuille  a uniform acceleration a along x (a body force rho a), walls at rest
rho u_t = (mu u_y)_y + rho a, u and mu u_y continuous at yi. u = u_s - sum_j c_j phi_j exp(-lambda_j t): u_s the steady
profile, phi_j the eigenfunctions of -(mu phi')' = lambda rho phi with phi(0) = phi(1) = 0 (orthogonal with weight
rho), c_j = (rho u_s, phi_j) / (rho phi_j, phi_j). In each layer phi = sin(k y) (k = sqrt(lambda rho / mu)):
phi = sin(k1 y) sin(k2 L2) below and sin(k1 L1) sin(k2 (1 - y)) above (continuous by construction), and the flux
condition D(s) = mu1 k1 cos(k1 L1) sin(k2 L2) + mu2 k2 cos(k2 L2) sin(k1 L1) = 0, s = sqrt(lambda). The roots are
found by a scan uniform in s with a phase step of at most 0.02 rad in either layer (docs/notes/100's rule), and the
expansion is checked against a fine 1-D finite-difference solution (``check``).
"""

from __future__ import annotations

import math

import numpy as np

_GX, _GW = np.polynomial.legendre.leggauss(16)


def _bisect(f, a, b, fa):
    for _ in range(200):
        m = 0.5 * (a + b)
        fm = f(m)
        if fm == 0.0 or b - a < 1e-15 * max(1.0, abs(m)):
            return m
        if (fa < 0) == (fm < 0):
            a, fa = m, fm
        else:
            b = m
    return 0.5 * (a + b)


def _thomas(a, b, c, d):
    """Tridiagonal solve: a sub-diagonal (a[0] unused), b diagonal, c super-diagonal (c[-1] unused)."""
    n = len(b)
    cp, dp = np.zeros(n), np.zeros(n)
    cp[0], dp[0] = c[0] / b[0], d[0] / b[0]
    for i in range(1, n):
        den = b[i] - a[i] * cp[i - 1]
        cp[i] = c[i] / den if i < n - 1 else 0.0
        dp[i] = (d[i] - a[i] * dp[i - 1]) / den
    x = np.zeros(n)
    x[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


class Layers:
    def __init__(self, kind, yi, rho=(1.0, 1e-3), mu=(1e-2, 1e-2 / 55.0), a=1.0, modes=60, drive="accel"):
        """``drive`` (Poiseuille): "accel", a uniform acceleration a (the body force rho a); "force", a uniform
        force per volume a (a common pressure gradient: the face acceleration a / rho_f, #198)."""
        self.kind, self.yi, self.rho, self.mu, self.a, self.drive = kind, float(yi), rho, mu, a, drive
        self.L1, self.L2 = self.yi, 1.0 - self.yi
        self.q1, self.q2 = math.sqrt(rho[0] / mu[0]), math.sqrt(rho[1] / mu[1])
        self._steady()
        self.lam = self._rates(modes)
        self.c = np.array([self._coef(lam) for lam in self.lam])

    # steady profile: piecewise; mu u' = C - G(y), G = int_0^y rho a
    def _steady(self):
        m1, m2, r1, r2, a, yi = self.mu[0], self.mu[1], self.rho[0], self.rho[1], self.a, self.yi
        if self.kind == "couette":
            tau = 1.0 / (yi / m1 + (1 - yi) / m2)              # u(1) - u(0) = 1
            self.us = lambda y: np.where(y < yi, -0.5 + tau * y / m1, -0.5 + tau * yi / m1 + tau * (y - yi) / m2)
            return
        g1, g2 = (r1 * a, r2 * a) if self.drive == "accel" else (a, a)
        # u(y<yi) = (C y - g1 y^2/2)/m1 ; u(y>yi) = u(yi) + (C (y-yi) - g1 yi (y-yi) - g2 (y-yi)^2/2)/m2 ; u(1) = 0
        A = yi / m1 + (1 - yi) / m2
        B = g1 * yi * yi / 2 / m1 + (g1 * yi * (1 - yi) + g2 * (1 - yi) ** 2 / 2) / m2
        C = B / A
        u1 = lambda y: (C * y - g1 * y * y / 2) / m1  # noqa: E731
        self.us = lambda y: np.where(y < yi, u1(y), u1(yi) + (C * (y - yi) - g1 * yi * (y - yi)
                                                              - g2 * (y - yi) ** 2 / 2) / m2)

    def _D(self, s):
        k1, k2 = s * self.q1, s * self.q2
        return (self.mu[0] * k1 * math.cos(k1 * self.L1) * math.sin(k2 * self.L2)
                + self.mu[1] * k2 * math.cos(k2 * self.L2) * math.sin(k1 * self.L1))

    def _rates(self, modes):
        ds = 0.02 / max(self.q1 * self.L1, self.q2 * self.L2)
        roots, s = [], ds
        f0 = self._D(s)
        while len(roots) < modes:
            f1 = self._D(s + ds)
            if f0 == 0.0 or f0 * f1 < 0:
                roots.append(_bisect(self._D, s, s + ds, f0) if f0 != 0.0 else s)
            s, f0 = s + ds, f1
        return np.array(roots) ** 2

    def phi(self, lam, y):
        """A sin(k1 y) below, B sin(k2 (1 - y)) above, (A, B) the null vector of the two interface conditions (the
        right singular vector of the smallest singular value: also where sin(k1 L1) = sin(k2 L2) = 0)."""
        s = math.sqrt(lam)
        k1, k2 = s * self.q1, s * self.q2
        M = np.array([[math.sin(k1 * self.L1), -math.sin(k2 * self.L2)],
                      [self.mu[0] * k1 * math.cos(k1 * self.L1), self.mu[1] * k2 * math.cos(k2 * self.L2)]])
        M[1] /= self.mu[0] * k1 + self.mu[1] * k2                     # both rows of order one
        A, B = np.linalg.svd(M)[2][-1]
        return np.where(y < self.yi, A * np.sin(k1 * y), B * np.sin(k2 * (1.0 - y)))

    def _integral(self, fun, lo, hi):
        """int_lo^hi fun, split at yi, 16-point Gauss on pieces of at most 1/64."""
        cuts = sorted({lo, hi} | ({self.yi} if lo < self.yi < hi else set()))
        tot = 0.0
        for a, b in zip(cuts[:-1], cuts[1:]):
            m = max(1, int(math.ceil((b - a) * 64)))
            for j in range(m):
                x0, x1 = a + (b - a) * j / m, a + (b - a) * (j + 1) / m
                y = x0 + (x1 - x0) * (_GX + 1) / 2
                tot += float(np.sum(_GW * fun(y))) * (x1 - x0) / 2
        return tot

    def _rho(self, y):
        return np.where(y < self.yi, self.rho[0], self.rho[1])

    def _coef(self, lam):
        num = self._integral(lambda y: self._rho(y) * self.us(y) * self.phi(lam, y), 0.0, 1.0)
        den = self._integral(lambda y: self._rho(y) * self.phi(lam, y) ** 2, 0.0, 1.0)
        return num / den

    def u(self, y, t):
        y = np.asarray(y, float)
        out = self.us(y)
        for lam, c in zip(self.lam, self.c):
            out = out - c * self.phi(lam, y) * math.exp(-lam * t)
        return out

    def cell_averages(self, n, t):
        h = 1.0 / n
        return np.array([self._integral(lambda y: self.u(y, t), j * h, (j + 1) * h) / h for j in range(n)])

    def slowest_time(self):
        return 1.0 / self.lam[0]


def fd_solution(L, t, m=2000, nsteps=2000):
    """Check: the same problem by second-order finite volumes in y (m cells, harmonic face viscosity, the interface
    on a face when yi m is an integer) and Crank-Nicolson with small steps; cell values at the centres."""
    h = 1.0 / m
    y = (np.arange(m) + 0.5) * h
    rho = L._rho(y)
    mu_c = np.where(y < L.yi, L.mu[0], L.mu[1])
    mf = 2 * mu_c[:-1] * mu_c[1:] / (mu_c[:-1] + mu_c[1:])                 # interior faces
    lo_w = L.mu[0] * 2 / h
    hi_w = L.mu[1] * 2 / h
    ub, ut = (-0.5, 0.5) if L.kind == "couette" else (0.0, 0.0)
    g = np.full(m, L.a if L.kind != "couette" else 0.0)
    if L.kind != "couette" and L.drive == "force":
        g = L.a / rho

    def Lop(u):
        f = np.zeros(m + 1)
        f[1:-1] = mf * (u[1:] - u[:-1]) / h
        f[0] = lo_w * (u[0] - ub)
        f[-1] = hi_w * (ut - u[-1])
        return (f[1:] - f[:-1]) / h / rho

    diag = np.zeros(m)
    up = np.zeros(m)
    dn = np.zeros(m)
    diag[1:] += mf / h / h / rho[1:]
    diag[:-1] += mf / h / h / rho[:-1]
    diag[0] += lo_w / h / rho[0]
    diag[-1] += hi_w / h / rho[-1]
    up[1:] = -mf / h / h / rho[:-1]
    dn[:-1] = -mf / h / h / rho[1:]
    dt = t / nsteps
    sub = np.concatenate([[0.0], 0.5 * dt * dn[:-1]])       # row i: coefficient of u[i-1]
    sup = np.concatenate([0.5 * dt * up[1:], [0.0]])        # row i: coefficient of u[i+1]
    dia = 1.0 + 0.5 * dt * diag
    bcv = np.zeros(m)
    bcv[0] = lo_w * ub / h / rho[0]
    bcv[-1] = hi_w * ut / h / rho[-1]
    u = np.zeros(m)
    # Rannacher's start: 4 backward-Euler half steps (CN rings on the impulsive start of the Couette walls)
    for _ in range(4):
        u = _thomas(sub, dia, sup, u + 0.5 * dt * (bcv + g))        # (I - dt/2 A) u = u + dt/2 (b + g)
    for _ in range(nsteps - 2):
        rhs = u + 0.5 * dt * Lop(u) + 0.5 * dt * bcv + dt * g
        u = _thomas(sub, dia, sup, rhs)
    return y, u


def check():
    out = []
    for kind in ("couette", "poiseuille"):
        for ratio in ((1.0, 1.0), (1.0, 55.0), (1000.0, 55.0), (1000.0, 1.0)):
            L = Layers(kind, 0.5, rho=(1.0, 1.0 / ratio[0]), mu=(1e-2, 1e-2 / ratio[1]))
            for f in (0.25, 1.0):
                t = f * L.slowest_time()
                y, u = fd_solution(L, t)
                out.append((kind, ratio, f, float(np.abs(L.u(y, t) - u).max()), float(np.abs(u).max())))
    return out


if __name__ == "__main__":
    for r in check():
        print(r)
