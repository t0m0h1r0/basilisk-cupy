"""#145 F (B 7459396278 の順の (b)): the smooth-density stage of D's #518 86.1 (b) / 86.3 -- no interface, a uniform
advecting velocity W = (1, 0.5), the density rho(x, y, t) = rho0(x - t, y - 0.5 t), rho0 = exp(c sin(Kx + 0.7)
cos(Ky + 0.3)), c = ln(ratio) / 2; the time form is an argument ((A1m), (A3) main, (A2):S-b control).

Space: the operators of prototypes/g1/advect_steady (D's 79.1: delta_vc = D0 T6 and iota_c through the gate --
"CCD から導いた作用素" -- and the library's CCD D2 -- "CCD"); N_s the skew-symmetric form, N_c the conservative form.
The mass flux F(t) = (rho W_x at the u points, rho W_y at the v points) (analytic rho). The discrete mass is advanced with
the momentum's operator: m_{n+1} = m_n - tau N_c(F(t_n + tau/2)) 1, m_0 = rho0 at the points.
Time (D's 86.1 (b); A's form: velocity and pressure, stage by stage, a saddle system per stage):
  A1m  S (s_{n+1} u_hat - s_n u_n) / tau = (-N_s(F_mid) + mu L) u_tilde - G p + f(t_mid), D u_tilde = 0,
       u_tilde = (s_n u_n + s_{n+1} u_hat) / (s_n + s_{n+1}), S = (s_n + s_{n+1}) / 2, s = sqrt(m); then u_{n+1} =
       u_hat - m_{n+1}^{-1} G q with D u_{n+1} = 0 (the projection in the m_{n+1} inner product).
  A3   (1) the mass m_n frozen: S-a with tau / 2 on m_n u' = mu L u - G p, D u = 0 (no force); (2) A1m with mu = 0 (the
       force here); (3) as (1) with m_{n+1}.
  A2:S-b (control) S-b on g = s u with the ANALYTIC density's sqrt at the stage times: S_i U_i = g_n + tau sum_j a_ij K_j,
       K_i = S_i^{-1}[(-N_s(F_i) + mu L) U_i - G p_i + f_i], D U_i = 0; g_{n+1} = g_n + tau sum b_i K_i; then the projection
       with the analytic m_{n+1}. (The stages are lower triangular: solved one after the other.)
Solution: u = e^{-t}(sin Kx cos Ky, -cos Kx sin Ky), p = 0, f = rho (u_t + (W . grad) u) - mu Lap u (analytic, points).
"""

from __future__ import annotations

import math

import numpy as np
import scipy.linalg as sla

from prototypes.g1 import advect_steady as AS

KW, T_END, GAM = AS.KW, AS.T_END, AS.GAM
W = (1.0, 0.5)
MU = 0.05
ARRS = ("A1m", "A3", "A2:S-b")


def rho_pts(n, t, c):
    xu, yu, xv, yv = AS.pts(n)
    r0 = lambda x, y: np.exp(c * np.sin(KW * (x - W[0] * t) + 0.7) * np.cos(KW * (y - W[1] * t) + 0.3))   # noqa: E731
    return np.concatenate([r0(xu, yu).ravel(), r0(xv, yv).ravel()])


def flux_pts(n, t, c):
    r = rho_pts(n, t, c)
    m2 = n * n
    return np.concatenate([r[:m2] * W[0], r[m2:] * W[1]])


def forcing(n, t, c, mu):
    """f = rho (u_t + (W . grad) u) - mu Lap u at the points (u = e^{-t} u0)."""
    xu, yu, xv, yv = AS.pts(n)
    e = math.exp(-t)
    r = rho_pts(n, t, c)
    m2 = n * n
    out = []
    for comp, (x, y) in enumerate(((xu, yu), (xv, yv))):
        sx, cx, sy, cy = np.sin(KW * x), np.cos(KW * x), np.sin(KW * y), np.cos(KW * y)
        if comp == 0:
            u, ux, uy = sx * cy, KW * cx * cy, -KW * sx * sy
        else:
            u, ux, uy = -cx * sy, KW * sx * sy, -KW * cx * cy
        rr = (r[:m2] if comp == 0 else r[m2:]).reshape(n, n)
        out.append((rr * e * (-u + W[0] * ux + W[1] * uy) + mu * 2 * KW * KW * e * u).ravel())
    return np.concatenate(out)


def saddle(O, M, rhs, c=None):
    """Solve M U + G p = rhs, D U = 0 with sum p = 0 (M: a dense matrix)."""
    m2, mp = M.shape[0], O["D"].shape[0]
    K = np.zeros((m2 + mp + 1, m2 + mp + 1))
    K[:m2, :m2] = M
    K[:m2, m2:m2 + mp] = O["G"] if c is None else c * O["G"]
    K[m2:m2 + mp, :m2] = O["D"]
    K[m2:m2 + mp, -1] = 1.0
    K[-1, m2:m2 + mp] = 1.0
    nrhs = rhs.shape[1:] if rhs.ndim > 1 else ()
    R = np.zeros((m2 + mp + 1,) + nrhs)
    R[:m2] = rhs
    return np.linalg.solve(K, R)[:m2]


def mass_project(O, m, u):
    """u - m^{-1} G q with D (u - m^{-1} G q) = 0 (the projection in the m inner product)."""
    return saddle(O, np.diag(m), (m[:, None] * u) if u.ndim > 1 else m * u)


class Run:
    """One (b) run: grid n, density ratio, viscosity mu, steps."""

    def __init__(self, n, ratio, mu, steps):
        self.n, self.c, self.mu, self.steps, self.tau = n, 0.5 * math.log(ratio), mu, steps, T_END / steps
        self.O = AS.ops(n)
        self.L = AS.ops(n)["L"]
        one = np.ones(2 * n * n)
        ms = [rho_pts(n, 0.0, self.c)]
        for k in range(steps):
            ms.append(ms[-1] - self.tau * (AS.adv(self.O, flux_pts(n, (k + 0.5) * self.tau, self.c), "c") @ one))
        self.m = ms
        self.mmin = float(min(x.min() for x in ms) / ms[0].min())

    # ---- the pieces
    def _sa_visc(self, m, u, h):
        """S-a with step h on m u' = mu L u - G p, D u = 0 (no force), from a divergence-free u."""
        O, mu = self.O, self.mu
        M = np.diag(m) - GAM * h * mu * self.L
        cols = u.ndim > 1
        mm = m[:, None] if cols else m
        U1 = saddle(O, M, mm * u)
        K1 = (U1 - u) / (GAM * h)                                # m K1 = mu L U1 - G p1
        return saddle(O, M, mm * (u + (1 - GAM) * h * K1))

    def _mid(self, k, u, mu, force):
        """A1m from u_n (divergence-free) with masses m_k, m_{k+1}; mu = the viscosity in this part."""
        O, tau, n = self.O, self.tau, self.n
        s0, s1 = np.sqrt(self.m[k]), np.sqrt(self.m[k + 1])
        S = 0.5 * (s0 + s1)
        t = (k + 0.5) * tau
        LV = -AS.adv(O, flux_pts(n, t, self.c), "s") + mu * self.L
        Bd = s1 / (s0 + s1)
        a0w = s0 / (s0 + s1)
        cols = u.ndim > 1
        col = (lambda v: v[:, None]) if cols else (lambda v: v)       # noqa: E731
        # unknowns u_hat, p:  diag(S s1 / tau) u_hat - LV B u_hat + G p = S s0 u / tau + LV (a0w u) + f;  D B u_hat = -D a0w u
        Mx = np.diag(S * s1 / tau) - LV * Bd[None, :]
        rhs = col(S * s0 / tau) * u + LV @ (col(a0w) * u)
        if force:
            rhs = rhs + col(forcing(n, t, self.c, self.mu))
        # the constraint on u_tilde: substitute v = B u_hat (B diagonal, invertible): solve for v
        Mv = Mx / Bd[None, :]
        cons = -(O["D"] @ (col(a0w) * u))
        v = self._saddle_inhom(Mv, rhs, cons)
        uhat = v / col(Bd)
        return mass_project(O, self.m[k + 1], uhat)

    def _saddle_inhom(self, M, rhs, cons):
        """M v + G p = rhs, D v = cons (sum cons = 0 on the periodic grid), sum p = 0."""
        O = self.O
        m2, mp = M.shape[0], O["D"].shape[0]
        K = np.zeros((m2 + mp + 1, m2 + mp + 1))
        K[:m2, :m2] = M
        K[:m2, m2:m2 + mp] = O["G"]
        K[m2:m2 + mp, :m2] = O["D"]
        K[m2:m2 + mp, -1] = 1.0
        K[-1, m2:m2 + mp] = 1.0
        R = np.zeros((m2 + mp + 1,) + rhs.shape[1:])
        R[:m2] = rhs
        R[m2:m2 + mp] = cons
        return np.linalg.solve(K, R)[:m2]

    def _a2(self, k, u, force, tab="S-b"):
        """(A2): an SDIRK tableau on g = s u with the analytic density's sqrt at the stage times."""
        O, tau, n = self.O, self.tau, self.n
        t = k * tau
        if tab == "S-b":
            A = np.array([[GAM, 0.0], [1 - 2 * GAM, GAM]])
            b = np.array([0.5, 0.5])
        else:
            A = np.array([[GAM, 0.0], [1 - GAM, GAM]])
            b = np.array([1 - GAM, GAM])
        cs = A.sum(axis=1)
        s0 = np.sqrt(rho_pts(n, t, self.c))
        s1 = np.sqrt(rho_pts(n, t + tau, self.c))
        cols = u.ndim > 1
        col = (lambda v: v[:, None]) if cols else (lambda v: v)        # noqa: E731
        g = col(s0) * u
        Ks = []
        for i in range(2):
            ti = t + cs[i] * tau
            Si = np.sqrt(rho_pts(n, ti, self.c))
            LV = -AS.adv(O, flux_pts(n, ti, self.c), "s") + self.mu * self.L
            base = g + tau * sum(A[i, j] * Ks[j] for j in range(i))
            # S_i U_i = base + tau a_ii S_i^{-1}[LV U_i - G p + f]  ->  (m_i - tau a_ii LV) U_i + tau a_ii G p = S_i base + tau a_ii f
            rhs = col(Si) * base
            if force:
                rhs = rhs + tau * A[i, i] * col(forcing(n, ti, self.c, self.mu))
            Ui = saddle(O, np.diag(Si * Si) - tau * A[i, i] * LV, rhs, c=tau * A[i, i])
            Ks.append((col(Si) * Ui - base) / (tau * A[i, i]))
        g1 = g + tau * sum(b[i] * Ks[i] for i in range(2))
        return mass_project(O, s1 * s1, g1 / col(s1))

    def step(self, arr, k, u, force=False):
        if arr == "A1m":
            return self._mid(k, u, self.mu, force)
        if arr == "A3":
            h = 0.5 * self.tau
            x = self._sa_visc(self.m[k], u, h) if self.mu > 0 else u
            x = self._mid(k, x, 0.0, force)
            return self._sa_visc(self.m[k + 1], x, h) if self.mu > 0 else x
        if arr.startswith("A2:"):
            return self._a2(k, u, force, arr.split(":")[1])
        raise ValueError(arr)

    def mass_at(self, arr, k):
        """The mass at step k used by the arrangement (discrete for A1m / A3, analytic for A2)."""
        return rho_pts(self.n, k * self.tau, self.c) if arr.startswith("A2") else self.m[k]

    def march(self, arr):
        u = AS.u_exact(self.n, 0.0)
        for k in range(self.steps):
            u = self.step(arr, k, u, force=True)
        return u


def null_m(O, m):
    """An m-orthonormal basis of ker D (columns): Z with Z^T diag(m) Z = I."""
    Z = sla.null_space(O["D"])
    R = np.linalg.cholesky(Z.T @ (m[:, None] * Z))
    return Z @ np.linalg.inv(R.T)
