"""#319 V-1 (design/319 section 10.2, 11.6): a fixed-MAC single-phase prototype, OUTSIDE the library (the current
cell-centred method is kept unchanged as the comparison baseline). numpy only, CPU.

State: the face-normal velocities (uniform density 1: momentum = velocity, T = I).
  periodic : u (n, n) at (i h, (j + 1/2) h), v (n, n) at ((i + 1/2) h, j h)
  box      : u (n + 1, n), v (n, n + 1); the wall faces (u[0], u[n], v[:, 0], v[:, n]) are 0 and not unknowns
Operators: D (faces -> cells, divergence / h), G (cells -> faces), 5-point Laplacian per component (walls: the normal
component is 0 on the wall face, the tangential one is mirrored, u_ghost = -u: the wall value 0 by linear
interpolation; design/319 3.2 (V4), 3.3).
Exact solves: every elliptic operator here is separable, so (a I - b L) and the pressure Laplacian are solved through
1-D eigen-decompositions (dense, n <= 256): exact to rounding. A coupled stage (design/240 2.1, 3.2)
    (U - r) / tau = nu L U - G p + f,   D U = 0
is solved by conjugate gradients on the pressure Schur complement with the Cahouet-Chabard preconditioner
(exact for the periodic case: one iteration). Stopping (design/319 10.2): h max|D U| <= tol * U_ref, U exact in the
momentum equation (to rounding) for the p of the last iterate.
Transport (design/240 3.2, design/319 10.2): momentum flux form on the dual control volumes; mass flux = the average
of the neighbouring face velocities; the carried value = the upwind value + the central gradient x h/2 (Fromm).
The predictor's advection A_c and the transport's increment use the same operator ``advect``.
"""

from __future__ import annotations

import math

import numpy as np

GAMMA = 1.0 - 1.0 / math.sqrt(2.0)


# ----------------------------------------------------------------------------------------------------------------------
# 1-D second differences (scaled by h^2) and their eigen-decompositions
def _second_difference(m, kind):
    """kind: 'periodic' (m points), 'dirichlet' (m interior points, zero at the ends), 'mirror' (cell centres, ghost =
    -value: wall value 0), 'neumann' (cell centres, zero gradient)."""
    A = np.zeros((m, m))
    for k in range(m):
        A[k, k] = -2.0
        if k > 0:
            A[k, k - 1] = 1.0
        if k < m - 1:
            A[k, k + 1] = 1.0
    if kind == "periodic":
        A[0, m - 1] += 1.0
        A[m - 1, 0] += 1.0
    elif kind == "mirror":
        A[0, 0] -= 1.0
        A[m - 1, m - 1] -= 1.0
    elif kind == "neumann":
        A[0, 0] += 1.0
        A[m - 1, m - 1] += 1.0
    elif kind != "dirichlet":
        raise ValueError(kind)
    return A


class Eig1D:
    def __init__(self, m, kind):
        lam, Q = np.linalg.eigh(_second_difference(m, kind))
        self.lam, self.Q = lam, Q


class Grid:
    def __init__(self, n, periodic, lid=None):
        """``lid``: the tangential velocity of the top wall at the u-face positions x_i (box only; the lid-driven
        cavity of design/319 B1, #233). Enters the advection's ghost values; its viscous term is the constant
        right-hand side ``lid_rhs`` (the Laplacian here is the homogeneous one)."""
        self.n, self.periodic, self.h = n, bool(periodic), 1.0 / n
        self.lid = None if lid is None else np.asarray(lid, dtype=float)
        n_ = n
        if periodic:
            self.eu = (Eig1D(n_, "periodic"), Eig1D(n_, "periodic"))
            self.ev = self.eu
            self.ep = self.eu
        else:
            self.eu = (Eig1D(n_ - 1, "dirichlet"), Eig1D(n_, "mirror"))      # u: x interior faces, y cell centres
            self.ev = (Eig1D(n_, "mirror"), Eig1D(n_ - 1, "dirichlet"))
            self.ep = (Eig1D(n_, "neumann"), Eig1D(n_, "neumann"))

    # --- shapes and positions ---------------------------------------------------------------------------------------
    def zeros(self):
        n = self.n
        if self.periodic:
            return np.zeros((n, n)), np.zeros((n, n))
        return np.zeros((n + 1, n)), np.zeros((n, n + 1))

    def face_positions(self):
        n, h = self.n, self.h
        if self.periodic:
            iu, iv = np.arange(n), np.arange(n)
        else:
            iu, iv = np.arange(n + 1), np.arange(n + 1)
        Xu, Yu = np.meshgrid(iu * h, (np.arange(n) + 0.5) * h, indexing="ij")
        Xv, Yv = np.meshgrid((np.arange(n) + 0.5) * h, iv * h, indexing="ij")
        return (Xu, Yu), (Xv, Yv)

    def interior(self, u, v):
        """Views of the unknowns (box: without the wall faces)."""
        if self.periodic:
            return u, v
        return u[1:-1, :], v[:, 1:-1]

    # --- operators --------------------------------------------------------------------------------------------------
    def div(self, u, v):
        h = self.h
        if self.periodic:
            return (np.roll(u, -1, 0) - u + np.roll(v, -1, 1) - v) / h
        return (u[1:, :] - u[:-1, :] + v[:, 1:] - v[:, :-1]) / h

    def grad(self, p):
        h = self.h
        gu, gv = self.zeros()
        if self.periodic:
            gu[:] = (p - np.roll(p, 1, 0)) / h
            gv[:] = (p - np.roll(p, 1, 1)) / h
        else:
            gu[1:-1, :] = (p[1:, :] - p[:-1, :]) / h
            gv[:, 1:-1] = (p[:, 1:] - p[:, :-1]) / h
        return gu, gv

    def lap(self, u, v):
        h2 = self.h ** 2
        if self.periodic:
            f = lambda a: (np.roll(a, 1, 0) + np.roll(a, -1, 0) + np.roll(a, 1, 1) + np.roll(a, -1, 1) - 4 * a) / h2  # noqa
            return f(u), f(v)
        lu, lv = self.zeros()
        ui, vi = u[1:-1, :], v[:, 1:-1]
        uy = np.pad(ui, ((0, 0), (1, 1)))
        uy[:, 0], uy[:, -1] = -ui[:, 0], -ui[:, -1]                           # mirror at the y walls
        lu[1:-1, :] = (u[2:, :] + u[:-2, :] - 2 * ui + uy[:, 2:] + uy[:, :-2] - 2 * ui) / h2
        vx = np.pad(vi, ((1, 1), (0, 0)))
        vx[0, :], vx[-1, :] = -vi[0, :], -vi[-1, :]
        lv[:, 1:-1] = (vx[2:, :] + vx[:-2, :] - 2 * vi + v[:, 2:] + v[:, :-2] - 2 * vi) / h2
        return lu, lv

    # --- exact separable solves -------------------------------------------------------------------------------------
    @staticmethod
    def _solve2(ex, ey, b, a, c, h2, singular=False):
        """(a I - c (Lx + Ly)/h^2) x = b on a separable grid (Lx, Ly the scaled 1-D second differences)."""
        bh = ex.Q.T @ b @ ey.Q
        den = a - c * (ex.lam[:, None] + ey.lam[None, :]) / h2
        if singular:
            k = np.unravel_index(np.argmin(np.abs(den)), den.shape)
            den = den.copy()
            den[k] = np.inf                                                   # the constant mode: set to 0
        return ex.Q @ (bh / den) @ ey.Q.T

    helmholtz_calls = 0                                  # design/319 10.13 A2-ii: the number of Helmholtz solves

    def helmholtz(self, bu, bv, a, c):
        """(a - c L) U = b, component by component (box: unknowns only; the wall faces stay 0)."""
        Grid.helmholtz_calls += 1
        h2 = self.h ** 2
        xu, xv = self.zeros()
        if self.periodic:
            xu[:] = self._solve2(*self.eu, bu, a, c, h2, singular=(a == 0))
            xv[:] = self._solve2(*self.ev, bv, a, c, h2, singular=(a == 0))
        else:
            xu[1:-1, :] = self._solve2(*self.eu, bu[1:-1, :], a, c, h2)
            xv[:, 1:-1] = self._solve2(*self.ev, bv[:, 1:-1], a, c, h2)
        return xu, xv

    def poisson(self, r):
        """D G p = r (the pressure Laplacian, Neumann / periodic), mean of p zero, r projected to mean zero."""
        r = r - r.mean()
        return self._solve2(*self.ep, r, 0.0, -1.0, self.h ** 2, singular=True)

    def project(self, u, v):
        """The exact projection: the discretely divergence-free part (D G p = D u)."""
        p = self.poisson(self.div(u, v))
        gu, gv = self.grad(p)
        return u - gu, v - gv, p

    # --- transport (momentum flux form, Fromm reconstruction) ------------------------------------------------------
    def _pad_u(self, u):
        """u with 2 ghost layers in x and y. Box: the normal component odd about the x walls (u[n + k] = -u[n - k]),
        the tangential one mirrored at the y walls (ghost = -value)."""
        if self.periodic:
            return np.pad(u, 2, mode="wrap")
        a = np.pad(u, ((2, 2), (2, 2)))
        a[1, :], a[0, :] = -a[3, :], -a[4, :]                                 # x: u[-1] = -u[1], u[-2] = -u[2]
        a[-2, :], a[-1, :] = -a[-4, :], -a[-5, :]
        a[:, 1], a[:, 0] = -a[:, 2], -a[:, 3]                                 # y: ghost j = -1 -> -u[j=0], -2 -> -u[1]
        a[:, -2], a[:, -1] = -a[:, -3], -a[:, -4]
        if self.lid is not None:                                              # top wall moving: ghost = 2 U - value
            U = np.pad(self.lid, (2, 2))
            a[:, -2], a[:, -1] = 2 * U - a[:, -3], 2 * U - a[:, -4]
        return a

    def _pad_v(self, v):
        if self.periodic:
            return np.pad(v, 2, mode="wrap")
        a = np.pad(v, ((2, 2), (2, 2)))
        a[:, 1], a[:, 0] = -a[:, 3], -a[:, 4]                                 # y: normal, odd about the wall face
        a[:, -2], a[:, -1] = -a[:, -4], -a[:, -5]
        a[1, :], a[0, :] = -a[2, :], -a[3, :]                                 # x: tangential, mirrored
        a[-2, :], a[-1, :] = -a[-3, :], -a[-4, :]
        return a

    @staticmethod
    def _fromm(qm1, q0, q1, q2, F):
        """The value carried through a face between q0 and q1 by the mass flux F (upwind + central gradient x h/2)."""
        return np.where(F > 0, q0 + 0.25 * (q1 - qm1), q1 - 0.25 * (q2 - q0))

    def advect(self, u, v, cu=None, cv=None):
        """The transport increment a(u; carrier) = -[sum_faces F u_hat - u sum_faces F] / h^2 on the dual control
        volumes (design/240 3.2, single phase rho = 1). ``cu, cv``: the carrying face velocities (default u, v)."""
        cu = u if cu is None else cu
        cv = v if cv is None else cv
        h = self.h
        U, V = self._pad_u(u), self._pad_v(v)
        CU, CV = self._pad_u(cu), self._pad_v(cv)
        # u control volume at the x-face (i, j). Padded index: face i -> i + 2, row j -> j + 2.
        nxu, nyu = u.shape
        I = slice(2, 2 + nxu)
        J = slice(2, 2 + nyu)
        sh = lambda A, di, dj: A[2 + di:2 + di + A.shape[0] - 4, 2 + dj:2 + dj + A.shape[1] - 4]  # noqa: E731
        # east face (cell centre between u[i] and u[i+1]): mass flux (cu[i] + cu[i+1]) / 2
        Fe = 0.5 * (sh(CU, 0, 0) + sh(CU, 1, 0))
        Fw = 0.5 * (sh(CU, -1, 0) + sh(CU, 0, 0))
        qe = self._fromm(sh(U, -1, 0), sh(U, 0, 0), sh(U, 1, 0), sh(U, 2, 0), Fe)
        qw = self._fromm(sh(U, -2, 0), sh(U, -1, 0), sh(U, 0, 0), sh(U, 1, 0), Fw)
        # north / south faces (nodes): mass flux = the average of the two v faces beside the node
        CVn, CVs = self._v_at_u_nodes(CV, nxu, nyu)
        qn = self._fromm(sh(U, 0, -1), sh(U, 0, 0), sh(U, 0, 1), sh(U, 0, 2), CVn)
        qs = self._fromm(sh(U, 0, -2), sh(U, 0, -1), sh(U, 0, 0), sh(U, 0, 1), CVs)
        uc = sh(U, 0, 0)
        au = -((Fe * qe - Fw * qw + CVn * qn - CVs * qs) - uc * (Fe - Fw + CVn - CVs)) / h
        # v control volume at the y-face (i, j)
        nxv, nyv = v.shape
        Fn = 0.5 * (sh(CV, 0, 0) + sh(CV, 0, 1))
        Fs = 0.5 * (sh(CV, 0, -1) + sh(CV, 0, 0))
        pn = self._fromm(sh(V, 0, -1), sh(V, 0, 0), sh(V, 0, 1), sh(V, 0, 2), Fn)
        ps = self._fromm(sh(V, 0, -2), sh(V, 0, -1), sh(V, 0, 0), sh(V, 0, 1), Fs)
        CUe, CUw = self._u_at_v_nodes(CU, nxv, nyv)
        pe = self._fromm(sh(V, -1, 0), sh(V, 0, 0), sh(V, 1, 0), sh(V, 2, 0), CUe)
        pw = self._fromm(sh(V, -2, 0), sh(V, -1, 0), sh(V, 0, 0), sh(V, 1, 0), CUw)
        vc = sh(V, 0, 0)
        av = -((CUe * pe - CUw * pw + Fn * pn - Fs * ps) - vc * (CUe - CUw + Fn - Fs)) / h
        if not self.periodic:                                                 # the wall faces are not unknowns
            au[0, :] = au[-1, :] = 0.0
            av[:, 0] = av[:, -1] = 0.0
        return au, av

    def lid_rhs(self):
        """L u = L0 u + lid_rhs: the lid's contribution to the 5-point Laplacian of u (top row), zero elsewhere."""
        bu, bv = self.zeros()
        if self.lid is not None:
            bu[:, -1] = 2.0 * self.lid / self.h ** 2
            bu[0, :] = bu[-1, :] = 0.0
        return bu, bv

    def _v_at_u_nodes(self, CV, nxu, nyu):
        """At the north node of the u-face (i, j), i.e. (i h, (j+1) h): the average of v[i-1, j+1] and v[i, j+1].
        Padded v index: (i + 2, j + 2). Returns (north, south) arrays of the u shape."""
        n = lambda di, dj: CV[2 + di:2 + di + nxu, 2 + dj:2 + dj + nyu]       # noqa: E731
        return 0.5 * (n(-1, 1) + n(0, 1)), 0.5 * (n(-1, 0) + n(0, 0))

    def _u_at_v_nodes(self, CU, nxv, nyv):
        """At the east node of the v-face (i, j), i.e. ((i+1) h, j h): the average of u[i+1, j-1] and u[i+1, j]."""
        n = lambda di, dj: CU[2 + di:2 + di + nxv, 2 + dj:2 + dj + nyv]       # noqa: E731
        return 0.5 * (n(1, -1) + n(1, 0)), 0.5 * (n(0, -1) + n(0, 0))


# ----------------------------------------------------------------------------------------------------------------------
class StageSolver:
    """(U - r)/tau = nu L U - G p + f,  D U = 0, solved exactly in the momentum equation and to the divergence
    tolerance (h max|D U| <= tol)."""

    def __init__(self, grid, nu, tol, maxit=500):
        self.g, self.nu, self.tol, self.maxit = grid, nu, tol, maxit
        self.iterations = []
        self.p_carry = None                               # the carried pressure of split="carry"

    def _Ainv(self, bu, bv, tau):
        return self.g.helmholtz(bu, bv, 1.0 / tau, self.nu)

    def _precond(self, r, tau):
        """-M^{-1} r with M^{-1} = (1/tau) Lp^{-1} - nu I (Cahouet-Chabard), the positive form."""
        z = -(self.g.poisson(r) / tau) + self.nu * (r - r.mean())
        return z - z.mean()

    def solve(self, ru, rv, fu, fv, tau, split=False):
        g = self.g
        bu, bv = ru / tau + fu, rv / tau + fv
        if not g.periodic:
            bu, bv = bu.copy(), bv.copy()
            bu[0, :] = bu[-1, :] = 0.0
            bv[:, 0] = bv[:, -1] = 0.0
        if split == "carry":                              # design/319 B2, D3: one pass with the carried pressure force
            gu, gv = g.grad(self.p_carry) if self.p_carry is not None else g.zeros()
            u, v = self._Ainv(bu - gu, bv - gv, tau)
            u, v, phi = g.project(u, v)
            p = (self.p_carry if self.p_carry is not None else 0.0) + phi / tau
            self.p_carry = p
            self.iterations.append(0)
            return u, v, p
        u, v = self._Ainv(bu, bv, tau)
        if split:                                        # design/319 11.6 K4: one pass, no carried pressure: A^-1 b, project
            u, v, p = g.project(u, v)
            self.iterations.append(0)
            return u, v, p
        # CG on (-S) p = -D u0, S = D A^-1 G (negative semidefinite); u kept as u0 - A^-1 G p
        h = g.h
        r = -g.div(u, v)                                  # residual of (-S) p = -D u0 at p = 0 is -D u0
        r -= r.mean()
        p = np.zeros_like(r)
        z = self._precond(r, tau)
        d = z.copy()
        rz = float((r * z).sum())
        it = 0
        while h * float(np.abs(g.div(u, v)).max()) > self.tol and it < self.maxit:
            gu, gv = g.grad(d)
            wu, wv = self._Ainv(gu, gv, tau)              # A^-1 G d
            Sd = -g.div(wu, wv)                           # (-S) d
            alpha = rz / float((d * Sd).sum())
            p += alpha * d
            u, v = u - alpha * wu, v - alpha * wv
            r -= alpha * Sd
            r -= r.mean()
            z = self._precond(r, tau)
            rz_new = float((r * z).sum())
            d = z + (rz_new / rz) * d
            rz = rz_new
            it += 1
        self.iterations.append(it)
        if it >= self.maxit:
            raise RuntimeError("stage solve did not converge: h max|D U| = %.3e" % (h * np.abs(g.div(u, v)).max()))
        return u, v, p


# ----------------------------------------------------------------------------------------------------------------------
class Integrator:
    """One time step of the schemes of design/319 10.2 / 11.6 on a Grid.

    scheme   'sdirk2'   S1: P (half-step coupled backward Euler with A_c(u^n)) -> T (one transport with U^h) ->
                        C1, C2 (coupled SDIRK2, gamma = 1 - 1/sqrt 2)
             'be'       the correction replaced by one backward Euler stage (P and T as in S1): first order
             'heun'     explicit Heun, each stage followed by the exact projection (K1b of 11.6; record only)
             'euler'    explicit Euler + projection (K2b of 11.6; record only)
             'ssprk32'  SSPRK(3,2) (3 stages, order 2), each stage value projected (K1b of design/319 11.11)
             'euler2'   explicit Euler twice with dt/2, each projected; force at t^n and t^n + dt/2 (K2b of 11.11)
    advect   False: the advection switched off (K1a: a linear Stokes problem; P and T are skipped)
    eps      mix the result with that of the first-order partner per step: (1 - eps) U + eps U_1st (K3a / K3b)
    split    each stage by one pass (Helmholtz, then project), no carried pressure (K4)
    force    f(t) -> (fu, fv) on the faces
    """

    def __init__(self, grid, nu, force, scheme="sdirk2", advect=True, eps=0.0, split=False, tol=1e-12):
        self.g, self.nu, self.force = grid, nu, force
        self.scheme, self.adv, self.eps, self.split = scheme, advect, eps, split
        self.stage = StageSolver(grid, nu, tol)
        self.partner = {"sdirk2": "be", "heun": "euler", "ssprk32": "euler2"}.get(scheme)

    def _zero_walls(self, u, v):
        if not self.g.periodic:
            u[0, :] = u[-1, :] = 0.0
            v[:, 0] = v[:, -1] = 0.0
        return u, v

    def step(self, u, v, t, dt):
        U = self._step(self.scheme, u, v, t, dt)
        if self.eps:
            W = self._step(self.partner, u, v, t, dt)
            U = ((1 - self.eps) * U[0] + self.eps * W[0], (1 - self.eps) * U[1] + self.eps * W[1])
        return U

    def _rhs_explicit(self, u, v, t):
        g = self.g
        au, av = g.advect(u, v) if self.adv else (0.0 * u, 0.0 * v)
        lu, lv = g.lap(u, v)
        fu, fv = self.force(t)
        return self._zero_walls(au + self.nu * lu + fu, av + self.nu * lv + fv)

    def _step(self, scheme, u, v, t, dt):
        g, S = self.g, self.stage
        if scheme == "ssprk32":                                               # 11.11: u1, u2, u^{n+1}, each projected
            h2 = 0.5 * dt
            ku, kv = self._rhs_explicit(u, v, t)
            u1, v1, _ = g.project(u + h2 * ku, v + h2 * kv)
            u1, v1 = self._zero_walls(u1, v1)
            ku, kv = self._rhs_explicit(u1, v1, t + h2)
            u2, v2, _ = g.project(u1 + h2 * ku, v1 + h2 * kv)
            u2, v2 = self._zero_walls(u2, v2)
            ku, kv = self._rhs_explicit(u2, v2, t + dt)
            u3, v3, _ = g.project(u / 3.0 + (2.0 / 3.0) * (u2 + h2 * ku), v / 3.0 + (2.0 / 3.0) * (v2 + h2 * kv))
            return self._zero_walls(u3, v3)
        if scheme == "euler2":
            h2 = 0.5 * dt
            ku, kv = self._rhs_explicit(u, v, t)
            u1, v1, _ = g.project(u + h2 * ku, v + h2 * kv)
            u1, v1 = self._zero_walls(u1, v1)
            ku, kv = self._rhs_explicit(u1, v1, t + h2)
            u2, v2, _ = g.project(u1 + h2 * ku, v1 + h2 * kv)
            return self._zero_walls(u2, v2)
        if scheme in ("heun", "euler"):
            ku, kv = self._rhs_explicit(u, v, t)
            u1, v1, _ = g.project(u + dt * ku, v + dt * kv)
            u1, v1 = self._zero_walls(u1, v1)
            if scheme == "euler":
                return u1, v1
            ku2, kv2 = self._rhs_explicit(u1, v1, t + dt)
            u2, v2, _ = g.project(u + 0.5 * dt * (ku + ku2), v + 0.5 * dt * (kv + kv2))
            return self._zero_walls(u2, v2)
        # implicit: predictor and transport (design/240 3.2)
        if self.adv:
            acu, acv = g.advect(u, v)                                         # A_c(u^n): carried by u^n
            fu, fv = self.force(t + 0.5 * dt)
            Uh, Vh, _ = S.solve(u + 0.5 * dt * acu, v + 0.5 * dt * acv, fu, fv, 0.5 * dt, split=self.split)
            au, av = g.advect(Uh, Vh)                                         # the transport with U^h (one pass)
            au, av = self._zero_walls(au, av)
        else:
            au, av = 0.0 * u, 0.0 * v
        if scheme == "be":
            fu, fv = self.force(t + dt)
            U, V, _ = S.solve(u + dt * au, v + dt * av, fu, fv, dt, split=self.split)
            return U, V
        gd = GAMMA * dt
        fu, fv = self.force(t + gd)
        U1, V1, _ = S.solve(u + gd * au, v + gd * av, fu, fv, gd, split=self.split)
        k1u, k1v = (U1 - u) / gd, (V1 - v) / gd
        fu, fv = self.force(t + dt)
        U2, V2, _ = S.solve(u + (1 - GAMMA) * dt * k1u + gd * au, v + (1 - GAMMA) * dt * k1v + gd * av, fu, fv, gd,
                            split=self.split)
        return U2, V2
