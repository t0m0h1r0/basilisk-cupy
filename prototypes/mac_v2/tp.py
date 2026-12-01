"""#319 V-2 (design/319 section 12.2): the fixed-MAC prototype for two phases with the interface parallel to the
grid faces (layers y = const), OUTSIDE the library. numpy, CPU.

State: face-normal velocities q (T = I); cell masses from the UNCLIPPED volume fraction f (phase 1: f = 1); dual
(face) masses arithmetic, m_F = (m_L + m_R) / 2. The same masses for the transport, the velocity and the projection.

Grid: x periodic; y periodic ("periodic") or no-slip walls ("walls", tangential wall velocities ub, ut).
  u (n, n) at (i h, (j + 1/2) h); v (n, n) periodic or (n, n + 1) with walls (v[:, 0] = v[:, n] = 0).
Viscosity: the stress form. Cell (normal stress) viscosity: arithmetic in f. Node (shear) viscosity: "harmonic_line"
(the main form, design/319 3.5: the harmonic mean with the phase fraction on the segment between the two velocity
points, from the plane-layer reconstruction) or "arithmetic_cell" (the recorded variant: arithmetic in the mean of the
four cells' f).
Solvers (design/319 12.2: the same kind of iterative solvers as the current method; no direct separable solve):
  projection  D (V / m_F) G phi = D U*  by the library's multigrid Poisson solver (basilisk_cupy.linear.poisson,
              coefficient 1 / rho_F); iterations recorded
  stage       (M / tau - K) U + V G p = rhs, D U = 0: conjugate gradients on the pressure Schur complement, each
              application solving (M / tau - K) by preconditioned conjugate gradients (diagonal), the Schur
              complement preconditioned by the multigrid Poisson solve with the coefficient tau / rho_F
              (Cahouet-Chabard's limit for a dominant mass term); outer / inner iterations recorded
"""

from __future__ import annotations

import math

import numpy as np

GAMMA = 1.0 - 1.0 / math.sqrt(2.0)


class TwoPhaseGrid:
    def __init__(self, n, ybc="periodic", rho=(1.0, 1.0), mu=(1.0, 1.0), wall_u=(0.0, 0.0), shear="harmonic_line"):
        self.n, self.h = n, 1.0 / n
        self.ybc = ybc
        self.rho1, self.rho2 = map(float, rho)
        self.mu1, self.mu2 = map(float, mu)
        self.ub, self.ut = map(float, wall_u)
        self.shear = shear
        self.V = self.h ** 2
        self.stats = {"poisson_calls": 0, "poisson_iterations": 0, "stage_outer": [], "stage_inner": [],
                      "poisson_seconds": 0.0, "inner_seconds": 0.0}           # 12.13 (6): times by solver kind
        self._lib = None

    @property
    def walls(self):
        return self.ybc == "walls"

    # ---------------------------------------------------------------------------------------------------------------
    def zeros(self):
        n = self.n
        return np.zeros((n, n)), (np.zeros((n, n + 1)) if self.walls else np.zeros((n, n)))

    def zero_walls(self, u, v):
        if self.walls:
            v[:, 0] = v[:, -1] = 0.0
        return u, v

    def cell_mass(self, f):
        return (f * self.rho1 + (1.0 - f) * self.rho2) * self.V

    def face_mass(self, f):
        mc = self.cell_mass(f)
        mu = 0.5 * (mc + np.roll(mc, 1, 0))
        if self.walls:
            mv = np.ones((self.n, self.n + 1)) * self.V                 # wall faces: not unknowns (1 avoids 0 / 0)
            mv[:, 1:-1] = 0.5 * (mc[:, 1:] + mc[:, :-1])
        else:
            mv = 0.5 * (mc + np.roll(mc, 1, 1))
        return mu, mv

    # --- D, G ------------------------------------------------------------------------------------------------------
    def div(self, u, v):
        h = self.h
        dx = np.roll(u, -1, 0) - u
        dy = (v[:, 1:] - v[:, :-1]) if self.walls else (np.roll(v, -1, 1) - v)
        return (dx + dy) / h

    def grad(self, p):
        h = self.h
        gu = (p - np.roll(p, 1, 0)) / h
        if self.walls:
            gv = np.zeros((self.n, self.n + 1))
            gv[:, 1:-1] = (p[:, 1:] - p[:, :-1]) / h
        else:
            gv = (p - np.roll(p, 1, 1)) / h
        return gu, gv

    # --- viscosity (stress form) ------------------------------------------------------------------------------------
    def _heavy_side_below(self, f):
        """Per cell: the heavy phase (f = 1) lies below in the plane-layer reconstruction (from the column)."""
        if self.walls:
            fu = np.concatenate([f[:, 1:], f[:, -1:]], axis=1)
            fd = np.concatenate([f[:, :1], f[:, :-1]], axis=1)
        else:
            fu, fd = np.roll(f, -1, 1), np.roll(f, 1, 1)
        return fd >= fu

    def _half_fractions(self, f):
        """Heavy fraction of the lower and the upper half of each cell (plane layer of thickness f h)."""
        below = self._heavy_side_below(f)
        lo_b, up_b = np.clip(2 * f, 0, 1), np.clip(2 * f - 1, 0, 1)            # heavy at the bottom
        lo_t, up_t = np.clip(2 * f - 1, 0, 1), np.clip(2 * f, 0, 1)            # heavy at the top
        return np.where(below, lo_b, lo_t), np.where(below, up_b, up_t)

    def viscosities(self, f):
        """(mu at the cells, mu at the nodes (n, n) periodic or (n, n + 1) with walls; node (i, j) at (i h, j h))."""
        mc = f * self.mu1 + (1 - f) * self.mu2
        n = self.n
        if self.shear == "harmonic_line":
            lo, up = self._half_fractions(f)
            # the segment between u[., j - 1] and u[., j] at x = i h: the upper half of cell j - 1 and the lower half
            # of cell j, averaged over the two columns i - 1, i beside the line x = i h
            if self.walls:
                th = np.zeros((n, n + 1))
                th[:, 1:-1] = 0.5 * (up[:, :-1] + lo[:, 1:])
                th[:, 0], th[:, -1] = lo[:, 0], up[:, -1]                      # wall nodes: the half next to the wall
            else:
                th = 0.5 * (np.roll(up, 1, 1) + lo)
            th = 0.5 * (th + np.roll(th, 1, 0))
            with np.errstate(divide="ignore", invalid="ignore"):
                mn = 1.0 / (th / self.mu1 + (1 - th) / self.mu2) if self.mu1 > 0 and self.mu2 > 0 else \
                    np.zeros_like(th)
        else:                                                                  # "arithmetic_cell" (recorded variant)
            if self.walls:
                fp = np.concatenate([f[:, :1], f, f[:, -1:]], axis=1)
                c4 = 0.25 * (fp[:, :-1] + fp[:, 1:] + np.roll(fp[:, :-1], 1, 0) + np.roll(fp[:, 1:], 1, 0))
            else:
                c4 = 0.25 * (f + np.roll(f, 1, 1) + np.roll(f, 1, 0) + np.roll(np.roll(f, 1, 1), 1, 0))
            mn = c4 * self.mu1 + (1 - c4) * self.mu2
        return mc, mn

    def visc(self, u, v, mu_c, mu_n, walls_on=True):
        """The viscous force per face (V x the divergence of the stress). walls_on: include the wall velocities."""
        h, n = self.h, self.n
        sxx = 2 * mu_c * (np.roll(u, -1, 0) - u) / h                          # cells
        fu = (sxx - np.roll(sxx, 1, 0)) / h
        if self.walls:
            ub, ut = (self.ub, self.ut) if walls_on else (0.0, 0.0)
            ug = np.concatenate([(2 * ub - u[:, :1]), u, (2 * ut - u[:, -1:])], axis=1)   # ghosts (n, n + 2)
            duy = (ug[:, 1:] - ug[:, :-1]) / h                                 # nodes j = 0..n
            dvx = (v - np.roll(v, 1, 0)) / h                                   # (n, n + 1)
            sxy = mu_n * (duy + dvx)
            fu = fu + (sxy[:, 1:] - sxy[:, :-1]) / h
            syy = 2 * mu_c * (v[:, 1:] - v[:, :-1]) / h                         # cells
            fv = np.zeros_like(v)
            fv[:, 1:-1] = (syy[:, 1:] - syy[:, :-1]) / h + (np.roll(sxy, -1, 0) - sxy)[:, 1:-1] / h
        else:
            duy = (u - np.roll(u, 1, 1)) / h
            dvx = (v - np.roll(v, 1, 0)) / h
            sxy = mu_n * (duy + dvx)
            fu = fu + (np.roll(sxy, -1, 1) - sxy) / h
            syy = 2 * mu_c * (np.roll(v, -1, 1) - v) / h
            fv = (syy - np.roll(syy, 1, 1)) / h + (np.roll(sxy, -1, 0) - sxy) / h
        return fu * self.V, fv * self.V

    # --- the library multigrid Poisson solve ------------------------------------------------------------------------
    def _library(self):
        if self._lib is None:
            from basilisk_cupy import CartesianGrid, CellField
            from basilisk_cupy.boundary import BoundaryConditions, Neumann, Periodic

            g = CartesianGrid((self.n, self.n))
            bc = BoundaryConditions()
            for side in (0, 1):
                bc.set((0, side), Periodic())
                bc.set((1, side), Neumann(0.0) if self.walls else Periodic())
            self._lib = (g, bc, CellField)
        return self._lib

    def poisson(self, coef_u, coef_v, rhs, tol):
        """D (coef G) phi = rhs, mean of phi 0. coef on the faces (u, v shapes). Returns phi."""
        from basilisk_cupy.fields import FaceField
        from basilisk_cupy.linear.poisson import poisson as lib_poisson

        g, bc, CellField = self._library()
        n = self.n
        a0 = np.empty((n + 1, n))
        a0[:n], a0[n] = coef_u, coef_u[0]
        if self.walls:
            a1 = coef_v.copy()
        else:
            a1 = np.empty((n, n + 1))
            a1[:, :n], a1[:, n] = coef_v, coef_v[:, 0]
        alpha = FaceField(g, [a0, a1])
        phi = CellField.from_interior(g, np.zeros((n, n)), bc)
        b = rhs - rhs.mean()
        import time as _t
        t0 = _t.time()
        st = lib_poisson(phi, b, alpha, tolerance=tol)
        self.stats["poisson_seconds"] += _t.time() - t0
        self.stats["poisson_calls"] += 1
        self.stats["poisson_iterations"] += int(st.i)
        out = np.array(phi.interior)
        return out - out.mean()

    def project(self, u, v, f, tol):
        """The exact projection in the metric diag(m_F): U = U* - (V / m_F) G phi, D U = 0 (to the tolerance)."""
        mu_, mv = self.face_mass(f)
        cu, cv = self.V / mu_, self.V / mv
        phi = self.poisson(cu, cv, self.div(u, v), tol)
        gu, gv = self.grad(phi)
        u2, v2 = u - cu * gu, v - cv * gv
        return self.zero_walls(u2, v2) + (phi,)


class StageSolver:
    """(M / tau) (U - r) = K U + V F - V G p (+ the wall term),  D U = 0."""

    def __init__(self, grid: TwoPhaseGrid, tol, inner_rtol=1e-13, maxit=400, maxinner=5000):
        self.g, self.tol, self.inner_rtol, self.maxit, self.maxinner = grid, tol, inner_rtol, maxit, maxinner

    def _apply_A(self, u, v, mu_, mv, mu_c, mu_n, tau):
        ku, kv = self.g.visc(u, v, mu_c, mu_n, walls_on=False)
        au, av = mu_ / tau * u - ku, mv / tau * v - kv
        return self.g.zero_walls(au, av)

    def _diag_A(self, mu_, mv, mu_c, mu_n, tau):
        """The diagonal of A (for the preconditioner), from the stencil weights."""
        g, h = self.g, self.g.h
        V = g.V
        # u: 2 mu_c (left and right cells) / h^2 + mu_n (the two nodes) / h^2
        du = mu_ / tau + V * (2 * mu_c + 2 * np.roll(mu_c, 1, 0)) / h ** 2
        if g.walls:
            mn = mu_n
            du = du + V * (mn[:, 1:] + mn[:, :-1]) / h ** 2
            du[:, 0] += V * mn[:, 0] / h ** 2                                   # the wall ghost -u
            du[:, -1] += V * mn[:, -1] / h ** 2
            dv = mv / tau + 0.0
            dv[:, 1:-1] += V * (2 * mu_c[:, 1:] + 2 * mu_c[:, :-1]) / h ** 2 + V * (
                np.roll(mn, -1, 0) + mn)[:, 1:-1] / h ** 2
        else:
            du = du + V * (np.roll(mu_n, -1, 1) + mu_n) / h ** 2
            dv = mv / tau + V * (2 * mu_c + 2 * np.roll(mu_c, 1, 1)) / h ** 2 + V * (np.roll(mu_n, -1, 0) + mu_n) / h ** 2
        return du, dv

    def _solve_A(self, bu, bv, x0, mu_, mv, mu_c, mu_n, tau, diag):
        """A x = b by preconditioned (diagonal) conjugate gradients; A is SPD."""
        import time as _t
        t_in = _t.time()
        g = self.g
        bu, bv = g.zero_walls(bu.copy(), bv.copy())
        xu, xv = (np.zeros_like(bu), np.zeros_like(bv)) if x0 is None else (x0[0].copy(), x0[1].copy())
        au, av = self._apply_A(xu, xv, mu_, mv, mu_c, mu_n, tau)
        ru, rv = g.zero_walls(bu - au, bv - av)
        du, dv = diag
        zu, zv = g.zero_walls(ru / du, rv / dv)
        pu, pv = zu.copy(), zv.copy()
        rz = float((ru * zu).sum() + (rv * zv).sum())
        bn = math.sqrt(float((bu ** 2).sum() + (bv ** 2).sum())) or 1.0
        it = 0
        while math.sqrt(float((ru ** 2).sum() + (rv ** 2).sum())) > self.inner_rtol * bn and it < self.maxinner:
            qu, qv = self._apply_A(pu, pv, mu_, mv, mu_c, mu_n, tau)
            alpha = rz / float((pu * qu).sum() + (pv * qv).sum())
            xu, xv = xu + alpha * pu, xv + alpha * pv
            ru, rv = ru - alpha * qu, rv - alpha * qv
            zu, zv = g.zero_walls(ru / du, rv / dv)
            rz2 = float((ru * zu).sum() + (rv * zv).sum())
            pu, pv = zu + (rz2 / rz) * pu, zv + (rz2 / rz) * pv
            rz = rz2
            it += 1
        if it >= self.maxinner:
            raise RuntimeError("inner viscous solve did not converge")
        self._inner += it
        g.stats["inner_seconds"] += _t.time() - t_in
        return xu, xv

    def solve(self, ru, rv, f, tau, force_u=None, force_v=None, uref=1.0, explicit_force=False):
        """One coupled stage on the configuration f (masses, viscosities). Returns U, V, p."""
        g = self.g
        mu_, mv = g.face_mass(f)
        mu_c, mu_n = g.viscosities(f)
        diag = self._diag_A(mu_, mv, mu_c, mu_n, tau)
        self._inner = 0
        V = g.V
        fu = np.zeros_like(ru) if force_u is None else force_u
        fv = np.zeros_like(rv) if force_v is None else force_v
        wu, wv = g.visc(np.zeros_like(ru), np.zeros_like(rv), mu_c, mu_n, walls_on=True)   # the wall term (affine)
        if explicit_force:                       # design/319 12.6 Q3 (b): the force outside the coupled stage
            bu, bv = mu_ / tau * ru + wu, mv / tau * rv + wv
        else:
            bu, bv = mu_ / tau * ru + V * fu + wu, mv / tau * rv + V * fv + wv
        u, v = self._solve_A(bu, bv, (ru, rv), mu_, mv, mu_c, mu_n, tau, diag)
        cu, cv = tau * V / mu_, tau * V / mv                                     # preconditioner coefficient
        r = -g.div(u, v)
        r -= r.mean()
        p = np.zeros_like(r)
        out = 0
        self._mu_c = mu_c
        z = self._prec(cu, cv, r)
        d = z.copy()
        rz = float((r * z).sum())
        while g.h * float(np.abs(g.div(u, v)).max()) > self.tol * uref and out < self.maxit:
            gu, gv = g.grad(d)
            wu2, wv2 = self._solve_A(V * gu, V * gv, None, mu_, mv, mu_c, mu_n, tau, diag)
            Sd = -g.div(wu2, wv2)
            den = float((d * Sd).sum())
            if not (np.isfinite(den) and den != 0.0):          # a breakdown (e.g. a diverging state): a solver failure
                raise RuntimeError("stage solve broke down (d.Sd = %r)" % den)
            alpha = rz / den
            p += alpha * d
            u, v = u - alpha * wu2, v - alpha * wv2
            r -= alpha * Sd
            r -= r.mean()
            z = self._prec(cu, cv, r)
            rz2 = float((r * z).sum())
            d = z + (rz2 / rz) * d
            rz = rz2
            out += 1
        g.stats["stage_outer"].append(out)
        g.stats["stage_inner"].append(self._inner)
        if out >= self.maxit:
            raise RuntimeError("stage solve did not converge: h max|D U| = %.3e" % (g.h * np.abs(g.div(u, v)).max()))
        u, v = g.zero_walls(u, v)
        if explicit_force:                       # Q3 (b): add tau F / rho_F after the stage, then project again
            u, v = u + tau * fu * V / mu_, v + tau * fv * V / mv
            u, v, _ = g.project(u, v, f, self.tol * uref / g.h)
        return u, v, p

    def _prec(self, cu, cv, r):
        """z ~ (-S)^-1 r, Cahouet-Chabard with variable coefficients: -(D (tau / rho_F) G)^-1 r + mu_cell r (the
        multigrid Poisson solve for the mass part, the cell viscosity for the viscous part)."""
        z = self.g.poisson(cu, cv, -r, 1e-6 * max(float(np.abs(r).max()), 1e-300)) + self._mu_c * r
        return z - z.mean()
