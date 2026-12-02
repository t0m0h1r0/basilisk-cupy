"""#319 V-3 (design/319 17.2): the fixed-MAC two-phase prototype on a grid whose axes are each periodic or bounded by
slip walls (the closed box of R5 / Y2: walls on all four sides), OUTSIDE the library.

The same discretisation as V-2 (prototypes.mac_v2): face-normal velocities, the cell masses from the unclipped
fraction, the dual masses arithmetic (m_F = (m_L + m_R) / 2), the exact projection in diag(m_F) by the library's
multigrid Poisson solver, S1 with the force in the coupled stage, the VOF by direction-split sweeps with the PLIC
phase flux (transport3) and the Weymouth-Yue correction, the momentum flux form on the dual volumes with the donor
value and the correction at the start of the step. Written axis-generically (an array oriented with the sweep axis
first; the y operations transpose), so that walls can stand on x as well as on y.

Shapes: u (n + 1, n) with x walls (u[0] = u[n] = 0) or (n, n) periodic in x; v (n, n + 1) with y walls or (n, n).
Walls are slip walls: the normal velocity 0, no tangential condition (no viscosity: Y2 has none; a viscous box is not
built -- ``visc`` raises unless both viscosities are 0).
"""

from __future__ import annotations

import time as _t

import numpy as np

from basilisk_cupy.interface.fractions import reconstruction
from basilisk_cupy.interface.geometry import rectangle_fraction
from prototypes.mac_v2.tp import GAMMA, StageSolver


# --- axis-0 helpers (``per``: the axis is periodic) -------------------------------------------------------------------
def fdiff(F, per):
    """Face values -> cell differences F[k + 1] - F[k] along axis 0."""
    return np.roll(F, -1, 0) - F if per else F[1:] - F[:-1]


def c2f(C, per):
    """Cell values -> face averages along axis 0 (walls: the two wall faces 0)."""
    if per:
        return 0.5 * (C + np.roll(C, 1, 0))
    out = np.zeros((C.shape[0] + 1,) + C.shape[1:])
    out[1:-1] = 0.5 * (C[1:] + C[:-1])
    return out


def f2c(F, per):
    """Face values -> cell averages along axis 0."""
    return 0.5 * (F + np.roll(F, -1, 0)) if per else 0.5 * (F[:-1] + F[1:])


def _left_right(C, per):
    """Per face along axis 0: the cell values on its left (k - 1) and right (k) (walls: 0 outside)."""
    if per:
        return np.roll(C, 1, 0), C
    z = np.zeros((1,) + C.shape[1:])
    return np.concatenate([z, C], 0), np.concatenate([C, z], 0)


class Grid3:
    def __init__(self, n, px=True, py=True, rho=(1.0, 1.0), mu=(0.0, 0.0)):
        self.n, self.h = n, 1.0 / n
        self.px, self.py = bool(px), bool(py)
        self.rho1, self.rho2 = map(float, rho)
        self.mu1, self.mu2 = map(float, mu)
        self.V = self.h ** 2
        self.walls = not self.py                     # StageSolver's flag (only its viscous branches read it)
        self.stats = {"poisson_calls": 0, "poisson_iterations": 0, "stage_outer": [], "stage_inner": [],
                      "poisson_seconds": 0.0, "inner_seconds": 0.0}
        self._lib = None

    # --- shapes, walls, masses ---------------------------------------------------------------------------------------
    def zeros(self):
        n = self.n
        return np.zeros((n if self.px else n + 1, n)), np.zeros((n, n if self.py else n + 1))

    def zero_walls(self, u, v):
        if not self.px:
            u[0] = u[-1] = 0.0
        if not self.py:
            v[:, 0] = v[:, -1] = 0.0
        return u, v

    def cell_mass(self, f):
        return (f * self.rho1 + (1.0 - f) * self.rho2) * self.V

    def face_mass(self, f):
        mc = self.cell_mass(f)
        mu = c2f(mc, self.px)
        mv = c2f(mc.T, self.py).T
        if not self.px:
            mu[0] = mu[-1] = self.V                  # wall faces: not unknowns (V avoids 0 / 0)
        if not self.py:
            mv[:, 0] = mv[:, -1] = self.V
        return mu, mv

    # --- D, G ----------------------------------------------------------------------------------------------------------
    def div(self, u, v):
        return (fdiff(u, self.px) + fdiff(v.T, self.py).T) / self.h

    def grad(self, p):
        def g0(q, per):
            if per:
                return (q - np.roll(q, 1, 0)) / self.h
            out = np.zeros((q.shape[0] + 1,) + q.shape[1:])
            out[1:-1] = (q[1:] - q[:-1]) / self.h
            return out
        return g0(p, self.px), g0(p.T, self.py).T

    # --- viscosity: none in the box -----------------------------------------------------------------------------------
    def viscosities(self, f):
        if self.mu1 or self.mu2:
            raise NotImplementedError("the viscous box is not built (Y2 has no viscosity)")
        return np.zeros((self.n, self.n)), np.zeros((self.n + 1, self.n + 1))

    def visc(self, u, v, mu_c, mu_n, walls_on=True):
        if self.mu1 or self.mu2:
            raise NotImplementedError("the viscous box is not built (Y2 has no viscosity)")
        return np.zeros_like(u), np.zeros_like(v)

    # --- the library multigrid Poisson solve --------------------------------------------------------------------------
    def _library(self):
        if self._lib is None:
            from basilisk_cupy import CartesianGrid, CellField
            from basilisk_cupy.boundary import BoundaryConditions, Neumann, Periodic

            g = CartesianGrid((self.n, self.n))
            bc = BoundaryConditions()
            for ax, per in ((0, self.px), (1, self.py)):
                for side in (0, 1):
                    bc.set((ax, side), Periodic() if per else Neumann(0.0))
            self._lib = (g, bc, CellField)
        return self._lib

    def poisson(self, coef_u, coef_v, rhs, tol):
        from basilisk_cupy.fields import FaceField
        from basilisk_cupy.linear.poisson import poisson as lib_poisson

        g, bc, CellField = self._library()
        n = self.n
        if self.px:
            a0 = np.empty((n + 1, n))
            a0[:n], a0[n] = coef_u, coef_u[0]
        else:
            a0 = coef_u.copy()
            a0[0] = a0[-1] = 0.0                     # no flux through the walls
        if self.py:
            a1 = np.empty((n, n + 1))
            a1[:, :n], a1[:, n] = coef_v, coef_v[:, 0]
        else:
            a1 = coef_v.copy()
            a1[:, 0] = a1[:, -1] = 0.0
        alpha = FaceField(g, [a0, a1])
        phi = CellField.from_interior(g, np.zeros((n, n)), bc)
        b = rhs - rhs.mean()
        t0 = _t.time()
        st = lib_poisson(phi, b, alpha, tolerance=tol)
        self.stats["poisson_seconds"] += _t.time() - t0
        self.stats["poisson_calls"] += 1
        self.stats["poisson_iterations"] += int(st.i)
        out = np.array(phi.interior)
        return out - out.mean()

    def project(self, u, v, f, tol):
        mu_, mv = self.face_mass(f)
        cu, cv = self.V / mu_, self.V / mv
        phi = self.poisson(cu, cv, self.div(u, v), tol)
        gu, gv = self.grad(phi)
        u2, v2 = u - cu * gu, v - cv * gv
        return self.zero_walls(u2, v2) + (phi,)


class StageSolver3(StageSolver):
    """V-2's coupled stage; with no viscosity the momentum operator is the mass matrix / tau."""

    def _diag_A(self, mu_, mv, mu_c, mu_n, tau):
        return mu_ / tau, mv / tau


# --- the PLIC phase flux on either axis ------------------------------------------------------------------------------
def plic(g, f):
    a = np.clip(f, 0.0, 1.0)
    a = np.pad(a, ((1, 1), (0, 0)), mode="wrap" if g.px else "edge")
    a = np.pad(a, ((0, 0), (1, 1)), mode="wrap" if g.py else "edge")
    return reconstruction(a)


def phase_flux(g, f, vel, dt, axis, rec=None):
    """The f = 1 phase volume through the faces of ``axis`` in dt (the swept slab of the upwind cell cut by its PLIC
    line; the library's vof.h expression)."""
    nx, ny, al = rec if rec is not None else plic(g, f)
    fc = np.clip(f, 0.0, 1.0)
    if axis == 0:
        per, nn, nt, al_, fo, ve = g.px, nx, ny, al, fc, vel
    else:
        per, nn, nt, al_, fo, ve = g.py, ny.T, nx.T, al.T, fc.T, vel.T
    un = ve * dt / g.h
    s = np.where(un > 0.0, 1.0, -1.0)

    def upwind(a):
        left, right = _left_right(a, per)
        return np.where(s > 0.0, left, right)
    cu = upwind(fo)
    a_n, a_t, a_al = upwind(nn), upwind(nt), upwind(al_)
    frac = rectangle_fraction(-s * a_n, a_t, a_al, -0.5, -0.5, s * un - 0.5, 0.5)
    cf = np.where((cu <= 0.0) | (cu >= 1.0), cu, frac)
    phi = cf * ve * dt * g.h
    if not per:
        phi[0] = phi[-1] = 0.0
    return phi if axis == 0 else phi.T


# --- the sweep, oriented with the sweep axis first --------------------------------------------------------------------
def _sweep0(f, pa, pb, ua, ub, ua0, ub0, cel, phi, dt, c, pa_per, pb_per, r1, r2, h, V, ka=None):
    """ka (#449): None (the donor value) or (ima, imb, stats): the interior masks of the pa / pb control volumes in
    this orientation (K-A, prototypes.mac_v3.ka)."""
    Phi = cel * dt * h
    if not pa_per:
        Phi[0] = Phi[-1] = 0.0
    dPhi, dphi = fdiff(Phi, pa_per), fdiff(phi, pa_per)
    f2 = f - dphi / V + c * dPhi / V                                     # Weymouth-Yue
    M = r1 * phi + r2 * (Phi - phi)
    Kc = (r1 * c + r2 * (1 - c)) * dPhi
    # the duals of the sweep-direction velocities (faces of axis 0): fluxes at the cell centres
    Mc = f2c(M, pa_per)
    if ka is None:
        lf, rf = (ua, np.roll(ua, -1, 0)) if pa_per else (ua[:-1], ua[1:])
        Fu = Mc * np.where(Mc > 0, lf, rf)
    else:
        from prototypes.mac_v3.ka import carry
        Fu = Mc * carry(ua, ka[0], Mc, f2c(Phi, pa_per), h, pa_per, "centre", stats=ka[2])
    Ku = c2f(Kc, pa_per)
    if pa_per:
        dF = Fu - np.roll(Fu, 1, 0)
        out_u = np.maximum(Mc, 0) + np.maximum(-np.roll(Mc, 1, 0), 0)
    else:
        dF = np.zeros_like(pa)
        dF[1:-1] = Fu[1:] - Fu[:-1]
        out_u = np.zeros_like(pa)
        out_u[1:-1] = np.maximum(Mc[1:], 0) + np.maximum(-Mc[:-1], 0)
    pa = pa - dF + Ku * ua0
    # the duals of the other velocities (faces of axis 1): fluxes through the axis-0 faces, averaged along axis 1
    Mv = c2f(M.T, pb_per).T
    Kv = c2f(Kc.T, pb_per).T
    if ka is None:
        left, right = _left_right(ub, pa_per)
        Fv = Mv * np.where(Mv > 0, left, right)
    else:
        from prototypes.mac_v3.ka import carry
        Fv = Mv * carry(ub, ka[1], Mv, c2f(Phi.T, pb_per).T, h, pa_per, "face", stats=ka[2])
    pb = pb - fdiff(Fv, pa_per) + Kv * ub0
    out_v = (np.maximum(np.roll(Mv, -1, 0), 0) + np.maximum(-Mv, 0)) if pa_per else \
        (np.maximum(Mv[1:], 0) + np.maximum(-Mv[:-1], 0))
    return f2, pa, pb, (out_u, out_v), (Ku, Kv)


class Transport3Box:
    """V-2's transport (prototypes.mac_v2.transport.Transport) on Grid3: either axis periodic or walled."""

    def __init__(self, g, carry="donor"):
        self.g = g
        self.order = 0
        self.records = []
        self.carry = carry                       # "donor" (the default, unchanged) or "KA" (#449)
        self._prev_masks = None

    def step(self, f, u, v, cu, cv, dt):
        g = self.g
        mu0, mv0 = g.face_mass(f)
        pu, pv = mu0 * u, mv0 * v
        c = (f > 0.5).astype(float)
        kax = kay = None
        if self.carry == "KA":                   # the sets from f^n only, kept for both sweeps (design/180 2.3)
            from prototypes.mac_v3.ka import cv_masks, uniform_cells
            mu_m, mv_m = cv_masks(uniform_cells(f, g.rho1, g.rho2, g.px, g.py), g.px, g.py)
            stats = {}
            kax, kay = (mu_m, mv_m, stats), (mv_m.T, mu_m.T, stats)
        u0, v0 = u.copy(), v.copy()
        sweeps = ("x", "y") if self.order % 2 == 0 else ("y", "x")
        self.order += 1
        rec = {"margin_min": np.inf}
        for k, d in enumerate(sweeps):
            m0 = g.face_mass(f)
            if d == "x":
                phi = phase_flux(g, f, cu, dt, 0)
                f, pu, pv, out, K = _sweep0(f, pu, pv, u, v, u0, v0, cu, phi, dt, c, g.px, g.py, g.rho1, g.rho2,
                                            g.h, g.V, ka=kax)
                outu, outv = out
                Ku, Kv = K
            else:
                phi = phase_flux(g, f, cv, dt, 1)
                fT, pvT, puT, out, K = _sweep0(f.T, pv.T, pu.T, v.T, u.T, v0.T, u0.T, cv.T, phi.T, dt, c.T, g.py,
                                               g.px, g.rho1, g.rho2, g.h, g.V, ka=kay)
                f, pv, pu = fT.T, pvT.T, puT.T
                outu, outv = out[1].T, out[0].T
                Ku, Kv = K[1].T, K[0].T
            mu_, mv = g.face_mass(f)
            mu_i = slice(None) if g.px else slice(1, -1)
            mv_i = slice(None) if g.py else slice(1, -1)
            mg_u = ((m0[0] - outu + np.minimum(Ku, 0)) / m0[0])[mu_i]
            mg_v = ((m0[1] - outv + np.minimum(Kv, 0)) / m0[1])[:, mv_i]
            rec["margin_min"] = min(rec["margin_min"], float(min(mg_u.min(), mg_v.min())))
            if k == 0:
                first = (outu, outv, Ku, Kv, m0, (mu_, mv))
            else:
                o1u, o1v, K1u, K1v, m00, m1 = first
                W = [m00[0] - o1u - outu * (m00[0] - o1u + K1u) / m1[0],
                     m00[1] - o1v - outv * (m00[1] - o1v + K1v) / m1[1]]
                rec["W_min"] = float(min((W[0] / m00[0])[mu_i].min(), (W[1] / m00[1])[:, mv_i].min()))
            u, v = g.zero_walls(pu / mu_, pv / mv)
        if self.carry == "KA":                   # C's minors 2, 3 on #449: the interior share and the switches
            rec["interior_fraction"] = kax[2].get("interior", 0) / max(kax[2].get("faces", 1), 1)
            cur = (mu_m, mv_m)
            rec["switched"] = (0 if self._prev_masks is None else
                               int((cur[0] != self._prev_masks[0]).sum() + (cur[1] != self._prev_masks[1]).sum()))
            self._prev_masks = cur
        self.records.append(rec)
        return f, u, v


def face_fraction3(g, f, vel, axis, rec=None):
    """c_f (prototypes.mac_v3.advect3): the upwind cell's PLIC phase fraction on the face, on Grid3."""
    from prototypes.mac_v3.advect3 import _edge_fraction

    nx, ny, al = rec if rec is not None else plic(g, f)
    fc = np.clip(f, 0.0, 1.0)
    if axis == 0:
        per, nn, nt, al_, fo, ve = g.px, nx, ny, al, fc, vel
    else:
        per, nn, nt, al_, fo, ve = g.py, ny.T, nx.T, al.T, fc.T, vel.T
    s = np.where(ve > 0.0, 1.0, -1.0)

    def upwind(a):
        left, right = _left_right(a, per)
        return np.where(s > 0.0, left, right)
    cu = upwind(fo)
    cf = np.where((cu <= 0.0) | (cu >= 1.0), cu, _edge_fraction(-s * upwind(nn), upwind(nt), upwind(al_)))
    return cf if axis == 0 else cf.T


def advect_rate3(g, f, u, v, consistent=True, carry="donor"):
    """The predictor's advection on Grid3: A_T (PR #417, F's decision 1: the face density from the upwind cell's PLIC
    fraction on the face, consistent with T) or, consistent=False, V-2's A_c (the arithmetic face density)."""
    mu_, mv = g.face_mass(f)
    if consistent:
        rec = plic(g, f)
        cfx, cfy = face_fraction3(g, f, u, 0, rec), face_fraction3(g, f, v, 1, rec)
        Mx = (g.rho1 * cfx + g.rho2 * (1 - cfx)) * u * g.h
        My = (g.rho1 * cfy + g.rho2 * (1 - cfy)) * v * g.h
    else:
        rc = g.rho1 * f + g.rho2 * (1 - f)
        Mx = c2f(rc, g.px) * u * g.h
        My = (c2f(rc.T, g.py).T) * v * g.h
    if not g.px:
        Mx[0] = Mx[-1] = 0.0
    if not g.py:
        My[:, 0] = My[:, -1] = 0.0
    if carry == "KA":                            # #449: the predictor's K-A rate (C = 0, the same sets from f)
        from prototypes.mac_v3.ka import carry as ka_carry
        from prototypes.mac_v3.ka import cv_masks, uniform_cells
        mu_m, mv_m = cv_masks(uniform_cells(f, g.rho1, g.rho2, g.px, g.py), g.px, g.py)

    def one(M, ua, ub, pa_per, pb_per, ima=None, imb=None):
        Mc = f2c(M, pa_per)
        if carry == "KA":
            Fu = Mc * ka_carry(ua, ima, Mc, None, g.h, pa_per, "centre", rate=True)
        else:
            lf, rf = (ua, np.roll(ua, -1, 0)) if pa_per else (ua[:-1], ua[1:])
            Fu = Mc * np.where(Mc > 0, lf, rf)
        if pa_per:
            sa = -(Fu - np.roll(Fu, 1, 0)) + ua * (Mc - np.roll(Mc, 1, 0))
        else:
            sa = np.zeros_like(ua)
            sa[1:-1] = -(Fu[1:] - Fu[:-1]) + ua[1:-1] * (Mc[1:] - Mc[:-1])
        Mv = c2f(M.T, pb_per).T
        if carry == "KA":
            Fv = Mv * ka_carry(ub, imb, Mv, None, g.h, pa_per, "face", rate=True)
        else:
            left, right = _left_right(ub, pa_per)
            Fv = Mv * np.where(Mv > 0, left, right)
        sb = -fdiff(Fv, pa_per) + ub * fdiff(Mv, pa_per)
        return sa, sb
    if carry == "KA":
        sux, svx = one(Mx, u, v, g.px, g.py, mu_m, mv_m)
        svy, suy = one(My.T, v.T, u.T, g.py, g.px, mv_m.T, mu_m.T)
    else:
        sux, svx = one(Mx, u, v, g.px, g.py)
        svy, suy = one(My.T, v.T, u.T, g.py, g.px)
    au, av = (sux + suy.T) / mu_, (svx + svy.T) / mv
    return g.zero_walls(au, av)


class S1Box:
    """S1 (prototypes.mac_v2.s1.S1TwoPhase's step) on Grid3, the force in each coupled stage."""

    def __init__(self, g, force=None, tol=1e-10, uref=1.0, advect=True, carry="donor", form="plain"):
        self.g, self.force, self.uref = g, force, uref
        self.form = form                         # #180 V-5b: "plain" (unchanged), "P1b" or "V1" (prototypes/mac_v3/p1b.py)
        self.advect = advect                     # False: the advection dropped (P and T), as S1TwoPhase's flag
        self.S = StageSolver3(g, tol)
        self.carry = carry                       # #449: "donor" (the default) or "KA", the transport and the rate
        self.T = Transport3Box(g, carry=carry)
        self.step_seconds = []

    def _F(self, t, f, f_old=None):
        """#445: a force with a parameter named ``f_old`` gets the predictor's (f^n, None) and the corrections'
        (f^{n+1}, f^n) (design/240 3.2); a force taking (t, f) keeps the old call."""
        if self.force is None:
            return (None, None)
        import inspect
        if "f_old" in inspect.signature(self.force).parameters:      # by name (C's / E's minor)
            return self.force(t, f, f_old=f_old)
        return self.force(t, f)

    def step(self, f, u, v, t, dt):
        t0 = _t.time()
        S = self.S
        kw = dict(uref=self.uref)
        if self.advect:
            acu, acv = advect_rate3(self.g, f, u, v, carry=self.carry)
            fu, fv = self._F(t + 0.5 * dt, f)
            Uh, Vh, pP = S.solve(u + 0.5 * dt * acu, v + 0.5 * dt * acv, f, 0.5 * dt, fu, fv, **kw)
            if self.form == "plain":
                f1, us, vs = self.T.step(f, u, v, Uh, Vh, dt)
            else:
                from prototypes.mac_v3.p1b import transport_step
                f1, us, vs = transport_step(self.g, S, self.T, f, u, v, Uh, Vh, dt, fu, fv, kw, self.form, pP, (acu, acv))
            au, av = (us - u) / dt, (vs - v) / dt
        else:
            f1, au, av = f, 0.0 * u, 0.0 * v
        gd = GAMMA * dt
        fu, fv = self._F(t + gd, f1, f)
        U1, V1, _ = S.solve(u + gd * au, v + gd * av, f1, gd, fu, fv, **kw)
        k1u, k1v = (U1 - u) / gd, (V1 - v) / gd
        fu, fv = self._F(t + dt, f1, f)
        U2, V2, _ = S.solve(u + (1 - GAMMA) * dt * k1u + gd * au, v + (1 - GAMMA) * dt * k1v + gd * av, f1, gd,
                            fu, fv, **kw)
        self.step_seconds.append(_t.time() - t0)
        return f1, U2, V2
