"""#319 V-2 (design/319 12.2, design/349 2.7): the VOF and momentum transport of the fixed-MAC two-phase prototype.

VOF: direction-split sweeps (the order alternates every step: x then y, y then x). The interface is a plane layer
y = const in every cell (the heavy phase below or above, from the column). x sweep: the heavy part of the swept slab
is f of the donor (a horizontal plane). y sweep: the one-dimensional geometric flux of the layer. The dilatation
correction (Weymouth-Yue): the phase with f > 1/2 AT THE START OF THE STEP gets the divergence of the swept volume.
Momentum: the flux form on the dual control volumes; the dual mass fluxes are the averages of the VOF mass fluxes
(design/319 2.2); the carried value is the donor's (upwind, design/319 12.2); the correction uses the value at the
start of the step (conserving, design/349 2.7). Recorded per sweep: the margin min_F (m_F - sum_out M + min(K, 0))
/ m_F and W = m0 - out1 - out2 (m0 - out1 + K1) / m1 (its minimum over the dual volumes).
"""

from __future__ import annotations

import numpy as np


def _clip01(x):
    return np.clip(x, 0.0, 1.0)


def heavy_flux_y(g, f, v, dt):
    """Heavy-phase volume through the y faces in dt (the plane layer of each donor cell). Shape of v."""
    h = g.h
    below = g._heavy_side_below(f)
    fc = _clip01(f)
    a = np.abs(v) * dt                                                  # swept depth
    a = np.minimum(a, h)
    n = g.n
    if g.walls:
        dn = np.zeros_like(v, dtype=int)
        jj = np.arange(n + 1)
        donor_j = np.where(v > 0, jj[None, :] - 1, jj[None, :])         # v > 0: from the cell below
        donor_j = np.clip(donor_j, 0, n - 1)
        ii = np.arange(n)[:, None] + 0 * dn
    else:
        jj = np.arange(n)
        donor_j = np.where(v > 0, (jj[None, :] - 1) % n, jj[None, :])
        ii = np.arange(n)[:, None] + 0 * donor_j
    fd = fc[ii, donor_j]
    bd = below[ii, donor_j]
    th = fd * h                                                         # heavy thickness in the donor
    up = v > 0                                                          # sweeping the top part of the donor
    vol_top = np.where(bd, np.clip(th - (h - a), 0, a), np.minimum(a, th))
    vol_bot = np.where(bd, np.minimum(a, th), np.clip(a - (h - th), 0, a))
    hv = np.where(up, vol_top, vol_bot) * h * np.sign(v)
    if g.walls:
        hv[:, 0] = hv[:, -1] = 0.0
    return hv


def heavy_flux_x(g, f, u, dt):
    h = g.h
    fc = _clip01(f)
    fd = np.where(u > 0, np.roll(fc, 1, 0), fc)                          # donor: the cell i - 1 for u > 0
    return u * dt * h * fd


class Transport:
    def __init__(self, g, carry="donor"):
        self.g = g
        self.order = 0
        self.records = []
        self.carry = carry                       # #449: "donor" (the default, unchanged) or "KA" (prototypes.mac_v3.ka)
        self._ka = None
        self._prev_masks = None

    def step(self, f, u, v, cu, cv, dt):
        """f^n, u^n, v^n carried by the faces velocities (cu, cv) over dt. Returns f^{n+1}, u*, v* (p* / m^{n+1})."""
        g = self.g
        mu0, mv0 = g.face_mass(f)
        pu, pv = mu0 * u, mv0 * v
        c = (f > 0.5).astype(float)                                          # the corrected phase, at the start
        u0, v0 = u.copy(), v.copy()
        if self.carry == "KA":                   # #449: the sets from f^n only, kept for both sweeps
            from prototypes.mac_v3.ka import cv_masks, uniform_cells
            masks = cv_masks(uniform_cells(f, g.rho1, g.rho2, True, not g.walls), True, not g.walls)
            hook = getattr(self, "mask_hook", None)     # a test hook only (K0-10's mutant): None in every run
            if hook is not None:
                masks = hook(f, masks)
            self._ka = (masks[0], masks[1], {})
        sweeps = ("x", "y") if self.order % 2 == 0 else ("y", "x")
        self.order += 1
        rec = {"margin_min": np.inf}
        out1 = None
        for k, d in enumerate(sweeps):
            f, pu, pv, info = self._sweep(d, f, pu, pv, u, v, u0, v0, cu, cv, dt, c)
            rec["margin_min"] = min(rec["margin_min"], info["margin"])
            if k == 0:
                out1, K1, m0 = info["out"], info["K"], info["m0"]
                m1 = info["m1"]
            else:
                W = [m0[q] - out1[q] - info["out"][q] * (m0[q] - out1[q] + K1[q]) / m1[q] for q in range(2)]
                rec["W_min"] = float(min((w / m0[q]).min() for q, w in enumerate(W)))
            mu_, mv = g.face_mass(f)
            u, v = pu / mu_, pv / mv
            u, v = g.zero_walls(u, v)
        if self.carry == "KA":                   # C's minors 2, 3 on #449
            st = self._ka[2]
            rec["interior_fraction"] = st.get("interior", 0) / max(st.get("faces", 1), 1)
            cur = self._ka[:2]
            rec["switched"] = (0 if self._prev_masks is None else
                               int((cur[0] != self._prev_masks[0]).sum() + (cur[1] != self._prev_masks[1]).sum()))
            self._prev_masks = cur
        self.records.append(rec)
        return f, u, v

    def _carried(self, q, which, transposed, M, P, h, per, kind, m, Kd, q0):
        """The carried value of the periodic sweeps (K-A). which: 0 = u's control volumes, 1 = v's; transposed: the
        arrays are passed transposed (the y sweep). m, Kd, q0: the dual control volumes' masses, correction masses and
        start values (unused here; prototypes.mac_v3.ma's merged form uses them). The default is ka.carry unchanged."""
        from prototypes.mac_v3.ka import carry
        mask = self._ka[which].T if transposed else self._ka[which]
        return carry(q, mask, M, P, h, per, kind, stats=self._ka[2])

    def _phase_flux(self, d, f, vel, dt):
        """The heavy phase's volume through the faces of direction d in dt (V-2: the plane layer; V-3 overrides it
        with the PLIC reconstruction)."""
        return heavy_flux_x(self.g, f, vel, dt) if d == "x" else heavy_flux_y(self.g, f, vel, dt)

    def _sweep(self, d, f, pu, pv, u, v, u0, v0, cu, cv, dt, c):
        g = self.g
        h, V = g.h, g.V
        r1, r2 = g.rho1, g.rho2
        mu_, mv = g.face_mass(f)
        m0 = (mu_.copy(), mv.copy())
        if d == "x":
            Phi = cu * dt * h                                               # volume through the x faces (n, n)
            phi = self._phase_flux("x", f, cu, dt)
            dPhi = np.roll(Phi, -1, 0) - Phi                                 # out - in per cell
            dphi = np.roll(phi, -1, 0) - phi
        else:
            Phi = cv * dt * h
            phi = self._phase_flux("y", f, cv, dt)
            if g.walls:
                dPhi = Phi[:, 1:] - Phi[:, :-1]
                dphi = phi[:, 1:] - phi[:, :-1]
            else:
                dPhi = np.roll(Phi, -1, 1) - Phi
                dphi = np.roll(phi, -1, 1) - phi
        f2 = f - dphi / V + c * dPhi / V                                     # Weymouth-Yue
        M = r1 * phi + r2 * (Phi - phi)                                     # mass through the cell faces
        Kc = (r1 * c + r2 * (1 - c)) * dPhi                                 # the correction mass per cell
        # dual control volumes of u (x faces) and v (y faces)
        if d == "x":
            Mc = 0.5 * (M + np.roll(M, -1, 0))                               # at the cell centres (+x)
            # u dual i: east = Mc[i], west = Mc[i-1]; carried: donor u
            if self.carry == "KA":
                from prototypes.mac_v3.ka import carry
                Pc = 0.5 * (Phi + np.roll(Phi, -1, 0))
                Fu = Mc * self._carried(u, 0, False, Mc, Pc, h, True, "centre", m0[0], 0.5 * (Kc + np.roll(Kc, 1, 0)), u0)
            else:
                ue = np.where(Mc > 0, u, np.roll(u, -1, 0))                   # through the centre of cell i
                Fu = Mc * ue
            Ku = 0.5 * (Kc + np.roll(Kc, 1, 0))
            pu = pu - (Fu - np.roll(Fu, 1, 0)) + Ku * u0
            out_u = np.maximum(Mc, 0) + np.maximum(-np.roll(Mc, 1, 0), 0)
            # v dual (i, j): x faces at x = i h (west) and (i+1) h: the mean of the cells (., j-1), (., j) fluxes
            if g.walls:
                Mv = np.zeros((g.n, g.n + 1))
                Mv[:, 1:-1] = 0.5 * (M[:, 1:] + M[:, :-1])
                Kv = np.zeros_like(Mv)
                Kv[:, 1:-1] = 0.5 * (Kc[:, 1:] + Kc[:, :-1])
            else:
                Mv = 0.5 * (M + np.roll(M, 1, 1))
                Kv = 0.5 * (Kc + np.roll(Kc, 1, 1))
            if self.carry == "KA":
                from prototypes.mac_v3.ka import carry
                if g.walls:
                    Pv = np.zeros((g.n, g.n + 1))
                    Pv[:, 1:-1] = 0.5 * (Phi[:, 1:] + Phi[:, :-1])
                else:
                    Pv = 0.5 * (Phi + np.roll(Phi, 1, 1))
                Fv = Mv * self._carried(v, 1, False, Mv, Pv, h, True, "face", m0[1], Kv, v0)
            else:
                vw = np.where(Mv > 0, np.roll(v, 1, 0), v)                    # through x = i h
                Fv = Mv * vw
            pv = pv - (np.roll(Fv, -1, 0) - Fv) + Kv * v0
            out_v = np.maximum(np.roll(Mv, -1, 0), 0) + np.maximum(-Mv, 0)
        else:
            # v dual j: north = through the centre of cell j, south = of cell j - 1
            if g.walls:
                Mc = 0.5 * (M[:, 1:] + M[:, :-1])                            # (n, n) at the cell centres (+y)
                if self.carry == "KA":
                    from prototypes.mac_v3.ka import carry
                    Pc = 0.5 * (Phi[:, 1:] + Phi[:, :-1])
                    Fv = Mc * carry(v.T, self._ka[1].T, Mc.T, Pc.T, h, False, "centre", stats=self._ka[2]).T
                else:
                    vn = np.where(Mc > 0, v[:, :-1], v[:, 1:])                # donor: dual j (below) or j+1
                    Fv = Mc * vn
                Kv = np.zeros_like(v)
                Kv[:, 1:-1] = 0.5 * (Kc[:, 1:] + Kc[:, :-1])
                dF = np.zeros_like(v)
                dF[:, 1:-1] = Fv[:, 1:] - Fv[:, :-1]
                pv = pv - dF + Kv * v0
                out_v = np.zeros_like(v)
                out_v[:, 1:-1] = np.maximum(Mc[:, 1:], 0) + np.maximum(-Mc[:, :-1], 0)
                # u dual (i, j): y faces at y = j h and (j+1) h: the mean of cells (i-1, .), (i, .) fluxes
                Mu = 0.5 * (M + np.roll(M, 1, 0))                             # (n, n + 1) at the y faces
                Fu = np.zeros((g.n, g.n + 1))
                if self.carry == "KA":
                    from prototypes.mac_v3.ka import carry
                    Pu = 0.5 * (Phi + np.roll(Phi, 1, 0))
                    cu_ = carry(u.T, self._ka[0].T, Mu.T, Pu.T, h, False, "face", stats=self._ka[2]).T
                    Fu[:, 1:-1] = Mu[:, 1:-1] * cu_[:, 1:-1]
                else:
                    ug = u
                    us = np.where(Mu[:, 1:-1] > 0, ug[:, :-1], ug[:, 1:])     # interior y faces j = 1..n-1
                    Fu[:, 1:-1] = Mu[:, 1:-1] * us
                Ku = 0.5 * (Kc + np.roll(Kc, 1, 0))
                pu = pu - (Fu[:, 1:] - Fu[:, :-1]) + Ku * u0
                out_u = np.maximum(Mu[:, 1:], 0) + np.maximum(-Mu[:, :-1], 0)
            else:
                Mc = 0.5 * (M + np.roll(M, -1, 1))
                if self.carry == "KA":
                    from prototypes.mac_v3.ka import carry
                    Pc = 0.5 * (Phi + np.roll(Phi, -1, 1))
                    Fv = Mc * self._carried(v.T, 1, True, Mc.T, Pc.T, h, True, "centre", m0[1].T,
                                            (0.5 * (Kc + np.roll(Kc, 1, 1))).T, v0.T).T
                else:
                    vn = np.where(Mc > 0, v, np.roll(v, -1, 1))
                    Fv = Mc * vn
                Kv = 0.5 * (Kc + np.roll(Kc, 1, 1))
                pv = pv - (Fv - np.roll(Fv, 1, 1)) + Kv * v0
                out_v = np.maximum(Mc, 0) + np.maximum(-np.roll(Mc, 1, 1), 0)
                Mu = 0.5 * (M + np.roll(M, 1, 0))                             # (n, n) at y = j h
                if self.carry == "KA":
                    from prototypes.mac_v3.ka import carry
                    Pu = 0.5 * (Phi + np.roll(Phi, 1, 0))
                    Fu = Mu * self._carried(u.T, 0, True, Mu.T, Pu.T, h, True, "face", m0[0].T,
                                            (0.5 * (Kc + np.roll(Kc, 1, 0))).T, u0.T).T
                else:
                    us = np.where(Mu > 0, np.roll(u, 1, 1), u)
                    Fu = Mu * us
                Ku = 0.5 * (Kc + np.roll(Kc, 1, 0))
                pu = pu - (np.roll(Fu, -1, 1) - Fu) + Ku * u0
                out_u = np.maximum(np.roll(Mu, -1, 1), 0) + np.maximum(-Mu, 0)
        mu2, mv2 = g.face_mass(f2)
        marg_u = (m0[0] - out_u + np.minimum(Ku, 0)) / m0[0]
        marg_v = (m0[1] - out_v + np.minimum(Kv, 0)) / m0[1]
        if g.walls:
            marg_v = marg_v[:, 1:-1]
        info = {"margin": float(min(marg_u.min(), marg_v.min())), "out": (out_u, out_v), "K": (Ku, Kv),
                "m0": m0, "m1": (mu2, mv2)}
        return f2, pu, pv, info


def advect_rate(g, f, u, v):
    """The predictor's advection A_c(u^n) (design/240 3.2) with the same flux form and donor values, the mass flux
    rho_face x the face velocity (rho of the face: arithmetic of the two cells): a per unit time, on the faces."""
    tr = Transport(g)
    dt = 1.0e-30                                       # linear in dt: the rate is (u*(dt) - u) / dt in the limit
    # the flux form is linear in the fluxes for a fixed f; evaluate it with the face masses directly instead
    mu_, mv = g.face_mass(f)
    h = g.h
    rc = g.rho1 * f + g.rho2 * (1 - f)
    rxf = 0.5 * (rc + np.roll(rc, 1, 0))                                  # density at the x faces
    Mx = rxf * u * h                                                     # mass flux rate through x faces
    if g.walls:
        ryf = np.ones((g.n, g.n + 1))
        ryf[:, 1:-1] = 0.5 * (rc[:, 1:] + rc[:, :-1])
        My = ryf * v * h
        My[:, 0] = My[:, -1] = 0.0
    else:
        ryf = 0.5 * (rc + np.roll(rc, 1, 1))
        My = ryf * v * h
    au, av = np.zeros_like(u), np.zeros_like(v)
    # x direction
    Mc = 0.5 * (Mx + np.roll(Mx, -1, 0))
    Fu = Mc * np.where(Mc > 0, u, np.roll(u, -1, 0))
    su = -(Fu - np.roll(Fu, 1, 0)) + u * (Mc - np.roll(Mc, 1, 0))
    if g.walls:
        Mv = np.zeros_like(v)
        Mv[:, 1:-1] = 0.5 * (Mx[:, 1:] + Mx[:, :-1])
    else:
        Mv = 0.5 * (Mx + np.roll(Mx, 1, 1))
    Fv = Mv * np.where(Mv > 0, np.roll(v, 1, 0), v)
    sv = -(np.roll(Fv, -1, 0) - Fv) + v * (np.roll(Mv, -1, 0) - Mv)
    # y direction
    if g.walls:
        Mc = 0.5 * (My[:, 1:] + My[:, :-1])
        Fv2 = Mc * np.where(Mc > 0, v[:, :-1], v[:, 1:])
        dF = np.zeros_like(v)
        dF[:, 1:-1] = Fv2[:, 1:] - Fv2[:, :-1]
        dM = np.zeros_like(v)
        dM[:, 1:-1] = Mc[:, 1:] - Mc[:, :-1]
        sv = sv - dF + v * dM
        Mu = 0.5 * (My + np.roll(My, 1, 0))
        Fu2 = np.zeros((g.n, g.n + 1))
        Fu2[:, 1:-1] = Mu[:, 1:-1] * np.where(Mu[:, 1:-1] > 0, u[:, :-1], u[:, 1:])
        su = su - (Fu2[:, 1:] - Fu2[:, :-1]) + u * (Mu[:, 1:] - Mu[:, :-1])
    else:
        Mc = 0.5 * (My + np.roll(My, -1, 1))
        Fv2 = Mc * np.where(Mc > 0, v, np.roll(v, -1, 1))
        sv = sv - (Fv2 - np.roll(Fv2, 1, 1)) + v * (Mc - np.roll(Mc, 1, 1))
        Mu = 0.5 * (My + np.roll(My, 1, 0))
        Fu2 = Mu * np.where(Mu > 0, np.roll(u, 1, 1), u)
        su = su - (np.roll(Fu2, -1, 1) - Fu2) + u * (np.roll(Mu, -1, 1) - Mu)
    au, av = su / mu_, sv / mv
    _ = (tr, dt)
    return g.zero_walls(au, av)
