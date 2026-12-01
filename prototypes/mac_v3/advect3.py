"""#319 V-3 (PR #417): A_T, the predictor's advection rate consistent with the transport T: the limit dt -> 0 of T's
sweeps, written out. In that limit the sweep's correction terms cancel (the momentum gains K u0 and the dual mass
gains K: (-dF + K u - u (-dM + K)) / m = (-dF + u dM) / m), so A_T is V-2's A_c formula (prototypes.mac_v2.transport.
advect_rate: the flux form with the donor values) with the face density replaced by the VOF one:

    rho_f = rho1 c_f + rho2 (1 - c_f),   c_f = the phase-1 fraction of the upwind cell's PLIC line ON the face
    (the limit of the swept slab's fraction as its width -> 0; a full / empty upwind cell gives its f).

Exact (no small tau), so Y0-10d (the tau dependence) does not apply.
"""

from __future__ import annotations

import numpy as np

from prototypes.mac_v3.transport3 import plic


def _edge_fraction(nn, nt, al):
    """The phase-1 fraction of the cell edge x' = -1/2 (y' in [-1/2, 1/2]) for the line nn x' + nt y' < al, in the
    flipped coordinates of the sweep (the upwind cell's side facing the face)."""
    a = al + 0.5 * nn                                     # nt y' < a on the edge
    with np.errstate(divide="ignore", invalid="ignore"):
        y = a / nt
    pos = np.clip(y + 0.5, 0.0, 1.0)
    frac = np.where(nt > 0, pos, np.where(nt < 0, 1.0 - pos, np.where(a > 0, 1.0, 0.0)))
    return frac


def face_fraction(g, f, vel, axis, rec=None):
    """c_f on the faces of ``axis`` for the velocity ``vel`` (V-2's grids: x periodic, y periodic or walled)."""
    nx, ny, al = rec if rec is not None else plic(g, f)
    fc = np.clip(f, 0.0, 1.0)
    n = g.n
    if axis == 0:
        prev, cur = (lambda a: np.roll(a, 1, 0)), (lambda a: a)
        nn, nt = nx, ny
    else:
        if g.walls:
            def prev(a):
                out = np.zeros((n, n + 1))
                out[:, 1:] = a
                return out

            def cur(a):
                out = np.zeros((n, n + 1))
                out[:, :-1] = a
                return out
        else:
            prev, cur = (lambda a: np.roll(a, 1, 1)), (lambda a: a)
        nn, nt = ny, nx
    s = np.where(vel > 0.0, 1.0, -1.0)

    def upwind(a):
        return np.where(s > 0.0, prev(a), cur(a))
    cu = upwind(fc)
    frac = _edge_fraction(-s * upwind(nn), upwind(nt), upwind(al))
    return np.where((cu <= 0.0) | (cu >= 1.0), cu, frac)


def advect_rate_T(g, f, u, v, carry="donor"):
    """A_T on V-2's grids (TwoPhaseGrid / TwoPhaseGridV3). carry="KA" (#449): the carried value of K-A's C = 0 form
    on the interior faces (prototypes.mac_v3.ka; the sets from f), the donor value on the band faces."""
    rec = plic(g, f)
    mu_, mv = g.face_mass(f)
    h = g.h
    cfx = face_fraction(g, f, u, 0, rec)
    cfy = face_fraction(g, f, v, 1, rec)
    Mx = (g.rho1 * cfx + g.rho2 * (1 - cfx)) * u * h
    My = (g.rho1 * cfy + g.rho2 * (1 - cfy)) * v * h
    if g.walls:
        My[:, 0] = My[:, -1] = 0.0
    # V-2's advect_rate from here on, with these mass fluxes
    if carry == "KA":
        from prototypes.mac_v3.ka import carry as kc
        from prototypes.mac_v3.ka import cv_masks, uniform_cells
        im_u, im_v = cv_masks(uniform_cells(f, g.rho1, g.rho2, True, not g.walls), True, not g.walls)

        def cx(q, im, M, kind, per):                       # the carried value along axis 0
            return kc(q, im, M, None, h, per, kind, rate=True)
    Mc = 0.5 * (Mx + np.roll(Mx, -1, 0))
    if carry == "KA":
        Fu = Mc * cx(u, im_u, Mc, "centre", True)
    else:
        Fu = Mc * np.where(Mc > 0, u, np.roll(u, -1, 0))
    su = -(Fu - np.roll(Fu, 1, 0)) + u * (Mc - np.roll(Mc, 1, 0))
    if g.walls:
        Mv = np.zeros_like(v)
        Mv[:, 1:-1] = 0.5 * (Mx[:, 1:] + Mx[:, :-1])
    else:
        Mv = 0.5 * (Mx + np.roll(Mx, 1, 1))
    if carry == "KA":
        Fv = Mv * cx(v, im_v, Mv, "face", True)
    else:
        Fv = Mv * np.where(Mv > 0, np.roll(v, 1, 0), v)
    sv = -(np.roll(Fv, -1, 0) - Fv) + v * (np.roll(Mv, -1, 0) - Mv)
    if g.walls:
        Mc = 0.5 * (My[:, 1:] + My[:, :-1])
        if carry == "KA":
            Fv2 = Mc * cx(v.T, im_v.T, Mc.T, "centre", False).T
        else:
            Fv2 = Mc * np.where(Mc > 0, v[:, :-1], v[:, 1:])
        dF = np.zeros_like(v)
        dF[:, 1:-1] = Fv2[:, 1:] - Fv2[:, :-1]
        dM = np.zeros_like(v)
        dM[:, 1:-1] = Mc[:, 1:] - Mc[:, :-1]
        sv = sv - dF + v * dM
        Mu = 0.5 * (My + np.roll(My, 1, 0))
        Fu2 = np.zeros((g.n, g.n + 1))
        if carry == "KA":
            Fu2[:, 1:-1] = Mu[:, 1:-1] * cx(u.T, im_u.T, Mu.T, "face", False).T[:, 1:-1]
        else:
            Fu2[:, 1:-1] = Mu[:, 1:-1] * np.where(Mu[:, 1:-1] > 0, u[:, :-1], u[:, 1:])
        su = su - (Fu2[:, 1:] - Fu2[:, :-1]) + u * (Mu[:, 1:] - Mu[:, :-1])
    else:
        Mc = 0.5 * (My + np.roll(My, -1, 1))
        if carry == "KA":
            Fv2 = Mc * cx(v.T, im_v.T, Mc.T, "centre", True).T
        else:
            Fv2 = Mc * np.where(Mc > 0, v, np.roll(v, -1, 1))
        sv = sv - (Fv2 - np.roll(Fv2, 1, 1)) + v * (Mc - np.roll(Mc, 1, 1))
        Mu = 0.5 * (My + np.roll(My, 1, 0))
        if carry == "KA":
            Fu2 = Mu * cx(u.T, im_u.T, Mu.T, "face", True).T
        else:
            Fu2 = Mu * np.where(Mu > 0, np.roll(u, 1, 1), u)
        su = su - (np.roll(Fu2, -1, 1) - Fu2) + u * (np.roll(Mu, -1, 1) - Mu)
    return g.zero_walls(su / mu_, sv / mv)
