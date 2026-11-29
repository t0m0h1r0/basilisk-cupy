"""#240 V1: the single-phase S1 (design/240 section 3.2) as a hook on the library's coupled stage problem; the library
is unchanged.

  State (u^n, uf^n) (u^n projected; the pressure only an initial guess). One step:
    P   rhs = u^n + (dt/2) A_c(u^n), the coupled backward-Euler stage of width dt/2  -> U^h, uf^h
    T   u* = u^n + dt a,  a = -[div(uf^h u_F(U^h)) - u^n div(uf^h)]   (one transport; rho = 1)
    C1  rhs = u^n + g dt a, stage of width g dt (g = 1 - 1/sqrt 2)       -> U_1, k_1 = (U_1 - u^n)/(g dt)
    C2  rhs = u^n + (1 - g) dt k_1 + g dt a, stage of width g dt          -> u^{n+1} = U_2, uf^{n+1}
  A_c(u) = -[div(uf^n u_F(u)) - u div(uf^n)] is the same operator as T's increment (Fromm face values: the upwind
  cell's value plus the centred gradient times h/2; no characteristic tracing, no transverse term).
  A stage "(I - tau/rho L) U = rhs + tau (a - alpha grad p), div uf = 0" is CenteredNS._coupled_step(tau) with u set
  to rhs (outer iterations to the momentum residual 1e-10, Anderson 5; PC-1 with the inner tolerance 1e-3 when
  ``pc1=True``: cases.r0t_v0_pc1).
  The grid needs 2 ghost layers (the Fromm stencil of a boundary face).
"""

from __future__ import annotations

import contextlib
import math

import numpy as np

GAMMA = 1.0 - 1.0 / math.sqrt(2.0)


def _face_values(u, uf, ax, g):
    """Fromm face values of the cell field ``u`` (a CellField with >= 2 ghosts filled) on the faces normal to
    ``ax``, upwinded with the face velocity ``uf`` (array (n+1) along ax)."""
    d = np.asarray(u.data)
    n = u.grid.n
    nd = d.ndim

    def sl(off):                                   # cells -1 + off .. n - 1 + off along ax (n + 1 of them)
        idx = [slice(g, g + n[k]) for k in range(nd)]
        idx[ax] = slice(g - 1 + off, g + n[ax] + off)
        return d[tuple(idx)]

    uL, uR, uLL, uRR = sl(0), sl(1), sl(-1), sl(2)
    return np.where(uf > 0.0, uL + 0.25 * (uR - uLL), uR - 0.25 * (uRR - uL))


def _div(flux_by_axis, h):
    out = 0.0
    for ax, f in enumerate(flux_by_axis):
        lo = [slice(None)] * f.ndim
        hi = [slice(None)] * f.ndim
        lo[ax] = slice(0, f.shape[ax] - 1)
        hi[ax] = slice(1, f.shape[ax])
        out = out + (f[tuple(hi)] - f[tuple(lo)]) / h[ax]
    return out


def advection_increment(vel, uf, base, h, g):
    """a = -[div(uf u_F(vel)) - base div(uf)] for every component (vel: a VectorField with ghosts filled, uf: the face
    velocity arrays, base: the cell velocity that multiplies the mass flux's divergence)."""
    divm = _div([np.asarray(uf[ax]) for ax in range(len(base))], h)
    out = []
    for c in range(len(base)):
        flux = [np.asarray(uf[ax]) * _face_values(vel[c], np.asarray(uf[ax]), ax, g) for ax in range(len(base))]
        out.append(-(_div(flux, h) - base[c] * divm))
    return out


class S1:
    """The S1 stepper on a CenteredNS built with coupled_iterations > 0 (the stage solver)."""

    def __init__(self, ns, pc1=True, inner_rtol=1e-3, rec=None):
        self.ns, self.use_pc1, self.inner_rtol = ns, pc1, inner_rtol
        self.rec = rec if rec is not None else {}
        self.rec.setdefault("pc1_inner", [])
        self.stage_info = []
        self.uf = None

    def _stage(self, rhs, tau):
        ns = self.ns
        for c, v in zip(ns.u.components, rhs):
            c.interior = v
        ns.u.fill_ghosts()
        from cases.r0t_v0_pc1 import pc1

        with (pc1(ns, self.rec, self.inner_rtol) if self.use_pc1 and ns.mu is not None else contextlib.nullcontext()):
            ns._coupled_step(tau)
        info = dict(ns.coupled_info)
        info["tau"] = tau
        self.stage_info.append(info)
        return [np.asarray(c.interior).copy() for c in ns.u.components]

    def start(self):
        ns = self.ns
        ns.start()
        self.uf = [np.asarray(ns.uf[ax]).copy() for ax in range(ns.grid.ndim)]
        self.dt = None

    def step(self, dt):
        ns = self.ns
        h, g = ns.grid.h, ns.grid.ghosts
        ns.u.fill_ghosts()
        un = [np.asarray(c.interior).copy() for c in ns.u.components]
        self.stage_info = []
        Ac = advection_increment(ns.u, self.uf, un, h, g)
        Uh = self._stage([un[c] + 0.5 * dt * Ac[c] for c in range(len(un))], 0.5 * dt)
        ufh = [np.asarray(ns.uf[ax]).copy() for ax in range(ns.grid.ndim)]
        ns.u.fill_ghosts()                                     # u = U^h (with ghosts) for the face values
        a = advection_increment(ns.u, ufh, un, h, g)
        U1 = self._stage([un[c] + GAMMA * dt * a[c] for c in range(len(un))], GAMMA * dt)
        k1 = [(U1[c] - un[c]) / (GAMMA * dt) for c in range(len(un))]
        self._stage([un[c] + (1.0 - GAMMA) * dt * k1[c] + GAMMA * dt * a[c] for c in range(len(un))], GAMMA * dt)
        self.uf = [np.asarray(ns.uf[ax]).copy() for ax in range(ns.grid.ndim)]
        ns.clock.dt = dt
        ns.clock.t += dt
        ns.clock.i += 1
        return self.stage_info
