"""#319 V-2: S1 (design/240 3.2) on the two-phase fixed-MAC prototype: P (half-step coupled backward Euler on the
configuration f^n with A_c(u^n)) -> T (one transport of f and the momentum with U^h) -> C1, C2 (coupled SDIRK2 on
f^{n+1}). The force F (a volume force, e.g. the common pressure gradient of Poiseuille) enters each coupled stage as
V F (design/319 12.2: the acceleration F / rho_F). ``explicit_force`` (12.6 Q3 (b)): the force outside the coupled
stage, added after it as tau F / rho_F and projected.
"""

from __future__ import annotations

import time

import numpy as np

from prototypes.mac_v2.tp import GAMMA, StageSolver
from prototypes.mac_v2.transport import Transport, advect_rate


class S1TwoPhase:
    def __init__(self, g, force=None, tol=1e-10, uref=1.0, explicit_force=False, advect=True):
        self.g, self.force, self.uref = g, force, uref
        self.S = StageSolver(g, tol)
        self.T = Transport(g)
        self.explicit_force = explicit_force
        self.advect = advect
        self.step_seconds = []

    def _F(self, t):
        if self.force is None:
            return None, None
        return self.force(t)

    def step(self, f, u, v, t, dt):
        t0 = time.time()
        g, S = self.g, self.S
        kw = dict(uref=self.uref, explicit_force=self.explicit_force)
        if self.advect:
            acu, acv = advect_rate(g, f, u, v)
            fu, fv = self._F(t + 0.5 * dt)
            Uh, Vh, _ = S.solve(u + 0.5 * dt * acu, v + 0.5 * dt * acv, f, 0.5 * dt, fu, fv, **kw)
            f1, us, vs = self.T.step(f, u, v, Uh, Vh, dt)
            au, av = (us - u) / dt, (vs - v) / dt
        else:
            f1, au, av = f, 0.0 * u, 0.0 * v
        gd = GAMMA * dt
        fu, fv = self._F(t + gd)
        U1, V1, _ = S.solve(u + gd * au, v + gd * av, f1, gd, fu, fv, **kw)
        k1u, k1v = (U1 - u) / gd, (V1 - v) / gd
        fu, fv = self._F(t + dt)
        U2, V2, _ = S.solve(u + (1 - GAMMA) * dt * k1u + gd * au, v + (1 - GAMMA) * dt * k1v + gd * av, f1, gd,
                            fu, fv, **kw)
        self.step_seconds.append(time.time() - t0)
        return f1, U2, V2
