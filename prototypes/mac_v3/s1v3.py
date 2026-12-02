"""#319 V-3 (PR #417, F's decision 1): S1 with the predictor's advection rate A_T (consistent with the transport T),
on V-2's grids (x periodic; y periodic or walled), with the PLIC transport. Otherwise prototypes.mac_v2.s1.S1TwoPhase.
"""

from __future__ import annotations

import time

from prototypes.mac_v2.s1 import S1TwoPhase
from prototypes.mac_v2.tp import GAMMA
from prototypes.mac_v3.advect3 import advect_rate_T
from prototypes.mac_v3.transport3 import Transport3


class S1V3(S1TwoPhase):
    """force_ff (#445, F's decision (A)): force_ff(t, f, f_old) -- the predictor P with (f^n, None), the corrections C1,
    C2 with (f^{n+1}, f^n): design/240 3.2 (F-bar from the potentials' old / new mean and grad f^{n+1}). The plain
    ``force(t)`` (no f) stays for the forces that do not depend on f (Y5's residual)."""

    def __init__(self, g, force_ff=None, carry="donor", form="plain", **kw):
        super().__init__(g, **kw)
        self.form = form                         # #180 V-5b: "plain" (unchanged), "P1b" or "V1" (prototypes/mac_v3/p1b.py)
        self.carry = carry                       # #449: "donor" (the default) or "KA", the transport and the rate
        self.T = Transport3(g, carry=carry)
        self.force_ff = force_ff

    def _Fs(self, t, f, f_old):
        if self.force_ff is not None:
            return self.force_ff(t, f, f_old)
        return self._F(t)

    def step(self, f, u, v, t, dt):
        t0 = time.time()
        g, S = self.g, self.S
        kw = dict(uref=self.uref, explicit_force=self.explicit_force)
        if self.advect:                          # S1TwoPhase's flag: advect=False drops the advection (P and T)
            acu, acv = advect_rate_T(g, f, u, v, carry=self.carry)
            fu, fv = self._Fs(t + 0.5 * dt, f, None)
            Uh, Vh, pP = S.solve(u + 0.5 * dt * acu, v + 0.5 * dt * acv, f, 0.5 * dt, fu, fv, **kw)
            if self.form == "plain":
                f1, us, vs = self.T.step(f, u, v, Uh, Vh, dt)
            else:
                from prototypes.mac_v3.p1b import transport_step
                f1, us, vs = transport_step(g, S, self.T, f, u, v, Uh, Vh, dt, fu, fv, kw, self.form, pP, (acu, acv))
            au, av = (us - u) / dt, (vs - v) / dt
        else:
            f1, au, av = f, 0.0 * u, 0.0 * v
        gd = GAMMA * dt
        fu, fv = self._Fs(t + gd, f1, f)
        U1, V1, _ = S.solve(u + gd * au, v + gd * av, f1, gd, fu, fv, **kw)
        k1u, k1v = (U1 - u) / gd, (V1 - v) / gd
        fu, fv = self._Fs(t + dt, f1, f)
        U2, V2, _ = S.solve(u + (1 - GAMMA) * dt * k1u + gd * au, v + (1 - GAMMA) * dt * k1v + gd * av, f1, gd,
                            fu, fv, **kw)
        self.step_seconds.append(time.time() - t0)
        return f1, U2, V2
