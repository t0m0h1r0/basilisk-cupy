"""#180 V-5b (design/180_r2_transport_time_form.md, PR #470, merged; D's section 7): the transport's time form P1b in the
2-D prototype. Used by S1V3 and grid3.S1Box when built with form="P1b" (or "V1", the single-phase reference of note 161);
the default form "plain" is the existing step, unchanged.

  u~_b  = the predictor's coupled half step WITHOUT the transport rate: S.solve(u^n, f^n, tau/2, the same force)
          (design 2.1: pressure, viscosity, force as P; one more solve)
  P1b   u* = T_KA(u~_b) + (m^0 / m^2)(u^n - u~_b), per component with its dual mass (g.face_mass: m^0 from f^n,
          m^2 from f^{n+1}); T_KA is the transport's procedure as it is (the bands, sweeps, mass fluxes of V-5a)
  V1    u* = u^n + T_KA(u~_b) - u~_b (note 161; = P1b where m^0 = m^2, e.g. single phase)
"""

from __future__ import annotations

STATS = {"dp_max": 0.0}                       # P1c: the max |p_P - p_b| seen (the tool row (i) of design/180 p1c 5.3)


def transport_step(g, S, T, f, u, v, Uh, Vh, dt, fu, fv, kw, form, pP=None, rate=None):
    """Returns f^{n+1}, u*, v* (as Transport.step) for the form. #180 P1c (design/180_r2_p1c_carried_base.md, PR #493):
    "P1c" -- the base u~_d = u~_b - (tau/2) (1/rho_f^0) G (p_P - p_b) (p_P the predictor's pressure, p_b u~_b's; the
    face density of the start, V / m^0; G = g.grad, the gradient the coupled solve puts on the pressure); "P1cA" (the
    reserve (A)) -- u~_c = U^h - (tau/2) a_T. Both then u* = T_KA(u~) + (m^0/m^2)(u^n - u~) as P1b."""
    if form in (None, "plain"):
        return T.step(f, u, v, Uh, Vh, dt)
    if form not in ("P1b", "V1", "P1c", "P1cA"):
        raise ValueError(form)
    if form == "P1cA":
        ut, vt = Uh - 0.5 * dt * rate[0], Vh - 0.5 * dt * rate[1]
    else:
        ut, vt, pb = S.solve(u, v, f, 0.5 * dt, fu, fv, **kw)       # u~_b
        if form == "P1c":
            mu0, mv0 = g.face_mass(f)
            STATS["dp_max"] = max(STATS["dp_max"], float(abs(pP - pb).max()))
            gx, gy = g.grad(pP - pb)
            ut, vt = ut - 0.5 * dt * g.V * gx / mu0, vt - 0.5 * dt * g.V * gy / mv0
            ut, vt = g.zero_walls(ut, vt)
    f1, Tu, Tv = T.step(f, ut, vt, Uh, Vh, dt)
    if form in ("P1b", "P1c", "P1cA"):
        mu0, mv0 = g.face_mass(f)
        mu2, mv2 = g.face_mass(f1)
        us, vs = Tu + (mu0 / mu2) * (u - ut), Tv + (mv0 / mv2) * (v - vt)
    else:
        us, vs = u + Tu - ut, v + Tv - vt
    us, vs = g.zero_walls(us, vs)
    return f1, us, vs


class default_form:
    """A context in which S1V3 / S1Box are built with form=<form> unless told otherwise (as ka.default_ka)."""

    def __init__(self, form):
        self.form = form

    def __enter__(self):
        from prototypes.mac_v3 import grid3 as G3
        from prototypes.mac_v3 import s1v3 as S3
        self.saved = [(S3.S1V3, S3.S1V3.__init__), (G3.S1Box, G3.S1Box.__init__)]
        form = self.form

        def wrap(init):
            def new(self, *a, **k):
                k.setdefault("form", form)
                return init(self, *a, **k)
            return new
        for cls, init in self.saved:
            cls.__init__ = wrap(init)
        return self

    def __exit__(self, *exc):
        for cls, init in self.saved:
            cls.__init__ = init
        return False
