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


def transport_step(g, S, T, f, u, v, Uh, Vh, dt, fu, fv, kw, form):
    """Returns f^{n+1}, u*, v* (as Transport.step) for the form."""
    if form in (None, "plain"):
        return T.step(f, u, v, Uh, Vh, dt)
    if form not in ("P1b", "V1"):
        raise ValueError(form)
    ut, vt, _ = S.solve(u, v, f, 0.5 * dt, fu, fv, **kw)           # u~_b
    f1, Tu, Tv = T.step(f, ut, vt, Uh, Vh, dt)
    if form == "P1b":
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
