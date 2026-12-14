"""#180 G2a (F 20:57, D's order 53 "KAf"): the SAME transport (the prototype's Transport3 call, K-A carry, P1c's base)
done as a product of FIXED small steps h_fix, independent of dt -- the coupled stages, the coefficients' times and the
splitting unchanged (design/482_26_integration_skeleton.md 16: "KAf = 同じ式を、刻みに依らない固定の小さいステップ
（T/(148·64)）の積にした物"). The carrying face velocity (U^h, V^h) is the same in every small step (as in the one call).

SubstepTransport(T, h_fix).step(f, u, v, cu, cv, dt): n = dt / h_fix (must be an integer), then n calls of
T.step(..., dt / n), each starting from the previous result. Every other attribute is the wrapped transport's (carry,
order, records), so prototypes.dossier.scheme_of reads the transport class as "SubstepTransport" and its carry.
substep_transport(h_fix): a context in which S1V3 / S1Box built inside get their transport wrapped.
"""

from __future__ import annotations


class SubstepTransport:
    TOTAL = 0                                    # the small steps taken in this process (the tool row T5 of v5c_t2_kaf)

    def __init__(self, inner, h_fix):
        self.inner, self.h_fix = inner, float(h_fix)
        self.calls = 0

    def __getattr__(self, name):
        return getattr(self.__dict__["inner"], name)

    def step(self, f, u, v, cu, cv, dt):
        n_real = dt / self.h_fix
        n = int(round(n_real))
        if n < 1 or abs(n_real - n) > 1e-9 * max(1.0, n_real):
            raise ValueError("dt / h_fix = %r is not an integer" % n_real)
        for _ in range(n):
            f, u, v = self.inner.step(f, u, v, cu, cv, dt / n)
            self.calls += 1
            SubstepTransport.TOTAL += 1
        return f, u, v


class substep_transport:
    def __init__(self, h_fix):
        self.h_fix = h_fix

    def __enter__(self):
        from prototypes.mac_v3 import grid3 as G3
        from prototypes.mac_v3 import s1v3 as S3
        self.saved = [(S3.S1V3, S3.S1V3.__init__), (G3.S1Box, G3.S1Box.__init__)]
        h = self.h_fix

        def wrap(init):
            def new(self, *a, **k):
                init(self, *a, **k)
                self.T = SubstepTransport(self.T, h)
            return new
        for cls, init in self.saved:
            cls.__init__ = wrap(init)
        return self

    def __exit__(self, *exc):
        for cls, init in self.saved:
            cls.__init__ = init
        return False
