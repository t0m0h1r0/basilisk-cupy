"""Real run functions with a NaN injected into the velocity at step K: does the verdict stay PASS?"""
import math, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from common import E, CONF
from basilisk_cupy.time.basilisk_centered import CenteredNS

step = CenteredNS.step
def inject(K):
    def s(self, *a, **k):
        r = step(self, *a, **k)
        if self.clock.i >= K:
            for c in self.u.components:
                c.interior = c.interior * float("nan")
        return r
    CenteredNS.step = s

# A1: free_stream, 40 steps, NaN from step 5
inject(5)
key = "A1|probe"
out = E.run_one(CONF, "free_stream", dict(name="column", ratio=1e3, U=(1.0, 0.0), n=32, cfl=0.5, steps=40, mu=(0.0, 0.0)))
print("A1 run:", {q: out.get(q) for q in ("max_err", "steps", "failed")})
print("A1 verdict:", E.j_a1(CONF, {key: out}, False, [key])["status"])

# A5: events, NaN from step 5, both runs
res = {}
for gap in (None, 1e-7):
    res[E._K("A5", gap)] = E.run_one(CONF, "events", dict(case="tg", gap=gap, n=32))
o = res["A5|None"]
print("A5 run:", {q: o.get(q) for q in ("err_max", "failed")})
print("A5 measure:", E.j_a5(CONF, res, False, list(res))["measures"]["tg"]["status"])

# R3: vortex_budget, NaN from step 5
res = {E._K("R3v", n): E.run_one(CONF, "vortex", dict(n=n, t_end=0.2)) for n in (32,)}
o = res["R3v|32"]
print("R3v run:", {q: o.get(q) for q in ("momentum_change", "mass_change", "steps", "failed")})
print("R3 verdict:", E.j_r3(CONF, res, False, list(res))["status"])
