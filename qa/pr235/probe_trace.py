"""Traceability: is what the JSON records what was actually run?"""
import sys, os, inspect
sys.path.insert(0, os.path.dirname(__file__))
from common import E, CONF
import basilisk_cupy.time.basilisk_centered as bc
from cases import r0_parts, r0_trials

# 1. a tolerance given in the configuration: which solvers receive it?
seen = []
init = bc.CenteredNS.__init__
def spy(self, *a, **k):
    seen.append(k.get("tolerance"))
    init(self, *a, **k)
bc.CenteredNS.__init__ = spy
class Stop(Exception): pass
def stop(self, *a, **k): raise Stop
bc.CenteredNS.start = stop
conf = E.config(dict(E.CONFIGS["r0"], tolerance=1e-7))
for fn, kw in (("free_stream", dict(name="column", ratio=1e3, n=16, steps=1)), ("vortex", dict(n=16)),
               ("hydrostatic", dict(kind="smooth", n=16, gravity="reduced")), ("events", dict(case="tg", n=16)),
               ("static_drop", dict(n=16))):
    seen.clear(); E.run_one(conf, fn, kw)
    print("1. config tolerance 1e-7, %-12s solver tolerance = %s" % (fn, seen))

# 2. the args recorded for a spread run (tolerance 1e-12)
out = E.run_one(CONF, "static_drop", dict(n=16, tolerance=1e-12))
print("2. spread run static_drop tolerance=1e-12: recorded args =", out["args"], "| 'tolerance' in output:", "tolerance" in out)

# 3. what is dropped from the JSON; which keys the R8 / R11 runs provide
src = inspect.getsource(E.evaluate)
print("3. dropped from the saved runs:", src[src.find("if a not in"):src.find("for k, v in res.items()}")].strip())
print("4. shear_layer (R8) returns a phase-mass value:", '"mass"' in inspect.getsource(r0_parts.shear_layer))
print("5. bubble (R11) returns max|u|:", '"umax"' in inspect.getsource(r0_parts.bubble),
      "| mass uses the clamped f:", "np.clip(to_numpy(tp.f.interior), 0, 1)" in inspect.getsource(r0_parts.bubble))
