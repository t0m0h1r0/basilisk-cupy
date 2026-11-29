"""face_density = "mean": which class does each case actually build?"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from common import E
from basilisk_cupy.interface import two_phase
from basilisk_cupy.time.basilisk_centered import CenteredNS

class Stop(Exception): pass
def stop(self, *a, **k): raise Stop
CenteredNS.start = stop
built = []
init = two_phase.TwoPhase.__init__
def spy(self, *a, **k):
    built.append(type(self).__name__)
    init(self, *a, **k)
two_phase.TwoPhase.__init__ = spy
conf = E.config(dict(E.CONFIGS["r0"], face_density="mean"))
for fn, kw in (("drop_translation", dict(n=16, U=(1.0, 0.0), periods=1)), ("static_drop", dict(n=16)),
               ("shear_layer", dict(n=16, tolerance=1e-10)), ("capwave", dict(n=16)), ("layers", dict(n=16)),
               ("free_stream", dict(name="column", ratio=1e3, n=16, steps=1)), ("vortex", dict(n=16)),
               ("oblique_shear", dict(N=16)), ("events", dict(case="tg", n=16)), ("r1", dict(n=16, cfl=0.5, flow="tg", nu=0.01))):
    built.clear()
    out = E.run_one(conf, fn, kw)
    print("%-17s built %s %s" % (fn, built, "" if "Stop" in str(out.get("failed")) else out.get("failed")))
