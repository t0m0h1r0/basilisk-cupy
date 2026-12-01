"""E: are the timed parts of cost.py disjoint?  Nesting of the timed functions during real steps (small grids)."""
import sys, os, warnings, collections
warnings.filterwarnings("ignore")
sys.path.insert(0, os.getcwd())
from prototypes.mac_v2 import cost as C
depth, nested = [], collections.Counter()
orig_timed = C._timed
def timed(acc, key):
    inner = orig_timed(acc, key)
    def wrap(orig):
        f = inner(orig)
        def g(*a, **k):
            if depth: nested[(depth[-1], key)] += 1
            depth.append(key)
            try: return f(*a, **k)
            finally: depth.pop()
        return g
    return wrap
C._timed = timed
for fn in (C.current, C.prototype):
    for row, kind in (("W2", "viscous"), ("W2", "inviscid"), ("W3", "poiseuille")):
        nested.clear()
        r = fn(row, kind, 16, 6, 1)
        rest = [x["rest"] / x["step"] for x in r["per_step"]]
        m = r["split"]
        print(fn.__name__, row, kind, "nested timed calls", dict(nested), "| rest/step min %.3f" % min(rest),
              "|", {p: "%.0f%%" % (100 * m[p]["mean"] / m["step"]["mean"]) for p in (C.PARTS_CURRENT if fn is C.current else C.PARTS_PROTO)},
              "| projections", m.get("projections", {}).get("mean"), "pcalls", m.get("pressure_calls", m.get("pressure_solves", {})).get("mean"))
