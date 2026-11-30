"""E: the V-2 reading with records of the REAL structure (keys taken from short real runs, not hand-made)."""
import sys, os, json, tempfile, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.getcwd())
import numpy as np
from prototypes.mac_v2 import v2main as M
from prototypes.mac_v2.runs import w4
from prototypes.mac_v2.runs2 import w3
r3 = w3("couette", 8, (1000.0, 55.0), "face", fractions=(0.25,))
r4 = w4(n=32, t_end=0.01)
print("real w3 record has div_max:", "div_max" in r3, "| steps_planned:", "steps_planned" in r3)
print("real w4 record has div_max:", "div_max" in r4)

def runs_ok():
    runs = {}
    for k, fn, kw in M.jobs():
        if fn in ("w1", "w2"):
            t_end = kw.get("t_end", 10.0)
            runs[k] = {"dev_max": 1e-14, "mass_max": 0.0, "momentum_max": 0.0, "div_max": 1e-14, "blew": None, "steps": 80, "t_end": t_end,
                       "series": [(t_end * (i + 1) / 80, 1e-14) for i in range(80)]}
        elif fn == "w3":                                       # only the keys a real w3 record has
            runs[k] = {"blew": None, "steps": 100, "errors": [{"max": 1e-2 / kw["n"] ** 2, "L2": 1e-2 / kw["n"] ** 2} for _ in range(3)]}
        elif fn == "seeded":
            runs[k] = {"reading": "伸びない", "n0": 1e-14, "records_complete": True}
        else:
            runs[k] = {"blew": None}
    return runs

def read(runs):
    d = tempfile.mkdtemp(); M.RECORDS = d + "/r.json"; M.READ_OUT = d + "/o.json"
    json.dump({"meta": {}, "runs": runs}, open(M.RECORDS, "w"))
    o = M.read()
    return o["V-2"]["verdict"], o

v, o = read(runs_ok()); print("real-structure records, nothing about W3/W4 divergence ->", v, "| A:", {k: o["A"][k] for k in ("divergence", "reading")})
r = runs_ok(); k = next(k for k, fn, kw in M.jobs(("W1",))); r[k].update(steps=5, series=r[k]["series"][:5])
print("W1 run with only 5 steps recorded, not marked blew ->", read(r)[0])
r = runs_ok(); k = next(k for k, fn, kw in M.jobs(("W2a",))); r[k].update(series=[s for s in r[k]["series"] if not (0.4 * r[k]["t_end"] < s[0] < 0.45 * r[k]["t_end"])])
print("W2a record with a gap ->", read(r)[0])
# the W1 gate of 12.4 (#247-like: late max >= 10 x early, >= 1e-10, not lower at tol 1e-12)
r = runs_ok()
for k, fn, kw in M.jobs(("W1",)):
    r[k].update(dev_max=5e-9, series=[(i / 80 * 2.7, 1e-11 if i < 58 else 5e-9) for i in range(80)])
v, o = read(r); print("W1 with the #247 behaviour (5e-9 after 0.72 T, same at 1e-12) -> verdict", v, "| W1 keys:", sorted(o["W1"]))
