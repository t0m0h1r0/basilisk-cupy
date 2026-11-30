"""E: fault injection on prototypes.mac_v1.controls reading (synthetic fields, no solver)."""
import sys, os, json, tempfile, collections
sys.path.insert(0, os.getcwd())
import numpy as np
from prototypes.mac_v1 import controls as K
R = K._reading_module()
dts = K.CONF["C"]["dts"]
rng = np.random.default_rng(1)

def fields(k, noise):
    p = dict(s.split("=") for s in k.split("|") if "=" in s)
    n, dt = int(p["n"]), 1.0 / float(p["dt"].split("/")[1])
    x = (np.arange(n) + 0.5) / n; X, Y = np.meshgrid(x, x, indexing="ij")
    e = dt ** 2 * (1 + 0.5 * np.sin(2 * np.pi * X) * np.cos(2 * np.pi * Y))
    if k.startswith("K5"):
        e = e + noise * rng.standard_normal(e.shape)
    return e, e.copy()

def count(rows):
    return dict(collections.Counter(r.get("verdict", r.get("status")) for r in rows))

orig = K.load
# 1: floor large (every difference below it): the rows must be unreadable
K.load = lambda k, t: fields(k, 1e-6)
print("floor present, large      :", count(K.verdicts("K1a", "C", 0.01, ("K1a", "K5a"), R)))
# 2: one 1e-13 rerun absent (diverged / did not converge / not run): the floor is unknown
K.load = lambda k, t: None if (k.startswith("K5") and k.endswith("1/8192")) else fields(k, 1e-6)
rows = K.verdicts("K1a", "C", 0.01, ("K1a", "K5a"), R)
print("one floor run absent      :", count(rows), "floor =", rows[0]["floor"])
print("   judge:", K.judge(rows, ["C"]))
K.load = orig
# 3: the record says diverged but an older field file of the same key is still in FIELDS
d = tempfile.mkdtemp()
K.FIELDS = os.path.join(d, "f"); os.makedirs(K.FIELDS)
K.RECORDS = os.path.join(d, "rec.json"); K.READ_OUT = os.path.join(d, "read.json")
runs = {}
for j in K.jobs(("C",)):
    runs[j["key"]] = dict(key=j["key"])
    u, v = fields(j["key"], 0.0)
    np.savez(os.path.join(K.FIELDS, j["key"].replace("|", "_").replace("/", "-") + ".npz"),
             **{"u_t%g" % t: u for t in j["times"]}, **{"v_t%g" % t: v for t in j["times"]})
bad = K.key("K1a", "C", 0.01, 128, dts[0])
runs[bad]["error"] = "diverged at step 7"
json.dump({"meta": {}, "runs": runs}, open(K.RECORDS, "w"))
o = K.read()
print("diverged in record, stale file:", o["summary"]["K1a|C"], "| errors listed:", list(o["errors"]))
# 4: a whole configuration absent from the record
print("configurations in summary when D never ran:", sorted({k.split('|')[-1] for k in o["summary"]}))
print("K5 entries in summary:", [k for k in o["summary"] if k.startswith("K5")])
