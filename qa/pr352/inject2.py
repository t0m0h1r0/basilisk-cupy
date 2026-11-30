"""E: fault injection on the fixed reading tool (59acac9) with the full run layout (both nu), synthetic fields."""
import sys, os, json, tempfile
sys.path.insert(0, os.getcwd())
import numpy as np
from prototypes.mac_v1 import controls as K

def make(confs, power=2, floor=1e-16, skip=(), diverged=(), stale_keep=True):
    d = tempfile.mkdtemp()
    K.FIELDS = os.path.join(d, "f"); os.makedirs(K.FIELDS)
    K.RECORDS = os.path.join(d, "rec.json"); K.READ_OUT = os.path.join(d, "read.json")
    runs = {}
    for j in K.jobs(confs):
        k = j["key"]
        if k in skip: continue
        n = j["n"]; periodic = j["conf"] == "C"
        su, sv = ((n, n), (n, n)) if periodic else ((n + 1, n), (n, n + 1))
        p = 2 if not k.startswith(("K2", "K3", "K4")) else 1
        e = j["dt"] ** p + (floor if k.startswith("K5") else 0.0)
        f = {}
        for t in j["times"]:
            f["u_t%g" % t] = np.full(su, e); f["v_t%g" % t] = np.full(sv, e)
        np.savez(K._path(k), key=np.array(k), **f)
        runs[k] = {"error": "diverged at step 3"} if k in diverged else {"steps": 1}
    json.dump({"meta": {}, "runs": runs}, open(K.RECORDS, "w"))
    return K.read()["summary"]

def show(s, keys):
    for k in keys: print("    %-12s %s" % (k, {x: s[k].get(x) for x in ("condition_met", "note", "counts")} if "counts" in s[k] else s[k]))

dt = K.CONF["C"]["dts"]
print("clean");                       show(make(("C",)), ("K1a|C", "K5|K1a|C"))
print("one floor run absent (C)");    show(make(("C",), skip=(K.key("K5a", "C", 0.01, 64, dt[4]),)), ("K1a|C", "K5|K1a|C"))
print("one diverged, old file kept"); show(make(("C",), diverged=(K.key("K1a", "C", 0.01, 128, dt[0]),)), ("K1a|C",))
dd = K.CONF["D"]["dts"]
print("D: 4th difference below 300x floor in all band groups of nu = 0.05 (floor injected in the band only)")
orig = K.load
def load(k, t):
    f = orig(k, t)
    if f is not None and k.startswith("K5a|D|nu=0.05"):
        n = f[0].shape[1]; m = K.region_masks("box", n)["band"]
        u, v = f[0].copy(), f[1].copy(); d4 = dd[3] ** 2 - dd[4] ** 2
        u[m[0]] += d4 / 100; v[m[1]] += d4 / 100
        return u, v
    return f
K.load = load
s = make(("D",), floor=0.0); show(s, ("K1a|D", "K5|K1a|D")); K.load = orig
