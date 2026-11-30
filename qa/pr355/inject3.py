"""E: fault injection on the 11.11 reading (synthetic fields, the real job list)."""
import sys, os, json, tempfile
sys.path.insert(0, os.getcwd())
import numpy as np
from prototypes.mac_v1 import controls as K

def make(skip=(), diverged=(), scale_ignored=False):
    d = tempfile.mkdtemp()
    K.FIELDS = os.path.join(d, "f"); os.makedirs(K.FIELDS)
    K.RECORDS = os.path.join(d, "rec.json"); K.READ_OUT = os.path.join(d, "read.json")
    runs = {}
    for j in K.jobs(("C",)):
        k = j["key"]; ctl = k.split("|")[0]
        if any(k.startswith(s) for s in skip): continue
        n = j["n"]
        order = 1 if ctl.startswith(("K2", "K3", "K4")) else 2
        e = j["dt"] ** order
        if ctl.endswith("_r1") or ctl == "K5a": e += 1e-16
        if ctl.endswith("_r2"): e -= 1e-16
        np.savez(K._path(k), key=np.array(k), **{x + "_t%g" % t: np.full((n, n), e) for x in "uv" for t in j["times"]})
        runs[k] = {"error": "diverged"} if any(k.startswith(s) for s in diverged) else {"steps": 1}
    json.dump({"meta": {}, "runs": runs}, open(K.RECORDS, "w"))
    return K.read()["summary"]

def show(title, s, keys):
    print(title)
    for k in keys:
        v = s.get(k)
        print("    %-14s %s" % (k, None if v is None else (v.get("condition_met"), v.get("note", ""))))

KEYS = ("K1a|C", "K1b_ssp|C", "K2b_e2|C", "K3b_ssp|0.01|C", "K5|K1a|C", "K5|K1b_ssp|C")
show("clean", make(), KEYS)
one = K.key("K1b_ssp_r2", "C", 0.005, 128, 1 / 8192)
show("one rounding run of the explicit controls absent", make(skip=(one,)), KEYS)
show("the same run diverged (old file kept)", make(diverged=(one,)), KEYS)
show("one rounding run of K1a absent", make(skip=(K.key("K1a_r1", "C", 0.01, 64, 1 / 512),)), KEYS)
show("one 1e-13 run (K5a) absent", make(skip=(K.key("K5a", "C", 0.01, 64, 1 / 512),)), KEYS)
show("all K3b_ssp eps 0.01 absent", make(skip=("K3b_ssp|0.01",)), KEYS)
show("all explicit controls of 11.11 absent", make(skip=("K1b_ssp", "K2b_e2", "K3b_ssp")), KEYS)
