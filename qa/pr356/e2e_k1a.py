"""E: v1.read() end to end on synthetic records and fields of the planned 222 runs (no solver run of a planned job)."""
import sys, os, json, tempfile, math
sys.path.insert(0, os.getcwd())
import numpy as np
from prototypes.mac_v1 import controls as K, v1
v1.e1 = lambda *a, **k: [{"iterations": 6}, {"iterations": 8}]
J = v1.jobs()
CJ = [j for j in K.jobs() if j["key"].split("|")[0] in ("K1a", "K5a", "K1a_r1", "K1a_r2")]

def make(case, ccase=lambda r: None):
    d = tempfile.mkdtemp(); K.FIELDS = os.path.join(d, "f"); os.makedirs(K.FIELDS)
    v1.RECORDS = os.path.join(d, "rec.json"); v1.READ_OUT = os.path.join(d, "read.json")
    runs = {}
    for j in J:
        k, ctl, n = j["key"], j["key"].split("|")[0], j["n"]
        per = j["flow"] in ("mix", "tg")
        r = {"steps": 10, "divergence_max": 1e-13}
        if per: r.update(momentum_change=1e-14, a2_ii_ratio_max=0.1, a2_delta_final=1e-13, a2_delta_max=1e-13, helmholtz_solves=100)
        if j.get("lid"):
            r.update(steady=True, t=1.0)
            np.savez(K._path(k), key=np.array(k), u_steady=np.zeros((n + 1, n)), v_steady=np.zeros((n, n + 1)))
        else:
            su, sv = ((n, n), (n, n)) if per else ((n + 1, n), (n, n + 1))
            ex = v1._exact(j["flow"], n, j["nu"], j["times"][0])
            f = {}
            for t in j["times"]:
                ex = v1._exact(j["flow"], n, j["nu"], t)
                e = j["dt"] ** 2 + (1.0 / n) ** 2 + (1e-17 if ctl == "V1_r1" else -1e-17 if ctl == "V1_r2" else 0)
                f["u_t%g" % t], f["v_t%g" % t] = ex[0] + e, ex[1] + e
            np.savez(K._path(k), key=np.array(k), **f)
        runs[k] = r
    K.RECORDS = os.path.join(d, "controls.json")
    cr = {}
    for j in CJ:
        k, n, ctl = j["key"], j["n"], j["key"].split("|")[0]
        per = j["flow"] == "mix"
        su, sv = ((n, n), (n, n)) if per else ((n + 1, n), (n, n + 1))
        f = {}
        for t in j["times"]:
            e = j["dt"] ** 2 + (1e-17 if ctl == "K1a_r1" else -1e-17 if ctl == "K1a_r2" else 0)
            f["u_t%g" % t], f["v_t%g" % t] = np.full(su, e), np.full(sv, e)
        np.savez(K._path(k), key=np.array(k), **f)
        cr[k] = {"steps": 1}
    ccase(cr)
    json.dump({"meta": {}, "runs": cr}, open(K.RECORDS, "w"))
    case(runs)
    json.dump({"meta": {}, "runs": runs}, open(v1.RECORDS, "w"))
    o = v1.read()
    return o["V-1"]

def pick(pred): return next(j["key"] for j in J if pred(j["key"]))
cases = {
    "all fine": lambda r: None,
    "one D3 run absent": lambda r: r.pop(pick(lambda k: k.startswith("D3"))),
    "one C4tg run diverged": lambda r: r.update({pick(lambda k: k.startswith("C4tg")): {"error": "diverged"}}),
    "one B1 run not steady": lambda r: r[pick(lambda k: k.startswith("B1|") and k.endswith("c=0.5"))].update(steady=False),
    "one periodic run A2-ii ratio 1.5": lambda r: r[pick(lambda k: k.startswith("V1|C"))].update(a2_ii_ratio_max=1.5),
    "one V1 rounding run absent": lambda r: r.pop(pick(lambda k: k.startswith("V1_r1|D"))),
    "B2 diverged (record row)": lambda r: r.update({pick(lambda k: k.startswith("B2|") and k.endswith("c=0.5")): {"error": "diverged"}}),
}
for name, c in cases.items():
    v = make(c)
    print("%-34s V-1 = %s  %s" % (name, v["V-1"], {k: x for k, x in v["rows"].items() if x != "予測の内"}))
v = make(lambda r: None, lambda cr: cr.pop(next(k for k in cr if k.startswith("K1a_r1|D"))))
print("%-34s V-1 = %s  %s" % ("one K1a floor run absent (D)", v["V-1"], {k: x for k, x in v["rows"].items() if x != "予測の内"}))
