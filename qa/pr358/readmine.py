"""E: v1.read() on E's own runs and fields (argv[1]); then compare with the published record and reading."""
import sys, os, json, math
S = sys.argv[1]
sys.path.insert(0, os.getcwd())
from prototypes.mac_v1 import v1
pub_rec = json.load(open(v1.RECORDS))["runs"]; pub = json.load(open(v1.READ_OUT))
mine_rec = json.load(open(S + "/main.json"))
json.dump({"meta": {}, "runs": mine_rec}, open(S + "/main_wrapped.json", "w"))
v1.RECORDS = S + "/main_wrapped.json"; v1.READ_OUT = S + "/main_read.json"
v1.read()
mine = json.load(open(v1.READ_OUT))

def walk(a, b, path, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in set(a) | set(b):
            walk(a.get(k), b.get(k), path + (k,), out)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, path + (i,), out)
    elif isinstance(a, float) and isinstance(b, float):
        rel = abs(a - b) / max(abs(a), abs(b), 1e-300)
        if rel > out["worst"][0]: out["worst"] = (rel, path)
    elif a != b:
        out["diff"].append((path, a, b))

for sec in ("rows", "conclusion", "A", "B", "B1_row", "V-1", "C4_D4", "E1", "absolute_errors"):
    o = {"worst": (0.0, ()), "diff": []}
    walk(pub[sec], mine[sec], (), o)
    print("%-16s non-float differences %d %s | largest relative float difference %.1e %s" % (sec, len(o["diff"]), o["diff"][:2], o["worst"][0], o["worst"][1][-3:]))
skip = ("seconds",)
o = {"worst": (0.0, ()), "diff": []}
walk({k: {x: y for x, y in r.items() if x not in skip} for k, r in pub_rec.items()}, {k: {x: y for x, y in r.items() if x not in skip} for k, r in mine_rec.items()}, (), o)
print("records          non-float differences %d %s | largest relative float difference %.1e %s" % (len(o["diff"]), o["diff"][:2], o["worst"][0], o["worst"][1]))
