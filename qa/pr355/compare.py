"""E: N = 64 re-run at the record's commit vs. the record (d, floor parts, init_diff) and vs. E's 686b394 fields."""
import json, sys, glob, os, numpy as np
sys.path.insert(0, os.getcwd())
from prototypes.mac_v1 import controls as K
S, Q = sys.argv[1], sys.argv[2]
rec = json.load(open("docs/figures/mac_v1_controls.json"))["runs"]
new = json.load(open(S + "/rerun.json"))
print("re-run", len(new), "init_diff mismatch", sum(1 for k, r in new.items() if rec[k].get("init_diff") is not None and rec[k]["init_diff"] != r["init_diff"]),
      "status mismatch", sum(1 for k, r in new.items() if bool(r.get("error")) != bool(rec[k].get("error"))))
f = lambda d, k: np.load(d + "/fields/" + k.replace("|", "_").replace("/", "-") + ".npz")
same = tot = 0
for k in new:
    if k.split("|")[0] in ("K1a", "K5a"):
        a, b = f(S, k), f(Q, k); tot += 1
        same += all(np.array_equal(a[x], b[x]) for x in b.files if x.startswith(("u_", "v_")))
print("K1a/K5a N=64: 686b394 vs f1c16c0+ fields bit-identical", same, "/", tot)
o = json.load(open("docs/figures/mac_v1_controls_read.json"))
worst = dict(d=0.0, floor=0.0); cnt = 0
for r in o["rows"]:
    ctl = r["control"]
    if r.get("n") != 64 or ctl.split("|")[0] not in ("K1a", "K1b_ssp", "K2b_e2", "K3b_ssp"): continue
    c, nu, t = r["conf"], r["nu"], r["t"]
    dts = K.CONF[c]["dts"]; m = K.region_masks(K.CONF[c]["flow"], 64)[r["region"]]
    def v(name, dt):
        z = f(S, K.key(name, c, nu, 64, dt)); return np.concatenate([z["u_t%g" % t][m[0]], z["v_t%g" % t][m[1]]])
    nm = (lambda x: np.abs(x).max()) if r["norm"] == "max" else (lambda x: np.sqrt(np.mean(x * x)))
    fs = [v(ctl, dt) for dt in dts]
    for i in range(4):
        worst["d"] = max(worst["d"], abs(nm(fs[i] - fs[i + 1]) - r["d"][i]) / r["d"][i])
    for name, val in r["floor_parts"].items():
        a, b = name.split(":")[1].split("-")
        mine = max(nm(v(a, dt) - v(b, dt)) for dt in dts)
        ref = val[r["norm"]]
        worst["floor"] = max(worst["floor"], abs(mine - ref) / (ref or 1))
    cnt += 1
print("rows compared", cnt, "worst relative difference", worst)
