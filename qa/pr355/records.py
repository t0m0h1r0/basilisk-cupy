import json, sys, collections
S = sys.argv[1]
a = json.load(open(S + "/rec_old.json")); b = json.load(open("docs/figures/mac_v1_controls.json"))
A, B = a["runs"], b["runs"]
print("old", len(A), "new total", len(B), "removed", len(set(A) - set(B)), "changed", sum(1 for k in A if A[k] != B[k]), "meta same", a["meta"] == b["meta"])
N = {k: B[k] for k in set(B) - set(A)}
print("added", len(N), "commits", collections.Counter(str(r.get("commit"))[:7] for r in N.values()), "errors", sum(1 for r in N.values() if r.get("error")))
print(collections.Counter(k.split("|")[0] for k in N))
o = json.load(open("docs/figures/mac_v1_controls_read.json")); old = json.load(open(S + "/read_old.json"))
ids = lambda r: (r["control"], r["conf"], r["nu"], r.get("n"), r["t"], r["region"], r.get("norm"))
O = {ids(r): r for r in old["rows"]}; M = {ids(r): r for r in o["rows"]}
print("rows old", len(O), "new", len(M), "old rows missing now", len(set(O) - set(M)))
changed = [k for k in O if k in M and (O[k].get("verdict") != M[k].get("verdict") or O[k].get("d") != M[k].get("d") or O[k].get("r") != M[k].get("r"))]
print("old rows with changed verdict/d/r", len(changed), changed[:3])
fl = collections.Counter(); z = []
for r in o["rows"]:
    for name, v in (r.get("floor_parts") or {}).items():
        if name.startswith("round:") and v["max"] == 0: z.append(ids(r))
print("rows with a zero rounding pair", len(z), collections.Counter((k[0].split('|')[0], k[1]) for k in z))
for ctl in ("K1a", "K1b_ssp"):
    for c in ("C", "D"):
        rr = [r for r in o["rows"] if r["control"] == ctl and r["conf"] == c and r["norm"] == "max"]
        print(ctl, c, "floor max range %.1e..%.1e" % (min(r["floor_max"] for r in rr), max(r["floor_max"] for r in rr)),
              "min d4/floor %.0f" % min(r["d"][3] / r["floor_max"] if r["floor_max"] else 1e18 for r in rr), "min d4 %.1e" % min(r["d"][3] for r in rr))
for k, v in o["summary"].items(): print(k, v["condition_met"], v.get("counts", v.get("per_region")), v.get("note", ""))
d = [r["init_diff"] for r in N.values() if r["key"].split("|")[0].endswith(("_r1", "_r2"))]
z0 = [r["key"] for r in N.values() if r["key"].split("|")[0].endswith(("_r1", "_r2")) and r["init_diff"] == 0]
print("floor runs", len(d), "init diff %.1e..%.1e" % (min(d), max(d)), "zero init diff", len(z0), z0[:4])
