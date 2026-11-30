"""E: independent reading of V-1 (design/319 10.6, 11.2, 11.2a, 11.11, 10.13) from a record file and a read file.
usage: judge.py <main record json> <main read json>"""
import json, sys, math, collections
rec = json.load(open(sys.argv[1])); rec = rec.get("runs", rec); o = json.load(open(sys.argv[2]))
rows = [r for r in o["rows"] if r["control"] == "V1"]
D = {(r["conf"], r["nu"], r["n"], r["t"], r["region"], r["norm"]): r for r in rows}
def floors(r):
    p = r["floor_parts"]; assert len(p) == 6, sorted(p)
    full = {q: max(v[q] for v in p.values()) for q in ("max", "rms")}
    own = {q: p["tol:V1-V1t13"][q] for q in ("max", "rms")}
    return full, own
def read(r, a, b, fl, flmax, d4):
    d = r["d"]; rs = [d[i] / d[i + 1] for i in range(3)]; qs = [x / y for x, y in zip(a["d"], b["d"])]
    if min(d) < 30 * fl: return "unread"
    ok = d4 >= 300 * flmax; pc, pf = r["phi3_coarse"], r["phi3_fine"]
    pr = "pass" if pf <= 0.1 else ("stop" if 1.5 * pc <= pf <= 3 * pc else "unv")
    if min(rs) <= 2.5 or (ok and pr == "stop"): return "stop"
    if all(3.3 <= x <= 4.7 for x in rs) and all(x >= 0.8 for x in qs):
        return ("inside" if pr == "pass" else "unv") if ok else "unread"
    return "unv"
by = collections.defaultdict(list); st = collections.defaultdict(list); worst = 1e99
for k, r in D.items():
    conf, nu, n, t, reg, q = k
    other = D[(conf, nu, 192 - n, t, reg, q)]; a, b = (r, other) if n == 64 else (other, r)
    m = D[(conf, nu, n, t, reg, "max")]
    f, own = floors(r); fm, ownm = floors(m)
    row = {"all": "C1", "interior": "D1", "band": "D2"}[reg]
    by[row].append((read(r, a, b, f[q], fm["max"], m["d"][3]), read(r, a, b, own[q], ownm["max"], m["d"][3])))
    st[row].append((r["r"], r["q"], r["phi3_fine"]))
    worst = min(worst, m["d"][3] / fm["max"])
res = {}
for row, v in sorted(by.items()):
    c = collections.Counter(x for x, _ in v); un = [x for x in v if x[0] == "unread"]
    if c["stop"]: res[row] = "bad"
    elif len(un) > len(v) / 4 or any(o_ not in ("unread", "inside") for _, o_ in un) or any(x not in ("inside", "unread") for x, _ in v): res[row] = "unv"
    else: res[row] = "pass"
    rs = [x for s in st[row] for x in s[0]]; qs = [x for s in st[row] for x in s[1]]; ph = [s[2] for s in st[row]]
    print("%s rows %d %s -> %s   r %.2f..%.2f q %.2f..%.2f phi_fine %.4f..%.4f" % (row, len(v), dict(c), res[row], min(rs), max(rs), min(qs), max(qs), min(ph), max(ph)))
print("smallest (4th difference / floor) %.0f" % worst)
# planned list: re-derived from design/319 10.3a, not from the tool
plan = []
for conf, nus, dts in (("C", (0.01, 0.05), range(9, 14)), ("D", (0.05, 0.18), range(10, 15))):
    for nu in nus:
        for n in (64, 128):
            for k in dts:
                plan += ["%s|%s|nu=%g|n=%d|dt=1/%d" % (c, conf, nu, n, 2 ** k) for c in ("V1", "V1t13", "V1_r1", "V1_r2") + (("D3",) if conf == "D" else ())]
plan += ["C4tg|T|nu=0|n=%d|dt=1/8192" % n for n in (64, 128)]
plan += ["%s|lid|nu=%g|n=%d|c=%g" % (b, nu, n, c) for b in ("B1", "B2") for nu in (0.1, 4.0) for n in (32, 64) for c in (0.5, 0.25, 0.125, 0.0625, 1 / 64)]
missing = [k for k in plan if k not in rec]; err = [k for k in plan if k in rec and rec[k].get("error")]
print("planned (E's list) %d, record %d, missing %d, error %d" % (len(plan), len(rec), len(missing), len(err)))
div = max(r["divergence_max"] for r in rec.values()); who = max(rec, key=lambda k: rec[k]["divergence_max"])
print("A1 max %.2e (%s) %s" % (div, who, "pass" if div <= 1e-9 and not missing and not err else "FAIL"))
per = [k for k in plan if k.split("|")[1] in ("C", "T")]
ii = max(rec[k]["a2_ii_ratio_max"] for k in per); dm = [rec[k]["a2_delta_max"] for k in per]
iii = []
for nu in (0.01, 0.05):
    for n in (64, 128):
        rr = [rec["V1|C|nu=%g|n=%d|dt=1/%d" % (nu, n, 2 ** k)] for k in range(9, 14)]
        if all(x["a2_delta_final"] > 1e-12 for x in rr):
            v = [x["a2_delta_final"] / x["helmholtz_solves"] for x in rr]; iii.append(max(v) / min(v))
        else: iii.append(None)
nh = collections.Counter(round(rec[k]["helmholtz_solves"] / rec[k]["steps"], 2) for k in per)
i = o["A"]["A2_i"]; over = sum(r["mean_change"] > r["n"] * 2.220446049250313e-16 * r["field_max"] for r in i["rows"])
print("A2 periodic runs %d: ii ratio max %.3f; iii %s; A2-i rows %d over %d; solves/step %s; delta_max > 1e-12 in %d runs, max %.2e" % (len(per), ii, ["%.3f" % x if x else x for x in iii], len(i["rows"]), over, dict(nh), sum(x > 1e-12 for x in dm), max(dm)))
bad_ii = [k for k in per if rec[k]["a2_delta_max"] > (1e-12 + rec[k]["helmholtz_solves"] * rec[k]["n"] * 2.22e-16)]
print("final bound exceeded:", len(bad_ii))
print("lid: steady", sum(bool(rec[k].get("steady")) for k in plan if k.startswith("B1")), "/ 20 (B1);", "not steady B2:", [k.split("|",2)[2] for k in plan if k.startswith("B2") and not rec[k].get("steady")])
print("tool conclusion:", o["V-1"]["V-1"], o["V-1"]["rows"])
d3 = [r for r in o["rows"] if r["control"] == "D3"]
print("D3", len(d3), collections.Counter(r["verdict"] for r in d3))
for k in ("C4_D4",):
    for kk, v in o[k].items(): print("  ", kk, {x: (round(y, 2) if isinstance(y, float) else y) for x, y in v.items()})
f = collections.defaultdict(list)
for k, v in o["F"].items():
    f[(v.get("row"), v.get("reading"))].append((k, v.get("ratio")))
for k, v in sorted(f.items(), key=str):
    print("F", k, len(v), "ratio %.2f..%.2f" % (min(x for _, x in v), max(x for _, x in v)) if v[0][1] else "", sorted({"|".join(a.split("|")[1:3]) for a, _ in v}))
