"""E: issue 247 — row R1 of the four v3 records recomputed from the runs: (a) least-squares slope over N >= 96 of the
max and RMS errors at t = 1/8, 1/4, 1/2 >= 1.8; (b) h order of a1 = |u(dt) - u(dt/2)| / (dt - dt/2) over N = 64-128 and
128-256, both CFL pairs, nu = 0.01 and 0.05, >= 0.8. No judge or case module. cwd = a checkout with the records."""
import collections, gzip, json, math
GRIDS = [32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256]
FLOWS = [("tg", 0.0), ("asym", 0.0), ("mix", 0.0), ("tg", 0.01), ("asym", 0.01), ("mix", 0.01), ("mix", 0.05)]
def slope(x, y):
    X = [math.log(a) for a in x]; Y = [math.log(b) for b in y]; mx = sum(X) / len(X); my = sum(Y) / len(Y)
    return -sum((a - mx) * (b - my) for a, b in zip(X, Y)) / sum((a - mx) ** 2 for a in X)
def usable(r, t):
    c = r.get("completion") or {}; s = r.get("solves") or {}
    return not any(r.get(k) for k in ("error", "diverged", "failed")) and c.get("reached") and not c.get("nan") and c["t"] >= t - 1e-9 \
        and (s.get("pressure") or {}).get("solves") and not any(v.get("unconverged") or v.get("nonfinite") for v in s.values())
for f in ("r0", "r0min", "cb", "bas"):
    d = json.load(gzip.open("docs/figures/v3_%s.json.gz" % f, "rt")); R = d["runs"]; M = d["rows"]["R1"]["measures"]
    mine, vals, missing, lower = {}, {}, [], []
    for flow, nu in FLOWS:
        missing += [n for n in GRIDS if "R1a|%s|%s|%d" % (flow, nu, n) not in R]
        big = [n for n in GRIDS if n >= 96]; runs = [R["R1a|%s|%s|%d" % (flow, nu, n)] for n in big]
        ok = all(usable(r, 0.5) for r in runs)
        for i, t in enumerate((0.125, 0.25, 0.5)):
            assert all(r["errors"][i]["t"] == t for r in runs)
            for q in ("max", "rms"):
                es = [r["errors"][i][q] for r in runs]; k = "a|%s|%s|%s|t%s" % (flow, nu, q, t)
                s = slope(big, es); vals[k] = s; mine[k] = ("PASS" if s >= 1.8 else "FAIL") if ok else "INVALID"
                # a reading the design does not ask for: the slope of each neighbouring pair of grids
                lower.append(min(math.log(es[j] / es[j + 1]) / math.log(big[j + 1] / big[j]) for j in range(len(big) - 1)) - s)
    rms_rows = {}
    for nu in (0.01, 0.05):
        for ip, pair in enumerate(("0.5/0.25", "0.25/0.125")):
            runs = [R["R1b|%s|%d" % (nu, n)] for n in (64, 128, 256)]; ok = all(usable(r, 0.5) for r in runs)
            for q in ("max", "rms"):
                a = [r["pairs"][ip][q] / (r["pairs"][ip]["dt"] - r["pairs"][ip]["dt_half"]) for r in runs]
                o = [math.log2(a[0] / a[1]), math.log2(a[1] / a[2])]
                if q == "max":
                    k = "b|%s|CFL %s" % (nu, pair); vals[k] = min(o); mine[k] = ("PASS" if min(o) >= 0.8 else "FAIL") if ok else "INVALID"
                else:
                    rms_rows["%s %s" % (nu, pair)] = round(min(o), 2)
    diff = [(k, mine.get(k), (M.get(k) or {}).get("status")) for k in set(mine) | set(M) if mine.get(k) != (M.get(k) or {}).get("status")]
    dv = max(abs(vals[k] - M[k]["value"]) for k in vals if M[k].get("value") is not None)
    print("%-6s R1 record %-5s | mine %s | differences %d %s | largest value difference %.1e | grids missing %d" % (f, d["rows"]["R1"]["status"], dict(collections.Counter(mine.values())), len(diff), diff[:3], dv, len(missing)))
    a = {k: v for k, v in vals.items() if k.startswith("a|")}; b = {k: v for k, v in vals.items() if k.startswith("b|")}
    print("       (a) slopes %.2f .. %.2f | (b) h orders, max norm %s | the same in RMS %s" % (min(a.values()), max(a.values()), {k[2:].replace("CFL ", ""): round(v, 2) for k, v in b.items()}, rms_rows))
    by = collections.defaultdict(list)
    for k, v in a.items(): by["%s nu=%s" % tuple(k.split("|")[1:3])].append(v)
    print("       (a) failing flows:", {k: "%.2f..%.2f" % (min(v), max(v)) for k, v in by.items() if min(v) < 1.8})
