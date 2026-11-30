"""E: issue 247 — rows R10, R11, S3, A5 recomputed from the runs of the four v3 records (no judge or case module).
cwd = a checkout with the records."""
import collections, gzip, itertools, json, math
fin = lambda x: isinstance(x, (int, float)) and math.isfinite(x)
def state(r, bad_fail=False):
    if r is None: return "MISSING"
    if r.get("not_run"): return "NOT RUN"
    if r.get("error") or r.get("invalid_reference"): return "INVALID"
    if r.get("diverged"): return "FAIL"
    c = r.get("completion") or {}
    if r.get("failed") or r.get("blew") or c.get("nan") or not c.get("reached"): return "FAIL" if bad_fail else "INVALID"
    s = r.get("solves") or {}
    if not (s.get("pressure") or {}).get("solves"): return "MISSING"
    if any(v.get("unconverged") or v.get("nonfinite") for v in s.values()): return "INVALID"
    return None
worst = lambda sts: sorted(sts, key=["INVALID", "MISSING", "NOT RUN", "FAIL", "PASS"].index)[0]
for f in ("r0", "r0min", "cb", "bas"):
    d = json.load(gzip.open("docs/figures/v3_%s.json.gz" % f, "rt")); R, rows = d["runs"], d["rows"]; me = d["config"]["name"]
    mine = {}
    # R10: errors fall at every refinement, at the 3 times; both face viscosities
    for mean, kind, ratio, pos in itertools.product(("arithmetic", "harmonic"), ("couette/accel", "poiseuille/force"), ((1.0, 1.0), (1.0, 55.0), (1000.0, 55.0), (1000.0, 1.0)), ("face", "centre", "0.3h")):
        if kind.startswith("poiseuille") and pos == "face": continue
        name = "%s|%s|%s|%s" % (mean, kind, ratio, pos); sts, e = [], []
        for n in (16, 32, 64, 128):
            r = R.get("R10|%s|%d" % (name, n)); st = state(r, True)
            if st: sts.append(st); continue
            e.append([x["error"]["all"]["L2"] for x in r["rows"]])
        mine["R10|" + name] = worst(sts) if sts else ("PASS" if all(e[i + 1][k] < e[i][k] for i in range(3) for k in range(3)) else "FAIL")
    # R11
    for n in (32, 64, 128):
        r = R.get("R11|%s|1|%d" % (me, n)); st = state(r)
        mine["R11|case1|%d|mass" % n] = st or ("PASS" if r["monitor"]["mass_max"] <= 1e-10 else "FAIL")
        dv, dy = (abs(r["v_max"] / 0.2417 - 1), abs(r["yc_end"] / 1.081 - 1)) if not st else (None, None)
        mine["R11|case1|%d|values" % n] = st or ("PASS" if n < 64 or (dv <= 0.01 and dy <= 0.01) else "FAIL")
    a, b = R["R11|%s|1|32" % me], R["R11|%s|1|128" % me]
    mine["R11|case1|not_increasing"] = "PASS" if abs(b["v_max"] / 0.2417 - 1) <= abs(a["v_max"] / 0.2417 - 1) and abs(b["yc_end"] / 1.081 - 1) <= abs(a["yc_end"] / 1.081 - 1) else "FAIL"
    others = [c for c in ("r0", "conserving-base", "basilisk") if c != me and not (me == "r0-min" and c == "r0") and "R11|%s|2|32" % c in R]
    for n in (32, 64, 128):
        r = R.get("R11|%s|2|%d" % (me, n)); st = state(r, True)
        mine["R11|case2|%d|umax" % n] = "PASS" if r and r["monitor"]["umax_max"] <= 10 * math.sqrt(0.98 * 0.5) else "FAIL"
        if st: mine["R11|case2|%d" % n] = st; continue
        cmpv, absent = [], False
        for c in others:
            o = R.get("R11|%s|2|%d" % (c, n)); s2 = state(o, True)
            if s2 is None: cmpv.append(abs(r["v_max"] / o["v_max"] - 1) <= 0.01 and abs(r["yc_end"] / o["yc_end"] - 1) <= 0.01)
            elif s2 in ("MISSING", "INVALID", "NOT RUN") or not (o.get("diverged") or o.get("blew") or (o.get("completion") or {}).get("nan")): absent = True
        mine["R11|case2|%d" % n] = "MISSING" if absent else ("PASS" if all(cmpv) else "FAIL")
    # S3
    iii = []
    for nv, boost in itertools.product(((0, 1), (1, 1), (1, 2)), (False, True)):
        tag = "%s|%s" % (nv, boost); runs, sts = {}, []
        for N in (32, 64, 128, 256):
            r = R.get("S3|%s|%d" % (tag, N)); st = state(r)
            if st or len(r.get("rows") or []) != 3: sts.append(st or "MISSING")
            else: runs[N] = r
        if sts:
            for p in ("i", "ii", "iii"): mine["S3|%s|%s" % (tag, p)] = worst(sts)
            continue
        m = [r["monitor"] for r in runs.values()]
        mine["S3|%s|i" % tag] = "PASS" if max(x["mass_max"] for x in m) <= 1e-10 and max(x["momentum_max"] for x in m) <= 1e-9 and max(x["divergence_max"] for x in m) <= 1e-8 else "FAIL"
        e = {N: [x["all"]["L2"] for x in r["rows"]] for N, r in runs.items()}
        mine["S3|%s|ii" % tag] = "PASS" if all(e[b][k] < e[a][k] for a, b in ((32, 64), (64, 128), (128, 256)) for k in range(3)) else "FAIL"
        gap = [runs[N]["rows"][-1]["gap"] for N in (32, 64, 128, 256)]
        long, bad = [], []
        for N in (64, 128):
            r = R.get("S3long|%s|%d" % (tag, N)); st = state(r)
            if st or len(r.get("rows") or []) != 5: bad.append(st or "MISSING"); continue
            x = [row["gap_max_since_last"] for row in r["rows"]]; long.append((max(x[:3]), max(x[3:])))
        if bad: mine["S3|%s|iii" % tag] = worst(bad); continue
        mono = all(q < p for p, q in zip(gap, gap[1:])); acc = all(b <= 1.1 * a for a, b in long)
        mine["S3|%s|iii" % tag] = "PASS" if mono and acc else "FAIL"
        iii.append((tag, mine["S3|%s|iii" % tag], mono, acc, max(gap), max(max(p) for p in long)))
    # A5
    a, b = R.get("A5|None"), R.get("A5|1e-07"); st = [s for s in (state(a), state(b)) if s]
    mine["A5|tg"] = worst(st) if st else ("PASS" if abs(b["err_max"] / a["err_max"] - 1) <= 0.01 else "FAIL")
    rec = {}
    for row in ("R10", "R11", "S3", "A5"):
        for k, v in rows[row]["measures"].items():
            if k.startswith("run|") or k in ("face position (Poiseuille)", "shape"): continue
            rec["%s|%s" % (row, k)] = v["status"]
    diff = [(k, mine.get(k), rec.get(k)) for k in set(mine) | set(rec) if mine.get(k) != rec.get(k)]
    print("== %-6s rows in the record %s" % (f, {r: rows[r]["status"] for r in ("R10", "R11", "S3", "A5")}))
    print("  measures recomputed %d | differences %d %s" % (len(mine), len(diff), sorted(diff)[:5]))
    for row in ("R10", "R11", "S3", "A5"): print("     %-3s %s" % (row, dict(collections.Counter(v for k, v in mine.items() if k.startswith(row + "|")))))
    print("  S3 (iii): the gap values it judges (largest at T over N; largest in the long runs):")
    for tag, v, mono, acc, g, lg in iii: print("     %-14s %-4s monotone %-5s not accumulating %-5s | max gap %.1e, long %.1e" % (tag, v, mono, acc, g, lg))
