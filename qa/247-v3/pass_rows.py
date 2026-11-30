"""E: issue 247, v3 first group — rows R2, R6, A1, A8 recomputed from the runs of the four records, with the placements,
times and limits written here from design/168 (the version the records name). No judge or case module is imported.
cwd = a checkout with docs/figures/v3_*.json.gz."""
import collections, gzip, itertools, json, math
NAMES = {"r0": "r0", "r0min": "r0-min", "cb": "conserving-base", "bas": "basilisk"}
US2 = [(1.0, 0.0), (1.0, 1.0), (1.0, 0.37)]; USA = [(1.0, 0.0), (0.0, 1.0), (1.0, 0.37)]
fin = lambda x: isinstance(x, (int, float)) and math.isfinite(x)
def usable(r, t=None, steps=None):
    why = []
    if any(r.get(k) for k in ("error", "diverged", "failed", "blew", "not_run", "invalid_reference")): why.append("flag")
    c = r.get("completion") or {}
    if not c.get("reached") or c.get("nan"): why.append("incomplete")
    if t is not None and not (fin(c.get("t")) and c["t"] >= t * (1 - 1e-9)): why.append("short of t=%g" % t)
    if steps is not None and not (c.get("steps") or 0) >= steps: why.append("short of %d steps" % steps)
    s = r.get("solves") or {}
    if not (s.get("pressure") or {}).get("solves") or any(v.get("unconverged") or v.get("nonfinite") for v in s.values()): why.append("solves")
    if r.get("tolerance") != 1e-10: why.append("tolerance %s" % r.get("tolerance"))
    return why
out = {}
for f, conf in NAMES.items():
    d = json.load(gzip.open("docs/figures/v3_%s.json.gz" % f, "rt")); R, rows = d["runs"], d["rows"]
    res, notes = {}, []
    # R2
    st = collections.Counter(); worst = collections.defaultdict(float)
    for U, mu, n in itertools.product(US2, (0.0, 0.01), (32, 64, 128)):
        k = "R2|%s|%s|%d" % (U, mu, n); r = R.get(k)
        if r is None: st["MISSING"] += 4; notes.append("missing " + k); continue
        bad = usable(r, t=10.0 / abs(U[0]))
        if (r["n"], tuple(r["U"]), r["periods"]) != (n, U, 10) or max(r["mu"]) != mu: notes.append("args differ " + k + str((r["U"], r["mu"])))
        m = r["monitor"]
        for q, mq, lim in (("velocity_error", None, 1e-8), ("mass", "mass_max", 1e-10), ("momentum", "momentum_max", 1e-9), ("divergence", "divergence_max", 1e-8)):
            v = r.get(q)
            v2 = m.get(mq) if mq else None
            vv = max(x for x in (v, v2) if x is not None) if v is not None else None
            if q != "mass" and v2 is not None and v is not None and abs(v2 - v) > 1e-12 * max(abs(v), 1e-300): notes.append("R2 %s %s: field %.3g monitor %.3g" % (k, q, v, v2))
            if q == "mass" and v2 is not None and v is not None: assert v <= v2 * (1 + 1e-9) + 1e-300
            s = "INVALID" if bad or not fin(vv) else ("PASS" if vv <= lim else "FAIL"); st[s] += 1
            worst[q] = max(worst[q], vv if vv is not None else math.inf)
            got = rows["R2"]["measures"].get(k + "|" + q, {}).get("status")
            if got != s: notes.append("R2 %s %s: mine %s record %s (%.3g)" % (k, q, s, got, vv))
        # every stored sample of the step series stays within the stored maximum (t, umax, dP, div, ke, dm)
        for t_, umax, dP, div, ke, dm in m["series"][0]:
            if dP > m["momentum_max"] * (1 + 1e-12) or div > m["divergence_max"] * (1 + 1e-12): notes.append("series exceeds max " + k); break
    res["R2"] = (dict(st), {q: "%.2g" % v for q, v in worst.items()})
    # R6 (the configuration's own runs): max over t in [0.5, 1] from the per-step series
    st = collections.Counter(); worst = collections.defaultdict(float); cover = []
    for n, off in itertools.product((32, 64), ((0.0, 0.0), (0.3, 0.2))):
        k = "R6|%s|%d|%s" % (conf, n, off); r = R.get(k)
        if r is None: st["MISSING"] += 2; notes.append("missing " + k); continue
        bad = usable(r, t=1.0); T = r["series_t"]
        if (r["curvature"], tuple(r["offset"]), r["n"], r["perturb"]) != ("exact", off, n, 0.0): notes.append("args differ " + k)
        for q in ("parasitic", "drift"):
            x = r[q]["series"]; sel = [v for t, v in zip(T, x) if 0.5 - 1e-12 <= t <= 1 + 1e-12]
            cover.append((len(x), r["steps"], len(sel)))
            v = max(sel) if sel and all(fin(a) for a in sel) else None
            s = "INVALID" if bad or v is None or len(x) != len(T) else ("PASS" if v <= 1e-8 else "FAIL"); st[s] += 1
            worst[q] = max(worst[q], v if v is not None else math.inf)
            m = rows["R6"]["measures"].get(k + "|" + q) or {}
            if m.get("status") != s or (v is not None and fin(m.get("value")) and abs(m["value"] - v) > 1e-12 * abs(v)): notes.append("R6 %s %s: mine %s %.6g record %s %s" % (k, q, s, v, m.get("status"), m.get("value")))
    res["R6"] = (dict(st), {q: "%.2g" % v for q, v in worst.items()}, "series = steps: %s" % all(a == b for a, b, _ in cover))
    # A1
    st = collections.Counter(); worst = 0.0
    for sh, U, cfl, mu in itertools.product(("column", "square"), USA, (0.5, 0.4999), (0.0, 0.01)):
        k = "A1|%s|%s|%s|%s" % (sh, U, cfl, mu); r = R.get(k)
        if r is None: st["MISSING"] += 1; notes.append("missing " + k); continue
        bad = usable(r, steps=600)
        if (r["shape"], tuple(r["U"]), r["cfl"], r["ratio"]) != (sh, U, cfl, 1000.0) or r["steps"] < 600: notes.append("args differ " + k)
        v = r["max_err"]; s = "INVALID" if bad or not fin(v) else ("PASS" if v <= 1e-8 else "FAIL"); st[s] += 1; worst = max(worst, v if fin(v) else math.inf)
        got = rows["A1"]["measures"].get(k, {}).get("status")
        if got != s: notes.append("A1 %s: mine %s record %s %.3g" % (k, s, got, v))
    res["A1"] = (dict(st), "%.2g" % worst)
    # A8: nothing diverges
    keys = ["A8|100.0", "A8|1000.0"] + [k for k in rows["A8"]["measures"] if not k.startswith("A8")]
    per = collections.Counter(k.split("|")[0] for k in keys); broke = []
    for k in keys:
        r = R.get(k)
        if r is None: broke.append((k, "missing")); continue
        mon = r.get("monitor") or {}
        why = [x for x in ("error", "diverged", "failed", "blew") if r.get(x)]
        if not (r.get("completion") or {}).get("reached") or (r.get("completion") or {}).get("nan"): why.append("incomplete")
        if any(not fin(v) for q, v in mon.items() if q.endswith("_max")): why.append("nonfinite")
        if why: broke.append((k, why))
    res["A8"] = (dict(per), "broken %d %s" % (len(broke), broke[:3]))
    print("== %-6s" % f, "| design", d["meta"]["design"]["commit"][:7])
    for row in ("R2", "R6", "A1", "A8"):
        print("  %-3s row in the record %-5s | mine %s" % (row, rows[row]["status"], res[row]))
    print("  differences / notes: %d" % len(notes))
    for n_ in notes[:12]: print("    ", n_)
