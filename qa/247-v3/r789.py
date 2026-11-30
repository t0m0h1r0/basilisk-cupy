"""E: issue 247 — rows R7, R9, A7, R8 recomputed from the runs of the four v3 records (no judge or case module), with
"not worse" read both ways: worst of my 5 positions <= each existing scheme's worst (no width: design/168 section 1,
"悪化しない"), and with the larger variation width of the two added ("大きさの比較", "同等"). cwd = checkout."""
import collections, gzip, json, math
CONFS = ["r0", "conserving-base", "basilisk"]
DROP = [(0.0, 0.0), (0.5, 0.0), (0.3, 0.2), (0.25, 0.25), (0.1, 0.4)]
WAVE = [(0.0, 0.0), (0.25, 0.0), (0.5, 0.0), (0.0, 0.3), (0.5, 0.5)]
fin = lambda x: isinstance(x, (int, float)) and math.isfinite(x)
def state(r, bad_fail=False):
    if r is None: return "MISSING"
    if r.get("error") or r.get("invalid_reference"): return "INVALID"
    if r.get("diverged"): return "FAIL"
    c = r.get("completion") or {}
    if r.get("failed") or r.get("blew") or c.get("nan") or not c.get("reached"): return "FAIL" if bad_fail else "INVALID"
    s = r.get("solves") or {}
    if not (s.get("pressure") or {}).get("solves"): return "MISSING"
    if any(v.get("unconverged") or v.get("nonfinite") for v in s.values()): return "INVALID"
    return None
for f in ("r0", "r0min", "cb", "bas"):
    d = json.load(gzip.open("docs/figures/v3_%s.json.gz" % f, "rt")); R, rows = d["runs"], d["rows"]
    me = d["config"]["name"]; names = [me] + [c for c in CONFS if c != me and not (me == "r0-min" and c == "r0")]
    names = [c for c in names if any(k.split("|")[:2] == ["R7", c] for k in R)]
    others = names[1:]
    def get(k, path):
        r = R.get(k); st = state(r)
        if st: return st, None
        v = r
        for p in path: v = (v or {}).get(p) if isinstance(v, dict) else None
        return (None if fin(v) else ("MISSING" if v is None else "INVALID")), v
    def compare(row, positions, path, N):
        worst, st = {}, []
        for c in names:
            vals = [get("%s|%s|%d|%s" % (row, c, N, p), path) for p in positions]
            bad = [s for s, _ in vals if s]
            st += bad; worst[c] = None if bad else max(v for _, v in vals)
        spread = {}
        for c in names:
            ks = [k for k in R if k.startswith("%ss|%d|%s|" % (row, N, c))]
            vals = [get(k, path) for k in ks] + [get("%s|%s|%d|%s" % (row, c, N, positions[0]), path)]
            spread[c] = None if any(s for s, _ in vals) or len(vals) < 2 else max(v for _, v in vals) - min(v for _, v in vals)
        return st, worst, spread, {k.split("|")[0] for k in R if k.startswith("%ss|%d|" % (row, N))}
    def verdict(st, worst, spread, width):
        if st: return sorted(st, key=["INVALID", "MISSING", "NOT RUN", "FAIL"].index)[0]
        ok = all(worst[me] <= worst[o] + (max([x for x in (spread.get(o), spread.get(me)) if x is not None], default=0.0) if width else 0.0) for o in others)
        return "PASS" if ok else "FAIL"
    out = collections.defaultdict(dict); flips = []
    for width in (False, True):
        for q in ("parasitic", "drift"):
            for N in (32, 64, 128):
                st, w, sp, _ = compare("R7", DROP, (q, "max"), N); out[width]["R7|%s|N%d" % (q, N)] = verdict(st, w, sp, width)
        series = [compare("R7", DROP, ("parasitic", "max"), N)[1][me] for N in (32, 64, 128)]
        out[width]["R7|parasitic|decreasing"] = "PASS" if all(b < a for a, b in zip(series, series[1:])) else "FAIL"
        for q in ("period", "damping", "amplitude"):
            for N in (32, 64, 128):
                st, w, sp, _ = compare("R9", WAVE, ("wave_errors", q), N); out[width]["R9|%s|N%d" % (q, N)] = verdict(st, w, sp, width)
        for N in (32, 64):
            for q in ("parasitic", "drift"):
                size = {}
                for c in names:
                    r = R.get("A7|%s|%d" % (c, N)); st = state(r, True)
                    iv = None if st else r[q]["intervals"]
                    if c == me:
                        if st: gst = st
                        else:
                            m = [max(x, 1e-8) for x in iv]; g = max(m[k] / m[j] for j in range(1, 8) for k in range(j + 1, 8))
                            h = r[q]["halves"]; old = max(h[0], 1e-8) / max(h[1], 1e-8)
                            gst = "PASS" if g <= 1.5 and old <= 1.1 else "FAIL"
                        out[width]["A7|N%d|%s|grows" % (N, q)] = gst
                    size[c] = None if iv is None else max(iv[1:])
                if size[me] is None or any(size[o] is None for o in others): v = "FAIL" if size[me] is None else "MISSING"
                else: v = "PASS" if all(size[me] <= size[o] for o in others) else "FAIL"      # no spread runs exist for A7
                out[width]["A7|N%d|%s|size" % (N, q)] = v
    # R8
    r8 = {}
    for k in [k for k in R if k.startswith("R8|")]:
        r = R[k]; st = state(r, True)
        if st: r8[k] = st; continue
        m = r["monitor"]; cfl = float(k.split("|")[2])
        ok = m["umax_max"] <= 10 and m["dt_min"] >= 1e-3 * r["dt_first"] and (cfl != 0.5 or m["ke_increase_max"] <= 0.01) and m["mass_max"] <= 1e-10
        r8[k] = "PASS" if ok else "FAIL"
    rec = {}
    for k, v in rows["R7"]["measures"].items(): rec["R7|" + k] = v["status"]
    for k, v in rows["R9"]["measures"].items(): rec["R9|" + k] = v["status"]
    for k, v in rows["A7"]["measures"].items(): rec["A7|" + k] = v["status"]
    as_code = {k: (out[True][k] if k[:2] in ("R7", "R9") else out[False][k]) for k in out[True]}
    diff = [(k, as_code.get(k), rec.get(k)) for k in set(as_code) | set(rec) if as_code.get(k) != rec.get(k)]
    d8 = [(k, r8.get(k), v["status"]) for k, v in rows["R8"]["measures"].items() if not k.startswith("run|") and r8.get(k) != v["status"]]
    flips = [(k, out[False][k], out[True][k]) for k in out[True] if out[False][k] != out[True][k]]
    print("== %-6s compared with %s" % (f, others))
    print("  R7/R9/A7 as the judge reads (width on R7, R9; none on A7): %d measures, differences %d %s" % (len(rec), len(diff), diff[:3]))
    print("  R8 %d runs: differences %d %s" % (len(r8), len(d8), d8[:3]))
    print("  verdicts that depend on adding the width (no width -> width): %d %s" % (len(flips), flips))
    for row in ("R7", "R9"):
        for width in (False, True):
            c = collections.Counter(v for k, v in out[width].items() if k.startswith(row)); print("     %s %-8s %s" % (row, "width" if width else "no width", dict(c)))
    sizefail = [(k, v) for k, v in out[False].items() if k.endswith("size")]
    print("  A7 size (no spread runs in the record):", dict(collections.Counter(v for _, v in sizefail)))
