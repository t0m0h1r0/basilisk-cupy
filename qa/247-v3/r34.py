"""E: issue 247 — rows R3 and R4 of the four v3 records recomputed from the runs (no judge or case module).
R3: momentum (every step) <= 1e-9 for every run of R2, R8 and the vortex. R4: h max|div u_f| / U_ref <= 1e-8 for every
table-row run at the common tolerance (spread runs and R11 at 1e-6 left out). cwd = a checkout with the records."""
import collections, gzip, json, math
fin = lambda x: isinstance(x, (int, float)) and math.isfinite(x)
def state(r, bad_is_fail):
    if r.get("error") or r.get("invalid_reference"): return "INVALID"
    if r.get("not_run"): return "NOT RUN"
    if r.get("diverged"): return "FAIL"
    c = r.get("completion") or {}
    if r.get("failed") or r.get("blew") or c.get("nan") or not c.get("reached"): return "FAIL" if bad_is_fail else "INVALID"
    s = r.get("solves") or {}
    if not (s.get("pressure") or {}).get("solves"): return "MISSING"
    if any(v.get("unconverged") or v.get("nonfinite") for v in s.values()): return "INVALID"
    return None
for f in ("r0", "r0min", "cb", "bas"):
    d = json.load(gzip.open("docs/figures/v3_%s.json.gz" % f, "rt")); R, rows = d["runs"], d["rows"]
    for row, q, lim, keys, failpre in (
            ("R3", "momentum_max", 1e-9, [k for k in R if k.split("|")[0] in ("R2", "R3v", "R8")], ("R8",)),
            ("R4", "divergence_max", 1e-8, [k for k in R if not ((k.startswith("R11|")) or "|tol|" in k)], ("R8", "A1", "A7", "A7x", "R10"))):
        mine = {}
        for k in keys:
            r = R[k]; st = state(r, k.split("|")[0] in failpre); v = (r.get("monitor") or {}).get(q)
            mine[k] = st or ("MISSING" if v is None else "INVALID" if not fin(v) else "PASS" if v <= lim else "FAIL")
        rec = {k: m["status"] for k, m in rows[row]["measures"].items() if k != "vortex"}
        diff = [(k, mine.get(k), rec.get(k)) for k in set(mine) | set(rec) if mine.get(k) != rec.get(k)]
        print("%-6s %s record %-8s | mine %s | differences %d %s" % (f, row, rows[row]["status"], dict(collections.Counter(mine.values())), len(diff), sorted(diff)[:4]))
    tols = collections.Counter((k.split("|")[0], r.get("tolerance")) for k, r in R.items() if r.get("tolerance") != 1e-10 and not r.get("seeded"))
    inR4 = [k for k, r in R.items() if r.get("tolerance") not in (1e-10, None) and k in rows["R4"]["measures"]]
    print("       runs not at 1e-10: %s | of them judged in R4: %d %s" % (dict(tols), len(inR4), sorted({k.split("|")[0] for k in inR4})))
    # the FAIL values of R4 by family, and those of perturbed runs with U_ref = the perturbation's speed
    fam = collections.defaultdict(list)
    for k, m in rows["R4"]["measures"].items():
        if m["status"] == "FAIL": fam[k.split("|")[0] + ("|perturbed" if (R[k].get("args") or {}).get("perturb") else "")].append((R[k].get("monitor") or {}).get("divergence_max", math.inf))
    print("       R4 FAIL values (count, min, max):", {a: (len(v), "%.2g" % min(v), "%.2g" % max(v)) for a, v in sorted(fam.items())})
