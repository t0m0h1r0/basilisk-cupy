"""E: PR 331 — design/168 section 11.1 and 11.3 against the four v3 records. cwd = checkout with the records."""
import collections, gzip, json, math
for f in ("r0", "r0min", "cb", "bas"):
    d = json.load(gzip.open("docs/figures/v3_%s.json.gz" % f, "rt")); R, row = d["runs"], d["rows"]["S3"]; M = row["measures"]
    print("== %-6s S3 row %s | measures %d %s" % (f, row["status"], len([k for k in M if not k.startswith("run|")]), dict(collections.Counter(v["status"] for k, v in M.items() if not k.startswith("run|")))))
    print("   FAIL measures:", [k for k, v in M.items() if v["status"] == "FAIL"][:9])
    for boost in (False, True):
        k = "(0, 1)|%s" % boost
        gap = [R["S3|%s|%d" % (k, n)]["rows"][-1]["gap"] for n in (32, 64, 128, 256)]
        lg = [R["S3long|%s|%d" % (k, n)]["rows"] for n in (64, 128)]
        early = [max(x["gap_max_since_last"] for x in r[:3]) for r in lg]; late = [max(x["gap_max_since_last"] for x in r[3:]) for r in lg]
        print("   boost %-5s gap(T) %s %s | long [0,2T] %s [2T,4T] %s | max over N %.2g" % (boost, "・".join("%.1e" % g for g in gap), M[k + "|iii"]["status"], ["%.1e" % v for v in early], ["%.1e" % v for v in late], max(gap)))
        for floor in (1e-8, 1e-11):
            ok = all(b <= floor for b in gap) or all(b < a for a, b in zip(gap, gap[1:]))
            print("      with a floor of %.0e on (iii)'s first half: %s" % (floor, "PASS" if ok and all(l <= 1.1 * e for e, l in zip(early, late)) else "FAIL"))
    if f == "r0min":
        for n in ("(1, 1)", "(1, 2)"):
            for boost in (False, True):
                g = [R["S3|%s|%s|%d" % (n, boost, N)]["rows"][-1]["gap"] for N in (32, 64, 128, 256)]
                print("   %s boost %-5s %s decreasing %s" % (n, boost, "・".join("%.1e" % x for x in g), all(b < a for a, b in zip(g, g[1:]))))
