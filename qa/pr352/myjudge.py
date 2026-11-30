"""E: independent re-reading of design/319 10.6, 11.2, 11.2a, 11.6 from the d norms, floors and phi3 of the record."""
import json, collections, sys
o = json.load(open(sys.argv[1])); rows = [r for r in o["rows"] if r.get("status") not in ("missing", "diverged")]
D = {(r["control"], r["conf"], r["nu"], r["n"], r["t"], r["region"], r["norm"]): r for r in rows}
mism, mine, extra = [], {}, collections.Counter()
for k, r in D.items():
    c, conf, nu, n, t, reg, q = k
    other = D[(c, conf, nu, 192 - n, t, reg, q)]
    a, b = (r, other) if n == 64 else (other, r)
    d = r["d"]; rs = [d[i] / d[i + 1] for i in range(3)]; qs = [x / y for x, y in zip(a["d"], b["d"])]
    fl, fm = r["floor"], r["floor_max"]
    if fl is None: extra["floor absent"] += 1
    readable = fl is None or min(d) >= 30 * fl
    if fl is not None and not (min(a["d"]) >= 30 * a["floor"] and min(b["d"]) >= 30 * b["floor"]): extra["q uses unreadable grid"] += 1
    # smallest 4th difference in max norm
    m = D[(c, conf, nu, n, t, reg, "max")]["d"][3]
    phi_ok = fm is None or m >= 300 * fm
    pc, pf = r["phi3_coarse"], r["phi3_fine"]
    pr = "pass" if pf <= 0.1 else ("stop" if 1.5 * pc <= pf <= 3 * pc else "unv")
    if not readable: v = "unread"
    elif min(rs) <= 2.5 or (phi_ok and pr == "stop"): v = "stop"
    elif all(3.3 <= x <= 4.7 for x in rs) and all(x >= 0.8 for x in qs): v = "inside" if (phi_ok and pr == "pass") else ("unv" if phi_ok else "unread")
    else: v = "unv"
    mine[k] = v
    M = {"予測の内": "inside", "止める": "stop", "確かめられない": "unv"}
    theirs = M.get(r["verdict"], "unread")
    if theirs != v: mism.append((k, theirs, v))
print("rows", len(D), "mismatch", len(mism), mism[:5], dict(extra))
cnt = collections.defaultdict(collections.Counter)
for k, v in mine.items(): cnt[(k[0], k[1])][v] += 1
for k in sorted(cnt):
    rr = [r for r in rows if (r["control"], r["conf"]) == k]
    sel = lambda f: [f(r) for r in rr]
    print(k, dict(cnt[k]), "r %.2f..%.2f" % (min(min(sel(lambda r: min(r["r"])),), 1e9), max(sel(lambda r: max(r["r"])))),
          "q %.2f..%.2f" % (min(sel(lambda r: min(r["q"]))), max(sel(lambda r: max(r["q"])))),
          "phiF %.2g..%.2g" % (min(sel(lambda r: r["phi3_fine"])), max(sel(lambda r: r["phi3_fine"]))))
print("--- K5 (4th difference / floor, max norm), K1a and K1b")
for ctl in ("K1a", "K1b"):
    for k, r in sorted(D.items()):
        if k[0] == ctl and k[6] == "max":
            fm = r["floor_max"]; ratio = float("inf") if fm == 0 else (None if fm is None else r["d"][3] / fm)
            if k[1] == "D": print(ctl, k[1:6], "floor %s ratio %s d4 %.2g" % (fm, "%.0f" % ratio if ratio else ratio, r["d"][3]))
        
    z = [r for k, r in D.items() if k[0] == ctl and k[1] == "C"]
    print(ctl, "C floor values", sorted({r["floor_max"] for r in z}, key=str)[:5], "min d4", min((r["d"][3] for r in z), default=None))
