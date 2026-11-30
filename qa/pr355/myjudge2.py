"""E: independent reading of design/319 10.6, 11.2, 11.2a, 11.6, 11.11 from the record's d, floor parts and phi3;
per-row verdicts (with / without the rounding floor) and the approval condition per control and configuration."""
import json, collections
o = json.load(open("docs/figures/mac_v1_controls_read.json"))
APPROVAL = ["K1a", "K1b_ssp", "K2a", "K2b_e2", "K3a", "K3b_ssp", "K4"]
rows = [r for r in o["rows"] if r["control"].split("|")[0] in APPROVAL]
assert not [r for r in rows if "n" not in r], "missing / diverged rows in the approval set"
D = {(r["control"], r["conf"], r["nu"], r["n"], r["t"], r["region"], r["norm"]): r for r in rows}
def read(r, a, b, fl, flmax, d4max):
    d = r["d"]; rs = [d[i] / d[i + 1] for i in range(3)]; qs = [x / y for x, y in zip(a["d"], b["d"])]
    if not min(d) >= 30 * fl: return "unread"
    phi_ok = d4max >= 300 * flmax
    pc, pf = r["phi3_coarse"], r["phi3_fine"]
    pr = "pass" if pf <= 0.1 else ("stop" if 1.5 * pc <= pf <= 3 * pc else "unv")
    if min(rs) <= 2.5 or (phi_ok and pr == "stop"): return "stop"
    if all(3.3 <= x <= 4.7 for x in rs) and all(x >= 0.8 for x in qs):
        return ("inside" if pr == "pass" else "unv") if phi_ok else "unread"
    return "unv"
M = {"予測の内": "inside", "止める": "stop", "確かめられない": "unv"}
mine, mism, changed = {}, [], 0
for k, r in D.items():
    c, conf, nu, n, t, reg, q = k
    other = D[(c, conf, nu, 192 - n, t, reg, q)]; a, b = (r, other) if n == 64 else (other, r)
    parts = r["floor_parts"]
    explicit = c.split("|")[0] in ("K1b_ssp", "K2b_e2", "K3b_ssp")
    names = sorted(parts)
    assert len(names) == (2 if explicit else 3), (k, names)                       # both rounding runs (+ tolerance)
    m = D[(c, conf, nu, n, t, reg, "max")]
    full = {x: max(v[x] for v in parts.values()) for x in ("max", "rms")}
    tol = {x: max([v[x] for kk, v in parts.items() if kk.startswith("tol:")] or [0.0]) for x in ("max", "rms")}
    mp_ = {x: max(v[x] for v in m["floor_parts"].values()) for x in ("max", "rms")}
    mt = {x: max([v[x] for kk, v in m["floor_parts"].items() if kk.startswith("tol:")] or [0.0]) for x in ("max", "rms")}
    v = read(r, a, b, full[q], mp_["max"], m["d"][3]); v0 = read(r, a, b, tol[q], mt["max"], m["d"][3])
    mine[k] = (v, v0); changed += v != v0
    got = (M.get(r["verdict"], "unread"), M.get(r["verdict_tolerance_floor"], "unread"))
    if got != (v, v0) or abs(r["floor"] - full[q]) > 0: mism.append((k, got, (v, v0)))
print("approval rows", len(D), "mismatch", len(mism), mism[:4], "rows changed by the rounding floor", changed)
by = collections.defaultdict(list)
for k, v in mine.items(): by[(k[0], k[1])].append((k, v))
bad = []
for (c, conf), items in sorted(by.items()):
    base = c.split("|")[0]
    if base.startswith(("K1",)): need = lambda v: v == "inside"
    elif base.startswith(("K2", "K4")): need = lambda v: v == "stop"
    else:
        e = float(c.split("|")[1])
        need = (lambda v: v == "stop") if e >= 0.01 else ((lambda v: v != "inside") if e >= 0.003 else None)
    ok, used = True, 0
    for reg in sorted({k[5] for k, _ in items}):
        rr = [v for k, v in items if k[5] == reg]
        un = [v for v in rr if v[0] == "unread"]
        if len(un) > len(rr) / 4: ok = False
        if need and any(v[1] != "unread" and not need(v[1]) for v in un): ok = False
        used += len(rr) - len(un)
        if need and not all(need(v[0]) for v in rr if v[0] != "unread"): ok = False
    theirs = o["summary"]["%s|%s" % (c, conf)]["condition_met"]
    res = ok if need else None
    if res != theirs: bad.append((c, conf, res, theirs))
    print("%-16s %s rows %3d used %3d %s -> %s" % (c, conf, len(items), used, dict(collections.Counter(v[0] for _, v in items)), res))
print("approval mismatch", bad)
for ctl in ("K1a", "K1b_ssp"):
    for conf in ("C", "D"):
        regs = sorted({k[5] for k in D if k[0] == ctl and k[1] == conf})
        out = {}
        for reg in regs:
            rr = [r for k, r in D.items() if k[0] == ctl and k[1] == conf and k[5] == reg and k[6] == "max"]
            out[reg] = (sum(r["d"][3] < 300 * max(v["max"] for v in r["floor_parts"].values()) for r in rr), len(rr))
        print("K5", ctl, conf, "short / groups per region", out)
rr = [r for r in rows if r["control"] == "K3b_ssp|0.001" and r["conf"] == "C"]
print("K3b_ssp 0.001 C: r %.2f..%.2f phi_fine %.2f..%.2f" % (min(min(r["r"]) for r in rr), max(max(r["r"]) for r in rr), min(r["phi3_fine"] for r in rr), max(r["phi3_fine"] for r in rr)))
