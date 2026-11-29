"""E: PR 296 — an independent classification of the 64 jobs from the recorded intervals (design/264 2.5, 7.2, 8.3 and the
rule fixed in #291), compared with the tool; the note's counts; usage: cwd = the PR tree."""
import json, math
from cases.r0_178_scan_read import load
doc = json.load(open("docs/figures/r0_178_scan_1.json"))
tool = {r["key"]: r for r in load(1)}
def clean(r):
    s = r["solves"]; return not any(v["unconverged"] or v["nonfinite"] for v in s.values())
def usable(r):
    c = r["completion"]; return not r.get("failed") and not r.get("error") and c["reached"] and not c["nan"] and clean(r)
def mine(rec):
    U = rec["U"]; mu = U["probe"]["intervals"]["speed"]; n0 = mu[0]
    au = U["probe"]["window_max"]["component"]
    fast = au > 1e-8 and clean(U) and (mu[7] / mu[3] if mu[3] > 0 else (1.0 if mu[7] == 0 else math.inf)) > 2.5
    if not rec["attempts"]:
        return "grows" if fast and not usable(U) is False and False else ("grows?" if fast else "undecided")
    a = rec["attempts"][-1]; S1, S2 = a.get("S1"), a.get("S2")
    st = None
    if not usable(U) or S1 is None or not usable(S1) or (S2 is not None and not usable(S2)):
        st = "INVALID"
    elif S2 is None or not a["checks_S1"]["ok"] or not a["checks_S2"]["ok"]:
        st = "INVALID"
    g = {}
    floor = 3 * n0 if n0 > 0 else 1e-14
    ok = False
    if S2 is not None:
        m1, m2 = S1["probe"]["intervals"]["speed"], S2["probe"]["intervals"]["speed"]
        ok = all(3 <= m2[k] / m1[k] <= 30 for k in range(8) if k == 0 or (m1[k] >= 10 * floor and m2[k] >= 10 * floor))
        for name, m in (("S1", m1), ("S2", m2)):
            f = [max(x, floor) for x in m]
            g[name] = max(f[k] / f[j] for j in range(1, 8) for k in range(j + 1, 8))
    gfail = st is None and ok and g["S1"] > 1.5 and g["S2"] > 1.5
    if au > 1e-8:
        state = "FAIL"
    elif st:
        state = st
    elif not ok or (g["S1"] > 1.5) != (g["S2"] > 1.5):
        state = "INVALID"
    else:
        state = "FAIL" if gfail else "PASS"
    if state == "PASS":
        return "does not grow"
    # breakdown I of 7.2: g of both > 1.5 with linearity; or U above 1e-8 faster than linear
    gI = S2 is not None and ok and g.get("S1", 0) > 1.5 and g.get("S2", 0) > 1.5 and usable(S1) and usable(S2)
    return "grows" if state == "FAIL" and (gI or fast) else "undecided"
diff = [(k, mine(v), tool[k]["class"]) for k, v in doc["jobs"].items() if mine(v) != tool[k]["class"]]
print("independent classification vs the tool: %d jobs, differences %d" % (len(doc["jobs"]), len(diff)))
for d in diff:
    print("  ", d)
R = list(tool.values())
def cnt(f):
    x = [r for r in R if f(r)]; return {c: sum(r["class"] == c for r in x) for c in ("grows", "does not grow", "undecided")}, len(x)
print("note: P0/P2 s=.25/.5 m>=3      ", cnt(lambda r: r["form"] in ("P0", "P2") and r["m"] >= 3 and r["s"] > 0))
print("note: P0x/P2x s=.25 m>=3       ", cnt(lambda r: r["form"].endswith("x") and r["m"] >= 3 and r["s"] == 0.25))
print("note: P0x/P2x s=.5 m>=3        ", cnt(lambda r: r["form"].endswith("x") and r["m"] >= 3 and r["s"] == 0.5))
print("note: P0x m=0                  ", cnt(lambda r: r["form"] == "P0x" and r["m"] == 0))
print("note: P2x m=0 N=32             ", cnt(lambda r: r["form"] == "P2x" and r["m"] == 0 and r["n"] == 32))
print("note: m=0, axis fixed, decided ", cnt(lambda r: r["form"].endswith("x") and r["m"] == 0))
print("note: s=0 m=3                  ", cnt(lambda r: r["m"] == 3 and r["s"] == 0))
print("unconverged runs:", sum(1 for v in doc["jobs"].values() for x in [v["U"]] + [a.get(s) for a in v["attempts"] for s in ("S1", "S2")] if x and not clean(x)))
