"""E: PR 296 — anomalous inputs to the reading tool (cases.r0_178_scan_read). usage: cwd = a scratch dir; PYTHONPATH = tree."""
import copy, json, os, sys
from cases import r0_178_scan_read as R, r0_178_scan as Sc
tree = sys.argv[1]
doc = json.load(open(os.path.join(tree, "docs/figures/r0_178_scan_1.json")))
def rows_of(d):
    os.makedirs("docs/figures", exist_ok=True)
    json.dump(d, open("docs/figures/r0_178_scan_1.json", "w"))
    return R.load(1)
def verdicts(rows):
    out = {}
    for n in (32, 64):
        for b in ("P0", "P2"):
            out["q1 N=%d %s" % (n, b)] = R.question1(rows, n, b, Sc.FAR[n])[0].split(":")[0]
            out["q2 N=%d %sx" % (n, b)] = R.question2(rows, n, b + "x", Sc.FAR[n])[0].split(":")[0]
    return out
full = rows_of(doc)
print("== full data: all 8 'not in the table':", all(v == "not in the table" for v in verdicts(full).values()))
print("== 1. drop the jobs that are not what a row needs (as if they had not finished): what is assigned?")
need = {"q1": lambda r: (r["s"] == 0 and r["class"] == "does not grow") or (r["s"] > 0 and not r["form"].endswith("x") and r["class"] == "grows")
        or (r["s"] > 0 and r["form"].endswith("x") and r["class"] == "does not grow") or r["m"] == 0}
sub = {k: v for (k, v), r in zip(doc["jobs"].items(), full) if need["q1"](r)}
v = verdicts(rows_of(dict(doc, jobs=sub)))
print("   %d of 64 jobs kept:" % len(sub), {k: x for k, x in v.items() if x != "not in the table"})
print("== 2. a resumable run read before it finished (random completion orders, every number of finished jobs)")
import random
keys = list(doc["jobs"]); hit = {}
for seed in range(200):
    o = keys[:]; random.Random(seed).shuffle(o)
    for k in range(8, 64):
        rows = [r for r in full if r["key"] in set(o[:k])]
        for q, x in verdicts(rows).items():
            if x != "not in the table":
                hit.setdefault((q, x), []).append(k)
for (q, x), ks in sorted(hit.items()):
    print("   %-14s assigned '%s' on partial data: %d times (with up to %d of 64 jobs)" % (q, x, len(ks), max(ks)))
print("== 3. one group's runs absent entirely")
one = [r for r in full if not (r["n"] == 32 and r["form"] == "P2x" and r["s"] == 0.25)]
v = verdicts([r for r in one if not (r["n"] == 32 and r["form"] == "P2x" and r["m"] == 6)])
print("   N=32 P2x without s=0.25 and without m=6 (4 jobs missing):", v["q1 N=32 P2"], "| q2:", v["q2 N=32 P2x"])
print("== 4. broken records of one job -> its class")
k = next(k for k, r in zip(doc["jobs"], full) if r["class"] == "grows" and r["n"] == 32)
def cl(f):
    d = copy.deepcopy(doc["jobs"][k]); f(d); return R.job_class(d)[0]
def runs(d): return [d["U"]] + [d["attempts"][-1][s] for s in ("S1", "S2")]
for name, f in {
    "unchanged": lambda d: None,
    "error": lambda d: d.__setitem__("error", "x"),
    "S2 absent": lambda d: d["attempts"][-1].pop("S2"),
    "attempts empty": lambda d: d.__setitem__("attempts", []),
    "U absent": lambda d: d.pop("U"),
    "an unconverged solve in S1": lambda d: runs(d)[1]["solves"]["pressure"].__setitem__("unconverged", 1),
    "S1 stopped early": lambda d: runs(d)[1]["completion"].__setitem__("reached", False),
    "S1 blew up (solves converged)": lambda d: (runs(d)[1].__setitem__("failed", "blow-up"), runs(d)[1]["completion"].__setitem__("reached", False)),
    "U blew up (solves converged)": lambda d: (d["U"].__setitem__("failed", "blow-up"), d["U"]["completion"].__setitem__("reached", False), d.__setitem__("attempts", [])),
    "NaN in S2's intervals": lambda d: runs(d)[2]["probe"]["intervals"]["speed"].__setitem__(4, float("nan")),
    "no solve record in U": lambda d: d["U"].pop("solves"),
}.items():
    try:
        print("   %-32s %s" % (name, cl(f)))
    except Exception as e:
        print("   %-32s raises %s: %s" % (name, type(e).__name__, str(e)[:60]))
print("== 5. a file of another stage handed to the tool: rows for stage 2's phases")
s2 = [dict(r, s={0.0: 0.02, 0.25: 0.75, 0.5: 0.98}[r["s"]]) for r in full]
print("  ", sorted(set(verdicts(s2).values())))
print("== 6. what the record says about the code that produced it:", sorted(doc), "| job keys with commit/version:",
      [x for x in next(iter(doc["jobs"].values())) if x in ("commit", "version", "judge_version", "meta")])
