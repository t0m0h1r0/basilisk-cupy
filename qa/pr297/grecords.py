"""E: the version g records (A's full runs) judged by the version h code, on a COPY: verdicts unchanged? what the
compare tool does when a FAIL placement of g is missing from the new run, and when the configurations differ."""
import copy, json, os, subprocess, sys, tempfile
from cases import r0_eval, r0_264_compare as C
from cases.r0_eval_seeded import seeded_state
S = sys.argv[1]
for c in ("r0", "r0-min"):
    old = json.load(open("%s/g_%s.json" % (S, c)))
    print("== %s: judge %s, commit %s" % (c, old["meta"].get("judge_version"), str(old["meta"].get("implementation"))[:40]))
    re = r0_eval.judge_rows(old["config"], list(old["rows"]), old["runs"], old.get("quick", False))
    diff = []
    for row in old["rows"]:
        a, b = old["rows"][row], re[row]
        if a.get("status") != b.get("status") or {k: m.get("status") for k, m in (a.get("measures") or {}).items()} != {k: m.get("status") for k, m in (b.get("measures") or {}).items()}:
            diff.append(row)
    print("   verdicts of version g records by the new code: rows that differ: %s" % (diff or "none"))
    fails = {row: [k for k, m in (old["rows"].get(row, {}).get("measures") or {}).items() if k.startswith("placement|") and m["status"] == "FAIL"] for row in ("R5", "R6")}
    print("   version g FAIL placements:", {r: [(k, (old["rows"][r]["measures"][k].get("f1"), (old["rows"][r]["measures"][k].get("f2") or {}).get("status"))) for k in v] for r, v in fails.items()})
old = json.load(open(S + "/g_r0.json"))
print("== compare tool")
print("   g against itself: placements %d, carried FAIL %d" % (len(C.compare(old, old)), sum(v["carried_over_fail"] for v in C.compare(old, old).values())))
failed = [k for k, v in C.compare(old, old).items() if v["carried_over_fail"]]
new = copy.deepcopy(old)
for row in ("R5", "R6"):
    for k in failed:
        new["rows"][row]["measures"].pop(k, None)
res = C.compare(old, new)
print("   the new run lacks the %d placements that FAILed in g: listed %d, any FAIL listed or reported missing: %s" % (len(failed), len(res), any(v["placement_verdict"] == "FAIL" for v in res.values())))
other = json.load(open(S + "/g_r0-min.json"))
try:
    res = C.compare(old, other)
    print("   old = r0, new = r0-min (another configuration): accepted, %d placements compared" % len(res))
except Exception as e:
    print("   another configuration: raises", type(e).__name__)
print("== rejudge of a version g file without --out (on a copy)")
t = tempfile.mkdtemp(); p = t + "/g.json"; json.dump(old, open(p, "w"))
r0_eval.rejudge(p)
now = json.load(open(p))
print("   the file's judge_version is now %s (was %s); old verdicts kept in history: %d" % (now["meta"]["judge_version"], old["meta"]["judge_version"], len(now.get("history", []))))
