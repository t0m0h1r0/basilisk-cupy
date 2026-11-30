"""E: PR 325 — v3 judged again by 2026-11-30i: (1) from the record alone, (2) with the PR's measured t = 0 values put
into each run's monitor. Which measures that read the divergence change. cwd = PR tree."""
import copy, gzip, json, math, os, sys
sys.path.insert(0, os.getcwd())
from cases import r0_eval as E
from cases.r0_eval_judge import JUDGE_VERSION
print("judge", JUDGE_VERSION)
for f, c in (("r0", "r0"), ("r0min", "r0min"), ("cb", "cb"), ("bas", "bas")):
    d = json.load(gzip.open("docs/figures/v3_%s.json.gz" % f, "rt")); T = json.load(open("docs/figures/r0_247_t0_%s.json" % c))["values"]
    conf, rows = d["config"], list(d["rows"])
    names = [r for r in rows if r in ("R2", "R4", "S3")]
    alone = E.judge_rows(conf, [r for r in rows if r != "_overall"], d["runs"], False)
    R = copy.deepcopy(d["runs"])
    for k, r in R.items():
        m = r.get("monitor")
        if isinstance(m, dict) and m.get("divergence_max") is not None and k in T:
            m["divergence_t0"] = T[k]["div_t0"]; m["divergence_max"] = max(m["divergence_max"], T[k]["div_t0"])
    with_t0 = E.judge_rows(conf, [r for r in rows if r != "_overall"], R, False)
    print("==", f)
    for row in names:
        a, b = alone[row]["measures"], with_t0[row]["measures"]
        lie = [k for k in a if a[k]["status"] == "PASS" and b.get(k, {}).get("status") != "PASS"]
        old = d["rows"][row]["measures"]
        chg = [k for k in old if old[k]["status"] == "PASS" and b.get(k, {}).get("status") == "FAIL"]
        print("  %-3s record alone: row %-8s | with t0: row %-8s | PASS from the record alone but not with t0: %d %s | recorded PASS -> FAIL with t0: %d" % (row, alone[row]["status"], with_t0[row]["status"], len(lie), lie[:3], len(chg)))
