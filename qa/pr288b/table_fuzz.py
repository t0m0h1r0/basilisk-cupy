"""E (QA) of PR #288: seeded_state / placement against an independent reading of design/264 section 2.5 (the table in
its order) and 7, over every combination of synthetic sub-run states, premises, linearity and g. cwd = tree."""
import collections, copy, itertools, sys
sys.path.insert(0, ".")
from cases import r0_eval_seeded as S
from cases.r0_eval_judge import FAIL, INVALID, MISSING, PASS
from tests.test_r0_eval_seeded import SOLVES, fake_seeded

BAD = {"ok": {}, "diverged": {"diverged": {"reason": "x"}}, "unconverged": {"solves": {"pressure": dict(SOLVES, unconverged=1), "viscous": dict(SOLVES)}},
       "nan": {"completion": {"reached": True, "nan": True, "t": 1.0, "t_target": 1.0, "steps": 100}}, "error": {"error": "MemoryError()"},
       "no-record": {"completion": None}}
FLAT = [1e-12 / (k + 1) for k in range(8)]
GROW = [1e-12 * 1.3 ** k for k in range(8)]                    # g = 1.3**6 > 1.5
def build(Ust, Uhigh, s1st, s2st, prem, q1, quantities):
    r = fake_seeded(quantities)
    a = r["attempts"][-1]
    for q in quantities:
        kind = q1 if q == quantities[0] else "pass"
        m = GROW if kind in ("grow", "grow-nonlin", "disagree") else FLAT
        a["S1"]["probe"]["intervals"][q] = list(m)
        a["S2"]["probe"]["intervals"][q] = [10 * v for v in (FLAT if kind == "disagree" else m)]
        if kind in ("nonlin", "grow-nonlin"):
            a["S2"]["probe"]["intervals"][q] = [100 * v for v in m]
        if kind == "nonfinite":
            a["S2"]["probe"]["intervals"][q][5] = float("inf")
    if Uhigh:
        r["U"]["probe"]["window_max"][quantities[0]] = 1e-6
        r["breakdown_only"] = True
    for run, st in ((r["U"], Ust), (a["S1"], s1st), (a["S2"], s2st)):
        run.update(copy.deepcopy(BAD[st]))
    if prem == "unmet":
        a["checks_S1"] = dict(a["checks_S1"], ok=False, eps1_ok=False); a.pop("S2"); a.pop("checks_S2")
    return r

def oracle(Ust, Uhigh, s1st, s2st, prem, q1):
    runs = [Ust] if Uhigh else [Ust, s1st] + ([] if prem == "unmet" else [s2st])
    allruns = [Ust, s1st] + ([] if prem == "unmet" else [s2st])
    if "diverged" in runs: return {FAIL}                                               # row 1
    extra = {FAIL} if Uhigh and "diverged" in allruns else set()                       # breakdown-only runs: either
    if any(x in ("unconverged", "nan", "error") for x in runs): return {INVALID} | extra   # row 2
    if Uhigh: return {FAIL}                                                            # row 3
    if "no-record" in runs: return {MISSING}                                           # row 4
    if prem == "unmet": return {INVALID}                                               # row 5
    if q1 == "nonfinite": return {INVALID}                                             # row 6
    if q1 in ("nonlin", "grow-nonlin", "disagree"): return {INVALID}                   # row 7
    if q1 == "grow": return {FAIL}                                                     # row 8
    return {PASS}

n = bad = 0; ex = collections.Counter(); passes_wrong = 0; samples = []
for quantities in (("speed",), ("parasitic", "drift")):
    for c in itertools.product(BAD, (False, True), BAD, BAD, ("met", "unmet"), ("pass", "grow", "nonlin", "grow-nonlin", "disagree", "nonfinite")):
        got = S.seeded_state(build(*c, quantities))["status"]; want = oracle(*c); n += 1
        if got not in want:
            bad += 1; ex[(tuple(sorted(want))[0], got)] += 1
            if got == PASS: passes_wrong += 1
            if not any(s[1] == sorted(want) and s[2] == got and s[3] == len(quantities) for s in samples): samples.append((c, sorted(want), got, len(quantities)))
print("combinations: %d | differences from the oracle: %d | of those the code says PASS: %d" % (n, bad, passes_wrong))
for (w, g), k in sorted(ex.items()): print("  expected %-8s got %-8s : %d" % (w, g, k))
seen = set()
for c, w, g, nq in samples:
    if nq == 1:
        print("  e.g. U=%s Uhigh=%s S1=%s S2=%s premise=%s q1=%s -> expected %s, got %s" % (*c, w[0], g))
