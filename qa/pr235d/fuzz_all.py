"""E (QA): EVERY run of EVERY row broken one at a time; the row (and the overall verdict) must not PASS.
Rows held / unimplemented can not PASS anyway, so for them the MEASURES that read the run are checked too. cwd = tree."""
import copy, importlib, math, os, sys
sys.path.insert(0, os.getcwd())
from cases import r0_eval as E
T = importlib.import_module("tests.test_r0_eval_judge")
C = E.config("r0")
KEYS = {r: [k for k, *_ in j(C, False)] for r, j in E.ROWS.items() if j}
RES = {}
for r, j in E.ROWS.items():
    if j:
        for k, c, fn, kw in j(C, False):
            RES[k] = T.fake_run(k, kw)
rows = list(E.ROWS)
base = E.judge_rows(C, rows, RES, False)
print("clean:", {r: base[r]["status"] for r in rows})
S = dict(T.SOLVES)
def broke(v, how):
    v = copy.deepcopy(v)
    if how == "unconverged": v["solves"]["viscous"] = dict(S, unconverged=1, unconverged_steps=1, max_residual_over_tolerance=3.0)
    if how == "nonfinite residual": v["solves"]["pressure"] = dict(S, nonfinite=1, unconverged=1)
    if how == "no solve record": del v["solves"]
    if how == "diverged": v["diverged"] = [{"reason": "x"}]
    if how == "program error": return {"error": "x"}
    if how == "nan step": v["completion"]["nan"] = True
    if how == "half way": v["completion"]["reached"] = False
    if how == "zero solves": v["solves"] = {k: dict(S, solves=0) for k in ("viscous", "pressure")}
    return v
needs = {"R3": ("R2", "R3", "R8"), "R4": tuple(k for k in E.ROWS if E.ROWS[k]), "A8": ("A8", "R6", "R7", "R9")}
passing = [r for r in rows if base[r]["status"] == "PASS"]
for how in ("missing", "unconverged", "nonfinite residual", "no solve record", "zero solves", "diverged", "program error", "nan step", "half way"):
    holes = {}
    n = 0
    for k in RES:
        res = dict(RES)
        if how == "missing": del res[k]
        else: res[k] = broke(RES[k], how)
        affected = [r for r in passing if any(k in KEYS.get(x, []) for x in needs.get(r, (r,)))]
        if not affected: continue
        out = E.judge_rows(C, affected, res, False)
        for r in affected:
            n += 1
            if out[r]["status"] == "PASS":
                holes.setdefault((r, k.split("|")[0] + ("|" + k.split("|")[1] if k.split("|")[1] in ("basilisk", "conserving-base", "r0") else "")), []).append(k)
    print("%-20s checked %5d (row, run) pairs; row still PASS: %d" % (how, n, sum(map(len, holes.values()))),
          {kk: len(v) for kk, v in sorted(holes.items())})
