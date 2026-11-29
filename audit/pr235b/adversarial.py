"""監修：PR #235（487c427）の判定に、合格する合成のデータ（A の tests/test_r0_eval_judge.py の fake_run）を与えてから壊し、
PASS が返るかを調べる。usage: PYTHONPATH=.:tests python audit/pr235b/adversarial.py"""
import copy, math, sys
sys.path.insert(0, "tests")
from cases import r0_eval as E
from cases import r0_eval_judge as J
from test_r0_eval_judge import CONF, fake_run

NAN = float("nan")


def data(row, conf=CONF):
    jobs = E.ROWS[row](conf, False) if E.ROWS.get(row) else []
    return [k for k, *_ in jobs], {k: fake_run(k, kw) for k, c, fn, kw in jobs}


def judge(row, res, keys, conf=CONF):
    out = E.JUDGES[row](conf, res, False, keys)
    return out["status"] if isinstance(out["status"], str) else "<garbage: dict>", out


print("0. worst(['PASS', <E.MISSING>]) =", J.worst([J.PASS, E.MISSING]))
print("1. base verdicts with passing synthetic data")
allkeys, allres = [], {}
for row in ("R1", "R2", "R3", "R5", "R6", "R7", "R8", "R9", "R10", "R11", "S3", "A1", "A5", "A7"):
    k, r = data(row)
    print("   %-3s %s" % (row, judge(row, r, k)[0]))
    allkeys += k
    allres.update(r)
print("   R4  %s" % judge("R4", allres, allkeys)[0])

print("2. one required item absent from a run that otherwise passes")
# R4: one run does not output the divergence
bad = copy.deepcopy(allres)
k = next(x for x in allkeys if x.startswith("R2|"))
del bad[k]["divergence"]
print("   R4, one run without 'divergence':", judge("R4", bad, allkeys)[0])
bad = {x: {a: b for a, b in v.items() if a != "divergence"} for x, v in allres.items()}
bad[allkeys[0]] = allres[allkeys[0]]
print("   R4, every run but one without 'divergence':", judge("R4", bad, allkeys)[0])
# R4 over a subset of rows
k2, r2 = data("R2")
print("   R4 judged on R2's runs only (--rows R2,R4):", E.judge_rows(CONF, ["R2", "R4"], r2, False)["R4"]["status"])
# R10: one run with fewer than 3 times
k, r = data("R10")
bad = copy.deepcopy(r)
x = next(x for x in k if "poiseuille/force" in x and "face" not in x)
bad[x]["rows"] = bad[x]["rows"][:2]
print("   R10, one required run with only 2 of 3 times:", judge("R10", bad, k)[0])
# S3: one run with 2 of 3 times
k, r = data("S3")
bad = copy.deepcopy(r)
x = next(x for x in k if x.startswith("S3|"))
bad[x]["rows"] = bad[x]["rows"][:2]
st, out = judge("S3", bad, k)
print("   S3, one run with only 2 of 3 times:", st)
# R1: one run with fewer error times
k, r = data("R1")
bad = copy.deepcopy(r)
x = next(x for x in k if x.startswith("R1a|"))
bad[x]["errors"] = bad[x]["errors"][:2]
print("   R1, one run with only 2 of 3 times:", judge("R1", bad, k)[0])

print("3. spread runs (required for 'equivalent') absent")
for row, pre in (("R7", "R7s|"), ("R9", "R9s|")):
    k, r = data(row)
    bad = {a: b for a, b in r.items() if not a.startswith(pre)}
    print("   %s without any spread run: %s" % (row, judge(row, bad, k)[0]))

print("4. R11 case 2: comparison runs")
k, r = data("R11")
others = [x for x in k if x.startswith("R11|") and "|r0|" not in x]
bad = {a: b for a, b in r.items() if a not in others}
st, out = judge("R11", bad, k)
print("   comparison runs missing: row %s; case2 measures: %s" % (st, {m: v["status"] for m, v in out["measures"].items() if m.startswith("case2")}))
bad = copy.deepcopy(r)
for a in others:
    bad[a].update(t=1.0, t_end=3.0)        # stopped half-way without 'failed'
st, out = judge("R11", bad, k)
print("   comparison runs stopped at t = 1 (not diverged): case2 measures: %s" % {m: v["status"] for m, v in out["measures"].items() if m.startswith("case2")})

print("5. a run that stopped early without saying so, in outputs that keep no t_end")
for row in ("R2", "R3", "A1", "R10", "S3", "R1"):
    k, r = data(row)
    has = {("t_end" in v or "steps_asked" in v) for v in r.values()}
    print("   %-3s synthetic runs carry t_end/steps_asked: %s" % (row, has))
