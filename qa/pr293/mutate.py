"""E (QA) of PR #288: mutations of the seeded judge, the job lists and the R7 median; run test_r0_eval_seeded.py and
test_r0_eval_judge.py. Usage: python mutate.py <tree> <scratch>"""
import os, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
Z, E = "cases/r0_eval_seeded.py", "cases/r0_eval.py"
M = [
 (Z, 'if st not in (None, MISSING, NOT_RUN):', 'if False:', "row 2 skipped"),
 (Z, 'if r.get("diverged"):\n            return dict(base, status=FAIL', 'if False:\n            return dict(base, status=FAIL', "row 1 skipped"),
 (Z, 'if any(_fin(wmax.get(q)) and wmax[q] > ABS_LIMIT for q in aq):  # 3.', 'if False:  # 3.', "row 3 skipped"),
 (Z, 'if any(rec["n0"].get(q) != x[0] for q, x in zip(qs, uiv)):', 'if False:', "n0 consistency not checked"),
 (Z, 'if not att["checks_S1"]["ok"] or not (att.get("checks_S2") or {}).get("ok"):', 'if not att["checks_S1"]["ok"]:', "S2 premise ignored"),
 (Z, 'if k == 0 or (a >= LIN_ABOVE * floor and b >= LIN_ABOVE * floor):', 'if k == 0:', "linearity only interval 1"),
 (Z, 'return max(m[k] / m[j] for j in range(1, 8) for k in range(j + 1, 8))', 'return max(m[k] / m[j] for j in range(2, 8) for k in range(j + 1, 8))', "g skips interval 2"),
 (Z, 'floor = FLOOR_FACTOR * n0 if n0 > 0 else ZERO_FLOOR', 'floor = ZERO_FLOOR', "no 3 n0 floor"),
 (Z, 'ok1 = isinstance(e1, float) and math.isfinite(e1) and e1 >= PRE_EPS1 * eps', 'ok1 = True', "eps1 premise not checked"),
 (Z, 'ok2 = {q: m1[q] is not None and math.isfinite(m1[q]) and m1[q] >= PRE_M1 * n0[q] for q in quantities}', 'ok2 = {q: True for q in quantities}', "m1 premise not checked"),
 (Z, 'eps = min(max(EPS_MIN, NOISE_FACTOR * n0max), EPS_MAX)', 'eps = EPS_MIN', "eps ignores n0"),
 (Z, 'n0max = max(n0.values())', 'n0max = min(n0.values())', "eps from the smaller n0"),
 (Z, 'if stop or eps >= EPS_MAX * (1 - 1e-12):', 'if stop or eps * 10 >= EPS_MAX:', "cap attempt skipped"),
 (Z, 'if g_fail or div_clean or u_fast:', 'if g_fail or div_clean:', "I by fast growth removed"),
 (Z, 'and _solves_clean(U)\n', '\n', "I despite unconverged U"),
 (Z, 'if (f2.get("status") == PASS and qs and', 'if (qs and', "A without F2 PASS"),
 (Z, 'if s == (PASS, PASS):\n        return PASS', 'if PASS in s:\n        return PASS', "one of F1/F2 enough"),
 (Z, 'if any(r is not None and r.get("diverged") for _, r in rs):\n        return FAIL', 'if False:\n        return FAIL', "R7 diverged not FAIL"),
 (Z, 'if any(s not in (None, MISSING) for s in sts):\n        return INVALID', 'if False:\n        return INVALID', "R7 unconverged ignored"),
 (Z, 'w = max(per, key=lambda x: x[2])', 'w = min(per, key=lambda x: x[2])', "R7 best position instead of worst"),
 (E, 'spreads["_mine" if nm == me else nm] = max(sp, max(tvv) - min(tvv))', 'spreads["_mine" if nm == me else nm] = max(sp, 1e9)', "R7 spread inflated"),
 (E, 'f1 = worst([ms[k + "|parasitic"]["status"], ms[k + "|drift"]["status"]])', 'f1 = ms[k + "|parasitic"]["status"]', "R6 F1 drift dropped"),
 (E, 'ms["placement|" + k] = placement(res.get(z), ms[k]["status"], ms[k]["value"])', 'pass', "R5 placement not added"),
 (E, 'uref=ov if ov is not None else (umax if umax > 0 else 1.0),', 'uref=umax if umax > 0 else 1.0,', "perturbed runs divided by the seed again"),
 (E, 'return sp if sp > 0 else 1.0\n\n\ndef _monitor_step', 'return 1.0\n\n\ndef _monitor_step', "1e-12 runs of a moving drop use 1"),
 (E, 'subs = sub_runs(rec, discarded=R4_DISCARDED_ATTEMPTS)', 'subs = sub_runs(rec, discarded=False)', "R4 skips discarded attempts"),
 (E, 'if k.split("|")[0] in SEEDED_PREFIXES:', 'if False:', "R4 does not expand compound records"),
 (Z, 'aq = rec.get("abs_quantities") or qs\n    att', 'aq = qs\n    att', "row 3 reads the speed again"),
 (Z, 'eps = min(max(EPS_MIN, NOISE_FACTOR * n0max), EPS_MAX)', 'eps = max(EPS_MIN, NOISE_FACTOR * n0max)', "eps not capped"),
 (Z, 'if any(v is not None and v > ABS_LIMIT for v in a1.values()):', 'if n0max > ABS_LIMIT:', "NOT RUN read from the speed"),
 (E, 'return any(sub is not None and sub.get("error") for _, sub in (sub_runs(v, discarded=True) or []))', 'return False', "inner errors not rerun on resume"),
 (E, 'if sub is None:                           # E', 'if sub is None and False:                           # E', "R4 absent run not MISSING"),
 (Z, 'or "S2" in a:', ':', "S2 present as None ignored"),
 (Z, 's2_expected or ', '', "expected S2 skipped"),
 (E, 'if isinstance(rec, dict) and rec.get("error"):    # E', 'if False:    # E', "failed job MISSING in R4"),
 (Z, 'if isinstance(rec, dict) and rec.get("seeded") and rec.get("error"):', 'if False:', "failed job not INVALID in placement"),
 (Z, 'SEED = 20261129 ', 'SEED = 20261129  ', "(control: no-op, must survive)"),
]
tree, scratch = sys.argv[1], sys.argv[2]
def one(i):
    f, a, b, what = M[i]
    d = os.path.join(scratch, "k%d" % i); shutil.rmtree(d, ignore_errors=True)
    for sub in ("cases", "tests", "basilisk_cupy", "docs", "design"):
        shutil.copytree(os.path.join(tree, sub), os.path.join(d, sub), ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(os.path.join(tree, "pyproject.toml"), d)
    s = open(os.path.join(d, f)).read()
    if s.count(a) != 1: return "SKIP(%d)" % s.count(a), what
    open(os.path.join(d, f), "w").write(s.replace(a, b))
    try:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests/test_r0_eval_judge.py", "tests/test_r0_eval_seeded.py"],
                           cwd=d, env=dict(os.environ, PYTHONPATH=d, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1"), capture_output=True, text=True, timeout=500)
        st = "killed" if r.returncode else "SURVIVED"
    except subprocess.TimeoutExpired: st = "TIMEOUT"
    shutil.rmtree(d, ignore_errors=True); return st, what
with ThreadPoolExecutor(8) as ex:
    for st, what in ex.map(one, range(len(M))): print("%-9s %s" % (st, what), flush=True)
