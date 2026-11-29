"""Mutation test of the verdict functions: apply one textual mutation at a time to a COPY of the PR's tree and run the
PR's own regression test (tests/test_r0_eval_judge.py). A mutant that survives is a criterion the test does not pin.
Usage: python mutate.py <tree of the PR> <scratch dir>"""
import os, shutil, subprocess, sys

J, V = 'cases/r0_eval.py', 'cases/r0_eval_judge.py'
M = [('cases/r0_eval.py', '("momentum", 1e-9), ("divergence", TOL_LEVEL)', '("momentum", 1e-1), ("divergence", TOL_LEVEL)', 'R2 momentum threshold'), ('cases/r0_eval.py', 'for q, lim in (("mass", 1e-10),', 'for q, lim in (("mass", 1e-2),', 'R2 mass threshold'), ('cases/r0_eval.py', '("velocity_error",), TOL_LEVEL)', '("velocity_error",), 1.0)', 'R2 velocity threshold'), ('cases/r0_eval.py', '("monitor", "momentum_max"), 1e-9, divergence', '("monitor", "momentum_max"), 1e-1, divergence', 'R3 threshold'), ('cases/r0_eval.py', 'if k.startswith(("R2|", "R3v|", "R8|")):', 'if k.startswith(("R3v|",)):', 'R3 ignores R2/R8 (E1)'), ('cases/r0_eval.py', 's >= 1.8 else FAIL', 's >= 0.5 else FAIL', 'R1(a) order'), ('cases/r0_eval.py', 'min(orders) >= 0.8 else', 'min(orders) >= -9 else', 'R1(b) order'), ('cases/r0_eval.py', 'u20 <= 1.1 * u1', 'u20 <= 1e9 * u1 + 1', 'R5 growth'), ('cases/r0_eval.py', 'u1 <= TOL_LEVEL and', 'u1 <= 1.0 and', 'R5 t=1'), ('cases/r0_eval.py', '("parasitic", "late_max"), TOL_LEVEL)', '("parasitic", "late_max"), 1.0)', 'R6 parasitic'), ('cases/r0_eval.py', 'all(b < a for a, b in zip(me[:-1], me[1:]))', 'True', 'R7 monotone'), ('cases/r0_eval.py', 'm2, _ = compare_rows(conf, res, "R7", grids, DROP_OFFSETS, ("drift", "max"), "R7s", "drift", keys)', 'm2 = {}', 'R7 drift'), ('cases/r0_eval.py', 'alive = umax <= 10.0 and', 'alive = True and', 'R8 umax'), ('cases/r0_eval.py', 'dtmin >= 1e-3 * dt0', 'True', 'R8 dt floor'), ('cases/r0_eval.py', 'ke <= 0.01) and mass <= 1e-10', 'ke <= 10) and mass <= 1e-10', 'R8 energy'), ('cases/r0_eval.py', 'ke <= 0.01) and mass <= 1e-10', 'ke <= 0.01)', 'R8 mass'), ('cases/r0_eval.py', 'for q in ("period", "damping", "amplitude"):', 'for q in ("period",):', 'R9 damping/amplitude'), ('cases/r0_eval.py', 'conv = all(all(e[i + 1][k] < e[i][k] for i in range(3)) for k in range(3))', 'conv = True', 'R10 convergence'), ('cases/r0_eval.py', 'dv <= 0.01 and dy <= 0.01', 'True', 'R11 1%'), ('cases/r0_eval.py', '10.0 * math.sqrt(0.98 * 0.5))', '1e9)', 'R11 case 2 max|u|'), ('cases/r0_eval.py', 'max(vals["mass"]) <= 1e-10 and max(vals["momentum"]) <= 1e-9 and max(vals["divergence"]) <= TOL_LEVEL', 'True', 'S3(i)'), ('cases/r0_eval.py', 'ok = all(all(l2[b][k] < l2[a][k] for a, b in zip(grids[:-1], grids[1:])) for k in range(3))', 'ok = True', 'S3(ii)'), ('cases/r0_eval.py', 'all(b <= 1.1 * a for a, b in long.values())', 'True', 'S3(iii) accumulation'), ('cases/r0_eval.py', '("max_err",), TOL_LEVEL', '("max_err",), 1.0', 'A1 threshold'), ('cases/r0_eval.py', 'abs(b[1] / a[1] - 1), 0.01', 'abs(b[1] / a[1] - 1), 10.0', 'A5 1%'), ('cases/r0_eval.py', 'ms["(b) oblique"] = measure(None, status=NOT_RUN', 'ms["(b) oblique"] = measure(None, status=PASS', 'R5 held part passes (E4)'), ('cases/r0_eval_judge.py', 'G_LIMIT, OLD_LIMIT = 1.5, 1.1', 'G_LIMIT, OLD_LIMIT = 1e9, 1.1', 'g limit'), ('cases/r0_eval_judge.py', 'G_LIMIT, OLD_LIMIT = 1.5, 1.1', 'G_LIMIT, OLD_LIMIT = 1.5, 1e9', 'old reading limit'), ('cases/r0_eval_judge.py', 'PASS if (limit is None or value <= limit) else FAIL', 'PASS', 'every threshold'), ('cases/r0_eval_judge.py', 'if r.get("diverged"):', 'if False:', 'diverged flag ignored'), ('cases/r0_eval_judge.py', 'if c.get("nan") or not c.get("reached"):', 'if False:', 'NaN / not reached ignored'), ('cases/r0_eval_judge.py', 'return MISSING, r\n    mon = r.get("monitor")', 'return None, r\n    mon = r.get("monitor")', 'no completion record accepted'), ('cases/r0_eval.py', 'if why is not None:', 'if False:', '#252 stop removed'), ('cases/r0_eval.py', 'raise NotApplicable("face_density = mean is not built by the case %s" % fn)', 'pass', 'face_density ignored (E3)'), ('cases/r0_eval.py', 'ns.tolerance = tolerance\n', 'pass\n', 'tolerance ignored (E3)'), ('cases/r0_eval.py', 'if unknown:\n        raise', 'if False:\n        raise', 'unknown keys accepted (E3)'), ('cases/r0_eval.py', 'missing = [t for t in times if t not in ref]', 'missing = []\n    r["amplitude"] = [x for x in r["amplitude"] if round(x[0], 6) in ref]', 'R9 partial reference (E6)'), ('cases/r0_eval.py', 'if st is not None:\n                        out[r]["measures"]["run|" + k]', 'if False:\n                        out[r]["measures"]["run|" + k]', 'unusable run not propagated'), ('cases/r0_eval.py', 'statuses and all(x == "PASS" for x in statuses)', 'statuses and any(x == "PASS" for x in statuses)', '_overall any'), ('cases/r0_eval.py', 'ROUND_LEVEL = 1e-11', 'ROUND_LEVEL = 1e-11  # no-op', '(control: no-op, must survive)')]
tree, scratch = sys.argv[1], sys.argv[2]
from concurrent.futures import ThreadPoolExecutor, as_completed

def one(i):
    f, a, b, what = M[i]
    d = os.path.join(scratch, "m%02d" % i)
    shutil.rmtree(d, ignore_errors=True)
    for sub in ("cases", "tests", "basilisk_cupy", "docs"):
        shutil.copytree(os.path.join(tree, sub), os.path.join(d, sub), ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(os.path.join(tree, "pyproject.toml"), d)
    s = open(os.path.join(d, f)).read()
    if s.count(a) != 1:
        return "SKIP(count %d)" % s.count(a), what
    open(os.path.join(d, f), "w").write(s.replace(a, b))
    try:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider",
                            "tests/test_r0_eval_judge.py", "tests/test_r0_eval.py"], cwd=d,
                           env=dict(os.environ, PYTHONPATH=d, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1"),
                           capture_output=True, text=True, timeout=600)
        state = "killed" if r.returncode else "SURVIVED"
    except subprocess.TimeoutExpired:
        state = "TIMEOUT"
    shutil.rmtree(d, ignore_errors=True)
    return state, what

res = {}
with ThreadPoolExecutor(8) as ex:
    for fut in as_completed([ex.submit(one, i) for i in range(len(M))]):
        st, what = fut.result()
        res[what] = st
        print("%-9s %s" % (st, what), flush=True)
print("survived %d, timeout %d, of %d (one is the no-op control)" % (
    sum(v == "SURVIVED" for v in res.values()), sum(v == "TIMEOUT" for v in res.values()), len(M)), flush=True)
