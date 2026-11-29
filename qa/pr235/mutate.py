"""Mutation test of the verdict functions: apply one textual mutation at a time to a COPY of the PR's tree and run the
PR's own regression test (tests/test_r0_eval_judge.py). A mutant that survives is a criterion the test does not pin.
Usage: python mutate.py <tree of the PR> <scratch dir>"""
import os, shutil, subprocess, sys

J, V = "cases/r0_eval.py", "cases/r0_eval_judge.py"
M = [  # (file, original, mutant, meaning)
    (J, '("velocity_error", TOL_LEVEL)', '("velocity_error", 1e-2)', "R2 velocity threshold 1e-8 -> 1e-2"),
    (J, '("mass", 1e-10), ("momentum", 1e-9)', '("mass", 1e-2), ("momentum", 1e-9)', "R2 mass threshold"),
    (J, 'threshold(res, k, ("momentum_change",), 1e-9)', 'threshold(res, k, ("momentum_change",), 1e-1)', "R3 vortex threshold"),
    (J, 's >= 1.8 else FAIL', 's >= 0.5 else FAIL', "R1(a) order 1.8 -> 0.5"),
    (J, 'min(orders) >= 0.8', 'min(orders) >= -9', "R1(b) order 0.8 -> -9"),
    (J, 'u20 <= 1.1 * u1', 'u20 <= 1e9 * u1 + 1', "R5 growth 1.1 -> none"),
    (J, 'u1 <= TOL_LEVEL and', 'u1 <= 1.0 and', "R5 t=1 threshold"),
    (J, '("parasitic", "late_max"), TOL_LEVEL)', '("parasitic", "late_max"), 1.0)', "R6 parasitic threshold"),
    (J, 'all(b < a for a, b in zip(me[:-1], me[1:]))', 'True', "R7 monotone decrease removed"),
    (J, 'm2, _ = compare_rows(conf, res, "R7", grids, DROP_OFFSETS, ("drift", "max"), "R7s", "drift")', 'm2 = {}', "R7 drift comparison removed"),
    (J, 'umax <= 10.0 and', 'True and', "R8 max|u| <= 10 removed"),
    (J, 'dtmin >= 1e-3 * dt0', 'True', "R8 dt floor removed"),
    (J, 'ke <= 0.01', 'ke <= 10', "R8 energy 1% -> 1000%"),
    (J, 'for q in ("period", "damping", "amplitude"):\n        m, _', 'for q in ("period",):\n        m, _', "R9 damping/amplitude removed"),
    (J, 'conv = all(all(e[i + 1][k] < e[i][k] for i in range(3)) for k in range(3))', 'conv = True', "R10 convergence removed"),
    (J, 'dv <= 0.01 and dy <= 0.01', 'True', "R11 1% removed"),
    (J, 'max(vals["mass"]) <= 1e-10 and max(vals["momentum"]) <= 1e-9 and max(vals["divergence"]) <= TOL_LEVEL', 'True', "S3(i) removed"),
    (J, 'ok = all(all(l2[b][k] < l2[a][k] for a, b in zip(grids[:-1], grids[1:])) for k in range(3))', 'ok = True', "S3(ii) removed"),
    (J, 'all(b <= 1.1 * a for a, b in long.values())', 'True', "S3(iii) no-accumulation removed"),
    (J, 'ok = all(gapT[b] < gapT[a] for a, b in zip(grids[:-1], grids[1:])) and \\', 'ok = \\', "S3(iii) gap decrease removed"),
    (J, '("max_err",), TOL_LEVEL', '("max_err",), 1.0', "A1 threshold"),
    (J, 'abs(b[1] / a[1] - 1), 0.01', 'abs(b[1] / a[1] - 1), 10.0', "A5 1% -> 1000%"),
    (J, 'measure(sizes.get(conf["name"]),\n                                                  status=not_worse(sizes.get(conf["name"]), others), others=others)',
        'measure(0.0, status=PASS)', "A7 size comparison removed"),
    (V, 'G_LIMIT, OLD_LIMIT = 1.5, 1.1', 'G_LIMIT, OLD_LIMIT = 1e9, 1.1', "g limit removed"),
    (V, 'G_LIMIT, OLD_LIMIT = 1.5, 1.1', 'G_LIMIT, OLD_LIMIT = 1.5, 1e9', "old-reading limit removed"),
    (V, 'ok = ok and mine <= v + w', 'ok = ok and mine <= 1e9 * v + w', "'not worse' always true"),
    (V, 'return PASS if ok else FAIL\n', 'return PASS\n', "not_worse never FAILs"),
    (V, 'PASS if (limit is None or value <= limit) else FAIL', 'PASS', "every threshold removed"),
    (V, 'if finite(te) and finite(t) and t < te * (1 - 1e-9) - 1e-12:', 'if False:', "truncation by t removed"),
    (V, 'if r.get("failed") or r.get("blew"):', 'if False:', "failed flag ignored"),
]
tree, scratch = sys.argv[1], sys.argv[2]
surv = []
for i, (f, a, b, what) in enumerate(M):
    d = os.path.join(scratch, "m%02d" % i)
    shutil.rmtree(d, ignore_errors=True)
    for sub in ("cases", "tests", "basilisk_cupy"):
        shutil.copytree(os.path.join(tree, sub), os.path.join(d, sub), ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(os.path.join(tree, "pyproject.toml"), d)
    s = open(os.path.join(d, f)).read()
    n = s.count(a)
    if n != 1:
        print("SKIP (pattern count %d): %s" % (n, what)); continue
    open(os.path.join(d, f), "w").write(s.replace(a, b))
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests/test_r0_eval_judge.py"],
                       cwd=d, env=dict(os.environ, PYTHONPATH=d, PYTHONDONTWRITEBYTECODE="1"), capture_output=True, text=True)
    state = "killed  " if r.returncode else "SURVIVED"
    if not r.returncode: surv.append(what)
    print(state, what)
    shutil.rmtree(d)
print("survived %d of %d" % (len(surv), len(M)))
