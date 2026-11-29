"""Mutation test of the verdict functions: apply one textual mutation at a time to a COPY of the PR's tree and run the
PR's own regression test (tests/test_r0_eval_judge.py). A mutant that survives is a criterion the test does not pin.
Usage: python mutate.py <tree of the PR> <scratch dir>"""
import os, shutil, subprocess, sys

J, V = 'cases/r0_eval.py', 'cases/r0_eval_judge.py'
M = [('cases/r0_eval.py', 'dv <= 0.01 and dy <= 0.01', 'True', 'R11 case 1 1% (previous survivor)'), ('cases/r0_eval.py', 'and get(old, "meta", "implementation") == meta["implementation"]', 'and True', 'resume: other commit accepted (previous survivor)'), ('cases/r0_eval.py', 'and not meta["implementation"]["dirty"])', ')', 'resume: dirty tree accepted (previous survivor)'), ('cases/r0_eval.py', 'and get(old, "meta", "inputs_sha256") == meta["inputs_sha256"]', 'and True', 'resume: other inputs accepted'), ('cases/r0_eval.py', 'return (old.get("config") == json.loads(json.dumps(conf)) and old.get("quick") == quick', 'return (old.get("quick") == quick', 'resume: other config accepted'), ('cases/r0_eval.py', 'if resumable(old, conf, quick, meta):', 'if True:', 'resume: evaluate() ignores resumable'), ('cases/r0_eval.py', 'if k in seen and not v.get("error")}', 'if k in seen}', 'resume: program errors kept'), ('cases/r0_eval.py', 'res = {k: v for k, v in old["runs"].items() if k in seen and not v.get("error")}', 'res = {}', 'resume: nothing reused'), ('cases/r0_eval.py', '*INPUT_FILES))},', '))},', 'dirty ignores design / references'), ('cases/r0_eval_judge.py', 'or not (sol.get("pressure") or {}).get("solves"):', ':', 'zero pressure solves accepted'), ('cases/r0_eval.py', 'out["diverged_with_unconverged_solves"] = True', 'pass', 'diverged + unconverged not noted'), ('cases/r0_eval.py', 'ROUND_LEVEL = 1e-11', 'ROUND_LEVEL = 1e-11  # no-op', '(control: no-op, must survive)')]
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
