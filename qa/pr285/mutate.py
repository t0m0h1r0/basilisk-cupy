"""E (QA) of PR #285: mutations of the configuration key, run against the three R0 test files.
Usage: python mutate.py <tree> <scratch>"""
import os, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
F = "cases/r0_eval.py"
M = [
 ('ns.viscous_rho_coarsening = conf["viscous_rho_coarsening"]', 'pass', "configuration not applied to the solver"),
 ('"project_start": True, "viscous_rho_coarsening": "min"},', '"project_start": True},', "r0-min without the key"),
 (', "viscous_rho_coarsening": ("mean", "harmonic", "min")}', '}', "unknown value not rejected"),
 ('"project_start": True, "viscous_rho_coarsening": "min"},', '"project_start": False, "viscous_rho_coarsening": "min"},', "r0-min differs from r0 in another key"),
 ('ROUND_LEVEL = 1e-11', 'ROUND_LEVEL = 1e-11  # no-op', "(control: no-op, must survive)"),
]
tree, scratch = sys.argv[1], sys.argv[2]
def one(i):
    a, b, what = M[i]
    d = os.path.join(scratch, "m%d" % i); shutil.rmtree(d, ignore_errors=True)
    for sub in ("cases", "tests", "basilisk_cupy", "docs", "design"):
        shutil.copytree(os.path.join(tree, sub), os.path.join(d, sub), ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(os.path.join(tree, "pyproject.toml"), d)
    s = open(os.path.join(d, F)).read()
    if s.count(a) != 1: return "SKIP(%d)" % s.count(a), what
    open(os.path.join(d, F), "w").write(s.replace(a, b))
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests/test_r0_eval_judge.py", "tests/test_r0_eval.py", "tests/test_r0_parts.py"],
                       cwd=d, env=dict(os.environ, PYTHONPATH=d, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1"), capture_output=True, text=True, timeout=500)
    shutil.rmtree(d, ignore_errors=True)
    return "killed" if r.returncode else "SURVIVED", what
with ThreadPoolExecutor(5) as ex:
    for st, what in ex.map(one, range(len(M))): print("%-9s %s" % (st, what), flush=True)
