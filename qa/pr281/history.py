"""E (QA): are earlier verdicts kept? full rows -> --rejudge -> another row into the same --out; then a finished output
from another reference refuses. cwd = tree. Usage: python history.py <scratch dir>"""
import json, os, shutil, subprocess, sys
tree, d = os.getcwd(), sys.argv[1]; shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
env = dict(os.environ, PYTHONPATH=tree, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1")
def run(*a): return subprocess.run([sys.executable, "-m", "cases.r0_eval", *a], cwd=tree, env=env, capture_output=True, text=True)
out = os.path.join(d, "x.json")
run("--config", "r0", "--quick", "--rows", "A5", "--np", "2", "--out", out)
run("--rejudge", out)
h1 = len(json.load(open(out)).get("history", []))
run("--config", "r0", "--quick", "--rows", "R2", "--np", "2", "--out", out)
doc = json.load(open(out))
print("history entries after rejudge: %d | after adding another row to the same --out: %d" % (h1, len(doc.get("history", []))))
print("rows now:", [r for r in doc["rows"] if not r.startswith("_")], "| previous_rows kept:", "previous_rows" in doc["meta"])
ref = os.path.join(tree, "docs/figures/capwave_exact_10periods.json"); keep = open(ref).read(); before = open(out, "rb").read()
try:
    open(ref, "a").write(" \n"); r = run("--config", "r0", "--quick", "--rows", "A5", "--np", "2", "--out", out)
    print("finished output + edited reference: exit %d, output unchanged: %s" % (r.returncode, open(out, "rb").read() == before))
finally:
    open(ref, "w").write(keep)
print("git status:", subprocess.run(["git", "status", "--porcelain"], cwd=tree, capture_output=True, text=True).stdout.strip() or "clean")
