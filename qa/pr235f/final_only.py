"""E (QA) of PR #235 (aebeea4): the finished JSON WITHOUT a .partial beside it (as a committed result file is).
cwd = tree (clean). Usage: python final_only.py <scratch dir>"""
import glob, json, os, shutil, subprocess, sys
tree, d = os.getcwd(), sys.argv[1]; shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
env = dict(os.environ, PYTHONPATH=tree, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1")
def run(rows, out, *a):
    return subprocess.run([sys.executable, "-m", "cases.r0_eval", "--config", "r0", "--quick", "--rows", rows, "--np", "2",
                           "--out", out, *a], cwd=tree, env=env, capture_output=True, text=True)
base = os.path.join(d, "base.json"); run("A5", base); os.remove(base + ".partial")
B = json.load(open(base))
def fresh_copy(name):
    p = os.path.join(d, name); shutil.copy(base, p); return p
p = fresh_copy("add.json"); r = run("R2", p); D = json.load(open(p))
print("a. add another row: exit %d, A5 runs lost %d, rows %s, previous_rows %s" % (
    r.returncode, len(set(B["runs"]) - set(D["runs"])), [x for x in D["rows"] if x != "_overall"], "previous_rows" in D["meta"]))
ref = os.path.join(tree, "docs/figures/capwave_exact_10periods.json"); keep = open(ref).read()
try:
    open(ref, "a").write(" \n")
    p = fresh_copy("ref.json"); r = run("R2", p)
    print("b. reference edited: exit %d, output unchanged: %s" % (r.returncode, open(p, "rb").read() == open(base, "rb").read()))
    p = fresh_copy("aside.json"); r = run("R2", p, "--fresh"); old = glob.glob(p + ".refused-*")
    print("c. same with --fresh: exit %d, moved aside %d, identical: %s" % (
        r.returncode, len(old), bool(old) and open(old[0], "rb").read() == open(base, "rb").read()))
finally:
    open(ref, "w").write(keep)
p = fresh_copy("trunc.json"); raw = open(p, "rb").read(); open(p, "wb").write(raw[: len(raw) // 2])
r = run("R2", p, "--fresh")
print("d. truncated final + --fresh: exit %d, last line: %s" % (r.returncode, (r.stderr.strip().splitlines() or ["-"])[-1][:60]))
print("git status:", subprocess.run(["git", "status", "--porcelain"], cwd=tree, capture_output=True, text=True).stdout.strip() or "clean")
