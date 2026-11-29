"""E (QA): really stop the evaluation (SIGKILL of the whole process group, twice) and resume; compare with an
uninterrupted run. Then: what happens to the partial file when resuming is refused.
Usage: python kill_resume.py <tree (clean checkout)> <scratch dir>"""
import json, math, os, shutil, signal, subprocess, sys, time
tree, d = sys.argv[1], sys.argv[2]
shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
env = dict(os.environ, PYTHONPATH=tree, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1")
ROWS = "A1,S3,R2,R8,A5,R5"
def cmd(out, *extra):
    return [sys.executable, "-u", "-m", "cases.r0_eval", "--config", "r0", "--rows", ROWS, "--quick", "--np", "2", "--out", out, *extra]
def runs_in(p):
    try: return len(json.load(open(p))["runs"])
    except (OSError, ValueError, KeyError): return 0
def full(out):
    r = subprocess.run(cmd(out), cwd=tree, env=env, capture_output=True, text=True)
    return r.stdout
def killed(out, at):
    p = subprocess.Popen(cmd(out), cwd=tree, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    while p.poll() is None and runs_in(out + ".partial") < at: time.sleep(0.05)
    alive = p.poll() is None
    if alive: os.killpg(p.pid, signal.SIGKILL); p.wait()
    return alive, runs_in(out + ".partial")
a, b = os.path.join(d, "full.json"), os.path.join(d, "cut.json")
full(a)
A = json.load(open(a))
n = len(A["runs"])
print("uninterrupted: %d runs" % n)
print("kill 1 (killed while running, runs saved):", killed(b, 3), "| final JSON exists:", os.path.exists(b))
print("kill 2:", killed(b, n - 5), "| final JSON exists:", os.path.exists(b))
log = full(b)
print([l for l in log.splitlines() if "resum" in l])
B = json.load(open(b))
DROP = {"seconds"}
def diff(x, y, path=""):
    if isinstance(x, dict) and isinstance(y, dict):
        out = []
        for k in sorted(set(x) | set(y)):
            if k in DROP: continue
            out += diff(x.get(k), y.get(k), path + "/" + str(k))
        return out
    if isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
        return [z for i, (u, v) in enumerate(zip(x, y)) for z in diff(u, v, path + "/%d" % i)]
    if isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y): return []
    return [] if x == y else [path]
dr = diff(A["runs"], B["runs"])
print("runs: %d vs %d, differing fields: %d %s" % (len(A["runs"]), len(B["runs"]), len(dr), dr[:4]))
print("verdicts differing:", diff(A["rows"], B["rows"])[:4])
print("meta differing:", diff(A["meta"], B["meta"]))
# --- refusal: is the earlier partial kept?
c = os.path.join(d, "ref.json")
print("partial before refusal:", killed(c, n - 5)[1], "runs")
ref = os.path.join(tree, "docs/figures/capwave_exact_10periods.json")
keep = open(ref).read(); open(ref, "a").write(" \n")
try:
    before = os.stat(c + ".partial").st_mtime_ns
    q = subprocess.Popen(cmd(c), cwd=tree, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    while q.poll() is None and os.stat(c + ".partial").st_mtime_ns == before: time.sleep(0.05)
    if q.poll() is None: os.killpg(q.pid, signal.SIGKILL); q.wait()
    p = json.load(open(c + ".partial"))
    print("refused resume (reference edited), stopped after its first save: partial now holds", len(p["runs"]), "runs")
finally:
    open(ref, "w").write(keep)
log = full(c)
print("reference restored, run again ->", [l for l in log.splitlines() if "resum" in l] or "nothing resumed (all recomputed)")
print("git status of the tree:", subprocess.run(["git", "status", "--porcelain"], cwd=tree, capture_output=True, text=True).stdout.strip() or "clean")
