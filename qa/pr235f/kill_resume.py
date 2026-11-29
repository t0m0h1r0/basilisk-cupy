"""E (QA) of PR #235 (2b9721f): real SIGKILL + resume; refusal; the same --out with other --rows; paths in meta.
Usage: python kill_resume.py <tree (clean checkout)> <scratch dir>"""
import json, math, os, shutil, signal, subprocess, sys, time
tree, d = sys.argv[1], sys.argv[2]
shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
env = dict(os.environ, PYTHONPATH=tree, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1")
ROWS = "A1,S3,R2,R8,A5,R5"
def cmd(out, rows=ROWS, *extra, quick=True):
    return [sys.executable, "-u", "-m", "cases.r0_eval", "--config", "r0", "--rows", rows, "--np", "2", "--out", out,
            *(["--quick"] if quick else []), *extra]
def n_runs(p):
    try: return len(json.load(open(p))["runs"])
    except (OSError, ValueError, KeyError): return 0
def full(out, *a, **k):
    return subprocess.run(cmd(out, *a, **k), cwd=tree, env=env, capture_output=True, text=True)
def killed(out, at):
    p = subprocess.Popen(cmd(out), cwd=tree, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    while p.poll() is None and n_runs(out + ".partial") < at: time.sleep(0.05)
    if p.poll() is None: os.killpg(p.pid, signal.SIGKILL); p.wait()
    return n_runs(out + ".partial")
def diff(x, y, path=""):
    if isinstance(x, dict) and isinstance(y, dict):
        return [z for k in sorted(set(x) | set(y)) if k != "seconds" for z in diff(x.get(k), y.get(k), path + "/" + str(k))]
    if isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
        return [z for i, (u, v) in enumerate(zip(x, y)) for z in diff(u, v, path + "/%d" % i)]
    if isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y): return []
    return [] if x == y else [path]
a, b = os.path.join(d, "full.json"), os.path.join(d, "cut.json")
full(a); A = json.load(open(a)); n = len(A["runs"])
k1 = killed(b, 3); k2 = killed(b, n - 5); full(b); B = json.load(open(b))
print("1. SIGKILL twice (%d, %d saved) then resume: resumed %s | runs differing %d, verdicts differing %d, meta differing %s"
      % (k1, k2, B["meta"].get("resumed", {}).get("runs"), len(diff(A["runs"], B["runs"])), len(diff(A["rows"], B["rows"])), diff(A["meta"], B["meta"])))
c = os.path.join(d, "ref.json"); saved = killed(c, n - 5); before = open(c + ".partial", "rb").read()
ref = os.path.join(tree, "docs/figures/capwave_exact_10periods.json"); keep = open(ref).read(); open(ref, "a").write(" \n")
try:
    r = full(c)
    print("2. reference edited: exit %d, partial unchanged: %s" % (r.returncode, open(c + ".partial", "rb").read() == before))
finally:
    open(ref, "w").write(keep)
e = os.path.join(d, "rows.json"); saved = killed(e, n - 5)
had = set(json.load(open(e + ".partial"))["runs"])
r = full(e, "R2,A5")                      # the same --out, fewer rows (R2 and A5 not all done or already done)
now = set(json.load(open(e + ".partial"))["runs"])
print("3a. same --out, --rows R2,A5: exit %d, partial %d -> %d runs (lost %d)" % (r.returncode, len(had), len(now), len(had - now)))
e = os.path.join(d, "rows2.json"); saved = killed(e, 8)
had = set(json.load(open(e + ".partial"))["runs"])
r = full(e, "R10")                        # the same --out, another row
now = set(json.load(open(e + ".partial"))["runs"])
print("3b. same --out, --rows R10:   exit %d, partial %d -> %d runs (lost %d of the saved ones)" % (r.returncode, len(had), len(now), len(had - now)))
cmdline = B["meta"]["command"]
print("4. meta.command contains the scratch directory (absolute --out):", d in cmdline,
      "| meta.resumed.from absolute:", os.path.isabs(B["meta"]["resumed"]["from"]))
print("git status of the tree:", subprocess.run(["git", "status", "--porcelain"], cwd=tree, capture_output=True, text=True).stdout.strip() or "clean")
