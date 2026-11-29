"""E: PR 296 at 75562cb — incomplete / broken files through read(); the resume refusal; the record's metadata.
usage: cwd = a scratch dir; PYTHONPATH = tree; argv[1] = tree."""
import copy, json, os, random, subprocess, sys
from cases import r0_178_scan as Sc, r0_178_scan_read as R
tree = sys.argv[1]
doc = json.load(open(os.path.join(tree, "docs/figures/r0_178_scan_1.json")))
full = R.read(1, doc)
keys = list(doc["jobs"])
print("== 1. random completion orders (200), every number of finished jobs 0..63: a row on an incomplete combination?")
bad = 0; n_checks = 0
for seed in range(200):
    o = keys[:]; random.Random(seed).shuffle(o)
    for k in range(0, 64):
        part = dict(doc, jobs={a: doc["jobs"][a] for a in o[:k]})
        res = R.read(1, part)
        miss = set(o[k:])
        for q in ("question1", "question2"):
            for name, (row, _) in res[q].items():
                n = int(name.split()[0][2:]); forms = name.split()[1].split("/")
                touched = any("|n=%d|" % n in x and any(x.endswith("|form=" + f) for f in forms) for x in miss)
                n_checks += 1
                if (touched and not row.startswith("incomplete")) or (not touched and row != full[q][name][0]):
                    bad += 1
print("   %d combinations read, wrong: %d" % (n_checks, bad))
print("== 2. broken files")
k = next(a for a in keys if "|n=32|" in a and a.endswith("|form=P2x"))
other = next(a for a in keys if "|n=64|" in a and a.endswith("|form=P2"))
for name, f in {
    "a record of another job under this key": lambda d: d["jobs"].__setitem__(k, d["jobs"][other]),
    "a record {} under the key": lambda d: d["jobs"].__setitem__(k, {}),
    "an unexpected extra job": lambda d: d["jobs"].__setitem__("stage=1|theta=40.0|n=32|offset_cells=1.0|form=P2", d["jobs"][other]),
}.items():
    d = copy.deepcopy(doc); f(d)
    try:
        r = R.read(1, d)
        rows = [v[0] for q in ("question1", "question2") for v in r[q].values()]
        print("   %-42s complete=%s rows assigned: %s" % (name, r["complete"], sorted({x.split(":")[0] for x in rows if x.startswith("row")}) or "none"))
    except Exception as e:
        print("   %-42s raises %s" % (name, type(e).__name__))
print("== 3. the record's metadata")
m = doc.get("meta"); print("   ", m)
h = subprocess.run(["git", "-C", tree, "rev-parse", "295fd1c"], capture_output=True, text=True).stdout.strip()
jv = subprocess.run(["git", "-C", tree, "show", "295fd1c:cases/r0_eval_judge.py"], capture_output=True, text=True).stdout
print("    commit is 295fd1c: %s | judge version at 295fd1c matches: %s" % (m["commit"] == h, ('JUDGE_VERSION = "%s"' % m["judge_version"]) in jv))
old = json.loads(subprocess.run(["git", "-C", tree, "show", "ddbfd3b:docs/figures/r0_178_scan_1.json"], capture_output=True, text=True).stdout)
print("    jobs and static_K unchanged from ddbfd3b:", old["jobs"] == doc["jobs"] and old["static_K"] == doc["static_K"])
print("== 4. resume refusal (main() with every job present: nothing is run)")
os.makedirs("docs/figures", exist_ok=True)
now = Sc.metadata()
def resume(label, meta, cur=None):
    d = dict(doc, meta=meta); json.dump(d, open("docs/figures/r0_178_scan_1.json", "w"))
    real = Sc.metadata; Sc.metadata = lambda: dict(cur or now)
    a = sys.argv; sys.argv = ["x", "1"]
    try:
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            Sc.main()
        print("    %-52s resumed" % label)
    except SystemExit:
        print("    %-52s refused" % label)
    finally:
        Sc.metadata = real; sys.argv = a
clean = dict(now, commit="c" * 40, dirty=False)
resume("same commit / judge / environment", clean, clean)
resume("another commit", dict(clean, commit="d" * 40), clean)
resume("no metadata", None, clean)
resume("current tree dirty", clean, dict(clean, dirty=True))
resume("the file was made by a DIRTY tree, current clean", dict(clean, dirty=True), clean)
resume("no git (commit empty on both sides)", dict(clean, commit=""), dict(clean, commit=""))
