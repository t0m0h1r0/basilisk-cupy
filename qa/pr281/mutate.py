"""Mutation test of the verdict functions: apply one textual mutation at a time to a COPY of the PR's tree and run the
PR's own regression test (three R0 test files). A mutant that survives is a criterion the test does not pin.
Usage: python mutate.py <tree of the PR> <scratch dir>"""
import os, shutil, subprocess, sys

J, V = 'cases/r0_eval.py', 'cases/r0_eval_judge.py'
F = 'cases/r0_eval.py'
# (old, new, occurrence index or None for a unique match, description)
M = [
 ('other.update({k: v for k, v in old["runs"].items() if k not in seen})', 'pass', None, 'partial: other rows dropped'),
 ('other.update({k: v for k, v in prev.get("runs", {}).items() if k not in seen})', 'pass', None, 'final: other rows dropped'),
 ('res.update({k: v for k, v in prev.get("runs", {}).items() if k in seen and not v.get("error")})', 'pass', None, 'final: own saved runs not reused'),
 ('res.update({k: v for k, v in prev.get("runs", {}).items() if k in seen and not v.get("error")})', 'res.update({k: v for k, v in prev.get("runs", {}).items() if k in seen})', None, 'final: program errors reused'),
 ('meta["previous_rows"] = {"rows": prev.get("rows"), "meta": prev.get("meta")}', 'pass', None, 'old verdicts not kept'),
 ('judged = list(dict.fromkeys(', 'judged = list(rows) or list(dict.fromkeys(', None, 'previous rows not judged again'),
 ('"runs": allruns}', '"runs": res}', None, 'final JSON: only own runs'),
 ('dump(partial, {**other, **res})', 'dump(partial, res)', None, 'partial: only own runs written'),
 ('if resumable(prev, conf, quick, meta):', 'if True:', None, 'final extended without the resume check'),
 ('raise ResumeRefused("%s exists and can not be extended', 'print("%s exists and can not be extended', None, 'final: refusal continues'),
 ('os.replace(out, aside)', 'pass', None, '--fresh does not move the final aside'),
 ('elif refused == "aside":\n            aside = "%s.refused-%s" % (out,', 'elif False:\n            aside = "%s.refused-%s" % (out,', None, '--fresh ignored for the final'),
 ('return k + "=" + rel(v)', 'return x', None, '--k=/abs not relativized'),
 ('return os.path.relpath(x) if os.path.isabs(x) else x', 'return os.path.relpath(x) if os.path.exists(x) and os.path.isabs(x) else x', None, 'non-existing absolute path kept'),
 ('"from": os.path.basename(partial)}', '"from": partial}', None, 'resumed.from: full path (partial)'),
 ('"from": os.path.basename(out)}', '"from": out}', None, 'resumed.from: full path (final)'),
 ('raise ResumeRefused("%s exists and can not be resumed', 'print("%s exists and can not be resumed', None, 'partial: refusal continues'),
 ('os.replace(partial, aside)', 'pass', None, '--fresh does not move the partial aside'),
 ('and get(old, "meta", "environment") == meta["environment"]', 'and True', None, 'resume: other environment accepted'),
 ('and get(old, "meta", "inputs_sha256") == meta["inputs_sha256"]', 'and True', None, 'resume: other inputs accepted'),
 ('if resumable(old, conf, quick, meta):', 'if True:', None, 'partial resumed without check'),
 ('res.update({k: v for k, v in old["runs"].items() if k in seen and not v.get("error")})', 'pass', None, 'partial: nothing reused'),
 ('res.update({k: v for k, v in old["runs"].items() if k in seen and not v.get("error")})', 'res.update({k: v for k, v in old["runs"].items() if k in seen})', None, 'partial: errors reused'),
 ('*INPUT_FILES))},', '))},', None, 'dirty ignores design / references'),
 ('out["diverged_with_unconverged_solves"] = True', 'pass', None, 'diverged + unconverged not noted'),
 ('"command": _command(),', '"command": " ".join(sys.argv),', None, 'command recorded raw'),
 ('return os.path.basename(x) if r.startswith("..") else r', 'return r', None, 'outside-tree path recorded as ../..'),
 ('history = list(prev.get("history") or []) + [', 'history = [', None, 'rejudge history dropped'),
 ('        doc["history"] = history\n', '        pass\n', None, 'history not written'),
 ('os.replace(out + ".tmp", out)', 'os.replace(out + ".tmp", out + ".new")', None, 'final not replaced'),
 ('with open(out + ".tmp", "w") as fh:            # a temporary file, then replaced (never half-written)', 'os.replace(out, out + ".tmp") if os.path.exists(out) else None\n        with open(out + ".tmp", "w") as fh:', None, 'final moved away before writing (not atomic)'),
 ('ROUND_LEVEL = 1e-11', 'ROUND_LEVEL = 1e-11  # no-op', None, '(control: no-op, must survive)'),
]
tree, scratch = sys.argv[1], sys.argv[2]
from concurrent.futures import ThreadPoolExecutor, as_completed

def one(i):
    a, b, _, what = M[i]
    f = F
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
                            "tests/test_r0_eval_judge.py", "tests/test_r0_eval.py", "tests/test_r0_parts.py"], cwd=d,
                           env=dict(os.environ, PYTHONPATH=d, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1"),
                           capture_output=True, text=True, timeout=600)
        state = "killed" if r.returncode else "SURVIVED"
    except subprocess.TimeoutExpired:
        state = "TIMEOUT"
    shutil.rmtree(d, ignore_errors=True)
    return state, what

res = {}
with ThreadPoolExecutor(10) as ex:
    for fut in as_completed([ex.submit(one, i) for i in range(len(M))]):
        st, what = fut.result()
        res[what] = st
        print("%-9s %s" % (st, what), flush=True)
print("survived %d, timeout %d, of %d (one is the no-op control)" % (
    sum(v == "SURVIVED" for v in res.values()), sum(v == "TIMEOUT" for v in res.values()), len(M)), flush=True)
