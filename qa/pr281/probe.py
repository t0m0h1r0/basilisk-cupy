"""E (QA) of PR #281 (3ed2f44): the recorded command, the kept history, the committed first-version files. cwd = tree."""
import json, os, sys, hashlib, subprocess
sys.path.insert(0, ".")
from cases import r0_eval as ev
print("== recorded command (cwd = tree)")
for out in ("/elsewhere/deep/x.json", "--out=/elsewhere/deep/x.json", os.path.abspath("docs/figures/x.json"), "../sibling-dir/deep/x.json",
            "--out=../sibling-dir/deep/x.json"):
    sys.argv = ["cases/r0_eval.py"] + ([out] if out.startswith("--") else ["--out", out])
    shown = ev._command().split("cases.r0_eval ", 1)[-1] if "cases.r0_eval " in ev._command() else ev._command().split("r0_eval.py ", 1)[-1]
    print("%-52s -> %s" % (out.replace(os.getcwd(), "<TREE>"), shown))
print("== committed first-version files: only status_note added")
for c in ("r0", "basilisk", "conserving-base"):
    f = "docs/figures/r0_eval_%s.json" % c
    new = json.load(open(f)); old = json.loads(subprocess.run(["git", "show", "origin/main:" + f], capture_output=True, check=True).stdout)
    note = new.pop("status_note", None)
    print("%-16s note %s | rest identical: %s" % (c, bool(note), json.dumps(new, sort_keys=True) == json.dumps(old, sort_keys=True)))
