"""#422 (A's 6.1a): tools/ops/push_guard.py -- the rules on the pull requests of a branch, and the command line with a
fake gh and a fake git (absolute paths; an environment where the real gh fails; the fake gh's use checked before any
push), with mutants of the rules."""

import importlib.util
import json
import os
import stat
import subprocess
import sys

import pytest

_spec = importlib.util.spec_from_file_location(
    "push_guard", os.path.join(os.path.dirname(__file__), "..", "tools", "ops", "push_guard.py"))
G = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(G)


def pr(n, state="open", merged=False, labels=()):
    return {"number": n, "state": state, "merged_at": "2026-12-03T00:00:00Z" if merged else None,
            "labels": [{"name": x} for x in labels]}


def check_rules(decide):
    assert decide([], "b")[0] is True                                            # no PR
    assert decide([pr(1)], "b")[0] is True                                       # open, not under review
    assert decide([pr(1, "closed", merged=True)], "b")[0] is False              # (1) merged
    assert decide([pr(1, "closed", merged=True)], "b", 1)[0] is False           # (1) even when named
    assert decide([pr(1, "closed"), pr(2, "closed", merged=True)], "b")[0] is False
    assert decide([pr(1, "closed")], "b")[0] is True                             # closed, not merged
    for lab in ("needs:c", "needs:e"):
        ok, why = decide([pr(7, labels=(lab,))], "b")
        assert ok is False and why.startswith("(2)") and "--pr 7" in why, lab   # (2) under review, not named
        assert decide([pr(7, labels=(lab,))], "b", 7)[0] is True                 # named: a fix for its review
    assert decide([pr(7, labels=("owner:a",))], "b")[0] is True                  # other labels do not stop
    ok, why = decide([pr(7, labels=("needs:c",))], "b", 8)                       # (3) named another PR
    assert ok is False and why.startswith("(3)")
    assert decide([], "b", 8)[0] is False                                        # (3) no PR at all
    assert decide([pr(8, "closed")], "b", 8)[0] is False                         # (3) named a closed PR
    ok, why = decide([pr(7, labels=("needs:c",)), pr(8)], "b", 8)              # two open PRs: naming the other
    assert ok is False and why.startswith("(2)")                                 # one does not pass the reviewed one


def test_rules():
    check_rules(G.decide)


def _exe(path, body):
    with open(path, "w") as fh:
        fh.write(body)
    os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR)


@pytest.fixture
def fakes(tmp_path):
    """A fake gh (prints the PR list in PRS, records its call) and a fake git (records its call), by absolute path;
    the real gh cannot work here (empty config dir, invalid token, PATH without it)."""
    d = tmp_path / "bin"
    d.mkdir()
    log = tmp_path / "calls"
    _exe(str(d / "gh"), "#!/bin/sh\necho \"gh $*\" >> '%s'\n[ -n \"$FAIL\" ] && exit 1\ncat '%s'\n"
         % (log, tmp_path / "prs.json"))
    _exe(str(d / "git"), "#!/bin/sh\necho \"git $*\" >> '%s'\n" % log)
    cfg = tmp_path / "ghcfg"
    cfg.mkdir()
    env = {"PATH": "/usr/bin:/bin", "GH_CONFIG_DIR": str(cfg), "GH_TOKEN": "invalid", "HOME": str(tmp_path),
           "PUSH_GUARD_GH": str(d / "gh"), "PUSH_GUARD_GIT": str(d / "git"), "PUSH_GUARD_REPO": "o/r"}
    return tmp_path, env, log


def run(tmp, env, prs, *args, fail=False):
    (tmp / "prs.json").write_text(json.dumps(prs))
    e = dict(env, **({"FAIL": "1"} if fail else {}))
    p = subprocess.run([sys.executable, G.__file__, *args], env=e, capture_output=True, text=True)
    calls = (tmp / "calls").read_text().splitlines() if (tmp / "calls").exists() else []
    (tmp / "calls").unlink(missing_ok=True)
    return p.returncode, calls


def test_cli(fakes):
    tmp, env, log = fakes
    code, calls = run(tmp, env, [], "feat")
    assert calls[0] == "gh api repos/o/r/pulls?head=o:feat&state=all&per_page=100"          # the fake gh was used
    assert code == 0 and calls[1:] == ["git push -u origin feat"]
    code, calls = run(tmp, env, [pr(5, labels=("needs:e",))], "feat")
    assert code == 1 and len(calls) == 1 and calls[0].startswith("gh ")                       # stopped: no push
    code, calls = run(tmp, env, [pr(5, labels=("needs:e",))], "feat", "--pr", "5")
    assert code == 0 and calls[-1] == "git push -u origin feat"
    code, calls = run(tmp, env, [pr(5, "closed", merged=True)], "feat", "--pr", "5")
    assert code == 1 and not any(c.startswith("git ") for c in calls)
    code, calls = run(tmp, env, [], "feat", fail=True)                                        # cannot check -> stop
    assert code == 2 and not any(c.startswith("git ") for c in calls)
    for bad in ([], ["a", "b"], ["--pr"], ["feat", "--pr", "x"], ["-f"]):
        code, calls = run(tmp, env, [], *bad)
        assert code == 2 and calls == [], bad


MUTANTS = [
    ("merged", "    if merged:\n        return False", "    if False:\n        return False"),
    ("review", "if labels & set(REVIEW) and p[\"number\"] != pr:", "if False:"),
    ("review named any", "if labels & set(REVIEW) and p[\"number\"] != pr:", "if labels & set(REVIEW) and pr is None:"),
    ("review c only", "REVIEW = (\"needs:c\", \"needs:e\")", "REVIEW = (\"needs:c\",)"),
    ("pr not open", "if pr is not None and pr not in [p[\"number\"] for p in open_]:", "if False:"),
    ("open any state", "open_ = [p for p in prs if p.get(\"state\") == \"open\"]", "open_ = list(prs)"),
]


@pytest.mark.parametrize("name,old,new", MUTANTS)
def test_mutants_fail(name, old, new):
    src = open(G.__file__, encoding="utf-8").read()
    assert src.count(old) == 1, name
    mod = type(G)("pg_mut")
    exec(compile(src.replace(old, new), "pg_mut", "exec"), mod.__dict__)
    with pytest.raises(AssertionError):
        check_rules(mod.decide)


CLI_MUTANTS = [
    ("cli no stop", "    if not ok:\n        return 1\n", "    if not ok:\n        pass\n"),
    ("cli check skipped on error", "        print(\"止めた（確かめられない）：%s\" % exc, file=sys.stderr)\n        return 2",
     "        prs = []"),
    ("cli pr ignored", "    ok, why = decide(prs, branch, pr)", "    ok, why = decide(prs, branch)"),
]


@pytest.mark.parametrize("name,old,new", CLI_MUTANTS)
def test_cli_mutants_fail(name, old, new, fakes, tmp_path):
    src = open(G.__file__, encoding="utf-8").read()
    assert src.count(old) == 1, name
    mutated = tmp_path / "push_guard_mut.py"
    mutated.write_text(src.replace(old, new), encoding="utf-8")
    saved = G.__file__
    G.__file__ = str(mutated)
    try:
        with pytest.raises(AssertionError):
            test_cli(fakes)
    finally:
        G.__file__ = saved
