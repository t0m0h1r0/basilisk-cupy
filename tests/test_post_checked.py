"""F その 36: tools/ops/post_checked.sh posts only when the leak check exits 0 (fake leakcheck and fake gh)."""

import os
import subprocess

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SH = os.path.join(ROOT, "tools", "ops", "post_checked.sh")


def run(tmp_path, args, leak_exit=0, tools=True, body="本文", only=None):
    b = tmp_path / "bin"
    b.mkdir(parents=True, exist_ok=True)
    (b / "gh").write_text('#!/usr/bin/env bash\necho "$*" >> "%s"\necho 123\n' % (tmp_path / "gh.log"))
    (b / "gh").chmod(0o755)
    lc = tmp_path / "leakcheck.py"
    lc.write_text("import sys\nif 'LEAK' in open(sys.argv[-1], encoding='utf-8').read():\n    sys.exit(1)\n"
                  "sys.exit(%d)\n" % leak_exit)                    # fails on the word LEAK in the checked text
    loc = tmp_path / "local.toml"
    loc.write_text("")
    f = tmp_path / "body.md"
    f.write_text(body)
    env = dict(os.environ, PATH="%s:%s" % (b, os.environ["PATH"]))
    env.pop("LEAKCHECK", None)
    env.pop("LEAKCHECK_LOCAL", None)
    if tools:
        env.update(LEAKCHECK=str(lc), LEAKCHECK_LOCAL=str(loc))
    if only == "LEAKCHECK":                              # one of the two set (E on #512)
        env.update(LEAKCHECK=str(lc))
    if only == "LEAKCHECK_LOCAL":
        env.update(LEAKCHECK_LOCAL=str(loc))
    r = subprocess.run(["bash", SH] + [a.replace("BODY", str(f)) for a in args], env=env, capture_output=True, text=True)
    log = tmp_path / "gh.log"
    return r.returncode, (log.read_text() if log.exists() else "")


@pytest.mark.parametrize("args", [["comment", "5", "BODY"], ["edit-body", "5", "BODY"], ["pr", "br", "題", "BODY"]])
def test_posts_only_when_the_check_passes(tmp_path, args):
    rc, log = run(tmp_path / "ok", args)
    assert rc == 0 and log.count("\n") == 1
    rc, log = run(tmp_path / "leak", args, leak_exit=1)
    assert rc == 2 and log == ""
    rc, log = run(tmp_path / "notool", args, tools=False)
    assert rc == 2 and log == ""
    rc, log = run(tmp_path / "empty", args, body="")
    assert rc == 2 and log == ""


def test_the_requests(tmp_path):
    assert "issues/5/comments" in run(tmp_path / "c", ["comment", "5", "BODY"])[1]
    assert "-X PATCH repos/t0m0h1r0/basilisk-cupy/issues/5" in run(tmp_path / "e", ["edit-body", "5", "BODY"])[1]
    log = run(tmp_path / "p", ["pr", "br", "題", "BODY"])[1]
    assert "/pulls" in log and "head=br" in log and "base=main" in log


@pytest.mark.parametrize("only", ["LEAKCHECK", "LEAKCHECK_LOCAL"])
def test_one_tool_variable_missing_stops(tmp_path, only):
    rc, log = run(tmp_path, ["comment", "5", "BODY"], tools=False, only=only)
    assert rc == 2 and log == ""


def test_the_pr_title_is_checked(tmp_path):
    """E on #512 (important 1): a leak in the title stops the PR; the same title in a clean run passes."""
    rc, log = run(tmp_path / "t", ["pr", "br", "題 LEAK", "BODY"])
    assert rc == 2 and log == ""
    rc, log = run(tmp_path / "b", ["comment", "5", "BODY"], body="本文 LEAK")
    assert rc == 2 and log == ""
    rc, log = run(tmp_path / "ok", ["pr", "br", "題", "BODY"])
    assert rc == 0 and "title=題" in log
