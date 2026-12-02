"""F その 36: tools/ops/post_checked.sh posts only when the leak check exits 0 (fake leakcheck and fake gh)."""

import os
import subprocess

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SH = os.path.join(ROOT, "tools", "ops", "post_checked.sh")


def run(tmp_path, args, leak_exit=0, tools=True, body="本文"):
    b = tmp_path / "bin"
    b.mkdir(parents=True, exist_ok=True)
    (b / "gh").write_text('#!/usr/bin/env bash\necho "$*" >> "%s"\necho 123\n' % (tmp_path / "gh.log"))
    (b / "gh").chmod(0o755)
    lc = tmp_path / "leakcheck.py"
    lc.write_text("import sys\nsys.exit(%d)\n" % leak_exit)
    loc = tmp_path / "local.toml"
    loc.write_text("")
    f = tmp_path / "body.md"
    f.write_text(body)
    env = dict(os.environ, PATH="%s:%s" % (b, os.environ["PATH"]))
    env.pop("LEAKCHECK", None)
    env.pop("LEAKCHECK_LOCAL", None)
    if tools:
        env.update(LEAKCHECK=str(lc), LEAKCHECK_LOCAL=str(loc))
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
