"""F その 36: tools/ops/post_checked.sh posts only when the leak check exits 0 (fake leakcheck and fake gh)."""

import os
import subprocess

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SH = os.path.join(ROOT, "tools", "ops", "post_checked.sh")


def run(tmp_path, args, leak_exit=0, tools=True, body="本文", only=None, post_repo=None):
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
    cfg = tmp_path / "ghcfg"                                # the real gh fails here: no config, an invalid token
    cfg.mkdir(exist_ok=True)
    env = dict(os.environ, PATH="%s:%s" % (os.path.abspath(str(b)), os.environ["PATH"]), GH_CONFIG_DIR=str(cfg),
               GH_TOKEN="invalid-token-for-tests")
    env.pop("GITHUB_TOKEN", None)
    env.pop("POST_REPO", None)
    if post_repo is not None:
        env["POST_REPO"] = post_repo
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
    assert "-X PATCH repos/t0m0h1r0/ccd-two-phase/issues/5" in run(tmp_path / "e", ["edit-body", "5", "BODY"])[1]   # stage 2: the new name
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


def test_the_fake_gh_is_the_one_called(tmp_path):
    """A canary: the request reaches the fake gh (its log), never the real one."""
    rc, log = run(tmp_path, ["comment", "5", "BODY"])
    assert rc == 0 and log.startswith("api repos/t0m0h1r0/ccd-two-phase/issues/5/comments")


@pytest.mark.parametrize("args,want", [
    (["comment", "128", "BODY"], "api repos/t0m0h1r0/ai-research-harness/issues/128/comments"),
    (["edit-body", "128", "BODY"], "api -X PATCH repos/t0m0h1r0/ai-research-harness/issues/128"),
    (["pr", "br", "題", "BODY"], "api repos/t0m0h1r0/ai-research-harness/pulls")])
def test_post_repo_selects_the_harness(tmp_path, args, want):
    """E on #512 7451991614 (minor 1): POST_REPO sends the post to the harness repository."""
    rc, log = run(tmp_path, args, post_repo="t0m0h1r0/ai-research-harness")
    assert rc == 0 and log.startswith(want), log
    rc, log = run(tmp_path / "leak", args, post_repo="t0m0h1r0/ai-research-harness", body="本文 LEAK")
    assert rc == 2 and log == ""


@pytest.mark.parametrize("bad", ["someone/basilisk-cupy", "t0m0h1r0/other", "t0m0h1r0/basilisk-cupy/../x",
                                 "t0m0h1r0/basilisk-cupy ", "", "someone/ccd-two-phase", "t0m0h1r0/ccd-two-phase/../x",
                                 "t0m0h1r0/ccd-two-phase "])
def test_other_repos_are_refused(tmp_path, bad):
    rc, log = run(tmp_path, ["comment", "5", "BODY"], post_repo=bad)
    assert (rc, log) == ((0, log) if bad == "" else (64, "")), (bad, rc, log)


def test_the_pr_branch_name_is_checked(tmp_path):
    """E on #512 7352187143 (minor 1): the head branch is published too."""
    rc, log = run(tmp_path, ["pr", "br-LEAK", "題", "BODY"])
    assert rc == 2 and log == ""


def test_the_new_name_of_the_research_repository(tmp_path):
    """#145 7692740596 item 3: the research repository's new name t0m0h1r0/ccd-two-phase is allowed (the old one stays
    the default until stage 2); the request goes to the named repository."""
    rc, log = run(tmp_path / "n", ["edit-body", "5", "BODY"], post_repo="t0m0h1r0/ccd-two-phase")
    assert rc == 0 and "-X PATCH repos/t0m0h1r0/ccd-two-phase/issues/5" in log
    rc, log = run(tmp_path / "c", ["comment", "5", "BODY"], post_repo="t0m0h1r0/ccd-two-phase")
    assert rc == 0 and log.startswith("api repos/t0m0h1r0/ccd-two-phase/issues/5/comments")


def test_the_new_name_still_runs_the_leak_check(tmp_path):
    """C #635 (minor): with the new name the leak check still stops the post (nothing reaches gh)."""
    rc, log = run(tmp_path, ["comment", "5", "BODY"], body="本文 LEAK", post_repo="t0m0h1r0/ccd-two-phase")
    assert rc == 2 and log == ""
