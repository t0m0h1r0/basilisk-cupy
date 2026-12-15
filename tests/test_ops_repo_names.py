"""The research repository's two names (#145 7692740596 item 3; the renaming's stage 0 (c); B's condition 2 of その 132:
with either name the required reviews cannot be avoided). merge_check.py, edit_issue_lines.py and post_checked.sh take
the old name t0m0h1r0/basilisk-cupy and the new name t0m0h1r0/ccd-two-phase (the same repository), refuse any third
name before touching gh, and decide a PR the same way under both names."""

import importlib.util
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
OPS = os.path.join(ROOT, "tools", "ops")
OLD, NEW = "t0m0h1r0/basilisk-cupy", "t0m0h1r0/ccd-two-phase"
THIRD = ["t0m0h1r0/other", "someone/ccd-two-phase", "t0m0h1r0/ccd-two-phase ", "t0m0h1r0/ccd-two-phase/../x",
         "T0M0H1R0/ccd-two-phase", ""]


def _load(name):
    spec = importlib.util.spec_from_file_location(name + "_names", os.path.join(OPS, name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_the_same_two_names_in_every_tool():
    mc, ei = _load("merge_check"), _load("edit_issue_lines")
    assert mc.RESEARCH_REPOS == ei.RESEARCH_REPOS == (OLD, NEW)
    sh = open(os.path.join(OPS, "post_checked.sh")).read()
    allow = [l for l in sh.splitlines() if ") repo=" in l][0]
    assert OLD in allow and NEW in allow and "ai-research-harness" in allow and allow.count("|") == 2


@pytest.mark.parametrize("tool", ["merge_check", "edit_issue_lines"])
def test_default_old_new_accepted_third_refused(tool):
    m = _load(tool)
    assert m.research_repo({}) == "repos/" + NEW                       # from stage 2 on the new name is the default
    assert m.research_repo({"RESEARCH_REPO": NEW}) == "repos/" + NEW
    assert m.research_repo({"RESEARCH_REPO": OLD}) == "repos/" + OLD
    for bad in THIRD:
        with pytest.raises(SystemExit) as e:
            m.research_repo({"RESEARCH_REPO": bad})
        assert e.value.code == 64, bad


FAKE_GH = r'''#!/usr/bin/env python3
import json, os, sys
d = os.path.dirname(os.path.abspath(__file__))
open(os.path.join(d, "gh.log"), "a").write(" ".join(sys.argv[1:]) + "\n")
path = next((a for a in sys.argv[1:] if a.startswith("repos/")), "")
ok = ("repos/t0m0h1r0/basilisk-cupy/", "repos/t0m0h1r0/ccd-two-phase/")
if not path.startswith(ok):
    sys.exit(1)
rest = path.split("/", 3)[3]
if rest == "pulls/7":
    print(json.dumps({"sha": "2a0d7a160836f9eaa3c7f46a5f9896702473087a", "body": "本文"}))
elif rest.startswith("issues/7/comments"):
    print(open(os.path.join(d, "comments.json")).read())
elif rest.startswith("pulls/7/files"):
    print("[]")
else:
    sys.exit(1)
'''


def _merge_check(tmp, name, comments):
    b = tmp / name.replace("/", "_")
    b.mkdir()
    (b / "gh").write_text(FAKE_GH)
    (b / "gh").chmod(0o755)
    (b / "comments.json").write_text(json.dumps(comments), encoding="utf-8")
    env = dict(os.environ, PATH="%s:%s" % (b, os.environ["PATH"]))
    if name is not None:
        env["RESEARCH_REPO"] = name
    r = subprocess.run([sys.executable, os.path.join(OPS, "merge_check.py"), "7"], env=env, capture_output=True, text=True)
    log = (b / "gh.log").read_text() if (b / "gh.log").exists() else ""
    return r, log


def _com(body, t):
    return {"user": {"login": "x"}, "author_association": "OWNER", "created_at": t, "body": body}


E_OK = "【E 品質保証】#7 head `2a0d7a1`：**判定：OK**"


@pytest.mark.parametrize("comments", [[], [_com(E_OK, "2026-12-14T10:00:00Z")]], ids=["no verdict", "E only"])
def test_reviews_cannot_be_avoided_with_either_name(tmp_path, comments):
    """Without C's OK (and without any verdict) merge_check refuses under the old and the new name alike, with the
    same reasons; the fake gh saw only requests to the named repository."""
    outs = {}
    for name in (OLD, NEW):
        r, log = _merge_check(tmp_path, name, comments)
        assert r.returncode == 1, r.stdout + r.stderr
        out = json.loads(r.stdout)
        assert out["ok"] is False and any(x.startswith("C：") for x in out["reasons"])
        assert log and all(("repos/%s/" % name) in line for line in log.splitlines())
        outs[name] = out["reasons"]
    assert outs[OLD] == outs[NEW]


@pytest.mark.parametrize("bad", THIRD[:3])
def test_third_name_stops_before_gh(tmp_path, bad):
    r, log = _merge_check(tmp_path, bad, [])
    assert r.returncode == 64 and log == ""
    b = tmp_path / "ei"
    b.mkdir(exist_ok=True)
    (b / "gh").write_text(FAKE_GH)
    (b / "gh").chmod(0o755)
    env = dict(os.environ, PATH="%s:%s" % (b, os.environ["PATH"]), RESEARCH_REPO=bad)
    old, new = b / "old.txt", b / "new.txt"
    old.write_text("x\n")
    new.write_text("y\n")
    r = subprocess.run([sys.executable, os.path.join(OPS, "edit_issue_lines.py"), "7", "--old", str(old), "--new",
                        str(new), "--dry-run"], env=env, capture_output=True, text=True)
    assert r.returncode == 64 and not (b / "gh.log").exists()


C_OK = "【C 監修】#7（head `2a0d7a1`）：**判定：OK**\n方式の同一性：該当なし（道具の試験）"


def _both(tmp_path, comments, tag):
    outs = {}
    (tmp_path / tag).mkdir()
    for name in (OLD, NEW):
        r, log = _merge_check(tmp_path / tag, name, comments)
        outs[name] = (r.returncode, json.loads(r.stdout))
        assert log and all(("repos/%s/" % name) in line for line in log.splitlines())
    return outs


def test_positive_control_passes_with_either_name(tmp_path):
    """C #635 1 / E 7693017639: C's and E's OKs naming the head pass under the old and the new name alike."""
    o = _both(tmp_path, [_com(C_OK, "2026-12-14T10:00:00Z"), _com(E_OK, "2026-12-14T10:01:00Z")], "pos")
    for name in (OLD, NEW):
        assert o[name][0] == 0 and o[name][1]["ok"] is True and o[name][1]["reasons"] == []


def test_non_collaborator_ok_is_not_counted_with_either_name(tmp_path):
    """An OK by a writer who is not the owner or a collaborator does not count, under both names."""
    c = dict(_com(C_OK, "2026-12-14T10:00:00Z"), author_association="NONE")
    e = dict(_com(E_OK, "2026-12-14T10:01:00Z"), author_association="NONE")
    o = _both(tmp_path, [c, e], "assoc")                          # C #635 1 (ii): both OKs by a non-collaborator
    assert o[OLD][1]["ok"] is False and o[OLD][1]["reasons"] == o[NEW][1]["reasons"]
    r = o[NEW][1]["reasons"]
    assert any(x.startswith("C：") for x in r) and any(x.startswith("E：") for x in r) and o[NEW][0] == 1


def test_ok_naming_another_head_is_refused_with_either_name(tmp_path):
    """C's OK naming another head (1234567) does not count, under both names."""
    other = C_OK.replace("2a0d7a1", "1234567")
    o = _both(tmp_path, [_com(other, "2026-12-14T10:00:00Z"), _com(E_OK, "2026-12-14T10:01:00Z")], "head")
    assert o[OLD][1]["ok"] is False and o[OLD][1]["reasons"] == o[NEW][1]["reasons"]
    assert any("名指していない" in x for x in o[NEW][1]["reasons"]) and o[NEW][0] == 1


def test_the_gate_template_posts_to_the_new_name():
    """E #637 (minor): design/checks/_template.py posts the gate's comment with gh -R to the research repository's new
    name (stage 2), never to a third name."""
    src = open(os.path.join(ROOT, "design", "checks", "_template.py"), encoding="utf-8").read()
    targets = [l for l in src.splitlines() if '"-R"' in l]
    assert targets and all('"-R", "%s"' % NEW in l for l in targets), targets
