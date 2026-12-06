"""The user's instruction 30 item 3 (merge condition), with C's and E's review of #501 applied. The fixtures are REAL
gh api output (#498, #499, #478: user, author_association, time, body kept). Every check has a mutant that must fail
the battery (instruction 30 item 2)."""

import copy
import importlib.util
import json
import os
import shutil
import subprocess

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OPS = os.path.join(ROOT, "tools", "ops")
spec = importlib.util.spec_from_file_location("merge_check", os.path.join(OPS, "merge_check.py"))
MC = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MC)


def fx(n):
    return json.load(open(os.path.join(ROOT, "tests", "fixtures", "pr%d_comments.json" % n), encoding="utf-8"))


def com(body, t, assoc="OWNER"):
    return {"user": {"login": "x"}, "author_association": assoc, "created_at": t, "body": body}


H = "2a0d7a160836f9eaa3c7f46a5f9896702473087a"
C_OK = "【C 監修】#498（head `2a0d7a1`）の確認：**判定：OK**。\n方式の同一性：該当なし（作用素を作る・選ぶ PR ではない）"
E_OK = "【E 品質保証】#498（head `2a0d7a1`）：**判定：OK**（軽微 1）"


def battery(decide):
    """Returns the list of failed expectations (empty = the checker behaves)."""
    f = []
    F498, F499, F478 = fx(498), fx(499), fx(478)
    ok, r = decide(F498["head_sha"], F498["comments"])                 # real: C's OK names the older head 645bf25
    if ok or not any(x.startswith("C：") and "645bf25" in x for x in r):
        f.append("real #498 stale C OK")
    ok, r = decide(F499["head_sha"], F499["comments"])                 # real: "**C は OK**" and E's "**OK**" lack 判定：
    if ok or not all(any(x.startswith(w + "：") and "読めない" in x for x in r) for w in "CE"):
        f.append("real #499 unreadable C verdict")
    ok, r = decide(F478["head_sha"], F478["comments"])                 # real: C 不成立 in the title then **判定：OK**;
    if ok or any(x.startswith("C：") for x in r) or not any(x.startswith("E：") and "読めない" in x for x in r):
        f.append("real #478: C read OK, E's **OK** without 判定 unread")    # E's old **OK** lacks 判定：(F's format)
    base = [com(C_OK, "2026-12-02T14:00:00Z"), com(E_OK, "2026-12-02T14:01:00Z")]
    if not decide(H, base)[0]:
        f.append("both name the head")
    if decide("0123456789abcdef0123456789abcdef01234567", base)[0]:
        f.append("push after the OK")
    if decide(H, base + [com("【E 品質保証】#498 head `2a0d7a1`：**要修正**（重要 1）", "2026-12-02T14:02:00Z")])[0]:
        f.append("later NG")
    if decide(H, base[:1])[0]:
        f.append("missing reviewer")
    stranger = [com(C_OK, "2026-12-02T14:00:00Z", "NONE"), com(E_OK, "2026-12-02T14:01:00Z", "NONE")]
    if decide(H, stranger)[0]:
        f.append("stranger's OKs")                                      # E important 2
    later = com("【C 監修】#498 head `2a0d7a1`：判定：取り下げ。流す前に直す", "2026-12-02T14:02:00Z")
    if decide(H, base + [later])[0]:
        f.append("later unclear verdict keeps the old OK")              # E important 3 (fail-closed)
    hand = com("【C 監修】引き継ぎ：owner:a に戻します", "2026-12-02T14:03:00Z")
    if not decide(H, base + [hand])[0]:
        f.append("a hand-off note is not a verdict")
    body2 = com("【C 監修】#498 head `2a0d7a1`：**判定：OK**\n本文に別の hash `645bf25` と 要修正 の語", "2026-12-02T14:04:00Z")
    if not decide(H, base + [body2])[0]:
        f.append("only the first line is read")
    body3 = com("【C 監修】#498 の確認：**判定：OK**\n対象は head `2a0d7a1`", "2026-12-02T14:05:00Z")
    if decide(H, base + [body3])[0]:
        f.append("the head named only below the first line")
    second = com("【E 品質保証】#498 head `2a0d7a1` の確認\n判定：要修正（重要 1）", "2026-12-02T14:06:00Z")
    if decide(H, base + [second])[0]:
        f.append("a 判定：要修正 on the second line")                      # F: E checks this case
    notok = com("【C 監修】#498 head `2a0d7a1`：判定：OK ではない（流す前に直す）", "2026-12-02T14:07:00Z")
    if decide(H, base + [notok])[0]:
        f.append("判定：OK ではない")
    short = com("【C 監修】#498 head `2a0d7a`：**判定：OK**", "2026-12-02T14:08:00Z")
    if decide(H, base + [short])[0]:
        f.append("a 6-character hash does not name the head")          # E 7348… : the minimum length 7
    mid = com("【C 監修】#498 head `%s`：**判定：OK**" % H[10:17], "2026-12-02T14:09:00Z")
    if decide(H, base + [mid])[0]:
        f.append("7 characters from the middle of the head do not name it")   # E: prefix match, not substring
    for t, body in (("2026-12-02T14:10:00Z", "【C 監修】#498 head `2a0d7a1`：**判定：OK**、ただし要修正 1 件"),
                    ("2026-12-02T14:11:00Z", "【C 監修】#498 head `2a0d7a1`：判定：**OK**ではありません"),
                    ("2026-12-02T14:12:00Z", "【C 監修】#498 head `2a0d7a1`：判定：OK ではない"),
                    ("2026-12-02T14:12:30Z", "【C 監修】#498 head `2a0d7a1`：判定：OK`ではない`")):
        if decide(H, base + [com(body, t)])[0]:
            f.append("OK followed by a word: " + body[-12:])                 # C (#501 / harness #137)
    for t, body in (("2026-12-02T14:13:00Z", "【C 監修】#498 head `2a0d7a1`：**判定：OK**（軽微 1）"),
                    ("2026-12-02T14:14:00Z", "【C 監修】#498 head `2a0d7a1`：判定：**OK**。"),
                    ("2026-12-02T14:15:00Z", "【C 監修】#498 head `2a0d7a1`：判定：OK")):
        if not decide(H, base[1:] + [com(body, t)])[0]:
            f.append("OK in the format: " + body[-12:])
    return f


def test_battery():
    assert battery(MC.decide) == []


def _mutant(name):
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
    if name == "no author check":
        M.counted = lambda c: True
    elif name == "skip unreadable verdicts":
        v = M.verdict
        M.verdict = lambda b: None if v(b) == "UNREAD" else v(b)
    elif name == "head named anywhere in the body":
        M.names_head = lambda b, h: h[:7] in b
    elif name == "OK followed by 、":
        M.OK_RE = __import__("re").compile(r"^OK(?:\*\*)?\s*(?:$|[（(。、])")
    elif name == "OK followed by a backtick":
        M.OK_RE = __import__("re").compile(r"^OK(?:\*\*)?\s*(?:$|[（(。`])")
    elif name == "OK followed by *":
        M.OK_RE = __import__("re").compile(r"^OK(?:$|[（(。*])")
    elif name == "hash minimum 4":
        M.HEX = __import__("re").compile(r"(?<![0-9a-fA-F])[0-9a-f]{4,40}(?![0-9a-fA-F])")
    elif name == "OK followed by anything":
        M.OK_RE = __import__("re").compile(r"^OK")
    elif name == "verdict comments only with 判定 on the first line":
        v = M.verdict
        M.verdict = lambda b: v(b) if "判定" in b.lstrip().split("\n", 1)[0] else None
    elif name == "first word in the first 600 characters":
        import re
        M.verdict = lambda b: ("NG" if re.search(r"要修正|不成立", b[:600]) else "OK" if "OK" in b[:600] else None)
    elif name == "head not checked":
        M.names_head = lambda b, h: True
    return M.decide


@pytest.mark.parametrize("name", ["no author check", "skip unreadable verdicts", "head named anywhere in the body",
                                  "first word in the first 600 characters", "head not checked",
                                  "OK followed by anything", "OK followed by 、", "OK followed by *", "OK followed by a backtick", "hash minimum 4", "verdict comments only with 判定 on the first line"])
def test_mutants_fail(name):
    assert battery(_mutant(name)) != []


FAKE_GH = r"""#!/usr/bin/env bash
# fake gh: the head is A at the first pulls read and B afterwards (a push between the check and the merge)
d="$(dirname "$0")"
case "$*" in
  "pr view 498 --json baseRefName --jq .baseRefName") echo main ;;
  *"pulls/498 --jq "*) n=$(cat "$d/n" 2>/dev/null || echo 0); echo $((n+1)) > "$d/n"
     if [ "$n" = 0 ]; then h=2a0d7a160836f9eaa3c7f46a5f9896702473087a; else h=1111111111111111111111111111111111111111; fi
     case "$*" in *"{sha"*) echo "{\"sha\": \"$h\", \"body\": \"本文\"}" ;; *) echo $h ;; esac ;;
  *"pulls/498/files"*) echo '[{"filename": "a.py", "status": "added", "additions": 3, "deletions": 0}]' ;;
  *"issues/498/comments"*) cat "$d/comments.json" ;;
  "pr merge 498"*) echo "$*" >> "$d/merge.log"; echo merged ;;
  "pr view 498 --json state --jq .state") echo MERGED ;;
  *) echo "unexpected gh $*" >&2; exit 9 ;;
esac
"""


def _run_merge_pr(tmp_path, script_text):
    tmp_path.mkdir()
    ops = tmp_path / "ops"
    ops.mkdir()
    for f in ("merge_check.py", "resolve_index_conflicts.py"):
        shutil.copy(os.path.join(OPS, f), ops / f)
    (ops / "merge_pr.sh").write_text(script_text)
    b = tmp_path / "bin"
    b.mkdir()
    (b / "gh").write_text(FAKE_GH)
    (b / "gh").chmod(0o755)
    (b / "comments.json").write_text(json.dumps([com(C_OK, "2026-12-02T14:00:00Z"), com(E_OK, "2026-12-02T14:01:00Z")]),
                                     encoding="utf-8")
    env = dict(os.environ, PATH="%s:%s" % (b, os.environ["PATH"]))
    subprocess.run(["bash", str(ops / "merge_pr.sh"), "498"], cwd=tmp_path, env=env, capture_output=True, text=True)
    log = b / "merge.log"
    return log.read_text() if log.exists() else ""


def test_merge_uses_the_checked_sha(tmp_path):
    text = open(os.path.join(OPS, "merge_pr.sh")).read()
    assert "--match-head-commit 2a0d7a160836f9eaa3c7f46a5f9896702473087a" in _run_merge_pr(tmp_path / "real", text)
    mutant = text.replace("""sha=$(printf '%s' "$chk" | python3 -c 'import json,sys; print(json.load(sys.stdin)["head"])')""",
                          """sha=$(gh api "repos/t0m0h1r0/basilisk-cupy/pulls/$p" --jq .head.sha)""")
    assert mutant != text
    assert "2a0d7a1" not in _run_merge_pr(tmp_path / "mut", mutant)     # the re-fetching mutant merges B: caught


FILES = json.load(open(os.path.join(ROOT, "tests", "fixtures", "pr501_files.json")))   # real pulls/501/files at 571c5ee


def del_battery(listed):
    f = []
    full = MC.section(FILES)
    if listed(FILES, "本文\n\n" + full + "\n\n🤖")!= []:
        f.append("the generated section passes")
    if listed(FILES, "本文に merge_pr.sh と docs/operations.md の名だけ") == []:
        f.append("names outside the section do not count")                    # the case of #501's first body
    if listed(FILES, full.replace("- `tools/ops/merge_pr.sh` −7 行", "")) == []:
        f.append("a missing existing file is refused")
    if listed([x for x in FILES if x["status"] == "added"], "") != []:
        f.append("added files only need no section")
    if listed(FILES, "本文で `tools/ops/merge_pr.sh` と `docs/operations.md` を全体のパスで書いた\n\n## 既にある行の削除\n- なし") == []:
        f.append("full paths outside the section do not count")               # E: the section, not the body
    edit0 = [{"filename": "x/kept.py", "status": "modified", "additions": 4, "deletions": 0}]
    if listed(edit0, "") != []:
        f.append("an existing file losing no line needs no listing")
    if listed(FILES, full + "\n## 次の節\n") != []:
        f.append("a later section does not hide the list")
    return f


def test_deletions_battery():
    assert "`tools/ops/merge_pr.sh` −7 行" in MC.section(FILES)
    assert del_battery(MC.deletions_listed) == []


@pytest.mark.parametrize("name", ["anywhere in the body", "added files counted as existing", "no check"])
def test_deletions_mutants_fail(name):
    M = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(M)
    if name == "anywhere in the body":
        def m(files, body):
            miss = [p for p, _ in M.removed_existing(files) if p.split("/")[-1] not in (body or "")]
            return ["x"] if miss else []
    elif name == "added files counted as existing":
        M.removed_existing = lambda files: [(x["filename"], 1) for x in files]
        m = M.deletions_listed
    else:
        def m(files, body):
            return []
    assert del_battery(m) != []


def test_main_refuses_unlisted_deletions(tmp_path):
    """E: the integration -- with both OKs on the head, a body without the section makes merge_check.py exit 1."""
    b = tmp_path / "bin"
    b.mkdir()
    (b / "comments.json").write_text(json.dumps([com(C_OK, "2026-12-02T14:00:00Z"), com(E_OK, "2026-12-02T14:01:00Z")]),
                                     encoding="utf-8")
    (b / "files.json").write_text(json.dumps(FILES))
    (b / "gh").write_text("""#!/usr/bin/env bash
d="$(dirname "$0")"
case "$*" in
  *"pulls/498 --jq "*) echo '{"sha": "%s", "body": '"$(cat "$d/body")"'}' ;;
  *"issues/498/comments"*) cat "$d/comments.json" ;;
  *"pulls/498/files"*) cat "$d/files.json" ;;
  *) exit 9 ;;
esac
""" % H)
    (b / "gh").chmod(0o755)
    env = dict(os.environ, PATH="%s:%s" % (b, os.environ["PATH"]))
    run = lambda: subprocess.run(["python3", os.path.join(OPS, "merge_check.py"), "498"], env=env,      # noqa: E731
                                 capture_output=True, text=True)
    (b / "body").write_text(json.dumps("本文だけ"))
    r = run()
    assert r.returncode == 1 and "既にある行の削除" in r.stdout
    (b / "body").write_text(json.dumps("本文\n\n" + MC.section(FILES)))
    r = run()
    assert r.returncode == 0, r.stdout + r.stderr


# ---- 方式の同一性（#422 記録 12 の対策 (3)、ユーザーの指示その 57） ----
ID_TREE = {"basilisk_cupy/ccd.py": "import x\n\ndef ccd_d1(f):\n    return f\n",
         "docs/figures/gate.json": json.dumps({"space_operator_class": "CCD"}),
         "docs/figures/gate_cd.json": json.dumps({"space_operator_class": "CD"}),
         "docs/figures/nogate.json": json.dumps({"other": 1})}
FETCH = ID_TREE.get
IDENT_OK = ("【C 監修】#9（head `2a0d7a1`）：**判定：OK**\n方式の同一性：同一\n要る類：CCD\n門の名札：CCD\n"
            "門の出力：docs/figures/gate.json\n引用：basilisk_cupy/ccd.py::ccd_d1")


def test_identity_line_required_and_not_applicable_passes():
    assert any("方式の同一性" in x for x in MC.identity_reasons("【C 監修】#9：**判定：OK**", FETCH))
    assert MC.identity_reasons("【C 監修】#9：**判定：OK**\n方式の同一性：該当なし", FETCH) == []


def test_identity_same_with_gate_and_existing_citation_passes():
    assert MC.identity_reasons(IDENT_OK, FETCH) == []


def test_identity_refusals():
    cases = [
        (IDENT_OK.replace("ccd.py::ccd_d1", "ccd.py::ccd_d2"), "定義されていない"),           # 引用の名が無い
        (IDENT_OK.replace("basilisk_cupy/ccd.py", "basilisk_cupy/nope.py"), "head に無い"),    # 引用のファイルが無い
        (IDENT_OK.replace("gate.json", "gate_cd.json"), "門の出力の答え（CD）と違う"),        # C の語 ≠ 門の答え
        (IDENT_OK.replace("gate.json", "nogate.json"), "名札（space_operator_class）が無い"),  # 門の答えが無い
        (IDENT_OK.replace("gate.json", "missing.json"), "門の出力が head に無い"),
        (IDENT_OK.replace("門の名札：CCD", "門の名札：CD").replace("gate.json", "gate_cd.json"), "要る類（CCD）と門の名札（CD）が違う"),
        (IDENT_OK.replace("方式の同一性：同一", "方式の同一性：等価"), "証明"),
        (IDENT_OK.replace("引用：basilisk_cupy/ccd.py::ccd_d1\n", "").rstrip("\n").replace("\n引用：basilisk_cupy/ccd.py::ccd_d1", ""), "「引用：」の行が無い"),
        (IDENT_OK.replace("::ccd_d1", ""), "引用の形が違う"),
        (IDENT_OK.replace("門の名札：CCD", "門の名札：CCD; rm"), "門の名札 の形が違う"),
    ]
    for body, frag in cases:
        r = MC.identity_reasons(body, FETCH)
        assert any(frag in x for x in r), (frag, r)


def test_identity_comparison_with_gate_cd_passes_and_equivalent_with_proof_passes():
    cmp_ = IDENT_OK.replace("方式の同一性：同一", "方式の同一性：比較").replace("門の名札：CCD", "門の名札：CD").replace("gate.json", "gate_cd.json")
    assert MC.identity_reasons(cmp_, FETCH) == []                                  # 比較の方式（CD）として正しく言う
    eq = IDENT_OK.replace("方式の同一性：同一", "方式の同一性：等価") + "\n証明：docs/notes/999_x.md の 3 節"
    assert MC.identity_reasons(eq, FETCH) == []


def test_latest_c_ok_only_when_latest_is_ok():
    a = com("【C 監修】#9（head `2a0d7a1`）：**判定：OK**\n方式の同一性：該当なし", "2026-12-06T01:00:00Z")
    b = com("【C 監修】#9（head `2a0d7a1`）：**判定：要修正**", "2026-12-06T02:00:00Z")
    assert MC.latest_c_ok([a])["body"] == a["body"]
    assert MC.latest_c_ok([a, b]) is None


def test_main_identity_reads_files_at_the_checked_head(tmp_path):
    """統合：main() が、C の最新の OK の同一性の行を、確かめた head の木（gh api contents?ref=<head>）で照らす。"""
    import base64
    b = tmp_path / "bin"
    b.mkdir()
    (b / "files.json").write_text(json.dumps([]))
    (b / "body").write_text(json.dumps("本文\n\n" + MC.section([])))
    tree = tmp_path / "tree"
    for p, s in ID_TREE.items():
        (tree / p).parent.mkdir(parents=True, exist_ok=True)
        (tree / p).write_text(base64.b64encode(s.encode()).decode())
    (b / "gh").write_text("""#!/usr/bin/env bash
d="$(dirname "$0")"
case "$*" in
  *"pulls/498 --jq "*) echo '{"sha": "%s", "body": '"$(cat "$d/body")"'}' ;;
  *"issues/498/comments"*) cat "$d/comments.json" ;;
  *"pulls/498/files"*) cat "$d/files.json" ;;
  *"/contents/"*"?ref=%s --jq .content")
     p="${2#*/contents/}"; p="${p%%%%\\?ref=*}"; [ -f "%s/$p" ] && cat "%s/$p" || exit 1 ;;
  *) exit 9 ;;
esac
""" % (H, H, tree, tree))
    (b / "gh").chmod(0o755)
    env = dict(os.environ, PATH="%s:%s" % (b, os.environ["PATH"]))

    def run(c_body):
        (b / "comments.json").write_text(json.dumps([com(c_body, "2026-12-02T14:00:00Z"),
                                                     com(E_OK, "2026-12-02T14:01:00Z")]), encoding="utf-8")
        return subprocess.run(["python3", os.path.join(OPS, "merge_check.py"), "498"], env=env,
                              capture_output=True, text=True)
    ok = IDENT_OK.replace("#9（head `2a0d7a1`）", "#498（head `2a0d7a1`）")
    r = run(ok)
    assert r.returncode == 0, r.stdout + r.stderr                                   # 実在の引用・門の名札 CCD
    r = run(ok.replace("gate.json", "gate_cd.json"))
    assert r.returncode == 1 and "門の名札" in r.stdout                             # 門の出力が CD
    r = run(ok.replace("::ccd_d1", "::ccd_d2"))
    assert r.returncode == 1 and "引用" in r.stdout                                 # head に無い関数
    r = run(ok.replace("basilisk_cupy/ccd.py", "basilisk_cupy/nofile.py"))
    assert r.returncode == 1 and "引用" in r.stdout                                 # head に無いファイル
    r = run(C_OK.split("\n")[0])
    assert r.returncode == 1 and "方式の同一性" in r.stdout                         # 行が無い


def test_identity_conflicting_lines_refused():
    assert any("食い違う" in x for x in MC.identity_reasons(IDENT_OK + "\n方式の同一性：該当なし", FETCH))
    assert any("食い違う" in x for x in MC.identity_reasons(IDENT_OK + "\n門の名札：CD", FETCH))
    assert MC.identity_reasons(IDENT_OK + "\n門の名札：CCD", FETCH) == []          # 同じ値の重ねは通す
