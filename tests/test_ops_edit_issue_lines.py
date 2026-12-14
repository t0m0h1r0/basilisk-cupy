"""tools/ops/edit_issue_lines.py（Issue の本文の名指した行だけを替える包み）の試験。gh は偽の run で受ける。"""
import importlib.util
import io
import json
import os
import shutil
import subprocess
import tempfile

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
spec = importlib.util.spec_from_file_location("edit_issue_lines", os.path.join(ROOT, "tools", "ops", "edit_issue_lines.py"))
EI = importlib.util.module_from_spec(spec)
spec.loader.exec_module(EI)

BODY = "# 表\n| 行 | 状態 |\n| G1 | 未 |\n| G2 | 済 |\n"


class FakeGH:
    def __init__(self, body=BODY, updates=("2026-12-06T00:00:00Z",), fail_patch=False, lose_write=False):
        self.body, self.updates, self.calls = body, list(updates), []
        self.fail_patch, self.lose_write = fail_patch, lose_write

    def __call__(self, argv, capture_output=True, text=True):
        self.calls.append(argv)
        a = argv[2:]
        if a[0] == "-X":
            if self.fail_patch:
                return subprocess.CompletedProcess(argv, 1, "", "gh: Server Error (HTTP 502)")
            with open(a[a.index("--input") + 1], encoding="utf-8") as f:
                new = json.load(f)["body"]
            if not self.lose_write:
                self.body = new
            return subprocess.CompletedProcess(argv, 0, "{}", "")
        t = self.updates.pop(0) if len(self.updates) > 1 else self.updates[0]
        return subprocess.CompletedProcess(argv, 0, json.dumps({"body": self.body, "updated_at": t}), "")


_DIRS = []                                         # files() の一時の場所。module の終わりに消す


def teardown_module():
    for d in _DIRS:
        shutil.rmtree(d, ignore_errors=True)


def files(old, new):
    d = tempfile.mkdtemp()
    _DIRS.append(d)
    po, pn = os.path.join(d, "old"), os.path.join(d, "new")
    with open(po, "w", encoding="utf-8") as f:
        f.write(old)
    with open(pn, "w", encoding="utf-8") as f:
        f.write(new)
    return po, pn


def run(argv, fake):
    out = io.StringIO()
    code = EI.main(argv, run=fake, out=out)
    return code, out.getvalue()


def patches(fake):
    return [c for c in fake.calls if "-X" in c]


def test_replaces_only_the_named_line():
    fake = FakeGH()
    po, pn = files("| G1 | 未 |\n", "| G1 | 済（B） |\n")
    code, out = run(["145", "--old", po, "--new", pn], fake)
    assert code == 0 and "EDIT DONE" in out
    assert fake.body == "# 表\n| 行 | 状態 |\n| G1 | 済（B） |\n| G2 | 済 |\n"
    assert len(patches(fake)) == 1
    # E 7452168385 軽微：書く 1 回は PATCH で、その Issue の本文の端点（偽の gh は動詞を問わないので呼び出しの記録で見る）
    argv = patches(fake)[0]
    assert argv[:5] == ["gh", "api", "-X", "PATCH", "repos/t0m0h1r0/basilisk-cupy/issues/145"] and "--input" in argv


def test_multi_line_block_and_deletion():
    fake = FakeGH()
    po, pn = files("| G1 | 未 |\n| G2 | 済 |\n", "")
    code, _ = run(["145", "--old", po, "--new", pn], fake)
    assert code == 0 and fake.body == "# 表\n| 行 | 状態 |\n"


def test_stops_when_old_line_is_absent_or_repeated_or_partial():
    for old in ("| G3 | 未 |\n", "| G1 |\n", "G1 | 未"):
        fake = FakeGH()
        po, pn = files(old, "x\n")
        code, out = run(["145", "--old", po, "--new", pn], fake)
        assert code == 1 and "0 か所" in out and patches(fake) == [], old
    fake = FakeGH(body=BODY + "| G1 | 未 |\n")
    po, pn = files("| G1 | 未 |\n", "x\n")
    code, out = run(["145", "--old", po, "--new", pn], fake)
    assert code == 1 and "2 か所" in out and patches(fake) == []


def test_stops_when_issue_changed_before_writing():
    """F の件の型：取った後に別の担当が書いた（updated_at が変わった）なら書かない。"""
    fake = FakeGH(updates=("2026-12-06T00:00:00Z", "2026-12-06T00:05:00Z"))
    po, pn = files("| G1 | 未 |\n", "| G1 | 済 |\n")
    code, out = run(["145", "--old", po, "--new", pn], fake)
    assert code == 1 and "更新された" in out and patches(fake) == []


def test_stops_when_updated_at_is_missing():
    """E 7452168385 軽微：updated_at が読めないと取り直しの比較が None 同士で通ってしまう。書かずに止まる。"""
    for t in (None, ""):
        fake = FakeGH(updates=(t,))
        po, pn = files("| G1 | 未 |\n", "| G1 | 済 |\n")
        code, out = run(["145", "--old", po, "--new", pn], fake)
        assert code == 1 and "updated_at" in out and patches(fake) == [] and fake.body == BODY, t


def test_dry_run_does_not_write():
    fake = FakeGH()
    po, pn = files("| G1 | 未 |\n", "| G1 | 済 |\n")
    code, out = run(["145", "--old", po, "--new", pn, "--dry-run"], fake)
    assert code == 0 and "DRY-RUN" in out and patches(fake) == [] and fake.body == BODY


def test_write_failure_and_lost_write_are_reported():
    po, pn = files("| G1 | 未 |\n", "| G1 | 済 |\n")
    code, out = run(["145", "--old", po, "--new", pn], FakeGH(fail_patch=True))
    assert code == 1 and "失敗" in out
    code, out = run(["145", "--old", po, "--new", pn], FakeGH(lose_write=True))
    assert code == 1 and "要確認" in out


def test_bad_usage():
    po, pn = files("a\n", "b\n")
    for argv in (["x", "--old", po, "--new", pn], ["145", "--new", pn, "--old", po], ["145", "--old", po],
                 ["145", "--old", po, "--new", pn, "--force"]):
        code, out = run(argv, FakeGH())
        assert code == 1 and "使い方" in out, argv
    po2, pn2 = files("\n", "b\n")
    code, out = run(["145", "--old", po2, "--new", pn2], FakeGH())
    assert code == 1 and "--old が空" in out
