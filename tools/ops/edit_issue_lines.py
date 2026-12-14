#!/usr/bin/env python3
"""Issue の本文の、名指した行だけを替える小さい包み（#422 の F の最新：#145 で F が B の直しを古い写しで上書きした件の対策）。

    python tools/ops/edit_issue_lines.py <番号> --old <前の行のファイル> --new <新しい行のファイル> [--dry-run]

手順（どれか 1 つでも外れたら、何も書かずに止まり、終了の値 1）：
  1. 本文と `updated_at` を取る（書く前の取り直し。手元の古い写しから書かない）。
  2. `--old` のファイルの中身（1 行以上の、行の全文）が、本文の中に**行の単位で 1 か所だけ**ある事を確かめ、そこだけを
     `--new` の中身に替える。0 か所・2 か所以上なら止める（前の行の全文の一致を要る）。
  3. 書く直前に `updated_at` を取り直し、1 と同じ時だけ書く（間に誰かが書いたら止める）。
  4. 書いた後に本文を読み返し、替えた後の本文と同じかを確かめる。
限界：3 の取り直しと書き込みの間の短い間に書かれた物は見分けられない（GitHub の API に条件つきの書き込みが無い）。
`--dry-run` は 1・2 だけを行い、替える前と後の行を出す（書かない）。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

# The research repository by name (#145 7692740596 item 3, the renaming's stage 0 (c)): the old and the new name of
# the same repository, chosen by RESEARCH_REPO (default: the new name from stage 2 on). Any third name stops the tool
# (exit 64): the name never decides which reviews a PR needs. Remove the old name only after stage 2 (see the PR).
RESEARCH_REPOS = ("t0m0h1r0/basilisk-cupy", "t0m0h1r0/ccd-two-phase")


def research_repo(env=None):
    name = (os.environ if env is None else env).get("RESEARCH_REPO", RESEARCH_REPOS[1])   # stage 2: the new name
    if name not in RESEARCH_REPOS:
        sys.stderr.write("研究のリポジトリの名が許す物でない：%r（許す：%s）\n" % (name, ", ".join(RESEARCH_REPOS)))
        raise SystemExit(64)
    return "repos/" + name


REPO = research_repo()


class Stop(Exception):
    pass


def gh(*args, run=subprocess.run):
    p = run(["gh", "api", *args], capture_output=True, text=True)
    if p.returncode != 0:
        raise Stop("GitHub の読み書きに失敗した（%s）" % (p.stderr.strip().splitlines() or ["?"])[-1][:120])
    return p.stdout


def read_issue(n, run=subprocess.run):
    d = json.loads(gh("%s/issues/%s" % (REPO, n), "--jq", "{body: .body, updated_at: .updated_at}", run=run))
    return d.get("body") or "", d.get("updated_at")


def replace_lines(body, old, new):
    """本文の中の old（行の全文、1 行以上）を、行の単位で 1 か所だけ new に替える。"""
    old_l = old.rstrip("\n").split("\n")
    new_l = new.rstrip("\n").split("\n") if new.strip("\n") else []
    if not old.strip("\n"):
        raise Stop("--old が空")
    lines = body.split("\n")
    k = len(old_l)
    hits = [i for i in range(len(lines) - k + 1) if lines[i:i + k] == old_l]
    if len(hits) != 1:
        raise Stop("前の行の全文が、本文の中に行の単位で %d か所ある（1 か所だけの時に替える）" % len(hits))
    i = hits[0]
    return "\n".join(lines[:i] + new_l + lines[i + k:])


def main(argv=None, run=subprocess.run, out=sys.stdout):
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        if len(argv) < 5 or argv[1] != "--old" or argv[3] != "--new" or argv[5:] not in ([], ["--dry-run"]) \
                or not argv[0].isdigit():
            raise Stop("使い方：edit_issue_lines.py <番号> --old <ファイル> --new <ファイル> [--dry-run]")
        n, dry = argv[0], argv[5:] == ["--dry-run"]
        with open(argv[2], encoding="utf-8") as f:
            old = f.read()
        with open(argv[4], encoding="utf-8") as f:
            new = f.read()
        body, t0 = read_issue(n, run)
        if not t0:
            raise Stop("updated_at が読めない")
        after = replace_lines(body, old, new)
        if dry:
            print("== 前：\n%s\n== 後：\n%s\n=== EDIT DRY-RUN（書いていない） ===" % (old.rstrip("\n"), new.rstrip("\n")), file=out)
            return 0
        _, t1 = read_issue(n, run)
        if t1 != t0:
            raise Stop("取ってから書くまでの間に、Issue が更新された（%s → %s）。取り直して流し直す" % (t0, t1))
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".json", delete=False) as f:
            json.dump({"body": after}, f, ensure_ascii=False)
            tmp = f.name
        try:
            gh("-X", "PATCH", "%s/issues/%s" % (REPO, n), "--input", tmp, run=run)
        finally:
            os.remove(tmp)
        got, _ = read_issue(n, run)
        if got != after:
            raise Stop("書いた後の本文が、替えた後の本文と違う（要確認）")
        print("=== EDIT DONE：#%s の名指した行だけを替えた ===" % n, file=out)
        return 0
    except (Stop, OSError, ValueError) as e:
        print("=== EDIT STOP：%s（書いていないか、要確認の時はそう書いた） ===" % e, file=out)
        return 1


if __name__ == "__main__":
    sys.exit(main())
