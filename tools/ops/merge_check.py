"""The user's instruction 30 item 3 (#180; A implements; C and E's review of #501 applied): the merge condition checked by
the machine. decide(head_sha, comments) -> (ok, reasons). Per reviewer C (【C …) and E (【E …):
  counted   only comments by the repository's people (author_association OWNER, MEMBER or COLLABORATOR); anyone can
            write "【C 監修】…判定：OK" on a public repository.
  verdict   (F 7348017470: the format is fixed) read from the FIRST LINE only: the word right after the first "判定：" (bold
            marks and spaces between are allowed). OK, optionally closing "**", then the end, "（", "(" or "。" -> OK ("、…", "ではない", a backtick: UNREAD);
            要修正・不成立・NG・差し戻し・保留・取り下げ -> NG; anything else ("OK ではない", "PC の期待の語は…", no
            "判定：" on the first line) -> UNREAD, which counts as NOT OK (fail-closed).
            A comment is a verdict comment if its body has the word 判定 or a 7+ hex hash anywhere; others (hand-offs)
            are skipped. So a 判定：要修正 on the second line makes an UNREAD verdict, never lets an older OK stand.
  latest    the latest verdict comment of each reviewer must be OK and must name the head on its first line (the short
            hash, 7+ hex characters, a prefix of the head sha).
The format (docs/operations.md §8): first line `【C 監修】#N … head `abc1234` …：**判定：OK**` (or 判定：要修正), the
head's 7 characters on the same line. Lines not in this format are not counted as OK (the safe side).
deleted   (#422 F 7348101871, the counter-measure of #501's overwrite) every file that EXISTED on the base and loses lines in
            the PR (GitHub's pulls/N/files: status != "added" and deletions > 0) must be listed by path below a heading
            "## 既にある行の削除" in the PR body; otherwise the merge is refused. `python tools/ops/merge_check.py --list N`
            prints that section to paste.
identity  (#422 記録 12 の対策 (3)、ユーザーの指示その 57。C 7449437331 の (b)：行の有無だけでは語の写しを止めない)
            C's latest OK verdict must carry a line `方式の同一性：<同一|等価|比較|基準|該当なし>`. Unless 該当なし, it must
            also carry `要る類：<類>`, `門の名札：<類>`, `門の出力：<path>` (a JSON written by the method gate at the head)
            and `引用：<path>::<名>[, ...]` (the functions C read). The tool checks, at the PR's head: every cited file
            exists and defines the name (`def`/`class`/`<名> =`); the gate output exists and its GATE_KEY equals 門の名札
            (the gate's answer, not C's word); 同一 needs 要る類 == 門の名札; 等価 needs a `証明：` line. Fail-closed: until
            the gate (record 12, step 2, A) writes GATE_KEY, every claim except 該当なし is refused.
Usage: python tools/ops/merge_check.py <pr-number>  -> prints JSON with the FULL head sha it checked; exit 0 iff ok.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys

REPO = "repos/t0m0h1r0/basilisk-cupy"
REVIEWERS = {"C": "【C", "E": "【E"}
PEOPLE = {"OWNER", "MEMBER", "COLLABORATOR"}
JUDGE = re.compile(r"判定[：:][\s*]*(.*)")
HEX = re.compile(r"(?<![0-9a-fA-F])[0-9a-f]{7,40}(?![0-9a-fA-F])")
OK_RE = re.compile(r"^OK(?:\*\*)?\s*(?:$|[（(。])")   # C (#501, harness #137): not 、 * ` or a word after OK
NG_RE = re.compile(r"^(要修正|不成立|NG|差し戻し|保留|取り下げ)")


def counted(c):
    return c.get("author_association") in PEOPLE


def verdict(body):
    """'OK' | 'NG' | 'UNREAD' | None (not a verdict comment)."""
    if "判定" not in body and not HEX.search(body):
        return None
    first = body.lstrip().split("\n", 1)[0]
    m = JUDGE.search(first)
    if not m:
        return "UNREAD"
    w = m.group(1)
    if OK_RE.match(w):
        return "OK"
    if NG_RE.match(w):
        return "NG"
    return "UNREAD"


def names_head(body, head_sha):
    first = body.lstrip().split("\n", 1)[0]
    return any(head_sha.lower().startswith(h) for h in HEX.findall(first.lower()))


def decide(head_sha, comments):
    reasons = []
    short = head_sha[:7]
    for who, prefix in REVIEWERS.items():
        mine = [c for c in comments if c.get("body", "").lstrip().startswith(prefix) and counted(c)
                and verdict(c["body"]) is not None]
        if not mine:
            reasons.append("%s：判定のコメントが無い" % who)
            continue
        last = max(mine, key=lambda c: c["created_at"])
        v = verdict(last["body"])
        if v != "OK":
            reasons.append("%s：最新の判定（%s）が OK でない（%s）" % (who, last["created_at"], "読めない" if v == "UNREAD" else "NG"))
        elif not names_head(last["body"], head_sha):
            first = last["body"].lstrip().split("\n", 1)[0].lower()
            reasons.append("%s：最新の OK（%s）の 1 行目が今の head %s を名指していない（名指し：%s）"
                           % (who, last["created_at"], short, ", ".join(sorted(h[:7] for h in HEX.findall(first))) or "なし"))
    return not reasons, reasons


IDENT = re.compile(r"方式の同一性[：:]\s*(同一|等価|比較|基準|該当なし)")
FIELD = re.compile(r"^\s*[-*]?\s*(要る類|門の名札|門の出力|引用|証明)[：:]\s*(.+?)\s*$", re.M)
LABEL = re.compile(r"^[A-Za-z0-9_+-]{1,32}$")
CITE = re.compile(r"^`?([A-Za-z0-9_./-]+\.py)::([A-Za-z_][A-Za-z0-9_]*)`?$")
GATE_KEY = "space_operator_class"      # the method gate (record 12, step 2) writes the class label under this key


def identity_reasons(body, fetch):
    """Reasons (empty = ok) for C's latest OK verdict. fetch(path) -> text at the PR head, or None if absent."""
    kinds = set(IDENT.findall(body or ""))
    if not kinds:
        return ["C：最新の OK に「方式の同一性：（同一|等価|比較|基準|該当なし）」の行が無い"]
    if len(kinds) > 1:
        return ["C：方式の同一性の行が食い違う（%s）" % "・".join(sorted(kinds))]
    kind = kinds.pop()
    if kind == "該当なし":
        return []
    f, r = {}, []
    for k, v in FIELD.findall(body):
        v = v.strip().strip("`")
        if f.setdefault(k, v) != v:
            r.append("C：「%s：」の行が食い違う" % k)
    for k in ("要る類", "門の名札", "門の出力", "引用"):
        if k not in f:
            r.append("C：方式の同一性が%sなのに「%s：」の行が無い" % (kind, k))
    if r:
        return r
    for k in ("要る類", "門の名札"):
        if not LABEL.match(f[k]):
            r.append("C：%s の形が違う（%s）" % (k, f[k]))
    cites = [c.strip() for c in re.split(r"[,、]", f["引用"]) if c.strip()]
    if not cites:
        r.append("C：引用が空")
    for c in cites:
        cm = CITE.match(c)
        if not cm:
            r.append("C：引用の形が違う（<path>::<名>）：%s" % c)
            continue
        text = fetch(cm.group(1))
        if text is None:
            r.append("C：引用のファイルが head に無い：%s" % cm.group(1))
        elif not re.search(r"^\s*(def|class)\s+%s\b|^%s\s*=" % (re.escape(cm.group(2)), re.escape(cm.group(2))), text, re.M):
            r.append("C：引用の名が、そのファイルに定義されていない：%s" % c)
    gate = fetch(f["門の出力"])
    if gate is None:
        r.append("C：門の出力が head に無い：%s" % f["門の出力"])
    else:
        try:
            label = json.loads(gate).get(GATE_KEY)
        except (ValueError, AttributeError):
            label = None
        if label is None:
            r.append("C：門の出力に名札（%s）が無い（門の道具の答えが無い）" % GATE_KEY)
        elif label != f["門の名札"]:
            r.append("C：門の名札（%s）が、門の出力の答え（%s）と違う" % (f["門の名札"], label))
    if kind == "同一" and f["要る類"] != f["門の名札"]:
        r.append("C：方式の同一性が同一なのに、要る類（%s）と門の名札（%s）が違う" % (f["要る類"], f["門の名札"]))
    if kind == "等価" and "証明" not in f:
        r.append("C：方式の同一性が等価なのに「証明：」の行が無い")
    return r


def latest_c_ok(comments):
    mine = [c for c in comments if c.get("body", "").lstrip().startswith(REVIEWERS["C"]) and counted(c)
            and verdict(c["body"]) is not None]
    if not mine:
        return None
    last = max(mine, key=lambda c: c["created_at"])
    return last if verdict(last["body"]) == "OK" else None


DEL_HEAD = "## 既にある行の削除"


def removed_existing(files):
    return [(f["filename"], f["deletions"]) for f in files if f.get("status") != "added" and f.get("deletions", 0) > 0]


def deletions_listed(files, body):
    """Reasons (empty = ok): files of the base that lose lines and are not listed under DEL_HEAD in the PR body."""
    body = body or ""
    i = body.find(DEL_HEAD)
    sec = body[i + len(DEL_HEAD):].split("\n## ", 1)[0] if i >= 0 else ""
    miss = [p for p, _ in removed_existing(files) if p not in sec]
    return ["PR の本文の「%s」に無い、既にあるファイルの行の削除：%s" % (DEL_HEAD[3:], ", ".join(miss))] if miss else []


def section(files):
    rows = removed_existing(files)
    return DEL_HEAD + "\n" + ("\n".join("- `%s` −%d 行" % r for r in rows) if rows else "- なし")


def _files(n):
    return json.loads(subprocess.check_output(["gh", "api", "--paginate", "%s/pulls/%s/files" % (REPO, n)]))


def _fetch_at(head):
    def fetch(path):
        if path.startswith("/") or ".." in path.split("/"):
            return None
        p = subprocess.run(["gh", "api", "%s/contents/%s?ref=%s" % (REPO, path, head), "--jq", ".content"],
                           capture_output=True, text=True)
        if p.returncode != 0:
            return None
        import base64
        try:
            return base64.b64decode(p.stdout).decode("utf-8")
        except (ValueError, UnicodeDecodeError):
            return None
    return fetch


def main(argv):
    if argv[0] == "--list":
        print(section(_files(argv[1])))
        return 0
    n = argv[0]
    pr = json.loads(subprocess.check_output(["gh", "api", "%s/pulls/%s" % (REPO, n), "--jq", "{sha: .head.sha, body: .body}"]))
    head = pr["sha"]
    comments = json.loads(subprocess.check_output(["gh", "api", "--paginate", "%s/issues/%s/comments" % (REPO, n)]))
    ok, reasons = decide(head, comments)
    c_ok = latest_c_ok(comments)
    if c_ok is not None:                      # C's OK exists: its identity line is checked against the head
        reasons += identity_reasons(c_ok["body"], _fetch_at(head))
    reasons += deletions_listed(_files(n), pr["body"])
    ok = not reasons
    print(json.dumps({"pr": n, "head": head, "ok": ok, "reasons": reasons}, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
