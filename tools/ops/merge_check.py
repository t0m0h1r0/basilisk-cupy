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


# harness #144 の場所の規則（F：研究の側にも同じ規則。ai-research-harness の tools/ops/verdict.py の PATH_RULES を写した）。
# 上から順に、最初に当たった行を使う。"C"・"E"＝その担当、"C,E"＝両方、"C|E"＝どちらか 1 人の OK で足りる（ただし、もう一方が
# 判定を書いていれば、その最新も OK であること）。当たらない場所は両方。ラベル needs:・本文の「要る監修：」は、担当を足すだけ。
# 1 行目は F（#520）の足し：外部の調べのノートは C 1 人。"*" を含む行は fnmatch、他は場所の頭の一致。
PATH_RULES = (
    ("docs/notes/*_external_survey*.md", "C"),
    ("basilisk_cupy/", "C"),
    ("design/", "C"), ("docs/checks/", "C"), ("tools/derive_", "C"),
    (".github/", "E"), ("tools/ops/", "E"), ("tests/", "E"),
    ("docs/notes/", "C,E"), ("docs/figures/", "C,E"),
    ("docs/operations.md", "C|E"), ("docs/development.md", "C|E"), ("README.md", "C|E"),
)
BODY_NEED = re.compile(r"^\s*要る監修\s*[：:]\s*(.+)$", re.M)


def _hit(path, pat):
    import fnmatch
    if "*" in pat:
        return fnmatch.fnmatchcase(path, pat)
    return path == pat or path.startswith(pat)


def rule_for(path):
    for pat, need in PATH_RULES:
        if _hit(path, pat):
            return need
    return "C,E"


def required(files=None, extra=()):
    """The slots of the reviews needed ("C", "E", "C|E"). files unknown -> both. extra (labels, body) only adds."""
    slots = set()
    for f in (files or [""]):
        need = rule_for(f) if files else "C,E"
        slots |= set(need.split(",")) if "|" not in need else {need}
    slots |= {x for x in extra if x in REVIEWERS}
    if "C" in slots and "E" in slots:
        slots.discard("C|E")
    return [x for x in ("C", "E", "C|E") if x in slots]


def changed_paths(entries):
    """The changed files; a rename counts its old place too (harness #144, E's important 1)."""
    out = []
    for e in entries:
        out.append(e["filename"])
        if e.get("previous_filename"):
            out.append(e["previous_filename"])
    return out


def extra_from(labels, body):
    out = [l.split(":", 1)[1].upper() for l in labels if l.startswith("needs:")]
    for m in BODY_NEED.finditer(body or ""):
        out += [x for x in ("C", "E") if x in m.group(1)]
    return tuple(x for x in out if x in REVIEWERS)


def one(head_sha, comments, who):
    """(good, reason): who's latest verdict comment is an OK naming the head."""
    prefix = REVIEWERS[who]
    mine = [c for c in comments if c.get("body", "").lstrip().startswith(prefix) and counted(c)
            and verdict(c["body"]) is not None]
    if not mine:
        return False, "%s：判定のコメントが無い" % who
    last = max(mine, key=lambda c: c["created_at"])
    v = verdict(last["body"])
    if v != "OK":
        return False, "%s：最新の判定（%s）が OK でない（%s）" % (who, last["created_at"], "読めない" if v == "UNREAD" else "NG")
    if not names_head(last["body"], head_sha):
        first = last["body"].lstrip().split("\n", 1)[0].lower()
        return False, ("%s：最新の OK（%s）の 1 行目が今の head %s を名指していない（名指し：%s）"
                       % (who, last["created_at"], head_sha[:7], ", ".join(sorted(h[:7] for h in HEX.findall(first))) or "なし"))
    return True, ""


def decide(head_sha, comments, files=None, extra=()):
    reasons = []
    for slot in required(files, extra):
        if slot == "C|E":
            res = {w: one(head_sha, comments, w) for w in ("C", "E")}
            spoke = {w: r for w, r in res.items() if not r[1].endswith("判定のコメントが無い")}
            if not (any(g for g, _ in res.values()) and all(g for g, _ in spoke.values())):
                reasons.append("C か E（どちらか 1 人）：通さない（" + "／".join(r for _, r in res.values() if r) + "）")
            continue
        good, why = one(head_sha, comments, slot)
        if not good:
            reasons.append(why)
    return not reasons, reasons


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


def _get_all(path):
    """Every page (per_page=100&page=N: --paginate can stop after the first page)."""
    out, page = [], 1
    while True:
        sep = "&" if "?" in path else "?"
        got = json.loads(subprocess.check_output(["gh", "api", "%s%sper_page=100&page=%d" % (path, sep, page)]))
        out += got
        if len(got) < 100:
            return out
        page += 1
        if page > 100:                                   # a page that never shrinks: refuse rather than loop
            raise RuntimeError("more than 100 pages: %s" % path)


def _files(n):
    return _get_all("%s/pulls/%s/files" % (REPO, n))


def main(argv):
    if argv[0] == "--list":
        print(section(_files(argv[1])))
        return 0
    n = argv[0]
    pr = json.loads(subprocess.check_output(["gh", "api", "%s/pulls/%s" % (REPO, n), "--jq",
                                             "{sha: .head.sha, body: .body, labels: [.labels[].name]}"]))
    head = pr["sha"]
    comments = _get_all("%s/issues/%s/comments" % (REPO, n))
    entries = _files(n)
    files = changed_paths(entries)
    extra = extra_from(pr["labels"], pr["body"])
    ok, reasons = decide(head, comments, files, extra)
    reasons += deletions_listed(entries, pr["body"])
    ok = not reasons
    print(json.dumps({"pr": n, "head": head, "ok": ok, "required": required(files, extra), "reasons": reasons},
                     ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
