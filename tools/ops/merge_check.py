"""The user's instruction 30 item 3 (#180 F 7347809305; A implements): the merge condition checked by the machine.
decide(head_sha, comments) -> (ok, reasons): for each of C (【C …) and E (【E …), the LATEST comment carrying a verdict word
must be an OK, and it must name the PR's current head by its short hash (the first 7 hex characters, as `abc1234` or
the full sha); otherwise the merge is refused. A push after the review request needs the OK again (a stale head).
Verdict words: OK -- "判定：OK" or "**OK**" or "：OK" or "OK（"; not OK -- "要修正", "不成立", "NG", "差し戻し".
Usage: python tools/ops/merge_check.py <pr-number>   (reads the PR's head and issue comments with `gh api`)
"""

from __future__ import annotations

import json
import re
import subprocess
import sys

REVIEWERS = {"C": "【C", "E": "【E"}
OK_PAT = re.compile(r"判定：\s*\**\s*OK|\*\*OK\*\*|：\s*\**OK\b|\bOK（")
NG_PAT = re.compile(r"要修正|不成立|\bNG\b|差し戻し")


def verdict(body):
    head = body[:600]                                    # the verdict is stated at the top of a review comment
    ng, ok = NG_PAT.search(head), OK_PAT.search(head)
    if ng and (not ok or ng.start() < ok.start()):
        return "NG"
    if ok:
        return "OK"
    return None


def decide(head_sha, comments):
    reasons = []
    short = head_sha[:7].lower()
    for who, prefix in REVIEWERS.items():
        mine = [c for c in comments if c.get("body", "").lstrip().startswith(prefix) and verdict(c["body"]) is not None]
        if not mine:
            reasons.append("%s：判定のコメントが無い" % who)
            continue
        last = max(mine, key=lambda c: c["created_at"])
        v = verdict(last["body"])
        hexes = {h.lower() for h in re.findall(r"\b[0-9a-f]{7,40}\b", last["body"])}
        if v != "OK":
            reasons.append("%s：最新の判定が OK でない（%s）" % (who, last["created_at"]))
        elif not any(head_sha.lower().startswith(h) for h in hexes if len(h) >= 7) and short not in hexes:
            reasons.append("%s：最新の OK（%s）が今の head %s を名指していない（名指し：%s）"
                           % (who, last["created_at"], short, ", ".join(sorted(h[:7] for h in hexes)) or "なし"))
    return not reasons, reasons


def main(argv):
    n = argv[0]
    head = json.loads(subprocess.check_output(["gh", "api", "repos/t0m0h1r0/basilisk-cupy/pulls/%s" % n, "--jq", "{sha: .head.sha}"]))["sha"]
    comments = json.loads(subprocess.check_output(["gh", "api", "--paginate", "repos/t0m0h1r0/basilisk-cupy/issues/%s/comments" % n]))
    ok, reasons = decide(head, comments)
    print(json.dumps({"pr": n, "head": head[:7], "ok": ok, "reasons": reasons}, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
