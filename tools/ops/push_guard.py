"""#422 (A's 6.1a, 2026-12-03; F's measure): push a branch only after checking the pull requests on it, so that work
is not pushed onto a branch whose pull request is merged or still under review by mistake.

    python3 tools/ops/push_guard.py BRANCH [--pr N]        # checks, then: git push -u origin BRANCH

Rules (from the pull requests whose head is OWNER:BRANCH, all states, by the REST API):
  (1) a MERGED pull request on the branch -> stop (never push onto a merged branch: start a new branch from main).
  (2) an OPEN pull request on the branch that is under review (a needs:c or needs:e label) -> stop unless --pr names
      that pull request (the push is meant for it, e.g. a fix for its review).
  (3) --pr N given but N is not an open pull request on this branch -> stop (the branch is not the one meant).
  otherwise (no pull request, or an open one not under review) -> push.
A failure to read the pull requests stops (exit 2): the check is not skipped. Exit 0 after the push, 1 when stopped
by a rule, 2 when the check could not be made or the call is wrong. The pull requests are listed with
``gh api repos/OWNER/REPO/pulls?head=OWNER:BRANCH&state=all&per_page=100`` (REST, one page: a branch has few).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

REPO = os.environ.get("PUSH_GUARD_REPO", "t0m0h1r0/basilisk-cupy")
REVIEW = ("needs:c", "needs:e")


def decide(prs, branch, pr=None):
    """(ok, reason) from the pull requests on the branch (dicts with number, state, merged_at, labels)."""
    merged = [p["number"] for p in prs if p.get("merged_at")]
    if merged:
        return False, "(1) %s は PR #%s でマージ済み：main から新しい枝を切る" % (branch, ",".join(map(str, merged)))
    open_ = [p for p in prs if p.get("state") == "open"]
    if pr is not None and pr not in [p["number"] for p in open_]:
        return False, "(3) --pr %d は、枝 %s の開いた PR ではない" % (pr, branch)
    for p in open_:
        labels = {x.get("name") for x in p.get("labels") or []}
        if labels & set(REVIEW) and p["number"] != pr:
            return False, "(2) %s は審査中の PR #%d の枝（%s）：その PR への push なら --pr %d を付ける" % (
                branch, p["number"], ",".join(sorted(labels & set(REVIEW))), p["number"])
    return True, "push してよい"


def list_prs(branch, gh="gh"):
    owner = REPO.split("/")[0]
    out = subprocess.run([gh, "api", "repos/%s/pulls?head=%s:%s&state=all&per_page=100" % (REPO, owner, branch)],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if out.returncode != 0:
        raise RuntimeError("PR の一覧を読めない：%s" % out.stderr.strip()[:200])
    data = json.loads(out.stdout)
    if not isinstance(data, list):
        raise RuntimeError("PR の一覧の形が違う")
    return data


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    pr = None
    if "--pr" in argv:
        i = argv.index("--pr")
        try:
            pr = int(argv[i + 1])
        except (IndexError, ValueError):
            print("使い方：push_guard.py BRANCH [--pr N]", file=sys.stderr)
            return 2
        del argv[i:i + 2]
    if len(argv) != 1 or argv[0].startswith("-"):
        print("使い方：push_guard.py BRANCH [--pr N]", file=sys.stderr)
        return 2
    branch = argv[0]
    try:
        prs = list_prs(branch, os.environ.get("PUSH_GUARD_GH", "gh"))
    except (RuntimeError, ValueError, OSError) as exc:
        print("止めた（確かめられない）：%s" % exc, file=sys.stderr)
        return 2
    ok, why = decide(prs, branch, pr)
    print(json.dumps({"branch": branch, "pr": pr, "prs": [[p["number"], p.get("state"), bool(p.get("merged_at"))]
                                                          for p in prs], "ok": ok, "reason": why}, ensure_ascii=False))
    if not ok:
        return 1
    return subprocess.run([os.environ.get("PUSH_GUARD_GIT", "git"), "push", "-u", "origin", branch]).returncode


if __name__ == "__main__":
    sys.exit(main())
