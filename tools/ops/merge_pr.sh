#!/usr/bin/env bash
# The user's instruction 30 item 3: merge a PR only if C's and E's latest OK name the current head (tools/ops/merge_check.py).
# Usage: tools/ops/merge_pr.sh <pr-number>   -- refuses (exit 1) otherwise; merges with the checked head sha (no race).
set -euo pipefail
n="$1"
here="$(cd "$(dirname "$0")" && pwd)"
out="$(python3 "$here/merge_check.py" "$n")" || { echo "merge refused: $out" >&2; exit 1; }
echo "$out"
head="$(gh api "repos/t0m0h1r0/basilisk-cupy/pulls/$n" --jq .head.sha)"
gh api -X PUT "repos/t0m0h1r0/basilisk-cupy/pulls/$n/merge" -f sha="$head" -f merge_method=merge --jq .message
