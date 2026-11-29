#!/usr/bin/env bash
# PR を main にマージする（F 研究執行が使う。規約は docs/operations.md の 8 節）。
#   tools/ops/merge_pr.sh <PR 番号>
# - base が main でない PR は、マージしない（積み上げた PR は、main に届かない）。
# - 競合は、索引（docs/notes/README.md、README.md、design/README.md）だけを両側を残して解く。
#   それ以外（コード・ノートの本文・設計の本文）の競合は、解かずに中止する（PR の担当に戻す）。
# - マージの前の確認（判定が今の先頭のコミットを指すか、needs:* が残っていないか、
#   ライブラリの PR の全ての試験）は、この道具では行わない。実行する人が先に確かめる。
set -u
p=${1:?PR 番号}
here=$(cd "$(dirname "$0")" && pwd)
res=$(mktemp); cp "$here/resolve_index_conflicts.py" "$res"   # ブランチを切り替えても使えるように写す
b=$(gh pr view "$p" --json baseRefName --jq .baseRefName)
[ "$b" != main ] && { echo "PR $p base=$b NOT main"; exit 1; }
gh pr merge "$p" --merge 2>&1 | grep -v Projects | tail -1
sleep 5
st=$(gh pr view "$p" --json state --jq .state)
if [ "$st" != MERGED ]; then
  br=$(gh pr view "$p" --json headRefName --jq .headRefName)
  git fetch -q origin
  git checkout -q -B "$br" "origin/$br" || exit 1
  if ! git merge --no-commit origin/main >/dev/null 2>&1; then
    python3 "$res" || { git merge --abort; git checkout -q main; echo "PR $p: conflict NOT resolved, aborted"; exit 1; }
  fi
  if grep -rIl '^<<<<<<< \|^>>>>>>> ' --exclude-dir=.git . | grep -q .; then
    git merge --abort; git checkout -q main; echo "PR $p: markers remain, aborted"; exit 1
  fi
  git add -A
  git commit -qm "main を取り込む（索引の競合の解消、PR #$p）"
  git push -q origin "$br"
  sleep 6
  gh pr merge "$p" --merge 2>&1 | grep -v Projects | tail -1
  sleep 4
  st=$(gh pr view "$p" --json state --jq .state)
  git checkout -q main
fi
echo "PR $p $st"
git pull -q --ff-only
