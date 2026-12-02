#!/usr/bin/env bash
# PR を main にマージする（F 研究執行が使う。規約は docs/operations.md の 8 節）。
#   tools/ops/merge_pr.sh <PR 番号>
# - base が main でない PR は、マージしない（積み上げた PR は、main に届かない）。
# - 競合は、索引（docs/notes/README.md、README.md、design/README.md）だけを両側を残して解く。
#   それ以外（コード・ノートの本文・設計の本文）の競合は、解かずに中止する（PR の担当に戻す）。
# - 判定が今の先頭のコミットを指すか（指示 30-3）：merge_check.py が、C・E の最新の判定（書き手は持ち主・仲間だけ）
#   が OK で、1 行目に今の head の短いハッシュを持つことを確かめる。違えば拒む。マージは、確かめた head の完全な
#   sha を --match-head-commit に渡して行う（取り直さない。間に push があれば GitHub が拒む）。
# - 索引の競合を解く commit を push した時は、head が変わり、その head は C・E の確認を経ていないので、
#   マージせずに止める（その後の道は F が決める）。
# - needs:* が残っていないか、ライブラリの PR の全ての試験は、この道具では行わない。実行する人が先に確かめる。
set -u
p=${1:?PR 番号}
here=$(cd "$(dirname "$0")" && pwd)
res=$(mktemp); cp "$here/resolve_index_conflicts.py" "$res"   # ブランチを切り替えても使えるように写す
b=$(gh pr view "$p" --json baseRefName --jq .baseRefName)
[ "$b" != main ] && { echo "PR $p base=$b NOT main"; exit 1; }
chk=$(python3 "$here/merge_check.py" "$p") || { echo "PR $p merge refused: $chk"; exit 1; }
sha=$(printf '%s' "$chk" | python3 -c 'import json,sys; print(json.load(sys.stdin)["head"])')
[ ${#sha} -eq 40 ] || { echo "PR $p: checked sha unreadable: $chk"; exit 1; }
echo "$chk"
gh pr merge "$p" --merge --match-head-commit "$sha" 2>&1 | grep -v Projects | tail -1
sleep 5
st=$(gh pr view "$p" --json state --jq .state)
if [ "$st" != MERGED ]; then
  now=$(gh pr view "$p" --json headRefOid --jq .headRefOid)
  [ "$now" != "$sha" ] && { echo "PR $p: head moved after the check ($sha -> $now), refused"; exit 1; }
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
  git checkout -q main
  echo "PR $p: 索引の競合を解く commit $(git rev-parse --short "origin/$br" 2>/dev/null) を push した。この head は C・E の確認を経ていないので、マージしない（F が道を決める）"
  exit 1
fi
echo "PR $p $st"
git pull -q --ff-only
