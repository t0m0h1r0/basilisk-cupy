#!/usr/bin/env bash
# 検査を通してから GitHub に投稿する包み（F の指示その 36、全ての担当が使える）。
# 漏えいの検査（leakcheck）の終了コードが 0 でなければ、何も投稿せずに止まる（exit 2）。検査の道具が無い時も止まる。
#   tools/ops/post_checked.sh comment   <Issue・PR の番号> <本文のファイル>   # コメントを足す
#   tools/ops/post_checked.sh edit-body <Issue・PR の番号> <本文のファイル>   # 本文を置き換える（PR も可）
#   tools/ops/post_checked.sh pr        <head の枝> <題> <本文のファイル>     # PR を作る（base は main）
# 検査の道具は環境変数で渡す（公開のリポジトリに場所を書かない）：
#   LEAKCHECK       leakcheck.py の場所（必須）     LEAKCHECK_LOCAL  ローカルの禁止の値の設定（必須）
# 投稿先のリポジトリ（E on #512 7451991614）：POST_REPO（既定 t0m0h1r0/ccd-two-phase：名称の変更の段 2 から）。許すのは下の 3 つだけ
# （研究のリポジトリの旧い名と新しい名〔#145 7692740596 の 3：名称の変更の段 0 (c)〕、基盤のリポジトリ）。
set -u
case "${POST_REPO:-t0m0h1r0/ccd-two-phase}" in
  t0m0h1r0/basilisk-cupy|t0m0h1r0/ccd-two-phase|t0m0h1r0/ai-research-harness) repo="repos/${POST_REPO:-t0m0h1r0/ccd-two-phase}" ;;
  *) echo "post_checked: 投稿先のリポジトリが許す物でない：${POST_REPO}" >&2; exit 64 ;;
esac
mode=${1:?comment | edit-body | pr}
case "$mode" in
  comment|edit-body) n=${2:?番号}; f=${3:?本文のファイル} ;;
  pr) head=${2:?head の枝}; title=${3:?題}; f=${4:?本文のファイル} ;;
  *) echo "post_checked: 不明な形 $mode" >&2; exit 64 ;;
esac
[ -s "$f" ] || { echo "post_checked: 本文のファイルが無いか空：$f" >&2; exit 2; }
if [ -z "${LEAKCHECK:-}" ] || [ -z "${LEAKCHECK_LOCAL:-}" ] || [ ! -f "$LEAKCHECK" ] || [ ! -f "$LEAKCHECK_LOCAL" ]; then
  echo "post_checked: 検査の道具（LEAKCHECK・LEAKCHECK_LOCAL）が無い。投稿しない" >&2; exit 2
fi
chk="$f"
if [ "$mode" = pr ]; then                     # E on #512: the title and the branch name are published too
  chk=$(mktemp); trap 'rm -f "$chk"' EXIT
  { printf '%s\n%s\n\n' "$title" "$head"; cat "$f"; } > "$chk"
fi
if ! python3 -I "$LEAKCHECK" --local "$LEAKCHECK_LOCAL" text "$chk" >/dev/null; then
  echo "post_checked: 漏えいの検査が通らない。投稿しない（$f）" >&2; exit 2
fi
case "$mode" in
  comment)   gh api "$repo/issues/$n/comments" -F body=@"$f" --jq .id ;;
  edit-body) gh api -X PATCH "$repo/issues/$n" -F body=@"$f" --jq .number ;;
  pr)        gh api "$repo/pulls" -f title="$title" -f head="$head" -f base=main -F body=@"$f" --jq .number ;;
esac
