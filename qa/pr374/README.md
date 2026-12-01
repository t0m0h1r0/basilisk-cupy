# E 品質保証：PR #374（T1 の帯ごとの比べ）の確認のコード

`check.py <qa/pr358 の rerun の fields>`：対象の作業ツリーの根で実行。試作の側を独立に計算し、現行の側は公開の読みの F の値と照らす。
check_t1prime.py <fields-dir> / inject_t1prime.py <empty-tmp-dir>: T1' point-value check and fault injection at 5231985 (run from the PR tree).
