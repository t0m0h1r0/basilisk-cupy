# E 品質保証：PR #358（対象 068e036、V-1 の本番）の確認のコード

対象の作業ツリーの根で実行する（numpy・scipy）。

- `judge.py <本番の記録> <読み>`：止める行と V-1 の結論を独自に判定する（予定の一覧も 10.3a 節から独自に作る）。
- `rerun.py <out>`（`MAC_V1_FIELDS=<out>/fields`、`MAC_V1_COMMIT=fae7afd`）：222 本と、床に使う対照の N = 128 の 80 本を流す。N = 64 の対照の場は qa/pr355 の rerun の出力を置く。
- `readmine.py <out>`：流し直した場に `v1.read()` を当て、公開の記録・読みと突き合わせる（F の行は現行の場が無いので比べない。末尾の F の照合は `fcheck.py`）。
- `output.txt`：実行の出力。
