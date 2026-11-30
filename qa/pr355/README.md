# E 品質保証：PR #355（対象 8adbdc2）の確認のコード

対象の作業ツリーの根で実行する（numpy・scipy）。

- `records.py <dir>`：記録の前後の比較（`<dir>` に main の記録を `rec_old.json`・`read_old.json` として置く）と、床の大きさ。
- `myjudge2.py`：10.6・11.2・11.6・11.11 節の読みと承認の条件を独自に実装し、道具の結果と比べる。
- `rerun.py <out>`（`MAC_V1_FIELDS=<out>/fields`、`MAC_V1_COMMIT=f1c16c0`）：N = 64 の本の流し直し。
- `compare.py <out> <qa/pr352 の rerun の出力先>`：場の差・床の独自の計算と、686b394 の場とのビット比較。
- `inject3.py`：読みの道具への欠陥の注入（合成の場）。
