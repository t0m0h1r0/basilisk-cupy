# E 品質保証：PR #364（V-2 の試作と対照）の確認のコード

対象の作業ツリーの根で実行する（numpy・scipy・basilisk_cupy）。

- `rerun.py <out>`：対照の 47 本（Q3b の 0.5・64 を除く）を流し直す（3f21df3 の記録と突き合わせ：差 0）。
- `inject.py`（3f21df3）・`inject2.py`（16d41e0）：読みへの欠陥の注入。
