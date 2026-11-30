# E 品質保証：PR #361（対象 00dbd51、V-2 の設計）の確認のコード

`q1.py`：design/198 の 8.8 節の (vii) の読みを E が実装し、12.6 節の Q1 の合成の時系列に当てる（numpy。ソルバーは動かさない）。
- `probe.py <319_v2_reading.py>`：参照の読みへの境界の注入（3aa0ec8）。出力は `output_3aa0ec8.txt`。
- `probe2.py`：第 4 版（c51d5bd）への追加の注入（記録の抜け）。出力は `output_c51d5bd.txt`。
