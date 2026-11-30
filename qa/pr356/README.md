# E 品質保証：PR #356（対象 0c3ca03）の確認のコード

対象の作業ツリーの根で実行する（numpy・scipy）。

- `mom.py`：定数の場を Helmholtz の求解に通した時の平均のずれ、A1・A2 の読みへの欠陥の注入。本番の本は流さない。
- `output.txt`：`mom.py` の出力と、対照の記録（周期の K1a）の総運動量の変化、E1（`python -m prototypes.mac_v1.v1 e1`）。
- `e2e.py`：予定の 222 本の合成の記録と場で `v1.read()` を通しで流し、欠け・発散・超過を注入する（271c878）。
- `four_c.py`：(4c) の「元の読み」に K1a の許容誤差の床が入る経路（f0e5073）。`a2small.py`：予定の一覧に無い周期の本で A2-ii の記録と、A2-i の実測。出力は `output_f0e5073.txt`。
- `e2e_k1a.py`：対照の K1a の本も合成して `v1.read()` を通しで流す（fae7afd）。
