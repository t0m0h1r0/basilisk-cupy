# E 品質保証：PR #356（対象 0c3ca03）の確認のコード

対象の作業ツリーの根で実行する（numpy・scipy）。

- `mom.py`：定数の場を Helmholtz の求解に通した時の平均のずれ、A1・A2 の読みへの欠陥の注入。本番の本は流さない。
- `output.txt`：`mom.py` の出力と、対照の記録（周期の K1a）の総運動量の変化、E1（`python -m prototypes.mac_v1.v1 e1`）。
