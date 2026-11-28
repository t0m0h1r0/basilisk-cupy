# #220（design/198 の 7.5 節、819ce01）の M1・M2（監修）

`cd <repo>; PYTHONPATH=.:audit/d220 python audit/d220/m.py OUT.jsonl`（M1 の 3 本と M2。r0-assets の cases は main にある）。
`python audit/d220/summ.py out.jsonl`。`ctl.py`：M2 の追加の対照（V = 0、帯を 0.3 セルずらす）、結果は `ctl.log`。
`exp.py` は audit/20261128-d198 のもの。m.py の J にある shift = 0.3 の本は時間がかかるので、ctl.py（途中経過つき）に置き換えた。
圧力・粘性の許容誤差 1e-10。粘性の多重格子は M2 の対照で毎ステップ上限の 100 回（他の本は反復の回数を記録していない）。
