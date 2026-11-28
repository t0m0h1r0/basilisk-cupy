# #198：design/198（ff7b249）の切り分け P1〜P5（監修）

`cd <repo>; PYTHONPATH=. python audit/d198/exp.py OUT.jsonl base P1 P2 P4 P5`（r0-assets の cases が要る。CPU、約 5 分）。
`python audit/d198/summ.py OUT.jsonl`、`python audit/d198/rates.py OUT.jsonl`。

- `out_ramp.jsonl`：centered.h の始動の時間刻み（1/11 から立ち上がる。CFL 0.5 以下）。
- `out_fixed.jsonl`：始動から固定（`fixed=True`）。dtN = 0.29 は始動の衝撃で CFL 2.6 になるので、0.1・0.02 の倍率だけに使う。
- `out_extra.jsonl`：追加の対照（密度比 10、界面 0.3 セル、P1・P2 を t = 8 まで）、通常の始動。
- 模型の値は `design/checks/198_linear_mode.py`（ff7b249）の `worst()` を呼んで得た。
