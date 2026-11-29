# #233 の原因（design/214 の 9 節、131b80d）の切り分け（監修。診断で、方式の提案ではない）
`cav.py`：audit/pr227 の滑らかな蓋の箱で、d1・V2-I の粘性の段の出し入れを、半ステップの g_P ではなく保存した g に替える
（`d1inc`・`v2iinc`）。`inc_<名前>_<ν>_<CFL>.npy`。`table.py` は audit/20261128-pr227 の `reg_*.npy` と並べる（`table.txt`）。
