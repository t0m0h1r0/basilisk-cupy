# E 品質保証：PR #352（対象 1e2dafe）の確認のコード

いずれも対象の PR の作業ツリーの根で実行する（numpy・scipy）。

- `myjudge.py docs/figures/mac_v1_controls_read.json`：記録の d・床・φ₃ から、10.6・11.2 節の読みを独自に判定し直し、PR の読みと比べる。
- `rerun.py <out>`（`MAC_V1_FIELDS=<out>/fields`）：N = 64 の全ての本と、発散した本を、PR の計算部分で流し直す。
- `compare.py <out>`：流し直した場から d・床・φ₃ を独自に計算して、記録と比べる。
- `inject.py`：読みの道具への欠陥の注入（合成の場。ソルバーは動かさない）。
- `inject2.py`：修正後（59acac9）の道具に、実際の組の構成（ν 2 つ）で欠陥を注入する。
