# E 品質保証：PR #353（対象 51c8bfa）の確認のコード

- `k3b_ratio.py`：独自の 1 次元の非線形の移流拡散で、旧（Heun + ε Euler）と新（SSPRK(3,2) + ε Euler×2）の r・φ₃ を比べる（numpy）。
- `floor_bits.py <qa/pr352 の rerun.py の出力先>`：1e-12 の本と 1e-13 の本の場がビット単位で同じかを数える。
- 出力は `output.txt`。安定の解析は、対象の `design/checks/319_v1_explicit_stability.py` をそのまま流した。
- `floor_probe.py`・`seam.py`（#352 の試作の根で実行）：丸めの床の案と、毎ステップの乱れの比較。周期の継ぎ目の発散。出力は `floor_output.txt`。
- `floor_probe_scale.py`：第 3 版（45a9b62）の床の形（全体に 1 ± η）での同じ比較。出力は `floor_scale_output.txt`。
