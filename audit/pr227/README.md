# PR #227（V2-I、ノート129）の監修の確認（61c0ab6、CPU）
- `stab.py`（`stab.log`）：蓋が動く箱と、周期の乱数の場（単相、N = 64、κ ≈ 0〜128）で発散しない。周期の総運動量は 1e-11 以下。
- `order.py`（`order.log`）：E-1 の mix ν = 0.05 を CFL 0.4 で。比 3.8〜4.35。
- `cavity.py`・`cavity_reg.py`：蓋が動く箱の定常解の Δt への依存（N = 32）。蓋の速度 1（`cav_*.npy`、`cavity_table.txt`）と
  16x²(1−x)²（`reg_*.npy`、`cavity_reg_table.txt`）。`table.py cav|reg`。名前は <方式>_<ν>_<CFL>。Δt = CFL h で固定。
