# V-1 の箱（E-6）の誤差を、打ち切り誤差の源ごとに分ける（#372 の作業 1。監修の独立の分析）

単相・壁のある箱だけの結果。ほかの確認（E）は、まだ受けていない。

## 方法
- **現行**：`cases.r0t_s1` + `CenteredNS._coupled_step` の収束した状態を、直接解法で写した（`split.py` の `Cur`）。
  `(I − τν L) u + τ C Z G p = rhs + τ C Z f`、`D Z [I (u − τ C Z (f − G p)) + τ f − τ G p] = 0`。
  `L` はライブラリの `viscosity()` の応力の形（交差微分を含む）、`Z` は壁の面を 0 にする。
  確かめ：記録 `r0t_v1_b_V1-4b.json`（N = 64、ν = 0.18、Δt = 1/1024）の最大と L2 を約 10 桁で再現する（`split.py REPO validate`）。
- **試作**：`prototypes/mac_v1/mac.py` をそのまま使う。
- 打ち切り誤差の源 `s_k`（厳密解を 1 つの作用素に代入した残差）を、各段の運動量の右辺から差し引いて流す。
  現行の拘束の分（`cons`）は、拘束の右辺を厳密なセルの値の `D Z I` にし、渡す面の速度を厳密な値にする。
- 陽性の確かめ：全ての源を差し引くと、内部の最大の誤差は 6e-7〜3e-6 になる（両方式、N = 64・128、ν = 0.05・0.18）。
- Δt = 1/1024（現行は ν = 0.05・t = 1 で Δt に収束していない。差し引き無しの本は 1/4096 も流した）。

## 実行
    python -I split.py  REPO validate | current N NU 1/DT | proto N NU 1/DT
    python -I split2.py REPO current|proto N NU 1/DT SETS        # SETS 例：viscw,visci,cons,visc+adv+force+wallf+cons
結果は `results.jsonl`（1 行 1 件。`interior_max` は壁から 0.125 以上の最大。`share` は差し引いた分の、全体の誤差への射影）。

## 作業 2（時間誤差の測り方）
    python -I timeerr.py REPO run current|proto N 1/DT OUT.npz
    python -I timeerr_read.py DIR_WITH_NPZ > timeerr.txt
結論は #372 のコメントを参照。値は `timeerr.txt`（内部と全域、N = 32・64、t = 0.5・1）。
