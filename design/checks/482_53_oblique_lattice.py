"""#482 順 53：T2 の配置（斜めの 2 層のずり流れ + 並進。`cases/r0_shear.py` の `Shear(n=(1, 2), U=(1.0, 0.37))`、粘度は一様）を、1 次元の格子に帰着した模型。
門つき（`_template.entry`）。**D の小さい模型で、試作ではない。**

帰着【証】
  解も、密度も、z = x + 2y だけの関数。N × N の周期の MAC の格子は、(i, j) → (i + 2, j − 1) の並進で不変なので、どの量も m = i + 2j（mod N）だけの関数になる。
  セル (i, j) は z ∈ [m h, (m + 3) h]、u の面（セルの左）は z ∈ [m h, (m + 2) h]、v の面（セルの下）は z ∈ [m h, (m + 1) h]。
  発散（セル m）= [u_{m+1} − u_m + v_{m+2} − v_m]/h、勾配 G = −Dᵀ、5 点のラプラシアンは m ± 1・m ± 2。**圧力・動く質量・斜めの切れ方を、そのまま持つ。**
  セルの質量は、z の向きに「幅 h の箱 ⊗ 幅 2h の箱」で平均した密度（厳密）：界面は**セルの角から入る**ので、質量は時間の 2 次で立ち上がる（格子にそろった界面では 1 次）。

試作と同じ段の構造であること（最初の 1 行。`prototypes/mac_v3/s1v3.py` の `step`、`p1b.py` の `transport_step`、`mac_v2/tp.py` の `StageSolver.solve`）
  粘性と圧力は**連成の段**（(M/θ + K)U + Gp = (M/θ)r、DU = 0。予測 1 回・土台 1 回・補正 2 回）、輸送は**分けて 1 回**（予測と補正の間）。この模型も同じ（下の `step_p1c`）。
  違う所：(1) 運ぶ流束は、一様な並進 U だけ（ずりの成分が自分を運ぶ分を落とした線形化）。(2) 体積率・質量の流束は、平らな界面の厳密な値（試作は PLIC）。
        (3) 向きごとの掃引は、毎ステップ x → y の順。(4) 面の質量 = 両隣のセルの平均、運ぶ値は帯の面で提供側・内部の面で K-A（`ka.py` の式と集合の決め方）。

輸送の選び方
  KA1：試作の形（1 ステップ。帯は提供側の値、内部は K-A）、 D1：全ての面で提供側の値、
  KAf：同じ式を、**刻みに依らない固定の小さいステップ** δ = T/(148·2^6) の積にした物（集合も小さいステップごとに取る）。輸送の流れが刻みに依らないので、
       逐次の差には、輸送の 1 ステップの時間の誤差が入らない（形・係数の時刻・分け方の誤差だけが残る）。
       （最初の形〔1 ステップを 16 に分ける〕は、Δt の 1 次の項が 1/16 だけ残り、道具の行 T3 が 3.39・2.98 で外れたので、この形に替えた。）
形（`482_46a` と同じ記号）：P1c（試作）、P1b、R2（対称な鎖）、R2c。
読む量：同じ格子で刻みを半分にした時の、逐次の差 d_k = ‖u(τ_k) − u(τ_{k+1})‖（領域ごとの 2 乗平均：重い相の内部・軽い相の内部・帯。帯 = K-A の「内部」でない面）、比 d_k/d_{k+1}。
  刻みは試作の列：τ_k = T/(148·2^k)、T = 1/(U_x + 2U_y)。クーラン数 C = V τ N（V = 0.778：法線の向きの速さ）。s₁ = r C、s₂ = r C²/(2 n̂_x n̂_y) = r C²/0.8。

2 段の実行
  1 段目 `--tools`
    (T1) 幾何：掃引の後のセルの質量 = 厳密な平均（1e-13）。面の質量の更新 = 両隣のセルの平均（1e-13）。流出 ≤ 質量。
    (T2) 輸送：一様な場を変えない（1e-13）、運動量 Σ m′q′ = Σ m q（1e-13。KA1・D1）。段：D·𝒮 = 0（1e-10）、一様な場を変えない、Σ M U = Σ M r（1e-12）。
    (T3) 答えの分かっている行：密度比 1・輸送 KAf で、P1c の逐次の差の比（N = 32、k = 0〜3、t = T/4）が [3.6, 4.4]（単相の P1c は 2 次：`482_46a`）。
    (T4) 試作の記録との突き合わせ：密度比 1000・N = 64・P1c・KA1・t = T で、重い相の内部と帯の比（k = 0〜3 の 2 つずつ）が [1.6, 2.5]
         （記録：`docs/figures/v5c_t2_n128.json` の `T2.regions.*.differences["64"]`：重い相の内部 3.70e-4・1.92e-4・9.17e-5〔比 1.93・2.09〕、帯 7.18e-4・3.65e-4・1.76e-4〔比 1.97・2.07〕）。
         差の大きさは、正規化が違うので比べない（記録するだけ）。
    (S1 感度) Δt の 1 次の項が見える事：密度比 1・P1c で、輸送を KAf から KA1 に替える（1 ステップの輸送の誤差を入れる）と、比（N = 32、k = 0〜3、t = T/4）が 3 以下に下がる。
    (T5) 通し（値は出さない）：読む行の全ての組を、小さい大きさで。

  1 段目の実行の記録（見込みの固定より前。`--tools` を単独の命令で流し、終了の値 0 を確かめた。13 秒）
    経過：1 回目は 3 行が外れ（始めの場の射影の θ の向きの誤り、密度比 1 で領域が空、小さい刻みでの流束の式の桁落ち〔運動量 1.4e-11〕）。直した 2 回目は T3 が外れ（上の KAf の注）。3 回目：
    (T1) 幾何：掃引の後の質量と厳密な平均の差 2.8e-14、流出 ≤ 質量 True  当たり
    (T2) 輸送（一様・運動量）2.1e-14、段（発散・一様・運動量）2.1e-15  当たり
    (T3) 密度比 1・KAf・P1c の比 4.00・4.00  当たり
    (T4) 密度比 1000・N = 64・P1c・KA1：重い相の内部 差 2.26e-04・1.17e-04・5.71e-05（比 1.92・2.05） ｜ 軽い相の内部 差 1.74e-04・8.21e-05・4.25e-05（比 2.12・1.93） ｜ 帯 差 2.88e-04・1.38e-04・6.83e-05（比 2.08・2.02）  当たり
    (S1 感度) 密度比 1・P1c：輸送を KA1 に替えた時の比 2.24・2.13（KAf では上の T3）  当たり
    (T5) 通し（値は出さない）：有限 True  当たり
    道具の行：(T1) 当たり  (T2) 当たり  (T3) 当たり  (T4) 当たり  (S1 感度) 当たり  (T5) 当たり

  2 段目（`--part A|B|C|D`。門を通る）の見込み（道具の記録のコミット 5396237 より後、実行より前に固定。線は動かさない）
    道具の行から分かっている事：単相（密度比 1）でも、輸送が 1 ステップ（KA1）だと比は 2.24・2.13（輸送の時間の誤差が Δt の 1 次）。輸送の流れを刻みに依らなくする（KAf）と 4.00。
      密度比 1000・N = 64・KA1 の比は 1.92〜2.12 で、試作の記録（1.93〜2.09）に合う。
    D の仮説（角から入る）：斜めの界面では、セルの質量は時間の 2 次で立ち上がるので、効く量は s₁ = r C ではなく **s₂ = r C²/(2 n̂_x n̂_y) = r C²/0.8**。
      N = 32 の列（C = 0.0967/2^k）では、r = 1000 で s₂ = 11.7・2.9・0.73・0.18・0.046・0.011・0.003（s₁ = 96.7〜1.5）。
    (A) 効く量はどちらか（輸送 KAf、形 R2・P1c、N = 32、t = T/4、k = 0〜6：差 6 つ、比 R_0〜R_4。読むのは「重い相の内部」と「帯」）
      (A1) 密度比 10：比 5 つ × 領域 2 × 形 2 の全てが [3.4, 4.6]。
      (A2) 密度比 1000：重い相の内部の R_3・R_4（s₂ ≤ 0.18、s₁ = 12〜3）が、形 2 つとも [3.4, 4.6]。
      (A3) 密度比 100：重い相の内部の R_2・R_3・R_4 が、形 2 つとも [3.4, 4.6]。
      読み方：A2 が当たり → 「斜めの界面では、効く量は s₂（r C² の形）。T2 の密度比 1000 の本は、k ≥ 2〜3 で 2 次の側に入るので、試作の記録の『比 ≈ 2』は、s の機構では説明できない」。
              A2 の 4 つが全て 3 未満 → 「斜めでも s₁ = r C が効く（D の仮説は外れ）」。それ以外 → 「定まらない」。
    (B) T2 の列での分解（形 P1c、t = T、N = 32・64、k = 0〜3、密度比 1・10・100・1000、輸送 KA1〔試作の形〕と KAf）
      (B1) **診断の予測**：輸送 KA1 で、密度比 10 と 100 の、重い相の内部と帯の比（N = 32・64 の 2 つずつ：16 個 × 2）が全て [1.7, 2.5]（密度比を下げても、比は 2 のまま）。
      (B3) 密度比 1000・N = 64 で、差の比 d_k(KAf) ÷ d_k(KA1) が、k = 0・1・2 × 領域 2 の全てで 0.5 以下（輸送の 1 ステップの誤差が、残りの 2 倍以上）。
    (C) 格子の向き（形 P1c、KA1、密度比 1000、t = T、N = 128、k = 0〜3）
      (C1) d_k(N = 64) ÷ d_k(N = 128) が、重い相の内部で [1.8, 2.8]、帯で [2.0, 3.4]（k = 0〜2。試作の記録：2.15〜2.33、2.61〜2.84）。
    (D) 形の比べ（圧力と動く質量を同時に持つ模型で。N = 32）
      (D1) 輸送 D1（提供側の値）で、R2 の 1 ステップのノルム（質量のノルム M⁰ → M²、発散 0 の上。始めから 40 ステップ、τ = T/148）が、密度比 10・1000 とも 1 + 1e-9 以下（15.2 節の定理）。
      (D2) 同、R2c：‖S‖² ≤ 1 + ‖g の写像‖² + 1e-9（g = (τ/2)M₀⁻¹G(p_P − p_b)。15.2 節の上界）が 40 ステップの全てで成り立つ。P1c・P1b のノルムは記録だけ。
      (D3) 輸送 KAf、密度比 10、t = T/4、k = 0〜6：R2c の重い相の内部の比 5 つが [3.4, 4.6]。P1b・R2c の密度比 1000 は記録だけ。

  2 段目の実行の記録（9035d4b の後。部分ごとに、門を通して流した。A 96 秒・C 34 秒・D 131 秒。B は下に足す）
    (A) 密度比 10、R2、KAf：重い相の内部 差 5.44e-05・2.05e-05・8.64e-06・4.30e-06・2.04e-06・9.91e-07（比 2.65・2.37・2.01・2.11・2.05） ｜ 軽い相の内部 差 1.64e-04・4.35e-05・1.13e-05・3.00e-06・8.58e-07・2.81e-07（比 3.77・3.86・3.75・3.50・3.05） ｜ 帯 差 7.74e-05・2.05e-05・5.80e-06・2.03e-06・8.45e-07・3.97e-07（比 3.78・3.53・2.86・2.40・2.13）
    (A) 密度比 10、P1c、KAf：重い相の内部 差 5.88e-05・1.59e-05・3.85e-06・1.31e-06・3.17e-07・7.35e-08（比 3.69・4.14・2.93・4.14・4.31） ｜ 軽い相の内部 差 9.66e-05・2.76e-05・7.53e-06・2.04e-06・5.24e-07・1.33e-07（比 3.50・3.67・3.69・3.89・3.95） ｜ 帯 差 5.04e-05・1.48e-05・4.12e-06・1.11e-06・2.85e-07・7.17e-08（比 3.40・3.60・3.71・3.90・3.97）
    (A) 密度比 100、R2、KAf：重い相の内部 差 5.46e-05・2.05e-05・8.60e-06・4.22e-06・1.99e-06・9.66e-07（比 2.66・2.39・2.04・2.12・2.06） ｜ 軽い相の内部 差 2.83e-04・1.87e-04・7.45e-05・2.20e-05・5.78e-06・1.47e-06（比 1.51・2.50・3.38・3.81・3.94） ｜ 帯 差 3.83e-04・1.60e-04・5.02e-05・1.35e-05・3.50e-06・9.45e-07（比 2.39・3.18・3.72・3.86・3.70）
    (A) 密度比 100、P1c、KAf：重い相の内部 差 5.92e-05・1.61e-05・3.93e-06・1.33e-06・3.27e-07・7.81e-08（比 3.68・4.08・2.95・4.08・4.19） ｜ 軽い相の内部 差 1.25e-04・3.56e-05・9.32e-06・2.45e-06・6.45e-07・1.70e-07（比 3.51・3.81・3.80・3.80・3.80） ｜ 帯 差 8.09e-05・2.71e-05・8.07e-06・2.29e-06・6.14e-07・1.60e-07（比 2.98・3.36・3.53・3.73・3.83）
    (A) 密度比 1000、R2、KAf：重い相の内部 差 5.49e-05・2.06e-05・8.63e-06・4.23e-06・1.99e-06・9.65e-07（比 2.66・2.39・2.04・2.12・2.07） ｜ 軽い相の内部 差 3.72e-04・1.43e-04・9.15e-05・3.32e-05・2.30e-05・1.05e-05（比 2.60・1.56・2.76・1.44・2.20） ｜ 帯 差 2.28e-04・1.14e-04・9.67e-05・5.55e-05・2.43e-05・7.95e-06（比 2.00・1.18・1.74・2.29・3.05）
    (A) 密度比 1000、P1c、KAf：重い相の内部 差 5.99e-05・1.63e-05・4.02e-06・1.35e-06・3.35e-07・8.19e-08（比 3.67・4.06・2.97・4.04・4.09） ｜ 軽い相の内部 差 1.04e-04・4.11e-05・1.24e-05・3.19e-06・7.28e-07・1.51e-07（比 2.53・3.31・3.89・4.38・4.81） ｜ 帯 差 7.77e-05・2.90e-05・9.24e-06・2.67e-06・7.24e-07・1.91e-07（比 2.68・3.14・3.46・3.69・3.79）
    C = 0.0967・0.0483・0.0242・0.0121・0.0060・0.0030・0.0015 ｜ r = 1000 の s₁ = 96.7・48.3・24.2・12.1・6.04・3.02・1.51 ｜ s₂ = 11.7・2.92・0.73・0.183・0.0457・0.0114・0.00285
    (A2) の 4 つの比 2.12・2.07・4.04・4.09 → 読み：定まらない
    まとめ：(A1) 外れ  (A2) 外れ  (A3) 外れ
    (C) N = 128：重い相の内部 差 1.21e-04・5.68e-05・2.66e-05（比 2.14・2.14） ｜ 軽い相の内部 差 1.54e-05・1.79e-05・1.12e-05（比 0.86・1.60） ｜ 帯 差 6.79e-05・3.49e-05・1.81e-05（比 1.95・1.93）
    d(64) ÷ d(128)：重い相の内部 1.86・2.07・2.15 ｜ 軽い相の内部 11.27・4.59・3.80 ｜ 帯 4.24・3.96・3.77
    d(32) ÷ d(64)：重い相の内部 2.54・2.15・2.30 ｜ 軽い相の内部 1.48・1.54・1.47 ｜ 帯 3.19・3.27・3.24
    まとめ：(C1) 外れ
    (D) 密度比 10、輸送 D1：1 ステップのノルムの最大（40 ステップ）：P1c 1.000000、P1b 1.000000、R2 1.000000、R2c 1.000000、（R2c の上界 √(1 + ‖g‖²) = 1.001144）
    (D) 密度比 10、輸送 KA1：1 ステップのノルムの最大（40 ステップ）：P1c 1.000000、P1b 1.000000、R2 1.000000、R2c 1.000000
    (D) 密度比 1000、輸送 D1：1 ステップのノルムの最大（40 ステップ）：P1c 1.000000、P1b 1.000000、R2 1.000000、R2c 1.000000、（R2c の上界 √(1 + ‖g‖²) = 1.398886）
    (D) 密度比 1000、輸送 KA1：1 ステップのノルムの最大（40 ステップ）：P1c 1.000000、P1b 1.000000、R2 1.000000、R2c 1.000000
    (D) 密度比 10、R2c、KAf：重い相の内部 差 4.11e-05・9.65e-06・2.59e-06・6.38e-07・1.54e-07・3.70e-08（比 4.26・3.72・4.07・4.16・4.15） ｜ 軽い相の内部 差 1.63e-04・4.26e-05・1.07e-05・2.69e-06・6.72e-07・1.67e-07（比 3.83・3.96・3.99・4.01・4.01） ｜ 帯 差 7.68e-05・1.97e-05・4.94e-06・1.25e-06・3.12e-07・7.81e-08（比 3.91・3.98・3.96・4.00・4.00）
    (D) 密度比 10、P1b、KAf：重い相の内部 差 7.97e-05・2.87e-05・1.08e-05・4.92e-06・2.19e-06・1.03e-06（比 2.78・2.66・2.19・2.25・2.13） ｜ 軽い相の内部 差 9.76e-05・2.90e-05・8.47e-06・2.60e-06・8.27e-07・2.93e-07（比 3.37・3.42・3.26・3.14・2.83） ｜ 帯 差 5.45e-05・1.76e-05・5.85e-06・2.21e-06・9.16e-07・4.17e-07（比 3.11・3.00・2.65・2.41・2.19）
    (D) 密度比 1000、R2c、KAf：重い相の内部 差 4.08e-05・9.60e-06・2.59e-06・6.55e-07・1.61e-07・4.00e-08（比 4.24・3.71・3.95・4.07・4.02） ｜ 軽い相の内部 差 3.00e-04・1.35e-04・8.97e-05・3.31e-05・2.30e-05・1.05e-05（比 2.22・1.50・2.71・1.44・2.20） ｜ 帯 差 2.02e-04・9.95e-05・9.44e-05・5.50e-05・2.42e-05・7.92e-06（比 2.03・1.05・1.72・2.28・3.05）
    (D) 密度比 1000、P1b、KAf：重い相の内部 差 8.11e-05・2.91e-05・1.09e-05・4.89e-06・2.16e-06・1.01e-06（比 2.79・2.67・2.22・2.27・2.14） ｜ 軽い相の内部 差 7.73e-05・2.84e-05・8.60e-06・2.33e-06・6.06e-07・1.85e-07（比 2.72・3.31・3.70・3.84・3.28） ｜ 帯 差 7.77e-05・2.79e-05・9.46e-06・3.33e-06・1.25e-06・5.17e-07（比 2.78・2.95・2.84・2.67・2.41）
    まとめ：(D1) 当たり  (D2) 当たり  (D3) 当たり
    **外れの事実（先に書く）**
      (A1)・(A2)・(A3) 外れ。先に決めた読み方では「定まらない」。中身：
        R2（対称な鎖）の重い相の内部の比は、密度比 10・100・1000 で同じ値（2.65・2.37・2.01・2.11・2.05〜2.66・2.39・2.04・2.12・2.07）：1 次で、密度比に依らない。
          これは、R2 が持つ P1b の欠け（移流の圧力の勾配を運ぶ項：15.3 節）で、s の機構ではない。**D は、この欠けを忘れて R2 を (A) の形に入れた（見込みの置き方の誤り）。** 同じ欠けを持つ P1b も 2.78〜2.13（(D) の行）。
        **P1c（試作の形）は、密度比 1000 でも、重い相の内部の比が 3.67・4.06・2.97・4.04・4.09**（s₁ = 96.7〜1.5、s₂ = 11.7〜0.003 の全ての刻みで）。密度比 10・100 でも同じ形（3.69・4.14・2.93・4.14・4.31、3.68・4.08・2.95・4.08・4.19）。
          3 つ目の比だけ 2.93〜2.97 に下がる（密度比に依らない。理由は確かめていない。この 1 つが、線 [3.4, 4.6] の外）。
          帯・軽い相の内部は、密度比 1000 で 2.68 → 3.79、2.53 → 4.81 と、刻みとともに 4 に近づく。
        ⇒ **この模型の P1c では、s₁ = r C が 30 を超えても、固定の格子の時間の次数は 1 次に落ちない。** s₂ の境（1 の前後）で比が切り替わる形も、重い相の内部には見えない。
        R2c は、重い相の内部は 2 次（密度比 1000：4.24・3.71・3.95・4.07・4.02）だが、密度比 1000 の帯・軽い相の内部は不規則（1.05〜3.05、1.44〜2.71）。
      (C1) 外れ：d(64) ÷ d(128) は、重い相の内部 1.86・2.07・2.15（線の中。試作の記録 2.15〜2.33）、**帯 4.24・3.96・3.77（線 [2.0, 3.4] の外。試作の記録 2.61〜2.84）**。
           帯の取り方が違う（この模型：K-A の「内部」でない面。試作：別の決め方）。帯の格子の向きの比は、この模型からは読まない。
      (D1)〜(D3) 当たり：圧力と動く質量を同時に持つこの模型（τ = T/148、クーラン数 0.1）では、どの形も 1 ステップのノルムの最大が 1.000000（P1c・P1b も。密度比 1000 まで。輸送 D1・KA1）。
           R2c の上界 √(1 + ‖g‖²) は 1.40（密度比 1000）だが、余りは現れなかった。
    (B) の記録（250 秒）
    (B) 密度比 1、N = 32、P1c、KA1：全て 差 6.69e-05・2.98e-05・1.40e-05（比 2.24・2.13）
    (B) 密度比 1、N = 32、P1c、KAf：全て 差 1.17e-05・2.92e-06・7.31e-07（比 4.00・4.00）
    (B) 密度比 1、N = 64、P1c、KA1：全て 差 2.24e-05・8.46e-06・3.60e-06（比 2.64・2.35）
    (B) 密度比 1、N = 64、P1c、KAf：全て 差 1.19e-05・2.98e-06・7.46e-07（比 4.00・4.00）
    (B) 密度比 10、N = 32、P1c、KA1：重い相の内部 差 6.16e-04・2.72e-04・1.42e-04（比 2.26・1.91） ｜ 軽い相の内部 差 2.99e-04・1.47e-04・7.29e-05（比 2.04・2.02） ｜ 帯 差 1.02e-03・5.02e-04・2.47e-04（比 2.03・2.03）
    (B) 密度比 10、N = 32、P1c、KAf：重い相の内部 差 1.44e-05・3.84e-06・9.67e-07（比 3.74・3.97） ｜ 軽い相の内部 差 2.19e-05・6.14e-06・1.65e-06（比 3.56・3.72） ｜ 帯 差 1.78e-05・4.94e-06・1.33e-06（比 3.59・3.73）
    (B) 密度比 10、N = 64、P1c、KA1：重い相の内部 差 2.74e-04・1.45e-04・7.05e-05（比 1.89・2.05） ｜ 軽い相の内部 差 2.83e-04・1.51e-04・7.73e-05（比 1.87・1.95） ｜ 帯 差 3.56e-04・1.78e-04・8.86e-05（比 2.00・2.01）
    (B) 密度比 10、N = 64、P1c、KAf：重い相の内部 差 1.67e-05・4.90e-06・1.41e-06（比 3.41・3.46） ｜ 軽い相の内部 差 2.86e-05・8.40e-06・2.41e-06（比 3.41・3.49） ｜ 帯 差 2.32e-05・7.50e-06・2.32e-06（比 3.09・3.23）
    (B) 密度比 100、N = 32、P1c、KA1：重い相の内部 差 5.75e-04・2.54e-04・1.32e-04（比 2.26・1.92） ｜ 軽い相の内部 差 2.58e-04・1.28e-04・6.31e-05（比 2.02・2.03） ｜ 帯 差 9.24e-04・4.55e-04・2.23e-04（比 2.03・2.04）
    (B) 密度比 100、N = 32、P1c、KAf：重い相の内部 差 1.68e-05・4.73e-06・1.30e-06（比 3.56・3.65） ｜ 軽い相の内部 差 1.91e-05・5.42e-06・1.43e-06（比 3.53・3.80） ｜ 帯 差 2.52e-05・7.48e-06・2.17e-06（比 3.37・3.45）
    (B) 密度比 100、N = 64、P1c、KA1：重い相の内部 差 2.28e-04・1.19e-04・5.81e-05（比 1.92・2.05） ｜ 軽い相の内部 差 1.67e-04・8.62e-05・4.56e-05（比 1.93・1.89） ｜ 帯 差 2.87e-04・1.40e-04・6.96e-05（比 2.05・2.01）
    (B) 密度比 100、N = 64、P1c、KAf：重い相の内部 差 2.53e-05・8.12e-06・2.54e-06（比 3.12・3.20） ｜ 軽い相の内部 差 2.56e-05・8.40e-06・2.56e-06（比 3.04・3.28） ｜ 帯 差 3.60e-05・1.16e-05・3.79e-06（比 3.10・3.07）
    (B) 密度比 1000、N = 32、P1c、KA1：重い相の内部 差 5.73e-04・2.53e-04・1.31e-04（比 2.27・1.92） ｜ 軽い相の内部 差 2.58e-04・1.26e-04・6.22e-05（比 2.04・2.03） ｜ 帯 差 9.18e-04・4.51e-04・2.21e-04（比 2.03・2.04）
    (B) 密度比 1000、N = 32、P1c、KAf：重い相の内部 差 1.87e-05・5.42e-06・1.53e-06（比 3.45・3.55） ｜ 軽い相の内部 差 1.68e-05・6.17e-06・1.83e-06（比 2.73・3.37） ｜ 帯 差 2.88e-05・8.83e-06・2.61e-06（比 3.26・3.38）
    (B) 密度比 1000、N = 64、P1c、KA1：重い相の内部 差 2.26e-04・1.17e-04・5.71e-05（比 1.92・2.05） ｜ 軽い相の内部 差 1.74e-04・8.21e-05・4.25e-05（比 2.12・1.93） ｜ 帯 差 2.88e-04・1.38e-04・6.83e-05（比 2.08・2.02）
    (B) 密度比 1000、N = 64、P1c、KAf：重い相の内部 差 2.86e-05・9.47e-06・3.01e-06（比 3.02・3.14） ｜ 軽い相の内部 差 1.98e-05・7.29e-06・2.89e-06（比 2.71・2.53） ｜ 帯 差 4.29e-05・1.33e-05・4.31e-06（比 3.23・3.08）
    (B1) 密度比 10・100 の KA1 の比：最小 1.89・最大 2.26（16 個）
    (B3) d(KAf) ÷ d(KA1)（密度比 1000・N = 64）：0.127・0.081・0.053・0.149・0.096・0.063
    密度比 1、N = 32、全て：d(KAf) ÷ d(KA1) = 0.175・0.098・0.052
    密度比 1、N = 64、全て：d(KAf) ÷ d(KA1) = 0.533・0.353・0.207
    密度比 10、N = 32、重い相の内部：d(KAf) ÷ d(KA1) = 0.023・0.014・0.007
    密度比 10、N = 64、重い相の内部：d(KAf) ÷ d(KA1) = 0.061・0.034・0.020
    密度比 100、N = 32、重い相の内部：d(KAf) ÷ d(KA1) = 0.029・0.019・0.010
    密度比 100、N = 64、重い相の内部：d(KAf) ÷ d(KA1) = 0.111・0.068・0.044
    密度比 1000、N = 32、重い相の内部：d(KAf) ÷ d(KA1) = 0.033・0.021・0.012
    密度比 1000、N = 64、重い相の内部：d(KAf) ÷ d(KA1) = 0.127・0.081・0.053
    まとめ：(B1) 当たり  (B3) 当たり
      (B1)・(B3) 当たり。**密度比を 10・100 に下げても、輸送が試作の形（KA1）なら、比は 1.89〜2.26（2 のまま）。**
        KA1 の差の大きさ（重い相の内部、k = 0 → 1）は、密度比 10・100・1000 で 6.16e-04・5.75e-04・5.73e-04（N = 32）、2.74e-04・2.28e-04・2.26e-04（N = 64）：密度比にほとんど依らない。単相（密度比 1）は 6.69e-05・2.24e-05。
        輸送の流れを刻みに依らなくする（KAf）と、差は 1/7〜1/140 になり（二相）、比は、重い相の内部・帯で 3.02〜3.97、軽い相の内部で 2.53〜3.80（密度比 10〜1000）、単相で 4.00。
        ⇒ この模型では、T2 の列の「Δt の 1 次」は、**輸送の 1 ステップの時間の誤差**（密度比に依らない。二相では単相の約 9〜10 倍：帯の面の提供側の値）で、s の機構ではない。
"""

from __future__ import annotations

import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))

import numpy as np  # noqa: E402
from scipy.linalg import lu_factor, lu_solve  # noqa: E402

GAMMA = 1.0 - 1.0 / math.sqrt(2.0)
CC = (1.0 - GAMMA) / GAMMA
ALPHA, WID = 0.25, 0.5
UX, UY = 1.0, 0.37
W = UX + 2.0 * UY                               # z の向きの速さ
T_PER = 1.0 / W
VN = W / math.sqrt(5.0)                         # 法線の向きの速さ（0.778）
MU = 1e-2
M0 = 148
KF = 6
DELTA_F = T_PER / (M0 * 2**KF)                  # KAf の小さいステップ（k ≤ 6 の刻みは、その整数倍）


def H1(s):
    s = np.asarray(s, float)
    n = np.floor(s)
    return n * WID + np.clip(s - n - ALPHA, 0.0, WID)


def H2(s):
    s = np.asarray(s, float)
    n = np.floor(s)
    f = s - n
    g1 = np.where(f < ALPHA, 0.0, np.where(f < ALPHA + WID, 0.5 * (f - ALPHA) ** 2, 0.5 * WID**2 + WID * (f - ALPHA - WID)))
    g11 = 0.5 * WID**2 + WID * (1.0 - ALPHA - WID)
    return WID * n * (n - 1) / 2.0 + n * g11 + n * WID * f + g1


class Lattice:
    def __init__(self, N, ratio, mu=MU):
        self.N, self.h = N, 1.0 / N
        self.r1, self.r2 = 1.0, 1.0 / ratio
        self.mu = mu
        self.m = np.arange(N)
        self.eye = np.eye(N)
        h = self.h
        sh = lambda k: np.roll(self.eye, k, axis=1)                    # noqa: E731  (sh(k) x)_m = x_{m+k}
        self.Dm = np.hstack([(sh(1) - self.eye) / h, (sh(2) - self.eye) / h])     # 発散（N × 2N）
        self.Gm = -self.Dm.T
        lap = (sh(1) + sh(-1) + sh(2) + sh(-2) - 4.0 * self.eye) / h**2
        Z = np.zeros((N, N))
        self.K = -mu * np.block([[lap, Z], [Z, lap]])
        self._lu = {}

    # --- 幾何（d：界面の z の向きのずれ） ---
    def rho(self, frac):
        return self.r2 + (self.r1 - self.r2) * frac

    def cell_rho(self, d):
        z0 = self.m * self.h - d
        h = self.h
        return self.rho((H2(z0 + 3 * h) - H2(z0 + h) - H2(z0 + 2 * h) + H2(z0)) / (2 * h * h))

    def face_rho(self, rc):
        return 0.5 * (np.roll(rc, 1) + rc), 0.5 * (np.roll(rc, 2) + rc)       # u_m：セル m − 1・m、v_m：セル m − 2・m

    def _line(self, a, w):
        return (H1(a + w) - H1(a)) / w

    def _line_avg(self, a, w, dz):
        """線の密度の割合 L(a′)（幅 w の線分）の、a′ ∈ [a − dz, a] の平均。L は区分的に 1 次なので、折れの点で分けた台形が厳密（小さい dz でも桁落ちしない）。"""
        if dz == 0.0:
            return self._line(a, w)
        lo = a - dz
        pts = [lo, a]
        for c in (ALPHA, ALPHA + WID, ALPHA - w, ALPHA + WID - w):
            b = lo + np.mod(c - lo, 1.0)                                 # lo 以上で最も近い折れの点
            pts.append(np.minimum(b, a))
        P = np.sort(np.stack(pts), axis=0)
        Lv = self._line(P, w)
        return (0.5 * (Lv[1:] + Lv[:-1]) * np.diff(P, axis=0)).sum(0) / dz

    def flux_x(self, d, dz):
        """x の掃引（z のずれ dz）の間に、セル m の左の面を通る質量 ÷ (h²·C_x)。dz = 0：その時刻の線の密度。"""
        return self.rho(self._line_avg(self.m * self.h - d, 2 * self.h, dz))

    def flux_y(self, d, dz):
        return self.rho(self._line_avg(self.m * self.h - d, self.h, dz))

    def masks(self, d):
        rc = self.cell_rho(d)
        un = np.ones(self.N, bool)
        for k in range(-3, 4):
            un &= np.abs(np.roll(rc, -k) - rc) <= 1e-12 * np.abs(rc)
        return un & np.roll(un, 1), un & np.roll(un, 2), rc              # int_u、int_v

    # --- 輸送 ---
    @staticmethod
    def _carry(q, sig, C, Iq, mode, rate=False):
        """面（提供側 m − σ と受ける側 m の間）の運ぶ値。mode："KA"（帯は提供側）か "D"。"""
        qG, qU = np.roll(q, sig), np.roll(q, 2 * sig)
        if mode == "D":
            return qG
        inter = Iq & np.roll(Iq, sig) & np.roll(Iq, 2 * sig)
        a, b = q - qG, qG - qU
        delta = (2.0 * a + b) / 6.0 if rate else (1.0 - C) / 6.0 * ((2.0 - C) * a + (1.0 + C) * b)
        return qG + np.where(inter, delta, 0.0)

    def _sweep(self, u, v, d, tau, axis, Iu, Iv, mode):
        h = self.h
        if axis == 0:
            C, dz, sig = UX * tau / h, UX * tau, 1
            F = C * self.flux_x(d, dz)
            Pu = 0.5 * (np.roll(F, 1) + F)                               # u の体積 m に入る流束（セル m − 1 の中心）
            Pv = 0.5 * (np.roll(F, 2) + F)                               # v の体積 m に入る流束
        else:
            C, dz, sig = UY * tau / h, 2.0 * UY * tau, 2
            F = C * self.flux_y(d, dz)
            Pu = 0.5 * (np.roll(F, 1) + F)
            Pv = 0.5 * (np.roll(F, 2) + F)
        mu0, mv0 = self.face_rho(self.cell_rho(d))
        out = []
        for q, Pq, m0, Iq in ((u, Pu, mu0, Iu), (v, Pv, mv0, Iv)):
            c_in = self._carry(q, sig, C, Iq, mode)
            Po, c_out = np.roll(Pq, -sig), np.roll(c_in, -sig)
            out.append((m0 * q - Po * c_out + Pq * c_in) / (m0 - Po + Pq))    # 分母 = 流束で更新した質量（厳密な平均と丸めで同じ：T1）
        return out[0], out[1], d + dz

    def transport(self, u, v, d, tau, mode):
        """mode：KA1・D1（1 ステップ。集合はステップの始めの配置から）、KAf（固定の小さいステップ δ の積。集合は小さいステップごと）。"""
        md = "D" if mode == "D1" else "KA"
        if mode == "KAf":
            nsub = int(round(tau / DELTA_F))
            assert nsub >= 1 and abs(nsub * DELTA_F - tau) <= 1e-12 * tau, (tau, DELTA_F)
        else:
            nsub = 1
        Iu, Iv, _ = self.masks(d)
        for _ in range(nsub):
            if mode == "KAf":
                Iu, Iv, _ = self.masks(d)
            u, v, d = self._sweep(u, v, d, tau / nsub, 0, Iu, Iv, md)
            u, v, d = self._sweep(u, v, d, tau / nsub, 1, Iu, Iv, md)
        return u, v, d

    def rate(self, u, v, d, mode):
        """予測の段の輸送の率（試作の `advect_rate_T` の形：−Δ(流束 × 運ぶ値) + q Δ(流束)、を面の質量で割る）。"""
        Iu, Iv, rc = self.masks(d)
        mu0, mv0 = self.face_rho(rc)
        md = "D" if mode == "D1" else "KA"
        au, av = np.zeros(self.N), np.zeros(self.N)
        for axis, sig in ((0, 1), (1, 2)):
            F = (UX * self.flux_x(d, 0.0) if axis == 0 else UY * self.flux_y(d, 0.0)) / self.h
            Pu, Pv = 0.5 * (np.roll(F, 1) + F), 0.5 * (np.roll(F, 2) + F)
            for q, Pq, acc, Iq in ((u, Pu, au, Iu), (v, Pv, av, Iv)):
                c_in = self._carry(q, sig, 0.0, Iq, md, rate=True)
                Po, c_out = np.roll(Pq, -sig), np.roll(c_in, -sig)
                acc += -(Po * c_out - Pq * c_in) + q * (Po - Pq)
        return au / mu0, av / mv0

    # --- 連成の段 ---
    def _kkt(self, d, theta):
        key = (round(d, 13), round(theta, 15))
        if key not in self._lu:
            if len(self._lu) > 8:
                self._lu.clear()
            N = self.N
            mu0, mv0 = self.face_rho(self.cell_rho(d))
            Mv = np.concatenate([mu0, mv0])
            A = np.zeros((3 * N + 1, 3 * N + 1))
            A[:2 * N, :2 * N] = np.diag(Mv / theta) + self.K
            A[:2 * N, 2 * N:3 * N] = self.Gm
            A[2 * N:3 * N, :2 * N] = self.Dm
            A[2 * N:3 * N, 3 * N] = 1.0
            A[3 * N, 2 * N:3 * N] = 1.0
            self._lu[key] = (lu_factor(A), Mv)
        return self._lu[key]

    def stage(self, x, d, theta):
        lu, Mv = self._kkt(d, theta)
        N = self.N
        b = np.zeros(3 * N + 1)
        b[:2 * N] = Mv / theta * x
        s = lu_solve(lu, b)
        return s[:2 * N], s[2 * N:3 * N]

    def sdirk(self, x, d, s):
        U1, _ = self.stage(x, d, GAMMA * s)
        U2, _ = self.stage(x + CC * (U1 - x), d, GAMMA * s)
        return U2

    def corr(self, x, a, d1, tau):
        U1, _ = self.stage(x + GAMMA * tau * a, d1, GAMMA * tau)
        k1 = (U1 - x) / (GAMMA * tau)
        U2, _ = self.stage(x + (1.0 - GAMMA) * tau * k1 + GAMMA * tau * a, d1, GAMMA * tau)
        return U2

    def step(self, form, x, d, tau, tmode):
        N = self.N
        Mv0 = np.concatenate(self.face_rho(self.cell_rho(d)))

        def T(y):
            u1, v1, d1 = self.transport(y[:N], y[N:], d, tau, tmode)
            return np.concatenate([u1, v1]), d1

        def gp():
            ac = np.concatenate(self.rate(x[:N], x[N:], d, tmode))
            _, pP = self.stage(x + 0.5 * tau * ac, d, 0.5 * tau)
            ub, pb = self.stage(x, d, 0.5 * tau)
            return ub, 0.5 * tau * (self.Gm @ (pP - pb)) / Mv0

        if form in ("P1c", "P1b"):
            if form == "P1c":
                ub, g = gp()
                ud = ub - g
            else:
                ud, _ = self.stage(x, d, 0.5 * tau)
            Tu, d1 = T(ud)
            Mv1 = np.concatenate(self.face_rho(self.cell_rho(d1)))
            us = Tu + (Mv0 / Mv1) * (x - ud)
            return self.corr(x, (us - x) / tau, d1, tau), d1
        if form in ("R2", "R2c"):
            u1 = self.sdirk(x, d, 0.5 * tau)
            if form == "R2c":
                u1 = u1 - gp()[1]
            Tu, d1 = T(u1)
            return self.sdirk(Tu, d1, 0.5 * tau), d1
        raise ValueError(form)

    # --- 始めの場と、走らせ方 ---
    def initial(self, ratio):
        from cases.r0_shear import Shear
        ex = Shear(n=(1, 2), U=(UX, UY), rho=(1.0, 1.0 / ratio), mu=(self.mu, self.mu))
        zu, zv = (self.m + 1.0) * self.h, (self.m + 0.5) * self.h
        s5 = math.sqrt(5.0)
        x = np.concatenate([-2.0 / s5 * np.asarray(ex.w_at(zu, 0.0)), 1.0 / s5 * np.asarray(ex.w_at(zv, 0.0))])
        x, _ = self.stage(x, 0.0, 1e-9)                                  # 質量で直交する射影（θ → 0。離散の発散を 0 に）
        return x

    def run(self, form, k, tmode, x0, frac=1.0):
        ns = int(round(M0 * 2**k * frac))
        tau = T_PER * frac / ns
        x, d = x0.copy(), 0.0
        for _ in range(ns):
            x, d = self.step(form, x, d, tau, tmode)
        return x, d

    def regions(self, d):
        Iu, Iv, rc = self.masks(d)
        mu0, mv0 = self.face_rho(rc)
        if self.r1 == self.r2:
            return {"全て": np.ones(2 * self.N, bool)}
        heavy = np.concatenate([Iu & (mu0 > 0.5 * (self.r1 + self.r2)), Iv & (mv0 > 0.5 * (self.r1 + self.r2))])
        light = np.concatenate([Iu & (mu0 < 0.5 * (self.r1 + self.r2)), Iv & (mv0 < 0.5 * (self.r1 + self.r2))])
        return {"重い相の内部": heavy, "軽い相の内部": light, "帯": ~(heavy | light)}


def diffs(N, ratio, form, tmode, ks, frac=1.0):
    """逐次の差（領域ごとの 2 乗平均）。戻り値：{領域: [d_k]}。"""
    L = Lattice(N, ratio)
    x0 = L.initial(ratio)
    xs = [L.run(form, k, tmode, x0, frac) for k in ks]
    reg = L.regions(xs[0][1])
    return {name: [float(np.sqrt(np.mean((xs[i][0] - xs[i + 1][0])[mk] ** 2))) for i in range(len(ks) - 1)] for name, mk in reg.items()}


def ratios(d):
    return [d[i] / d[i + 1] for i in range(len(d) - 1)]


def tools():
    ok = {}
    L = Lattice(32, 1000.0)
    w1 = w2 = 0.0
    pos = True
    for d, tau in ((0.0, T_PER / M0), (0.1234, T_PER / M0), (0.37, T_PER / (4 * M0))):
        rc0 = L.cell_rho(d)
        Cx, Cy = UX * tau / L.h, UY * tau / L.h
        Fx = Cx * L.flux_x(d, UX * tau)
        rc1 = rc0 + Fx - np.roll(Fx, -1)
        w1 = max(w1, float(np.abs(rc1 - L.cell_rho(d + UX * tau)).max()))
        Fy = Cy * L.flux_y(d + UX * tau, 2 * UY * tau)
        rc2 = rc1 + Fy - np.roll(Fy, -2)
        w1 = max(w1, float(np.abs(rc2 - L.cell_rho(d + W * tau)).max()))
        pos = pos and bool((rc0 - np.roll(Fx, -1) >= 0).all() and (rc1 - np.roll(Fy, -2) >= 0).all())
        for tt in (tau, tau / 64):                                       # 小さい刻みでも、流束の和が厳密な質量の変化に一致（桁落ちの確かめ）
            Fs = (UX * tt / L.h) * L.flux_x(d, UX * tt)
            w1 = max(w1, float(np.abs(rc0 + Fs - np.roll(Fs, -1) - L.cell_rho(d + UX * tt)).max()))
        rng = np.random.default_rng(3)
        u, v = rng.standard_normal(32), rng.standard_normal(32)
        for mode in ("KA1", "D1"):
            one = L.transport(np.ones(32), np.ones(32), d, tau, mode)
            u1, v1, d1 = L.transport(u, v, d, tau, mode)
            mu0, mv0 = L.face_rho(rc0)
            mu1, mv1 = L.face_rho(L.cell_rho(d1))
            w2 = max(w2, float(np.abs(one[0] - 1).max()), float(np.abs(one[1] - 1).max()),
                     abs(float((mu1 * u1).sum() - (mu0 * u).sum())), abs(float((mv1 * v1).sum() - (mv0 * v).sum())))
    ok["T1"] = w1 <= 1e-13 and pos
    print("(T1) 幾何：掃引の後の質量と厳密な平均の差 %.1e、流出 ≤ 質量 %s  %s" % (w1, pos, "当たり" if ok["T1"] else "外れ"))
    rng = np.random.default_rng(4)
    r = rng.standard_normal(64)
    Us, _ = L.stage(r, 0.1234, 0.01)
    Mv = np.concatenate(L.face_rho(L.cell_rho(0.1234)))
    onev, _ = L.stage(np.ones(64), 0.1234, 0.01)
    w3 = max(float(np.abs(L.Dm @ Us).max()) * L.h, float(np.abs(onev - 1).max()),
             abs(float((Mv[:32] * (Us - r)[:32]).sum())), abs(float((Mv[32:] * (Us - r)[32:]).sum())))
    ok["T2"] = w2 <= 1e-13 and w3 <= 1e-10
    print("(T2) 輸送（一様・運動量）%.1e、段（発散・一様・運動量）%.1e  %s" % (w2, w3, "当たり" if ok["T2"] else "外れ"))
    r3 = ratios(diffs(32, 1.0, "P1c", "KAf", (0, 1, 2, 3), frac=0.25)["全て"])
    ok["T3"] = all(3.6 <= x <= 4.4 for x in r3)
    print("(T3) 密度比 1・KAf・P1c の比 %s  %s" % ("・".join("%.2f" % x for x in r3), "当たり" if ok["T3"] else "外れ"))
    d4 = diffs(64, 1000.0, "P1c", "KA1", (0, 1, 2, 3))
    r4 = {k: ratios(v) for k, v in d4.items()}
    ok["T4"] = all(1.6 <= x <= 2.5 for k in ("重い相の内部", "帯") for x in r4[k])
    print("(T4) 密度比 1000・N = 64・P1c・KA1：%s  %s" % (" ｜ ".join("%s 差 %s（比 %s）" % (k, "・".join("%.2e" % x for x in d4[k]), "・".join("%.2f" % x for x in r4[k])) for k in d4),
                                                  "当たり" if ok["T4"] else "外れ"))
    r5 = ratios(diffs(32, 1.0, "P1c", "KA1", (0, 1, 2, 3), frac=0.25)["全て"])
    ok["S1 感度"] = all(x <= 3.0 for x in r5)
    print("(S1 感度) 密度比 1・P1c：輸送を KA1 に替えた時の比 %s（KAf では上の T3）  %s" % ("・".join("%.2f" % x for x in r5), "当たり" if ok["S1 感度"] else "外れ"))
    fin = True
    for form in ("P1c", "P1b", "R2", "R2c"):
        for tm in ("KA1", "KAf", "D1"):
            Ls = Lattice(16, 100.0)
            x, _ = Ls.run(form, 0, tm, Ls.initial(100.0), frac=0.25 / 37 * 4)
            fin = fin and bool(np.isfinite(x).all())
    ok["T5"] = bool(fin)
    print("(T5) 通し（値は出さない）：有限 %s  %s" % (fin, "当たり" if ok["T5"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in ok.items()))
    return ok


def _fmt(d):
    return " ｜ ".join("%s 差 %s（比 %s）" % (k, "・".join("%.2e" % x for x in v), "・".join("%.2f" % x for x in ratios(v))) for k, v in d.items())


def part_a():
    res = {}
    out = {}
    for ratio in (10.0, 100.0, 1000.0):
        for form in ("R2", "P1c"):
            d = diffs(32, ratio, form, "KAf", tuple(range(7)), frac=0.25)
            out[(ratio, form)] = {k: ratios(v) for k, v in d.items()}
            print("(A) 密度比 %g、%s、KAf：%s" % (ratio, form, _fmt(d)))
    C = [VN * (T_PER / (M0 * 2**k)) * 32 for k in range(7)]
    print("    C = %s ｜ r = 1000 の s₁ = %s ｜ s₂ = %s" % ("・".join("%.4f" % c for c in C), "・".join("%.3g" % (1000 * c) for c in C), "・".join("%.3g" % (1000 * c * c / 0.8) for c in C)))
    res["A1"] = all(3.4 <= x <= 4.6 for f in ("R2", "P1c") for reg in ("重い相の内部", "帯") for x in out[(10.0, f)][reg])
    a2 = [out[(1000.0, f)]["重い相の内部"][i] for f in ("R2", "P1c") for i in (3, 4)]
    res["A2"] = all(3.4 <= x <= 4.6 for x in a2)
    res["A3"] = all(3.4 <= out[(100.0, f)]["重い相の内部"][i] <= 4.6 for f in ("R2", "P1c") for i in (2, 3, 4))
    word = "効く量は s₂（r C² の形）" if res["A2"] else ("斜めでも s₁ = r C が効く（D の仮説は外れ）" if all(x < 3.0 for x in a2) else "定まらない")
    print("    (A2) の 4 つの比 %s → 読み：%s" % ("・".join("%.2f" % x for x in a2), word))
    return res


def part_b():
    res = {}
    D = {}
    for ratio in (1.0, 10.0, 100.0, 1000.0):
        for N in (32, 64):
            for tm in ("KA1", "KAf"):
                D[(ratio, N, tm)] = diffs(N, ratio, "P1c", tm, (0, 1, 2, 3))
                print("(B) 密度比 %g、N = %d、P1c、%s：%s" % (ratio, N, tm, _fmt(D[(ratio, N, tm)])))
    b1 = [x for ratio in (10.0, 100.0) for N in (32, 64) for reg in ("重い相の内部", "帯") for x in ratios(D[(ratio, N, "KA1")][reg])]
    res["B1"] = all(1.7 <= x <= 2.5 for x in b1)
    b3 = [D[(1000.0, 64, "KAf")][reg][k] / D[(1000.0, 64, "KA1")][reg][k] for reg in ("重い相の内部", "帯") for k in range(3)]
    res["B3"] = all(x <= 0.5 for x in b3)
    print("    (B1) 密度比 10・100 の KA1 の比：最小 %.2f・最大 %.2f（%d 個）" % (min(b1), max(b1), len(b1)))
    print("    (B3) d(KAf) ÷ d(KA1)（密度比 1000・N = 64）：%s" % "・".join("%.3f" % x for x in b3))
    for ratio in (1.0, 10.0, 100.0, 1000.0):
        for N in (32, 64):
            reg = "全て" if ratio == 1.0 else "重い相の内部"
            print("    密度比 %g、N = %d、%s：d(KAf) ÷ d(KA1) = %s" % (ratio, N, reg, "・".join("%.3f" % (a / b) for a, b in zip(D[(ratio, N, "KAf")][reg], D[(ratio, N, "KA1")][reg]))))
    return res


def part_c():
    res = {}
    d64 = diffs(64, 1000.0, "P1c", "KA1", (0, 1, 2, 3))
    d128 = diffs(128, 1000.0, "P1c", "KA1", (0, 1, 2, 3))
    d32 = diffs(32, 1000.0, "P1c", "KA1", (0, 1, 2, 3))
    print("(C) N = 128：%s" % _fmt(d128))
    g = {reg: [d64[reg][k] / d128[reg][k] for k in range(3)] for reg in d64}
    g2 = {reg: [d32[reg][k] / d64[reg][k] for k in range(3)] for reg in d64}
    print("    d(64) ÷ d(128)：%s" % " ｜ ".join("%s %s" % (k, "・".join("%.2f" % x for x in v)) for k, v in g.items()))
    print("    d(32) ÷ d(64)：%s" % " ｜ ".join("%s %s" % (k, "・".join("%.2f" % x for x in v)) for k, v in g2.items()))
    res["C1"] = all(1.8 <= x <= 2.8 for x in g["重い相の内部"]) and all(2.0 <= x <= 3.4 for x in g["帯"])
    return res


def step_norm(L, form, d, tau, tmode):
    """1 ステップの行列の、質量のノルム（M⁰ → M²）での 2-ノルム（発散 0 の上）。g の写像のノルムも返す。"""
    N = L.N
    n2 = 2 * N
    Mv0 = np.concatenate(L.face_rho(L.cell_rho(d)))
    S = np.zeros((n2, n2))
    Gm = np.zeros((n2, n2))
    d1 = d
    for j in range(n2):
        e = np.zeros(n2)
        e[j] = 1.0
        pj, _ = L.stage(e, d, 1e-9)                                     # M⁰ で直交する射影
        S[:, j], d1 = L.step(form, pj, d, tau, tmode)
        ac = np.concatenate(L.rate(pj[:N], pj[N:], d, tmode))
        _, pP = L.stage(pj + 0.5 * tau * ac, d, 0.5 * tau)
        _, pb = L.stage(pj, d, 0.5 * tau)
        Gm[:, j] = 0.5 * tau * (L.Gm @ (pP - pb)) / Mv0
    Mv1 = np.concatenate(L.face_rho(L.cell_rho(d1)))
    nS = float(np.linalg.norm((np.sqrt(Mv1)[:, None] * S) / np.sqrt(Mv0)[None, :], 2))
    nG = float(np.linalg.norm((np.sqrt(Mv0)[:, None] * Gm) / np.sqrt(Mv0)[None, :], 2))
    return nS, nG, d1


def part_d():
    res = {}
    tau = T_PER / M0
    d1ok, d2ok = True, True
    for ratio in (10.0, 1000.0):
        L = Lattice(32, ratio)
        for tm in ("D1", "KA1"):
            row = []
            for form in ("P1c", "P1b", "R2", "R2c"):
                d, mx, mg, ok2 = 0.0, 0.0, 0.0, True
                for _ in range(40):
                    nS, nG, dn = step_norm(L, form, d, tau, tm)
                    mx, mg = max(mx, nS), max(mg, nG)
                    ok2 = ok2 and (nS**2 <= 1.0 + nG**2 + 1e-9)
                    d = dn
                row.append("%s %.6f" % (form, mx))
                if tm == "D1" and form == "R2":
                    d1ok = d1ok and mx <= 1.0 + 1e-9
                if tm == "D1" and form == "R2c":
                    d2ok = d2ok and ok2
                    row.append("（R2c の上界 √(1 + ‖g‖²) = %.6f）" % math.sqrt(1.0 + mg * mg))
            print("(D) 密度比 %g、輸送 %s：1 ステップのノルムの最大（40 ステップ）：%s" % (ratio, tm, "、".join(row)))
    res["D1"], res["D2"] = bool(d1ok), bool(d2ok)
    out = {}
    for ratio in (10.0, 1000.0):
        for form in ("R2c", "P1b"):
            d = diffs(32, ratio, form, "KAf", tuple(range(7)), frac=0.25)
            out[(ratio, form)] = ratios(d["重い相の内部"])
            print("(D) 密度比 %g、%s、KAf：%s" % (ratio, form, _fmt(d)))
    res["D3"] = all(3.4 <= x <= 4.6 for x in out[(10.0, "R2c")])
    return res


def main():
    parts = {"A": part_a, "B": part_b, "C": part_c, "D": part_d}
    sel = [a for a in sys.argv[1:] if a in parts] or list(parts)
    res = {}
    for name in sel:
        res.update(parts[name]())
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v else "外れ") for k_, v in res.items()))


if __name__ == "__main__":
    from _template import entry
    entry(tools, main)
