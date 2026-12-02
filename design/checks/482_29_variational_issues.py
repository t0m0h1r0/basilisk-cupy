"""#482 順 29（跳びの条件を課す射影〔変分の形〕の「残る問題」）の自己点検。2 次元・周期・静的な射影の重ね合わせと、1 次元の厳密解。ソルバーは動かさない。
幾何・係数は順 27・28 の台本（`482_27_position_order.py`）の関数を使う（平らな斜めの界面 z = x + 2y、円）。

記号：面の流束 U（u の面、v の面を並べたベクトル）。面の差 G、𝔹（面の差 → 面の流束。変分の形では対称・正定値）、K = Gᵀ𝔹G。
      射影 Π U = U − 𝔹 G K⁻¹ Gᵀ U。対角の質量 m（面の双対のセルの幾何の質量）。

行
 (E) エネルギー
   (E1) 恒等式：正定値の W・W′（対角でなくてよい）、W = LLᵀ・W′ = L′L′ᵀ、g = LᵀU・g′ = L′ᵀU′、(L + L′)ᵀŨ = g + g′ の時
        ½U′ᵀW′U′ − ½UᵀWU = Ũᵀ(W′U′ − WU) − ½Ũᵀ(W′ − W)Ũ（順 17 の恒等式の、対角でない質量への拡張）。
   (E2) 変分の形の射影 Π の、対角の質量 m のノルムでの最大の増幅 ‖Π‖²_m（1 なら、m のエネルギーは増えない）。最大にするベクトルの、帯（界面から 2h 以内）の中のエネルギーの割合。
 (P) 運動量
   (P1) 一様な流れ U₀ = (1, 0) の運動量：すべりの形（P = 𝔹⁻¹U₀）と、すべり無しの形（m U₀）の、総量の差（相対）と、帯の面での差の最大。
   (P2) 変分の形の射影が、対角の質量の運動量 Σ m ΔU をどれだけ変えるか（射影の前の場は、順 27 の (H) の場）。
 (D) 動く界面（平面。界面を 1 ステップに z で dθ·h ずつ動かす。m = N/8 ステップ、動く距離は格子に依らない）
   誤差 = (1/m) Σ_n Π_n f_n（各ステップの正しい答えは 0。Π_n U = U〔発散 0 の場〕なので、時間発展の誤差は、ステップごとの射影の誤差の和）。
   合わせた時刻：f_n と Π_n が同じ界面。ずれた時刻：f は半ステップ前（か 1/4 ステップ前）の界面、Π は今の界面。
 (S) 解き手：一般化固有値 K_var x = λ K_geo x の最大・最小、K_geo を前処理にした共役勾配法の反復の回数（相対の残差 1e-8）。
 (R) 粘性によるすべりの緩和（1 次元、界面に垂直な向き n。沿う向きの速度 u(n, t)）：静止から、沿う向きの一様な圧力の勾配 T をかける。
     ρ_k u_t = −T + (μ u_n)_n、界面で u と μ u_n が連続。w = u + β_k T t の、両側の積分の和 D(t) を、式
       D(t) = (4 / (3√π)) t^{3/2} [β] T (e_h √ν_l − e_l √ν_h) / (e_h + e_l)、e_k = √(ρ_k μ_k)、[β] = β_l − β_h
     と比べる（D ÷ t が、セルの流束の、すべりの形 −β̄ T t からの戻りの量）。

2 段の実行（道具の行を、見込みの固定より前に流す）
  1 段目 `--tools`
    (T1) この台本の射影が、順 28 の台本と同じ値を出す（geo：2 段目の `base_error`、var：6 段目の `tensor_solve`。N = 64、平面・円。1e-9）。
    (T2) (E1) の恒等式が、対角の質量（順 17 の場合）で成り立つ（丸め）。面ごとに係数 1 つの形（𝔹 = m⁻¹）の ‖Π‖²_m = 1（1e-8）。
    (T3) 𝔹⁻¹ の勘定：変分の形の射影で Σ(𝔹⁻¹ΔU) が丸め。面ごとに係数 1 つの形で Σ m ΔU が丸め。密度比 1 で P = m U₀（1e-10）。
    (T4) (R)：2 つの流体が同じ時 D = 0（1e-12）。1 相の Rayleigh の問題（壁を急に動かす）の厳密解 erfc と、数値が合う（1e-3）。
    (T5) 通し（値は出さない）：(D)・(S) を N = 32 で。

  1 段目の実行の記録（見込みの固定より前。`--tools`、約 2 秒）
    (T1) 順 28 の台本との一致（geo・var、平面・円、N = 64、相対）：最大 5.7e-14  当たり
    (T2) 恒等式（対角の質量、乱数 20 組）の食い違い（相対）最大 3.6e-16。面ごとに係数 1 つの形の ‖Π‖²_m − 1 = 4.4e-16  当たり
    (T3) 勘定：変分の形の Σ(𝔹⁻¹ΔU)（相対）7.5e-17、面ごとに係数 1 つの形の Σ m ΔU（相対）4.6e-18、密度比 1 の |𝔹⁻¹U₀ − m U₀| 最大 2.2e-16  当たり
    (T4) (R)：同じ流体で D = 1.3e-14（式 0.0e+00）。1 相の Rayleigh の問題の、erfc との差の最大 1.2e-06  当たり
    (T5) 通し（値は出さない）：有限 True、XI の戻し True  当たり

  2 段目の見込み（道具の記録のコミット fe46cf5 より後、実行より前に固定。線は動かさない）
   引数なし（E・P・S・R）
    (E1) 対角でない正定値の質量でも、恒等式の食い違いは丸め（1e-10 以下）。根拠：5 行の代数（#513 の 13 節に書く）。
    (E2a) ‖Π‖²_m、密度比 10：[1.02, 3.1]（平面・円、N = 64・128 の全て）。
    (E2b) ‖Π‖²_m、密度比 1e3：5 以上。
          根拠：Π は 𝔹⁻¹ の内積での直交射影。m 𝔹 の固有値は、帯の中で、法線の向き ≈ 1、沿う向き ≈ β̄ρ̄（密度比 r で最大 r/4 の程度）。斜めの射影のノルムは、その比で決まる。
    (E2c) 最大にするベクトルは、帯の中に在る（界面から 2h 以内の m のエネルギーの割合 0.8 以上。全ての組）。
    (P1) 平面・密度比 1e3：一様な流れの運動量の総量は、すべりの形の方が小さく、差（相対）は h に比例（格子を 2 倍にすると 1.6〜2.4 分の 1）。帯の面での差の最大は 0.3 以上。円は記録。
    (P2) 変分の形の射影は、対角の質量の運動量を、丸めより大きく変える（Σ m ΔU ÷ Σ|m ΔU| > 1e-6。平面・円）。
    (S1) 一般化固有値の最大：密度比 1e3 で [20, 400]、密度比 10 で [1.2, 4]。
    (S2) 最小：[0.2, 1.05]。
    (S3) K_geo で前処理した共役勾配法の反復の回数：密度比 10 で 25 以下、1e3 で 200 以下、N = 128 → 256 で 1.5 倍以下。確からしさは中の下（見積もりは ½√κ ln(2/ε) ≈ 150）。
    (R1) 3 つの組とも、D の数値と式の比が 1 ± 0.02。根拠：2 層の拡散の相似の解（i²erfc）。
   `--dyn`（D。密度比 1e3、N = 64・128・256、読むのは 128 → 256）
    (D1) geo、合わせた時刻：次数 [0.7, 1.3]。
    (D2) var、合わせた時刻：次数 1.7 以上。根拠：誤差は、ステップごとの静的な誤差の和（Π_n は発散 0 の場を変えない）。
    (D3) var、時刻のずれ（力を作る界面が半ステップ前）と、合わせた時刻との差：次数 [0.7, 1.3]（h の 1 次。ずれは、界面の位置のずれ dθ·h/2 に比例）。
    (D4) 同、N = 128 で、ずれ 1/2 の差 ÷ ずれ 1/4 の差 が [1.6, 2.4]（ずれに比例）。
    D3・D4 が当たりなら：跳びを持つ力（前の段の圧力の勾配など）と、射影の係数は、同じ時刻の界面で作る必要がある（ずれると、Δt に比例する誤差）。

  2 段目の実行の記録（b05cce8 の後。引数なし：約 70 秒、`--dyn`：約 129 秒）
    (E1) 恒等式（対角でない正定値の質量、乱数 50 組）の食い違い（相対）最大 4.7e-16
    (E2) 平面 θ=0.3、密度比 10：‖Π‖²_m = 1.163（N = 64）・1.163（N = 128）。最大にするベクトルの帯の中の割合 0.99・0.99
    (E2) 平面 θ=0.3、密度比 1000：‖Π‖²_m = 29.410（N = 64）・29.410（N = 128）。最大にするベクトルの帯の中の割合 0.96・0.96
    (E2) 円、密度比 10：‖Π‖²_m = 1.322（N = 64）・1.283（N = 128）。最大にするベクトルの帯の中の割合 0.99・0.97
    (E2) 円、密度比 1000：‖Π‖²_m = 57.104（N = 64）・49.301（N = 128）。最大にするベクトルの帯の中の割合 0.94・0.91
    (P1) 平面 θ=0.3、密度比 1e3：一様な流れ (1, 0) の運動量、すべりの形 − すべり無しの形：総量（相対）-6.453e-02・-3.226e-02・-1.613e-02 ｜ 帯の面での差の最大（相対）0.99・0.99・0.99 ｜ 誘われる y の成分（相対）3.1e-02・1.6e-02・7.8e-03
    (P1) 円、密度比 1e3：一様な流れ (1, 0) の運動量、すべりの形 − すべり無しの形：総量（相対）-2.910e-02・-1.622e-02・-8.016e-03 ｜ 帯の面での差の最大（相対）1.00・1.00・1.00 ｜ 誘われる y の成分（相対）2.0e-02・1.1e-02・5.3e-03
    (P2) 平面 θ=0.3、密度比 1e3、N = 128：変分の形の射影による Σ m ΔU ÷ Σ|m ΔU|：x 1.14e-02、y 3.28e-03
    (P2) 円、密度比 1e3、N = 128：変分の形の射影による Σ m ΔU ÷ Σ|m ΔU|：x 3.10e-03、y 1.50e-03
    (S) 平面 θ=0.3、密度比 10：λ_max 1.88・1.88、λ_min 0.849・0.848（N = 64・128）｜ 反復の回数（K_geo で前処理）11・10・10 ｜（対角で前処理）215・427・844
    (S) 平面 θ=0.3、密度比 1000：λ_max 57.41・57.45、λ_min 0.947・0.947（N = 64・128）｜ 反復の回数（K_geo で前処理）21・21・21 ｜（対角で前処理）220・427・828
    (S) 円、密度比 10：λ_max 2.18・2.23、λ_min 0.833・0.780（N = 64・128）｜ 反復の回数（K_geo で前処理）13・15・15 ｜（対角で前処理）263・535・1078
    (S) 円、密度比 1000：λ_max 165.34・114.49、λ_min 0.901・0.891（N = 64・128）｜ 反復の回数（K_geo で前処理）83・104・115 ｜（対角で前処理）322・556・1104
    (R) ρ = 1・0.1、μ = 0.01・0.01、t = 6.40e-02：D（数値）2.370212e-02、D（式）2.370215e-02、比 − 1 = -1.42e-06
    (R) ρ = 1・0.001、μ = 0.01・0.01、t = 6.40e-04：D（数値）3.725954e-02、D（式）3.726008e-02、比 − 1 = -1.44e-05
    (R) ρ = 1・0.001、μ = 0.01・0.00018、t = 3.56e-02：D（数値）2.126441e+00、D（式）2.126442e+00、比 − 1 = -4.63e-07
    まとめ：(E1) 当たり  (E2a) 当たり  (E2b) 当たり  (E2c) 当たり  (P1) 当たり  (P2) 当たり  (S1) 当たり  (S2) 当たり  (S3) 当たり  (R1) 当たり
    (D) 密度比 1000、geo、合わせた時刻：内部の誤差 1.33e-01・6.49e-02・3.17e-02（次数 1.04・1.04）
    (D) 密度比 1000、var、合わせた時刻：内部の誤差 1.28e-01・3.85e-02・9.78e-03（次数 1.73・1.97）
    (D) 密度比 1000、var、時刻のずれ（半ステップ）− 合わせた時刻：内部の差 1.29e-02・6.45e-03・3.24e-03（次数 1.00・0.99）。N = 128 で、ずれ 1/2 ÷ ずれ 1/4 = 2.00
    まとめ：(D1) 当たり  (D2) 当たり  (D3) 当たり  (D4) 当たり
    見込み 14 の全てが当たり。

3 段目（粘性の層が格子で解像されるかどうかでの切り替わり。1 次元）
  (R2) 粗い格子（幅 h）の「面ごとに速度 1 つ・すべり無し」の形（密度は算術平均、粘度は抵抗の形）で、静止から沿う向きの一様な圧力の勾配をかける。
       帯を横切る流束の和 Σ u_i h の、厳密な値との差 Δ（内部に届く、沿う向きの流束の 0 次のモーメントの誤差）を、h を変えて読む。時刻と流体は固定
       （ρ = 1・0.1、μ = 0.01・0.01、t = 0.064。粘性の層の厚さ √(νt) は、重い相 0.0253、軽い相 0.08）。界面はセルの中（重い相の割合 a = 0.3・0.7）。
  道具の行 `--tools2`
    (T6) 2 つの流体が同じ時、Δ = 0（1e-12）。
    (T7) 界面がセルの面にそろう時（a = 1）、Δ の次数が 1.7 以上（h = 0.01 → 0.005 → 0.0025）。
    (T8) 通し（値は出さない）。
  道具の行の記録（見込みの固定より前。1 秒未満）
    (T6) (R2)：2 つの流体が同じ時、Δ = 3.6e-14  当たり
    (T7) (R2)：界面がセルの面にそろう時（a = 1）、Δ = 2.18e-04・5.48e-05・1.37e-05（次数 1.99・2.00）  当たり
    (T8) 通し（値は出さない）：有限 True  当たり

  3 段目（`--regime`）の見込み（道具の記録のコミット a801c08 より後、実行より前に固定）
    h = 0.32・0.16・0.08・0.04・0.02・0.01・0.005・0.0025、a = 0.3 と 0.7 の両方。
    (R2a) 粗い側（h = 0.32 → 0.16：粘性の層が 1 セルより薄い）：Δ の次数が [0.7, 1.3]、かつ、h = 0.32 での Δ ÷ [T t h (β̄ − 1/ρ̄)] が 0.5 以上
          （すべり無しの形は、切れたセルの流束を、すべりの分だけ誤る。誤差は h の 1 次）。
    (R2b) 細かい側（最後の 2 組：h = 0.01 → 0.005 → 0.0025：粘性の層が数セル以上）：Δ の次数が 1.6 以上（層が解像されると、すべり無しの形は 2 次に戻る）。
    読み：両方当たり → 「面ごとに密度 1 つの形の 1 次」は、粘性の層が格子より薄い範囲（√(νΔt) や √(νt) が h より小さい）の話で、層が解像される極限では、沿う向きの経路の 1 次は消える。
          R2b が外れ → 層が解像されても 1 次が残る（すべり無しの形そのものに、別の 1 次が在る）。

  3 段目の実行の記録（43c397a の後。約 1 秒）
    (R2) 粘性の層の厚さ √(νt)：重い相 0.0253、軽い相 0.0800
      a = 0.3：h = 0.32・0.16・0.08・0.04・0.02・0.01・0.005・0.0025
         Δ ÷ [T t h (β̄ − 1/ρ̄)] = 0.786・0.637・0.458・0.268・0.123・0.056・0.027・0.013
         Δ の次数（隣り合う h の組）= 1.30・1.48・1.77・2.12・2.13・2.07・2.04
      a = 0.7：h = 0.32・0.16・0.08・0.04・0.02・0.01・0.005・0.0025
         Δ ÷ [T t h (β̄ − 1/ρ̄)] = 0.601・0.374・0.217・0.191・0.149・0.088・0.047・0.024
         Δ の次数（隣り合う h の組）= 1.69・1.79・1.18・1.36・1.76・1.90・1.95
    まとめ：(R2a) 外れ  (R2b) 当たり
    (R2a) の外れの中身：規格化した Δ は h = 0.32 で 0.786・0.601（線 0.5 以上の中）。次数は 1.30（線の端）と 1.69（線の外）。
          h = 0.32 でも、軽い相の層の厚さは 1/4 セルあり、1 次の域（層が格子よりずっと薄い）まで届いていない。粗い側の見込み（1 次）は、この範囲では確かめられていない。

4 段目（順 33：内積が違う組の、増幅の上界）
  主張【証】：内積 W で直交な射影 P の、内積 M でのノルムは ‖P‖²_M ≤ (κ + 1)² / (4κ)、κ = κ(M⁻¹W)。
    導出：W で直交な 2 つのベクトル x・y の、M での角度の余弦は (κ − 1)/(κ + 1) 以下（Wielandt の不等式）。射影の値域と核は W で直交なので、M での角度 θ は cos θ ≤ (κ − 1)/(κ + 1)。
          斜めの射影のノルムは 1/sin θ。よって ‖P‖²_M ≤ 1/(1 − cos²θ) = (κ + 1)²/(4κ)。B の上界 ‖P‖²_M ≤ κ（#422 の記録 9）は正しく、これはその約 1/4（κ が大きい時）。
  道具の行 `--bound-tools`
    (T9) 面ごとに係数 1 つの形（𝔹 = m⁻¹）で κ = 1、‖Π‖²_m = 1。
    (T10) 乱数の密な例 200 組（8 次元、W・M は乱数の正定値、W で直交な 3 次元への射影）で、‖P‖²_M が上界を超えない。
  道具の行の記録（見込みの固定より前。1 秒未満）
    (T9) 面ごとに係数 1 つの形（𝔹 = m⁻¹）：κ − 1 = 4.4e-16、‖Π‖²_m − 1 = 4.4e-16  当たり
    (T10) 乱数の密な例 200 組：‖P‖²_M ÷ [(κ + 1)² / (4κ)] の最大 0.423196（1 以下なら、上界は破れていない）  当たり
  読む行（`--bound`）の見込み（この記録より後、実行より前に固定）：変分の形、平面 θ = 0.3 と円、密度比 10・1e3、N = 32・64
    (B1) 観測の ‖Π‖²_m が (κ + 1)²/(4κ) を超えない（κ は、その作用素の m𝔹 の固有値から。超えたら、導出か台本の誤り）。
    (B2) κ が、見積もり (1 + r)²/(4r)（β̄ρ̄ の、体積の割合 1/2 での値。r = 10 で 3.025、1e3 で 250.25）の 0.5〜2 倍の中。
    (B3) 観測が、上界 (κ + 1)²/(4κ) の 0.3 倍以上（上界が、桁としてゆるくない）。

  読む行の実行の記録（ca86c6b の後。約 165 秒）
    (B) 平面 θ=0.3、密度比 10、N = 32：m𝔹 の固有値 [0.8329, 2.297]、κ = 2.758（見積もり (1 + r)²/(4r) = 3.025）｜ 上界 κ = 2.76、(κ + 1)²/(4κ) = 1.280 ｜ 観測 ‖Π‖²_m = 1.163
    (B) 平面 θ=0.3、密度比 10、N = 64：m𝔹 の固有値 [0.8329, 2.297]、κ = 2.758（見積もり (1 + r)²/(4r) = 3.025）｜ 上界 κ = 2.76、(κ + 1)²/(4κ) = 1.280 ｜ 観測 ‖Π‖²_m = 1.163
    (B) 平面 θ=0.3、密度比 1000、N = 32：m𝔹 の固有値 [0.9293, 148.755]、κ = 160.065（見積もり (1 + r)²/(4r) = 250.500）｜ 上界 κ = 160.07、(κ + 1)²/(4κ) = 40.518 ｜ 観測 ‖Π‖²_m = 29.410
    (B) 平面 θ=0.3、密度比 1000、N = 64：m𝔹 の固有値 [0.9293, 148.755]、κ = 160.065（見積もり (1 + r)²/(4r) = 250.500）｜ 上界 κ = 160.07、(κ + 1)²/(4κ) = 40.518 ｜ 観測 ‖Π‖²_m = 29.410
    (B) 円、密度比 10、N = 32：m𝔹 の固有値 [0.7834, 2.987]、κ = 3.812（見積もり (1 + r)²/(4r) = 3.025）｜ 上界 κ = 3.81、(κ + 1)²/(4κ) = 1.519 ｜ 観測 ‖Π‖²_m = 1.307
    (B) 円、密度比 10、N = 64：m𝔹 の固有値 [0.8104, 3.006]、κ = 3.709（見積もり (1 + r)²/(4r) = 3.025）｜ 上界 κ = 3.71、(κ + 1)²/(4κ) = 1.495 ｜ 観測 ‖Π‖²_m = 1.322
    (B) 円、密度比 1000、N = 32：m𝔹 の固有値 [0.8859, 245.667]、κ = 277.322（見積もり (1 + r)²/(4r) = 250.500）｜ 上界 κ = 277.32、(κ + 1)²/(4κ) = 69.832 ｜ 観測 ‖Π‖²_m = 54.601
    (B) 円、密度比 1000、N = 64：m𝔹 の固有値 [0.8672, 248.143]、κ = 286.158（見積もり (1 + r)²/(4r) = 250.500）｜ 上界 κ = 286.16、(κ + 1)²/(4κ) = 72.040 ｜ 観測 ‖Π‖²_m = 57.104
    まとめ：(B1) 当たり  (B2) 当たり  (B3) 当たり
    見込み 3 の全てが当たり。観測 ÷ 上界 (κ + 1)²/(4κ) は 0.73〜0.91。
    手順の記録：この段は、道具の行の記録と見込みを、1 つのコミット（ca86c6b）に入れた（道具の行は見込みを書く前に流したが、別のコミットとしての証拠は無い）。
    書き誤りの記録：(B2) の見込みの文の「1e3 で 250.25」は、D の計算の書き誤りで、(1 + r)²/(4r) = 250.5（台本の出す値）。線（0.5〜2 倍）の当たり外れは変わらない。
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import scipy.sparse.linalg as spl  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("p27", os.path.join(_here, "482_27_position_order.py"))
P27 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P27)
DELTAS = P27.DELTAS


# ----------------------------------------------------------- 作用素 -----------------------------------------------------------
def face_density(n, ratio, geo):
    """面の双対のセルの幾何の質量（geo の外で呼ぶ時は、geo.enter の中で）。"""
    if geo.name == "plane":
        return P27.dens(n, ratio, "geo")
    return [1.0 / ratio + (1.0 - 1.0 / ratio) * f for f in P27.circle_fraction(n)]


def build(n, ratio, geo, form, f_geo=None):
    """戻り値：dict（G、B、K〔自由度 0 を除いた物〕、Gr、m、F、dist）。f_geo：射影の前の場を作る界面（省くと geo と同じ）。"""
    geo.enter(n)
    try:
        ru, rv = face_density(n, ratio, geo)
        if form == "geo":
            M = None
        else:
            M = P27.corner_tensors(n, ratio, geo, form)
        F = geo.faceF(n, ratio) if f_geo is None else None
        dist = geo.dist(n)
    finally:
        geo.leave()
    if f_geo is not None:
        f_geo.enter(n)
        try:
            F = f_geo.faceF(n, ratio)
        finally:
            f_geo.leave()
    if form == "geo":
        Gx, Gy = P27.tensor_operators(n, _unit_tensors(n))[:2]
        B = sp.diags(np.concatenate([1.0 / ru.ravel(), 1.0 / rv.ravel()])).tocsr()
    else:
        Gx, Gy, Pxx, Pxy, Pyx, Pyy = P27.tensor_operators(n, M)
        B = sp.bmat([[Pxx, Pxy], [Pyx, Pyy]]).tocsr()
    G = sp.vstack([Gx, Gy]).tocsr()
    Gr = G[:, 1:].tocsr()
    K = (Gr.T @ B @ Gr).tocsc()
    return dict(n=n, G=G, Gr=Gr, B=B, K=K, m=np.concatenate([ru.ravel(), rv.ravel()]), F=np.concatenate([F[0].ravel(), F[1].ravel()]), dist=dist)


def _unit_tensors(n):
    one, zero = np.ones((n, n)), np.zeros((n, n))
    return [[(one, zero, zero, one)] * 2] * 2


def projector(op):
    lu = spl.splu(op["K"])
    Gr, B = op["Gr"], op["B"]

    def proj(U):
        return U - B @ (Gr @ lu.solve(Gr.T @ U))

    def proj_t(V):
        return V - Gr @ lu.solve(Gr.T @ (B.T @ V))
    return proj, proj_t, lu


def imax(vec, op, d):
    n = op["n"]
    eu, ev = vec[: n * n].reshape(n, n), vec[n * n:].reshape(n, n)
    return float(max(np.abs(eu)[op["dist"][0] >= d].max(), np.abs(ev)[op["dist"][1] >= d].max()))


# ----------------------------------------------------------- (E) -----------------------------------------------------------
def identity_defect(rng, diagonal):
    k = 6
    def spd():
        if diagonal:
            return np.diag(rng.uniform(0.01, 10.0, k))
        a = rng.standard_normal((k, k))
        return a @ a.T + 0.05 * np.eye(k)
    W, W2 = spd(), spd()
    L, L2 = np.linalg.cholesky(W), np.linalg.cholesky(W2)
    U, U2 = rng.standard_normal(k), rng.standard_normal(k)
    Ut = np.linalg.solve((L + L2).T, L.T @ U + L2.T @ U2)
    lhs = 0.5 * U2 @ W2 @ U2 - 0.5 * U @ W @ U
    rhs = Ut @ (W2 @ U2 - W @ U) - 0.5 * Ut @ (W2 - W) @ Ut
    return float(abs(lhs - rhs) / (abs(lhs) + abs(0.5 * U @ W @ U)))


def proj_norm(op):
    """‖Π‖²_m と、最大にするベクトルの、帯（界面から 2h 以内）の中の m のエネルギーの割合。"""
    proj, proj_t, _ = projector(op)
    m = op["m"]
    sm = np.sqrt(m)
    nn = m.size
    A = spl.LinearOperator((nn, nn), matvec=lambda x: (proj_t(m * proj(x / sm))) / sm, dtype=float)
    val, vec = spl.eigsh(A, k=1, which="LA", tol=1e-6, maxiter=4000)
    x = vec[:, 0] / sm
    h = 1.0 / op["n"]
    near = np.concatenate([(op["dist"][0] < 2.0 * h).ravel(), (op["dist"][1] < 2.0 * h).ravel()])
    return float(val[0]), float((m * x * x)[near].sum() / (m * x * x).sum())


# ----------------------------------------------------------- (P) -----------------------------------------------------------
def uniform_momentum(op):
    n = op["n"]
    U0 = np.concatenate([np.ones(n * n), np.zeros(n * n)])
    P = spl.spsolve(op["B"].tocsc(), U0)
    m = op["m"]
    px, mx = P[: n * n], m[: n * n]
    h = 1.0 / n
    near = (op["dist"][0] < 2.0 * h).ravel()
    return float((px.sum() - mx.sum()) / mx.sum()), float(np.max(np.abs(px - mx)[near] / mx[near])), float(abs(P[n * n:]).sum() / mx.sum())


def diag_momentum_change(op):
    proj = projector(op)[0]
    n = op["n"]
    dU = proj(op["F"]) - op["F"]
    md = op["m"] * dU
    return float(abs(md[: n * n].sum()) / np.abs(md[: n * n]).sum()), float(abs(md[n * n:].sum()) / np.abs(md[n * n:]).sum())


# ----------------------------------------------------------- (D) -----------------------------------------------------------
DTHETA = 0.37


def dynamic(n, ratio, form, offset):
    """(1/m) Σ_n Π_n f_n。offset：f を作る界面の、今の界面からの遅れ（ステップの割合。0 = 合わせた時刻）。内部は、初めの界面から 1/16 + 0.03 以上。"""
    msteps = n // 8
    acc = None
    op0 = None
    for k in range(1, msteps + 1):
        geo = P27.PlaneGeo(k * DTHETA)
        fgeo = None if offset == 0.0 else P27.PlaneGeo((k - offset) * DTHETA)
        op = build(n, ratio, geo, form, fgeo)
        e = projector(op)[0](op["F"])
        acc = e if acc is None else acc + e
        if op0 is None:
            g0 = P27.PlaneGeo(0.0)
            g0.enter(n)
            try:
                op0 = dict(n=n, dist=g0.dist(n))
            finally:
                g0.leave()
    return acc / msteps, op0


DMASK = DELTAS[1] + 0.03


# ----------------------------------------------------------- (S) -----------------------------------------------------------
def pcg_count(K, b, msolve, tol=1e-8, maxit=3000):
    x = np.zeros_like(b)
    r = b.copy()
    z = msolve(r)
    p = z.copy()
    rz = r @ z
    b0 = np.linalg.norm(b)
    for it in range(1, maxit + 1):
        Ap = K @ p
        al = rz / (p @ Ap)
        x += al * p
        r -= al * Ap
        if np.linalg.norm(r) <= tol * b0:
            return it
        z = msolve(r)
        rz2 = r @ z
        p = z + (rz2 / rz) * p
        rz = rz2
    return maxit


def solver_rows(n, ratio, geo, eig=True):
    ov, og = build(n, ratio, geo, "var"), build(n, ratio, geo, "geo")
    lug = spl.splu(og["K"])
    b = ov["Gr"].T @ ov["F"]
    its = pcg_count(ov["K"], b, lug.solve)
    its0 = pcg_count(ov["K"], b, lambda r: r / ov["K"].diagonal())
    if not eig:
        return None, None, its, its0
    lmax = float(spl.eigsh(ov["K"], k=1, M=og["K"], which="LM", tol=1e-5)[0][0])
    lmin = 1.0 / float(spl.eigsh(og["K"], k=1, M=ov["K"], which="LM", tol=1e-5)[0][0])
    return lmax, lmin, its, its0


# ----------------------------------------------------------- (R) -----------------------------------------------------------
def slip_relax(rho_h, rho_l, mu_h, mu_l, t_end, npts=4000, nsteps=4000, half=1.0, T=1.0):
    """1 次元：n ∈ [−half, half]、界面は n = 0（セルの面の上）。n < 0 が重い相。後退の 2 次（BDF2。初めの 1 歩は後退 Euler）。戻り値：D の数値と式。"""
    dx = 2.0 * half / npts
    xc = -half + (np.arange(npts) + 0.5) * dx
    rho = np.where(xc < 0.0, rho_h, rho_l)
    mu = np.where(xc < 0.0, mu_h, mu_l)
    muf = 2.0 * mu[:-1] * mu[1:] / (mu[:-1] + mu[1:])            # 面の粘度（界面の面では調和平均 = 抵抗の形）
    main = np.zeros(npts)
    main[:-1] += muf
    main[1:] += muf
    A = sp.diags([-muf, main, -muf], [-1, 0, 1]) / dx**2          # −(μ u_n)_n（端は流束 0：遠方で u_n = 0）
    dt = t_end / nsteps
    R = sp.diags(rho)
    u0 = np.zeros(npts)
    u1 = spl.spsolve((R / dt + A).tocsc(), R @ u0 / dt - T)
    lu = spl.splu((1.5 * R / dt + A).tocsc())
    for _ in range(nsteps - 1):
        u2 = lu.solve(R @ (2.0 * u1 - 0.5 * u0) / dt - T)
        u0, u1 = u1, u2
    w = u1 + T * t_end / rho
    D_num = float(w.sum() * dx)
    nu_h, nu_l = mu_h / rho_h, mu_l / rho_l
    e_h, e_l = math.sqrt(rho_h * mu_h), math.sqrt(rho_l * mu_l)
    D_formula = 4.0 / (3.0 * math.sqrt(math.pi)) * t_end**1.5 * (1.0 / rho_l - 1.0 / rho_h) * T * (e_h * math.sqrt(nu_l) - e_l * math.sqrt(nu_h)) / (e_h + e_l)
    return D_num, D_formula


def rayleigh_check():
    """1 相の Rayleigh の問題：u(0, t) = 1（壁）、u = erfc(x / (2√(νt)))。同じ離散（BDF2、セルの中心）で確かめる。"""
    npts, nsteps, t_end, nu, half = 2000, 2000, 0.01, 0.7, 1.0
    dx = half / npts
    xc = (np.arange(npts) + 0.5) * dx
    main = 2.0 * np.ones(npts)
    main[0] = 3.0                                                # 壁（x = 0）の Dirichlet：ゴーストの値 2 − u_0
    main[-1] = 1.0
    A = nu * sp.diags([-np.ones(npts - 1), main, -np.ones(npts - 1)], [-1, 0, 1]) / dx**2
    rhs_w = np.zeros(npts)
    rhs_w[0] = 2.0 * nu / dx**2
    dt = t_end / nsteps
    eye = sp.identity(npts)
    u0 = np.zeros(npts)
    u1 = spl.spsolve((eye / dt + A).tocsc(), u0 / dt + rhs_w)
    lu = spl.splu((1.5 * eye / dt + A).tocsc())
    for _ in range(nsteps - 1):
        u2 = lu.solve((2.0 * u1 - 0.5 * u0) / dt + rhs_w)
        u0, u1 = u1, u2
    exact = np.array([math.erfc(x / (2.0 * math.sqrt(nu * t_end))) for x in xc])
    return float(np.abs(u1 - exact).max())


# ----------------------------------------------------------- 実行 -----------------------------------------------------------
def tools():
    ok = {}
    n = 64
    d1 = []
    for geo in (P27.PlaneGeo(0.0), P27.CircleGeo()):
        for form in ("geo", "var"):
            op = build(n, 1e3, geo, form)
            mine = [imax(projector(op)[0](op["F"]), op, d) for d in DELTAS]
            if form == "var":
                ref = P27.tensor_solve(n, 1e3, geo, "var")
            else:
                ref = P27.base_error(n, 1e3, "geo") if geo.name == "plane" else P27.circle_error(n, 1e3, "geo", "both")[0]
            d1.append(float(np.max(np.abs(np.array(mine) - np.array(ref)) / np.array(ref))))
    ok["T1"] = max(d1) <= 1e-9
    print("(T1) 順 28 の台本との一致（geo・var、平面・円、N = 64、相対）：最大 %.1e  %s" % (max(d1), "当たり" if ok["T1"] else "外れ"))
    rng = np.random.default_rng(3)
    dd = max(identity_defect(rng, True) for _ in range(20))
    opg = build(n, 1e3, P27.PlaneGeo(0.3), "geo")
    nrm, _ = proj_norm(opg)
    ok["T2"] = dd <= 1e-11 and abs(nrm - 1.0) <= 1e-8
    print("(T2) 恒等式（対角の質量、乱数 20 組）の食い違い（相対）最大 %.1e。面ごとに係数 1 つの形の ‖Π‖²_m − 1 = %.1e  %s" % (dd, nrm - 1.0, "当たり" if ok["T2"] else "外れ"))
    opv = build(n, 1e3, P27.PlaneGeo(0.3), "var")
    dU = projector(opv)[0](opv["F"]) - opv["F"]
    Pm = spl.spsolve(opv["B"].tocsc(), dU)
    c1 = float(max(abs(Pm[: n * n].sum()), abs(Pm[n * n:].sum())) / np.abs(Pm).sum())
    c2 = max(diag_momentum_change(opg))
    op1 = build(n, 1.0, P27.PlaneGeo(0.3), "var")
    P1 = spl.spsolve(op1["B"].tocsc(), np.concatenate([np.ones(n * n), np.zeros(n * n)]))
    c3 = float(np.abs(P1 - np.concatenate([op1["m"][: n * n], np.zeros(n * n)])).max())
    ok["T3"] = c1 <= 1e-10 and c2 <= 1e-10 and c3 <= 1e-10
    print("(T3) 勘定：変分の形の Σ(𝔹⁻¹ΔU)（相対）%.1e、面ごとに係数 1 つの形の Σ m ΔU（相対）%.1e、密度比 1 の |𝔹⁻¹U₀ − m U₀| 最大 %.1e  %s" % (c1, c2, c3, "当たり" if ok["T3"] else "外れ"))
    dn, df = slip_relax(1.0, 1.0, 0.01, 0.01, 0.05)
    ray = rayleigh_check()
    ok["T4"] = abs(dn) <= 1e-12 and df == 0.0 and ray <= 1e-3
    print("(T4) (R)：同じ流体で D = %.1e（式 %.1e）。1 相の Rayleigh の問題の、erfc との差の最大 %.1e  %s" % (dn, df, ray, "当たり" if ok["T4"] else "外れ"))
    fin = all(np.isfinite(imax(*dynamic(32, 1e3, f_, o_), DMASK)) for f_ in ("geo", "var") for o_ in (0.0, 0.5)) and all(np.isfinite(v) for v in solver_rows(32, 1e3, P27.PlaneGeo(0.3)))
    ok["T5"] = bool(fin) and P27.XI == (0.25, 0.75)
    print("(T5) 通し（値は出さない）：有限 %s、XI の戻し %s  %s" % (fin, P27.XI == (0.25, 0.75), "当たり" if ok["T5"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in ok.items()))


def coarse_tangential(rho_h, rho_l, mu_h, mu_l, t_end, h, a, half=1.28, nsteps=4000, T=1.0):
    """(R2) 粗い格子の「面ごとに速度 1 つ・すべり無し」の形（界面に垂直な向きの 1 次元。沿う向きの速度）。
    セル i = [(i − a)h, (i − a + 1)h]。セル 0 が界面（n = 0）を含み、重い相（n < 0）の割合は a。密度は割合での算術平均、セルの中心の間の粘度は抵抗の形（線分の上の 1/μ の和）。
    戻り値：帯を横切る流束の和 Σ u_i h の、厳密な値（−T t ∫β dn + D(t)）からの差 Δ と、Δ ÷ [T t h (β̄ − 1/ρ̄)]。"""
    M = int(round(half / h))
    idx = np.arange(-M, M + 1)
    cen = (idx - a + 0.5) * h
    rho = np.where(idx < 0, rho_h, rho_l).astype(float)
    rho[M] = a * rho_h + (1.0 - a) * rho_l
    res = np.empty(idx.size - 1)                                 # 中心 i と i + 1 の間の抵抗 ∫ dn / μ
    for k in range(idx.size - 1):
        x0, x1 = cen[k], cen[k + 1]
        lh = min(max(0.0 - x0, 0.0), x1 - x0)                    # 線分の内、n < 0 の長さ
        res[k] = lh / mu_h + (x1 - x0 - lh) / mu_l
    cond = 1.0 / res
    main = np.zeros(idx.size)
    main[:-1] += cond
    main[1:] += cond
    A = sp.diags([-cond, main, -cond], [-1, 0, 1]) / h
    dt = t_end / nsteps
    R = sp.diags(rho)
    u0 = np.zeros(idx.size)
    u1 = spl.spsolve((R / dt + A).tocsc(), R @ u0 / dt - T)
    lu = spl.splu((1.5 * R / dt + A).tocsc())
    for _ in range(nsteps - 1):
        u2 = lu.solve(R @ (2.0 * u1 - 0.5 * u0) / dt - T)
        u0, u1 = u1, u2
    len_h, len_l = (M + a) * h, (M + 1 - a) * h
    nu_h, nu_l = mu_h / rho_h, mu_l / rho_l
    e_h, e_l = math.sqrt(rho_h * mu_h), math.sqrt(rho_l * mu_l)
    D = 4.0 / (3.0 * math.sqrt(math.pi)) * t_end**1.5 * (1.0 / rho_l - 1.0 / rho_h) * T * (e_h * math.sqrt(nu_l) - e_l * math.sqrt(nu_h)) / (e_h + e_l)
    exact = -T * t_end * (len_h / rho_h + len_l / rho_l) + D
    delta = float(u1.sum() * h - exact)
    beta_bar = a / rho_h + (1.0 - a) / rho_l
    scale = T * t_end * h * (beta_bar - 1.0 / rho[M])
    return delta, (delta / scale if scale != 0.0 else 0.0)


HS = (0.32, 0.16, 0.08, 0.04, 0.02, 0.01, 0.005, 0.0025)
REGIME = dict(rho_h=1.0, rho_l=0.1, mu_h=0.01, mu_l=0.01, t_end=0.064)


def tools2():
    ok = {}
    d0 = max(abs(coarse_tangential(1.0, 1.0, 0.01, 0.01, 0.064, h_, 0.3)[0]) for h_ in (0.16, 0.02))
    ok["T6"] = d0 <= 1e-12
    print("(T6) (R2)：2 つの流体が同じ時、Δ = %.1e  %s" % (d0, "当たり" if ok["T6"] else "外れ"))
    al = [abs(coarse_tangential(h=h_, a=1.0, **REGIME)[0]) for h_ in (0.01, 0.005, 0.0025)]
    oal = [math.log2(al[i] / al[i + 1]) for i in (0, 1)]
    ok["T7"] = all(o >= 1.7 for o in oal)
    print("(T7) (R2)：界面がセルの面にそろう時（a = 1）、Δ = %s（次数 %s）  %s" % ("・".join("%.2e" % x for x in al), "・".join("%.2f" % x for x in oal), "当たり" if ok["T7"] else "外れ"))
    fin = all(np.isfinite(coarse_tangential(h=h_, a=a_, **REGIME)[1]) for h_ in (0.32, 0.04) for a_ in (0.3, 0.7))
    ok["T8"] = bool(fin)
    print("(T8) 通し（値は出さない）：有限 %s  %s" % (fin, "当たり" if ok["T8"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in ok.items()))


def regime():
    hit = {}
    nu_h, nu_l = REGIME["mu_h"] / REGIME["rho_h"], REGIME["mu_l"] / REGIME["rho_l"]
    bl_h, bl_l = math.sqrt(nu_h * REGIME["t_end"]), math.sqrt(nu_l * REGIME["t_end"])
    print("(R2) 粘性の層の厚さ √(νt)：重い相 %.4f、軽い相 %.4f" % (bl_h, bl_l))
    oo = {}
    for a in (0.3, 0.7):
        vals = [coarse_tangential(h=h_, a=a, **REGIME) for h_ in HS]
        ords = [math.log2(abs(vals[i][0]) / abs(vals[i + 1][0])) for i in range(len(HS) - 1)]
        oo[a] = (vals, ords)
        print("  a = %.1f：h = %s" % (a, "・".join("%g" % h_ for h_ in HS)))
        print("     Δ ÷ [T t h (β̄ − 1/ρ̄)] = %s" % "・".join("%.3f" % v[1] for v in vals))
        print("     Δ の次数（隣り合う h の組）= %s" % "・".join("%.2f" % o for o in ords), flush=True)
    hit["R2a"] = all(0.7 <= oo[a][1][0] <= 1.3 and oo[a][0][0][1] >= 0.5 for a in oo)
    hit["R2b"] = all(o >= 1.6 for a in oo for o in oo[a][1][-2:])
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in hit.items()))


def kappa_of(op):
    """κ(m 𝔹)：m^{1/2} 𝔹 m^{1/2} の固有値の最大 ÷ 最小（密な行列で）。"""
    sm = np.sqrt(op["m"])
    S = (op["B"].toarray() * sm[None, :]) * sm[:, None]
    ev = np.linalg.eigvalsh(0.5 * (S + S.T))
    return float(ev[-1] / ev[0]), float(ev[0]), float(ev[-1])


def bound_tools():
    ok = {}
    op = build(32, 1e3, P27.PlaneGeo(0.3), "geo")
    k, lo, hi = kappa_of(op)
    ok["T9"] = abs(k - 1.0) <= 1e-10 and abs(proj_norm(op)[0] - 1.0) <= 1e-8
    print("(T9) 面ごとに係数 1 つの形（𝔹 = m⁻¹）：κ − 1 = %.1e、‖Π‖²_m − 1 = %.1e  %s" % (k - 1.0, proj_norm(op)[0] - 1.0, "当たり" if ok["T9"] else "外れ"))
    rng = np.random.default_rng(2)
    worst = 0.0
    for _ in range(200):                                         # 小さい密な例：W で直交な射影の、M でのノルム² ≤ (κ + 1)² / (4κ)
        nn, kk = 8, 3
        a = rng.standard_normal((nn, nn)); W = a @ a.T + 0.1 * np.eye(nn)
        a = rng.standard_normal((nn, nn)); M = a @ a.T + 0.1 * np.eye(nn)
        V = rng.standard_normal((nn, kk))
        P = V @ np.linalg.solve(V.T @ W @ V, V.T @ W)            # W で直交な、span(V) への射影
        Lm = np.linalg.cholesky(M)
        nrm2 = np.linalg.norm(Lm.T @ P @ np.linalg.inv(Lm.T), 2) ** 2
        ev = np.linalg.eigvals(np.linalg.solve(M, W)).real
        kap = ev.max() / ev.min()
        worst = max(worst, nrm2 / ((kap + 1.0) ** 2 / (4.0 * kap)))
    ok["T10"] = worst <= 1.0 + 1e-9
    print("(T10) 乱数の密な例 200 組：‖P‖²_M ÷ [(κ + 1)² / (4κ)] の最大 %.6f（1 以下なら、上界は破れていない）  %s" % (worst, "当たり" if ok["T10"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in ok.items()))


def bound_main():
    hit = {}
    rows = []
    for gname, gf in (("平面 θ=0.3", lambda: P27.PlaneGeo(0.3)), ("円", lambda: P27.CircleGeo())):
        for ratio in (10.0, 1e3):
            for n in (32, 64):
                op = build(n, ratio, gf(), "var")
                k, lo, hi = kappa_of(op)
                obs = proj_norm(op)[0]
                est = (1.0 + ratio) ** 2 / (4.0 * ratio)
                rows.append((gname, ratio, n, k, lo, hi, obs, est))
                print("(B) %s、密度比 %g、N = %d：m𝔹 の固有値 [%.4f, %.3f]、κ = %.3f（見積もり (1 + r)²/(4r) = %.3f）｜ 上界 κ = %.2f、(κ + 1)²/(4κ) = %.3f ｜ 観測 ‖Π‖²_m = %.3f" % (
                    gname, ratio, n, lo, hi, k, est, k, (k + 1.0) ** 2 / (4.0 * k), obs), flush=True)
    hit["B1"] = all(r[6] <= (r[3] + 1.0) ** 2 / (4.0 * r[3]) * (1.0 + 1e-6) for r in rows)
    hit["B2"] = all(0.5 <= r[3] / r[7] <= 2.0 for r in rows)
    hit["B3"] = all(r[6] >= 0.3 * (r[3] + 1.0) ** 2 / (4.0 * r[3]) for r in rows)
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in hit.items()))


CASES_R = ((1.0, 0.1, 0.01, 0.01), (1.0, 1e-3, 0.01, 0.01), (1.0, 1e-3, 0.01, 1.8e-4))


def main():
    hit = {}
    rng = np.random.default_rng(11)
    dd = max(identity_defect(rng, False) for _ in range(50))
    hit["E1"] = dd <= 1e-10
    print("(E1) 恒等式（対角でない正定値の質量、乱数 50 組）の食い違い（相対）最大 %.1e" % dd)
    geos = (("平面 θ=0.3", lambda: P27.PlaneGeo(0.3)), ("円", lambda: P27.CircleGeo()))
    en = {}
    for gname, gf in geos:
        for ratio in (10.0, 1e3):
            vals = [proj_norm(build(n, ratio, gf(), "var")) for n in (64, 128)]
            en[(gname, ratio)] = vals
            print("(E2) %s、密度比 %g：‖Π‖²_m = %.3f（N = 64）・%.3f（N = 128）。最大にするベクトルの帯の中の割合 %.2f・%.2f" % (gname, ratio, vals[0][0], vals[1][0], vals[0][1], vals[1][1]), flush=True)
    hit["E2a"] = all(1.02 <= v[0] <= 3.1 for g_ in ("平面 θ=0.3", "円") for v in en[(g_, 10.0)])
    hit["E2b"] = all(v[0] >= 5.0 for g_ in ("平面 θ=0.3", "円") for v in en[(g_, 1e3)])
    hit["E2c"] = all(v[1] >= 0.8 for vals in en.values() for v in vals)
    pm = {}
    for gname, gf in geos:
        vals = [uniform_momentum(build(n, 1e3, gf(), "var")) for n in (64, 128, 256)]
        pm[gname] = vals
        print("(P1) %s、密度比 1e3：一様な流れ (1, 0) の運動量、すべりの形 − すべり無しの形：総量（相対）%s ｜ 帯の面での差の最大（相対）%s ｜ 誘われる y の成分（相対）%s" % (
            gname, "・".join("%.3e" % v[0] for v in vals), "・".join("%.2f" % v[1] for v in vals), "・".join("%.1e" % v[2] for v in vals)), flush=True)
    v = pm["平面 θ=0.3"]
    hit["P1"] = all(x[0] < 0.0 for x in v) and all(1.6 <= v[i][0] / v[i + 1][0] <= 2.4 for i in (0, 1)) and all(x[1] >= 0.3 for x in v)
    dm = {}
    for gname, gf in geos:
        dm[gname] = diag_momentum_change(build(128, 1e3, gf(), "var"))
        print("(P2) %s、密度比 1e3、N = 128：変分の形の射影による Σ m ΔU ÷ Σ|m ΔU|：x %.2e、y %.2e" % (gname, dm[gname][0], dm[gname][1]))
    hit["P2"] = all(max(x) > 1e-6 for x in dm.values())
    sv = {}
    for gname, gf in geos:
        for ratio in (10.0, 1e3):
            rows = [solver_rows(n, ratio, gf(), eig=(n <= 128)) for n in (64, 128, 256)]
            sv[(gname, ratio)] = rows
            print("(S) %s、密度比 %g：λ_max %.2f・%.2f、λ_min %.3f・%.3f（N = 64・128）｜ 反復の回数（K_geo で前処理）%d・%d・%d ｜（対角で前処理）%d・%d・%d" % (
                gname, ratio, rows[0][0], rows[1][0], rows[0][1], rows[1][1], rows[0][2], rows[1][2], rows[2][2], rows[0][3], rows[1][3], rows[2][3]), flush=True)
    hit["S1"] = all(20.0 <= r_[0] <= 400.0 for k_, rows in sv.items() if k_[1] == 1e3 for r_ in rows[:2]) and all(1.2 <= r_[0] <= 4.0 for k_, rows in sv.items() if k_[1] == 10.0 for r_ in rows[:2])
    hit["S2"] = all(0.2 <= r_[1] <= 1.05 for rows in sv.values() for r_ in rows[:2])
    hit["S3"] = all(r_[2] <= 200 for k_, rows in sv.items() if k_[1] == 1e3 for r_ in rows) and all(r_[2] <= 25 for k_, rows in sv.items() if k_[1] == 10.0 for r_ in rows) and all(rows[2][2] <= 1.5 * rows[1][2] for rows in sv.values())
    rr = []
    for rho_h, rho_l, mu_h, mu_l in CASES_R:
        nu_max = max(mu_h / rho_h, mu_l / rho_l)
        t_end = 0.0064 / nu_max
        dn, df = slip_relax(rho_h, rho_l, mu_h, mu_l, t_end, npts=16000, nsteps=4000)
        rr.append(dn / df - 1.0)
        print("(R) ρ = %g・%g、μ = %g・%g、t = %.2e：D（数値）%.6e、D（式）%.6e、比 − 1 = %.2e" % (rho_h, rho_l, mu_h, mu_l, t_end, dn, df, dn / df - 1.0))
    hit["R1"] = all(abs(x) <= 0.02 for x in rr)
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in hit.items()))


def dyn():
    hit = {}
    ns = (64, 128, 256)
    res = {}
    for ratio in (1e3,):
        for form, offs in (("geo", (0.0,)), ("var", (0.0, 0.5, 0.25))):
            fields = {}
            for off in offs:
                for n in ns:
                    if off == 0.25 and n != 128:
                        continue
                    fields[(off, n)] = dynamic(n, ratio, form, off)
            res[form] = fields
            v0 = [imax(*fields[(0.0, n)], DMASK) for n in ns]
            print("(D) 密度比 %g、%s、合わせた時刻：内部の誤差 %s（次数 %s）" % (ratio, form, "・".join("%.2e" % x for x in v0), "・".join("%.2f" % np.log2(v0[i] / v0[i + 1]) for i in (0, 1))), flush=True)
            if form == "var":
                dv = [imax(fields[(0.5, n)][0] - fields[(0.0, n)][0], fields[(0.0, n)][1], DMASK) for n in ns]
                dq = imax(fields[(0.25, 128)][0] - fields[(0.0, 128)][0], fields[(0.0, 128)][1], DMASK)
                print("(D) 密度比 %g、var、時刻のずれ（半ステップ）− 合わせた時刻：内部の差 %s（次数 %s）。N = 128 で、ずれ 1/2 ÷ ずれ 1/4 = %.2f" % (
                    ratio, "・".join("%.2e" % x for x in dv), "・".join("%.2f" % np.log2(dv[i] / dv[i + 1]) for i in (0, 1)), dv[1] / dq), flush=True)
                hit["D2"] = bool(np.log2(v0[1] / v0[2]) >= 1.7)
                hit["D3"] = bool(0.7 <= np.log2(dv[1] / dv[2]) <= 1.3)
                hit["D4"] = bool(1.6 <= dv[1] / dq <= 2.4)
            else:
                hit["D1"] = bool(0.7 <= np.log2(v0[1] / v0[2]) <= 1.3)
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in sorted(hit.items())))


if __name__ == "__main__":
    if "--tools" in sys.argv:
        tools()
    elif "--dyn" in sys.argv:
        dyn()
    elif "--bound-tools" in sys.argv:
        bound_tools()
    elif "--bound" in sys.argv:
        bound_main()
    elif "--tools2" in sys.argv:
        tools2()
    elif "--regime" in sys.argv:
        regime()
    else:
        main()
