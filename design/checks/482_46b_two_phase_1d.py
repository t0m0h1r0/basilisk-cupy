"""#482 順 46 の (II)・(III)：時間の形の比べ（1 次元・二相・動く界面の模型。圧力なし）と、固定の格子での時間の次数の「不規則」の出所。門つき（`_template.entry`）。

何を確かめるか
  (II) 質量と粘度が時間とともに変わる時の、時間の形ごとの (a) 質量のノルムでの 1 ステップ・窓の積の増幅、(b) 局所の誤差の τ² の係数（欠け）と固定の格子での時間の次数、(c) 運動量。
  (III) 順 35（#518 の 8.3 節）の「√質量の輸送の対称な鎖は、係数が動くと、固定の格子での時間の次数が 1.5〜2.2 で不規則」の出所：
        界面がセルの面・中心を通る時刻（係数の折れ・跳び）が、ステップの中に入るかどうか。

模型（D の小さい模型。試作のコードではない。順 35 の台本は読み込まない）
  周期の区間 [0, 1)、n セル、h = 1/n。重い相（ρ = 1）の板（幅 0.5）が速度 V = 1 で動く。軽い相 ρ_l = 1/密度比。板の始めの位置 0.25 + a h（a：セルの中の位置）。
  質量 m_i(t) = セルの中の密度の積分（厳密）。面を通る質量 = 掃過の積分（厳密）。粘性：面の伝導 = 1/(∫ dy/μ)（中心から中心。抵抗の形）、K = 差分ᵀ·伝導·差分。
  輸送：d1 = 提供側の値の 1 ステップ（保存の形。順 35 の補題 1）、s1 = √質量の時間平均の 1 ステップ（等長。順 35 の補題 2）、
        dm・sm = それぞれを δ = h/256 の小さいステップの積にした物（δ は、折れ・跳びの時刻に合う）、ex = 提供側の値の、時間について連続な式 w′ = A(t)w の流れ（RK4）。
  段：𝒮(r; t, θ) = (M(t) + θK(t))⁻¹ M(t) r。SDIRK(r; t, s)・S1 の補正は `482_46a` と同じ形（γ = 1 − 1/√2）。
  時間の形（1 ステップ t → t + τ。T = 輸送）
    plain：a = (T uⁿ − uⁿ)/τ、S1 の補正（終わりの配置）。
    P1b  ：ũ_b = 𝒮(uⁿ; t, τ/2)、u⋆ = T ũ_b + (m⁰/m²)(uⁿ − ũ_b)、S1 の補正（終わりの配置）。圧力が無いので、P1c はこの模型では P1b と同じ。
    R1   ：u⋆ は P1b と同じ、uⁿ⁺¹ = SDIRK(u⋆; t + τ, τ)。
    R1p  ：uⁿ⁺¹ = SDIRK(T uⁿ; t + τ, τ)。
    R2   ：uⁿ⁺¹ = SDIRK(T · SDIRK(uⁿ; t, τ/2); t + τ, τ/2)（対称な鎖）。

導出（頭の注に固定する式。L(t) = −M⁻¹K、A(t)：輸送の生成子、˙ は時間の微分。輸送は時間について厳密〔ex〕。局所の誤差 = d τ² + O(τ³)。折れの無い区間で）
    plain：d = ½[L̇ − A L] u
    P1b  ：d = ½[L̇ + (ṁ/m) L] u = −½ M⁻¹ K̇ u      （質量の変化の分は、(m⁰/m²) の掛け戻しで消える。残るのは、補正の段が終わりの配置の粘度に凍結している分）
    R1   ：d = ½[L A − M⁻¹ K̇] u
    R1p  ：d = ½[L̇ + L A − A L] u
    R2   ：d = 0

2 段の実行
  1 段目 `--tools`（答えの分かっている行・感度の行・通し。値は、道具の物だけ）
    (U1) 幾何：m(t + τ) = m(t) + 掃過_i − 掃過_{i+1}（1e-13）。d1：一様を保つ、運動量 Σ m′u′ = Σ m u、‖·‖_{M → M′} ≤ 1 + 1e-12。s1：一様を保つ、運動量、特異値が全て 1（1e-9）。
    (U2) 段：‖𝒮‖_M ≤ 1 + 1e-12。界面が動かない時（V = 0）、どの形も、固定の格子で 2 次（[1.9, 2.1]。厳密解は行列の指数）。
    (U3) 生成子：折れの無い区間で、dm（δ を半分にして 2 通り）と ex の差が δ に比例（比 [1.8, 2.2]）。
    (U4) 比べる時刻：全ての（格子・位置・j）で n τ = T（1e-13）、終わりの界面の位置が同じ（1e-13）。小さいステップ δ が、折れの時刻に合う（a·256 が整数）。
    (S1 感度) 局所の欠けの読み：P1b の掛け戻しを (m⁰/m²)^η にした族で、欠けの行列の、η = 1 との差が、η = 0.5 で η = 0 の [0.45, 0.55] 倍。η = 0 と η = 1 の差が、式の値 ½(ṁ/m)L と 3 % 以内。
    (S2 感度) ノルムの読み：R2（d1）の窓の積の上限の読みは 1（1e-9）。輸送を 1 + 1e-6 倍すると、長さ 10 の窓の積の読みが 1 + 5e-6 を超える。
    (S3 感度) 折れの読み：密度比 1・粘度比 1（係数が動かない）に、粘性の係数に人工の折れを 1 回だけ（時刻 t_k から傾き β/h で増える）入れた式で、R2（dm）の誤差 ÷ τ² の、
         j = 2〜16 での最大 ÷ 最小が、折れの時刻がステップの境に合う時は 1.1 以下、合わない時（3 通り）は 1.3 以上。
         （最初の形〔周期 h の三角波：向きが交互の折れ〕は、合う時 1.174、合わない時 1.122・1.122・1.034 で、読みが変わらず、感度の行が外れた。
           向きが交互で、どの折れもステップの中の同じ位置に来る折れは、打ち消し合って読みに現れない。下調べ〔1 回だけの折れ〕で、合う時 1.02〜1.03、合わない時 1.4〜25 を確かめて、この形に替えた。
           あわせて、セルの中の位置 32/256・96/256 は j ≥ 4 で境に合ってしまうと分かったので、33/256・95/256・181/256 に替えた〔j = 128 まで合わない〕。）
    (U5) 通し（値は出さない）：読む行の全ての組を最も小さい大きさで。

  1 段目の実行の記録（見込みの固定より前。`--tools` を単独の命令で流し、終了の値 0 を確かめた。約 4 秒。1 回目は (S3 感度) が外れ〔上の注〕、作り直した後の 2 回目）
    (U1) 幾何 5.6e-17 ｜ d1：一様 1.1e-14、運動量 0.0e+00、ノルム − 1 = 2.2e-16 ｜ s1：一様 7.7e-15、運動量 1.0e-17、特異値 − 1 の最大 5.6e-15  当たり
    (U2) 段のノルム − 1 = 4.4e-16。界面が動かない時の次数（最後の 2 組）：plain 2.00・2.00、P1b 2.00・2.00、R1 2.00・2.00、R1p 2.00・2.00、R2 2.00・2.00  当たり
    (U3) 生成子：dm − ex の最大（δ・δ/2）1.397e-04・6.974e-05（比 2.00）  当たり
    (U4) 比べる時刻と終わりの界面の位置の食い違いの最大 0.0e+00、a·256 の整数からのずれ 0.0e+00  当たり
    (S1 感度) 掛け戻しの族：欠けの差の比（η = 0.5 ÷ η = 0）0.500、η = 1 と 0 の差と式 ½(ṁ/m)L の食い違い（相対）2.63e-05  当たり
    (S2 感度) R2（d1）の窓の積の上限 − 1 = 5.1e-15。輸送を 1 + 1e-6 倍すると 1.00e-05  当たり
    (S3 感度) 人工の折れ（1 回、β = 2）：誤差 ÷ τ² の最大 ÷ 最小（j = 2〜16）：折れ無し 1.017、境に合う 1.025、合わない 5.640・5.786・1.598  当たり
    (U5) 通し（値は出さない）：有限 True  当たり
    道具の行：(U1) 当たり  (U2) 当たり  (U3) 当たり  (U4) 当たり  (S1 感度) 当たり  (S2 感度) 当たり  (S3 感度) 当たり  (U5) 当たり

  2 段目（引数なし。門を通る）の見込み（道具の記録のコミット 56bb37d より後、実行より前に固定。線は動かさない）
    共通：粘度 μ_h = 0.02。配置は 密度比 10・1e3 × 粘度比 1・55 の 4 通り（(KK) だけは、順 35 と同じ 密度比 10・粘度比 55）。
    (LL1) 局所の欠け（n = 32、a = 33/256、折れの無い時刻、輸送 ex、τ = 2.5e-7 と半分）：4 配置 × 形 5 の 20 行の全てで、‖D（数値）− D（頭の注の式）‖_F ÷ 物差し ≤ 0.03。
          物差し = ‖D（式）‖_F（0 でない時）、式が 0 の行（R2、粘度比 1 の P1b）は ‖R1p の D（式）‖_F。
    (NN1) ノルム（n = 32、a = 33/256、輸送 d1、クーラン数 0.37、始め 30 通り × 長さ 60 まで）：R1p・R2 は、4 配置の全てで、1 ステップの最大と窓の積の上限が 1 + 1e-9 以下。
    (NN2) plain は、密度比 1e3・粘度比 1 で、1 ステップの最大が 1.2 以上（順 35 の読みの、書き直した模型での再現）。P1b・R1 は記録だけ（線は置かない）。
    (GG1) 固定の格子での時間の次数（n = 32、輸送 dm、a = 0・33/256・181/256、4 配置：12 行。参照は R2・dm・j = 128。j = 1〜16）：R2 は、最後の 1 組（j = 8 → 16）の次数が全て 1.5 以上。
    (GG2) 同：plain と R1 は、最後の 1 組の次数が全て 1.5 以下。P1b・R1p と、輸送 d1 の全ての形は、記録だけ。
    (CC1) 運動量：(GG) の全ての本で、|Σ m(T)u(T) − Σ m(0)u(0)| ÷ Σ m(0)|u(0)| ≤ 1e-11。
    (KK) 不規則の出所（形は R2。輸送 s1 = 順 35 の「√質量の輸送の対称な鎖」。格子 n = 16・24・32・48 × a = 0〔全ての折れ・跳びがステップの境に合う〕・33/256・95/256・181/256。
         比べる時刻は全て T = 0.25、終わりの界面の位置は同じ〔道具の行 U4〕。読む量：R = j = 2〜16 の（誤差 ÷ τ²）の最大 ÷ 最小、次数は j = 2 → 4 → 8 → 16 の 3 組、傾き = log 誤差 対 log τ の最小 2 乗）
      (K1) 合う（a = 0）、s1：4 格子の全てで R ≤ 1.3、3 組の次数が全て [1.8, 2.2]。
      (K2) 合わない（12 行）、s1：R ≥ 1.3 が 9 行以上。
      (K4) 合わない（12 行）、s1：傾きが全て 1.5 以上（1 次ではなく、係数が不規則な 2 次）。
      (K3) 切り分け（線は置かない。読み方だけ先に決める）：輸送を sm（折れ・跳びに合う小さいステップの積）に替えた時の、合わない 12 行の R。
           9 行以上が 1.3 以下 → 「出所は、1 ステップの輸送が、質量の流束の跳びをまたぐこと」。9 行以上が 1.3 以上 → 「粘性の段の係数（質量・粘度）の折れも出所」。それ以外 → 「両方か、定まらない」。
    読み方（先に決める）
      LL1 が当たり → 頭の注の式を、この模型の事実として表に書く（P1b の欠けが、粘度の時間の変化だけである事を含む）。外れ → 外れた行を事実として書き、式は使わない。
      K1・K2 が当たり → 「不規則は、折れ・跳びがステップの中に入る事による（読み方の不備ではない）」。K1 が外れ → 「合わせても不規則：出所は別」。K2 が外れ → 「この読みでは不規則が見えない」。

  2 段目の実行の記録（231e0f9 の後。門を通して流した。37 秒）
    (LL) 密度比 10、粘度比 1：plain ‖D‖ 数値 5.642e+04・式 5.642e+04（差 ÷ 物差し 5.4e-06） ｜ P1b ‖D‖ 数値 3.283e-01・式 0.000e+00（差 ÷ 物差し 3.0e-05） ｜ R1 ‖D‖ 数値 5.698e+04・式 5.698e+04（差 ÷ 物差し 5.7e-06） ｜ R1p ‖D‖ 数値 1.086e+04・式 1.086e+04（差 ÷ 物差し 2.4e-05） ｜ R2 ‖D‖ 数値 3.118e-01・式 0.000e+00（差 ÷ 物差し 2.9e-05）
    (LL) 密度比 10、粘度比 55：plain ‖D‖ 数値 5.718e+03・式 5.718e+03（差 ÷ 物差し 4.0e-05） ｜ P1b ‖D‖ 数値 5.050e+02・式 5.051e+02（差 ÷ 物差し 5.9e-04） ｜ R1 ‖D‖ 数値 5.868e+03・式 5.868e+03（差 ÷ 物差し 5.6e-05） ｜ R1p ‖D‖ 数値 9.149e+02・式 9.149e+02（差 ÷ 物差し 2.9e-04） ｜ R2 ‖D‖ 数値 5.738e-01・式 0.000e+00（差 ÷ 物差し 6.3e-04）
    (LL) 密度比 1000、粘度比 1：plain ‖D‖ 数値 5.617e+06・式 5.542e+06（差 ÷ 物差し 1.5e-02） ｜ P1b ‖D‖ 数値 8.348e+04・式 0.000e+00（差 ÷ 物差し 7.8e-02） ｜ R1 ‖D‖ 数値 5.578e+06・式 5.653e+06（差 ÷ 物差し 1.5e-02） ｜ R1p ‖D‖ 数値 1.077e+06・式 1.075e+06（差 ÷ 物差し 7.7e-02） ｜ R2 ‖D‖ 数値 2.184e+04・式 0.000e+00（差 ÷ 物差し 2.0e-02）
    (LL) 密度比 1000、粘度比 55：plain ‖D‖ 数値 1.044e+05・式 1.044e+05（差 ÷ 物差し 3.0e-06） ｜ P1b ‖D‖ 数値 1.311e+04・式 1.311e+04（差 ÷ 物差し 2.5e-05） ｜ R1 ‖D‖ 数値 1.011e+05・式 1.011e+05（差 ÷ 物差し 3.1e-06） ｜ R1p ‖D‖ 数値 1.533e+04・式 1.533e+04（差 ÷ 物差し 1.6e-05） ｜ R2 ‖D‖ 数値 3.215e-01・式 0.000e+00（差 ÷ 物差し 2.1e-05）
    (LL1) 差 ÷ 物差し の最大 7.77e-02
    (NN) 密度比 10、粘度比 1：1 ステップの最大・窓の積の上限：plain 1.000000・1.000000、P1b 1.000000・1.000000、R1 1.000000・1.000000、R1p 1.000000・1.000000、R2 1.000000・1.000000
    (NN) 密度比 10、粘度比 55：1 ステップの最大・窓の積の上限：plain 1.000000・1.000000、P1b 1.000000・1.000000、R1 1.000000・1.000000、R1p 1.000000・1.000000、R2 1.000000・1.000000
    (NN) 密度比 1000、粘度比 1：1 ステップの最大・窓の積の上限：plain 4.626705・4.626705、P1b 4.612286・4.612286、R1 1.000000・1.000000、R1p 1.000000・1.000000、R2 1.000000・1.000000
    (NN) 密度比 1000、粘度比 55：1 ステップの最大・窓の積の上限：plain 1.038133・1.000000、P1b 1.000000・1.000000、R1 1.000000・1.000000、R1p 1.000000・1.000000、R2 1.000000・1.000000
    (GG) 密度比 10、粘度比 1、a = 0.0000、輸送 dm：j = 16 の誤差（次数 j = 1 → 16）：plain 4.40e-04（1.02・1.01・1.01・1.00） ｜ P1b 6.34e-06（1.38・1.54・1.69・1.82） ｜ R1 4.62e-04（1.02・1.01・1.01・1.00） ｜ R1p 9.95e-05（0.91・0.95・0.98・0.99） ｜ R2 4.93e-06（1.48・1.77・1.94・2.01）
    (GG) 密度比 10、粘度比 1、a = 0.0000、輸送 d1：j = 16 の誤差（次数 j = 1 → 16）：plain 2.11e-03（1.08・1.05・1.06・1.10） ｜ P1b 1.94e-03（1.07・1.05・1.06・1.11） ｜ R1 1.86e-03（1.06・1.05・1.06・1.11） ｜ R1p 1.94e-03（1.07・1.05・1.06・1.11） ｜ R2 1.94e-03（1.07・1.05・1.06・1.11）
    (GG) 密度比 10、粘度比 1、a = 0.1289、輸送 dm：j = 16 の誤差（次数 j = 1 → 16）：plain 4.38e-04（1.03・1.00・1.01・1.00） ｜ P1b 3.80e-06（1.54・0.83・2.46・2.39） ｜ R1 4.79e-04（1.00・1.02・1.00・1.00） ｜ R1p 1.24e-04（0.80・1.13・0.91・0.94） ｜ R2 1.95e-06（1.26・2.47・2.30・2.58）
    (GG) 密度比 10、粘度比 1、a = 0.1289、輸送 d1：j = 16 の誤差（次数 j = 1 → 16）：plain 2.12e-03（1.08・1.05・1.06・1.10） ｜ P1b 1.94e-03（1.07・1.05・1.06・1.11） ｜ R1 1.86e-03（1.06・1.05・1.06・1.11） ｜ R1p 1.94e-03（1.07・1.05・1.06・1.11） ｜ R2 1.94e-03（1.07・1.05・1.06・1.11）
    (GG) 密度比 10、粘度比 1、a = 0.7070、輸送 dm：j = 16 の誤差（次数 j = 1 → 16）：plain 4.58e-04（1.02・1.01・1.01・1.00） ｜ P1b 3.44e-06（1.39・1.67・1.75・1.89） ｜ R1 4.84e-04（1.02・1.01・1.01・1.00） ｜ R1p 1.14e-04（0.94・0.97・0.99・1.00） ｜ R2 3.21e-06（1.58・1.94・1.96・2.01）
    (GG) 密度比 10、粘度比 1、a = 0.7070、輸送 d1：j = 16 の誤差（次数 j = 1 → 16）：plain 2.12e-03（1.07・1.05・1.06・1.10） ｜ P1b 1.94e-03（1.06・1.05・1.06・1.11） ｜ R1 1.86e-03（1.06・1.05・1.06・1.11） ｜ R1p 1.94e-03（1.06・1.05・1.06・1.11） ｜ R2 1.94e-03（1.06・1.05・1.06・1.11）
    (GG) 密度比 10、粘度比 55、a = 0.0000、輸送 dm：j = 16 の誤差（次数 j = 1 → 16）：plain 3.38e-04（1.05・1.01・1.00・1.00） ｜ P1b 3.10e-05（1.60・0.87・1.01・1.08） ｜ R1 3.48e-04（1.02・1.01・1.01・1.01） ｜ R1p 2.04e-05（0.79・0.88・0.88・0.86） ｜ R2 6.98e-06（1.11・1.27・1.47・1.69）
    (GG) 密度比 10、粘度比 55、a = 0.0000、輸送 d1：j = 16 の誤差（次数 j = 1 → 16）：plain 2.28e-03（1.09・1.06・1.06・1.10） ｜ P1b 2.17e-03（1.08・1.05・1.06・1.11） ｜ R1 2.11e-03（1.06・1.05・1.06・1.11） ｜ R1p 2.18e-03（1.07・1.05・1.06・1.11） ｜ R2 2.17e-03（1.07・1.05・1.06・1.11）
    (GG) 密度比 10、粘度比 55、a = 0.1289、輸送 dm：j = 16 の誤差（次数 j = 1 → 16）：plain 3.46e-04（1.03・1.05・1.00・1.00） ｜ P1b 2.35e-05（1.70・1.05・1.02・1.09） ｜ R1 3.48e-04（1.03・0.98・1.01・1.01） ｜ R1p 3.44e-05（0.99・1.57・0.94・0.93） ｜ R2 2.57e-06（1.40・1.22・1.70・2.34）
    (GG) 密度比 10、粘度比 55、a = 0.1289、輸送 d1：j = 16 の誤差（次数 j = 1 → 16）：plain 2.29e-03（1.08・1.06・1.06・1.10） ｜ P1b 2.17e-03（1.08・1.06・1.06・1.11） ｜ R1 2.12e-03（1.06・1.05・1.06・1.11） ｜ R1p 2.18e-03（1.07・1.06・1.06・1.11） ｜ R2 2.18e-03（1.07・1.06・1.06・1.11）
    (GG) 密度比 10、粘度比 55、a = 0.7070、輸送 dm：j = 16 の誤差（次数 j = 1 → 16）：plain 3.67e-04（1.04・1.02・1.01・1.00） ｜ P1b 2.66e-05（1.92・1.09・0.87・1.20） ｜ R1 3.58e-04（1.02・1.01・1.00・1.01） ｜ R1p 3.13e-05（0.98・1.01・1.11・0.98） ｜ R2 3.35e-06（0.11・2.01・1.96・1.20）
    (GG) 密度比 10、粘度比 55、a = 0.7070、輸送 d1：j = 16 の誤差（次数 j = 1 → 16）：plain 2.31e-03（1.08・1.05・1.06・1.10） ｜ P1b 2.19e-03（1.07・1.05・1.06・1.11） ｜ R1 2.13e-03（1.05・1.05・1.06・1.11） ｜ R1p 2.20e-03（1.06・1.05・1.06・1.11） ｜ R2 2.19e-03（1.06・1.05・1.06・1.11）
    (GG) 密度比 1000、粘度比 1、a = 0.0000、輸送 dm：j = 16 の誤差（次数 j = 1 → 16）：plain 4.15e-04（1.04・1.02・1.00・1.00） ｜ P1b 2.72e-05（1.35・1.25・1.12・1.08） ｜ R1 4.26e-04（1.03・1.01・1.00・1.00） ｜ R1p 8.27e-05（1.02・0.81・0.74・0.78） ｜ R2 3.59e-05（1.31・1.10・1.02・1.06）
    (GG) 密度比 1000、粘度比 1、a = 0.0000、輸送 d1：j = 16 の誤差（次数 j = 1 → 16）：plain 2.10e-03（1.09・1.06・1.06・1.10） ｜ P1b 1.93e-03（1.08・1.06・1.07・1.11） ｜ R1 1.84e-03（1.06・1.05・1.07・1.11） ｜ R1p 1.93e-03（1.08・1.06・1.07・1.11） ｜ R2 1.93e-03（1.08・1.06・1.07・1.11）
    (GG) 密度比 1000、粘度比 1、a = 0.1289、輸送 dm：j = 16 の誤差（次数 j = 1 → 16）：plain 4.14e-04（1.02・0.92・1.08・1.02） ｜ P1b 1.74e-05（2.47・-1.53・2.26・2.50） ｜ R1 4.68e-04（0.99・1.11・0.97・0.97） ｜ R1p 1.94e-04（0.78・1.58・0.73・0.77） ｜ R2 3.11e-05（1.83・0.05・1.75・1.98）
    (GG) 密度比 1000、粘度比 1、a = 0.1289、輸送 d1：j = 16 の誤差（次数 j = 1 → 16）：plain 2.11e-03（1.09・1.05・1.07・1.10） ｜ P1b 1.93e-03（1.07・1.05・1.07・1.11） ｜ R1 1.85e-03（1.06・1.05・1.06・1.11） ｜ R1p 1.94e-03（1.07・1.05・1.06・1.11） ｜ R2 1.93e-03（1.08・1.05・1.07・1.11）
    (GG) 密度比 1000、粘度比 1、a = 0.7070、輸送 dm：j = 16 の誤差（次数 j = 1 → 16）：plain 4.43e-04（1.00・1.03・1.01・1.00） ｜ P1b 5.59e-06（1.03・1.90・1.65・1.70） ｜ R1 4.49e-04（1.06・1.01・1.01・1.01） ｜ R1p 1.41e-04（0.99・0.95・1.00・1.00） ｜ R2 6.98e-06（1.22・1.98・1.72・1.66）
    (GG) 密度比 1000、粘度比 1、a = 0.7070、輸送 d1：j = 16 の誤差（次数 j = 1 → 16）：plain 2.12e-03（1.07・1.06・1.06・1.10） ｜ P1b 1.93e-03（1.06・1.06・1.06・1.11） ｜ R1 1.83e-03（1.06・1.05・1.06・1.11） ｜ R1p 1.94e-03（1.06・1.06・1.06・1.11） ｜ R2 1.93e-03（1.06・1.06・1.06・1.11）
    (GG) 密度比 1000、粘度比 55、a = 0.0000、輸送 dm：j = 16 の誤差（次数 j = 1 → 16）：plain 3.64e-04（1.07・0.99・0.96・0.96） ｜ P1b 6.39e-05（0.83・0.57・0.68・0.83） ｜ R1 3.55e-04（1.03・1.00・1.00・1.01） ｜ R1p 1.42e-04（0.20・0.30・0.46・0.65） ｜ R2 7.58e-05（0.40・0.52・0.71・0.92）
    (GG) 密度比 1000、粘度比 55、a = 0.0000、輸送 d1：j = 16 の誤差（次数 j = 1 → 16）：plain 2.15e-03（1.09・1.05・1.06・1.10） ｜ P1b 2.03e-03（1.07・1.05・1.06・1.11） ｜ R1 1.98e-03（1.05・1.04・1.06・1.11） ｜ R1p 2.04e-03（1.06・1.05・1.06・1.10） ｜ R2 2.04e-03（1.06・1.05・1.06・1.11）
    (GG) 密度比 1000、粘度比 55、a = 0.1289、輸送 dm：j = 16 の誤差（次数 j = 1 → 16）：plain 3.42e-04（1.02・1.04・1.00・1.00） ｜ P1b 3.00e-05（1.37・0.62・1.03・1.13） ｜ R1 3.43e-04（1.02・0.99・1.01・1.01） ｜ R1p 2.66e-05（0.98・1.33・0.99・1.07） ｜ R2 1.33e-05（1.49・0.63・1.13・1.33）
    (GG) 密度比 1000、粘度比 55、a = 0.1289、輸送 d1：j = 16 の誤差（次数 j = 1 → 16）：plain 2.15e-03（1.08・1.06・1.06・1.10） ｜ P1b 2.03e-03（1.06・1.05・1.06・1.11） ｜ R1 1.98e-03（1.05・1.05・1.06・1.11） ｜ R1p 2.04e-03（1.06・1.05・1.06・1.11） ｜ R2 2.04e-03（1.06・1.05・1.06・1.11）
    (GG) 密度比 1000、粘度比 55、a = 0.7070、輸送 dm：j = 16 の誤差（次数 j = 1 → 16）：plain 3.55e-04（1.01・1.02・1.02・1.00） ｜ P1b 3.35e-05（1.95・1.00・0.60・1.31） ｜ R1 3.57e-04（1.03・1.01・0.99・1.01） ｜ R1p 2.16e-05（0.33・1.25・1.40・0.79） ｜ R2 5.83e-06（-0.71・1.93・1.85・1.18）
    (GG) 密度比 1000、粘度比 55、a = 0.7070、輸送 d1：j = 16 の誤差（次数 j = 1 → 16）：plain 2.16e-03（1.07・1.05・1.06・1.10） ｜ P1b 2.04e-03（1.05・1.05・1.06・1.10） ｜ R1 1.98e-03（1.04・1.04・1.06・1.10） ｜ R1p 2.05e-03（1.05・1.05・1.06・1.10） ｜ R2 2.04e-03（1.05・1.05・1.06・1.10）
    (CC1) 運動量の変化（相対）の最大 3.8e-14
    (KK) n = 16、a = 0.0000：s1：誤差 7.72e-03・2.77e-03・9.81e-04・3.25e-04・9.72e-05、次数（j = 2 → 16）1.50・1.59・1.74、R = 2.248、傾き 1.61 ｜ sm：次数 1.35・1.52・1.71、R = 2.666、傾き 1.53
    (KK) n = 16、a = 0.1289：s1：誤差 6.10e-03・1.50e-03・6.15e-04・1.63e-04・3.31e-05、次数（j = 2 → 16）1.29・1.92・2.30、R = 1.729、傾き 1.84 ｜ sm：次数 0.28・1.99・3.05、R = 3.316、傾き 1.79
    (KK) n = 16、a = 0.3711：s1：誤差 6.60e-03・1.74e-03・8.09e-04・2.40e-04・5.25e-05、次数（j = 2 → 16）1.10・1.75・2.19、R = 2.211、傾き 1.69 ｜ sm：次数 -0.15・1.74・2.36、R = 5.326、傾き 1.36
    (KK) n = 16、a = 0.7070：s1：誤差 6.65e-03・2.10e-03・6.47e-04・1.27e-04・5.09e-05、次数（j = 2 → 16）1.70・2.35・1.32、R = 1.606、傾き 1.84 ｜ sm：次数 1.66・1.70・1.39、R = 2.380、傾き 1.59
    (KK) n = 24、a = 0.0000：s1：誤差 4.24e-03・1.62e-03・6.01e-04・2.04e-04・6.15e-05、次数（j = 2 → 16）1.43・1.56・1.73、R = 2.423、傾き 1.57 ｜ sm：次数 1.34・1.52・1.71、R = 2.702、傾き 1.52
    (KK) n = 24、a = 0.1289：s1：誤差 3.07e-03・6.92e-04・3.73e-04・9.94e-05・1.87e-05、次数（j = 2 → 16）0.89・1.91・2.41、R = 2.297、傾き 1.75 ｜ sm：次数 0.23・1.95・2.86、R = 3.543、傾き 1.71
    (KK) n = 24、a = 0.3711：s1：誤差 3.24e-03・7.86e-04・5.14e-04・1.54e-04・3.22e-05、次数（j = 2 → 16）0.61・1.74・2.25、R = 3.126、傾き 1.56 ｜ sm：次数 -0.21・1.74・2.36、R = 5.540、傾き 1.34
    (KK) n = 24、a = 0.7070：s1：誤差 2.99e-03・1.05e-03・2.58e-04・6.50e-05・1.79e-05、次数（j = 2 → 16）2.03・1.99・1.86、R = 1.110、傾き 1.96 ｜ sm：次数 3.12・-0.35・2.48、R = 5.092、傾き 1.54
    (KK) n = 32、a = 0.0000：s1：誤差 2.70e-03・1.06e-03・4.00e-04・1.37e-04・4.13e-05、次数（j = 2 → 16）1.41・1.55・1.73、R = 2.484、傾き 1.56 ｜ sm：次数 1.33・1.51・1.71、R = 2.737、傾き 1.52
    (KK) n = 32、a = 0.1289：s1：誤差 1.79e-03・4.00e-04・2.53e-04・6.81e-05・1.25e-05、次数（j = 2 → 16）0.67・1.89・2.44、R = 2.721、傾き 1.69 ｜ sm：次数 0.22・1.91・2.75、R = 3.652、傾き 1.65
    (KK) n = 32、a = 0.3711：s1：誤差 1.95e-03・4.32e-04・3.36e-04・1.00e-04・2.09e-05、次数（j = 2 → 16）0.36・1.74・2.27、R = 3.726、傾き 1.48 ｜ sm：次数 -0.20・1.73・2.36、R = 5.532、傾き 1.34
    (KK) n = 32、a = 0.7070：s1：誤差 1.65e-03・6.32e-04・1.28e-04・4.14e-05・7.94e-06、次数（j = 2 → 16）2.30・1.63・2.38、R = 1.302、傾き 2.06 ｜ sm：次数 3.69・-0.86・2.58、R = 7.281、傾き 1.54
    (KK) n = 48、a = 0.0000：s1：誤差 1.35e-03・5.47e-04・2.09e-04・7.16e-05・2.17e-05、次数（j = 2 → 16）1.39・1.54・1.73、R = 2.532、傾き 1.55 ｜ sm：次数 1.30・1.51・1.71、R = 2.793、傾き 1.51
    (KK) n = 48、a = 0.1289：s1：誤差 8.20e-04・2.04e-04・1.38e-04・3.77e-05・6.95e-06、次数（j = 2 → 16）0.57・1.87・2.44、R = 2.953、傾き 1.65 ｜ sm：次数 0.26・1.87・2.64、R = 3.660、傾き 1.62
    (KK) n = 48、a = 0.3711：s1：誤差 9.86e-04・1.91e-04・1.69e-04・5.01e-05・1.04e-05、次数（j = 2 → 16）0.18・1.75・2.27、R = 4.206、傾き 1.43 ｜ sm：次数 -0.18・1.74・2.37、R = 5.432、傾き 1.35
    (KK) n = 48、a = 0.7070：s1：誤差 7.26e-04・3.39e-04・7.00e-05・1.95e-05・5.55e-06、次数（j = 2 → 16）2.28・1.84・1.82、R = 1.269、傾き 1.96 ｜ sm：次数 2.17・1.11・1.86、R = 2.040、傾き 1.65
    (K2) 合わない 12 行のうち、s1 で R ≥ 1.3 の行 10。(K3) sm で R ≤ 1.3 の行 0
    (K3) 読み：粘性の段の係数（質量・粘度）の折れも出所
    まとめ：(LL1) 外れ  (NN1) 当たり  (NN2) 当たり  (GG1) 外れ  (GG2) 当たり  (CC1) 当たり  (K1) 外れ  (K2) 当たり  (K4) 外れ
    当たり 5（NN1・NN2・GG2・CC1・K2）、外れ 4（LL1・GG1・K1・K4）。**外れの事実（先に書く。式・読みは、まだ直さない）**
      (LL1) 4 配置のうち 3 配置（密度比 10 の 2 つ、密度比 1e3・粘度比 55）では、5 つの形とも、差 ÷ 物差し ≤ 6.3e-04。
            **密度比 1e3・粘度比 1 の配置で、5 行とも線（0.03）の近くか外**：plain 1.5e-02、R1 1.5e-02、R2 2.0e-02、R1p 7.7e-02、P1b 7.8e-02。
            先に決めた読み方のとおり、**この配置では、頭の注の式を使わない**。測る刻み（τ = 2.5e-7）が、この配置の速い率に対して足りているかは、確かめていない。
      (GG1) R2（対称な鎖。輸送は時間について細かい dm）の最後の 1 組の次数は、12 行のうち 5 行で 1.5 未満：密度比 1e3・粘度比 1 の a = 0（1.06）、密度比 1e3・粘度比 55 の 3 行（0.92・1.33・1.18）、
            密度比 10・粘度比 55 の a = 0.7070（1.20）。密度比 10・粘度比 1 では 2.01・2.58・2.01。
      (K1) **折れ・跳びを全てステップの境に合わせても（a = 0）、次数は 2 にならない**：s1 で、4 格子とも 1.39〜1.50・1.54〜1.59・1.73〜1.74（j = 2 → 4 → 8 → 16）、R = 2.25〜2.53。sm でも同じ（1.30〜1.35・1.51〜1.52・1.71）。
            先に決めた読み：「合わせても不規則：出所は別」。次数は、4 格子でほぼ同じ値で、j とともに上がっている（不規則というより、2 に届く途中の形）。
      (K4) 合わない 12 行の傾きは 1.43〜2.06。1.5 未満が 2 行（a = 0.3711 の n = 32・48：1.48・1.43）。
      (K2)・(K3) 合わない行では、R ≥ 1.3 が s1 で 10 行、sm で 12 行。ただし、合う行でも R = 2.2〜2.8 なので、**R は「折れがステップの中に入る事」の物差しになっていなかった**
            （道具の行 S3 は、係数が動かない式に折れを 1 つ入れた場合で確かめた物で、二相の式の「合う」場合が 2 次であることは確かめていなかった）。(K3) の語は、この読みからは言えない。
"""

from __future__ import annotations

import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from scipy.linalg import expm  # noqa: E402

GAMMA = 1.0 - 1.0 / math.sqrt(2.0)
CC = (1.0 - GAMMA) / GAMMA
WIDTH = 0.5
MU_H = 0.02
T_END = 0.25
MICRO = 256
PHASES = (0.0, 33 / 256, 95 / 256, 181 / 256)
JS = (1, 2, 4, 8, 16)
JREF = 128
GRIDS = (16, 24, 32, 48)
FORMS = ("plain", "P1b", "R1", "R1p", "R2")


class M1D:
    def __init__(self, n, ratio, mu_ratio, a, V=1.0, kink=None):
        self.n, self.h, self.V = n, 1.0 / n, V
        self.rho_l, self.mu_h, self.mu_l = 1.0 / ratio, MU_H, MU_H / mu_ratio
        self.y0 = 0.25 + a / n
        self.kink = kink                                             # (β, t_k)：K に掛ける人工の折れ（t_k から傾き β/h。1 回だけ）
        self.eye = np.eye(n)
        self.i = np.arange(n)
        self.delta = self.h / MICRO
        self._cache = {}

    def pos(self, t):
        return self.y0 + self.V * t

    def _heavy(self, p, q, t):
        """区間 [p, q]（q − p ≤ 1）の中の、重い相の長さ。"""
        a = self.pos(t)

        def hc(s):
            f = np.floor(s)
            return f * WIDTH + np.clip(s - f, 0.0, WIDTH)
        return hc(q - a) - hc(p - a)

    def mass(self, t):
        return self.rho_l * self.h + (1.0 - self.rho_l) * self._heavy(self.i * self.h, (self.i + 1) * self.h, t)

    def swept(self, t, tau):
        d = self.V * tau
        return self.rho_l * d + (1.0 - self.rho_l) * self._heavy(self.i * self.h - d, self.i * self.h, t)

    def face_rho(self, t):
        s = np.mod(self.i * self.h - self.pos(t), 1.0)
        return np.where(s < WIDTH, 1.0, self.rho_l)

    def K(self, t):
        lh = self._heavy((self.i - 0.5) * self.h, (self.i + 0.5) * self.h, t)
        cond = 1.0 / (lh / self.mu_h + (self.h - lh) / self.mu_l)
        if self.kink is not None:
            beta, tk = self.kink
            cond = cond * (1.0 + beta * max(0.0, t - tk) / self.h)
        Km = np.diag(cond + np.roll(cond, -1))
        Km[self.i, (self.i - 1) % self.n] -= cond
        Km[(self.i - 1) % self.n, self.i] -= cond
        return Km

    def L(self, t):
        return -self.K(t) / self.mass(t)[:, None]

    def A(self, t):
        """提供側の値の輸送の生成子：m u̇_i = 𝓜̇_i (u_{i−1} − u_i)。"""
        r = self.V * self.face_rho(t) / self.mass(t)
        Am = np.diag(-r)
        Am[self.i, (self.i - 1) % self.n] += r
        return Am

    def Td(self, t, tau):
        m, mf, m2 = self.mass(t), self.swept(t, tau), self.mass(t + tau)
        T = np.diag((m - np.roll(mf, -1)) / m2)
        T[self.i, (self.i - 1) % self.n] += mf / m2
        return T

    def Ts(self, t, tau):
        m, mf, m2 = self.mass(t), self.swept(t, tau), self.mass(t + tau)
        s, s2 = np.sqrt(m), np.sqrt(m2)
        P, Q = np.diag(s / (s + s2)), np.diag(s2 / (s + s2))
        F = 0.5 * (self.eye + np.roll(self.eye, -1, axis=1))          # 面 i の値 = ½(セル i − 1 + セル i)
        Dm = np.roll(self.eye, 1, axis=1) * np.roll(mf, -1)[:, None] - np.diag(mf)   # (Dm x)_i = 𝓜_{i+1} x_{i+1} − 𝓜_i x_i
        return np.linalg.solve(np.diag(m2) + Dm @ F @ Q, np.diag(m) - Dm @ F @ P)

    def flow(self, t, tau, with_L, nsub=8):
        """Φ′ = G(t)Φ（G = A か A + L）の、[t, t + τ] の流れ（RK4）。折れの無い区間で使う。"""
        G = (lambda s: self.A(s) + self.L(s)) if with_L else self.A
        Phi, dt = self.eye.copy(), tau / nsub
        for k in range(nsub):
            s = t + k * dt
            k1 = G(s) @ Phi
            k2 = G(s + 0.5 * dt) @ (Phi + 0.5 * dt * k1)
            k3 = G(s + 0.5 * dt) @ (Phi + 0.5 * dt * k2)
            k4 = G(s + dt) @ (Phi + dt * k3)
            Phi = Phi + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        return Phi

    def transport(self, kind, t, tau, delta=None):
        if kind == "d1":
            return self.Td(t, tau)
        if kind == "s1":
            return self.Ts(t, tau)
        if kind == "ex":
            return self.flow(t, tau, with_L=False)
        if kind == "id":
            return self.eye
        dl = self.delta if delta is None else delta
        nm = int(round(tau / dl))
        assert abs(nm * dl - tau) <= 1e-12 and nm >= 1, (tau, dl)
        k0 = int(round(t / dl))
        assert abs(k0 * dl - t) <= 1e-12
        key = (kind, k0, nm, delta)
        if key not in self._cache:
            one = self.Td if kind == "dm" else self.Ts
            T = self.eye
            for k in range(nm):
                ck = (kind, k0 + k, 1, delta)
                if ck not in self._cache:
                    self._cache[ck] = one((k0 + k) * dl, dl)
                T = self._cache[ck] @ T
            self._cache[key] = T
        return self._cache[key]

    def stage(self, t, theta):
        m = self.mass(t)
        return np.linalg.solve(np.diag(m) + theta * self.K(t), np.diag(m))

    def sd(self, t, s):
        S = self.stage(t, GAMMA * s)
        return S @ (self.eye + CC * (S - self.eye))

    def corr(self, t2, tau, Am):
        S = self.stage(t2, GAMMA * tau)
        U1 = S @ (self.eye + GAMMA * tau * Am)
        k1 = (U1 - self.eye) / (GAMMA * tau)
        return S @ (self.eye + (1.0 - GAMMA) * tau * k1 + GAMMA * tau * Am)

    def step(self, form, t, tau, Tm, eta=1.0):
        eye = self.eye
        if form == "plain":
            return self.corr(t + tau, tau, (Tm - eye) / tau)
        if form in ("P1b", "R1"):
            ub = self.stage(t, 0.5 * tau)
            us = Tm @ ub + ((self.mass(t) / self.mass(t + tau)) ** eta)[:, None] * (eye - ub)
            return self.sd(t + tau, tau) @ us if form == "R1" else self.corr(t + tau, tau, (us - eye) / tau)
        if form == "R1p":
            return self.sd(t + tau, tau) @ Tm
        if form == "R2":
            return self.sd(t + tau, 0.5 * tau) @ Tm @ self.sd(t, 0.5 * tau)
        raise ValueError(form)

    def mnorm(self, S, t0, t1):
        return float(np.linalg.norm((np.sqrt(self.mass(t1))[:, None] * S) / np.sqrt(self.mass(t0))[None, :], 2))

    def u0(self):
        y = (self.i + 0.5) * self.h
        return 0.3 + np.sin(2 * np.pi * y) + 0.5 * np.cos(4 * np.pi * y + 0.4)

    def run(self, form, j, kind, t_end=T_END, inflate=0.0):
        tau = self.h / (2.0 * j)
        ns = int(round(t_end / tau))
        assert abs(ns * tau - t_end) <= 1e-13
        u = self.u0()
        for s in range(ns):
            u = (1.0 + inflate) * (self.step(form, s * tau, tau, self.transport(kind, s * tau, tau)) @ u)
        return u

    def err(self, u, ref, t_end=T_END):
        return float(np.sqrt((self.mass(t_end) * (u - ref) ** 2).sum()))


def orders(e):
    return [math.log2(e[i] / e[i + 1]) for i in range(len(e) - 1)]


def local_defect(md, form, t0, tau1, eta=1.0):
    out = []
    for tau in (tau1, 0.5 * tau1):
        out.append((md.step(form, t0, tau, md.transport("ex", t0, tau), eta=eta) - md.flow(t0, tau, with_L=True)) / tau**2)
    return 2.0 * out[1] - out[0]


def defect_formulas(md, t0, eps=1e-7):
    A, L = md.A(t0), md.L(t0)
    Ld = (md.L(t0 + eps) - md.L(t0 - eps)) / (2 * eps)
    Kd = (md.K(t0 + eps) - md.K(t0 - eps)) / (2 * eps)
    mk = -Kd / md.mass(t0)[:, None]                                  # −M⁻¹ K̇
    md_m = (md.mass(t0 + eps) - md.mass(t0 - eps)) / (2 * eps) / md.mass(t0)
    return {"plain": 0.5 * (Ld - A @ L), "P1b": 0.5 * mk, "R1": 0.5 * (L @ A + mk), "R1p": 0.5 * (Ld + L @ A - A @ L), "R2": np.zeros_like(A),
            "_mass_term": 0.5 * md_m[:, None] * L}


def smooth_t0(md):
    """折れ・跳びの無い時刻（界面が、面・中心から 0.2 h 以上離れている）。"""
    t0 = 0.3 * md.h
    for _ in range(8):
        x = np.mod(md.pos(t0) / (0.5 * md.h), 1.0)
        if 0.3 <= x <= 0.7:
            return t0
        t0 += 0.07 * md.h
    raise RuntimeError("smooth_t0")


def window_sup(md, form, kind, C=0.37, starts=30, length=60, inflate=0.0):
    """1 ステップのノルムの最大と、窓の積のノルムの上限（始め `starts` 通り × 長さ `length` まで）。d1・s1 だけ（刻みが δ の倍数でないので）。"""
    tau = C * md.h
    one, sup = 0.0, 0.0
    S = [(1.0 + inflate) * md.step(form, k * tau, tau, md.transport(kind, k * tau, tau)) for k in range(starts + length)]
    for k in range(starts + length):
        one = max(one, md.mnorm(S[k], k * tau, (k + 1) * tau))
    for s in range(starts):
        Pm = md.eye
        for k in range(s, s + length):
            Pm = S[k] @ Pm
            sup = max(sup, md.mnorm(Pm, s * tau, (k + 1) * tau))
    return one, sup


def kink_ratio(md, js=(2, 4, 8, 16)):
    ref = md.run("R2", JREF, "dm")
    e = [md.err(md.run("R2", j, "dm"), ref) / (md.h / (2.0 * j)) ** 2 for j in js]
    return max(e) / min(e), e


# ----------------------------------------------------------- 道具の行 -----------------------------------------------------------
def tools():
    ok = {}
    md = M1D(32, 1e3, 55.0, PHASES[1])
    w = []
    for t, tau in ((0.0, 0.37 * md.h), (0.011, 0.9 * md.h), (0.2, 0.05 * md.h)):
        m, mf, m2 = md.mass(t), md.swept(t, tau), md.mass(t + tau)
        Td, Ts = md.Td(t, tau), md.Ts(t, tau)
        sv = np.linalg.svd((np.sqrt(m2)[:, None] * Ts) / np.sqrt(m)[None, :], compute_uv=False)
        w.append((float(np.abs(m2 - (m + mf - np.roll(mf, -1))).max()), float(np.abs(Td.sum(1) - 1).max()), float(np.abs(m2 @ Td - m).max()),
                  md.mnorm(Td, t, t + tau) - 1.0, float(np.abs(Ts.sum(1) - 1).max()), float(np.abs(m2 @ Ts - m).max()), float(np.abs(sv - 1).max())))
    w = np.array(w).max(0)
    ok["U1"] = w[0] <= 1e-13 and w[1] <= 1e-12 and w[2] <= 1e-13 and w[3] <= 1e-12 and w[4] <= 1e-9 and w[5] <= 1e-12 and w[6] <= 1e-9
    print("(U1) 幾何 %.1e ｜ d1：一様 %.1e、運動量 %.1e、ノルム − 1 = %.1e ｜ s1：一様 %.1e、運動量 %.1e、特異値 − 1 の最大 %.1e  %s" % (*w, "当たり" if ok["U1"] else "外れ"))
    sn = max(md.mnorm(md.stage(t, th), t, t) for t in (0.0, 0.013) for th in (1e-4, 1e-2, 1.0)) - 1.0
    ms = M1D(32, 10.0, 55.0, PHASES[1], V=0.0)
    ex = expm(T_END * ms.L(0.0)) @ ms.u0()
    od = {f: orders([ms.err(ms.run(f, j, "id"), ex) for j in JS])[-2:] for f in FORMS}
    ok["U2"] = sn <= 1e-12 and all(1.9 <= o <= 2.1 for v in od.values() for o in v)
    print("(U2) 段のノルム − 1 = %.1e。界面が動かない時の次数（最後の 2 組）：%s  %s" % (sn, "、".join("%s %.2f・%.2f" % (k, *v) for k, v in od.items()), "当たり" if ok["U2"] else "外れ"))
    t0 = smooth_t0(md)
    tw = 8 * md.delta
    k0 = round(t0 / md.delta)
    t0 = k0 * md.delta
    exm = md.flow(t0, tw, with_L=False, nsub=64)
    d1 = float(np.abs(md.transport("dm", t0, tw) - exm).max())
    d2 = float(np.abs(md.transport("dm", t0, tw, delta=md.delta / 2) - exm).max())
    ok["U3"] = 1.8 <= d1 / d2 <= 2.2
    print("(U3) 生成子：dm − ex の最大（δ・δ/2）%.3e・%.3e（比 %.2f）  %s" % (d1, d2, d1 / d2, "当たり" if ok["U3"] else "外れ"))
    u4 = 0.0
    for n in GRIDS:
        for a in PHASES:
            mm = M1D(n, 10.0, 55.0, a)
            for j in JS + (JREF,):
                tau = mm.h / (2.0 * j)
                u4 = max(u4, abs(round(T_END / tau) * tau - T_END), abs(mm.pos(round(T_END / tau) * tau) - (0.25 + a / n + T_END)))
    al = max(abs(a * MICRO - round(a * MICRO)) for a in PHASES)
    ok["U4"] = u4 <= 1e-13 and al <= 1e-12
    print("(U4) 比べる時刻と終わりの界面の位置の食い違いの最大 %.1e、a·256 の整数からのずれ %.1e  %s" % (u4, al, "当たり" if ok["U4"] else "外れ"))
    t0 = smooth_t0(md)
    tau1 = 2.5e-7
    D1, Dh, D0 = (local_defect(md, "P1b", t0, tau1, eta=e) for e in (1.0, 0.5, 0.0))
    fm = defect_formulas(md, t0)
    lin = float(np.linalg.norm(Dh - D1) / np.linalg.norm(D0 - D1))
    mt = float(np.linalg.norm((D1 - D0) - fm["_mass_term"]) / np.linalg.norm(fm["_mass_term"]))
    ok["S1 感度"] = 0.45 <= lin <= 0.55 and mt <= 0.03
    print("(S1 感度) 掛け戻しの族：欠けの差の比（η = 0.5 ÷ η = 0）%.3f、η = 1 と 0 の差と式 ½(ṁ/m)L の食い違い（相対）%.2e  %s" % (lin, mt, "当たり" if ok["S1 感度"] else "外れ"))
    _, s0 = window_sup(md, "R2", "d1", starts=4, length=10)
    _, s1 = window_sup(md, "R2", "d1", starts=4, length=10, inflate=1e-6)
    ok["S2 感度"] = abs(s0 - 1.0) <= 1e-9 and s1 > 1.0 + 5e-6
    print("(S2 感度) R2（d1）の窓の積の上限 − 1 = %.1e。輸送を 1 + 1e-6 倍すると %.2e  %s" % (s0 - 1.0, s1 - 1.0, "当たり" if ok["S2 感度"] else "外れ"))
    beta = 2.0
    ra, _ = kink_ratio(M1D(32, 1.0, 1.0, 0.0, kink=(beta, 3.0 / 32.0)))
    rm = [kink_ratio(M1D(32, 1.0, 1.0, 0.0, kink=(beta, (3.0 + sh) / 32.0)))[0] for sh in PHASES[1:]]
    r0, _ = kink_ratio(M1D(32, 1.0, 1.0, 0.0))
    ok["S3 感度"] = ra <= 1.1 and r0 <= 1.1 and min(rm) >= 1.3
    print("(S3 感度) 人工の折れ（1 回、β = %g）：誤差 ÷ τ² の最大 ÷ 最小（j = 2〜16）：折れ無し %.3f、境に合う %.3f、合わない %s  %s" % (
        beta, r0, ra, "・".join("%.3f" % x for x in rm), "当たり" if ok["S3 感度"] else "外れ"))
    fin = True
    mm = M1D(16, 1e3, 55.0, PHASES[1])
    for f in FORMS:
        for kind in ("d1", "dm", "s1", "sm"):
            fin = fin and bool(np.isfinite(mm.run(f, 1, kind)).all())
        fin = fin and bool(np.isfinite(local_defect(mm, f, smooth_t0(mm), 2.5e-7)).all())
        fin = fin and all(math.isfinite(x) for x in window_sup(mm, f, "d1", starts=2, length=3))
    ok["U5"] = bool(fin)
    print("(U5) 通し（値は出さない）：有限 %s  %s" % (fin, "当たり" if ok["U5"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k_, "当たり" if v else "外れ") for k_, v in ok.items()))
    return ok


CONFIGS = ((10.0, 1.0), (10.0, 55.0), (1e3, 1.0), (1e3, 55.0))


def main():
    res = {}
    # ---- (LL) 局所の欠け ----
    worst = 0.0
    for ratio, mur in CONFIGS:
        md = M1D(32, ratio, mur, PHASES[1])
        t0 = smooth_t0(md)
        fm = defect_formulas(md, t0)
        s0 = float(np.linalg.norm(fm["R1p"]))
        row = []
        for f in FORMS:
            Dn = local_defect(md, f, t0, 2.5e-7)
            nf = float(np.linalg.norm(fm[f]))
            sc = nf if nf > 1e-9 * s0 else s0
            rel = float(np.linalg.norm(Dn - fm[f])) / sc
            worst = max(worst, rel)
            row.append("%s ‖D‖ 数値 %.3e・式 %.3e（差 ÷ 物差し %.1e）" % (f, float(np.linalg.norm(Dn)), nf, rel))
        print("(LL) 密度比 %g、粘度比 %g：%s" % (ratio, mur, " ｜ ".join(row)))
    res["LL1"] = worst <= 0.03
    print("    (LL1) 差 ÷ 物差し の最大 %.2e" % worst)
    # ---- (NN) ノルム ----
    nn1, nn2 = 0.0, None
    for ratio, mur in CONFIGS:
        md = M1D(32, ratio, mur, PHASES[1])
        row = []
        for f in FORMS:
            one, sup = window_sup(md, f, "d1")
            row.append("%s %.6f・%.6f" % (f, one, sup))
            if f in ("R1p", "R2"):
                nn1 = max(nn1, one - 1.0, sup - 1.0)
            if f == "plain" and ratio == 1e3 and mur == 1.0:
                nn2 = one
        print("(NN) 密度比 %g、粘度比 %g：1 ステップの最大・窓の積の上限：%s" % (ratio, mur, "、".join(row)))
    res["NN1"] = nn1 <= 1e-9
    res["NN2"] = nn2 >= 1.2
    # ---- (GG) 固定の格子での時間の次数 ----
    g1, g2, cm = True, True, 0.0
    for ratio, mur in CONFIGS:
        for a in (PHASES[0], PHASES[1], PHASES[3]):
            md = M1D(32, ratio, mur, a)
            ref = md.run("R2", JREF, "dm")
            p0 = float((md.mass(0.0) * md.u0()).sum())
            pa = float((md.mass(0.0) * np.abs(md.u0())).sum())
            for kind in ("dm", "d1"):
                row = []
                for f in FORMS:
                    us = [md.run(f, j, kind) for j in JS]
                    e = [md.err(u, ref) for u in us]
                    o = orders(e)
                    cm = max(cm, max(abs(float((md.mass(T_END) * u).sum()) - p0) / pa for u in us))
                    row.append("%s %.2e（%s）" % (f, e[-1], "・".join("%.2f" % x for x in o)))
                    if kind == "dm" and f == "R2":
                        g1 = g1 and o[-1] >= 1.5
                    if kind == "dm" and f in ("plain", "R1"):
                        g2 = g2 and o[-1] <= 1.5
                print("(GG) 密度比 %g、粘度比 %g、a = %.4f、輸送 %s：j = 16 の誤差（次数 j = 1 → 16）：%s" % (ratio, mur, a, kind, " ｜ ".join(row)))
    res["GG1"], res["GG2"], res["CC1"] = bool(g1), bool(g2), cm <= 1e-11
    print("    (CC1) 運動量の変化（相対）の最大 %.1e" % cm)
    # ---- (KK) 不規則の出所 ----
    k1, cnt2, k4, cnt3 = True, 0, True, 0
    for n in GRIDS:
        for a in PHASES:
            md = M1D(n, 10.0, 55.0, a)
            ref = md.run("R2", JREF, "sm")
            out = {}
            for kind in ("s1", "sm"):
                e = [md.err(md.run("R2", j, kind), ref) for j in JS]
                tj = [md.h / (2.0 * j) for j in JS]
                et = [e[k] / tj[k] ** 2 for k in range(1, len(JS))]
                R = max(et) / min(et)
                o = orders(e[1:])
                slope = float(np.polyfit(np.log(tj[1:]), np.log(e[1:]), 1)[0])
                out[kind] = (R, o, slope, e)
            R, o, slope, e = out["s1"]
            if a == 0.0:
                k1 = k1 and R <= 1.3 and all(1.8 <= x <= 2.2 for x in o)
            else:
                cnt2 += R >= 1.3
                k4 = k4 and slope >= 1.5
                cnt3 += out["sm"][0] <= 1.3
            print("(KK) n = %d、a = %.4f：s1：誤差 %s、次数（j = 2 → 16）%s、R = %.3f、傾き %.2f ｜ sm：次数 %s、R = %.3f、傾き %.2f" % (
                n, a, "・".join("%.2e" % x for x in e), "・".join("%.2f" % x for x in o), R, slope,
                "・".join("%.2f" % x for x in out["sm"][1]), out["sm"][0], out["sm"][2]))
    res["K1"], res["K2"], res["K4"] = bool(k1), cnt2 >= 9, bool(k4)
    print("    (K2) 合わない 12 行のうち、s1 で R ≥ 1.3 の行 %d。(K3) sm で R ≤ 1.3 の行 %d" % (cnt2, cnt3))
    print("    (K3) 読み：%s" % ("出所は、1 ステップの輸送が、質量の流束の跳びをまたぐこと" if cnt3 >= 9 else ("粘性の段の係数（質量・粘度）の折れも出所" if cnt3 <= 3 else "両方か、定まらない")))
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v else "外れ") for k_, v in res.items()))


if __name__ == "__main__":
    from _template import entry
    entry(tools, main)
