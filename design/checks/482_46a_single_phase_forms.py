"""#482 順 46 の (I)：時間の形の比べ（単相・2 次元・周期・射影つきの小さい模型）。門つき（`_template.entry`：感度の行が無ければ、読む行を流さない）。

何を確かめるか
  試作の時間の形（P1c：`prototypes/mac_v3/s1v3.py` の `step` と `p1b.py` の `transport_step`）と、補正の段の入力を「輸送した後の速度」に替えた形について、
  **固定の格子での、1 ステップの局所の誤差の τ² の係数（欠け）**を式で導き、数値と比べる。あわせて、固定の格子での時間の次数、運動エネルギーのノルム、運動量。
  二相・動く質量は、この台本では扱わない（(II)：`482_46b`）。

模型（D の小さい模型。試作のコードではない）
  N × N の周期の MAC の格子（N = 12）、密度 1、粘性 ν。発散 D、勾配 G = −Dᵀ、射影 P = I − G(DG)⁺D、ラプラシアン Λ（P と可換）。
  段の解き 𝒮(r; θ) = (I − θνΛ)⁻¹ P r（試作の `StageSolver.solve` の、密度 1・周期での形）。
  輸送 T(U; τ)：運ぶ流束 U（発散 0）での、成分ごと・流束の形・提供側の値の輸送。A_d(U) を、その半離散の作用素（行列）として、
    FE：T = I + τ A_d(U)（1 ステップの前進。試作の提供側の輸送の形）、 EXP：T = exp(τ A_d(U))（時間について厳密な輸送。κ = 1）。
  一様な流れ (0.8, 0.5) に、渦の成分（大きさ 0.2 まで）を足す：運ぶ速度は全て正で、風上の向きが変わらない（A_d(U) は U の 1 次式）。
  半離散の式：u′ = N(u) = P A_d(u) u + νΛu。参照は RK4（細かい刻み）。

時間の形（1 ステップ。γ = 1 − 1/√2、c = (1 − γ)/γ。S1 の補正：U1 = 𝒮(uⁿ + γτa; γτ)、k1 = (U1 − uⁿ)/(γτ)、U2 = 𝒮(uⁿ + (1 − γ)τk1 + γτa; γτ)。
  SDIRK(r; s)：U1 = 𝒮(r; γs)、U2 = 𝒮(r + c(U1 − r); γs)。どの形も、予測の段は試作と同じ：a_c = A_d(uⁿ)uⁿ、U^h = 𝒮(uⁿ + (τ/2)a_c; τ/2)、T = T(U^h; τ)）
    plain：u⋆ = T uⁿ、a = (u⋆ − uⁿ)/τ、S1 の補正。
    P1b  ：ũ_b = 𝒮(uⁿ; τ/2)、u⋆ = T ũ_b + (uⁿ − ũ_b)、S1 の補正。
    P1c  ：ũ_d = ũ_b − (τ/2)(I − P)a_c（= ũ_b − (τ/2)G(p_P − p_b)：密度 1 では厳密に同じ）、u⋆ = T ũ_d + (uⁿ − ũ_d)、S1 の補正。
    R1   ：u⋆ は P1c と同じ。補正の段の入力だけを替える：uⁿ⁺¹ = SDIRK(u⋆; τ)。
    R1p  ：u⋆ = T uⁿ、uⁿ⁺¹ = SDIRK(u⋆; τ)（輸送 → 粘性と圧力、の鎖）。
    R2   ：u₁ = SDIRK(uⁿ; τ/2)、uⁿ⁺¹ = SDIRK(T u₁; τ/2)（対称な鎖：#518 の 8.3 節の (35-A)）。
    R2c  ：u₁ = SDIRK(uⁿ; τ/2)、uⁿ⁺¹ = SDIRK(T(u₁ − (τ/2)(I − P)a_c); τ/2)（対称な鎖の、運ぶ土台に、移流の圧力の勾配を入れた形）。

導出（この台本の頭に固定する式。L = νΛ、A = A_d(uⁿ)、u = uⁿ。κ = 1（EXP）、κ = 0（FE）。A′ の項は、どの形も U^h を通じて正しく持つ）
  厳密な流れの τ² の係数：E₂ = ½[(PA + L)² u + P A′[N(u)] u]。各形の τ² の係数から E₂ を引いた「欠け」d（局所の誤差 = d τ² + O(τ³)）：
    P1c ：d = ½(κ − 1) P A² u
    P1b ：d = ½ P A (κ − P) A u                      （κ = 1 で ½ P A (I − P) A u：移流の圧力の勾配を運ぶ項が無い）
    plain：d = ½[P A (κ − P) A − P A L] u
    R1  ：d = ½[L P A + (κ − 1) P A²] u
    R1p ：d = ½[L P A − P A L + P A (κ − P) A] u
    R2  ：d = ½ P A (κ − P) A u                      （P1b と同じ）
    R2c ：d = ½(κ − 1) P A² u                        （P1c と同じ）

2 段の実行
  1 段目 `--tools`（答えの分かっている行・感度の行・通し。値は、道具の物だけを出す）
    (T1) 作用素：P² = P、Pᵀ = P、DP = 0、PΛ = ΛP（1e-9）。
    (T2) 輸送：A_d(U)1 = 0（一様を保つ）、列の和 = 0（運動量）、A_d + A_dᵀ の最大の固有値 ≤ 1e-9、‖I + τA_d‖₂ ≤ 1 + 1e-12（最も大きい τ）、‖exp(τA_d)‖₂ ≤ 1 + 1e-12。
    (T3) 段：𝒮(r) = 𝒮(Pr)（1e-12）、‖𝒮‖₂ ≤ 1 + 1e-12。SDIRK を拡散だけ（輸送なし）の式に当てた時、どの形も 2 次（[1.9, 2.1]。厳密解は行列の指数）。
    (T4) 参照：RK4 の刻みを半分にした差 ≤ 1e-10。参照の間じゅう、運ぶ速度の最小 > 0.2。比べる時刻：n τ = T（1e-14）。
    (T5) 一様な流れは、どの形でも 1 ステップで変わらない（1e-13）。ν = 0 では R1 ≡ P1c、R1p ≡ plain（1e-12。粘性が無ければ、入力の替えは何も変えない）。
    (S1 感度) Δt の 1 次の項が見える事：土台を ũ_b − η(τ/2)(I − P)a_c とした族（η = 1：P1c、η = 0：P1b）で、局所の誤差の τ² の係数の、P1c との差のノルムが、
         η = 0.5 で η = 0 の [0.45, 0.55] 倍（入れた効果に比例して読みが変わる）。かつ、η = 0 の局所の誤差が、P1c の局所の誤差（EXP）の 10 倍以上（同じ τ）。
    (S2 感度) ノルムの読み：読む量は、運ぶ流束を凍結した 1 ステップの行列（線形化：a_c の運ぶ速度も凍結）の 2-ノルム。輸送を、わざと拡大する物
         （FE を、刻み 4 倍〔クーラン数の和が 1 を超える〕で）に替えると、R2 の行列のノルムの読みが 1 + 1e-3 を超える。替えなければ 1（1e-12）。
         （最初の形〔走らせた間の ‖uⁿ⁺¹‖/‖uⁿ‖ の最大〕は、1 + 1e-6 倍の拡大を入れても読みが 1 を超えず〔粘性の減衰 2e-4 に隠れる〕、感度の行が外れたので、読む量を替えた。）
    (T6) 通し（値は出さない）：読む行の全ての組を n = 4 で。

  1 段目の実行の記録（見込みの固定より前。`--tools` を単独の命令で流し、終了の値 0 を確かめた。約 2 秒。1 回目は (S2 感度) が外れ〔上の注〕、読む量を替えた後の 2 回目）
    (T1) 作用素（P² = P、対称、DP = 0、PΛ = ΛP）の食い違いの最大 1.9e-15  当たり
    (T2) 輸送：一様 3.6e-15、運動量 3.6e-15、対称の部分の最大の固有値 9.2e-14、‖I + τA_d‖ − 1 = -2.2e-16、‖exp(τA_d)‖ − 1 = 6.7e-16  当たり
    (T3) 段：𝒮(r) − 𝒮(Pr) = 4.6e-15、‖𝒮‖ − 1 = 6.7e-16。拡散だけの時の次数（最後の 2 組）：P1c 2.01・2.00、R1 2.01・2.00、R2 2.00・2.00  当たり
    (T4) 参照：刻みを半分にした差 1.8e-14、運ぶ速度の最小 0.326、n τ − T の最大 0.0e+00  当たり
    (T5) 一様な流れの変化 2.4e-15。ν = 0：R1 − P1c = 1.8e-15、R1p − plain = 2.6e-15  当たり
    (S1 感度) 土台の族：欠けの差のノルムの比（η = 0.5 ÷ η = 0）0.500、局所の誤差の比（η = 0 ÷ η = 1、τ = 1e-3）15.3  当たり
    (S2 感度) R2 の 1 ステップの行列のノルム − 1：そのまま -2.2e-16、輸送を拡大する物に替えると 5.684e-01。行列と 1 ステップの一致（一様な流れ）2.3e-15  当たり
    (T6) 通し（値は出さない）：有限 True  当たり
    道具の行：(T1) 当たり  (T2) 当たり  (T3) 当たり  (T4) 当たり  (T5) 当たり  (S1 感度) 当たり  (S2 感度) 当たり  (T6) 当たり

  2 段目（引数なし。門を通る）の見込み（道具の記録のコミット 1961041 より後、実行より前に固定。線は動かさない）
    道具の行から分かっている大きさ：P1b の欠け（τ² の項）は、τ = 1e-3 で P1c の局所の誤差（τ³ の項）の 15 倍。つまり、この流れでは、τ ≳ 0.015 で τ³ の項の方が大きい。
      ⇒ 大域の「次数」は、欠けの在る形でも 1 と 2 の間に見えうるので、**次数には線を置かない（記録だけ）**。線は、局所の欠け（L）と、Δt の 1 次の係数のベクトル（G）に置く。
    (L1) 局所の欠け：2 つの状態（始めの場、参照で t = 0.1 まで進めた場）× 形 7 × 輸送 2 の 28 行の全てで、‖d（数値）− d（頭の注の式）‖ ÷ 物差し ≤ 0.03。
         物差し = ‖d（式）‖（0 でない時）、式が 0 の行（EXP の P1c・R2c）は ‖P1b の d（EXP）‖。d（数値）は τ = 5e-4 と 2.5e-4 の 2 点から。
    (G1) EXP：Δt の 1 次の係数 c₁ =（4E(τ/2) − E(τ)）/τ（E = T での参照との差、n = 64・128）について、‖c₁(P1c)‖ ≤ 0.1 ‖c₁(P1b)‖、‖c₁(R2c)‖ ≤ 0.1 ‖c₁(P1b)‖。
    (G2) 「P1b の欠けが戻る」：‖c₁(R2) − c₁(P1b)‖ ≤ 0.1 ‖c₁(P1b)‖（EXP・FE の両方）。
    (G3) FE：‖c₁(R2c) − c₁(P1c)‖ ≤ 0.1 ‖c₁(P1c)‖（どちらも、輸送の前進の誤差 −½PA²u だけ）。
    (E1) ノルム：運ぶ流束を凍結した 1 ステップの行列 M（発散 0 の部分空間の上：‖M P‖₂）。R1p・R2 は、τ = T/8・T/32・T/128 × 輸送 2 の全てで |‖M P‖ − 1| ≤ 1e-12。
    (E2) R2c：‖M P‖² ≤ 1 + (τ²/4)‖(I − P)A P‖² + 1e-12（この台本の中の証明：u₁ は発散 0、勾配は発散 0 の場に直交、輸送と段は非拡大）。
         P1c・P1b・plain・R1・R2c の ‖M P‖ − 1 は、記録だけ（線は置かない）。
    (C1) 運動量：n = 32 の後の Σu・Σv の変化が、形 7 × 輸送 2 の全てで 1e-12 以下。
    読み方（先に決める）
      L1 が当たり → 頭の注の「欠け」の式を、この模型の事実として表に書く（P1b の欠けが R2 に戻る事、R2c・P1c に無い事を含む）。
      L1 が外れ → 外れた行を事実として書き、式は使わない（導出を直すのはその後）。
      G1〜G3 は、局所の欠けが大域の係数に同じ形で現れるかの確かめ。E・C は 14 節でなく、順 46 の節の (a)・(c) の表に入れる。

  2 段目の実行の記録（b19543c の後。門を通して流した。約 17 秒）
    (L) 始めの場、EXP、plain：‖d（数値）‖ = 1.3336e+01、‖d（式）‖ = 1.3336e+01、差 ÷ 物差し = 3.60e-06
    (L) 始めの場、EXP、P1b：‖d（数値）‖ = 3.1348e-01、‖d（式）‖ = 3.1349e-01、差 ÷ 物差し = 7.54e-05
    (L) 始めの場、EXP、P1c：‖d（数値）‖ = 2.3656e-05、‖d（式）‖ = 0.0000e+00、差 ÷ 物差し = 7.55e-05
    (L) 始めの場、EXP、R1：‖d（数値）‖ = 1.3405e+01、‖d（式）‖ = 1.3405e+01、差 ÷ 物差し = 6.96e-06
    (L) 始めの場、EXP、R1p：‖d（数値）‖ = 9.4279e-01、‖d（式）‖ = 9.4281e-01、差 ÷ 物差し = 3.07e-05
    (L) 始めの場、EXP、R2：‖d（数値）‖ = 3.1349e-01、‖d（式）‖ = 3.1349e-01、差 ÷ 物差し = 2.86e-05
    (L) 始めの場、EXP、R2c：‖d（数値）‖ = 7.3903e-06、‖d（式）‖ = 0.0000e+00、差 ÷ 物差し = 2.36e-05
    (L) 始めの場、FE、plain：‖d（数値）‖ = 5.3592e+01、‖d（式）‖ = 5.3592e+01、差 ÷ 物差し = 2.42e-06
    (L) 始めの場、FE、P1b：‖d（数値）‖ = 4.6379e+01、‖d（式）‖ = 4.6379e+01、差 ÷ 物差し = 2.97e-06
    (L) 始めの場、FE、P1c：‖d（数値）‖ = 4.6544e+01、‖d（式）‖ = 4.6544e+01、差 ÷ 物差し = 2.96e-06
    (L) 始めの場、FE、R1：‖d（数値）‖ = 4.2417e+01、‖d（式）‖ = 4.2418e+01、差 ÷ 物差し = 3.48e-06
    (L) 始めの場、FE、R1p：‖d（数値）‖ = 4.6350e+01、‖d（式）‖ = 4.6350e+01、差 ÷ 物差し = 2.84e-06
    (L) 始めの場、FE、R2：‖d（数値）‖ = 4.6379e+01、‖d（式）‖ = 4.6379e+01、差 ÷ 物差し = 2.84e-06
    (L) 始めの場、FE、R2c：‖d（数値）‖ = 4.6544e+01、‖d（式）‖ = 4.6544e+01、差 ÷ 物差し = 2.83e-06
    (L) t = 0.1 の場、EXP、plain：‖d（数値）‖ = 5.9777e+00、‖d（式）‖ = 5.9777e+00、差 ÷ 物差し = 3.24e-06
    (L) t = 0.1 の場、EXP、P1b：‖d（数値）‖ = 6.5360e-02、‖d（式）‖ = 6.5363e-02、差 ÷ 物差し = 1.32e-04
    (L) t = 0.1 の場、EXP、P1c：‖d（数値）‖ = 8.6955e-06、‖d（式）‖ = 0.0000e+00、差 ÷ 物差し = 1.33e-04
    (L) t = 0.1 の場、EXP、R1：‖d（数値）‖ = 5.9825e+00、‖d（式）‖ = 5.9825e+00、差 ÷ 物差し = 5.41e-06
    (L) t = 0.1 の場、EXP、R1p：‖d（数値）‖ = 2.6587e-01、‖d（式）‖ = 2.6588e-01、差 ÷ 物差し = 2.27e-05
    (L) t = 0.1 の場、EXP、R2：‖d（数値）‖ = 6.5362e-02、‖d（式）‖ = 6.5363e-02、差 ÷ 物差し = 3.01e-05
    (L) t = 0.1 の場、EXP、R2c：‖d（数値）‖ = 1.7874e-06、‖d（式）‖ = 0.0000e+00、差 ÷ 物差し = 2.73e-05
    (L) t = 0.1 の場、FE、plain：‖d（数値）‖ = 2.5899e+01、‖d（式）‖ = 2.5899e+01、差 ÷ 物差し = 1.89e-06
    (L) t = 0.1 の場、FE、P1b：‖d（数値）‖ = 2.3012e+01、‖d（式）‖ = 2.3012e+01、差 ÷ 物差し = 2.29e-06
    (L) t = 0.1 の場、FE、P1c：‖d（数値）‖ = 2.3051e+01、‖d（式）‖ = 2.3051e+01、差 ÷ 物差し = 2.28e-06
    (L) t = 0.1 の場、FE、R1：‖d（数値）‖ = 2.1482e+01、‖d（式）‖ = 2.1482e+01、差 ÷ 物差し = 2.67e-06
    (L) t = 0.1 の場、FE、R1p：‖d（数値）‖ = 2.3009e+01、‖d（式）‖ = 2.3009e+01、差 ÷ 物差し = 2.18e-06
    (L) t = 0.1 の場、FE、R2：‖d（数値）‖ = 2.3012e+01、‖d（式）‖ = 2.3012e+01、差 ÷ 物差し = 2.16e-06
    (L) t = 0.1 の場、FE、R2c：‖d（数値）‖ = 2.3051e+01、‖d（式）‖ = 2.3051e+01、差 ÷ 物差し = 2.16e-06
    (L1) 差 ÷ 物差し の最大 1.33e-04
    (G) EXP、plain：誤差 1.568e-03・7.589e-04・3.737e-04・1.854e-04・9.238e-05（次数 1.05・1.02・1.01・1.01）｜ ‖c₁‖ = 4.9089e-02
    (G) EXP、P1b：誤差 5.199e-05・1.575e-05・6.075e-06・2.775e-06・1.353e-06（次数 1.72・1.37・1.13・1.04）｜ ‖c₁‖ = 7.1628e-04
    (G) EXP、P1c：誤差 4.818e-05・1.173e-05・2.894e-06・7.186e-07・1.790e-07（次数 2.04・2.02・2.01・2.00）｜ ‖c₁‖ = 1.7810e-06
    (G) EXP、R1：誤差 1.504e-03・7.453e-04・3.705e-04・1.846e-04・9.215e-05（次数 1.01・1.01・1.00・1.00）｜ ‖c₁‖ = 4.9067e-02
    (G) EXP、R1p：誤差 3.742e-05・1.779e-05・8.732e-06・4.334e-06・2.160e-06（次数 1.07・1.03・1.01・1.00）｜ ‖c₁‖ = 1.1486e-03
    (G) EXP、R2：誤差 2.276e-05・1.082e-05・5.359e-06・2.678e-06・1.340e-06（次数 1.07・1.01・1.00・1.00）｜ ‖c₁‖ = 7.1561e-04
    (G) EXP、R2c：誤差 9.136e-06・2.252e-06・5.586e-07・1.391e-07・3.470e-08（次数 2.02・2.01・2.01・2.00）｜ ‖c₁‖ = 2.2950e-07
    (G) FE、plain：誤差 8.733e-03・3.957e-03・1.891e-03・9.248e-04・4.574e-04（次数 1.14・1.07・1.03・1.02）｜ ‖c₁‖ = 2.4134e-01
    (G) FE、P1b：誤差 7.879e-03・3.611e-03・1.731e-03・8.478e-04・4.196e-04（次数 1.13・1.06・1.03・1.01）｜ ‖c₁‖ = 2.2149e-01
    (G) FE、P1c：誤差 7.899e-03・3.619e-03・1.735e-03・8.496e-04・4.205e-04（次数 1.13・1.06・1.03・1.01）｜ ‖c₁‖ = 2.2196e-01
    (G) FE、R1：誤差 7.389e-03・3.429e-03・1.651e-03・8.098e-04・4.011e-04（次数 1.11・1.05・1.03・1.01）｜ ‖c₁‖ = 2.1189e-01
    (G) FE、R1p：誤差 7.859e-03・3.607e-03・1.730e-03・8.476e-04・4.196e-04（次数 1.12・1.06・1.03・1.01）｜ ‖c₁‖ = 2.2150e-01
    (G) FE、R2：誤差 7.860e-03・3.607e-03・1.730e-03・8.476e-04・4.195e-04（次数 1.12・1.06・1.03・1.01）｜ ‖c₁‖ = 2.2149e-01
    (G) FE、R2c：誤差 7.881e-03・3.616e-03・1.734e-03・8.494e-04・4.204e-04（次数 1.12・1.06・1.03・1.01）｜ ‖c₁‖ = 2.2196e-01
    (G1) ‖c₁(P1c)‖ ÷ ‖c₁(P1b)‖ = 2.487e-03、‖c₁(R2c)‖ ÷ ‖c₁(P1b)‖ = 3.204e-04（EXP）
    (G2) ‖c₁(R2) − c₁(P1b)‖ ÷ ‖c₁(P1b)‖ = 2.460e-03（EXP）・2.214e-05（FE）
    (G3) ‖c₁(R2c) − c₁(P1c)‖ ÷ ‖c₁(P1c)‖ = 2.211e-05（FE）
    (E) EXP、τ = T/8：‖M P‖ − 1：plain -3.331e-16、P1b 4.441e-16、P1c -4.441e-16、R1 8.882e-16、R1p 6.661e-16、R2 -7.772e-16、R2c -1.110e-16、（R2c の上界 √(1 + (τ²/4)‖(I−P)AP‖²) − 1 = 1.521e-04）
    (E) EXP、τ = T/32：‖M P‖ − 1：plain -1.110e-16、P1b -4.441e-16、P1c -2.220e-16、R1 -7.772e-16、R1p -3.331e-16、R2 -1.221e-15、R2c -1.221e-15、（R2c の上界 √(1 + (τ²/4)‖(I−P)AP‖²) − 1 = 9.508e-06）
    (E) EXP、τ = T/128：‖M P‖ − 1：plain 0.000e+00、P1b 2.220e-16、P1c -1.110e-16、R1 -2.220e-16、R1p 0.000e+00、R2 4.441e-16、R2c 6.661e-16、（R2c の上界 √(1 + (τ²/4)‖(I−P)AP‖²) − 1 = 5.942e-07）
    (E) FE、τ = T/8：‖M P‖ − 1：plain 0.000e+00、P1b -4.441e-16、P1c -1.443e-15、R1 4.441e-16、R1p 6.661e-16、R2 -2.220e-16、R2c -7.772e-16、（R2c の上界 √(1 + (τ²/4)‖(I−P)AP‖²) − 1 = 1.521e-04）
    (E) FE、τ = T/32：‖M P‖ − 1：plain -3.331e-16、P1b -5.551e-16、P1c 2.220e-16、R1 -7.772e-16、R1p -7.772e-16、R2 -1.110e-15、R2c -9.992e-16、（R2c の上界 √(1 + (τ²/4)‖(I−P)AP‖²) − 1 = 9.508e-06）
    (E) FE、τ = T/128：‖M P‖ − 1：plain 0.000e+00、P1b 2.220e-16、P1c -2.220e-16、R1 -3.331e-16、R1p -4.441e-16、R2 6.661e-16、R2c 8.882e-16、（R2c の上界 √(1 + (τ²/4)‖(I−P)AP‖²) − 1 = 5.942e-07）
    (C) 運動量の変化（平均の速度の差）の最大 3.2e-14
    まとめ：(L1) 当たり  (G1) 当たり  (G2) 当たり  (G3) 当たり  (E1) 当たり  (E2) 当たり  (C1) 当たり
    当たり 7（L1・G1〜G3・E1・E2・C1）。読み（先に決めた語）：頭の注の「欠け」の式を、この模型の事実として表に書く。
      EXP（時間について厳密な輸送）での ‖d‖（始めの場）：P1c 0（数値 2.4e-05）、R2c 0（7.4e-06）、P1b 0.313、R2 0.313、R1p 0.943、plain 13.3、R1 13.4。
      FE（提供側の輸送の前進）では、どの形も輸送そのものの誤差 −½PA²u（P1c：46.5）が主で、形ごとの ‖d‖ は 42.4（R1）〜53.6（plain）＝ P1c の 0.91〜1.15 倍。
      ノルム：単相では、どの形も ‖M P‖ = 1（丸め）。R2c の上界の余り（τ = T/8 で 1.5e-04）は、この模型では現れなかった。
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
N = 12
H = 1.0 / N
NN = N * N
NU = 0.02
T_END = 0.24
NS = (8, 16, 32, 64, 128)
FORMS = ("plain", "P1b", "P1c", "R1", "R1p", "R2", "R2c")
KINDS = ("EXP", "FE")


# ----------------------------------------------------------- 作用素 -----------------------------------------------------------
def split(x):
    return x[:NN].reshape(N, N), x[NN:].reshape(N, N)


def join(u, v):
    return np.concatenate([u.reshape(NN, *u.shape[2:]), v.reshape(NN, *v.shape[2:])])


def div_apply(u, v):
    """セル (i, j) の発散。u[i, j]：セル i の左の面 (i − ½, j)、v[i, j]：下の面 (i, j − ½)。"""
    return (np.roll(u, -1, 0) - u) / H + (np.roll(v, -1, 1) - v) / H


def lap_apply(w):
    return (np.roll(w, 1, 0) + np.roll(w, -1, 0) + np.roll(w, 1, 1) + np.roll(w, -1, 1) - 4.0 * w) / H**2


def adv_apply(U, V, wu, wv):
    """運ぶ流束 (U, V) での、(wu, wv) の提供側の値・流束の形の輸送の率。wu・wv は (N, N) か (N, N, k)。運ぶ速度は正（風上は固定）と仮定しない：符号で選ぶ。"""
    ex = (slice(None), slice(None)) + (None,) * (wu.ndim - 2)
    Ue = 0.5 * (U + np.roll(U, -1, 0))                               # セルの中心 (i, j)：u の双対のセルの右の面
    Fx = Ue[ex] * np.where(Ue[ex] > 0, wu, np.roll(wu, -1, 0))
    Vn = 0.5 * (np.roll(np.roll(V, 1, 0), -1, 1) + np.roll(V, -1, 1))  # 角 (i − ½, j + ½)：u の双対のセルの上の面
    Fy = Vn[ex] * np.where(Vn[ex] > 0, wu, np.roll(wu, -1, 1))
    du = -(Fx - np.roll(Fx, 1, 0)) / H - (Fy - np.roll(Fy, 1, 1)) / H
    Ue2 = 0.5 * (np.roll(np.roll(U, -1, 0), 1, 1) + np.roll(U, -1, 0))  # 角 (i + ½, j − ½)：v の双対のセルの右の面
    Gx = Ue2[ex] * np.where(Ue2[ex] > 0, wv, np.roll(wv, -1, 0))
    Vc = 0.5 * (V + np.roll(V, -1, 1))                                # セルの中心：v の双対のセルの上の面
    Gy = Vc[ex] * np.where(Vc[ex] > 0, wv, np.roll(wv, -1, 1))
    dv = -(Gx - np.roll(Gx, 1, 0)) / H - (Gy - np.roll(Gy, 1, 1)) / H
    return du, dv


def adv_rate(xU, xw):
    U, V = split(xU)
    wu, wv = split(xw)
    return join(*adv_apply(U, V, wu, wv))


_EYE = np.eye(2 * NN)
_WU = _EYE[:NN].reshape(N, N, 2 * NN)
_WV = _EYE[NN:].reshape(N, N, 2 * NN)


def adv_matrix(xU):
    U, V = split(xU)
    du, dv = adv_apply(U, V, _WU, _WV)
    return np.concatenate([du.reshape(NN, 2 * NN), dv.reshape(NN, 2 * NN)])


def _build():
    D = np.zeros((NN, 2 * NN))
    Lm = np.zeros((2 * NN, 2 * NN))
    for k in range(2 * NN):
        e = np.zeros(2 * NN)
        e[k] = 1.0
        u, v = split(e)
        D[:, k] = div_apply(u, v).ravel()
        Lm[:, k] = join(lap_apply(u), lap_apply(v))
    G = -D.T
    P = _EYE - G @ np.linalg.pinv(D @ G) @ D
    return D, G, 0.5 * (P + P.T), Lm


D_, G_, P_, LAM = _build()
_STAGE = {}


def stage(theta, nu):
    key = (round(theta, 15), nu)
    if key not in _STAGE:
        _STAGE[key] = np.linalg.solve(_EYE - theta * nu * LAM, P_)
    return _STAGE[key]


def sdirk(r, s, nu):
    S = stage(GAMMA * s, nu)
    U1 = S @ r
    return S @ (r + CC * (U1 - r))


def corrector_s1(x, a, tau, nu):
    S = stage(GAMMA * tau, nu)
    U1 = S @ (x + GAMMA * tau * a)
    k1 = (U1 - x) / (GAMMA * tau)
    return S @ (x + (1.0 - GAMMA) * tau * k1 + GAMMA * tau * a)


def step(form, x, tau, kind, nu=NU, eta=None, advect=True):
    """1 ステップ。eta：土台 ũ_b − η(τ/2)(I − P)a_c の族（form は "P1c"）。advect=False：輸送なし（道具の行）。"""
    if advect:
        ac = adv_rate(x, x)
        Uh = stage(0.5 * tau, nu) @ (x + 0.5 * tau * ac)
        A = adv_matrix(Uh)
        Tm = expm(tau * A) if kind == "EXP" else _EYE + tau * A
    else:
        ac = np.zeros_like(x)
        Tm = _EYE
    gp = ac - P_ @ ac                                                # (I − P) a_c
    if form == "plain":
        return corrector_s1(x, (Tm @ x - x) / tau, tau, nu)
    if form in ("P1b", "P1c", "R1"):
        e = (0.0 if form == "P1b" else 1.0) if eta is None else eta
        ud = stage(0.5 * tau, nu) @ x - e * 0.5 * tau * gp
        us = Tm @ ud + (x - ud)
        if form == "R1":
            return sdirk(us, tau, nu)
        return corrector_s1(x, (us - x) / tau, tau, nu)
    if form == "R1p":
        return sdirk(Tm @ x, tau, nu)
    if form in ("R2", "R2c"):
        u1 = sdirk(x, 0.5 * tau, nu)
        base = u1 - (0.5 * tau * gp if form == "R2c" else 0.0)
        return sdirk(Tm @ base, 0.5 * tau, nu)
    raise ValueError(form)


def rhs(x, nu):
    return P_ @ adv_rate(x, x) + nu * (LAM @ x)


def flow(x, t, nsub, nu=NU, track=None):
    """半離散の式の参照（RK4）。"""
    dt = t / nsub
    for _ in range(nsub):
        k1 = rhs(x, nu)
        k2 = rhs(x + 0.5 * dt * k1, nu)
        k3 = rhs(x + 0.5 * dt * k2, nu)
        k4 = rhs(x + dt * k3, nu)
        x = x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        if track is not None:
            U, V = split(x)
            track.append(min(float(U.min()), float(V.min())))
    return x


def initial(amp=1.0):
    i = np.arange(N)
    xc, yc = np.meshgrid(i * H, i * H, indexing="ij")                 # 角 (i − ½, j − ½) の座標を (i h, j h) と置く（周期なので、ずれは無関係）
    psi = amp * (0.02 * np.sin(2 * np.pi * xc) * np.sin(2 * np.pi * yc) + 0.008 * np.cos(4 * np.pi * xc + 0.3) * np.sin(2 * np.pi * yc + 0.7))
    u = 0.8 + (np.roll(psi, -1, 1) - psi) / H                          # 面 (i − ½, j)：ψ の y の差
    v = 0.5 - (np.roll(psi, -1, 0) - psi) / H
    return join(u, v)


def run(form, n, kind, nu=NU, x0=None, advect=True):
    x = initial() if x0 is None else x0.copy()
    tau = T_END / n
    for _ in range(n):
        x = step(form, x, tau, kind, nu=nu, advect=advect)
    return x


def sdirk_matrix(s, nu=NU):
    S = stage(GAMMA * s, nu)
    return S @ (_EYE + CC * (S - _EYE))


def step_matrix(form, xf, tau, kind, nu=NU, tau_transport=None):
    """運ぶ流束（U^h）と、a_c の運ぶ速度を xf で凍結した、1 ステップの行列。tau_transport：輸送だけ別の刻み（感度の行）。"""
    A0 = adv_matrix(xf)
    Uh = stage(0.5 * tau, nu) @ (xf + 0.5 * tau * (A0 @ xf))
    A = adv_matrix(Uh)
    tt = tau if tau_transport is None else tau_transport
    Tm = expm(tt * A) if kind == "EXP" else _EYE + tt * A
    GP = (_EYE - P_) @ A0
    Sh = stage(0.5 * tau, nu)

    def corr(Am):
        S = stage(GAMMA * tau, nu)
        U1 = S @ (_EYE + GAMMA * tau * Am)
        k1 = (U1 - _EYE) / (GAMMA * tau)
        return S @ (_EYE + (1.0 - GAMMA) * tau * k1 + GAMMA * tau * Am)

    if form == "plain":
        return corr((Tm - _EYE) / tau), GP
    if form in ("P1b", "P1c", "R1"):
        ud = Sh - (0.0 if form == "P1b" else 0.5 * tau) * GP
        us = Tm @ ud + (_EYE - ud)
        return (sdirk_matrix(tau, nu) @ us if form == "R1" else corr((us - _EYE) / tau)), GP
    if form == "R1p":
        return sdirk_matrix(tau, nu) @ Tm, GP
    if form in ("R2", "R2c"):
        D1 = sdirk_matrix(0.5 * tau, nu)
        return D1 @ Tm @ (D1 - (0.5 * tau * GP if form == "R2c" else 0.0)), GP
    raise ValueError(form)


def orders(e):
    return [math.log2(e[i] / e[i + 1]) for i in range(len(e) - 1)]


def local_defect(form, kind, x0, tau1=2e-3, eta=None):
    """局所の誤差 ℓ(τ) = 1 ステップ − 参照の流れ。ℓ = d τ² + e τ³ として、τ と τ/2 から d を出す。"""
    out = []
    for tau in (tau1, 0.5 * tau1):
        out.append((step(form, x0, tau, kind, eta=eta) - flow(x0, tau, 8)) / tau**2)
    return 2.0 * out[1] - out[0], out[1] * (0.5 * tau1) ** 2


def defect_formulas(x0):
    A = adv_matrix(x0)
    L = NU * LAM
    Au = A @ x0
    out = {}
    for kind, kap in (("EXP", 1.0), ("FE", 0.0)):
        pa2 = P_ @ (A @ Au)
        papa = P_ @ (A @ (P_ @ Au))
        pal = P_ @ (A @ (L @ x0))
        lpa = L @ (P_ @ Au)
        out[("P1c", kind)] = 0.5 * (kap - 1.0) * pa2
        out[("P1b", kind)] = 0.5 * (kap * pa2 - papa)
        out[("plain", kind)] = 0.5 * (kap * pa2 - papa - pal)
        out[("R1", kind)] = 0.5 * (lpa + (kap - 1.0) * pa2)
        out[("R1p", kind)] = 0.5 * (lpa - pal + kap * pa2 - papa)
        out[("R2", kind)] = 0.5 * (kap * pa2 - papa)
        out[("R2c", kind)] = 0.5 * (kap - 1.0) * pa2
    return out


def norm(x):
    return float(np.sqrt(H * H * (x @ x)))


# ----------------------------------------------------------- 道具の行 -----------------------------------------------------------
def tools():
    ok = {}
    t1 = max(np.abs(P_ @ P_ - P_).max(), np.abs(P_ - P_.T).max(), np.abs(D_ @ P_).max() * H, np.abs(P_ @ LAM - LAM @ P_).max() * H**2)
    ok["T1"] = t1 <= 1e-9
    print("(T1) 作用素（P² = P、対称、DP = 0、PΛ = ΛP）の食い違いの最大 %.1e  %s" % (t1, "当たり" if ok["T1"] else "外れ"))
    x0 = initial()
    A = adv_matrix(x0)
    tau0 = T_END / NS[0]
    t2 = (np.abs(A @ np.ones(2 * NN)).max(), np.abs(A[:NN].sum(0)).max() + np.abs(A[NN:].sum(0)).max(), float(np.linalg.eigvalsh(A + A.T).max()),
          float(np.linalg.norm(_EYE + tau0 * A, 2)) - 1.0, float(np.linalg.norm(expm(tau0 * A), 2)) - 1.0)
    ok["T2"] = t2[0] <= 1e-9 and t2[1] <= 1e-9 and t2[2] <= 1e-9 and t2[3] <= 1e-12 and t2[4] <= 1e-12
    print("(T2) 輸送：一様 %.1e、運動量 %.1e、対称の部分の最大の固有値 %.1e、‖I + τA_d‖ − 1 = %.1e、‖exp(τA_d)‖ − 1 = %.1e  %s" % (*t2, "当たり" if ok["T2"] else "外れ"))
    rng = np.random.default_rng(1)
    r = rng.standard_normal(2 * NN)
    S = stage(0.37 * tau0, NU)
    t3a = float(np.abs(S @ r - S @ (P_ @ r)).max())
    t3b = float(np.linalg.norm(S, 2)) - 1.0
    xd = P_ @ rng.standard_normal(2 * NN)
    ex = expm(T_END * 4.0 * NU * LAM) @ xd                             # 拡散だけ（ν を 4 倍にして、誤差を丸めの上に出す）
    od = {}
    for f in ("P1c", "R1", "R2"):
        e = [norm(run(f, n, "FE", nu=4.0 * NU, x0=xd, advect=False) - ex) for n in NS]
        od[f] = orders(e)[-2:]
    ok["T3"] = t3a <= 1e-12 and t3b <= 1e-12 and all(1.9 <= o <= 2.1 for v in od.values() for o in v)
    print("(T3) 段：𝒮(r) − 𝒮(Pr) = %.1e、‖𝒮‖ − 1 = %.1e。拡散だけの時の次数（最後の 2 組）：%s  %s" % (
        t3a, t3b, "、".join("%s %.2f・%.2f" % (k, *v) for k, v in od.items()), "当たり" if ok["T3"] else "外れ"))
    tr = []
    ref = flow(x0, T_END, 2048, track=tr)
    ref2 = flow(x0, T_END, 1024)
    t4 = norm(ref - ref2)
    tm = max(abs(n * (T_END / n) - T_END) for n in NS)
    ok["T4"] = t4 <= 1e-10 and min(tr) > 0.2 and tm <= 1e-14
    print("(T4) 参照：刻みを半分にした差 %.1e、運ぶ速度の最小 %.3f、n τ − T の最大 %.1e  %s" % (t4, min(tr), tm, "当たり" if ok["T4"] else "外れ"))
    xu = join(np.full((N, N), 0.8), np.full((N, N), 0.5))
    t5a = max(float(np.abs(step(f, xu, tau0, k) - xu).max()) for f in FORMS for k in KINDS)
    t5b = max(float(np.abs(step("R1", x0, tau0, k, nu=0.0) - step("P1c", x0, tau0, k, nu=0.0)).max()) for k in KINDS)
    t5c = max(float(np.abs(step("R1p", x0, tau0, k, nu=0.0) - step("plain", x0, tau0, k, nu=0.0)).max()) for k in KINDS)
    ok["T5"] = t5a <= 1e-13 and t5b <= 1e-12 and t5c <= 1e-12
    print("(T5) 一様な流れの変化 %.1e。ν = 0：R1 − P1c = %.1e、R1p − plain = %.1e  %s" % (t5a, t5b, t5c, "当たり" if ok["T5"] else "外れ"))
    d1, l1 = local_defect("P1c", "EXP", x0, eta=1.0)
    dh, _ = local_defect("P1c", "EXP", x0, eta=0.5)
    d0, l0 = local_defect("P1c", "EXP", x0, eta=0.0)
    lin = float(np.linalg.norm(dh - d1) / np.linalg.norm(d0 - d1))
    det = float(np.linalg.norm(l0) / np.linalg.norm(l1))
    ok["S1 感度"] = (0.45 <= lin <= 0.55) and det >= 10.0
    print("(S1 感度) 土台の族：欠けの差のノルムの比（η = 0.5 ÷ η = 0）%.3f、局所の誤差の比（η = 0 ÷ η = 1、τ = 1e-3）%.1f  %s" % (lin, det, "当たり" if ok["S1 感度"] else "外れ"))
    Mb, _ = step_matrix("R2", x0, tau0, "FE")
    Mx, _ = step_matrix("R2", x0, tau0, "FE", tau_transport=4.0 * tau0)
    xs = flow(x0, 0.1, 256)                                           # 別の状態でも、行列の形が 1 ステップに一致すること（線形化の確かめ：一様な流れ + 小さい摂動）
    lin_ok = max(float(np.abs(step_matrix(f, xu, tau0, k)[0] @ xu - step(f, xu, tau0, k)).max()) for f in FORMS for k in KINDS)
    s2a, s2b = float(np.linalg.norm(Mb, 2)) - 1.0, float(np.linalg.norm(Mx, 2)) - 1.0
    ok["S2 感度"] = abs(s2a) <= 1e-12 and s2b > 1e-3 and lin_ok <= 1e-12 and np.isfinite(xs).all()
    print("(S2 感度) R2 の 1 ステップの行列のノルム − 1：そのまま %.1e、輸送を拡大する物に替えると %.3e。行列と 1 ステップの一致（一様な流れ）%.1e  %s" % (
        s2a, s2b, lin_ok, "当たり" if ok["S2 感度"] else "外れ"))
    fin = all(np.isfinite(run(f, 4, k)).all() for f in FORMS for k in KINDS)
    ok["T6"] = bool(fin)
    print("(T6) 通し（値は出さない）：有限 %s  %s" % (fin, "当たり" if ok["T6"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k_, "当たり" if v else "外れ") for k_, v in ok.items()))
    return ok


def main():
    res = {}
    x0 = initial()
    xs = flow(x0, 0.1, 512)
    worst = 0.0
    for name, xx in (("始めの場", x0), ("t = 0.1 の場", xs)):
        fm = defect_formulas(xx)
        scale0 = float(np.linalg.norm(fm[("P1b", "EXP")]))
        for kind in KINDS:
            for f in FORMS:
                d, _ = local_defect(f, kind, xx, tau1=5e-4)
                df = fm[(f, kind)]
                nf = float(np.linalg.norm(df))
                sc = nf if nf > 1e-12 else scale0
                rel = float(np.linalg.norm(d - df)) / sc
                worst = max(worst, rel)
                print("(L) %s、%s、%s：‖d（数値）‖ = %.4e、‖d（式）‖ = %.4e、差 ÷ 物差し = %.2e" % (name, kind, f, float(np.linalg.norm(d)), nf, rel))
    res["L1"] = worst <= 0.03
    print("    (L1) 差 ÷ 物差し の最大 %.2e" % worst)
    ref = flow(x0, T_END, 2048)
    c1 = {}
    for kind in KINDS:
        for f in FORMS:
            E = [run(f, n, kind) - ref for n in NS]
            e = [norm(v) for v in E]
            tau = T_END / NS[-2]
            c1[(f, kind)] = (4.0 * E[-1] - E[-2]) / tau
            print("(G) %s、%s：誤差 %s（次数 %s）｜ ‖c₁‖ = %.4e" % (kind, f, "・".join("%.3e" % v for v in e), "・".join("%.2f" % o for o in orders(e)), norm(c1[(f, kind)])))
    nb = norm(c1[("P1b", "EXP")])
    g1 = (norm(c1[("P1c", "EXP")]) / nb, norm(c1[("R2c", "EXP")]) / nb)
    g2 = tuple(norm(c1[("R2", k)] - c1[("P1b", k)]) / norm(c1[("P1b", k)]) for k in KINDS)
    g3 = norm(c1[("R2c", "FE")] - c1[("P1c", "FE")]) / norm(c1[("P1c", "FE")])
    res["G1"] = max(g1) <= 0.1
    res["G2"] = max(g2) <= 0.1
    res["G3"] = g3 <= 0.1
    print("    (G1) ‖c₁(P1c)‖ ÷ ‖c₁(P1b)‖ = %.3e、‖c₁(R2c)‖ ÷ ‖c₁(P1b)‖ = %.3e（EXP）" % g1)
    print("    (G2) ‖c₁(R2) − c₁(P1b)‖ ÷ ‖c₁(P1b)‖ = %.3e（EXP）・%.3e（FE）" % g2)
    print("    (G3) ‖c₁(R2c) − c₁(P1c)‖ ÷ ‖c₁(P1c)‖ = %.3e（FE）" % g3)
    e1, e2ok = 0.0, True
    for kind in KINDS:
        for n in (8, 32, 128):
            tau = T_END / n
            row = []
            for f in FORMS:
                M, GP = step_matrix(f, x0, tau, kind)
                nm = float(np.linalg.norm(M @ P_, 2))
                row.append("%s %.3e" % (f, nm - 1.0))
                if f in ("R1p", "R2"):
                    e1 = max(e1, abs(nm - 1.0))
                if f == "R2c":
                    bd = 1.0 + 0.25 * tau**2 * float(np.linalg.norm(GP @ P_, 2)) ** 2
                    e2ok = e2ok and (nm**2 <= bd + 1e-12)
                    row.append("（R2c の上界 √(1 + (τ²/4)‖(I−P)AP‖²) − 1 = %.3e）" % (math.sqrt(bd) - 1.0))
            print("(E) %s、τ = T/%d：‖M P‖ − 1：%s" % (kind, n, "、".join(row)))
    res["E1"] = e1 <= 1e-12
    res["E2"] = bool(e2ok)
    cm = 0.0
    for kind in KINDS:
        for f in FORMS:
            xe = run(f, 32, kind)
            cm = max(cm, abs(float(xe[:NN].sum() - x0[:NN].sum())) / NN, abs(float(xe[NN:].sum() - x0[NN:].sum())) / NN)
    res["C1"] = cm <= 1e-12
    print("(C) 運動量の変化（平均の速度の差）の最大 %.1e" % cm)
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v else "外れ") for k_, v in res.items()))


if __name__ == "__main__":
    from _template import entry
    entry(tools, main)
