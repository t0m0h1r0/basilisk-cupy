"""design/180（5 本目。#180 の本文の 2026-12-01 のユーザーの判断：試作に入れる 2 次の保存型の運動量の輸送の形と、V-5 の予測の根拠）。
小さい模型だけ（numpy・scipy。ソルバーは動かさない）。**期待と読みは、流す前に、このコミットに固定して push する。**

候補（design/180_r2_second_order_transport.md の 2 節。試作の輸送〔逐次の掃過、提供側の値、始めの値を使う膨張の補正〕の「運ぶ値」だけを替える）
  運ぶ値  ĉ_e = w_G + δ_e（G：面 e の提供側。U：G の上流の隣、D：受け取る側。a = w_D − w_G、b = w_G − w_U、C：面の体積のクーラン数）
  δ^H_e = (1 − C)/6 × [(2 − C) a + (1 + C) b]      （N3 の放物線を、掃過の区間で平均した値 − w_G。一様な速度・一様な質量で 3 次）
  「内部の面」：U・G・D の質量が、掃過の前後で変わらず（相対 1e-12）、3 つが互いに等しい（相対 1e-12）面。それ以外は「帯の面」
  K-A：内部の面で δ = δ^H、帯の面で δ = 0（提供側の値）。制限は無い
  K-B：内部の面で δ = δ^H、帯の面で δ = strict(δ^H)（design/349 の 2.2 節。上限は、掃過の形に合わせた β：下の (V1)）
  対照：donor（いまの試作：全ての面で δ = 0）、none（全ての面で δ^H）、strict（全ての面で strict）

(V0) δ^H の式と、1 次元の増幅率
  期待：上の式が、`180_models.swept(·, "N3")` と一致（1e-13）。一様な速度の 1 次元で、増幅率 |g(θ, C)| ≤ 1 + 1e-12（C = 0.05〜1.0 の 20 通り）。
        C = 0.4 で、|g − e^{−iCθ}| の θ = 0.1 と 0.05 の比が 14〜18（1 ステップの誤差が θ⁴：3 次）
(V1) 掃過の形（保存する形：膨張の補正に、ステップの始めの値 w⁰_F を使う）での、strict の上限（新しい導出。design/349 の 2.7 節の「未証明」の項目）
  1 つの制御体積・2 回の掃過（K² = −K¹）の乱数の代数。20 万通り × 密度比 1e3・1e6。値は [0, 1]。面の補正は、流出 δ = κ (w_F − w_U)、
  流入 δ = λ (w_F − w_G)、0 ≤ λ ≤ 1。標本は (O′) を掃過ごとに満たし、m¹・m² ≥ 1e-6 m⁰。
  上限「new」：掃過 1：K¹ ≤ 0 なら κ ≤ (m⁰ − O¹ + K¹)/O¹。K¹ > 0 なら κ ≤ min((m⁰ − O¹)/O¹, ½ W m¹/((m¹ − O²) O¹))（W ≥ 0 のとき。W < 0 なら 0）
                掃過 2：K² ≥ 0 なら κ ≤ (m¹ − O²)/O²。K² < 0 なら κ ≤ β″ = (m¹ − O² − |K²|/s₀)/O²、
                        s₀ = (m⁰ − O¹ + K¹ − O¹ κ¹)/m¹（掃過 1 で実際に使った κ¹ から。w¹_F の中の w⁰_F の係数の下界）
  上限「naive」：掃過ごとに (m − O + min(K, 0))/O（design/349 の β′ を、そのまま 2 回。「その時点の値」の形の定理の上限）
  期待：(a) 「new」：W ≥ 0 の標本で、w²_F が {w⁰_F、掃過 1 の w_U・w_G、掃過 2 の w_U・w_G} の最小と最大の外に出る量が 1e-9 以下。
            W ≥ 0 の標本で、β″ < 0 になるものは 0 個
        (b) 「naive」：W ≥ 0 の標本で、外に出る量が 0.01 を超えるものがある（掃過の形に合わせない上限では、足りない）
        (c) 記録：W < 0 の割合と、そのときの「new」の外れの最大（前提が破れた標本。0.01 を超えるものがある、と見込む）
(V2) 1 次元の二相の並進（`180_models.py`・`349_transport_bounds.py` と同じ模型。算術の双対の形 "dual"）
  有界性：N = 64、帯 16 セル、並進 30 セル分、C = 0.1・0.25・0.5、帯の端の位置 0・0.3・0.5（9 通り）、初期値 sin 2πx + 1e-3 の乱れ。
  精度：w = sin 2πx、帯 [0.2, 0.6]、並進 0.37、C = 0.4、N = 64・128・256・512。L1（全体）、最大（全体）
  期待：(V2-1) 一様な w = 1：K-A・K-B とも、ずれ ≤ 10 r ε（9 通り × 密度比 1・1e3・1e6）
        (V2-2) 最大値の増え方：K-A・K-B とも、密度比 1e3・1e6 の値が、同じ形の密度比 1 の値の 1.01 倍以内
        (V2-3) 密度比 1：K-A・K-B・none は同じ値（差 1e-12 以下：帯が無い）。L1・最大の次数（256 → 512）は 2.7〜3.3
        (V2-4) K-A、密度比 1e3・1e6：L1 の次数（256 → 512）は 1.7〜2.3、最大の次数は 0.8〜1.3
               （読み：帯〔幅 2〜3 セル〕の中だけ提供側の値：誤差は、帯の幅 × 勾配の程度で O(h)、L1 は、その幅を掛けて O(h²)。根拠は弱い〜中）
        (V2-5) K-A ÷ donor（N = 512、密度比 1e3）：L1 の比 ≤ 0.1、最大の比 ≤ 0.5
        (V2-6) K-B ÷ K-A（密度比 1e3、N = 256・512）：**K-B を候補に残す条件（流す前に固定）＝ N = 256・512 の両方で、
               「最大の誤差の比 ≤ 0.5」または「L1 の誤差の比 ≤ 0.5」**。D の予測：満たさない（利得は 2 倍に届かない。根拠は弱い）
               満たさなければ、K-B は、試作の候補から外す（複雑さ〔掃過をまたぐ上限と記録〕に見合う利得が、模型で出ない）。(V1)・(V3) は記録として残す
(V3) 質量の内積での過渡の増幅（N = 64、C = 0.25、帯 [8h, 24h) + 位置 0・0.3 h、256 ステップ。`180_models.py` の (d) と同じ量）
  (V3-1) K-A（線形）：行列の積のノルム max_n ‖M_n^{1/2} P_n M_0^{−1/2}‖₂。期待：密度比 1e3・1e6 の値が、密度比 1 の値の 1.01 倍以内、かつ 1.02 以下
  (V3-0) 探索の力の確かめ（対照）：線形の形 (iii-L)〔帯の面：β < 1 なら 0、ほかは δ^H〕は、行列から厳密な最大が出る。同じ探索
         （乱数 40 + 界面の近くの 1 点 + 上位 3 つを L-BFGS-B で磨く。**特異ベクトルは使わない**）を当てて、厳密な値の 0.5 倍以上を見つけること
         （密度比 1e6、位置 0・0.3 h）。満たさなければ、(V3-2) の「見つからない」は読まない
  (V3-2) K-B（非線形）：G(w₀) = max_n ‖M_n^{1/2} w_n‖/‖M_0^{1/2} w₀‖ の、探索で見つかった最大（下界）。始点：(iii-L) の最大の時刻の上位 3 つの
         右特異ベクトル、乱数 40、界面の近くの 1 点。上位 3 つを L-BFGS-B で磨く。密度比 1・1e3・1e6 × 位置 2 通り
         D の予測（弱い：擾乱 2 つでの値〔design/319 の 17.6a 節の (5)〕だけが根拠）：密度比 1e3・1e6 とも、1.05 以下
         読み（流す前に固定）：密度比 1e6 の値 ≥ 2、かつ 1e6 ÷ 1e3 ≥ 2 → 「strict を帯に入れた形でも、密度比とともに増える過渡の増幅がある（模型）」
                               全ての値 ≤ 1.05、かつ (V3-0) が当たり → 「探した範囲では、見つからない（無いことの証明ではない）」
                               それ以外 → 「確かめられない」（値を書く）
(V4) 2 次元・単相・周期の、掃過の形（質量が一様な制御体積の輸送：w¹ = w⁰ − Δ(Φ ĉ)/h² + w⁰ ΔΦ/h²、掃過の順はステップごとに入れ替え、
     膨張の補正は始めの値 w⁰）。運ぶ速度は与える：流れ関数 ψ = 0.5 sin 2πx sin 2πy/(2π) + 一様流 (0.5, 0.3)（離散の発散 0）。T = 0.25。
     初期値は、sin 2π(x + 0.1) cos 2π(y − 0.2) + 0.3 cos 4πy のセルの平均（厳密）
  期待：(V4-0) 一様な w = 1 は、1e-12 で保たれる。Σ w は、相対 1e-12 で保たれる。変異（膨張の補正なし）は、一様な w を 1e-4 以上ずらす。
               変異（補正に、その時点の値）は、Σ w を相対 1e-8 以上ずらす
        (V4-1) 空間（同じ Δt = 1/1024 で、N = 32・64・128・256。隣の格子との差〔細かい側を 2 × 2 で平均〕の二乗平均の平方根の比から）：
               次数（64/128 と 128/256 の差の比）は、donor で 0.8〜1.2、N3（δ^H）で 1.7 以上
        (V4-2) 時間（N = 128、Δt₀ = 1/256 から半分ずつ 4 本の、隣の差の比）：donor・N3 とも、2 つの比が 1.6〜2.6（時間 1 次）
               （読み：運ぶ速度が一様でないと、掃過の区間の平均の形は、1 回の掃過でも時間 1 次：局所の誤差 (Δt²/2) u u_x w_x。加えて、掃過の分割）
        (V4-3) Δt に比例する成分の係数の、h への依存（design/319 の 19.1 節の定義。N = 64・128、同じ Δt の列）：
               donor・N3 とも、2 つの格子で LINEAR（φ > 0.1、2 つの見積もりの差 ≤ 0.2）で、s = ‖a(64)‖/‖a(128)‖ が 0.7〜1.4（(b) Δt 型）
限界   1 次元の模型は、1 回の掃過・格子にそろう帯・一様な並進。2 次元の模型は、単相（帯が無い）。**帯のある 2 次元の掃過（膨張の補正が 0 でない
       帯、W < 0 の場合）・射影・粘性・時間積分の段との組み合わせは、見ていない。** 試作での確かめは、V-5。

結果（期待のコミット 7a229cc の後）：当たり 12、外れ 5。
  (V0) 当たり（式の差 2.4e-16、max|g| − 1 = 4.4e-16、比 15.99）
  (V1-a)・(V1-b)・(V1-c) 当たり（new：外れ 0・上限が負 0 個。naive：96.8・2.43e3。W < 0 は 9.0 %・8.9 % で、外れ 56.9・137）
  (V2-1)・(V2-2)・(V2-3)・(V2-5) 当たり。**(V2-4) 外れ**：K-A の L1 の次数 1.66（期待 1.7〜2.3）、最大の次数 0.86（期待の内）
  **(V2-6) 外れ**：K-B ÷ K-A は L1 0.42・0.46、最大 0.37・0.43（N = 256・512）→ 固定した条件で、K-B を候補に残す
  (V3-1) 当たり（K-A：1.000000）。(V3-0) 当たり（探索は、線形の形の厳密な最大 113.7・47.15 を、比 1.000 で見つけた）
  **(V3-2) 外れ**：K-B に、見つかった最大 2.78（密度比 1e3）・3.11（1e6）。固定した読みは「確かめられない」（1e6 ÷ 1e3 = 1.12 で、2 倍に届かない）
  (V4-0)・(V4-1) 当たり（空間の次数：donor 0.91、N3 2.68）
  **(V4-2)・(V4-3) 外れ**：N3 の時間の隣の差の比は 3.66・3.38（期待 1.6〜2.6）、s = 4.39（期待 0.7〜1.4）。donor は 2.02・2.01、s = 0.907（期待のとおり）

追加の行（`--post`。**上の結果を見た後に足した。期待は、流す前に、このコミットに固定して push する**）
(P1) (V4-2) の外れの確かめ：D の、結果の後の導出では、1 回の掃過の局所の誤差 (Δt²/2)(u u_x w_x + v v_y w_y) と、2 回目の補正に始めの値を使う分
     Δt²（1 回目の移流の量）×（2 回目の向きの速度の発散）の和が、発散 0 の速度では、掃過の順で符号が逆になり、順の入れ替えで打ち消す。
     期待：**順を入れ替えない（常に x → y）N3** では、N = 128 の隣の差の比が 1.6〜2.6 に戻る。s = ‖a(64)‖/‖a(128)‖ は 0.7〜1.4（LINEAR）
(P2) (V2-6) の続き（記録に近い）：N = 1024・2048 でも、密度比 1e3 で、K-B の最大の誤差と L1 の誤差が、K-A 以下である
(P3) S1 の段の構成（design/240 の 3.2 節：P → T → C1・C2）の中での、輸送の時間の形（1 次元の模型：u_t + c u_x = −κ(x) u、c = 1、
     κ = 1 + 0.8 sin 2πx、周期、N = 128、T = 0.25、Δt₀ = 1/256 から半分ずつ 4 本の、隣の差〔二乗平均の平方根〕の比）。
     P：U^h = (uⁿ + (Δt/2) A(uⁿ))/(1 + (Δt/2) κ)。T：a = (u⋆ − uⁿ)/Δt。C1・C2：a を一定の外力とする SDIRK2（γ = 1 − 1/√2）。
     輸送の形 3 つ（P の率 A は、どれも、その輸送の Δt → 0 の作用素：ノート159 の条件 3 は満たす）
       mid   ：u⋆ = uⁿ − C Δ(U^h + δ⁰(U^h))、δ⁰ = (2a + b)/6（運ぶ値は U^h：design/240 の 3.2 節の形）
       donor ：u⋆ = uⁿ − C Δ(uⁿ)（いまの試作の形：運ぶ値は uⁿ の提供側）
       swept ：u⋆ = uⁿ − C Δ(uⁿ + δ^H(uⁿ; C))（候補 K-A・K-B の、内部の面の形：運ぶ値は uⁿ の、掃過の区間の平均）
     期待：(P3-1) mid の比は 3.4〜4.6（時間 2 次）。(P3-2) donor の比は 1.6〜2.6。
           (P3-3) **swept の比は 1.6〜2.6（時間 1 次のまま）**。読み：掃過の区間の平均は、運ぶ値を、移流の分だけ半ステップ進める。連成の段の分
                  （ここでは −κ u）の半ステップが欠けるので、増分 a に O(Δt) の誤差が残る（ノート159 の条件 1）。根拠は中
           (P3-4) 記録：Δt に比例する成分の係数の大きさの比 ‖a⁽¹⁾‖(swept) ÷ ‖a⁽¹⁾‖(donor)（予測しない）
           (P3-5) 対照：κ ≡ 0（連成の段が何もしない）では、swept の最も粗い差 ‖d₀‖ が、donor の ‖d₀‖ の 1/100 以下（移流だけなら、時間の誤差は小さい）

結果（追加の行。期待のコミット 204904b の後）：(P1)・(P2)・(P3-1)・(P3-2)・(P3-3)・(P3-5) は全て当たり。
  (P1) 順を入れ替えない N3：比 2.00・2.00、s = 0.996。(P2) K-B は N = 1024・2048 でも K-A 以下（最大 1.12e-2・6.72e-3 と 2.39e-2・1.34e-2）
  (P3) mid 4.00・4.00、donor 2.05・2.03、swept 1.99・2.00。(P3-4) ‖a⁽¹⁾‖(swept) ÷ ‖a⁽¹⁾‖(donor) = 0.089。(P3-5) 比 1.6e-3

(P4)（`--post4`。記録の行。**(V3-2) の結果を見た後に足した。読みは、流す前に、このコミットに固定して push する**）
     (V3-2) で見つかった K-B の擾乱（位置 0、密度比 1e3・1e6。同じ探索を、同じ乱数で流し直して得る）を、4 周期（1024 ステップ）運ぶ。
     量：質量の内積のノルムの倍率 G_n の、周期ごとの最大 P₁〜P₄、最大の時刻、終わりの値。最大のノルム（max|w| ÷ 初めの max|w|）の全時間の最大
     D の予測：しない（根拠が無い）。最大のノルムだけは、K-B の帯の制御体積が凸結合（1 回の掃過：design/349 の 2.3 節）で、内部は N3 の線形の形
     なので、(V2-2) と同じ程度（1.01 倍以内）と見込む
     読み：P₄ ≤ P₁、かつ 終わりの値 ≤ 0.9 P₁ → 「増えた後に減る（過渡）」。P₄ ≥ 1.5 P₁ → 「増え続ける」。それ以外 → 「どちらとも言えない」

(P5)（`--post5`。**設計の形の変更の後の流し直し。期待は、流す前に、このコミットに固定して push する**）
     変更：「内部の面」を、**ステップの始めの密度だけ**で決める（1 次元：セルの密度が両隣と等しい〔相対 1e-12〕セルを「一様なセル」、2 つのセルが
     どちらも一様な双対の制御体積を「内部の制御体積」、U・G・D が 3 つとも内部の制御体積である面を「内部の面」）。理由：予測の段の移流の率
     （輸送の Δt → 0 の作用素：ノート159 の条件 3）が、輸送と同じ帯を使えるようにするため（上の (V2)・(V3) の形は、ステップの中の質量の変化を
     見ていて、予測の段の時点では決まらない）。帯は、1 セル広くなる。形の名前：K-As・K-Bs
  期待：(P5-1) 一様な w のずれ ≤ 10 r ε。最大値の増え方は、密度比 1 の値の 1.01 倍以内（K-As・K-Bs。(V2) と同じ 9 通り × 密度比 3 つ）
        (P5-2) 密度比 1：K-As・K-Bs は none と同じ値（差 1e-12 以下）
        (P5-3) 精度（密度比 1e3、(V2) と同じ配置）：K-As の L1 の次数（256 → 512）1.4〜1.9、最大の次数 0.6〜1.1。
               K-As ÷ donor（N = 512）：L1 ≤ 0.15、最大 ≤ 0.6。K-Bs ÷ K-As（N = 256・512）：L1・最大とも 0.6 以下
               （(V2) の値〔K-A：1.66・0.86、0.095・0.456。K-B ÷ K-A：0.37〜0.46〕から、帯が 1 セル広い分、少し悪い側に置いた）
        (P5-4) K-As（線形）の行列のノルム：密度比 1e3・1e6 の値が、密度比 1 の値の 1.01 倍以内、かつ 1.02 以下（位置 0・0.3 h）
        (P5-5) 記録：K-Bs の探索（位置 0、密度比 1e3・1e6）と、見つかった擾乱を 4 周期運ぶ（読みは (P4) と同じ）。
               D の見込み（弱い）：見つかる最大は、(V3-2) の値（2.78・3.11）の 0.5〜2 倍

結果（(P4)：読みのコミット 04b3e6f の後。(P5)：期待のコミット bce0dd5 の後）
  (P4) 密度比 1e3：周期ごとの最大 2.78・3.08・3.13・3.13、終わり 3.12、最大のノルム 1.0000 倍 → 「どちらとも言えない」
       密度比 1e6：3.11・2.93・2.74・2.62（最大は 7 ステップ目）、終わり 1.32、最大のノルム 1.019 倍 → 「増えた後に減る（過渡）」
       （D の見込み「最大のノルムは 1.01 倍以内」は、密度比 1e6 で外れ：1.019）
  (P5-1)〜(P5-4) 全て当たり：K-As の最大値の増え方 1.0089、K-Bs 1.00001。K-As の次数 L1 1.68・最大 0.87。K-As ÷ donor：L1 0.128・最大 0.543。
       K-Bs ÷ K-As：0.30〜0.36。K-As の行列のノルム 1.000000（6 通り）
  (P5-5) K-Bs：密度比 1e3 で 2.44（周期ごと 2.44・2.33・2.22・2.15、終わり 1.66）、1e6 で 4.77（4.77・4.62・4.44・4.32、終わり 2.28）。
       どちらも「増えた後に減る（過渡）」。最大のノルム 1.004・1.001 倍。(V3-2) の値の 0.88 倍・1.53 倍（見込み 0.5〜2 倍の内）。
       **1e6 ÷ 1e3 = 1.95**（(d) の前の条件の線 2 の、すぐ下。下界どうしの比）

実行：python design/checks/180_v5_transport.py [--workers 12]     （数分）   追加の行だけ：--post、--post4、--post5
"""

import importlib.util
import itertools
import pathlib
import sys

import numpy as np

_here = pathlib.Path(__file__)


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, _here.with_name(file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MO = _load("mo", "180_models.py")
TB = MO.TB
EPS = np.finfo(float).eps
OK = [True]


def expect(name, good, text):
    OK[0] = OK[0] and bool(good)
    print("%s %s  %s" % (name, "当たり" if good else "外れ", text), flush=True)


def n3_delta(a, b, C):
    return (1.0 - C) / 6.0 * ((2.0 - C) * a + (1.0 + C) * b)


# ---------------------------------------------------------------- (V0)
def part_v0():
    print("(V0) δ^H の式と、1 次元の増幅率")
    rng = np.random.default_rng(0)
    w = rng.standard_normal(64)
    worst = max(np.abs(MO.swept(w, C, "N3") - n3_delta(np.roll(w, -1) - w, w - np.roll(w, 1), C)).max() for C in (0.1, 0.25, 0.4, 0.5, 0.9))
    th = np.linspace(0.0, 2 * np.pi, 4001)[1:-1]

    def g(theta, C):
        e = np.exp(1j * theta)
        return 1.0 - C * (1.0 + n3_delta(e - 1.0, 1.0 - 1.0 / e, C)) * (1.0 - 1.0 / e)
    gmax = max(np.abs(g(th, C)).max() for C in np.linspace(0.05, 1.0, 20))
    r = abs(g(0.1, 0.4) - np.exp(-0.04j)) / abs(g(0.05, 0.4) - np.exp(-0.02j))
    expect("(V0)", worst <= 1e-13 and gmax <= 1.0 + 1e-12 and 14.0 <= r <= 18.0,
           "式の差 %.1e、max|g| − 1 = %.1e、θ = 0.1 と 0.05 の誤差の比 %.2f" % (worst, gmax - 1.0, r))


# ---------------------------------------------------------------- (V1)
def v1_sample(rng, ratio, mode):
    m0 = rng.choice([1.0, 1.0 / ratio, 1.0 / ratio + rng.random()])
    w0, wU1, wG1, wU2, wG2 = rng.random(5)
    K1 = (rng.random() - 0.5) * m0
    out1 = rng.random() * (m0 + min(K1, 0.0))
    in1 = rng.random() * rng.choice([1.0, 1.0 / ratio])
    m1 = m0 - out1 + in1 + K1
    K2 = -K1
    if m1 + min(K2, 0.0) <= 0.0:
        return None
    out2 = rng.random() * (m1 + min(K2, 0.0))
    in2 = rng.random() * rng.choice([1.0, 1.0 / ratio])
    m2 = m1 - out2 + in2 + K2
    if min(m1, m2) < 1e-6 * m0 or out1 <= 0.0 or out2 <= 0.0 or m1 - out2 <= 0.0:
        return None
    W = m0 - out1 - out2 * (m0 - out1 + K1) / m1
    if mode == "new":
        if K1 <= 0.0:
            cap1 = (m0 - out1 + K1) / out1
        else:
            cap1 = min((m0 - out1) / out1, 0.5 * W * m1 / ((m1 - out2) * out1)) if W >= 0.0 else 0.0
    else:
        cap1 = (m0 - out1 + min(K1, 0.0)) / out1
    k1 = max(cap1, 0.0) * rng.choice([1.0, rng.random()])
    l1 = rng.choice([0.0, 1.0, rng.random()])
    w1 = ((m0 + K1) * w0 - out1 * (w0 + k1 * (w0 - wU1)) + in1 * (wG1 + l1 * (w0 - wG1))) / m1
    s0 = (m0 - out1 + K1 - out1 * k1) / m1
    if mode == "new":
        if K2 >= 0.0:
            cap2 = (m1 - out2) / out2
        else:
            cap2 = (m1 - out2 + K2 / s0) / out2 if s0 > 0.0 else -1.0
    else:
        cap2 = (m1 - out2 + min(K2, 0.0)) / out2
    k2 = max(cap2, 0.0) * rng.choice([1.0, rng.random()])
    l2 = rng.choice([0.0, 1.0, rng.random()])
    w2 = (m1 * w1 - out2 * (w1 + k2 * (w1 - wU2)) + in2 * (wG2 + l2 * (w1 - wG2)) + K2 * w0) / m2
    vals = (w0, wU1, wG1, wU2, wG2)
    return max(w2 - max(vals), min(vals) - w2, 0.0), W, float(cap2 < 0.0)


def part_v1(n=200000):
    print("(V1) 掃過の形（保存する形）での strict の上限：2 回の掃過の乱数の代数（%d 通り × 密度比 2 つ）" % n)
    res = {}
    for ratio in (1e3, 1e6):
        for mode in ("new", "naive"):
            rng = np.random.default_rng(11)
            R = np.array([r for r in (v1_sample(rng, ratio, mode) for _ in range(n)) if r is not None])
            pos = R[:, 1] >= 0.0
            res[(ratio, mode)] = (R[pos, 0].max(), int(R[pos, 2].sum()), R[~pos, 0].max() if (~pos).any() else 0.0, float((~pos).mean()), len(R))
            print("   密度比 %-5g %-5s 有効 %d、W ≥ 0 の外れの最大 %.2e、W ≥ 0 で上限が負 %d 個、W < 0 の割合 %.3f、その外れの最大 %.3g" % (
                ratio, mode, len(R), res[(ratio, mode)][0], res[(ratio, mode)][1], res[(ratio, mode)][3], res[(ratio, mode)][2]), flush=True)
    expect("(V1-a)", all(res[(r, "new")][0] <= 1e-9 and res[(r, "new")][1] == 0 for r in (1e3, 1e6)),
           "new：W ≥ 0 の外れ %.1e・%.1e、上限が負 %d・%d 個" % (res[(1e3, "new")][0], res[(1e6, "new")][0], res[(1e3, "new")][1], res[(1e6, "new")][1]))
    expect("(V1-b)", all(res[(r, "naive")][0] > 0.01 for r in (1e3, 1e6)),
           "naive：W ≥ 0 の外れの最大 %.3g・%.3g" % (res[(1e3, "naive")][0], res[(1e6, "naive")][0]))
    expect("(V1-c)", all(res[(r, "new")][2] > 0.01 for r in (1e3, 1e6)),
           "記録：W < 0 の割合 %.3f・%.3f、new の外れの最大 %.3g・%.3g" % (res[(1e3, "new")][3], res[(1e6, "new")][3], res[(1e3, "new")][2], res[(1e6, "new")][2]))


# ---------------------------------------------------------------- (V2), (V3): the one-dimensional two-phase model
def interior(mm, mm1):
    const = np.abs(mm1 - mm) <= 1e-12 * mm
    eq_u = np.abs(np.roll(mm, 1) - mm) <= 1e-12 * mm
    eq_d = np.abs(np.roll(mm, -1) - mm) <= 1e-12 * mm
    return const & np.roll(const, 1) & np.roll(const, -1) & eq_u & eq_d


def static_inner(n, ratio, a, b):
    """(P5) the interior faces from the densities at the start of the step only."""
    h = 1.0 / n
    xf = np.arange(n + 1) * h
    m = TB.mass_in(xf[:-1], xf[1:], a, b, 1.0, 1.0 / ratio)                   # the cells; the dual volume d = the cells d, d + 1
    uni = (np.abs(np.roll(m, 1) - m) <= 1e-12 * m) & (np.abs(np.roll(m, -1) - m) <= 1e-12 * m)
    cv = uni & np.roll(uni, -1)
    return cv & np.roll(cv, 1) & np.roll(cv, -1)


def step_k(w, mm, out, C, scheme, inner_s=None):
    mm1 = mm - out + np.roll(out, 1)
    if scheme == "donor":
        d = np.zeros_like(w)
    else:
        dh = MO.swept(w, C, "N3")
        beta = np.maximum(mm - out, 0.0) / out
        strict = TB.limit(dh, w, beta, out, mm, C, "strict", None)[0]
        if scheme.endswith("s"):
            inner, scheme = inner_s, scheme[:-1]
        else:
            inner = interior(mm, mm1)
        if scheme == "KA":
            d = np.where(inner, dh, 0.0)
        elif scheme == "KB":
            d = np.where(inner, dh, strict)
        elif scheme == "iiiL":
            d = np.where(inner, dh, np.where(beta < 1.0 - 1e-12, 0.0, dh))
        elif scheme == "none":
            d = dh
        elif scheme == "strict":
            d = strict
        else:
            raise ValueError(scheme)
    wh = w + d
    return (mm * w - out * wh + np.roll(out * wh, 1)) / mm1, mm1


def run(n, ratio, C, scheme, steps, a0, b0, w0):
    h = 1.0 / n
    x = np.arange(1, n + 1) * h
    w = w0(x)
    a, b = a0, b0
    start = peak = np.abs(w).max()
    dev1 = 0.0
    for _ in range(steps):
        mm, out = MO.masses(n, ratio, C, "dual", a, b)
        w, _ = step_k(w, mm, out, C, scheme, static_inner(n, ratio, a, b) if scheme.endswith("s") else None)
        a, b = a + C * h, b + C * h
        if a >= 1.0:
            a, b = a - 1.0, b - 1.0
        peak = max(peak, np.abs(w).max())
        dev1 = max(dev1, np.abs(w - 1.0).max())
    return peak / start, w, x, dev1


def part_v2():
    print("(V2) 1 次元の二相の並進（dual）")
    n = 64
    h = 1.0 / n
    noise = 1e-3 * np.random.default_rng(0).standard_normal(n)
    grow, dev = {}, {}
    for scheme, ratio in itertools.product(("donor", "KA", "KB", "none"), (1.0, 1e3, 1e6)):
        g_ = d_ = 0.0
        for C, off in itertools.product((0.1, 0.25, 0.5), (0.0, 0.3, 0.5)):
            with np.errstate(over="ignore", invalid="ignore"):
                gg = run(n, ratio, C, scheme, int(30 / C), (8 + off) * h, (24 + off) * h, lambda x: np.sin(2 * np.pi * x) + noise)[0]
                dd = run(n, ratio, C, scheme, int(30 / C), (8 + off) * h, (24 + off) * h, lambda x: np.ones_like(x))[3]
            g_, d_ = max(g_, gg if np.isfinite(gg) else np.inf), max(d_, dd if np.isfinite(dd) else np.inf)
        grow[(scheme, ratio)], dev[(scheme, ratio)] = g_, d_
    for scheme in ("donor", "KA", "KB", "none"):
        print("   %-5s 最大値の増え方（密度比 1 / 1e3 / 1e6）：%s   一様な w のずれ：%s" % (
            scheme, " / ".join("%.6g" % grow[(scheme, r)] for r in (1.0, 1e3, 1e6)), " / ".join("%.1e" % dev[(scheme, r)] for r in (1.0, 1e3, 1e6))))
    expect("(V2-1)", all(dev[(s, r)] <= 10 * r * EPS for s in ("KA", "KB") for r in (1.0, 1e3, 1e6)), "一様な w のずれ ≤ 10 r ε")
    expect("(V2-2)", all(grow[(s, r)] <= 1.01 * grow[(s, 1.0)] for s in ("KA", "KB") for r in (1e3, 1e6)),
           "密度比 1 の値との比：K-A %.4f・%.4f、K-B %.4f・%.4f" % tuple(grow[(s, r)] / grow[(s, 1.0)] for s in ("KA", "KB") for r in (1e3, 1e6)))

    C = 0.4
    w0 = lambda x: np.sin(2 * np.pi * x)                                      # noqa: E731
    err, fields = {}, {}
    for scheme, ratio in itertools.product(("donor", "KA", "KB", "none"), (1.0, 1e3, 1e6)):
        if scheme == "none" and ratio != 1.0:
            continue
        for nn in (64, 128, 256, 512):
            steps = int(0.37 * nn / C)
            _, w, x, _ = run(nn, ratio, C, scheme, steps, 0.2, 0.6, w0)
            e = np.abs(w - w0(x - steps * C / nn))
            err[(scheme, ratio, nn)] = (e.mean(), e.max())
            fields[(scheme, ratio, nn)] = w
    order = lambda s, r, q: np.log2(err[(s, r, 256)][q] / err[(s, r, 512)][q])   # noqa: E731
    for scheme, ratio in itertools.product(("donor", "KA", "KB"), (1.0, 1e3, 1e6)):
        print("   %-5s 密度比 %-5g L1 %s（次数 %.2f） 最大 %s（次数 %.2f）" % (
            scheme, ratio, " ".join("%.2e" % err[(scheme, ratio, q)][0] for q in (64, 128, 256, 512)), order(scheme, ratio, 0),
            " ".join("%.2e" % err[(scheme, ratio, q)][1] for q in (64, 128, 256, 512)), order(scheme, ratio, 1)))
    same = max(np.abs(fields[(s, 1.0, q)] - fields[("none", 1.0, q)]).max() for s in ("KA", "KB") for q in (64, 128, 256, 512))
    expect("(V2-3)", same <= 1e-12 and all(2.7 <= order("KA", 1.0, q) <= 3.3 for q in (0, 1)),
           "密度比 1：none との差 %.1e、次数 L1 %.2f・最大 %.2f" % (same, order("KA", 1.0, 0), order("KA", 1.0, 1)))
    expect("(V2-4)", all(1.7 <= order("KA", r, 0) <= 2.3 and 0.8 <= order("KA", r, 1) <= 1.3 for r in (1e3, 1e6)),
           "K-A：L1 の次数 %.2f・%.2f、最大の次数 %.2f・%.2f（密度比 1e3・1e6）" % (order("KA", 1e3, 0), order("KA", 1e6, 0), order("KA", 1e3, 1), order("KA", 1e6, 1)))
    q1, q2 = err[("KA", 1e3, 512)][0] / err[("donor", 1e3, 512)][0], err[("KA", 1e3, 512)][1] / err[("donor", 1e3, 512)][1]
    expect("(V2-5)", q1 <= 0.1 and q2 <= 0.5, "K-A ÷ donor（N = 512、密度比 1e3）：L1 %.3g、最大 %.3g" % (q1, q2))
    rat = {q: (err[("KB", 1e3, q)][0] / err[("KA", 1e3, q)][0], err[("KB", 1e3, q)][1] / err[("KA", 1e3, q)][1]) for q in (256, 512)}
    keep = all(min(rat[q]) <= 0.5 for q in (256, 512))
    expect("(V2-6)", not keep, "K-B ÷ K-A（密度比 1e3）：N = 256 で L1 %.3g・最大 %.3g、N = 512 で L1 %.3g・最大 %.3g → K-B を候補に%s" % (
        rat[256][0], rat[256][1], rat[512][0], rat[512][1], "残す（D の予測の外れ）" if keep else "残さない（D の予測のとおり）"))
    print("   記録：K-B ÷ K-A（密度比 1e6）：N = 256 で L1 %.3g・最大 %.3g、N = 512 で L1 %.3g・最大 %.3g" % tuple(
        err[("KB", 1e6, q)][k] / err[("KA", 1e6, q)][k] for q in (256, 512) for k in (0, 1)))


N3, C3, STEPS3 = 64, 0.25, 256


def mass_list(ratio, off):
    h = 1.0 / N3
    a, b = (8 + off) * h, (24 + off) * h
    out = []
    for _ in range(STEPS3):
        out.append(MO.masses(N3, ratio, C3, "dual", a, b) + (static_inner(N3, ratio, a, b),))
        a, b = a + C3 * h, b + C3 * h
        if a >= 1.0:
            a, b = a - 1.0, b - 1.0
    return out


def op_norm(ratio, off, scheme):
    """max_n of the M-norm of the product of the step matrices (a linear scheme), the step of the maximum and the top right vectors."""
    ms = mass_list(ratio, off)
    P = np.eye(N3)
    m0 = ms[0][0]
    best, where, vecs = 0.0, 0, None
    for k, (mm, out, inn) in enumerate(ms):
        A = np.stack([step_k(col, mm, out, C3, scheme, inn)[0] for col in np.eye(N3)], axis=1)
        mm1 = mm - out + np.roll(out, 1)
        P = A @ P
        _, s, vt = np.linalg.svd(np.sqrt(mm1)[:, None] * P / np.sqrt(m0)[None, :])
        if s[0] > best:
            best, where, vecs = float(s[0]), k + 1, (vt[:3] / np.sqrt(m0)[None, :])
    return best, where, vecs


def growth(w0, ms, scheme):
    w = np.asarray(w0, float)
    e0 = np.sqrt((ms[0][0] * w * w).sum())
    if e0 == 0.0 or not np.isfinite(e0):
        return 0.0
    best = 0.0
    for mm, out, inn in ms:
        w, mm1 = step_k(w, mm, out, C3, scheme, inn)
        best = max(best, float(np.sqrt((mm1 * w * w).sum()) / e0))
    return best


def search(args):
    ratio, off, scheme, use_sv = args
    from scipy.optimize import minimize
    ms = mass_list(ratio, off)
    rng = np.random.default_rng(5)
    h = 1.0 / N3
    starts = [rng.standard_normal(N3) for _ in range(40)]
    for edge in (8 + off, 24 + off):
        for k in range(int(edge) - 4, int(edge) + 5):
            e = np.zeros(N3)
            e[k % N3] = 1.0
            starts.append(e)
    if use_sv:
        starts = list(op_norm(ratio, off, "iiiLs" if scheme.endswith("s") else "iiiL")[2]) + starts
    vals = sorted(((growth(s, ms, scheme), i) for i, s in enumerate(starts)), reverse=True)
    best, vec = vals[0][0], starts[vals[0][1]]
    for _, i in vals[:3]:
        r = minimize(lambda z: -np.log(max(growth(z, ms, scheme), 1e-300)), starts[i], method="L-BFGS-B", options={"maxiter": 40, "maxfun": 3000})
        g_ = growth(r.x, ms, scheme)
        if g_ > best:
            best, vec = g_, r.x
    _ = h
    VEC[args] = vec
    return args, best, vals[0][0]


VEC = {}


def post4_job(ratio, scheme="KB"):
    args = (ratio, 0.0, scheme, True)
    _, best, _ = search(args)
    w = np.asarray(VEC[args], float)
    ms = mass_list(ratio, 0.0)
    e0, m0 = np.sqrt((ms[0][0] * w * w).sum()), np.abs(w).max()
    hist, peak = [], 1.0
    for _ in range(4):
        for mm, out, inn in ms:
            w, mm1 = step_k(w, mm, out, C3, scheme, inn)
            hist.append(float(np.sqrt((mm1 * w * w).sum()) / e0))
            peak = max(peak, float(np.abs(w).max() / m0))
    hist = np.array(hist)
    return ratio, best, [float(hist[q * STEPS3:(q + 1) * STEPS3].max()) for q in range(4)], int(hist.argmax()) + 1, float(hist[-1]), peak


def part_post4():
    from concurrent.futures import ProcessPoolExecutor
    print("(P4) K-B の、見つかった擾乱を 4 周期運ぶ（位置 0）")
    with ProcessPoolExecutor(2) as ex:
        for ratio, best, P, when, end, peak in ex.map(post4_job, (1e3, 1e6)):
            word = "増えた後に減る（過渡）" if P[3] <= P[0] and end <= 0.9 * P[0] else "増え続ける" if P[3] >= 1.5 * P[0] else "どちらとも言えない"
            print("   密度比 %-5g 探索の値 %.4f、周期ごとの最大 %s、最大の時刻 %d ステップ目、終わり %.4f、最大のノルムの倍率 %.4f → %s" % (
                ratio, best, " ".join("%.4f" % x for x in P), when, end, peak, word), flush=True)


def part_v3(workers):
    from concurrent.futures import ProcessPoolExecutor
    print("(V3) 質量の内積での過渡の増幅（N = %d、C = %.2f、%d ステップ）" % (N3, C3, STEPS3))
    ka = {(r, o): op_norm(r, o, "KA")[0] for r in (1.0, 1e3, 1e6) for o in (0.0, 0.3)}
    for o in (0.0, 0.3):
        print("   K-A 位置 %.1f h：%s" % (o, " / ".join("%.6f" % ka[(r, o)] for r in (1.0, 1e3, 1e6))))
    expect("(V3-1)", all(ka[(r, o)] <= 1.01 * ka[(1.0, o)] and ka[(r, o)] <= 1.02 for r in (1e3, 1e6) for o in (0.0, 0.3)), "K-A（線形）の行列のノルム")
    exact = {o: op_norm(1e6, o, "iiiL")[0] for o in (0.0, 0.3)}
    jobs = [(1e6, o, "iiiL", False) for o in (0.0, 0.3)] + [(r, o, "KB", True) for r in (1.0, 1e3, 1e6) for o in (0.0, 0.3)]
    with ProcessPoolExecutor(workers) as ex:
        res = {a: (b, c) for a, b, c in ex.map(search, jobs, chunksize=1)}
    power = {o: res[(1e6, o, "iiiL", False)][0] / exact[o] for o in (0.0, 0.3)}
    for o in (0.0, 0.3):
        print("   (iii-L) 密度比 1e6 位置 %.1f h：厳密 %.4g、探索 %.4g（磨く前 %.4g）、比 %.3f" % (o, exact[o], res[(1e6, o, "iiiL", False)][0], res[(1e6, o, "iiiL", False)][1], power[o]))
    ok0 = all(power[o] >= 0.5 for o in (0.0, 0.3))
    expect("(V3-0)", ok0, "探索の力（厳密な値との比）：%.3f・%.3f" % (power[0.0], power[0.3]))
    kb = {(r, o): res[(r, o, "KB", True)][0] for r in (1.0, 1e3, 1e6) for o in (0.0, 0.3)}
    for o in (0.0, 0.3):
        print("   K-B 位置 %.1f h：%s（磨く前 %s）" % (o, " / ".join("%.6f" % kb[(r, o)] for r in (1.0, 1e3, 1e6)),
                                              " / ".join("%.6f" % res[(r, o, "KB", True)][1] for r in (1.0, 1e3, 1e6))))
    top3, top6 = max(kb[(1e3, o)] for o in (0.0, 0.3)), max(kb[(1e6, o)] for o in (0.0, 0.3))
    expect("(V3-2)", top3 <= 1.05 and top6 <= 1.05, "K-B の、見つかった最大：密度比 1e3 で %.4f、1e6 で %.4f" % (top3, top6))
    if top6 >= 2.0 and top6 / top3 >= 2.0:
        word = "strict を帯に入れた形でも、密度比とともに増える過渡の増幅がある（模型）"
    elif top3 <= 1.05 and top6 <= 1.05 and ok0:
        word = "探した範囲では、見つからない（無いことの証明ではない）"
    else:
        word = "確かめられない"
    print("   読み（流す前に固定した表）：%s" % word)


# ---------------------------------------------------------------- (V4)
def v4_setup(n):
    h = 1.0 / n
    xn = np.arange(n) * h
    X, Y = np.meshgrid(xn, xn, indexing="ij")
    psi = 0.5 * np.sin(2 * np.pi * X) * np.sin(2 * np.pi * Y) / (2 * np.pi)
    u = 0.5 + (np.roll(psi, -1, 1) - psi) / h
    v = 0.3 - (np.roll(psi, -1, 0) - psi) / h
    Xc, Yc = X + 0.5 * h, Y + 0.5 * h
    sf = lambda k: np.sin(np.pi * k * h) / (np.pi * k * h)                    # noqa: E731
    w = np.sin(2 * np.pi * (Xc + 0.1)) * np.cos(2 * np.pi * (Yc - 0.2)) * sf(1) ** 2 + 0.3 * np.cos(4 * np.pi * Yc) * sf(2)
    return u, v, w


def v4_sweep(w, wcorr, vel, ax, dt, h, scheme, dil):
    Phi = vel * dt * h
    pos = Phi > 0
    wm1, wm2, wp1 = np.roll(w, 1, ax), np.roll(w, 2, ax), np.roll(w, -1, ax)
    G, D, U = np.where(pos, wm1, w), np.where(pos, w, wm1), np.where(pos, wm2, wp1)
    val = G if scheme == "donor" else G + n3_delta(D - G, G - U, np.abs(Phi) / h**2)
    F = Phi * val
    new = w - (np.roll(F, -1, ax) - F) / h**2
    if dil:
        new = new + wcorr * (np.roll(Phi, -1, ax) - Phi) / h**2
    return new


def v4_run(n, dt, steps, scheme, dil="start", w=None):
    u, v, w0 = v4_setup(n)
    w = w0 if w is None else w
    h = 1.0 / n
    for s in range(steps):
        ws = w
        for vel, ax in (((u, 0), (v, 1)) if s % 2 == 0 else ((v, 1), (u, 0))):
            w = v4_sweep(w, ws if dil == "start" else w, vel, ax, dt, h, scheme, dil != "none")
    return w


def rms(x):
    return float(np.sqrt((np.asarray(x) ** 2).mean()))


def restrict(w):
    return 0.25 * (w[0::2, 0::2] + w[1::2, 0::2] + w[0::2, 1::2] + w[1::2, 1::2])


def part_v4():
    print("(V4) 2 次元・単相の掃過の形")
    T = 0.25
    one = np.ones((64, 64))
    w0 = v4_setup(64)[2]
    fs = np.abs(v4_run(64, 1.0 / 1024, 256, "N3", w=one) - 1.0).max()
    fs_mut = np.abs(v4_run(64, 1.0 / 1024, 256, "N3", dil="none", w=one) - 1.0).max()
    cons = abs(v4_run(64, 1.0 / 1024, 256, "N3").sum() - w0.sum()) / np.abs(w0).sum()
    cons_mut = abs(v4_run(64, 1.0 / 1024, 256, "N3", dil="current").sum() - w0.sum()) / np.abs(w0).sum()
    expect("(V4-0)", fs <= 1e-12 and cons <= 1e-12 and fs_mut >= 1e-4 and cons_mut >= 1e-8,
           "一様な w のずれ %.1e（補正なしの変異 %.1e）、Σ w の変化 %.1e（その時点の値の変異 %.1e）" % (fs, fs_mut, cons, cons_mut))
    orders = {}
    for scheme in ("donor", "N3"):
        sol = {n: v4_run(n, 1.0 / 1024, int(round(T * 1024)), scheme) for n in (32, 64, 128, 256)}
        d = [rms(sol[n] - restrict(sol[2 * n])) for n in (32, 64, 128)]
        orders[scheme] = (np.log2(d[0] / d[1]), np.log2(d[1] / d[2]))
        print("   空間 %-5s 隣の格子との差 %s、次数 %.2f・%.2f" % (scheme, " ".join("%.3e" % x for x in d), *orders[scheme]))
    expect("(V4-1)", 0.8 <= orders["donor"][1] <= 1.2 and orders["N3"][1] >= 1.7, "空間の次数（128/256 の側）：donor %.2f、N3 %.2f" % (orders["donor"][1], orders["N3"][1]))
    dt0 = 1.0 / 256
    ratios, lin = {}, {}
    for scheme in ("donor", "N3"):
        info = {}
        for n in (64, 128):
            f = [v4_run(n, dt0 / 2**k, int(round(T / (dt0 / 2**k))), scheme) for k in range(4)]
            d = [f[k] - f[k + 1] for k in range(3)]
            a0, a1 = 2.0 * (4.0 * d[1] - d[0]) / dt0, 4.0 * (4.0 * d[2] - d[1]) / dt0
            info[n] = dict(r=(rms(d[0]) / rms(d[1]), rms(d[1]) / rms(d[2])), a=rms(a1), phi=rms(a1) * dt0 / 8.0 / rms(d[2]), mis=rms(a0 - a1) / rms(a1))
        ratios[scheme] = info[128]["r"]
        lin[scheme] = (all(info[n]["phi"] > 0.1 and info[n]["mis"] <= 0.2 for n in (64, 128)), info[64]["a"] / info[128]["a"])
        print("   時間 %-5s N = 128 の隣の差の比 %.2f・%.2f。φ %.2f・%.2f、2 つの見積もりの差 %.3f・%.3f、s = %.3f" % (
            scheme, *info[128]["r"], info[64]["phi"], info[128]["phi"], info[64]["mis"], info[128]["mis"], lin[scheme][1]))
    expect("(V4-2)", all(1.6 <= x <= 2.6 for s in ("donor", "N3") for x in ratios[s]), "時間：隣の差の比（1 次なら 2）")
    expect("(V4-3)", all(lin[s][0] and 0.7 <= lin[s][1] <= 1.4 for s in ("donor", "N3")),
           "Δt に比例する成分の係数：donor s = %.3f、N3 s = %.3f（LINEAR：%s・%s）" % (lin["donor"][1], lin["N3"][1], lin["donor"][0], lin["N3"][0]))


def post5_job(ratio):
    return post4_job(ratio, "KBs")


def part_post5():
    from concurrent.futures import ProcessPoolExecutor
    print("(P5) 設計の形（始めの密度だけで決める帯：K-As・K-Bs）での流し直し")
    n = 64
    h = 1.0 / n
    noise = 1e-3 * np.random.default_rng(0).standard_normal(n)
    grow, dev = {}, {}
    for scheme, ratio in itertools.product(("KAs", "KBs"), (1.0, 1e3, 1e6)):
        g_ = d_ = 0.0
        for C, off in itertools.product((0.1, 0.25, 0.5), (0.0, 0.3, 0.5)):
            g_ = max(g_, run(n, ratio, C, scheme, int(30 / C), (8 + off) * h, (24 + off) * h, lambda x: np.sin(2 * np.pi * x) + noise)[0])
            d_ = max(d_, run(n, ratio, C, scheme, int(30 / C), (8 + off) * h, (24 + off) * h, lambda x: np.ones_like(x))[3])
        grow[(scheme, ratio)], dev[(scheme, ratio)] = g_, d_
    for scheme in ("KAs", "KBs"):
        print("   %-4s 最大値の増え方（密度比 1 / 1e3 / 1e6）：%s   一様な w のずれ：%s" % (
            scheme, " / ".join("%.6g" % grow[(scheme, r)] for r in (1.0, 1e3, 1e6)), " / ".join("%.1e" % dev[(scheme, r)] for r in (1.0, 1e3, 1e6))))
    expect("(P5-1)", all(dev[(s_, r)] <= 10 * r * EPS and grow[(s_, r)] <= 1.01 * grow[(s_, 1.0)] for s_ in ("KAs", "KBs") for r in (1.0, 1e3, 1e6)),
           "一様な w のずれ ≤ 10 r ε、最大値の増え方 ≤ 1.01 倍")
    C = 0.4
    w0 = lambda x: np.sin(2 * np.pi * x)                                      # noqa: E731
    err, fields = {}, {}
    for scheme, ratio in (("donor", 1e3), ("KAs", 1e3), ("KBs", 1e3), ("KAs", 1e6), ("KBs", 1e6), ("KAs", 1.0), ("KBs", 1.0), ("none", 1.0)):
        for nn in (64, 128, 256, 512, 1024):
            steps = int(0.37 * nn / C)
            _, w, x, _ = run(nn, ratio, C, scheme, steps, 0.2, 0.6, w0)
            e = np.abs(w - w0(x - steps * C / nn))
            err[(scheme, ratio, nn)] = (e.mean(), e.max())
            fields[(scheme, ratio, nn)] = w
    for scheme, ratio in (("donor", 1e3), ("KAs", 1e3), ("KBs", 1e3), ("KAs", 1e6), ("KBs", 1e6)):
        print("   %-5s 密度比 %-5g L1 %s  最大 %s" % (scheme, ratio, " ".join("%.2e" % err[(scheme, ratio, q)][0] for q in (64, 128, 256, 512, 1024)),
                                             " ".join("%.2e" % err[(scheme, ratio, q)][1] for q in (64, 128, 256, 512, 1024))))
    same = max(np.abs(fields[(s_, 1.0, q)] - fields[("none", 1.0, q)]).max() for s_ in ("KAs", "KBs") for q in (64, 128, 256, 512, 1024))
    expect("(P5-2)", same <= 1e-12, "密度比 1：none との差 %.1e" % same)
    od = lambda s_, q: np.log2(err[(s_, 1e3, 256)][q] / err[(s_, 1e3, 512)][q])   # noqa: E731
    qa = [err[("KAs", 1e3, 512)][k] / err[("donor", 1e3, 512)][k] for k in (0, 1)]
    qb = [err[("KBs", 1e3, q)][k] / err[("KAs", 1e3, q)][k] for q in (256, 512) for k in (0, 1)]
    expect("(P5-3)", 1.4 <= od("KAs", 0) <= 1.9 and 0.6 <= od("KAs", 1) <= 1.1 and qa[0] <= 0.15 and qa[1] <= 0.6 and max(qb) <= 0.6,
           "K-As の次数 L1 %.2f・最大 %.2f（K-Bs：%.2f・%.2f）。K-As ÷ donor：L1 %.3g・最大 %.3g。K-Bs ÷ K-As：%s" % (
               od("KAs", 0), od("KAs", 1), od("KBs", 0), od("KBs", 1), qa[0], qa[1], "・".join("%.3g" % v for v in qb)))
    ka = {(r, o): op_norm(r, o, "KAs")[0] for r in (1.0, 1e3, 1e6) for o in (0.0, 0.3)}
    expect("(P5-4)", all(ka[(r, o)] <= 1.01 * ka[(1.0, o)] and ka[(r, o)] <= 1.02 for r in (1e3, 1e6) for o in (0.0, 0.3)),
           "K-As の行列のノルム：位置 0 で %s、0.3 h で %s" % (" / ".join("%.6f" % ka[(r, 0.0)] for r in (1.0, 1e3, 1e6)), " / ".join("%.6f" % ka[(r, 0.3)] for r in (1.0, 1e3, 1e6))))
    with ProcessPoolExecutor(2) as ex:
        for ratio, best, P, when, end, peak in ex.map(post5_job, (1e3, 1e6)):
            word = "増えた後に減る（過渡）" if P[3] <= P[0] and end <= 0.9 * P[0] else "増え続ける" if P[3] >= 1.5 * P[0] else "どちらとも言えない"
            print("(P5-5) 記録：K-Bs 密度比 %-5g 探索の値 %.4f、周期ごとの最大 %s、最大の時刻 %d ステップ目、終わり %.4f、最大のノルムの倍率 %.4f → %s" % (
                ratio, best, " ".join("%.4f" % x for x in P), when, end, peak, word), flush=True)


# ---------------------------------------------------------------- the rows added after the first results (--post)
def v4_run_fixed(n, dt, steps, scheme):
    u, v, w = v4_setup(n)
    h = 1.0 / n
    for _ in range(steps):
        ws = w
        for vel, ax in ((u, 0), (v, 1)):
            w = v4_sweep(w, ws, vel, ax, dt, h, scheme, True)
    return w


def s1_model(n, dt, steps, form, kappa_on=True):
    h = 1.0 / n
    x = (np.arange(n) + 0.5) * h
    kap = (1.0 + 0.8 * np.sin(2 * np.pi * x)) if kappa_on else np.zeros(n)
    u = np.sin(2 * np.pi * x) + 0.5 * np.cos(4 * np.pi * x)
    C = dt / h
    gam = 1.0 - 1.0 / np.sqrt(2.0)

    def face(w, cc, kind):
        if kind == "donor":
            return w
        return w + n3_delta(np.roll(w, -1) - w, w - np.roll(w, 1), cc)

    def div(fv):
        return (fv - np.roll(fv, 1)) / h
    for _ in range(steps):
        rate = -div(face(u, 0.0, "donor" if form == "donor" else "n3"))
        Uh = (u + 0.5 * dt * rate) / (1.0 + 0.5 * dt * kap)
        if form == "mid":
            us = u - dt * div(face(Uh, 0.0, "n3"))
        elif form == "donor":
            us = u - dt * div(u)
        else:
            us = u - dt * div(face(u, C, "n3"))
        a = (us - u) / dt
        U1 = (u + gam * dt * a) / (1.0 + gam * dt * kap)
        k1 = (U1 - u) / (gam * dt)
        u = (u + (1.0 - gam) * dt * k1 + gam * dt * a) / (1.0 + gam * dt * kap)
    return u


def part_post():
    print("追加の行（結果を見た後に足した。期待は、流す前のコミットに固定）")
    T, dt0 = 0.25, 1.0 / 256
    info = {}
    for n in (64, 128):
        f = [v4_run_fixed(n, dt0 / 2**k, int(round(T / (dt0 / 2**k))), "N3") for k in range(4)]
        d = [f[k] - f[k + 1] for k in range(3)]
        a0, a1 = 2.0 * (4.0 * d[1] - d[0]) / dt0, 4.0 * (4.0 * d[2] - d[1]) / dt0
        info[n] = dict(r=(rms(d[0]) / rms(d[1]), rms(d[1]) / rms(d[2])), a=rms(a1), phi=rms(a1) * dt0 / 8.0 / rms(d[2]), mis=rms(a0 - a1) / rms(a1))
    s_ = info[64]["a"] / info[128]["a"]
    lin = all(info[n]["phi"] > 0.1 and info[n]["mis"] <= 0.2 for n in (64, 128))
    expect("(P1)", all(1.6 <= x <= 2.6 for x in info[128]["r"]) and lin and 0.7 <= s_ <= 1.4,
           "順を入れ替えない N3：N = 128 の隣の差の比 %.2f・%.2f、s = %.3f（LINEAR：%s。φ %.2f・%.2f）" % (*info[128]["r"], s_, lin, info[64]["phi"], info[128]["phi"]))

    C = 0.4
    w0 = lambda x: np.sin(2 * np.pi * x)                                      # noqa: E731
    err = {}
    for scheme, nn in itertools.product(("KA", "KB"), (1024, 2048)):
        steps = int(0.37 * nn / C)
        _, w, x, _ = run(nn, 1e3, C, scheme, steps, 0.2, 0.6, w0)
        e = np.abs(w - w0(x - steps * C / nn))
        err[(scheme, nn)] = (e.mean(), e.max())
    expect("(P2)", all(err[("KB", q)][k] <= err[("KA", q)][k] for q in (1024, 2048) for k in (0, 1)),
           "密度比 1e3：K-A の L1 %.2e・%.2e、最大 %.2e・%.2e。K-B の L1 %.2e・%.2e、最大 %.2e・%.2e（N = 1024・2048）" % (
               err[("KA", 1024)][0], err[("KA", 2048)][0], err[("KA", 1024)][1], err[("KA", 2048)][1],
               err[("KB", 1024)][0], err[("KB", 2048)][0], err[("KB", 1024)][1], err[("KB", 2048)][1]))

    res = {}
    for form in ("mid", "donor", "swept"):
        f = [s1_model(128, dt0 / 2**k, int(round(T / (dt0 / 2**k))), form) for k in range(4)]
        d = [f[k] - f[k + 1] for k in range(3)]
        res[form] = dict(r=(rms(d[0]) / rms(d[1]), rms(d[1]) / rms(d[2])), a=rms(4.0 * (4.0 * d[2] - d[1]) / dt0), d0=rms(d[0]))
        print("   S1 の模型 %-5s 隣の差 %.3e %.3e %.3e、比 %.2f・%.2f" % (form, rms(d[0]), rms(d[1]), rms(d[2]), *res[form]["r"]))
    expect("(P3-1)", all(3.4 <= x <= 4.6 for x in res["mid"]["r"]), "mid：%.2f・%.2f" % res["mid"]["r"])
    expect("(P3-2)", all(1.6 <= x <= 2.6 for x in res["donor"]["r"]), "donor：%.2f・%.2f" % res["donor"]["r"])
    expect("(P3-3)", all(1.6 <= x <= 2.6 for x in res["swept"]["r"]), "swept：%.2f・%.2f" % res["swept"]["r"])
    print("(P3-4) 記録：‖a⁽¹⁾‖(swept) ÷ ‖a⁽¹⁾‖(donor) = %.3f（‖a⁽¹⁾‖：mid %.3e、donor %.3e、swept %.3e）" % (
        res["swept"]["a"] / res["donor"]["a"], res["mid"]["a"], res["donor"]["a"], res["swept"]["a"]))
    d0 = {}
    for form in ("donor", "swept"):
        f = [s1_model(128, dt0 / 2**k, int(round(T / (dt0 / 2**k))), form, kappa_on=False) for k in range(2)]
        d0[form] = rms(f[0] - f[1])
    expect("(P3-5)", d0["swept"] <= 0.01 * d0["donor"], "κ ≡ 0：‖d₀‖ swept %.3e、donor %.3e（比 %.2e）" % (d0["swept"], d0["donor"], d0["swept"] / d0["donor"]))


if __name__ == "__main__":
    if "--post5" in sys.argv:
        part_post5()
        print("(P5)：全て当たり" if OK[0] else "(P5)：外れあり")
        sys.exit(0)
    if "--post4" in sys.argv:
        part_post4()
        sys.exit(0)
    if "--post" in sys.argv:
        part_post()
        print("追加の行：全て当たり" if OK[0] else "追加の行：外れあり")
        sys.exit(0)
    workers = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 8
    parts = [a for a in sys.argv[1:] if a.startswith("--v")]
    if not parts or "--v0" in parts:
        part_v0()
    if not parts or "--v1" in parts:
        part_v1()
    if not parts or "--v2" in parts:
        part_v2()
    if not parts or "--v4" in parts:
        part_v4()
    if not parts or "--v3" in parts:
        part_v3(workers)
    print("全て当たり" if OK[0] else "外れあり")
