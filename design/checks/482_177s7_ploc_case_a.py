"""#482 順 177 の段 7（B の 1 行：#482 7672274873 の測りへの足し。行：G2・G7）：案 A の切り方（事象の時刻を小区間の端に入れ、質量の割合 (1 + δ) で切る）を、
**帯だけの小さい系の形（形 Ploc：小区間ごとの圧力は、界面の ±w セルの帯だけで解く。全体の圧力の解きは、1 ステップに 2 回のまま）**に当てた時の次数。門つき（`_template.entry12`）。
`design/482_177_cross_check.md` の 177.9 節。部品は `482_177_cross_check.py`（`step_points`・`mass_at`・`flux_between`・`pi_gen`・`get_a`・`x0_col`）と `482_c_band_book_spec.py`（`p_loc_g`・`band_rows_g`）を読み込む。
台本を分けた理由：`482_177_cross_check.py` の道具の行が、段 6（密度比 1e4 の参照）で重くなった為（門が、行ごとに通る）。
**方式（同一性）**：流すのは、既に在る帯の並進の模型（N = 32・粘性 0・平らで格子にそろう帯・提供側・拘束つき。格子・質量・発散は、試作の MAC・VOF を読んだ物）。新しい模型は作っていない。
  形 Ploc は、#518 の 94.1 節の式（`p_loc_g`）の、小区間の幅を等分でなくした版（外の圧力の力は、ステップの間 一定：小区間 j には、幅 `w_j` を掛けた力積）。
  **CCD ではない・CCD から導いた作用素でもない。試作のソルバーの結果ではない（試作の升目 #590・#591 の形に、切り方だけを替えた、模型の上の物）。** 採用の提案ではない。
配置：密度比 1e3・提供側・帯の幅 w = 2（順 130 の規則 R と同じ）。(a) 帯の位置 0（事象はステップの境）：擾乱 L・S。(b) 帯の位置 k/7（k = 1…6：事象はステップの途中）の 6 つの 2 乗平均：擾乱 L・S・L14
  （L14 ＝ L の式で、節点の列 14：満ち始める軽い制御体積の上。段 6 の擾乱）。誤差 ＝ 同じ配置の、共通の参照（提供側の中点則・小区間なし・C = 1/8192：別の族）との差。`d_ref` ＝ C = 1/4096 との差。
  次数 ＝ `log₂(誤差(1/4) ÷ 誤差(1/16)) ÷ 2`。並べる形：全体の形 Pπ + 案 A（δ = 1）／帯だけの形 Ploc + 案 A（δ = 1）／Ploc + 事象だけ／Ploc + 等分 16（規則 R の数）。
**読み方・打ち切りの条件（流す前に固定）**
  (ユ) Ploc + 案 A（δ = 1・w = 2）の次数が、5 升目（(a) の L・S、(b) の L・S・L14）の全てで 1.7 以上なら：「案 A の切り方は、帯だけの形（全体の圧力の解きは 1 ステップに 2 回）でも、次数を保つ
       （この模型・密度比 1e3・帯の幅 ±2）」。1.7 未満の升目が在れば、その升目を並べて「その升目では、保たない」。次数に使う誤差が `3 × d_ref` より小さい升目は「読めない（参照）」（どちらとも書かない）。
       並べるだけ（線は無い）：帯に限って変わる分 ＝ Ploc + 案 A の誤差 ÷ 全体の形 Pπ + 案 A の誤差（C = 1/4・1/16）。Ploc + 事象だけ・Ploc + 等分 16 の次数。1 ステップの小区間の数。
       〔見積もり（線ではない）：順 130 の記録で、Ploc(16, 2) は、密度比 1e3・帯の位置 0・2/3 で「当たり」（逐次の差の比の相乗平均 3.8 前後）。切り方を案 A に替えても、同じ程度、と見ている。確かめていない。〕
  (ヨ) 見込み P1（外れたら、結論を出さない：台本か、補題の延ばし方の誤り）。取り直しは、しない。道具の行が外れたら、流さずに止めて、開示。
〔段 7 の結果（head 96b2aae。開示）：(ユ) は 5 升目とも 1.7 以上（1.99・2.00・1.82・1.99・1.99）。帯に限って変わる分は、誤差の比で 1.00〜1.05。
  読み方の外で見えた事：帯の位置 0・擾乱 L で、案 A の Ploc と案 A の Pπ の誤差の差は、C = 1/4・1/8・1/16・1/32 で 5e-06・2.6e-06・1.6e-06・1.5e-06（ノルムの差：下からの見積もり）：
  細かい側で、減り方が鈍る。〕
**段 8（ユーザーの承認その 123。B の #482 7672933877）：案 A の切り方の Ploc は、刻みを細かくした時、大域の圧力の拘束を持つ半離散の系の解に対して、時間 2 次か。Ploc 自身の細かい刻みの極限と分けて読む。**
  読み方・線・打ち切りを、流す前に固定（E が見る）。**上の段 7 の数（C = 1/4〜1/32）は、もう知っている：新しく測るのは、細かい側（C = 1/64〜1/256）・2 つの極限の差・帯の幅 ±4。**
  固定する物：空間の離散化（この帯の模型：N = 32・提供側・拘束つき）・密度比 1e3・帯の幅 ±2・案 A は δ = 1。
  配置：(a) 帯の位置 0（事象はステップの境）：擾乱 L・S。(b) 帯の位置 k/7（k = 1…6：事象はステップの途中）の 6 つの 2 乗平均：擾乱 L・S・L14。計 5 升目。
  **意図する半離散の系の解** ＝ 参照：同じ配置の、提供側の中点則（大域の拘束つき・小区間なし：別の族）の C = 1/32768。`d_ref` ＝ C = 1/16384 との差。誤差 e(C) ＝ 帯が 1 セル進んだ時刻の、参照との差
  （質量のノルム ÷ 始めのノルム）。C = 1/4・1/8・…・1/256（7 つ）。`3 × d_ref` より小さい誤差は、読まない。
  **Ploc 自身の極限** ＝ 案 A の Ploc（±2）の C = 1/1024。自己の差 s ＝ C = 1/512 と 1/1024 の差。**2 つの極限の差** Δ ＝ 案 A の Ploc（C = 1/1024）と参照の差。
  (ラ) 升目ごとの語（案 A の Ploc・±2）：粗い側の次数 `p₁ = log₂(e(1/4) ÷ e(1/16)) ÷ 2`、細かい側の次数 `p₂ = log₂(e(1/16) ÷ e(1/256)) ÷ 4`。
       **`p₁ ≥ 1.7` かつ `p₂ ≥ 1.7` →「時間 2 次（C = 1/4〜1/256）」。** `p₁ ≥ 1.7` で `p₂ < 1.7` →「粗い側だけ（細かい側で落ちる）」。`p₁ < 1.7` →「保たない」。
       次数に使う誤差（e(1/4)・e(1/16)・e(1/256)）のどれかが `3 × d_ref` より小さい →「読めない（参照）」。
  (リ) 2 つの極限：`Δ ≤ 3 × d_ref` →「区別できない（参照の内）」。`Δ > 3 × d_ref` かつ `Δ ≥ 5 × s` →「2 つの極限は違う（差は Δ）」。それ以外 →「Ploc の列が、まだ収束していない：決まらない」。
  (ル) **できあがりの語**：5 升目の全てが「時間 2 次」→「通った（この模型・測った範囲）」。「粗い側だけ」「保たない」が 1 つでも →「通らない」（その升目と、(リ) の Δ を並べる）。
       「読めない」だけが残る時 →「その升目は判定できない」。
  (レ) **原因を分ける測り（1 つ。同じ行で、先に入れておく）**：同じ配置・同じ刻みで、案 A の Pπ（全体）・案 A の Ploc（帯 ±4）・等分 16 の Pπ（全体）を並べる。「通らない」升目について：
       ・案 A の Pπ が、その升目で (ラ) の「時間 2 次」で、案 A の Ploc（±4）の e(1/256) が、±2 の 1/2 以下 → **(c) 圧力の局所化（帯の幅）**。
       ・案 A の Pπ が「時間 2 次」で、±4 が 1/2 以下にならない → **(c) 局所化のうち、帯の幅でない物（外の圧力をステップの間 一定に置く事・全体との結び）**。
       ・案 A の Pπ も「時間 2 次」でなく、等分 16 の Pπ が「時間 2 次」→ **(a) 切り方**。
       ・(b) 局所の閉じた解が Ploc で保たれているか、は、道具の行 T1・T2（帯を全てのセルにすると、全体の形と丸めまで同じ式）で見る：外れたら、流さない。
       ・どれにも当たらない → **(d) 判定できない**。**結果の前に、原因の調べを足さない。結果の後にも、この行の外の調べは、B の判断の後。**
       〔見積もり（線ではない）：段 7 の差（1.5e-06 で鈍る）が床なら、案 A の Ploc の e は、C = 1/128〜1/256（2 次なら 1.3e-06・3e-07）で、そこに当たる：`p₂` は 1.7 を割る、と見ている。確かめていない。〕
  (ロ) 道具の行 T4（参照の列が収束：帯の位置 0・3/7、擾乱 L、C = 1/8192・1/16384・1/32768 の差の比 ≤ 0.6。見積もり：帯の位置 0 は 2 次＝ 0.25、3/7 は、事象が参照のステップの途中：0.5 前後）、
       T5（帯 ±4 の行の数が、±2 より多く、全てのセルより少ない）。取り直しは、しない。
       〔記録（開示）：最初の版（head 8729958）の T4 は、**外れた**：帯の位置 0 は 7.05e-08 → 1.79e-08（比 0.25）、帯の位置 3/7 は 4.05e-09 → 3.01e-09（比 0.74：線 0.6 を超える）。
        帯の位置 3/7 の差は、丸めの大きさ（ステップの数 32768 × ε × 密度比 1e3 ≈ 7.3e-09）まで小さくなっていた：「差が 0.6 倍以下に減る」という線は、差が丸めの床に着いた列には当たらない
        （D の線の誤り：見積もり「0.5 前後」は、丸めの床を見ていなかった）。門が止めたので、読む行・測るだけの行は、1 本も流していない。
        直し：丸めの床 `FLOOR8 = 32768 × ε × 密度比` を置き、T4 は「差の比 ≤ 0.6、または、粗い側の差が `3 × FLOOR8` 以下（列は、丸めの床の内）」。読みの `d_ref` は `max(d_ref, FLOOR8)` に替える
        （参照の限りを、小さく見積もらない側）。(ラ)(リ)(ル)(レ) と E の線は、変えていない。〕
**段 8 の E の線（E の #482 7672995256 の 1 の (ア)。当て方は D の #482 7673020300：数を読む前に固定）：測るだけの行 `eline`**
  升目：密度比 1e3・1e4 × 擾乱 L × 帯の位置 0（成立の升目）。並べるだけ：擾乱 S。`R_半` ＝ 形 Pπ（等分 1024 個・全体）の C = 2⁻¹⁰。`R_自` ＝ 案 A の Ploc（±2・δ = 1）の C = 2⁻¹⁰。
  語 `word0`（帯の位置 0）：比 r1・r2 の `max ÷ min > 2.0` →「読めない（位相で散る）」、使う量が 1e-11 未満か非有限 →「読めない（退化）」、`min(r1, r2) ≥ 3.3` →「当たり」、他は「外れ」。
  (ア-1) 自己の収束：(i) 逐次の差 d（C = 1/4・1/8・1/16・1/32）の比 d0/d1・d1/d2、(ii) `R_自` に対する誤差の比 E(1/4)/E(1/8)・E(1/8)/E(1/16)。両方が「当たり」の時だけ「当たり」。
  (ア-2) 半離散の系への収束：`R_半` に対する誤差の比 E(1/4)/E(1/8)・E(1/8)/E(1/16) に `word0`。E(1/16)/E(1/32) は、並べるだけ。
  (ア-3) 局所化の差：`δ_loc = ‖x_自(2⁻¹⁰) − x_半(2⁻¹⁰)‖ ≤ 0.1 × min(E_半(1/4), E_半(1/8), E_半(1/16))`。外れたら、(ア-2) は「読めない（局所化の差が、時間の誤差と同じ桁）」。
  (ア) の成立：密度比 1e3・1e4 の擾乱 L で、(ア-1)(ア-2) が「当たり」、(ア-3) が通る。並べる形（語を付けるが、成立には入れない）：案 A の Pπ・等分 8 の Ploc（±2）。
  道具の行（E の (a)(b)(c)）：T2e（(a)：帯 ＝ 全てのセルの Ploc ＝ 形 Pπ〔同じ切り方〕。線 `max(1e-9, 100 × 密度比 × 4n × ε)`）、T6（(b)：帯 ＝ 空の Ploc〔等分 8〕＝ 形 P〔帯の位置 0〕。同じ線）、
  T7（(c)：等分の Ploc(8, 2) の逐次の差の比が、#518 の 94.3 節の記録〔密度比 100：L・0 3.66・3.56／S・0 3.97・3.99／L・2/3 3.94・3.46／S・2/3 3.94・3.98〕と 2 桁〔差 ≤ 0.05〕）。
  **B への「通った」は、E の (ア) の成立と、D の (ル) の「通った」の、両方の時だけ。** 計算：`R_半` は、密度比ごとに 1 スレッドで 17 分ほど（2 本を並べる）。
〔段 8 の結果（head 313e4fc。開示）：E の (ア) は成立（密度比 1e3・1e4）。D の (ル) は「通らない」：帯の位置 0・擾乱 L の升目で、δ = 1 の案 A の Ploc（±2）は p₁ 1.99・p₂ 1.47
  （案 A の Pπ〔全体〕も p₂ 1.62。等分 16 の Pπ は 1.84）。(レ) の表では (a) 切り方。報告 #482 7673633282。B の判断 #482 7673677712：試作へは進まない。〕
**段 9（B の #482 7673677712 の「D へ（1 回）」）：案 A の切り方を、刻みを細かくしても時間 2 次を保つ形に直せるか。候補は 2 つ。読み方は、段 8 と同じ 2 つ。流す前に固定**
  落ちる仕組みの見立て（文書 177.11 節。式で 1 段）：帯の位置 0・擾乱 L の升目の誤差は、`e(C) ≈ K₂ C² + e_層(δ)`。`e_層`：満ち始めの層（質量が ε の数倍になるまで）を、質量の割合 (1 + δ) の小区間で
  扱う誤差。層の中の小区間の並びは、物理の時間で、刻み C に依らない（質量の割合で決まる）ので、`e_層` は C に依らない：床。段 8 の記録から（手元の計算）：`K₂ = e(1/4) × 16 = 0.0193`、
  `e − K₂C²` は、C = 1/64・1/128・1/256 で 0.9e-06・0.58e-06・0.54e-06（案 A の Pπ・δ = 1）。「事象だけ」が 1.25 になる升目（177.7 節の C0）は、同じ層を、小区間 1 個で扱う時（δ → ∞）の、同じ仕組み、と見ている。
  **候補（方式の名：「δ を固定した案 A」と分ける）**
    **案 A1**：δ を刻みに比例させる：`δ(C) = min(1, 4C)`（C = 1/4 で δ = 1：これまでの形）。根拠の見積もり：小区間 1 つの誤差が (割合 − 1)³、層の中の数が `ln(·) ÷ δ` なら、`e_層 ∝ δ²`：δ ∝ C で、C² に付いて行く。
    **案 A2**：`δ(C) = min(1, 2C)`（A1 の半分：C = 1/4 で δ = 1/2）。同じ見積もりの下で、床が A1 の 1/4（A1 が、係数の分だけ足りなかった時の側）。
      〔流す前の直し（開示）：最初の下書きの A2 は `δ = min(1, 8 C^1.5)`。解きの無い数え上げの試しで、小区間の数の平均が、C = 1/128 で 17.90（密度比 1e3）・24.42（1e4）：(ワ) の線 16 を超えると
       分かった（D の数の見積もりの誤り）。誤差は、どの候補も、まだ 1 つも測っていない。数の線を満たす形（A1 の半分）に替えた。試しの数：A1 は 3.4〜4.8（1e3）・4.5〜6.5（1e4）。〕
  読み方（どちらの候補にも、そのまま当てる）：
    E の線（#482 7672995256 の (ア)。当て方は #482 7673020300）：`R_半` ＝ 形 Pπ（等分 1024 個）の C = 2⁻¹⁰、`R_自` ＝ その候補の Ploc（±2）の C = 2⁻¹⁰。密度比 1e3・1e4・擾乱 L・帯の位置 0。
    D の読み（上の (ラ)(リ)(ル)）：別の族の参照（C = 1/32768）・C = 1/4〜1/256・5 升目・線 1.7。**「通った」＝ 1 つの候補が、E の (ア) の成立と、D の (ル) の「通った」の、両方。**
  (ワ) 小区間の数（測るだけの行 `cnt9`：解きは無い。**誤差の行より先に流す**）：候補ごとに、1 ステップの小区間の数の平均（帯の位置 0 と k/7 の最大。C = 1/4〜1/256 と 2⁻¹⁰。密度比 1e3・1e4）。
       **平均が 16（等分 16）を超える C が、C = 1/4〜1/256 に 1 つでも在れば、その候補は、誤差を測らずに「止める（数）」**。Ploc の局所の解きの回数 ＝ 2 ×（小区間の数）、全体の圧力の解き ＝ 2（1 ステップ）。
       密度比の対数の上限：密度比 1e3 → 1e4 で、平均の数が、`log(1e4 × C ÷ 2) ÷ log(1e3 × C ÷ 2)` の 1.5 倍より大きく増えたら、「対数の上限は、保たれていない」と書く。
  (ヲ) **打ち切り**：2 つの候補のどちらも「通った」にならない、または、どちらも (ワ) で止まる時は、記録して止める（B が方針を判断）。取り直しは、しない。3 つ目の候補は、作らない。
       見立て（床が C に依らない・`e_層 ∝ δ²`）が外れても、候補の式は変えない：外れは、そのまま書く。
  (ン) 道具の行 T8：候補の切り方が、定義の台本（`482_176` の `partition`）どおり：全ての事象の時刻を端に含む・どの小区間でも、質量の比の最大 ≤ `max(1 + 1.25δ, (1 + δ) ÷ (1 − 0.25δ))`
       （δ = δ(C)。帯の位置 0・3/7、C = 1/4・1/64、密度比 1e3）。
       〔記録（開示）：最初の版（head 44c1425）の T8 は、線を「質量の比 ≤ 1 + δ」と置いて、**外れた**（超えの最大 +0.26）。定義の台本 `partition` は、短い残り（次の小区間の 1/4 未満）を、
        前の小区間に足す：その小区間の幅は、割合 (1 + δ) の幅の 1.25 倍まで（質量の比は、増える側で `1 + 1.25δ`、減る側で `(1 + δ) ÷ (1 − 0.25δ)` まで）。順 176・177 の案 A の数は、全て、この台本の形で
        測った物（文書の「(1 + δ) 倍より多く変わらない」は、この処理の分だけ不正確）。D の線の誤り（定義の台本の性質を、流す前に確かめなかった）。門が止めたので、読む行・測るだけの行は、流していない。
        候補の式・読み方・数の線は、変えていない。〕
道具の行（`--tools`）
  (T1) 等分の時、この台本の `loc_gen` ＝ 既に在る `p_loc_g`（#518 の 94.1 節の式。小区間の質量・流束は、細かい刻みの模型から）：帯の位置 0・2/3、密度比 100、C = 1/4、q = 8・w = 2、全てのステップ
       （差 ÷ 大きさ ≤ 1e-9：見積もり：質量の式と模型の質量の差 1e-15 × 密度比 × 解きの条件）。
  (T2) 帯を全てのセルにした時（w = 16）、`loc_gen` ＝ 全体の形 `pi_gen`（案 A の切り方・帯の位置 3/7・密度比 1e3・C = 1/4・全てのステップ。差 ÷ 大きさ ≤ 1e-8）。
  (T3) この台本の道具（走らせ方・参照）が、記録を再現：帯の位置 0・擾乱 L・全体の形 Pπ + 案 A（δ = 1）の誤差 1.206e-03・2.971e-04・7.532e-05・2.009e-05（差 ÷ 値 ≤ 2e-3）。
  (S1 感度) 帯を空にすると（w < 0：外の圧力だけ ＝ 形 P の圧力）、案 A の切り方の `loc_gen` は、全体の形 `pi_gen` と違う（帯の位置 0・密度比 1e3・C = 1/4・最初のステップ：差 ÷ 大きさ ≥ 1e-4）。
  (S2 感度) 既知の違反：終わりの射影を、質量を入れない射影に替えると、1 ステップのノルムが 1 を超える（≥ 1 + 1e-3）。
見込み：P1（Ploc + 案 A の 1 ステップは、質量のノルムを増やさない）。ほかは測るだけの行 `loca`：(ユ) で読む。
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from scipy.linalg import null_space  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry12  # noqa: E402


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_here, fn))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


M177 = _load("m177_s7", "482_177_cross_check.py")
PCS = M177.pc()
P176 = M177.P176
CS = M177.CS
APOS = M177.APOS
WB = 2
CREF = 1.0 / 8192
CSF = tuple(2.0 ** -j for j in range(2, 9))                                   # 段 8：C = 1/4 … 1/256
CREF8 = 1.0 / 32768
FLOOR8 = 32768 * 2.220446049250313e-16 * 1e3                                 # 参照の、丸めの床の見積もり（ステップの数 × ε × 密度比）
FORMS8 = (("案 A の Ploc（±2）", (False, "A", 1.0, 2)), ("案 A の Pπ（全体）", (True, "A", 1.0, 0)), ("案 A の Ploc（±4）", (False, "A", 1.0, 4)), ("等分 16 の Pπ（全体）", (True, "U", 16, 0)))


def loc_gen(B, k, ths, w, bad=False):
    """形 Ploc の 1 ステップ（小区間の端 ths：等分でなくてよい。帯 ＝ 質量が変わるセルの ±w。w < 0：帯は空）。返す T（u₁ = T u₀）。`p_loc_g` の、幅の重みつきの版。"""
    n, nz, Z, D = B.n, 4 * B.n, B.Z, B.D
    q = len(ths) - 1
    R = np.kron(np.eye(4), np.roll(np.eye(n), 1, axis=0))
    ms = [M177.mass_at(B, k + t) for t in ths]
    Fs = [M177.flux_between(B, ms[j], ms[j + 1], ths[j + 1] - ths[j]) for j in range(q)]
    Fins = [R @ F for F in Fs]
    Fin_tot = sum(Fins)
    rows = PCS.band_rows_g(B, k, w) if w >= 0 else np.zeros(2 * n, bool)
    DB, Do = D[rows], D[~rows]
    ZB = null_space(DB) if DB.shape[0] else np.eye(nz)
    I = np.eye(nz)
    Uu, Uc, Uf = I.copy(), np.zeros((nz, nz)), np.zeros((nz, nz))
    Au, Ac, Af = (np.zeros((nz, nz)) for _ in range(3))
    Bu, Bc, Bf = (np.zeros((nz, nz)) for _ in range(3))
    for j in range(q):
        wj = ths[j + 1] - ths[j]
        W, _W2, X = PCS.coef(ms[j], ms[j + 1], Fins[j], Fs[j])
        K = (ZB.T / X[None, :]) @ ZB
        Yu = np.linalg.solve(K, ZB.T * (W / X)[None, :])
        Yc = np.linalg.solve(K, ZB.T * ((1.0 - W) / X)[None, :])
        Yf = -np.linalg.solve(K, ZB.T) * wj                                 # 外の力の、この小区間の力積（幅 wj）
        Vu, Vc, Vf = ZB @ Yu @ Uu, ZB @ (Yu @ Uc + Yc), ZB @ (Yu @ Uf + Yf)
        Au, Ac, Af = Au + Vu * wj, Ac + Vc * wj, Af + Vf * wj
        Bu, Bc, Bf = Bu + Fs[j][:, None] * Vu, Bc + Fs[j][:, None] * Vc, Bf + Fs[j][:, None] * Vf
        Pj = ZB @ np.linalg.solve((ZB.T * ms[j + 1][None, :]) @ ZB, ZB.T)
        Uu, Uc, Uf = (Pj @ (ms[j][:, None] * Uu - Fs[j][:, None] * Vu),
                      Pj @ (ms[j][:, None] * Uc + np.diag(Fins[j]) - Fs[j][:, None] * Vc),
                      Pj @ (ms[j][:, None] * Uf - Fs[j][:, None] * Vf - I * wj))
    Rc = lambda Mx: (R @ Mx) / Fin_tot[:, None]                              # noqa: E731
    Sc = np.linalg.inv(I - Rc(Bc))
    Cu, Cf = Sc @ Rc(Bu), Sc @ Rc(Bf)
    Mu, Mf = Au + Ac @ Cu, Af + Ac @ Cf
    if Do.shape[0]:
        Pb = -np.linalg.lstsq(Do @ Mf @ Do.T, Do @ Mu, rcond=1e-12)[0]
        Fm = Do.T @ Pb
    else:
        Fm = np.zeros((nz, nz))
    uq = Uu + Uc @ (Cu + Cf @ Fm) + Uf @ Fm
    if bad:
        return Z @ (Z.T @ uq)
    return Z @ np.linalg.solve((Z.T * ms[q][None, :]) @ Z, (Z.T * ms[q][None, :]) @ uq)


def delta_of(kind, C):
    """段 9 の候補の δ(C)。"""
    if kind == "A1":
        return min(1.0, 4.0 * C)
    if kind == "A2":
        return min(1.0, 2.0 * C)
    raise ValueError(kind)


def sp(B, k, kind, par):
    """小区間の端。kind：`482_177` の "1"・"U"・"E"・"A"（δ ＝ par）と、段 9 の候補 "A1"・"A2"（δ は刻みから）。"""
    if kind in ("A1", "A2"):
        return M177.step_points(B, k, "A", delta_of(kind, B.C))
    return M177.step_points(B, k, kind, par)


def gmap(B, k, glob, kind, par, w=WB, bad=False):
    ths = sp(B, k, kind, par)
    T = M177.pi_gen(B, k, ths) if glob else loc_gen(B, k, ths, w, bad)
    s0, s1 = np.sqrt(M177.mass_at(B, k)), np.sqrt(M177.mass_at(B, k + 1))
    return s1[:, None] * T / s0[None, :]


def x0_of(B, ic):
    return M177.x0_col(B, 14) if ic == "L14" else B.x0(ic)


FORMS = (("全体 Pπ + 案 A δ=1", (True, "A", 1.0)), ("Ploc + 案 A δ=1", (False, "A", 1.0)), ("Ploc + 事象だけ", (False, "E", None)), ("Ploc + 等分 16", (False, "U", 16)))


def job(arg):
    ratio, a, ics = arg
    out = {}
    refs = {}
    for cref in (CREF, 2.0 * CREF):
        B = M177.get_a(ratio, cref, a)
        one = np.array([0.0, 1.0])
        gs = {ic: np.sqrt(B.mass(0)) * x0_of(B, ic) for ic in ics}
        n0 = {ic: float(np.linalg.norm(gs[ic])) for ic in ics}
        for k in range(B.nc):
            G = P176.band_mid(B, k, one, 1.0)
            for ic in ics:
                gs[ic] = G @ gs[ic]
        refs[cref] = {ic: gs[ic] / n0[ic] for ic in ics}
        M177._BA.clear()
    for ic in ics:
        out[(ic, "dref")] = float(np.linalg.norm(refs[CREF][ic] - refs[2.0 * CREF][ic]))
    for nm, (glob, kind, par) in FORMS:
        es = {ic: [] for ic in ics}
        cn = []
        for C in CS:
            B = M177.get_a(ratio, C, a)
            gs = {ic: np.sqrt(B.mass(0)) * x0_of(B, ic) for ic in ics}
            n0 = {ic: float(np.linalg.norm(gs[ic])) for ic in ics}
            c = 0
            for k in range(B.nc):
                G = gmap(B, k, glob, kind, par)
                c += len(sp(B, k, kind, par)) - 1
                for ic in ics:
                    gs[ic] = G @ gs[ic]
            cn.append(c / B.nc)
            for ic in ics:
                es[ic].append(float(np.linalg.norm(gs[ic] / n0[ic] - refs[CREF][ic])))
        for ic in ics:
            out[(ic, nm)] = es[ic]
        out[("数", nm)] = cn
    return (ratio, a), out


def _run(B, ics, glob, kind, par, w):
    gs = {ic: np.sqrt(B.mass(0)) * x0_of(B, ic) for ic in ics}
    n0 = {ic: float(np.linalg.norm(gs[ic])) for ic in ics}
    for k in range(B.nc):
        G = gmap(B, k, glob, kind, par, w)
        for ic in ics:
            gs[ic] = G @ gs[ic]
    return {ic: gs[ic] / n0[ic] for ic in ics}


def _ref(ratio, a, ics, cref):
    B = M177.get_a(ratio, cref, a)
    one = np.array([0.0, 1.0])
    gs = {ic: np.sqrt(B.mass(0)) * x0_of(B, ic) for ic in ics}
    n0 = {ic: float(np.linalg.norm(gs[ic])) for ic in ics}
    for k in range(B.nc):
        G = P176.band_mid(B, k, one, 1.0)
        for ic in ics:
            gs[ic] = G @ gs[ic]
    M177._BA.clear()
    return {ic: gs[ic] / n0[ic] for ic in ics}


FORMS9 = (("案 A1 の Ploc（±2）", (False, "A1", None, 2)), ("案 A1 の Pπ（全体）", (True, "A1", None, 0)),
          ("案 A2 の Ploc（±2）", (False, "A2", None, 2)), ("案 A2 の Pπ（全体）", (True, "A2", None, 0)))


def job8b(arg):
    """段 9 の 1 つの帯の位置：参照、候補の形の e(C)（C = 1/4〜1/256）、候補の Ploc（±2）の C = 1/512・1/1024（自己の差・極限の差）。"""
    ratio, a, ics, kinds = arg
    xr, x2 = _ref(ratio, a, ics, CREF8), _ref(ratio, a, ics, 2.0 * CREF8)
    out = {(ic, "dref"): float(np.linalg.norm(xr[ic] - x2[ic])) for ic in ics}
    for nm, (glob, kind, par, w) in FORMS9:
        if kind not in kinds:
            continue
        es = {ic: [] for ic in ics}
        for C in CSF:
            x = _run(M177.get_a(ratio, C, a), ics, glob, kind, par, w)
            for ic in ics:
                es[ic].append(float(np.linalg.norm(x[ic] - xr[ic])))
            M177._BA.clear()
        for ic in ics:
            out[(ic, nm)] = es[ic]
        if not glob:
            xa = _run(M177.get_a(ratio, 1.0 / 512, a), ics, False, kind, par, 2)
            M177._BA.clear()
            xb = _run(M177.get_a(ratio, 1.0 / 1024, a), ics, False, kind, par, 2)
            M177._BA.clear()
            for ic in ics:
                out[(ic, nm, "self")] = xa[ic] - xb[ic]
                out[(ic, nm, "lim")] = xb[ic] - xr[ic]
    return arg, out


def job9b(arg):
    tag, ratio, kinds = arg
    ics = ("L", "S")
    if tag == "half":
        return arg, _run(M177.get_a(ratio, 2.0 ** -10, 0.0), ics, True, "U", 1024, 0)
    out = {}
    for kind in kinds:
        out[(kind, "self")] = _run(M177.get_a(ratio, 2.0 ** -10, 0.0), ics, False, kind, None, 2)
        M177._BA.clear()
        out[(kind, "loc")] = [_run(M177.get_a(ratio, C, 0.0), ics, False, kind, None, 2) for C in CSE]
        out[(kind, "glob")] = [_run(M177.get_a(ratio, C, 0.0), ics, True, kind, None, 0) for C in CSE]
    return arg, out


def pool_map(fn, args, nproc=7):
    import multiprocessing as mp
    with mp.get_context("fork").Pool(min(nproc, len(args)), maxtasksperchild=1) as pool:
        return dict(pool.imap_unordered(fn, args, chunksize=1))


def counts9(kind, ratio):
    """候補の、1 ステップの小区間の数の平均（帯の位置 0・k/7 の最大）。C = 1/4〜1/256 と 2⁻¹⁰。"""
    out = []
    for C in CSF + (2.0 ** -10,):
        worst = 0.0
        for a in (0.0,) + APOS:
            B = M177.get_a(ratio, C, a)
            worst = max(worst, sum(len(sp(B, k, kind, None)) - 1 for k in range(B.nc)) / B.nc)
            M177._BA.clear()
        out.append(worst)
    return out


def stopped9():
    """(ワ)：平均が 16 を超える C（1/4〜1/256）が在る候補（密度比 1e3・1e4 のどちらかで）。"""
    bad = set()
    for kind in ("A1", "A2"):
        for ratio in (1e3, 1e4):
            if max(counts9(kind, ratio)[:len(CSF)]) > 16.0:
                bad.add(kind)
    return bad


def job8(arg):
    """段 8 の 1 つの帯の位置：参照（C = 1/32768・1/16384）、4 つの形の e(C)（C = 1/4〜1/256）、案 A の Ploc（±2）の C = 1/512・1/1024。"""
    ratio, a, ics = arg[:3]
    only_ref = len(arg) > 3
    cref = arg[3] if only_ref else CREF8
    xr, x2 = _ref(ratio, a, ics, cref), _ref(ratio, a, ics, 2.0 * cref)
    out = {(ic, "dref"): float(np.linalg.norm(xr[ic] - x2[ic])) for ic in ics}
    if only_ref:
        return arg, out
    for nm, (glob, kind, par, w) in FORMS8:
        es = {ic: [] for ic in ics}
        for C in CSF:
            x = _run(M177.get_a(ratio, C, a), ics, glob, kind, par, w)
            for ic in ics:
                es[ic].append(float(np.linalg.norm(x[ic] - xr[ic])))
            M177._BA.clear()
        for ic in ics:
            out[(ic, nm)] = es[ic]
    xa = _run(M177.get_a(ratio, 1.0 / 512, a), ics, False, "A", 1.0, 2)
    M177._BA.clear()
    xb = _run(M177.get_a(ratio, 1.0 / 1024, a), ics, False, "A", 1.0, 2)
    for ic in ics:
        out[(ic, "self")] = xa[ic] - xb[ic]                                  # 位置ごとのベクトル（2 乗平均は、後で）
        out[(ic, "lim")] = xb[ic] - xr[ic]
    return arg, out


def many8(args):
    import multiprocessing as mp
    with mp.get_context("fork").Pool(min(7, len(args)), maxtasksperchild=1) as pool:
        return dict(pool.imap_unordered(job8, args, chunksize=1))


def word0(r1, r2, small=False):
    """E の語（帯の位置 0 の升目：`prototypes/mac_v3/band_c1.py` の `word` の、a = 0 の枝）。"""
    if small or not (math.isfinite(r1) and math.isfinite(r2)):
        return "読めない（退化）"
    op = max(r1, r2) / min(r1, r2)
    if op > 2.0:
        return "読めない（位相で散る：開き %.2f）" % op
    return ("当たり" if min(r1, r2) >= 3.3 else "外れ") + "（最小 %.2f・開き %.2f）" % (min(r1, r2), op)


CSE = (0.25, 0.125, 0.0625, 0.03125)
EFORMS = (("案 A の Ploc（±2）", (False, "A", 1.0, 2)), ("案 A の Pπ（全体）", (True, "A", 1.0, 0)), ("等分 8 の Ploc（±2）", (False, "U", 8, 2)))


def job9(arg):
    kind, ratio = arg
    ics = ("L", "S")
    if kind == "half":                                                     # R_半：形 Pπ（等分 1024 個・全体）の C = 2⁻¹⁰
        return arg, _run(M177.get_a(ratio, 2.0 ** -10, 0.0), ics, True, "U", 1024, 0)
    out = {"self": _run(M177.get_a(ratio, 2.0 ** -10, 0.0), ics, False, "A", 1.0, 2)}     # R_自
    M177._BA.clear()
    for nm, (glob, kd, par, w) in EFORMS:
        out[nm] = [_run(M177.get_a(ratio, C, 0.0), ics, glob, kd, par, w) for C in CSE]
    return arg, out


def many9(args):
    import multiprocessing as mp
    with mp.get_context("fork").Pool(min(4, len(args)), maxtasksperchild=1) as pool:
        return dict(pool.imap_unordered(job9, args, chunksize=1))


def seq_ratios(ratio, a, ic, glob, kind, par, w):
    """逐次の差の比（C = 1/4・1/8・1/16・1/32）：d0/d1・d1/d2。"""
    xs = []
    for C in CSE:
        B = M177.get_a(ratio, C, a)
        x = _run(B, (ic,), glob, kind, par, w)[ic]
        xs.append(B.Sb @ x)
    d = [float(np.linalg.norm(xs[j] - xs[j + 1])) for j in range(3)]
    return d[0] / d[1], d[1] / d[2]


def many(args):
    import multiprocessing as mp
    with mp.get_context("fork").Pool(min(7, len(args)), maxtasksperchild=1) as pool:
        return dict(pool.imap_unordered(job, args, chunksize=1))


def rms(v):
    return float(np.sqrt(np.mean(np.square(v))))


def order(e):
    return math.log(e[0] / e[2]) / (2.0 * math.log(2.0)) if min(e[0], e[2]) > 0 else float("nan")


TOOLS = {
    "T1": {"長さ": "N = 32、密度比 100、帯の位置 0・2/3、C = 1/4、q = 8・w = 2、全てのステップ"},
    "T2": {"長さ": "N = 32、密度比 1e3、帯の位置 3/7、C = 1/4、全てのステップ"},
    "T3": {"長さ": "N = 32、密度比 1e3、帯の位置 0、C = 1/4〜1/32、1 セル（参照 C = 1/8192）"},
    "T4": {"長さ": "N = 32、密度比 1e3、帯の位置 0・3/7、擾乱 L、C = 1/8192・1/16384・1/32768（中点則・小区間なし）。線は、丸めの床の見積もりつき（最初の版は外れ：台本の頭）"},
    "T5": {"長さ": "N = 32、帯の位置 0・3/7、C = 1/4、全てのステップ"},
    "T2e": {"長さ": "N = 32、密度比 1e3・1e4、帯の位置 0、C = 1/4、全てのステップ"},
    "T6": {"長さ": "N = 32、密度比 1e3・1e4、帯の位置 0、C = 1/4、等分 8、全てのステップ"},
    "T7": {"長さ": "N = 32、密度比 100、帯の位置 0・2/3、擾乱 L・S、C = 1/4〜1/32"},
    "T8": {"長さ": "N = 32、密度比 1e3、帯の位置 0・3/7、C = 1/4・1/64、全てのステップ、候補 A1・A2"},
    "S1 感度": {"長さ": "N = 32、密度比 1e3、帯の位置 0、C = 1/4、最初のステップ"},
    "S2 感度": {"長さ": "N = 32、密度比 100、帯の位置 0、C = 1/4、全てのステップ"},
}

TY = "帯の並進の模型（拘束つき・提供側。形 Ploc〔帯の幅 ±2〕の小区間を、案 A の切り方〔事象を端に・質量の割合 δ〕にした形）"

PRED = {
    "P1（補題 129-1 の延ばし：小区間の幅を等分でなくしても、収支の式は同じ、と見ている。証明は書いていない）形 Ploc + 案 A の 1 ステップは、質量のノルムを増やさない": {
        "線": "密度比 1e2・1e3・1e6、帯の位置 0・3/7、C = 1/4・1/16、δ = 1・1/2、w = 2：全てのステップで、`g = √m u` の上の写像の 2-ノルム − 1 ≤ 1e-8",
        "見積もり": "補題 129-1（等分の形 Ploc のノルム）の収支は、小区間ごとの式の和：幅 w_j を掛けても同じ形（順 176 の補題 176-1 と同じ延ばし）。丸めは、密度比 1e6 × 2e-16 ＝ 2e-10 の程度",
        "感度": "S2 感度",
        "時刻": "該当しない（1 ステップの量）",
        "退化": "無い",
        "床": "該当しない：不等式の確かめ",
        "型": [TY],
        "固定": {"格子": "N = 32", "帯": "幅 N/4・U = (1, 0)・平ら", "運ぶ値": "提供側", "粘性": "0", "帯の幅": "±2"},
        "軸": {"密度比": [1e2, 1e6], "帯の位置": [0, 1]},
        "最小": {TY: "該当しない：見積もりではなく、補題の延ばし（証明は書いていない）"},
        "参照": "無い：ノルムそのもの",
        "切り方": "無い：全ての制御体積",
    },
}


def tools():
    ok = {}
    w = 0.0
    for a in (0.0, 2.0 / 3.0):
        B = M177.get_a(100.0, 0.25, a)
        Bq = M177.get_a(100.0, 0.25 / 8, a)
        for k in range(B.nc):
            T0 = PCS.p_loc_g(B, Bq, k, 8, WB)
            w = max(w, float(np.abs(loc_gen(B, k, np.linspace(0.0, 1.0, 9), WB) - T0).max() / np.abs(T0).max()))
    ok["T1"] = w <= 1e-9
    print("(T1) 等分 8・w = 2：`loc_gen` − `p_loc_g`（÷ 大きさ）の最大 %.1e  %s" % (w, "当たり" if ok["T1"] else "外れ"))
    B = M177.get_a(1e3, 0.25, 3.0 / 7.0)
    w = 0.0
    for k in range(B.nc):
        ths = M177.step_points(B, k, "A", 1.0)
        Tg = M177.pi_gen(B, k, ths)
        w = max(w, float(np.abs(loc_gen(B, k, ths, 16) - Tg).max() / np.abs(Tg).max()))
    ok["T2"] = w <= 1e-8
    print("(T2) 帯 ＝ 全てのセル・案 A の切り方：`loc_gen` − `pi_gen`（÷ 大きさ）の最大 %.1e  %s" % (w, "当たり" if ok["T2"] else "外れ"))
    r = many([(1e3, 0.0, ("L",))])[(1e3, 0.0)]
    e = r[("L", "全体 Pπ + 案 A δ=1")]
    rec = (1.206e-03, 2.971e-04, 7.532e-05, 2.009e-05)
    w = max(abs(x - y) / y for x, y in zip(e, rec))
    ok["T3"] = w <= 2e-3
    print("(T3) 帯の位置 0・L・全体 Pπ + 案 A の誤差 %s（記録との差 ÷ 値 の最大 %.1e）  %s" % ("・".join("%.3e" % x for x in e), w, "当たり" if ok["T3"] else "外れ"))
    r4 = many8([(1e3, 0.0, ("L",), CREF8), (1e3, 0.0, ("L",), 2.0 * CREF8), (1e3, 3.0 / 7.0, ("L",), CREF8), (1e3, 3.0 / 7.0, ("L",), 2.0 * CREF8)])
    outs, conv = [], True
    for a in (0.0, 3.0 / 7.0):
        d2, d1 = r4[(1e3, a, ("L",), CREF8)][("L", "dref")], r4[(1e3, a, ("L",), 2.0 * CREF8)][("L", "dref")]
        conv = conv and (d2 <= 0.6 * d1 or d1 <= 3.0 * FLOOR8)
        outs.append("帯の位置 %.4f %.2e → %.2e%s" % (a, d1, d2, "（丸めの床の内）" if d1 <= 3.0 * FLOOR8 else ""))
    ok["T4"] = bool(conv)
    print("(T4) 参照の列の差（1/8192 と 1/16384 → 1/16384 と 1/32768 ＝ d_ref。丸めの床 %.1e）：%s  %s" % (FLOOR8, "｜".join(outs), "当たり" if conv else "外れ"))
    okb = True
    for a in (0.0, 3.0 / 7.0):
        B = M177.get_a(1e3, 0.25, a)
        for k in range(B.nc):
            n2, n4 = int(PCS.band_rows_g(B, k, 2).sum()), int(PCS.band_rows_g(B, k, 4).sum())
            okb = okb and n2 < n4 < 2 * B.n
    ok["T5"] = bool(okb)
    print("(T5) 帯 ±4 の行の数は、±2 より多く、全てのセルより少ない  %s" % ("当たり" if okb else "外れ"))
    w2, w6, okl = 0.0, 0.0, True
    for ratio in (1e3, 1e4):
        line = max(1e-9, 100.0 * ratio * 4 * 32 * 2.220446049250313e-16)
        B = M177.get_a(ratio, 0.25, 0.0)
        for k in range(B.nc):
            ths = M177.step_points(B, k, "A", 1.0)
            Tg = M177.pi_gen(B, k, ths)
            v2 = float(np.abs(loc_gen(B, k, ths, 16) - Tg).max() / np.abs(Tg).max())
            Tp = PCS.P127.Step(B, k).parts("P")["T"]
            v6 = float(np.abs(loc_gen(B, k, np.linspace(0.0, 1.0, 9), -1) - Tp).max() / np.abs(Tp).max())
            w2, w6 = max(w2, v2 / line), max(w6, v6 / line)
    ok["T2e"], ok["T6"] = w2 <= 1.0, w6 <= 1.0
    print("(T2e) E の (a)：帯 ＝ 全てのセルの Ploc − 形 Pπ（案 A の切り方。密度比 1e3・1e4）：差 ÷ 線 の最大 %.1e  %s" % (w2, "当たり" if ok["T2e"] else "外れ"))
    print("(T6) E の (b)：帯 ＝ 空の Ploc（等分 8）− 形 P（密度比 1e3・1e4）：差 ÷ 線 の最大 %.1e  %s" % (w6, "当たり" if ok["T6"] else "外れ"))
    rec7 = {("L", 0.0): (3.66, 3.56), ("S", 0.0): (3.97, 3.99), ("L", 2.0 / 3.0): (3.94, 3.46), ("S", 2.0 / 3.0): (3.94, 3.98)}
    w7, outs7 = 0.0, []
    for (ic, a), v in rec7.items():
        r1, r2 = seq_ratios(100.0, a, ic, False, "U", 8, 2)
        w7 = max(w7, abs(r1 - v[0]), abs(r2 - v[1]))
        outs7.append("%s・%.2f %.2f・%.2f" % (ic, a, r1, r2))
    ok["T7"] = w7 <= 0.05
    print("(T7) E の (c)：等分の Ploc(8, 2) の逐次の差の比（密度比 100）：%s（記録との差の最大 %.3f）  %s" % ("｜".join(outs7), w7, "当たり" if ok["T7"] else "外れ"))
    ok8, w8 = True, -1.0
    for kind in ("A1", "A2"):
        for a in (0.0, 3.0 / 7.0):
            for C in (0.25, 1.0 / 64):
                B = M177.get_a(1e3, C, a)
                dl = delta_of(kind, C)
                for k in range(B.nc):
                    ths = sp(B, k, kind, None)
                    ok8 = ok8 and all(float(np.min(np.abs(ths - t))) <= 1e-9 for t in M177.events(B, k)) and bool(np.all(np.diff(ths) > 0))
                    ms = [M177.mass_at(B, k + t) for t in ths]
                    bound = max(1.0 + 1.25 * dl, (1.0 + dl) / (1.0 - 0.25 * dl))
                    w8 = max(w8, max(float(np.max(np.maximum(y / x, x / y))) - bound for x, y in zip(ms[:-1], ms[1:])))
    ok["T8"] = bool(ok8) and w8 <= 1e-9
    print("(T8) 候補 A1・A2 の切り方：事象の時刻を全て端に含む %s、質量の比 − 上限（定義の台本の、短い残りを足す分を含む）の最大 %+.1e  %s" % ("はい" if ok8 else "いいえ", w8, "当たり" if ok["T8"] else "外れ"))
    B = M177.get_a(1e3, 0.25, 0.0)
    ths = M177.step_points(B, 0, "A", 1.0)
    Tg = M177.pi_gen(B, 0, ths)
    v = float(np.abs(loc_gen(B, 0, ths, -1) - Tg).max() / np.abs(Tg).max())
    ok["S1 感度"] = v >= 1e-4
    print("(S1 感度) 帯が空・案 A の切り方：`loc_gen` − `pi_gen`（÷ 大きさ）%.1e  %s" % (v, "当たり" if ok["S1 感度"] else "外れ"))
    B = M177.get_a(100.0, 0.25, 0.0)
    v = max(float(np.linalg.norm(gmap(B, k, False, "A", 1.0, WB, bad=True), 2)) for k in range(B.nc)) - 1.0
    ok["S2 感度"] = v >= 1e-3
    print("(S2 感度) 質量を入れない射影：1 ステップのノルム − 1 の最大 %+.3e  %s" % (v, "当たり" if ok["S2 感度"] else "外れ"))
    return ok


def main():
    worst = -1.0
    for ratio in (1e2, 1e3, 1e6):
        for a in (0.0, 3.0 / 7.0):
            for C in (0.25, 0.0625):
                B = M177.get_a(ratio, C, a)
                for dl in (1.0, 0.5):
                    v = max(float(np.linalg.norm(gmap(B, k, False, "A", dl), 2)) for k in range(B.nc)) - 1.0
                    worst = max(worst, v)
                    print("    密度比 %-6g 帯の位置 %.4f  C = %-7g δ = %-4g：ノルム − 1 の最大 %+.2e" % (ratio, a, C, dl, v), flush=True)
    hit = worst <= 1e-8
    print("P1：形 Ploc + 案 A の 1 ステップのノルム − 1 の最大 %+.2e（線 1e-8）  %s" % (worst, "当たり" if hit else "外れ"))
    return {list(PRED)[0]: bool(hit)}


def _row(label, dr, per, cn, base):
    e = [rms([pp[c] for pp in per]) for c in range(len(CS))]
    od = "読めない（参照）" if min(e[0], e[2]) < 3.0 * dr else "%.2f" % order(e)
    rt = "" if base is None else "｜全体 Pπ + 案 A に対する誤差の比（1/4・1/16）%.2f・%.2f" % (e[0] / base[0], e[2] / base[2])
    print("    %-18s｜誤差 %s｜次数（1/4→1/16）%s｜小区間の数 %s%s" % (
        label, "・".join("%.3e%s" % (x, "*" if x < 3.0 * dr else "") for x in e), od, "・".join("%.2f" % c for c in cn), rt), flush=True)
    return e


def measure_loca():
    """測るだけ（177.9 節。読み方 (ユ)）：密度比 1e3・帯の幅 ±2。(a) 帯の位置 0：擾乱 L・S。(b) 帯の位置 k/7 の 6 つの 2 乗平均：擾乱 L・S・L14。共通の参照（中点則・小区間なし・C = 1/8192）に対する誤差と次数。"""
    res = many([(1e3, 0.0, ("L", "S"))] + [(1e3, a, ("L", "S", "L14")) for a in APOS])
    for label, poss, ics in (("(a) 帯の位置 0", (0.0,), ("L", "S")), ("(b) 帯の位置 k/7 の 6 つの 2 乗平均", APOS, ("L", "S", "L14"))):
        for ic in ics:
            dr = rms([res[(1e3, a)][(ic, "dref")] for a in poss])
            print("%s・擾乱 %s（d_ref = %.2e：誤差が %.2e より小さい値には *）" % (label, ic, dr, 3.0 * dr))
            base = None
            for nm, _f in FORMS:
                cn = [float(np.mean([res[(1e3, a)][("数", nm)][c] for a in poss])) for c in range(len(CS))]
                e = _row(nm, dr, [res[(1e3, a)][(ic, nm)] for a in poss], cn, base)
                if base is None:
                    base = e


def measure_locf():
    """測るだけ（177.10 節。読み方 (ラ)(リ)(ル)(レ)）：案 A の切り方の Ploc（±2）の、半離散の系の解（参照：中点則・大域の拘束・C = 1/32768）に対する誤差 e(C)（C = 1/4〜1/256）、
    粗い側・細かい側の次数、Ploc 自身の極限（C = 1/1024）と参照の差 Δ、自己の差 s。原因を分ける並び：案 A の Pπ（全体）・案 A の Ploc（±4）・等分 16 の Pπ。密度比 1e3。5 升目。"""
    res = many8([(1e3, 0.0, ("L", "S"))] + [(1e3, a, ("L", "S", "L14")) for a in APOS])
    for label, poss, ics in (("(a) 帯の位置 0", (0.0,), ("L", "S")), ("(b) 帯の位置 k/7 の 6 つの 2 乗平均", APOS, ("L", "S", "L14"))):
        for ic in ics:
            key = lambda a: (1e3, a, ("L", "S") if a == 0.0 else ("L", "S", "L14"))    # noqa: E731
            dr = max(rms([res[key(a)][(ic, "dref")] for a in poss]), FLOOR8)
            sd = rms([float(np.linalg.norm(res[key(a)][(ic, "self")])) for a in poss])
            dl = rms([float(np.linalg.norm(res[key(a)][(ic, "lim")])) for a in poss])
            if dl <= 3.0 * dr:
                wl = "区別できない（参照の内）"
            elif dl >= 5.0 * sd:
                wl = "2 つの極限は違う（差は Δ）"
            else:
                wl = "Ploc の列が、まだ収束していない：決まらない"
            print("%s・擾乱 %s（d_ref = %.2e：誤差が %.2e より小さい値には *）｜Ploc 自身の極限：Δ = %.3e、自己の差 s = %.3e：%s" % (label, ic, dr, 3.0 * dr, dl, sd, wl))
            for nm, _f in FORMS8:
                e = [rms([res[key(a)][(ic, nm)][c] for a in poss]) for c in range(len(CSF))]
                if min(e[0], e[2], e[6]) < 3.0 * dr:
                    wd = "読めない（参照）"
                else:
                    p1, p2 = math.log(e[0] / e[2]) / (2.0 * math.log(2.0)), math.log(e[2] / e[6]) / (4.0 * math.log(2.0))
                    wd = "p₁ %.2f・p₂ %.2f：%s" % (p1, p2, "時間 2 次（C = 1/4〜1/256）" if (p1 >= 1.7 and p2 >= 1.7) else ("粗い側だけ（細かい側で落ちる）" if p1 >= 1.7 else "保たない"))
                pw = "・".join("%.2f" % (math.log(e[j] / e[j + 1]) / math.log(2.0)) for j in range(len(CSF) - 1))
                print("    %-18s｜誤差 %s｜%s｜刻みごとの次数 %s" % (nm, "・".join("%.3e%s" % (x, "*" if x < 3.0 * dr else "") for x in e), wd, pw), flush=True)


def measure_eline():
    """測るだけ（177.10 節。E の線：#482 7672995256 の 1 の (ア)）：帯の位置 0・密度比 1e3・1e4・擾乱 L（並べるだけ：S）。`R_半` ＝ 形 Pπ（等分 1024 個）の C = 2⁻¹⁰、`R_自` ＝ 案 A の Ploc の C = 2⁻¹⁰。
    (ア-1) 自己の収束 (ア-2) 半離散の系への収束 (ア-3) 局所化の差。並べる形：案 A の Pπ・等分 8 の Ploc。"""
    res = many9([("half", 1e3), ("half", 1e4), ("forms", 1e3), ("forms", 1e4)])
    allok = True
    for ratio in (1e3, 1e4):
        xh, fr = res[("half", ratio)], res[("forms", ratio)]
        for ic in ("L", "S"):
            dloc = float(np.linalg.norm(fr["self"][ic] - xh[ic]))
            print("密度比 %g・帯の位置 0・擾乱 %s%s｜δ_loc = ‖x_自(2⁻¹⁰) − x_半(2⁻¹⁰)‖ = %.3e" % (ratio, ic, "" if ic == "L" else "（並べるだけ）", dloc))
            for nm, _f in EFORMS:
                xs = fr[nm]
                eh = [float(np.linalg.norm(x[ic] - xh[ic])) for x in xs]
                es = [float(np.linalg.norm(x[ic] - fr["self"][ic])) for x in xs]
                d = [float(np.linalg.norm(xs[j][ic] - xs[j + 1][ic])) for j in range(3)]
                w1i = word0(d[0] / d[1], d[1] / d[2], min(d) < 1e-11)
                w2 = word0(eh[0] / eh[1], eh[1] / eh[2], min(eh[:3]) < 1e-11)
                line = "    %-16s｜(ア-2) R_半 への誤差 %s：比 %.2f・%.2f（・%.2f）：%s｜逐次の差の比 %.2f・%.2f：%s" % (
                    nm, "・".join("%.3e" % x for x in eh), eh[0] / eh[1], eh[1] / eh[2], eh[2] / eh[3], w2, d[0] / d[1], d[1] / d[2], w1i)
                if nm == EFORMS[0][0]:
                    w1ii = word0(es[0] / es[1], es[1] / es[2], min(es[:3]) < 1e-11)
                    lim = 0.1 * min(eh[:3])
                    a3 = dloc <= lim
                    line += "｜(ア-1)(ii) R_自 への誤差 %s：比 %.2f・%.2f（・%.2f）：%s｜(ア-3) δ_loc ÷ (0.1 × 誤差の最小 %.3e) = %.2f：%s（δ_loc ÷ E_半(1/32) = %.3f）" % (
                        "・".join("%.3e" % x for x in es), es[0] / es[1], es[1] / es[2], es[2] / es[3], w1ii, lim, dloc / lim, "通る" if a3 else "外れ", dloc / eh[3])
                    if ic == "L":
                        allok = allok and w1i.startswith("当たり") and w1ii.startswith("当たり") and w2.startswith("当たり") and a3
                print(line, flush=True)
    print("E の (ア) の成立（密度比 1e3・1e4・擾乱 L：(ア-1)(i)(ii)・(ア-2) が当たり、(ア-3) が通る）：%s" % ("成立" if allok else "成立しない"))


def measure_cnt9():
    """測るだけ（段 9。読み方 (ワ)）：候補 A1・A2 の、1 ステップの小区間の数の平均（帯の位置 0・k/7 の最大）。C = 1/4〜1/256 と 2⁻¹⁰。密度比 1e3・1e4。解きは無い。δ = 1 の案 A も並べる。"""
    tab = {}
    for kind, nm in (("A1", "案 A1：δ = min(1, 4C)"), ("A2", "案 A2：δ = min(1, 2C)")):
        for ratio in (1e3, 1e4):
            tab[(kind, ratio)] = counts9(kind, ratio)
            c = tab[(kind, ratio)]
            print("%s・密度比 %g：小区間の数の平均 %s（C = 1/4〜1/256）・%.2f（C = 2⁻¹⁰）｜最大 %.2f：%s" % (
                nm, ratio, "・".join("%.2f" % x for x in c[:len(CSF)]), c[-1], max(c[:len(CSF)]), "止める（数）" if max(c[:len(CSF)]) > 16.0 else "16 以下"), flush=True)
        grow = max(tab[(kind, 1e4)][j] / tab[(kind, 1e3)][j] for j in range(len(CSF)))
        lim = 1.5 * max(math.log(1e4 * C / 2.0) / math.log(1e3 * C / 2.0) for C in CSF if 1e3 * C / 2.0 > 1.5)
        print("    密度比 1e3 → 1e4 の、数の増え方の最大 %.2f 倍（線：対数の比の 1.5 倍 ＝ %.2f）：%s" % (grow, lim, "対数の上限の内" if grow <= lim else "対数の上限は、保たれていない"))
    for ratio in (1e3, 1e4):
        out = []
        for C in CSF:
            w = 0.0
            for a in (0.0,) + APOS:
                B = M177.get_a(ratio, C, a)
                w = max(w, sum(len(sp(B, k, "A", 1.0)) - 1 for k in range(B.nc)) / B.nc)
                M177._BA.clear()
            out.append(w)
        print("（並べるだけ）δ = 1 を固定した案 A・密度比 %g：%s" % (ratio, "・".join("%.2f" % x for x in out)))


def _word_d(e, dr):
    if min(e[0], e[2], e[6]) < 3.0 * dr:
        return "読めない（参照）", None
    p1, p2 = math.log(e[0] / e[2]) / (2.0 * math.log(2.0)), math.log(e[2] / e[6]) / (4.0 * math.log(2.0))
    wd = "時間 2 次（C = 1/4〜1/256）" if (p1 >= 1.7 and p2 >= 1.7) else ("粗い側だけ（細かい側で落ちる）" if p1 >= 1.7 else "保たない")
    return "p₁ %.2f・p₂ %.2f：%s" % (p1, p2, wd), wd


def measure_locf9():
    """測るだけ（段 9。D の読み (ラ)(リ)(ル)）：候補 A1・A2（(ワ) で止まっていない物）の Ploc（±2）と Pπ（全体）の、別の族の参照（C = 1/32768）に対する誤差 e(C)（C = 1/4〜1/256）。5 升目。"""
    kinds = tuple(k for k in ("A1", "A2") if k not in stopped9())
    print("(ワ) で止めた候補：%s。測る候補：%s" % ("・".join(sorted(set(("A1", "A2")) - set(kinds))) or "無い", "・".join(kinds) or "無い"))
    if not kinds:
        return
    res = pool_map(job8b, [(1e3, 0.0, ("L", "S"), kinds)] + [(1e3, a, ("L", "S", "L14"), kinds) for a in APOS])
    verdict = {k: [] for k in kinds}
    for label, poss, ics in (("(a) 帯の位置 0", (0.0,), ("L", "S")), ("(b) 帯の位置 k/7 の 6 つの 2 乗平均", APOS, ("L", "S", "L14"))):
        for ic in ics:
            key = lambda a: (1e3, a, ("L", "S") if a == 0.0 else ("L", "S", "L14"), kinds)    # noqa: E731
            dr = max(rms([res[key(a)][(ic, "dref")] for a in poss]), FLOOR8)
            print("%s・擾乱 %s（d_ref = %.2e：誤差が %.2e より小さい値には *）" % (label, ic, dr, 3.0 * dr))
            for nm, (glob, kind, _p, _w) in FORMS9:
                if kind not in kinds:
                    continue
                e = [rms([res[key(a)][(ic, nm)][c] for a in poss]) for c in range(len(CSF))]
                txt, wd = _word_d(e, dr)
                pw = "・".join("%.2f" % (math.log(e[j] / e[j + 1]) / math.log(2.0)) for j in range(len(CSF) - 1))
                extra = ""
                if not glob:
                    verdict[kind].append(wd)
                    sd = rms([float(np.linalg.norm(res[key(a)][(ic, nm, "self")])) for a in poss])
                    dl = rms([float(np.linalg.norm(res[key(a)][(ic, nm, "lim")])) for a in poss])
                    wl = "区別できない（参照の内）" if dl <= 3.0 * dr else ("2 つの極限は違う（差は Δ）" if dl >= 5.0 * sd else "決まらない（Ploc の列が、まだ収束していない）")
                    extra = "｜Δ = %.3e・s = %.3e：%s" % (dl, sd, wl)
                print("    %-18s｜誤差 %s｜%s｜刻みごとの次数 %s%s" % (nm, "・".join("%.3e%s" % (x, "*" if x < 3.0 * dr else "") for x in e), txt, pw, extra), flush=True)
    for kind in kinds:
        v = verdict[kind]
        print("D の (ル)・候補 %s の Ploc（±2）：%s" % (kind, "通った（5 升目とも、時間 2 次）" if all(x == "時間 2 次（C = 1/4〜1/256）" for x in v) else "通らない（%s）" % "・".join(str(x) for x in v)))


def measure_eline9():
    """測るだけ（段 9。E の線）：候補 A1・A2（(ワ) で止まっていない物）の Ploc（±2）に、E の (ア-1)(ア-2)(ア-3)。帯の位置 0・密度比 1e3・1e4・擾乱 L（並べるだけ：S）。"""
    kinds = tuple(k for k in ("A1", "A2") if k not in stopped9())
    print("(ワ) で止めた候補：%s。測る候補：%s" % ("・".join(sorted(set(("A1", "A2")) - set(kinds))) or "無い", "・".join(kinds) or "無い"))
    if not kinds:
        return
    res = pool_map(job9b, [("half", 1e3, kinds), ("half", 1e4, kinds), ("forms", 1e3, kinds), ("forms", 1e4, kinds)], 4)
    for kind in kinds:
        allok = True
        for ratio in (1e3, 1e4):
            xh, fr = res[("half", ratio, kinds)], res[("forms", ratio, kinds)]
            for ic in ("L", "S"):
                xs_, xl, xg = fr[(kind, "self")], fr[(kind, "loc")], fr[(kind, "glob")]
                dloc = float(np.linalg.norm(xs_[ic] - xh[ic]))
                eh = [float(np.linalg.norm(x[ic] - xh[ic])) for x in xl]
                es = [float(np.linalg.norm(x[ic] - xs_[ic])) for x in xl]
                d = [float(np.linalg.norm(xl[j][ic] - xl[j + 1][ic])) for j in range(3)]
                eg = [float(np.linalg.norm(x[ic] - xh[ic])) for x in xg]
                w1i, w1ii = word0(d[0] / d[1], d[1] / d[2], min(d) < 1e-11), word0(es[0] / es[1], es[1] / es[2], min(es[:3]) < 1e-11)
                w2 = word0(eh[0] / eh[1], eh[1] / eh[2], min(eh[:3]) < 1e-11)
                lim = 0.1 * min(eh[:3])
                a3 = dloc <= lim
                print("候補 %s・密度比 %g・擾乱 %s%s｜Ploc（±2）：(ア-2) R_半 への誤差 %s：比 %.2f・%.2f（・%.2f）：%s｜(ア-1)(i) 逐次の差の比 %.2f・%.2f：%s｜(ア-1)(ii) R_自 への誤差の比 %.2f・%.2f（・%.2f）：%s｜(ア-3) δ_loc %.3e ÷ 線 %.3e = %.2f：%s｜（並べる）Pπ（全体）の誤差 %s" % (
                    kind, ratio, ic, "" if ic == "L" else "（並べるだけ）", "・".join("%.3e" % x for x in eh), eh[0] / eh[1], eh[1] / eh[2], eh[2] / eh[3], w2,
                    d[0] / d[1], d[1] / d[2], w1i, es[0] / es[1], es[1] / es[2], es[2] / es[3], w1ii, dloc, lim, dloc / lim, "通る" if a3 else "外れ",
                    "・".join("%.3e" % x for x in eg)), flush=True)
                if ic == "L":
                    allok = allok and w1i.startswith("当たり") and w1ii.startswith("当たり") and w2.startswith("当たり") and a3
        print("E の (ア)・候補 %s の Ploc（±2）：%s" % (kind, "成立" if allok else "成立しない"))


if __name__ == "__main__":
    entry12(tools, main, {"loca": measure_loca, "locf": measure_locf, "eline": measure_eline, "cnt9": measure_cnt9, "locf9": measure_locf9, "eline9": measure_eline9},
            PRED, TOOLS, __file__)
