"""#482 順 177（B の突き合わせ 7670365286。ユーザーの指示その 119。行：G2・G7）：(1) C の中間の案（#482 7670081274：中点則の小区間を、折れの両側へ 2 倍ずつ寄せる）の、D の模型での確かめと、
順 176 の「歪対称の側は届かない」の読み直し。(2) 事象がステップの途中に在る配置（帯の位置 a ≠ 0）での、案 A の測り。`design/482_177_cross_check.md`。門つき（`_template.entry12`）。
**方式（同一性）**：流すのは、既に在る帯の並進の模型（N = 32・粘性 0・平らで格子にそろう向きの帯。`482_125`〜`482_128`・`482_c_band_book_spec`・`482_176` の部品を呼ぶ。格子・質量・発散は、試作の MAC・VOF を読んだ物）。
  **CCD ではない・CCD から導いた作用素でもない。試作のソルバーの結果ではない。** 採用の提案ではない。凍結した形には入っていない。散逸は足していない。
(1) の形：中点則（定理 172-1 の形：`482_176` の `band_mid`。拘束つき・終わりに射影）。切り方：無し／等分 q／**C の切り方「両端 q」**（ステップ [0, 1] を、0・2^{−(q−1)}・…・1/4・1/2 と、終わりから対称に：小区間は 2q − 2 個。
  q = 1 は無し）／D の切り方（質量の割合 δ：`482_176` の `partition`）。運ぶ値：両側の平均（θ = 0）と、提供側（θ = 1）。
  **物差し（順 176 と違う所）**：誤差 ＝ 帯が 1 セル進んだ時刻の解と、**共通の参照**（同じ運ぶ値の中点則を、小区間なしで、C = 1/8192 で流した物：時間について連続の極限に当たる）との差
  （質量のノルム ÷ 始めのノルム）。刻みごとの参照・逐次の差の比は、使わない。
  **参照の限り**：`d_ref` ＝ 参照（C = 1/8192）と、1 段粗い参照（小区間なし・C = 1/4096）の差。誤差が `3 × d_ref` より小さい値は「参照の内」と印を付け、次数の読みに使う 2 つの誤差（C = 1/4・1/16）の
  どちらかが参照の内なら、その行の次数は「読めない（参照）」。(サ)(シ) は、読めない行については、どちらとも書かない。
〔記録：最初の版（commit ac8ddc0）の道具の行 K5 は、参照を「両端 12・C = 1/64」、線を「両端 14・C = 1/32 との差 ≤ 1e-6（擾乱 S・両側の平均）」と置いて、**外れた**（3.23e-06。ほかの 3 つは 3.26e-05・8.22e-07・7.84e-06）。
  線の 1e-6 は、根拠なしに置いた数だった（D の誤り）。読む行・測るだけの行は、流していない。直し：参照を 1 段細かくし（C = 1/128）、K5 を「参照の列が収束している事」（下）に替え、参照の内の誤差を読まない決まりを足した。
  外れた数を見た後の直しである（開示）。
  2 つ目の版（commit 901c5c0）の K5 は、参照を「両端 12・C = 1/128」、線を「両端 12 の列の差が、C を半分にして半分以下」と置いて、**また外れた**：両側の平均で、差が減らない
  （擾乱 S：3.23e-06 → 3.54e-06、擾乱 L：3.26e-05 → 3.61e-05。提供側は 8.22e-07 → 3.07e-07・7.84e-06 → 5.65e-06）。**これは、道具の誤りではなく、観測**：C の切り方（隣り合う小区間の幅の比が 2）の中点則の列は、
  両側の平均では、C = 1/32 より細かい所で、この大きさより下へ収束していない。⇒ 「両端 q」の形を参照に使う事をやめ、参照を、小区間なしの中点則の、十分細かい刻み（C × 密度比 ≈ 0.1）に替えた。
  読む行・測るだけの行は、ここまで 1 度も流していない。〕
(2) の形：案 A（形 Pπ の小区間を、質量の割合で切る）を、帯の位置 a = 2/3 に。**切り方に、事象の時刻（帯の縁が格子の面を通る時刻：幾何から分かる）を端として入れ、その両側の区間ごとに、質量の割合 δ で切る。**
  小区間の質量は、帯の位置の式から（体積率は、帯の縁の位置の区分的な 1 次式）。小区間の流束は、質量の差の積み上げ（`BandF.flux` と同じ作り）。
**読み方・打ち切りの条件（流す前に固定）**
  (サ) C の案の再現：密度比 1e3・擾乱 S・両側の平均で、両端 8 の誤差が、(i) 1 ステップの小区間の数が同じか多い等分 16 の誤差の 1/10 以下（C = 1/4）、(ii) C = 1/4 → 1/16 の次数
       （`log₂(誤差(1/4) ÷ 誤差(1/16)) ÷ 2`）が 1.5 以上、の両方なら「C の数の形を、D の模型で再現した」。どちらかが外れたら「再現しない」と書いて、違いを並べる。
  (シ) 順 176 の読み直し：同じ物差しで、案 C（質量の割合 δ = 1/2・両側の平均・密度比 1e3）の次数（同じ定義）が、擾乱 S・L の両方で 1.5 以上なら、「順 176 の『実用の刻みで 2 次とは言わない』は、
       物差し（刻みごとの参照・逐次の差の比）の側の限りだった」と書いて、順 176 の文を直す。片方でも 1.5 未満なら、その擾乱について、順 176 の語のまま。
  (ス) (2)：a = 2/3・密度比 10・100・1e3 × 擾乱 L・S の 6 升目（C = 1/4 → 1/32 の逐次の差の比 2 つ。E の語：開き ＝ 大きい方 ÷ 小さい方 > 2.0 は「読めない（位相で散る）」、
       開き ≤ 2.0 なら相乗平均 ≥ 3.3 で「当たり」）で、案 A（事象を端に・δ = 1/2）に「読めない」か「外れ」が 1 つでも出たら：「事象がステップの途中に在る配置で、案 A が保つ」とは言わない（出た升目を書く）。
  (セ) 見込み P1（(2) の形の 1 ステップのノルム）が外れたら：補題 176-1 の延ばし方か台本の誤り。(2) の結論は出さない。
〔段 2：測るだけの行 `cmid`・`mine`・`aoff` を読んだ後に足す 2 つ。読み方を、流す前に固定〕
  (ソ) 案 A の中の式の効き（C の #482 7670452328 の (イ) への答え）：案 A（形 Pπ・質量の割合 δ・提供側・密度比 1e3・a = 0）の、共通の参照（提供側の中点則・小区間なし・C = 1/8192）に対する誤差で、
       次数（C = 1/4 → 1/16）が、擾乱 S・L とも 1.7 以上、かつ、δ = 1 と δ = 1/2 の誤差が C = 1/16 で 2 倍以内なら：「案 A の誤差は、δ を固定したまま、刻みのほぼ 2 乗で減る
       （中の式が中点則の時との違いは、中の式〔局所の閉じた解〕の側）」と書く。どちらかが外れたら：「C の (イ)（固定の δ では、刻みを細かくしても減らない）は、案 A にも当たる」と書く。
  (タ) 和集合の切り方の数（177.3 節の式）：事象が 1 ステップに N_e 個・等間隔（満ち始めの制御体積：質量 1 から、率 a で増える）の時、案 A の切り方（δ = 1）の小区間の数が、
       `N_e × log₂(1 + a ÷ N_e) + N_e` の 0.5〜2 倍（a = 250、N_e = 1・4・16・64・256・1024）なら、式を「数え上げで確かめた」と書く。外れたら、式を書かない（数だけ）。
〔段 3（順 178 の後。B の判断 #482 7671537977：確かめる）：測るだけの行 `aphase`。読み方・打ち切りを、流す前に固定〕
  問い：順 177 の「事象がステップの途中に在る配置でも、案 A は保つ」は、帯の位置 2/3 の 1 つだけ・逐次の差の比で読んだ物。順 178 の 2 次元の模型の対照（位相を 5 つで平均・共通の参照）は、
  縁の近くの擾乱で、次数 1.36 だった（その模型は閉じた：道具か、案 A の性質かは、分かっていない）。同じ問いを、この帯の模型で。
  形：帯の位置 `a = k/7`（k = 1…6：6 つ。どの刻みでも、事象は、ステップの途中〔位相は 1/7 の倍数で、0 でない〕。6 つで、位相 1/7…6/7 を 1 回ずつ）。密度比 1e3（と 1e2）、擾乱 L・S、提供側。
  誤差 ＝ 帯が 1 セル進んだ時刻の解と、**共通の参照**（同じ帯の位置の、提供側の中点則・小区間なし・C = 1/8192）との差。**6 つの位置の、2 乗平均の平方根**で読む。`d_ref` も同じ（C = 1/4096 との差）。
  次数 ＝ `log₂(誤差(1/4) ÷ 誤差(1/16)) ÷ 2`。並べる形：形 P／等分 8／事象だけ（事象の時刻だけを端に：質量の割合では切らない）／案 A（事象を端に・δ = 1・1/2）。
  (ヒ) **密度比 1e3 で、案 A（δ = 1）の次数が、擾乱 L・S の両方で 1.7 以上（(ソ) と同じ線）なら**：「事象がステップの途中に在る配置でも、位相の平均で、案 A は次数を保つ（帯の模型）」。順 178 の対照の外れは、
       その 2 次元の模型の側の事。**片方でも 1.7 未満なら**：「保つ、とは言えない」：順 177 の文を「帯の位置 2/3 では」に狭める。次数に使う誤差が `3 × d_ref` より小さければ「読めない（参照）」：どちらとも書かない。
       取り直しは、しない（道具の行が外れた時は、流さずに止めて、開示）。
  (フ) 道具の行：K8（帯の位置 k/7 の質量の式が、模型の質量と一致〔≤ 1e-12〕。事象の位相が `frac((1 − a) ÷ C)`）、K9（**この行の道具で、a = 0 の案 A δ = 1・擾乱 L の誤差が、`pia` の記録
       1.206e-03・2.971e-04・7.532e-05・2.009e-05 を再現**〔差 ÷ 値 ≤ 2e-3：記録は 4 桁〕）、K10（帯の位置 3/7 の参照の列が収束：差の比 ≤ 0.6。見積もり：差の比が r なら、参照の誤差 ≤ d_ref × r ÷ (1 − r)：r ≤ 0.6 で 1.5 d_ref 以下＝「3 × d_ref より小さい誤差は読まない」の内。
       〔流す前の試し（開示）：最初は K5 と同じ線 0.5・「2 次なら 0.25」と置いた。試しで、差の比は 0.48・0.42：事象がステップの途中に在ると、参照の中点則の列は、1 次に近い減り方。線を、読みの決まりから導いた 0.6 に直した。〕）。
〔段 3 の結果（head 3064d47。開示）：(ヒ) 当たり（案 A δ = 1：1.83・1.99）。観測：「事象だけ」の形が、案 A と同じ程度（1.98・1.99。小区間は平均 1.25 個）。帯の位置 0 では、「事象だけ」は形 P と同じ物で、
  記録の次数は 1.25（案 A は 2.00）：つながらない。報告 #482 7671747135。〕
〔段 4（B の判断 #482 7671753102：分ける。新しい模型は作らない）：測るだけの行 `esplit`。読み方・打ち切りを、流す前に固定〕
  分ける物は 2 つ：(あ) 帯の位置 0 の記録の型（形 P は届かない・案 A は 2 次）は、**事象がステップの境に在る事**によるのか、**終わりの時刻が事象に当たる事**によるのか。
  (い) 「事象だけ」が案 A と同じ程度でなくなるのは、事象が、ステップの境に、どれだけ近い時か。
  形：帯の位置 `a = 1/4`（事象は、時刻 3/4 セル：C = 1/4〜1/32 の全てで、ステップの境。終わりの時刻〔1 セル〕は、事象に当たらない）と、`a = 1/4 − η`（事象は、境の η セル後：ステップの中の位相 η/C）・
  `a = 1/4 + η`（境の η セル前：位相 1 − η/C）、η = 1/64・1/256・1/1024。計 7 つ。密度比 1e3、擾乱 L・S、提供側。誤差 ＝ 共通の参照（同じ帯の位置の、提供側の中点則・小区間なし・C = 1/8192：
  どの η でも、事象は、参照のステップの境に在る）との差。次数 ＝ `log₂(誤差(1/4) ÷ 誤差(1/16)) ÷ 2`。位置ごとに読む（平均しない）。
  (ヘ) (あ)：`a = 1/4` で、形 P の次数が L・S とも 1.5 以下、かつ、案 A（δ = 1）が L・S とも 1.7 以上なら：「帯の位置 0 の記録の型は、事象がステップの境に在る事による（終わりの時刻には依らない）」。
       形 P の次数が L・S とも 1.7 以上なら：「帯の位置 0 の記録の 1.25 は、終わりの時刻が事象に当たる事による」。どちらでもなければ：「分からない」（数だけ）。
  (ホ) (い)：位置（6 つ）× 擾乱（2 つ）ごとに、「事象だけ」が「同じ程度」＝ 誤差が、C = 1/4 と 1/16 の両方で、案 A（δ = 1）の 2 倍以内、かつ、次数 1.7 以上。
       12 升目の全てで「同じ程度」なら：「事象が、境から 1/1024 セル以上 離れていれば、質量の割合で切る分は要らない（この模型・密度比 1e3）」。そうでなければ：外れた升目（境の前・後、η）を並べて、
       「質量の割合で切る分が要るのは、事象が、境の（前・後）η 以内に在る時」と書く。次数に使う誤差が `3 × d_ref` より小さい升目は「読めない（参照）」。
       〔見積もり（線ではない）：境の η セル前に事象が在ると、次のステップの始めの、満ち始めた制御体積の質量は `ε(1 + 密度比 × η ÷ 2)`：η = 1/64・1/256・1/1024 で 8.8ε・3.0ε・1.5ε。
        次のステップで質量が何倍になるかは、C = 1/4 で 15 倍・43 倍・85 倍（帯の位置 0 では 126 倍）。硬さが残るのは、η が `2 ÷ 密度比` の数倍より小さい時、と見ている。境の後ろ側は、見積もりを持っていない。〕
  (マ) 道具の行：K11（7 つの位置の質量の式が、模型の質量と一致〔≤ 1e-12〕。事象の位相が、上の設計のとおり：`a = 1/4` は、どの刻みでも、ステップの中に事象が無い。参照の刻みでは、7 つとも、事象が無い）、
       K12（`a = 1/4`・`a = 1/4 − 1/64` の参照の列が収束：差の比 ≤ 0.6。見積もり：事象が参照の境に在るので、2 次＝ 0.25）。取り直しは、しない。
〔段 4 の結果（head e99b0cf。開示）：(ヘ) は 2 つ目の枝（帯の位置 1/4 で、形 P の次数 2.08・1.99）。(ホ) は 12 升目とも「同じ程度」。(ヘ) の 2 つ目の枝の文（「終わりの時刻が事象に当たる事による」）は、
  測りで分けられない原因を名指していた：帯の位置 0 と 1/4 の違いは 3 つ（始め・終わり・擾乱の位置）。境のすぐ前では劣化する、という見積もりは外れ。報告 #482 7671971626（直し 7671975694）。〕
〔段 5（B の判断 #482 7671986421 の (α)）：測るだけの行 `asplit`。帯の位置 0 の 3 つの違いの切り分け。読み方・打ち切りを、流す前に固定〕
  3 つの違い：(一) 始めの時刻が、事象に当たる。(二) 終わりの時刻が、事象に当たる。(三) 縁の近くの擾乱が、軽い（質量 ε の）制御体積の上に置かれる。
  形：どの配置も、事象は、C = 1/4〜1/32 の全てで、ステップの境（形 P ＝「事象だけ」）。密度比 1e3・提供側。擾乱は、`y7_init` の L の式（流れ関数 ＝ 節点の列 1 つ × y の波数 4）で、列だけを替える。
  誤差 ＝ 同じ配置・同じ時刻の、共通の参照（提供側の中点則・小区間なし・C = 1/8192）との差（終わりの質量のノルム ÷ 始めのノルム）。次数 ＝ `log₂(誤差(1/4) ÷ 誤差(1/16)) ÷ 2`。
    C0：帯の位置 0・1 セル・列 3N/8 + 1 ……（一）（二）（三）〔記録の配置〕        C1：帯の位置 0・3/4 セル・列 3N/8 + 1 ……（一）（三）〔終わりを外す〕
    C2：帯の位置 1/4・3/4 セル・列 3N/8 + 1 ……（二）だけ                        C3：帯の位置 0・1 セル・列 N/4（重い帯の中）……（一）（二）〔擾乱を軽い制御体積から外す〕
    C4：帯の位置 1/4・1 セル・列 3N/8 + 1 ……どれも無い〔段 4 の配置〕           C5：帯の位置 1/4・1 セル・列 3N/8 + 2（時刻 3/4 に満ち始める、軽い制御体積の上）……（三）に近い物だけ
    C6：帯の位置 0・3/4 セル・列 N/4 ……（一）だけ
  (ミ) 形 P の次数で読む：1.5 以下 ＝「届かない」、1.7 以上 ＝「2 次」、その間 ＝「どちらとも言えない」、次数に使う誤差が `3 × d_ref` より小さい ＝「読めない（参照）」。枝は、「〜による／よらない」の形だけ（原因を名指さない）：
       C1 が「届かない」→「終わりの時刻が事象に当たる事には、よらない」。「2 次」→「終わりの時刻が事象に当たる事が、要る」。
       C2 が「届かない」→「終わりの時刻が事象に当たるだけで、起きる」。「2 次」→「それだけでは、起きない」。
       C3 が「届かない」→「擾乱が軽い制御体積の上に在る事には、よらない」。「2 次」→「擾乱が軽い制御体積の上に在る事が、要る」。
       C5 が「届かない」→「擾乱が、満ち始める前の軽い制御体積の上に在るだけで、起きる（始めが事象の瞬間でなくても）」。「2 次」→「それだけでは、起きない」。
       C6 が「届かない」→「始めの時刻が事象に当たるだけで、起きる」。「2 次」→「それだけでは、起きない」。
       どの升目も、「どちらとも言えない」「読めない」は、そのまま書く（枝を選ばない）。案 A（δ = 1）・等分 8 の次数は、並べるだけ（線は無い）。取り直しは、しない。
  (ム) 道具の行：K13（擾乱の式：列 3N/8 + 1 で、模型の `x0("L")` と一致〔≤ 1e-13〕。**この行の道具が、C0 で記録 1.664e-03・6.142e-04・2.939e-04・1.588e-04〔形 P〕、C4 で段 4 の記録
       7.084e-04・1.697e-04・3.974e-05・8.388e-06〔形 P〕を再現**〔差 ÷ 値 ≤ 2e-3〕）、K14（C1・C2・C3・C5 の参照の列が収束：差の比 ≤ 0.6。見積もり：事象は参照の境：2 次＝ 0.25）。
〔段 5 の結果（head 2530582。開示）：(ミ)：C1「届かない」（1.26）・C2「2 次」・C3「2 次」・C5「2 次」（1.72：線の上。刻みごとの次数は 1.84・1.60・1.18 と下がる）・C6「2 次」。
  ⇒ 形 P が届かないのは、擾乱が、満ち始める軽い制御体積の上に速度を持つ時。段 4 の (ホ) の読みは、その成分が無い擾乱の事に狭めた。報告 #482 7672265373。〕
〔段 6（B の判断 #482 7672274873：(β) を替えた形）：測るだけの行 `lsplit3`（密度比 1e3）・`lsplit4`（密度比 1e4）。読み方・打ち切りを、流す前に固定。密度比 1e6 は、流していない（道具は作り足さない）〕
  問い：擾乱が、満ち始める軽い制御体積の上に速度を持ち、かつ、事象がステップの中に在る時、「事象だけ」（事象の時刻を小区間の端に入れるだけ）と、案 A（質量の割合でも切る）の差は、密度比で、どう変わるか。
  形：帯の位置 `a = k/7`（k = 1…6：事象は、どの刻みでもステップの途中。位相 1/7…6/7）。擾乱は、L の式で、節点の列 14（＝ 3N/8 + 2：どの位置でも、時刻 `1 − a` に満ち始める、軽い制御体積の上。道具の行 K15 で確かめる）。
  提供側。誤差 ＝ 同じ配置の、共通の参照（提供側の中点則・小区間なし。密度比 1e3 は C = 1/8192、**1e4 は C = 1/65536**：`C × 密度比 ÷ 2 ≈ 0.08`）との差。`d_ref` ＝ 刻み 2 倍の参照との差。**6 つの位置の 2 乗平均の平方根**で読む。
  次数 ＝ `log₂(誤差(1/4) ÷ 誤差(1/16)) ÷ 2`。刻みごとの次数（1/4→1/8・1/8→1/16・1/16→1/32）も印字。並べる形：形 P／等分 8／事象だけ／案 A δ = 1・1/2。
  (モ) 密度比ごとに：「事象だけ」の次数が 1.7 以上、かつ、誤差が、C = 1/4 と 1/16 の両方で、案 A（δ = 1）の 2 倍以内 →「同じ程度（この配置でも、質量の割合で切る分は要らない）」。
       「事象だけ」の次数が 1.5 以下、かつ、案 A（δ = 1）が 1.7 以上 →「質量の割合で切る分が、要る」。どちらでもない時は、そのまま書く：案 A も 1.7 未満 →「案 A も届かない」、
       「事象だけ」が 1.5〜1.7・または、次数は 1.7 以上で誤差が 2 倍を超える →「どちらとも言えない（数を並べる）」、次数に使う誤差が `3 × d_ref` より小さい →「読めない（参照）」。
       足し：「事象だけ」の、細かい側（1/16→1/32）の次数が 1.5 以下で、案 A のそれが 1.7 以上なら、「細かい側で遅れる」と書き足す。密度比 1e3 と 1e4 で語が違えば、そのまま並べる。取り直しは、しない。
       〔見積もり（線ではない）：段 5 の C5（同じ擾乱の型・事象は境）で、形 P の刻みごとの次数は 1.84・1.60・1.18、C = 1/32 の誤差は案 A の 2.1 倍。事象がステップの中でも、「事象だけ」は、これに近い、と見ている。
        密度比 1e4 では、満ち始めの硬さが 10 倍：差は開く、と見ている。どちらも、確かめていない。〕
  (ヤ) 道具の行 K15：(i) 6 つの位置の全てで、列 14 の u の制御体積と、セル 13・14 の v の制御体積の、始めの質量が、いちばん軽い質量（ε × セルの体積）の 1.001 倍以内（密度比 1e3・1e4）。
       (ii) この行の道具が、段 5 の C5 の形 P の記録 2.687e-03・7.490e-04・2.472e-04・1.094e-04 を再現（差 ÷ 値 ≤ 2e-3）。
       (iii) 密度比 1e4 の参照の列が収束：帯の位置 3/7・列 14 で、C = 1/16384 と 1/32768 の差 → 1/32768 と 1/65536 の差（＝ d_ref）の比が 0.6 以下（見積もり：事象が参照のステップの途中に在るので、
       1 次に近い＝ 0.5 前後：段 3 の K10 は 0.48・0.42。r ≤ 0.6 なら、参照の誤差 ≤ 1.5 d_ref）。
道具の行（`--tools`）
  (K1) 質量の式：帯の位置の式から作った質量が、模型の `mass(k)`（試作の輸送で進めた体積率から）と、a = 0・2/3、C = 1/4・1/16、全ての k で一致（差 ÷ 大きさ ≤ 1e-12）。
       事象の位相の既知の答え（#518 の 94.2 節）：a = 2/3 で、C = 1/4・1/8・1/16・1/32 の、事象の在るステップの中の位相が 0.3333・0.6667・0.3333・0.6667。
  (K2) 流束：質量の式から作った 1 ステップの流束が、模型の `flux(k)` と一致（≤ 1e-12）。事象で分けた 2 つの区間の流束の和 ＝ 1 ステップの流束（≤ 1e-12）。
  (K3) (2) の写像：a = 0 で、小区間を等分 4 個にした時、`482_176` の `band_pi`（等分 4）と同じ（差 ≤ 1e-10）。小区間 1 個なら、形 P（`482_127` の `Step.parts("P")`）と同じ（a = 0・2/3。≤ 1e-10）。
  (K4) 記録の再現（#518 の 94.3 節）：a = 2/3 の形 P の逐次の差の比が、密度比 1e3・擾乱 L で 1.69・8.62、擾乱 S で 3.59・2.36（±0.02）。
  (K5 参照) (1) の参照の列が収束している事：小区間なしの中点則の C = 1/2048・1/4096・1/8192 の 3 つで、`‖x(1/4096) − x(1/8192)‖ ≤ 0.5 × ‖x(1/2048) − x(1/4096)‖`（密度比 1e3、擾乱 S・L、両側の平均・提供側の 4 組とも）。
       `d_ref` を印字。〔2 つ目の版で見えた事（両端 12 の列の差）も、記録として印字する：当たり外れには入れない。〕
  (K6) C の切り方：両端 q の小区間の数が 2q − 2、幅の最小が 2^{−(q−1)}、左右が対称（q = 2〜14）。
  (K7)〔段 2〕式 (E2′)（177.3 節）：乱数の系（制御体積 10・拘束 4・S ＝ 3 つ・`N` は対角で、成分ごとに別の値）で、(i) `𝒫 = 𝒫_ref − 𝒫_ref E N(I + KN)⁻¹Eᵀ𝒫_ref`、
       (ii) `Eᵀ𝒫 Q = (I + KN)⁻¹Eᵀ𝒫_ref Q` の差 ÷ 大きさ ≤ 1e-10（20 組）。既知の違反：`(I + KN)⁻¹` を `(I + diag(K)N)⁻¹` に替えると、差の最大（20 組）が 1e-2 以上
       （物差しが、K の非対角を見る事の確かめ：1 組でも見えれば足りる。見積もり：K の非対角 ÷ 対角は `1/√n` の程度、`KN` は 1 を超える組が在るので、差は 1 の程度の組が在る）。
       〔記録：段 2 の最初の版（commit 5c43ec6）は、違反の線を「20 組の最小 ≥ 1e-3」と置いて外れた（最小 8.5e-04。恒等式の側は 2.2e-14 で合っていた）。乱数の組の最小は、`N` が小さく出た組で
       幾らでも小さくなる：見積もりなしに置いた線の誤り（D。この台本で 2 回目）。読む行・測るだけの行 `pia`・`count` は、流していない。外れた数を見た後の直し（開示）。〕
  (S1 感度) (2) の物差しが、位相の散りを見る：a = 2/3・密度比 1e3・擾乱 L の形 P の開きが 2.0 より大きい。
  (S2 感度) 質量を入れない射影（`482_127` の `Rbad`）の 1 ステップのノルム − 1 ≥ 1e-3。
見込み：P1（補題 176-1：事象を端に入れた切り方でも、1 ステップは質量のノルムを増やさない）。ほかは測るだけの行（`cmid`・`mine`・`aoff`）：上の読み方で読む。
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry12  # noqa: E402


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_here, fn))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P176 = _load("p176_177", "482_176_next_time_form.py")
_PC = None


def pc():
    global _PC
    if _PC is None:
        _PC = _load("pc_177", "482_c_band_book_spec.py")
    return _PC


partition, uniform, rel = P176.partition, P176.uniform, P176.rel
CS = (0.25, 0.125, 0.0625, 0.03125)


# ---------------------------------------------------------------- (1) 中点則の切り方
def both(q):
    """C の切り方：0・2^{−(q−1)}・…・1/4・1/2 と、終わりから対称に。q = 1 は小区間 1 個。"""
    if q <= 1:
        return np.array([0.0, 1.0])
    left = [0.0] + [2.0 ** (-j) for j in range(q - 1, 0, -1)]              # 0, 2^{-(q-1)}, …, 1/2
    right = [1.0 - x for x in left[:-1]][::-1]                             # 1 − 1/4, …, 1 − 2^{-(q-1)}, 1
    return np.array(left + right)


def mid_ths(B, k, form, par):
    if form == "U":
        return uniform(par)
    if form == "T":
        return both(par)
    return partition(B.mass(k), B.mass(k + 1), par)


_MS = {}


def mid_sol(ratio, C, ic, theta, form, par):
    key = (ratio, C, ic, theta, form, par)
    if key not in _MS:
        B = P176.band_get(ratio, C)
        g = np.sqrt(B.mass(0)) * B.x0(ic)
        n0 = float(np.linalg.norm(g))
        cnt = 0
        for k in range(B.nc):
            ths = mid_ths(B, k, form, par)
            cnt += len(ths) - 1
            g = P176.band_mid(B, k, ths, theta) @ g
        _MS[key] = (B.Sb @ g / n0, cnt / B.nc)
    return _MS[key]


def ref_sol(ratio, ic, theta):
    return mid_sol(ratio, 1.0 / 8192, ic, theta, "U", 1)[0]


def d_ref(ratio, ic, theta):
    return float(np.linalg.norm(ref_sol(ratio, ic, theta) - mid_sol(ratio, 1.0 / 4096, ic, theta, "U", 1)[0]))


def order(e):
    """C = 1/4 → 1/16 の次数。"""
    return math.log(e[0] / e[2]) / (2.0 * math.log(2.0)) if min(e[0], e[2]) > 0 else float("nan")


# ---------------------------------------------------------------- (2) 帯の位置 a の在る模型
def mass_at(B, tau):
    """帯の位置の式から：時刻 tau（ステップの数。実数）の質量（4n）。体積率は、帯 [n/8 + a + C tau, 3n/8 + a + C tau) の、セルごとの重なり。"""
    n = B.n
    a = getattr(B, "a", 0.0)
    pos = a + B.C * tau
    i = np.arange(n)
    lo, hi = n / 8 + pos, 3 * n / 8 + pos
    col = np.clip(np.minimum(i + 1.0, hi) - np.maximum(i + 0.0, lo), 0.0, 1.0)
    col = col + np.clip(np.minimum(i + 1.0 + n, hi) - np.maximum(i + 0.0 + n, lo), 0.0, 1.0)      # 周期のまたぎ（この配置では 0）
    mu, mv = B.md.g.face_mass(col[:, None] * np.ones((n, n)))
    return np.concatenate([mu[:, 0], mu[:, 0], mv[:, 0], mv[:, 0]])


def events(B, k):
    """ステップ k の中の事象（帯の縁が、セルの面を通る時刻）の位相 θ ∈ (0, 1) の並び。"""
    a = getattr(B, "a", 0.0)
    p0, p1 = a + B.C * k, a + B.C * (k + 1)
    out = []
    j = math.floor(p0 + 1e-12) + 1
    while j < p1 - 1e-12:
        out.append((j - p0) / (p1 - p0))
        j += 1
    return [t for t in out if 1e-12 < t < 1.0 - 1e-12]


def flux_between(B, ma, mb, w):
    """質量 ma → mb（幅 w：ステップの割合）の間の流束。`BandF.flux` と同じ作り（軽い相の奥の面の流束 ＝ w × C × 質量、あとは質量の差の積み上げ）。"""
    n = B.n
    F = np.zeros(4 * n)
    i0 = (3 * n) // 4
    for b in range(4):
        a0, b0 = ma[b * n:(b + 1) * n], mb[b * n:(b + 1) * n]
        Fb = np.zeros(n)
        Fb[i0] = w * B.C * a0[i0]
        for j in range(1, n):
            i = (i0 + j) % n
            Fb[i] = Fb[(i - 1) % n] + a0[i] - b0[i]
        F[b * n:(b + 1) * n] = Fb
    return F


def step_points(B, k, form, par):
    """1 ステップの小区間の端（θ の並び）。form："1"（小区間 1 個）・"U"（等分 par 個：事象を見ない）・"A"（案 A：事象を端に入れ、区間ごとに質量の割合 par で切る）。"""
    if form == "1":
        return np.array([0.0, 1.0])
    if form == "U":
        return uniform(par)
    if form == "E":                                                        # 事象だけ（段 3）
        return np.array([0.0] + events(B, k) + [1.0])
    knots = [0.0] + events(B, k) + [1.0]
    pts = [0.0]
    for i in range(len(knots) - 1):
        ta, tb = knots[i], knots[i + 1]
        loc = partition(mass_at(B, k + ta), mass_at(B, k + tb), par)
        pts += [ta + (tb - ta) * x for x in loc[1:]]
    return np.array(pts)


def pi_gen(B, k, ths):
    """形 Pπ の 1 ステップ（小区間の端 ths。質量は帯の位置の式から、流束は質量の差から）。返す：T（u₁ = T u₀）。`482_176` の `band_pi` の、質量が 1 ステップの 1 次式でない版。"""
    P = P176.p128()
    st = P.P127.Step(B, k)
    Z, R, nz = st.Z, st.R, 4 * st.n
    Uu, Uc = np.eye(nz), np.zeros((nz, nz))
    Au, Ac = np.zeros((nz, nz)), np.zeros((nz, nz))
    Fsum = np.zeros(nz)
    for j in range(len(ths) - 1):
        w = ths[j + 1] - ths[j]
        mj, mn = mass_at(B, k + ths[j]), mass_at(B, k + ths[j + 1])
        F = flux_between(B, mj, mn, w)
        Fin = R @ F
        Fsum += F
        W, _W2, X = P.coef(mj, mn, Fin, F)
        K = (Z.T / X[None, :]) @ Z
        Yu = np.linalg.solve(K, Z.T * (W / X)[None, :])
        Yc = np.linalg.solve(K, Z.T * ((1.0 - W) / X)[None, :])
        Vu, Vc = Z @ Yu @ Uu, Z @ (Yu @ Uc + Yc)
        # 入る値：上流の渡す値の、流束で重みを付けた時間平均（94.1 節：小区間ごとに流束が違う時の、保存の為の形）。Au・Ac は「流束 × 渡す値」の和として持つ
        Au += F[:, None] * Vu
        Ac += F[:, None] * Vc
        Pj = Z @ np.linalg.solve((Z.T * mn[None, :]) @ Z, Z.T)
        Uu, Uc = (Pj @ (mj[:, None] * Uu - F[:, None] * Vu), Pj @ (mj[:, None] * Uc + np.diag(Fin) - F[:, None] * Vc))
    Au, Ac = Au / Fsum[:, None], Ac / Fsum[:, None]                        # 制御体積ごとの、流束の重みの時間平均
    Cm = R @ np.linalg.solve(np.eye(nz) - Ac @ R, Au)                      # c = R（流束の重みの平均）
    return Uu + Uc @ Cm


_BA = {}


def get_a(ratio, C, a):
    key = (ratio, C, a)
    if key not in _BA:
        _BA[key] = pc().BandA(32, ratio, 4, C, a)
    return _BA[key]


def a_gmap(B, k, form, par):
    s0, s1 = np.sqrt(B.mass(k)), np.sqrt(B.mass(k + 1))
    return s1[:, None] * pi_gen(B, k, step_points(B, k, form, par)) / s0[None, :]


_AS = {}


def a_sol(ratio, C, a, ic, form, par):
    key = (ratio, C, a, ic, form, par)
    if key not in _AS:
        B = get_a(ratio, C, a)
        g = np.sqrt(B.mass(0)) * B.x0(ic)
        n0 = float(np.linalg.norm(g))
        cnt = 0
        for k in range(B.nc):
            cnt += len(step_points(B, k, form, par)) - 1
            g = a_gmap(B, k, form, par) @ g
        _AS[key] = (B.Sb @ g / n0, cnt / B.nc)
    return _AS[key]


def a_ratios(ratio, a, ic, form, par):
    xs = [a_sol(ratio, C, a, ic, form, par)[0] for C in CS]
    d = [float(np.linalg.norm(xs[j] - xs[j + 1])) for j in range(3)]
    return d[0] / d[1], d[1] / d[2], d


def word(r1, r2):
    """E の語（a ≠ 0 の升目：#145 7467077018）。"""
    op = max(r1, r2) / min(r1, r2)
    if op > 2.0:
        return "読めない（開き %.2f）" % op
    return ("当たり" if math.sqrt(r1 * r2) >= 3.3 else "外れ") + "（相乗平均 %.2f・開き %.2f）" % (math.sqrt(r1 * r2), op)


def a_norm(ratio, C, a, form, par):
    B = get_a(ratio, C, a)
    return max(float(np.linalg.norm(a_gmap(B, k, form, par), 2)) for k in range(B.nc))


# ---------------------------------------------------------------- 段 3：帯の位置の平均
APOS = tuple(k / 7.0 for k in range(1, 7))
AFORMS = (("形 P", ("1", None)), ("等分 8", ("U", 8)), ("事象だけ", ("E", None)), ("案 A δ=1", ("A", 1.0)), ("案 A δ=1/2", ("A", 0.5)))


def a_ref(ratio, C, a, ics):
    """共通の参照（提供側の中点則・小区間なし）を、帯の位置 a で。"""
    B = get_a(ratio, C, a)
    one = np.array([0.0, 1.0])
    out = {}
    for ic in ics:
        g = np.sqrt(B.mass(0)) * B.x0(ic)
        n0 = float(np.linalg.norm(g))
        for k in range(B.nc):
            g = P176.band_mid(B, k, one, 1.0) @ g
        out[ic] = B.Sb @ g / n0
    return out


def aph_job(arg):
    ratio, a, cref = arg[0], arg[1], (arg[2] if len(arg) > 2 else 1.0 / 8192)
    ics = ("L", "S")
    xr, x2 = a_ref(ratio, cref, a, ics), a_ref(ratio, 2.0 * cref, a, ics)
    _BA.clear()
    out = {}
    for ic in ics:
        out[(ic, "dref")] = float(np.linalg.norm(xr[ic] - x2[ic]))
        out[(ic, "x")] = xr[ic]
        for nm, fm in AFORMS:
            sol = [a_sol(ratio, C, a, ic, *fm) for C in CS]
            out[(ic, nm)] = ([float(np.linalg.norm(x[0] - xr[ic])) for x in sol], [x[1] for x in sol])
    return arg, out


def aph_many(args):
    import multiprocessing as mp
    with mp.get_context("fork").Pool(min(7, len(args)), maxtasksperchild=1) as pool:
        return dict(pool.imap_unordered(aph_job, args, chunksize=1))


def rms(v):
    return float(np.sqrt(np.mean(np.square(v))))


# 段 5：帯の位置 0 の 3 つの違いの切り分け
def x0_col(B, col):
    """`y7_init` の L の式（`482_74`）で、節点の列だけを替えた擾乱（拘束の空間へ射影）。"""
    md = B.md
    n, m = md.n, md.m
    h = 1.0 / n
    I, J = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    psi = np.where(I == col, 1.0, 0.0) * np.cos(2 * math.pi * m * J / n) * 1e-6 / (2 * math.pi * m)
    z = md.coords((np.roll(psi, -1, 1) - psi) / h, -(np.roll(psi, -1, 0) - psi) / h)
    return B.Z @ (B.Z.T @ z)


CFGS = (("C0（一）（二）（三）：帯の位置 0・1 セル・列 13", 0.0, 1.0, 13), ("C1（一）（三）：帯の位置 0・3/4 セル・列 13", 0.0, 0.75, 13),
        ("C2（二）だけ：帯の位置 1/4・3/4 セル・列 13", 0.25, 0.75, 13), ("C3（一）（二）：帯の位置 0・1 セル・列 8（重い帯の中）", 0.0, 1.0, 8),
        ("C4 どれも無い：帯の位置 1/4・1 セル・列 13", 0.25, 1.0, 13), ("C5（三）に近い物だけ：帯の位置 1/4・1 セル・列 14", 0.25, 1.0, 14),
        ("C6（一）だけ：帯の位置 0・3/4 セル・列 8", 0.0, 0.75, 8))
CFORMS = (("形 P", ("1", None)), ("等分 8", ("U", 8)), ("案 A δ=1", ("A", 1.0)))


def cfg_run(ratio, C, a, T, col, form, par):
    B = get_a(ratio, C, a)
    g = np.sqrt(B.mass(0)) * x0_col(B, col)
    n0 = float(np.linalg.norm(g))
    one = np.array([0.0, 1.0])
    for k in range(int(round(T / C))):
        g = (P176.band_mid(B, k, one, 1.0) if form == "M" else a_gmap(B, k, form, par)) @ g
    return g / n0


def cfg_job(arg):
    ratio, a, T, col = arg[:4]
    cref = arg[4] if len(arg) > 4 else 1.0 / 8192
    xr, x2 = cfg_run(ratio, cref, a, T, col, "M", None), cfg_run(ratio, 2.0 * cref, a, T, col, "M", None)
    _BA.clear()
    out = {"dref": float(np.linalg.norm(xr - x2))}
    for nm, fm in CFORMS:
        out[nm] = [float(np.linalg.norm(cfg_run(ratio, C, a, T, col, *fm) - xr)) for C in CS]
    return arg, out


def cfg_many(args):
    import multiprocessing as mp
    with mp.get_context("fork").Pool(min(7, len(args)), maxtasksperchild=1) as pool:
        return dict(pool.imap_unordered(cfg_job, args, chunksize=1))


# 段 6：擾乱が軽い制御体積の上・事象がステップの中
LCOL = 14
LFORMS = (("形 P", ("1", None)), ("等分 8", ("U", 8)), ("事象だけ", ("E", None)), ("案 A δ=1", ("A", 1.0)), ("案 A δ=1/2", ("A", 0.5)))
LCREF = {1e3: 1.0 / 8192, 1e4: 1.0 / 65536}


def l_job(arg):
    ratio, a = arg[0], arg[1]
    cref = arg[2] if len(arg) > 2 else LCREF[ratio]
    xr, x2 = cfg_run(ratio, cref, a, 1.0, LCOL, "M", None), cfg_run(ratio, 2.0 * cref, a, 1.0, LCOL, "M", None)
    _BA.clear()
    out = {"dref": float(np.linalg.norm(xr - x2))}
    for nm, fm in LFORMS:
        out[nm] = [float(np.linalg.norm(cfg_run(ratio, C, a, 1.0, LCOL, *fm) - xr)) for C in CS]
        out[nm + " 数"] = [float(np.mean([len(step_points(get_a(ratio, C, a), k, *fm)) - 1 for k in range(int(round(1.0 / C)))])) for C in CS]
    return arg, out


def l_many(args):
    import multiprocessing as mp
    with mp.get_context("fork").Pool(min(6, len(args)), maxtasksperchild=1) as pool:
        return dict(pool.imap_unordered(l_job, args, chunksize=1))


def l_table(ratio):
    res = l_many([(ratio, a) for a in APOS])
    dr = rms([res[(ratio, a)]["dref"] for a in APOS])
    print("密度比 %g・提供側・擾乱 ＝ 列 %d（軽い制御体積の上）・帯の位置 %d つ（k/7）の 2 乗平均（参照 C = 1/%d。d_ref = %.2e：誤差が %.2e より小さい値には *）" % (
        ratio, LCOL, len(APOS), round(1.0 / LCREF[ratio]), dr, 3.0 * dr))
    for nm, _fm in LFORMS:
        per = [res[(ratio, a)][nm] for a in APOS]
        e = [rms([pp[c] for pp in per]) for c in range(len(CS))]
        cn = [float(np.mean([res[(ratio, a)][nm + " 数"][c] for a in APOS])) for c in range(len(CS))]
        od = "読めない（参照）" if min(e[0], e[2]) < 3.0 * dr else "%.2f" % order(e)
        pw = "・".join("%.2f" % (math.log(e[j] / e[j + 1]) / math.log(2.0)) for j in range(3))
        print("    %-12s｜誤差 %s｜次数（1/4→1/16）%s｜刻みごとの次数 %s｜小区間の数 %s｜位置ごとの次数 %s" % (
            nm, "・".join("%.3e%s" % (x, "*" if x < 3.0 * dr else "") for x in e), od, pw, "・".join("%.2f" % c for c in cn),
            "・".join("%.2f" % order(pp) for pp in per)), flush=True)


ETAS = (1.0 / 64, 1.0 / 256, 1.0 / 1024)
EPOS = (("a = 1/4（境）", 0.25),) + tuple(("境の %s 後（η = 1/%d）" % ("η", round(1 / e)), 0.25 - e) for e in ETAS) + tuple(("境の %s 前（η = 1/%d）" % ("η", round(1 / e)), 0.25 + e) for e in ETAS)


TOOLS = {
    "K1": {"長さ": "N = 32、密度比 100、a = 0・2/3、C = 1/4・1/16、全てのステップ（質量）。C = 1/4〜1/32（位相）"},
    "K2": {"長さ": "N = 32、密度比 100、a = 0・2/3、C = 1/4、全てのステップ"},
    "K3": {"長さ": "N = 32、密度比 100、a = 0・2/3、C = 1/4、全てのステップ（写像）"},
    "K4": {"長さ": "N = 32、密度比 1e3、a = 2/3、C = 1/4〜1/32、1 セル"},
    "K5 参照": {"長さ": "N = 32、密度比 1e3、a = 0、C = 1/2048・1/4096・1/8192（小区間なし）、1 セル"},
    "K6": {"長さ": "該当しない：切り方の数え上げ"},
    "K7": {"長さ": "該当しない：行列の恒等式（乱数 20 組）"},
    "K8": {"長さ": "N = 32、密度比 100、a = k/7（k = 1…6）、C = 1/4・1/16、全てのステップ（質量）。C = 1/4〜1/32（位相）"},
    "K9": {"長さ": "N = 32、密度比 1e3、a = 0、C = 1/4〜1/32、1 セル（参照 C = 1/8192）"},
    "K10 参照": {"長さ": "N = 32、密度比 1e3、a = 3/7、C = 1/2048・1/4096・1/8192（小区間なし）、1 セル"},
    "K11": {"長さ": "N = 32、密度比 100、a = 1/4・1/4 ± η（η = 1/64・1/256・1/1024）、C = 1/4・1/16、全てのステップ（質量）。C = 1/4〜1/32・1/4096・1/8192（位相）"},
    "K12 参照": {"長さ": "N = 32、密度比 1e3、a = 1/4・1/4 − 1/64、C = 1/2048・1/4096・1/8192（小区間なし）、1 セル"},
    "K13": {"長さ": "N = 32、密度比 1e3、C0（帯の位置 0・1 セル）・C4（帯の位置 1/4・1 セル）、C = 1/4〜1/32（参照 C = 1/8192）"},
    "K14 参照": {"長さ": "N = 32、密度比 1e3、C1・C2・C3・C5、C = 1/2048・1/4096・1/8192（小区間なし）"},
    "K15": {"長さ": "N = 32、密度比 1e3・1e4、a = k/7（質量）。密度比 1e3・a = 1/4・列 14（C5 の記録）。密度比 1e4・a = 3/7・列 14、C = 1/16384・1/32768・1/65536（参照）"},
    "S1 感度": {"長さ": "N = 32、密度比 1e3、a = 2/3、C = 1/4〜1/32、1 セル"},
    "S2 感度": {"長さ": "N = 32、密度比 100、C = 1/4、全てのステップ"},
}

TA = "帯の並進の模型（拘束つき・提供側・帯の位置 a = 2/3。形 Pπ の小区間を、事象を端に入れて、質量の割合で切った形）"

PRED = {
    "P1（順 176 の補題 176-1：小区間の端は何でもよい）事象を端に入れた切り方の案 A（帯の位置 a = 2/3。小区間ごとに流束が違う：入る値は、流束の重みの時間平均）の 1 ステップは、質量のノルムを増やさない": {
        "線": "帯の模型（N = 32・a = 2/3）・密度比 10・1e3・1e6 × C = 1/4・1/16 × δ = 1・1/2、全てのステップ：g の上の写像の 2 ノルム − 1 が、丸めの線 `max(1e-9, 100 × 密度比 × 4n × ε)` 以下",
        "見積もり": "補題 176-1（小区間の端は何でもよい）と、補題 129-1 の型（小区間ごとに流束が違う時は、入る値を、流束で重みを付けた時間平均にすれば、Jensen が流束の重みで成り立つ）",
        "感度": "S2 感度",
        "時刻": "該当しない（1 ステップの写像）",
        "退化": "無い",
        "床": "該当しない：補題の不等式の確かめ",
        "型": [TA],
        "固定": {"配置": "Y7 の型（帯の幅 N/4・U = (1, 0)・周期・平らな帯）", "格子": "N = 32", "波数": "m = 4", "帯の位置": "a = 2/3", "運ぶ値": "提供側"},
        "軸": {"密度比": [10.0, 1e6], "δ": [0.5, 1.0]},
        "最小": {TA: "該当しない：見積もりではなく、補題（収支の式）"},
        "参照": "無い：ノルムそのもの（参照の解を使わない）",
        "切り方": "無い：全ての成分の 2 ノルム",
    },
}


def tools():
    ok = {}
    w = 0.0
    for a in (0.0, 2.0 / 3.0):
        for C in (0.25, 0.0625):
            B = get_a(100.0, C, a)
            w = max(w, max(rel(mass_at(B, float(k)), B.mass(k)) for k in range(B.nc + 1)))
    ph = []
    for C in CS:
        B = get_a(100.0, C, 2.0 / 3.0)
        ev = [e for k in range(B.nc) for e in events(B, k)]
        ph.append(ev[0] if len(ev) == 1 else float("nan"))
    okp = all(abs(p - q) <= 1e-9 for p, q in zip(ph, (1.0 / 3, 2.0 / 3, 1.0 / 3, 2.0 / 3)))
    ok["K1"] = w <= 1e-12 and okp
    print("(K1) 質量の式 − 模型の質量：%.1e。a = 2/3 の事象の位相（C = 1/4〜1/32）：%s  %s" % (w, "・".join("%.4f" % p for p in ph), "当たり" if ok["K1"] else "外れ"))
    w, w2 = 0.0, 0.0
    for a in (0.0, 2.0 / 3.0):
        B = get_a(100.0, 0.25, a)
        for k in range(B.nc):
            Fk = flux_between(B, mass_at(B, float(k)), mass_at(B, k + 1.0), 1.0)
            w = max(w, rel(Fk, B.flux(k)))
            for e in events(B, k):
                Fa = flux_between(B, mass_at(B, float(k)), mass_at(B, k + e), e)
                Fb = flux_between(B, mass_at(B, k + e), mass_at(B, k + 1.0), 1.0 - e)
                w2 = max(w2, rel(Fa + Fb, Fk))
    ok["K2"] = w <= 1e-12 and w2 <= 1e-12
    print("(K2) 流束：質量の式から − 模型の流束 %.1e、事象で分けた 2 つの和 − 1 ステップ %.1e  %s" % (w, w2, "当たり" if ok["K2"] else "外れ"))
    P = P176.p128()
    B0 = get_a(100.0, 0.25, 0.0)
    w = max(rel(pi_gen(B0, k, uniform(4)), P176.band_pi(B0, k, uniform(4))) for k in range(B0.nc))
    w2 = 0.0
    for a in (0.0, 2.0 / 3.0):
        B = get_a(100.0, 0.25, a)
        w2 = max(w2, max(rel(pi_gen(B, k, uniform(1)), P.P127.Step(B, k).parts("P")["T"]) for k in range(B.nc)))
    ok["K3"] = w <= 1e-10 and w2 <= 1e-10
    print("(K3) 写像：等分 4（a = 0）− `482_176` の `band_pi` %.1e、小区間 1 個 − 形 P（a = 0・2/3）%.1e  %s" % (w, w2, "当たり" if ok["K3"] else "外れ"))
    rL = a_ratios(1e3, 2.0 / 3.0, "L", "1", None)
    rS = a_ratios(1e3, 2.0 / 3.0, "S", "1", None)
    ok["K4"] = abs(rL[0] - 1.69) <= 0.02 and abs(rL[1] - 8.62) <= 0.02 and abs(rS[0] - 3.59) <= 0.02 and abs(rS[1] - 2.36) <= 0.02
    print("(K4) a = 2/3 の形 P の比（密度比 1e3）：擾乱 L %.2f・%.2f（記録 1.69・8.62）、擾乱 S %.2f・%.2f（記録 3.59・2.36）  %s" % (rL[0], rL[1], rS[0], rS[1], "当たり" if ok["K4"] else "外れ"))
    out, conv = [], True
    for th in (0.0, 1.0):
        for ic in ("S", "L"):
            d2 = d_ref(1e3, ic, th)
            d1 = float(np.linalg.norm(mid_sol(1e3, 1.0 / 4096, ic, th, "U", 1)[0] - mid_sol(1e3, 1.0 / 2048, ic, th, "U", 1)[0]))
            conv = conv and d2 <= 0.5 * d1
            out.append((th, ic, d1, d2))
    ok["K5 参照"] = bool(conv)
    print("(K5 参照) 小区間なしの中点則の列の差（C = 1/2048 と 1/4096 → 1/4096 と 1/8192 ＝ d_ref）：%s  %s" % (
        "｜".join("%s・%s %.2e → %.2e" % ("両側の平均" if th == 0.0 else "提供側", ic, d1, d2) for th, ic, d1, d2 in out), "当たり" if ok["K5 参照"] else "外れ"))
    rec = []
    for th in (0.0, 1.0):
        for ic in ("S", "L"):
            xs = [mid_sol(1e3, C, ic, th, "T", 12)[0] for C in (1.0 / 32, 1.0 / 64, 1.0 / 128)]
            rec.append("%s・%s %.2e → %.2e" % ("両側の平均" if th == 0.0 else "提供側", ic, float(np.linalg.norm(xs[0] - xs[1])), float(np.linalg.norm(xs[1] - xs[2]))))
    print("    〔記録〕両端 12 の列の差（C = 1/32 と 1/64 → 1/64 と 1/128）：%s" % "｜".join(rec))
    good = True
    for q in range(2, 15):
        t = both(q)
        dt = np.diff(t)
        good = good and len(dt) == 2 * q - 2 and abs(dt.min() - 2.0 ** (-(q - 1))) <= 1e-15 and float(np.abs(dt - dt[::-1]).max()) <= 1e-15
    ok["K6"] = bool(good)
    print("(K6) C の切り方：小区間の数 2q − 2・幅の最小 2^{−(q−1)}・左右対称（q = 2〜14）  %s" % ("当たり" if good else "外れ"))
    w, wb, wmax = 0.0, np.inf, 0.0
    for sd in range(20):
        rng = np.random.default_rng(700 + sd)
        n, nc, idx = 10, 4, [1, 4, 7]
        Z = np.linalg.svd(rng.standard_normal((nc, n)))[2][nc:].T
        mref = 10.0 ** rng.uniform(0, 3, n)
        E = np.zeros((n, 3))
        for c_, i_ in enumerate(idx):
            E[i_, c_] = 1.0
        Nd = np.diag(mref[idx] * rng.uniform(-0.9, 30.0, 3))
        Pr = Z @ np.linalg.solve((Z.T * mref[None, :]) @ Z, Z.T)
        Pt = Z @ np.linalg.solve((Z.T * (mref + E @ np.diag(Nd))[None, :]) @ Z, Z.T)
        K = E.T @ Pr @ E
        Q = rng.standard_normal(n)
        A_ = np.linalg.inv(np.eye(3) + K @ Nd)
        w = max(w, rel(Pr - Pr @ E @ Nd @ A_ @ E.T @ Pr, Pt), rel(A_ @ (E.T @ Pr @ Q), E.T @ Pt @ Q))
        vb = rel(np.linalg.inv(np.eye(3) + np.diag(np.diag(K)) @ Nd) @ (E.T @ Pr @ Q), E.T @ Pt @ Q)
        wb, wmax = min(wb, vb), max(wmax, vb)
    ok["K7"] = w <= 1e-10 and wmax >= 1e-2
    print("(K7) 式 (E2′)：差 ÷ 大きさ の最大 %.1e（既知の違反〔K を対角だけに〕の差：最大 %.1e・最小 %.1e）  %s" % (w, wmax, wb, "当たり" if ok["K7"] else "外れ"))
    w8, okp = 0.0, True
    for a in APOS:
        for C in (0.25, 0.0625):
            B = get_a(100.0, C, a)
            for k in range(B.nc + 1):
                w8 = max(w8, float(np.abs(mass_at(B, k) - B.mass(k)).max() / np.abs(B.mass(k)).max()))
        for C in CS:
            B = get_a(100.0, C, a)
            ev = [(k, t) for k in range(B.nc) for t in events(B, k)]
            want = ((1.0 - a) / C) % 1.0
            okp = okp and len(ev) == 1 and abs(ev[0][1] - want) <= 1e-9 and 1e-6 < want < 1.0 - 1e-6
    ok["K8"] = w8 <= 1e-12 and bool(okp)
    print("(K8) 帯の位置 k/7：質量の式 − 模型の質量（÷ 大きさ）の最大 %.1e、事象の位相 ＝ frac((1 − a)/C)・ステップの途中 %s  %s" % (w8, "はい" if okp else "いいえ", "当たり" if ok["K8"] else "外れ"))
    r9 = aph_many([(1e3, 0.0), (1e3, 3.0 / 7.0, 1.0 / 4096)])
    e9 = r9[(1e3, 0.0)][("L", "案 A δ=1")][0]
    rec = (1.206e-03, 2.971e-04, 7.532e-05, 2.009e-05)
    w9 = max(abs(x - y) / y for x, y in zip(e9, rec))
    ok["K9"] = w9 <= 2e-3
    print("(K9) a = 0・案 A δ=1・擾乱 L の誤差 %s（`pia` の記録 %s）：差 ÷ 値 の最大 %.1e  %s" % (
        "・".join("%.3e" % x for x in e9), "・".join("%.3e" % x for x in rec), w9, "当たり" if ok["K9"] else "外れ"))
    fine, coarse = aph_many([(1e3, 3.0 / 7.0)])[(1e3, 3.0 / 7.0)], r9[(1e3, 3.0 / 7.0, 1.0 / 4096)]
    outs, conv = [], True
    for ic in ("L", "S"):
        d2 = fine[(ic, "dref")]                                            # 1/4096 と 1/8192
        d1 = coarse[(ic, "dref")]                                          # 1/2048 と 1/4096
        conv = conv and d2 <= 0.6 * d1
        outs.append("%s %.2e → %.2e" % (ic, d1, d2))
    ok["K10 参照"] = bool(conv)
    print("(K10 参照) a = 3/7 の中点則の列の差（1/2048 と 1/4096 → 1/4096 と 1/8192）：%s  %s" % ("｜".join(outs), "当たり" if conv else "外れ"))
    w11, okq = 0.0, True
    for _nm, a in EPOS:
        for C in (0.25, 0.0625):
            B = get_a(100.0, C, a)
            for k in range(B.nc + 1):
                w11 = max(w11, float(np.abs(mass_at(B, k) - B.mass(k)).max() / np.abs(B.mass(k)).max()))
        for C in CS:
            B = get_a(100.0, C, a)
            ev = [t for k in range(B.nc) for t in events(B, k)]
            eta = abs(a - 0.25)
            want = [] if eta == 0.0 else [eta / C if a < 0.25 else 1.0 - eta / C]
            okq = okq and len(ev) == len(want) and all(abs(x - y) <= 1e-9 for x, y in zip(ev, want))
        for C in (1.0 / 4096, 1.0 / 8192):                                  # 参照の刻み：事象は境（質量は作らない：位置だけ）
            t_e = (1.0 - a) / C
            okq = okq and abs(t_e - round(t_e)) <= 1e-9
    ok["K11"] = w11 <= 1e-12 and bool(okq)
    print("(K11) 段 4 の 7 つの位置：質量の式 − 模型の質量（÷ 大きさ）の最大 %.1e、事象の位相が設計のとおり %s  %s" % (w11, "はい" if okq else "いいえ", "当たり" if ok["K11"] else "外れ"))
    r12 = aph_many([(1e3, 0.25), (1e3, 0.25, 1.0 / 4096), (1e3, 0.25 - 1.0 / 64), (1e3, 0.25 - 1.0 / 64, 1.0 / 4096)])
    outs, conv = [], True
    for a in (0.25, 0.25 - 1.0 / 64):
        for ic in ("L", "S"):
            d2, d1 = r12[(1e3, a)][(ic, "dref")], r12[(1e3, a, 1.0 / 4096)][(ic, "dref")]
            conv = conv and d2 <= 0.6 * d1
            outs.append("a = %.6g・%s %.2e → %.2e" % (a, ic, d1, d2))
    ok["K12 参照"] = bool(conv)
    print("(K12 参照) 中点則の列の差（1/2048 と 1/4096 → 1/4096 と 1/8192）：%s  %s" % ("｜".join(outs), "当たり" if conv else "外れ"))
    B13 = get_a(1e3, 0.25, 0.0)
    wx = float(np.abs(x0_col(B13, 3 * B13.n // 8 + 1) - B13.x0("L")).max() / np.abs(B13.x0("L")).max())
    sel = [c for c in CFGS if c[0][:2] in ("C1", "C2", "C3", "C5")]
    r13 = cfg_many([(1e3, 0.0, 1.0, 13), (1e3, 0.25, 1.0, 13)] + [(1e3,) + c[1:] for c in sel] + [(1e3,) + c[1:] + (1.0 / 4096,) for c in sel])
    recs = (((1e3, 0.0, 1.0, 13), (1.664e-03, 6.142e-04, 2.939e-04, 1.588e-04)), ((1e3, 0.25, 1.0, 13), (7.084e-04, 1.697e-04, 3.974e-05, 8.388e-06)))
    w13 = max(abs(x - y) / y for key, rec in recs for x, y in zip(r13[key]["形 P"], rec))
    ok["K13"] = wx <= 1e-13 and w13 <= 2e-3
    print("(K13) 擾乱の式 − 模型の x0(L)（÷ 大きさ）%.1e、形 P の誤差：C0 %s・C4 %s（記録との差 ÷ 値 の最大 %.1e）  %s" % (
        wx, "・".join("%.3e" % x for x in r13[recs[0][0]]["形 P"]), "・".join("%.3e" % x for x in r13[recs[1][0]]["形 P"]), w13, "当たり" if ok["K13"] else "外れ"))
    outs, conv = [], True
    for c in sel:
        d2, d1 = r13[(1e3,) + c[1:]]["dref"], r13[(1e3,) + c[1:] + (1.0 / 4096,)]["dref"]
        conv = conv and d2 <= 0.6 * d1
        outs.append("%s %.2e → %.2e" % (c[0][:2], d1, d2))
    ok["K14 参照"] = bool(conv)
    print("(K14 参照) 中点則の列の差（1/2048 と 1/4096 → 1/4096 と 1/8192）：%s  %s" % ("｜".join(outs), "当たり" if conv else "外れ"))
    wl = 0.0
    for ratio in (1e3, 1e4):
        for a in APOS:
            B = get_a(ratio, 0.25, a)
            m = B.mass(0)
            nn = B.n
            wl = max(wl, max(float(m[i]) for i in (LCOL, nn + LCOL, 2 * nn + LCOL - 1, 2 * nn + LCOL, 3 * nn + LCOL - 1, 3 * nn + LCOL)) / float(m.min()))
    r15 = cfg_many([(1e3, 0.25, 1.0, LCOL)])
    e15 = r15[(1e3, 0.25, 1.0, LCOL)]["形 P"]
    rec15 = (2.687e-03, 7.490e-04, 2.472e-04, 1.094e-04)
    w15 = max(abs(x - y) / y for x, y in zip(e15, rec15))
    rr = l_many([(1e4, 3.0 / 7.0), (1e4, 3.0 / 7.0, 1.0 / 32768)])
    d2, d1 = rr[(1e4, 3.0 / 7.0)]["dref"], rr[(1e4, 3.0 / 7.0, 1.0 / 32768)]["dref"]
    ok["K15"] = wl <= 1.001 and w15 <= 2e-3 and d2 <= 0.6 * d1
    print("(K15) 列 %d の制御体積の始めの質量 ÷ いちばん軽い質量 の最大 %.6f、C5 の形 P の記録との差 ÷ 値 %.1e、密度比 1e4・a = 3/7 の参照の列の差 %.2e → %.2e（d_ref）  %s" % (
        LCOL, wl, w15, d1, d2, "当たり" if ok["K15"] else "外れ"))
    op = max(rL[0], rL[1]) / min(rL[0], rL[1])
    ok["S1 感度"] = op > 2.0
    print("(S1 感度) a = 2/3・密度比 1e3・擾乱 L の形 P の開き %.2f  %s" % (op, "当たり" if ok["S1 感度"] else "外れ"))
    v = P176.band_norm(100.0, 0.25, "Rbad") - 1.0
    ok["S2 感度"] = v >= 1e-3
    print("(S2 感度) 質量を入れない射影の 1 ステップのノルム − 1 = %+.3e  %s" % (v, "当たり" if ok["S2 感度"] else "外れ"))
    return ok


def main():
    keys = list(PRED)
    P = P176.p128()
    bad, worst = 0, -1.0
    for ratio in (10.0, 1e3, 1e6):
        for C in (0.25, 0.0625):
            for dl in (1.0, 0.5):
                v = a_norm(ratio, C, 2.0 / 3.0, "A", dl) - 1.0
                line = P.tol(ratio)
                worst = max(worst, v / line)
                bad += int(v > line)
                print("    密度比 %-6g C = %-7g δ = %-4g：ノルム − 1 = %+.2e（線 %.1e）" % (ratio, C, dl, v, line), flush=True)
    print("P1：事象を端に入れた案 A（a = 2/3）のノルム − 1 が線以下（線に対する比の最大 %.2e）  %s" % (worst, "当たり" if bad == 0 else "外れ"))
    return {keys[0]: bad == 0}


def _mid_rows(ratio, theta, ic, forms):
    xr = ref_sol(ratio, ic, theta)
    dr = d_ref(ratio, ic, theta)
    print("    （d_ref = %.2e：誤差が %.2e より小さい値には * を付ける＝参照の内）" % (dr, 3.0 * dr))
    for nm, fm in forms:
        e, cnt, nrm = [], [], []
        for C in CS:
            x, c = mid_sol(ratio, C, ic, theta, *fm)
            e.append(float(np.linalg.norm(x - xr)))
            cnt.append(c)
            nrm.append(float(np.linalg.norm(x)))
        od = "読めない（参照）" if min(e[0], e[2]) < 3.0 * dr else "%.2f" % order(e)
        print("    %-16s｜誤差 %s｜次数（1/4→1/16）%s｜小区間の数（1 ステップの平均）%s｜ノルム（C = 1/4）%.5f" % (
            nm, "・".join("%.3e%s" % (x, "*" if x < 3.0 * dr else "") for x in e), od, "・".join("%.2f" % c for c in cnt), nrm[0]), flush=True)


def measure_cmid():
    """測るだけ（177.1 節。読み方 (サ)）：C の案（中点則・両側の平均・拘束つき。切り方 ＝ 両端 q）の、共通の参照（小区間なしの中点則・C = 1/8192）に対する誤差（帯が 1 セル進んだ時刻。C = 1/4・1/8・1/16・1/32）。
    密度比 1e2・1e3・1e4、擾乱 S・L。並べる物：小区間なし／等分 8・16／両端 4・6・8・10。共通の参照は、小区間なしの中点則・C = 1/8192。次数 ＝ `log₂(誤差(1/4) ÷ 誤差(1/16)) ÷ 2`。小区間の数、ノルム（始めのノルムに対する比）。"""
    forms = [("小区間なし", ("U", 1)), ("等分 8", ("U", 8)), ("等分 16", ("U", 16)), ("両端 4", ("T", 4)), ("両端 6", ("T", 6)), ("両端 8", ("T", 8)), ("両端 10", ("T", 10))]
    for ratio in (1e2, 1e3, 1e4):
        for ic in ("S", "L"):
            print("密度比 %g・両側の平均・擾乱 %s" % (ratio, ic))
            _mid_rows(ratio, 0.0, ic, forms)


def measure_mine():
    """測るだけ（177.1 節。読み方 (シ)）：順 176 の案 C（中点則・質量の割合 δ で切る）と、提供側の値の中点則を、同じ物差し（共通の参照：小区間なし・C = 1/8192 の、同じ運ぶ値の中点則）で。
    密度比 1e3、擾乱 S・L、運ぶ値 2 通り。並べる物：質量の割合 δ = 1・1/2・1/4、両端 8（比べる相手）。"""
    forms = [("質量の割合 δ=1", ("A", 1.0)), ("質量の割合 δ=1/2", ("A", 0.5)), ("質量の割合 δ=1/4", ("A", 0.25)), ("両端 8", ("T", 8)), ("小区間なし", ("U", 1))]
    for theta, tn in ((0.0, "両側の平均"), (1.0, "提供側")):
        for ic in ("S", "L"):
            print("密度比 1000・%s・擾乱 %s" % (tn, ic))
            _mid_rows(1e3, theta, ic, forms)


def measure_aoff():
    """測るだけ（177.2 節。打ち切りの条件 (ス)）：帯の位置 a = 2/3（事象がステップの途中）の、逐次の差の比（C = 1/4 → 1/32）と E の語。密度比 10・100・1e3・1e4、擾乱 L・S。
    並べる物：形 P（小区間 1 個）／等分 8（事象を見ない）／案 A（事象を端に・δ = 1・1/2）。案 A の小区間の数（1 ステップの平均）。対照：a = 0 の案 A（δ = 1/2）。"""
    a = 2.0 / 3.0
    forms = [("形 P", ("1", None)), ("等分 8", ("U", 8)), ("案 A δ=1", ("A", 1.0)), ("案 A δ=1/2", ("A", 0.5))]
    for ratio in (10.0, 100.0, 1e3, 1e4):
        for ic in ("L", "S"):
            print("密度比 %g・a = 2/3・擾乱 %s" % (ratio, ic))
            for nm, fm in forms:
                r1, r2, d = a_ratios(ratio, a, ic, *fm)
                cnt = [a_sol(ratio, C, a, ic, *fm)[1] for C in CS]
                print("    %-12s｜比 %.2f・%.2f｜%s｜逐次の差 %s｜小区間の数 %s" % (
                    nm, r1, r2, word(r1, r2), "・".join("%.3e" % x for x in d), "・".join("%.2f" % c for c in cnt)), flush=True)
            r1, r2, d = a_ratios(ratio, 0.0, ic, "A", 0.5)
            print("    %-12s｜比 %.2f・%.2f｜逐次の差 %s" % ("（a = 0・案 A δ=1/2）", r1, r2, "・".join("%.3e" % x for x in d)), flush=True)


def measure_pia():
    """測るだけ（177.1 節。読み方 (ソ)）：案 A（形 Pπ・質量の割合 δ・提供側・a = 0）の、共通の参照（提供側の中点則・小区間なし・C = 1/8192：時間について連続の極限）に対する誤差。
    密度比 1e3、擾乱 S・L。並べる物：形 P／等分 8・16／案 A δ = 1・1/2・1/4。（中の式が中点則の時の同じ表は、測るだけの行 `mine` の「提供側」。）"""
    forms = [("形 P", ("P", None)), ("等分 8", ("U", 8)), ("等分 16", ("U", 16)), ("案 A δ=1", ("A", 1.0)), ("案 A δ=1/2", ("A", 0.5)), ("案 A δ=1/4", ("A", 0.25))]
    for ic in ("S", "L"):
        xr = ref_sol(1e3, ic, 1.0)
        dr = d_ref(1e3, ic, 1.0)
        print("密度比 1000・提供側・擾乱 %s（d_ref = %.2e：誤差が %.2e より小さい値には *）" % (ic, dr, 3.0 * dr))
        for nm, fm in forms:
            e = [float(np.linalg.norm(P176.band_march(1e3, C, ic, *fm) - xr)) for C in CS]
            od = "読めない（参照）" if min(e[0], e[2]) < 3.0 * dr else "%.2f" % order(e)
            print("    %-12s｜誤差 %s｜次数（1/4→1/16）%s" % (nm, "・".join("%.3e%s" % (x, "*" if x < 3.0 * dr else "") for x in e), od), flush=True)


def measure_aphase():
    """測るだけ（段 3。読み方 (ヒ)）：帯の位置 a = k/7（k = 1…6）の 6 本の、共通の参照（同じ位置の提供側の中点則・小区間なし・C = 1/8192）に対する誤差の、2 乗平均の平方根。
    密度比 1e3・1e2、擾乱 L・S、提供側。並べる形：形 P／等分 8／事象だけ／案 A δ = 1・1/2。位置ごとの次数も印字。"""
    for ratio in (1e3, 1e2):
        res = aph_many([(ratio, a) for a in APOS])
        for ic in ("L", "S"):
            dr = rms([res[(ratio, a)][(ic, "dref")] for a in APOS])
            print("密度比 %g・提供側・擾乱 %s・帯の位置 %d つ（k/7）の 2 乗平均（d_ref = %.2e：誤差が %.2e より小さい値には *）" % (ratio, ic, len(APOS), dr, 3.0 * dr))
            for nm, _fm in AFORMS:
                per = [res[(ratio, a)][(ic, nm)][0] for a in APOS]
                e = [rms([pp[c] for pp in per]) for c in range(len(CS))]
                cn = [float(np.mean([res[(ratio, a)][(ic, nm)][1][c] for a in APOS])) for c in range(len(CS))]
                od = "読めない（参照）" if min(e[0], e[2]) < 3.0 * dr else "%.2f" % order(e)
                print("    %-12s｜誤差 %s｜次数（1/4→1/16）%s｜小区間の数 %s｜位置ごとの次数 %s" % (
                    nm, "・".join("%.3e%s" % (x, "*" if x < 3.0 * dr else "") for x in e), od, "・".join("%.2f" % c for c in cn),
                    "・".join("%.2f" % order(pp) for pp in per)), flush=True)


def measure_esplit():
    """測るだけ（段 4。読み方 (ヘ)(ホ)）：帯の位置 a = 1/4（事象が、どの刻みでもステップの境。終わりの時刻は事象に当たらない）と、a = 1/4 ∓ η（事象が、境の η セル後・前。η = 1/64・1/256・1/1024）。
    密度比 1e3、擾乱 L・S、提供側。共通の参照（同じ位置の中点則・小区間なし・C = 1/8192）に対する誤差・次数。位置ごと（平均しない）。形 P／等分 8／事象だけ／案 A δ = 1・1/2。"""
    res = aph_many([(1e3, a) for _nm, a in EPOS])
    for ic in ("L", "S"):
        for pn, a in EPOS:
            r = res[(1e3, a)]
            dr = r[(ic, "dref")]
            print("密度比 1000・擾乱 %s・%s（d_ref = %.2e：誤差が %.2e より小さい値には *）" % (ic, pn, dr, 3.0 * dr))
            eA = r[(ic, "案 A δ=1")][0]
            for nm, _fm in AFORMS:
                e, cn = r[(ic, nm)]
                od = "読めない（参照）" if min(e[0], e[2]) < 3.0 * dr else "%.2f" % order(e)
                print("    %-12s｜誤差 %s｜次数（1/4→1/16）%s｜小区間の数 %s｜案 A δ=1 に対する誤差の比（1/4・1/16）%.2f・%.2f" % (
                    nm, "・".join("%.3e%s" % (x, "*" if x < 3.0 * dr else "") for x in e), od, "・".join("%.2f" % c for c in cn), e[0] / eA[0], e[2] / eA[2]), flush=True)


def measure_asplit():
    """測るだけ（段 5。読み方 (ミ)）：帯の位置 0 の 3 つの違い（始めが事象・終わりが事象・擾乱が軽い制御体積の上）を、1 つずつ外した 7 つの配置。密度比 1e3・提供側。
    共通の参照（同じ配置・同じ時刻の中点則・小区間なし・C = 1/8192）に対する誤差と次数。形 P／等分 8／案 A δ = 1。"""
    res = cfg_many([(1e3,) + c[1:] for c in CFGS])
    for c in CFGS:
        r = res[(1e3,) + c[1:]]
        dr = r["dref"]
        print("%s（d_ref = %.2e：誤差が %.2e より小さい値には *）" % (c[0], dr, 3.0 * dr))
        for nm, _fm in CFORMS:
            e = r[nm]
            if min(e[0], e[2]) < 3.0 * dr:
                od, wd = "読めない（参照）", ""
            else:
                o = order(e)
                od = "%.2f" % o
                wd = "　届かない" if o <= 1.5 else ("　2 次" if o >= 1.7 else "　どちらとも言えない")
            print("    %-10s｜誤差 %s｜次数（1/4→1/16）%s%s" % (nm, "・".join("%.3e%s" % (x, "*" if x < 3.0 * dr else "") for x in e), od, wd if nm == "形 P" else ""), flush=True)


def measure_lsplit3():
    """測るだけ（段 6。読み方 (モ)）：擾乱が軽い制御体積の上（列 14）・事象がステップの中（帯の位置 k/7 の 6 つの 2 乗平均）。密度比 1e3。形 P／等分 8／事象だけ／案 A δ = 1・1/2。"""
    l_table(1e3)


def measure_lsplit4():
    """測るだけ（段 6。読み方 (モ)）：同じ形を、密度比 1e4 で（参照 C = 1/65536）。"""
    l_table(1e4)


def measure_count():
    """測るだけ（177.3 節。読み方 (タ)）：事象が 1 ステップに N_e 個・等間隔（θ_i = (i + ½)/N_e）で、制御体積 i の質量が `1`（θ < θ_i）・`1 + a(θ − θ_i)`（θ ≥ θ_i）の時の、
    案 A の切り方（事象を端に入れる・δ = 1）の小区間の数。a = 250。式 `N_e log₂(1 + a/N_e) + N_e` との比。並べる物：等分で同じ細かさ（`a ÷ ln 2`）。"""
    a, dl = 250.0, 1.0
    for ne in (1, 4, 16, 64, 256, 1024):
        ev = [(i + 0.5) / ne for i in range(ne)]
        th, cnt, nxt = 0.0, 0, 0
        while th < 1.0 - 1e-14:
            while nxt < ne and ev[nxt] <= th + 1e-15:
                nxt += 1
            lim = (ev[nxt] - th) if nxt < ne else (1.0 - th)                 # 次の事象を端に
            st = min(lim, 1.0 - th)
            for i in range(nxt):                                           # 満ち始めた制御体積：(1 + δ) 倍まで
                st = min(st, dl * (1.0 + a * (th - ev[i])) / a)
            th += st
            cnt += 1
        f = ne * math.log2(1.0 + a / ne) + ne
        print("N_e = %-5d｜小区間の数 %6d｜式 %8.1f｜比 %.2f｜（等分で密度比に比例する数 a ÷ ln 2 = %.0f）" % (ne, cnt, f, cnt / f, a / math.log(2.0)), flush=True)


if __name__ == "__main__":
    entry12(tools, main, {"cmid": measure_cmid, "mine": measure_mine, "aoff": measure_aoff, "pia": measure_pia, "count": measure_count, "aphase": measure_aphase, "esplit": measure_esplit, "asplit": measure_asplit, "lsplit3": measure_lsplit3, "lsplit4": measure_lsplit4}, PRED, TOOLS, __file__)
