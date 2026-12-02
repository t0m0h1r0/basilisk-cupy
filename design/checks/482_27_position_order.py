"""#482 順 27（「内部の次数の上限は界面の位置の次数」は、どこまで本当か）の自己点検。2 次元・周期・静的（密度つきの射影 1 回）。ソルバーは動かさない。
配置は順 23 の模型（`482_23_moment_targets.py`）と同じ：斜めの平らな界面 2 本（法線 (1, 2)、z = a x + b y が 0.25・0.75）、重い相は 0.25 ≤ z < 0.75。

(G) 位置の次数だけを変える対照
    面の密度は幾何の質量（面の双対のセルの中の、重い相の面積の割合）。界面を法線の向きに δ(w) だけずらした密度と、ずらさない密度で、同じ場を射影した差（内部）。
    w = −b x + a y は界面に沿う座標。ずれの形：
      滑らか・m 次：δ = 8h²·(64h)^{m−2}·(1 + 0.5 cos 2πw)、m = 2・3・4（N = 64 で同じ大きさ、格子とともに h^m）。
      格子の尺度・平均 0：δ = ±8h²（x の向きに 1 セルごとに符号を入れ替える）。
(H) 1 つの密度で作る射影そのものの、内部の次数
    正しい解を作る：p = g(w) Q(z)、Q′ = ρ(z) q(z)（p は連続、ρ⁻¹∂_n p は連続、ρ⁻¹∂_s p は界面で跳ぶ：密度の跳びのある圧力の場）。
    射影の前の場 = 発散 0 の場 + ρ⁻¹∇p の「面の辺の上の平均」（界面で辺を分けて数値の求積）。正しい射影の後の場は、発散 0 の場そのもの。
    面の密度の作り 3 通り：geo（面積の割合での ρ の算術平均 = 幾何の質量。試作の形）、hinv（面積の割合での 1/ρ の算術平均）、stair（面の中心の相）。
    密度比 10・1e3。読む量：内部（界面から物理の距離 1/32・1/16 以上）の誤差の最大と次数（N = 64〜512）。

2 段の実行（道具の行を、見込みの固定より前に流す）
  1 段目 `--tools`
    (T1) (H) の作り：ρ⁻¹∇p の面の平均の、離散の発散の全ての和が丸め。密度比 1 では、3 通りの密度が同じで、内部の誤差の次数（128 → 256）が [1.8, 2.2]。
    (T2) (G)：ずれ 0 で差が 0。場所ごとのずれを入れた密度の平均が、厳密な値（重い相の割合 0.5 + 2 × 平均のずれ × |n|）と一致（1e-10）。
    (T3) 読む行の全ての組が有限の値で通る（N = 64。値は出さない）。

  1 段目の実行の記録（見込みの固定より前。`--tools`、約 4 秒）
    (T1) (H)：発散の和（相対）7.0e-19、密度比 1 で 3 通りの差 0.0e+00、内部の誤差 9.64e-04・2.41e-04（次数 2.00）  当たり
    (T2) (G)：重い相の割合の平均 0.5000000000（ずれなし）・0.5021836601（ずれ 2 次。厳密 0.5021836601）、ずれ 0 の差 0  当たり
    (T3) 通し（値は出さない）：有限 True  当たり

  2 段目（引数なし）の見込み（道具の記録のコミット ea8b829 より後、実行より前に固定。線は動かさない）
    読む組は、N = 128 → 256 と 256 → 512 の 2 組、内部の距離 1/32・1/16 の両方。「当たり」はその全てが線の中。
    (G1) 滑らかな m 次のずれ（密度比 1e3）：内部の差の次数が m ± 0.35（m = 2・3・4 の全て）。
         根拠：跳びの条件を線形化すると、内部の解は界面の位置に 1 次で依る（係数は h に依らない）。波数 2π の成分は e^{−2πd} でしか減らない（d = 1/16 で 0.67）。
    (G2) 格子の尺度・平均 0 のずれ（±8h²）：内部の差が、N = 256・512 で、滑らかな 2 次のずれの 0.05 倍以下。
         根拠：線形の応答は e^{−kd}（k ~ π/h の、界面に沿う成分）で消える。残るのは、1/ρ の非線形の平均（Δf² の項）だけで、小さいと見込む。確からしさは中くらい。
         外れた時の読み：格子の尺度の位置の誤差も、平均に残る 2 次の効果で内部に届く（上限の条件に「平均 0 でも」が要る）。
    (H1) 幾何の質量（geo）、密度比 1e3：内部の誤差の次数が [0.6, 1.5]。
    (H2) 面の中心の相（stair）、密度比 1e3：[0.5, 1.5]。
    (H3) 1/ρ の算術平均（hinv）、密度比 1e3：[0.5, 1.5]。
         根拠（H1〜H3）：斜めの界面では、法線の向きの流束には ρ の算術平均、沿う向きには 1/ρ の算術平均が正しい。面ごとに 1 つの密度では両方を満たせず、帯の係数に O(1) の誤差が幅 h で残る
         → 帯を横切る 0 次のモーメントが O(h) → 内部は 1 次（順 19 のモーメントの法則で帯の次数 0）。
         H1 が外れて 1.7 以上の時の読み：幾何の質量 1 つで、この配置の内部は 2 次（1 密度の射影の内部の上限は、位置の次数より前に、形式の次数 2）。
    密度比 10 の行は、記録（線なし）。

  実行の前の変更（読む行の値は 1 つも見ていない）
    見込みの固定（31108c2）の後、2 段目を 2 回流したが、N = 512 の疎行列の直接解がメモリ不足で強制終了（exit 137。記録は 1 行も出ていない。研究ホストの空きが約 1 GB）。
    読む組を、N = 64 → 128 と 128 → 256 の 2 組に変える。(G2) は N = 256 だけで読む（N = 128 は記録）。線の値は変えない。
    弱くなる点：内部の距離 1/32 は、N = 64 で 2 セル、N = 128 で 4 セル。漸近の域の手前の恐れがあるので、1/16 の列を主に読み、1/32 は並べて出す。

  2 段目の実行の記録（fa32d91 の後。約 13 秒。値は N = 64・128・256）
    (G) 滑らか・2 次：1/32：4.16e-01・7.49e-02・1.65e-02（次数 2.47・2.19） ｜ 1/16：2.63e-01・5.85e-02・1.31e-02（2.17・2.16）
        滑らか・3 次：1/32：4.16e-01・3.37e-02・3.72e-03（3.63・3.18） ｜ 1/16：2.63e-01・2.67e-02・3.05e-03（3.30・3.13）
        滑らか・4 次：1/32：4.16e-01・1.57e-02・9.28e-04（4.73・4.08） ｜ 1/16：2.63e-01・1.26e-02・7.57e-04（4.38・4.06）
        格子の尺度・平均 0：1/32：4.18e-01・4.07e-02・8.10e-03（3.36・2.33） ｜ 1/16：1.58e-01・3.50e-02・7.17e-03（2.18・2.29）
    (H) 密度比 10：geo 1/32：8.90e-02・4.17e-02・2.09e-02（1.09・0.99） ｜ 1/16：5.96e-02・2.96e-02・1.47e-02（1.01・1.01）
                  hinv 1/32：7.48e-02・3.31e-02・1.68e-02（1.18・0.98） ｜ 1/16：5.67e-02・2.94e-02・1.49e-02（0.95・0.98）
                  stair 1/32：1.01e-01・4.17e-02・2.10e-02（1.27・0.99） ｜ 1/16：5.59e-02・2.85e-02・1.44e-02（0.97・0.99）
        密度比 1e3：geo 1/32：3.04e-01・1.23e-01・6.06e-02（1.31・1.02） ｜ 1/16：1.74e-01・8.47e-02・4.17e-02（1.04・1.02）
                   hinv 1/32：1.89e-01・7.79e-02・3.92e-02（1.28・0.99） ｜ 1/16：1.37e-01・6.92e-02・3.47e-02（0.99・1.00）
                   stair 1/32：1.69e-01・6.80e-02・3.40e-02（1.32・1.00） ｜ 1/16：9.32e-02・4.68e-02・2.34e-02（0.99・1.00）
    まとめ：(G1) 外れ  (G2) 外れ  (H1) 当たり  (H2) 当たり  (H3) 当たり
    (G1) の外れの中身：線の外は 64 → 128 の組（2.47、3.63・3.30、4.73・4.38）。128 → 256 の組は 2.19・2.16、3.18・3.13、4.08・4.06 で線の中。
         N = 64 では 3 つのずれが同じ大きさ（作りの通り）で、差が 0.26〜0.42（場の大きさ並み）。線形の域の外。元の見込みの 256 → 512 の組は、流せていない。
    (G2) の外れの中身：N = 256 で、格子の尺度のずれの差は、滑らかな 2 次のずれの 0.49 倍（1/32）・0.55 倍（1/16）。N = 128 では 0.54・0.60。次数は 2.2〜2.3。
         「線形の応答は消える」の見込みは外れ。原因は、まだ言わない（3 段目で分ける）。

3 段目（原因の切り分け。新しい直しは足さない）
  (G3〜G5) 格子の尺度のずれが内部に届く原因：ずれの符号を反転（alt-）、振幅を半分（half：±4h²）、列ごとの符号を乱数（rand：＋と−は同じ数）。
      奇の部分 = (alt − alt-)/2、偶の部分 = (alt + alt-)/2。
  (H4・H5) 1 密度の射影が 1 次になる原因：圧力の場を、法線の向きだけ（g ≡ 1）と、沿う向きだけ（Q ≡ 1。ρ⁻¹∂_s p だけが跳ぶ）に分ける。
  道具の行 `--third-tools`
    (T4) 場の形 normal・tangent：離散の発散の和が丸め。密度比 1 で geo と hinv が同じ、内部の次数 [1.8, 2.2]。
    (T5) alt・alt-・half・rand：重い相の割合の平均が、ずれなしと同じ（1e-6）。alt と alt- の割合の変化が、ほぼ逆の符号（和の最大が、変化の最大の 0.2 以下）。
    (T6) 通し（N = 64、値は出さない）。
  道具の行の記録（見込みの固定より前。約 5 秒）
    (T4) 場の形 normal・tangent：発散の和（相対）8.6e-18・1.3e-18、密度比 1 での geo と hinv の差 0.0e+00・0.0e+00、内部の次数 2.00・2.00  当たり
    (T5) 平均 0 のずれ：重い相の割合の平均の変化 alt 1.2e-14・alt- 8.3e-14・half 2.4e-14・rand 4.8e-14、alt と alt- の割合の変化の和（相対、最大）1.40e-01  当たり
    (T6) 通し（値は出さない）：有限 True  当たり

  3 段目（`--third`）の見込み（道具の記録のコミット d4b133c より後、実行より前に固定）
    読むのは N = 256（G）と、128 → 256 の組（H）。内部の距離 1/32・1/16 の両方が線の中で「当たり」。N = 64・128 の値は記録（2 段目で、N = 64 は線形の域の外と分かったため）。
    仮説 A（G2 の原因）：1 密度の射影の、帯の応答の核（面ごとの ρ_f⁻¹Gφ）は、階段の並びに合わせて格子の尺度で揺れる。位置のずれが同じ並び（この界面は x に 2 列の周期）に
      そろうと、積の平均が残り、ずれに 1 次（線形）で内部に届く。対立の仮説 B：1/ρ の非線形（ずれの 2 乗）の平均。
    (G3) 奇の部分 ≥ 0.8 × alt、かつ、偶の部分 ≤ 0.35 × alt（A なら奇が主、B なら偶が主）。
    (G4) 半分の振幅の差 ÷ alt の差 が [0.4, 0.6]（A なら 0.5、B なら 0.25）。
    (G5) 乱数の符号のずれの差 ≤ 0.25 × 滑らかな 2 次のずれの差（並びにそろわなければ、残るのは乱数の低い波数の分だけ）。
         G3・G4 が当たりで G5 が外れた時の読み：線形だが、並びにそろうことは要らない（核の揺れが広い波数にある）。
    仮説 C（H1〜H3 の原因）：法線の向きの流束には ρ の平均（geo）、沿う向きの流束には 1/ρ の平均（hinv）が正しく、まっすぐな界面では、それぞれの面の平均で
      帯を横切る 0 次のモーメントが合う。面ごとに 1 つの値では、両方は合わない。
    (H4) 法線の向きだけの場：geo の次数 ≥ 1.7、かつ、hinv の次数 ≤ 1.4。
    (H5) 沿う向きだけの場：hinv の次数 ≥ 1.7、かつ、geo の次数 ≤ 1.4。
         外れた時の読み：C は成り立たない（1 次の原因は、平均の取り方の向きの違いではない）。

  3 段目の実行の記録（d17ec80 の後。約 12 秒）
    (G3〜G5) N = 128：内部 1/32・1/16 ｜ alt 4.07e-02・3.50e-02 ｜ 奇 5.91e-02・4.89e-02 ｜ 偶 4.34e-02・3.72e-02 ｜ 半分 1.72e-02・1.48e-02 ｜ 乱数 1.60e-01・5.23e-02 ｜ 滑らか 2 次 7.49e-02・5.85e-02
             N = 256：alt 8.10e-03・7.17e-03 ｜ 奇 8.74e-03・7.76e-03 ｜ 偶 4.48e-03・3.98e-03 ｜ 半分 3.38e-03・3.01e-03 ｜ 乱数 1.87e-02・6.32e-03 ｜ 滑らか 2 次 1.65e-02・1.31e-02
             N = 256 の比：奇／alt 1.08・1.08、偶／alt 0.55・0.55、半分／alt 0.42・0.42、乱数／滑らか 2 次 1.14・0.48
    (H4・H5) 法線の向きだけ、geo：1/32：4.28e-02・6.37e-04・1.44e-04（次数 6.07・2.15） ｜ 1/16：3.19e-03・6.37e-04・1.44e-04（2.33・2.15）
             法線の向きだけ、hinv：1/32：1.14e-01・4.79e-02・2.40e-02（1.26・1.00） ｜ 1/16：9.51e-02・4.79e-02・2.40e-02（0.99・1.00）
             沿う向きだけ、geo：1/32：1.06e+03・4.54e+02・2.16e+02（1.23・1.07） ｜ 1/16：6.91e+02・3.17e+02・1.52e+02（1.12・1.06）
             沿う向きだけ、hinv：1/32：1.07e+01・3.26e+00・1.47e+00（1.71・1.15） ｜ 1/16：5.56e+00・2.17e+00・1.02e+00（1.35・1.09）
    まとめ：(G3) 外れ  (G4) 当たり  (G5) 外れ  (H4) 当たり  (H5) 外れ
    外れの中身
      (G3) 奇の部分は alt の 1.08 倍（線の中）。偶の部分が 0.55 倍で線（0.35）の外。128 → 256 の次数は、奇 2.76・2.66、偶 3.28・3.22。線形と 2 乗の両方が在る。仮説 A・B のどちらか一方ではない。
      (G5) 乱数の符号のずれは、滑らかな 2 次のずれの 1.14 倍（1/32）・0.48 倍（1/16）。並びにそろわなくても届く。128 → 256 の次数は 3.10・3.05（N ごとに乱数が違うので、粗い）。
      (H5) 沿う向きだけの場：hinv の誤差は geo の約 1/150 だが、次数は 1.15・1.09（線 1.7 の外）。仮説 C は、法線の向きの半分（H4）だけ成り立ち、沿う向きの半分は成り立たない。
      沿う向きの場の大きさ：ρ⁻¹∂_s p は軽い相で約 1e3 × π。誤差 1.47（hinv、N = 256）は、軽い相の場の約 0.05 %、重い相の場（π）の約 47 %。
    読めない点：この模型の界面（z = 0.25・0.75）は、N = 64・128・256 の全てで格子の節を通る（界面とセルの並びの位相が N で変わらない）。
      1 次が、この位相に固有か、一般かは、ここまででは分けられない → 4 段目（位相をずらす対照と、曲がった界面）。

4 段目（位相をずらす対照と、曲がった界面。誤差の場は「ρ⁻¹∇p の面の平均」だけの射影で、正しい答えは 0）
  (H6) 平らな界面を、z の向きに θh ずらす（θ = 0・0.2・0.4・0.6・0.8。並びの周期は z で h）。θ ごとの内部の誤差と、θ で平均した場。
  (K)  円の界面（半径 0.25、中心 (0.5137, 0.4929)、内側が重い）。p = g(θ) Q(r)、g = 1 + 0.5 cos 2θ、Q′ = ρ q、台は r ∈ [0.1, 0.4]。
       沿う向きだけ：q を界面の両側に離した 2 山にする（界面で ρ⁻¹∂_r p = 0、ρ⁻¹∂_θ p だけが跳ぶ）。面の密度は、円と双対のセルの重なりの厳密な面積から。
  道具の行 `--fourth-tools`
    (T7) 円と双対のセルの面積：全ての和 = πR²（1e-12）。切れたセル 1 つを 600² 点の数え上げと比べる（5e-3）。割合が [0, 1]。
    (T8) 辺の平均の 8 点と 16 点の Gauss の差：界面から 2h 以内で 1e-12 以下（界面での辺の分けの確かめ）、全体で 1e-7 以下。Q(R1) = 0（1e-12）。発散の和が丸め。
    (T9) 円、密度比 1：geo と hinv が同じ、内部の次数 [1.8, 2.2]（both・tangent）。
    (T10) 位相をずらす：重い相の割合の平均が 0.5（1e-10）、割合は変わる、密度比 1 で内部の次数 [1.8, 2.2]、XI を元に戻している。
    (T11) 通し（N = 64、値は出さない）。
  道具の行の記録（見込みの固定より前。約 43 秒）
    1 回目：(T8) が外れ（線は全体で 1e-9。値は both 4.5e-11、tangent 1.1e-09）。他は当たり。
      原因の確かめ（場所ごとの差。N = 128）：界面から 2h 以内は 3.2e-16・4.7e-17。差は、場の台の端・山の端（r = 0.1・0.3・0.4。sin⁴ の山のつなぎ目で、4 階の微分が跳ぶ）だけ
      （tangent：0.3 で 1.1e-09、0.4 で 1.0e-09）。界面での辺の分けは合っている。線の置き方（全体で 1e-9）が、つなぎ目の滑らかさを見積もらずに置いた物だった。
      (T8) を「界面から 2h 以内 1e-12、全体 1e-7」に分けて、流し直した（読む誤差は場の 1e-4 以上なので、1e-9 の求積の差は効かない）。
    2 回目：
    (T7) 円と双対のセルの面積：全ての和 − πR² = 0.0e+00・0.0e+00、切れたセル 1 つの割合 0.36901（600² 点の数え上げ 0.36901）、範囲 [0, 1] True  当たり
    (T8) 円の場（both・tangent）：辺の平均の 8 点と 16 点の差（相対）全体 4.5e-11・1.1e-09、界面から 2h 以内 3.2e-16・4.7e-17、Q(R1)/Q(R) 1.5e-13・1.9e-16、発散の和（相対）2.7e-18・0.0e+00  当たり
    (T9) 円、密度比 1：geo と hinv の差 0.0e+00・0.0e+00、内部の次数（128 → 256）2.00・1.99  当たり
    (T10) 位相をずらす（θ = 0.3）：重い相の割合の平均 − 0.5 = -3.8e-13、割合の変化の最大 0.150、密度比 1 の内部の次数 2.00、XI の戻し True  当たり
    (T11) 通し（値は出さない）：有限 True  当たり

  4 段目（`--fourth`）の見込み（道具の記録のコミット f8ee46c より後、実行より前に固定）
    読むのは、密度比 1e3、128 → 256 の組、内部の距離 1/32・1/16 の両方（H6 は 1/16 + h の 1 つ）。密度比 10 と 64 → 128 は記録。
    仮説 D（H5 の原因）：沿う向きの流束では、正しい係数は「面の辺の上の 1/ρ の平均」、hinv は「双対のセルの面積での平均」。帯を横切る和は、辺の平均の方が、
      界面の傾きが 1 セルより狭い向き（v の面）で、界面とセルの位相に依る O(h) だけ違う。位相が N で変わらない配置（3 段目まで）では、これが同じ符号で残って 1 次になる。
    (H6a) hinv・沿う向きだけ：θ の間で、内部の誤差の最大 ÷ 最小 ≥ 3（N = 256）、かつ、θ で平均した場の次数 ≥ 1.6。確からしさは中の下。
          外れた時の読み：1 次は位相の偶然ではない（平らな界面では、どの位相でも同じ向きの 1 次）。
    (H6b) geo・両方：θ の間の最大 ÷ 最小 ≤ 2、かつ、平均した場の次数 ≤ 1.4（平均の取り方の種類が違うことによる、位相に依らない 1 次）。
    (K1) 円、法線の向きだけ、geo：次数 ≥ 1.7（まっすぐでない分は O(κh²)）。
    (K2) 円、両方、geo：次数 ≤ 1.5。
    (K3) 円、沿う向きだけ、hinv：次数 ≥ 1.3（円では位相が界面に沿って回るので、平らな界面の 1 次より上がる、と見込む。確からしさは中の下）。
         外れた時の読み：向きに合った平均を使っても、曲がった界面で 1 次のまま。
    (K4) 円、両方、hinv：次数 ≤ 1.5。
    K2・K4 が当たりなら：面ごとに 1 つの密度の射影は、密度の跳びと、界面に沿う圧力の勾配が在る時、曲がった界面でも内部は 1 次（位置の次数の上限 2 より下）。
    K2 か K4 が外れて 1.7 以上なら：3 段目までの 1 次は、平らな界面と格子の位相の偶然で、曲がった界面には当てはまらない。

  4 段目の実行の記録（3f7bff3 の後。約 99 秒。値は N = 128・256〔H6〕、64・128・256〔K〕）
    (H6) 平らな界面：界面をセルの中で θh ずらす（密度比 1e3）。内部は、界面から 1/16 + h 以上（θ = 0 の界面で測る）
      hinv・沿う向きだけ、N = 128：θ ごとの内部の誤差 1.94e+00・2.27e+00・2.26e+00・2.13e+00・2.15e+00 ｜ θ で平均した場の内部の最大 1.96e+00
      hinv・沿う向きだけ、N = 256：θ ごとの内部の誤差 9.71e-01・1.15e+00・1.16e+00・1.13e+00・1.13e+00 ｜ θ で平均した場の内部の最大 9.82e-01
      geo・両方、N = 128：θ ごとの内部の誤差 7.89e-02・8.39e-02・7.39e-02・7.56e-02・8.59e-02 ｜ θ で平均した場の内部の最大 7.54e-02
      geo・両方、N = 256：θ ごとの内部の誤差 4.02e-02・4.28e-02・3.79e-02・3.84e-02・4.34e-02 ｜ θ で平均した場の内部の最大 3.83e-02
      hinv・tangent：θ ごとの次数 1.00・0.98・0.96・0.91・0.93、θ の間の最大 ÷ 最小（N = 256）1.19、平均の場の次数 0.99
      geo・both：θ ごとの次数 0.97・0.97・0.96・0.98・0.98、θ の間の最大 ÷ 最小（N = 256）1.14、平均の場の次数 0.98
    (K) 曲がった界面（円、半径 0.25、中心は格子とそろえない）：1 密度の射影の内部の誤差
      密度比 10、両方、geo（場の最大 2.40e-01）：内部 1/32：4.39e-03・1.18e-03・6.15e-04（次数 1.90・0.94） ｜ 1/16：1.15e-03・6.37e-04・3.27e-04（次数 0.85・0.96）
      密度比 10、両方、hinv（場の最大 2.40e-01）：内部 1/32：3.91e-03・2.19e-03・5.26e-04（次数 0.83・2.06） ｜ 1/16：2.00e-03・1.08e-03・3.67e-04（次数 0.88・1.56）
      密度比 10、法線の向きだけ、geo（場の最大 1.60e-01）：内部 1/32：2.51e-03・5.31e-04・2.25e-04（次数 2.24・1.24） ｜ 1/16：6.38e-04・1.72e-04・9.01e-05（次数 1.89・0.94）
      密度比 10、法線の向きだけ、hinv（場の最大 1.60e-01）：内部 1/32：2.60e-03・1.01e-03・3.87e-04（次数 1.36・1.39） ｜ 1/16：7.17e-04・3.43e-04・1.34e-04（次数 1.06・1.36）
      密度比 10、沿う向きだけ、geo（場の最大 1.50e+01）：内部 1/32：2.60e-01・7.06e-02・2.02e-02（次数 1.88・1.80） ｜ 1/16：2.60e-01・7.06e-02・2.02e-02（次数 1.88・1.80）
      密度比 10、沿う向きだけ、hinv（場の最大 1.50e+01）：内部 1/32：2.39e-01・6.08e-02・1.53e-02（次数 1.97・1.99） ｜ 1/16：2.39e-01・6.08e-02・1.53e-02（次数 1.97・1.99）
      密度比 1000、両方、geo（場の最大 2.64e-01）：内部 1/32：1.56e-02・5.86e-03・2.55e-03（次数 1.42・1.20） ｜ 1/16：7.00e-03・3.07e-03・1.41e-03（次数 1.19・1.13）
      密度比 1000、両方、hinv（場の最大 2.64e-01）：内部 1/32：8.91e-03・5.17e-03・2.89e-03（次数 0.79・0.84） ｜ 1/16：3.42e-03・2.21e-03・1.36e-03（次数 0.63・0.70）
      密度比 1000、法線の向きだけ、geo（場の最大 1.76e-01）：内部 1/32：1.03e-02・4.08e-03・1.41e-03（次数 1.34・1.53） ｜ 1/16：4.60e-03・1.75e-03・7.20e-04（次数 1.40・1.28）
      密度比 1000、法線の向きだけ、hinv（場の最大 1.76e-01）：内部 1/32：8.71e-03・3.57e-03・1.52e-03（次数 1.29・1.23） ｜ 1/16：2.13e-03・1.10e-03・6.88e-04（次数 0.95・0.68）
      密度比 1000、沿う向きだけ、geo（場の最大 1.50e+03）：内部 1/32：2.97e+01・8.69e+00・2.89e+00（次数 1.77・1.59） ｜ 1/16：2.97e+01・8.69e+00・2.83e+00（次数 1.77・1.62）
      密度比 1000、沿う向きだけ、hinv（場の最大 1.50e+03）：内部 1/32：2.39e+01・6.09e+00・1.54e+00（次数 1.97・1.99） ｜ 1/16：2.39e+01・6.09e+00・1.54e+00（次数 1.97・1.99）
    まとめ：(H6a) 外れ  (H6b) 当たり  (K1) 外れ  (K2) 当たり  (K3) 当たり  (K4) 当たり
    外れ・読めない行の中身
      (H6a) 外れ：hinv・沿う向きだけの 1 次は、θ に依らない（最大 ÷ 最小 1.19、θ ごとの次数 0.91〜1.00、平均の場の次数 0.99）。仮説 D（位相の偶然）は成り立たない。
      (K1) 外れ：円では、法線の向きだけの場でも、geo の次数は 1.53・1.28（密度比 1e3）、1.24・0.94（密度比 10）。平らな斜めの界面の 2.15（H4）は、円には当てはまらない。
      (K3) 線では当たり（1.99・1.99）だが、読めない：沿う向きだけの場の行は、内部の 1/32 と 1/16 の値が同じで、誤差は場の最大の約 0.1 %（密度比 10 でも 1e3 でも同じ割合）。
           外側に置いた山（軽い相の側、密度比倍の大きさ）の、普通の 2 次の打ち切りの誤差が占めていて、界面から来る分は、その下に隠れている。場の作りの不備（山の大きさを見積もらなかった）。
           言えるのは「hinv では、界面から来る分は、場の最大の 0.1 % 以下」「geo では、それを超える分が在る（次数 1.59・1.62）」まで。

5 段目（1 次の原因の確かめ。平らな斜めの界面、場は両方）
  仮説 E：切れた面の流束の正しい形は、辺の上の平均 λ β_h ∂p^h + (1 − λ) β_l ∂p^l で、相ごとの勾配は ∂p^h − ∂p^l = J（= [ρ] × (ρ⁻¹∂_n p) × 法線の成分）だけ違う。
    セルの中心の差 1 つ（Gφ = ℓ ∂p^h + (1 − ℓ) ∂p^l）に、面ごとの係数 1 つを掛ける形では、J の項 S = J [λ β_h (1 − ℓ) − (1 − λ) β_l ℓ] が表せない。これが内部の 1 次の原因。
  確かめ方：J を正しい解から取って S を入れた形（跳びの項つき）と、係数だけ辺の平均にして S を入れない形を比べる。
  道具の行 `--fifth-tools`
    (T12) λ・ℓ が [0, 1]、平均が 0.5（1e-10）。界面から 2h より遠い面で S = 0、帯の中では S が在る。
    (T13) 密度比 1：S = 0、内部の誤差が 2 段目の形と同じ（1e-12）。
    (T14) 通し（N = 64、値は出さない）、XI を元に戻している。
  道具の行の記録（見込みの固定より前。約 2 秒）
    (T12) 割合 λ・ℓ：範囲 [0, 1] True、平均 − 0.5 の最大 0.0e+00、界面から 2h より遠い面の S の最大 0.0e+00、帯の中の S の最大 4.76e+02  当たり
    (T13) 密度比 1：S の最大 0.0e+00、内部の誤差が 2 段目の形と同じ（差 2.2e-16・0.0e+00。次数 2.00）  当たり
    (T14) 通し（値は出さない）：有限 True、XI の戻し True  当たり

  5 段目（`--fifth`）の見込み（道具の記録のコミット 0235260 より後、実行より前に固定）
    読むのは、密度比 1e3、128 → 256 の組、内部の距離 1/32・1/16 の両方、θ = 0 と 0.4 の両方。密度比 10 と 64 → 128 は記録。
    (J1) 跳びの項つき：次数 ≥ 1.7。
         根拠：正しい解の点の値を入れると、切れた面の流束の食い違いは O(h)（勾配の、面の中での変化の分）で、帯の幅 h → 0 次のモーメントが O(h²) → 内部 2 次。
    (J2) 辺の平均の係数だけ（S なし）：次数 ≤ 1.4。
    (J3) 跳びの項つきの誤差が、N = 256 で、geo（2 段目の形）の 0.1 倍以下。
    J1・J2 が当たりなら：仮説 E が成り立つ（1 次の原因は、面の流束に跳びの項が無いこと。係数の平均の取り方ではない）。
    J1 が外れたら：E だけでは足りない（他の原因が残る）。
    確からしさは中くらい。

  5 段目の実行の記録（6d8e977 の後。約 9 秒。値は N = 64・128・256）
    (J) 平らな斜めの界面、場は両方：面の流束に跳びの項を入れた形（跳びの大きさは正しい解から）と、入れない形
      密度比 10、跳びの項つき、θ = 0.0：内部 1/32：6.27e-03・1.55e-03・3.92e-04（次数 2.01・1.99） ｜ 1/16：4.88e-03・1.24e-03・3.12e-04（次数 1.98・1.99）
      密度比 10、跳びの項つき、θ = 0.4：内部 1/32：9.11e-03・2.42e-03・6.29e-04（次数 1.92・1.94） ｜ 1/16：7.63e-03・1.97e-03・4.96e-04（次数 1.96・1.99）
      密度比 10、辺の平均の係数だけ、θ = 0.0：内部 1/32：2.28e-02・8.11e-03・4.00e-03（次数 1.49・1.02） ｜ 1/16：1.42e-02・7.05e-03・3.52e-03（次数 1.01・1.00）
      密度比 10、辺の平均の係数だけ、θ = 0.4：内部 1/32：4.62e-02・2.33e-02・1.18e-02（次数 0.99・0.97） ｜ 1/16：3.97e-02・2.05e-02・1.04e-02（次数 0.96・0.98）
      密度比 1000、跳びの項つき、θ = 0.0：内部 1/32：6.94e-01・1.66e-01・4.19e-02（次数 2.06・1.99） ｜ 1/16：4.68e-01・1.18e-01・2.97e-02（次数 1.99・1.99）
      密度比 1000、跳びの項つき、θ = 0.4：内部 1/32：7.40e-01・1.89e-01・4.97e-02（次数 1.97・1.93） ｜ 1/16：5.49e-01・1.39e-01・3.50e-02（次数 1.98・1.99）
      密度比 1000、辺の平均の係数だけ、θ = 0.0：内部 1/32：3.96e-02・1.46e-02・7.22e-03（次数 1.44・1.01） ｜ 1/16：2.56e-02・1.28e-02・6.38e-03（次数 1.00・1.00）
      密度比 1000、辺の平均の係数だけ、θ = 0.4：内部 1/32：9.44e-02・4.78e-02・2.41e-02（次数 0.98・0.98） ｜ 1/16：8.25e-02・4.19e-02・2.11e-02（次数 0.98・0.99）
      比べる値：geo（2 段目の形）、密度比 1e3、N = 256：6.06e-02・4.17e-02
    まとめ：(J1) 当たり  (J2) 当たり  (J3) 外れ
    (J3) の外れの中身：跳びの項つきの誤差は 2 次だが、係数が密度比にほぼ比例して大きい（N = 256、1/16：密度比 10 で 3.12e-04・4.96e-04、1e3 で 2.97e-02・3.50e-02）。
         密度比 1e3 では、N = 256 で geo（1 次、4.17e-02）の 0.7〜0.8 倍。「0.1 倍以下」の見込みは外れ（係数の密度比への依り方を見積もらなかった）。

6 段目（順 28 の (c)：跳びの条件を課す射影を、答えを使わずに作る。平らな斜めの界面と円）
  セルの 4 つの角（四半分のセル）ごとに、その角に接する x の面の差・y の面の差から、界面の法線の流束 F_n と沿う向きの勾配 T を解き、面の流束を作る（式はコードの頭の注）。
  形 3 つ：exact（面の辺の上の平均に厳密。対称でない）、var（角のエネルギー (1/2)(ρ̄_a F_n² + β̄_a T²) の微分。対称・半正定値）、area（面積の割合だけのテンソル。対称）。
  界面の幾何（法線、線分の上の割合、辺の上の割合、面積の割合）は、厳密な値を入れる（位置の誤差は入れない）。
  道具の行 `--sixth-tools`
    (T15) 密度比 1：3 つの形とも、面ごとに係数 1 つの形と同じ答え（1e-10。平面・円）。
    (T16) 区分的に 1 次の解（F_n・T が定数、密度比 1e3）の点の値を入れると、exact の面の流束が、正しい値 n F_n + β̄_λ s T に一致（1e-9）。area は一致しない（> 1e-3）。
    (T17) var・area は対称（1e-12）で、−L の 2 次形式が非負。exact は対称でない。
    (T18) 通し（N = 64、値は出さない）。
  道具の行の記録（見込みの固定より前。約 4 秒）
    (T15) 密度比 1：テンソルの形 3 つ（平面・円）と、面ごとに係数 1 つの形の、内部の誤差の差の最大 1.6e-15  当たり
    (T16) 区分的に 1 次の解（密度比 1e3、斜めの界面）：面の流束の、正しい値との差の最大：exact 1.9e-11、var 1.7e+02、area 8.6e+01  当たり
    (T17) 対称からのずれ（相対）：exact 1.5e-01、var 2.3e-17、area 2.8e-17。−L の 2 次形式の最小（乱数 5 本）：var 3.28e+10、area 3.14e+10  当たり
    (T18) 通し（値は出さない）：有限 True、XI の戻し True  当たり

  6 段目（`--sixth`）の見込み（道具の記録のコミット 6717985 より後、実行より前に固定）
    読むのは、密度比 1e3、128 → 256 の組、内部の距離 1/32・1/16 の両方。平面は θ = 0 と 0.4 の両方。密度比 10 と 64 → 128 は記録。
    (M1) exact、平面：次数 ≥ 1.7。根拠：区分的に 1 次の解に厳密（T16）なので、帯の流束の食い違いは O(h)、0 次のモーメントは O(h²)。確からしさは中の上。
    (M2) var、平面：次数 ≥ 1.7。根拠：角のエネルギーが、区分的に 1 次の解のエネルギーに一致する（面ごとの流束は辺の平均と違うが、変分の形の整合で足りる、と見込む）。確からしさは中の下。
    (M3) area、平面：次数 ≤ 1.5。根拠：勾配から (F_n, T) を解く所に、線分の上の割合が要る（design/319 の「セルの体積率の平均からは作れない」と同じ事情）。確からしさは中。
    (M4) exact、円：次数 ≥ 1.6。
    (M5) var、円：次数 ≥ 1.6。
    読み：M1 が当たり → 答えを使わない形で、1 次の上限は除ける。M2 も当たり → 対称（エネルギーの射影の形を保つ）な作りが在る。
          M1 が当たりで M2 が外れ → 2 次には、帯で対称でない作用素が要る（エネルギーの減る射影の形と両立しない）。M1 が外れ → 角ごとの作りに、まだ欠けが在る。
"""

from __future__ import annotations

import importlib.util
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("mt", os.path.join(_here, "482_23_moment_targets.py"))
MT = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(MT)
A_, B_, XI, NORM, DELTAS = MT.A_, MT.B_, MT.XI, MT.NORM, MT.DELTAS
GX, GW = np.polynomial.legendre.leggauss(8)
GX, GW = 0.5 * (GX + 1.0), 0.5 * GW                              # [0, 1] の 8 点の Gauss


# ----------------------------------------------------------- 密度 -----------------------------------------------------------
def dual_corners(n):
    h = 1.0 / n
    i = np.arange(n)
    X, Y = np.meshgrid(i * h, i * h, indexing="ij")
    return (X - 0.5 * h, Y), (X, Y - 0.5 * h)                    # u の面・v の面の双対のセルの左下


def heavy_fraction(n, shift_fun=None):
    """面の双対のセルの中の、重い相の面積の割合。shift_fun(w)：界面の、法線の向きの外向きのずれ（物理の距離）。"""
    h = 1.0 / n
    out = []
    for x0, y0 in dual_corners(n):
        z0 = A_ * x0 + B_ * y0
        zf = z0 - np.floor(z0)
        sh = 0.0 if shift_fun is None else shift_fun(x0 + 0.5 * h, y0 + 0.5 * h) * NORM
        frac = np.zeros_like(z0)
        for m in (-1, 0, 1, 2):
            frac += MT._area_below(XI[1] + sh + m - zf, A_ * h, B_ * h) - MT._area_below(XI[0] - sh + m - zf, A_ * h, B_ * h)
        out.append(frac)
    return out


def dens(n, ratio, kind="geo", shift_fun=None):
    if kind == "stair":
        return MT.density(n, ratio)
    fr = heavy_fraction(n, shift_fun)
    if kind == "geo":
        return [1.0 / ratio + (1.0 - 1.0 / ratio) * f for f in fr]
    return [1.0 / (f + (1.0 - f) * ratio) for f in fr]            # hinv：1/ρ の算術平均


# ----------------------------------------------------------- (H) の正しい解 -----------------------------------------------------------
def _rho(z, ratio):
    z = np.mod(z, 1.0)
    return np.where((z >= XI[0]) & (z < XI[1]), 1.0, 1.0 / ratio)


def _q0(ratio):
    """∫_0^1 ρ (cos 2πz + q0) dz = 0 となる q0。"""
    s = lambda t: np.sin(2 * np.pi * t) / (2 * np.pi)            # noqa: E731
    i_h = s(XI[1]) - s(XI[0])
    i_l = -i_h
    m_h, m_l = XI[1] - XI[0], 1.0 - (XI[1] - XI[0])
    return -(i_h + i_l / ratio) / (m_h + m_l / ratio)


def _Q(z, ratio):
    """Q(z) = ∫_0^z ρ (cos 2πt + q0) dt（周期）。"""
    q0 = _q0(ratio)
    P = lambda t: np.sin(2 * np.pi * t) / (2 * np.pi) + q0 * t   # noqa: E731
    z = np.mod(z, 1.0)
    out = (P(np.minimum(z, XI[0])) - P(0.0)) / ratio
    out += P(np.clip(z, XI[0], XI[1])) - P(XI[0])
    out += (P(np.maximum(z, XI[1])) - P(XI[1])) / ratio
    return out


MODE = "both"                                                    # 圧力の場の形：both／normal（g ≡ 1：法線の向きだけ）／tangent（Q ≡ 1：沿う向きだけ）


def grad_over_rho(x, y, ratio):
    """ρ⁻¹∇p、p = g(w) Q(z)、g = 1 + 0.5 sin 2πw。"""
    z, w = A_ * x + B_ * y, -B_ * x + A_ * y
    g, dg = 1.0 + 0.5 * np.sin(2 * np.pi * w), np.pi * np.cos(2 * np.pi * w)
    rho = _rho(z, ratio)
    qz = np.cos(2 * np.pi * z) + _q0(ratio)                      # ρ⁻¹ Q′
    Qr = _Q(z, ratio) / rho
    if MODE == "normal":
        g, dg = np.ones_like(z), np.zeros_like(z)
    elif MODE == "tangent":
        qz, Qr = np.zeros_like(z), 1.0 / rho
    return dg * Qr * (-B_) + g * qz * A_, dg * Qr * A_ + g * qz * B_


def face_avg_F(n, ratio):
    """ρ⁻¹∇p の、面の辺の上の平均（界面の横切る点で辺を 2 つに分けて Gauss）。"""
    h = 1.0 / n
    i = np.arange(n)
    X, Y = np.meshgrid(i * h, i * h, indexing="ij")
    out = []
    for comp, L, (dx, dy) in ((0, B_ * h, (0.0, 1.0)), (1, A_ * h, (1.0, 0.0))):
        z0 = A_ * X + B_ * Y
        zf = z0 - np.floor(z0)
        levels = np.array([XI[0], XI[1], XI[0] + 1.0, XI[1] + 1.0])
        nxt = np.min(np.where(levels[None, None, :] > zf[:, :, None] + 1e-15, levels[None, None, :], np.inf), axis=2)
        t1 = np.clip((nxt - zf) / L, 0.0, 1.0)
        acc = np.zeros_like(z0)
        for (ta, tb) in ((np.zeros_like(t1), t1), (t1, np.ones_like(t1))):
            for gx, gw in zip(GX, GW):
                t = ta + (tb - ta) * gx
                val = grad_over_rho(X + dx * h * t, Y + dy * h * t, ratio)[comp]
                acc += gw * (tb - ta) * val
        out.append(acc)
    return out


def base_error(n, ratio, kind, mode="both"):
    global MODE
    MODE = mode
    ut, vt = MT.true_field(n)
    Fu, Fv = face_avg_F(n, ratio)
    ru, rv = dens(n, ratio, kind)
    MODE = "both"
    pu, pv = MT.project_rho(ut + Fu, vt + Fv, ru, rv)
    du, dv = MT.dist_phys(n)
    return [float(max(np.abs(pu - ut)[du >= d].max(), np.abs(pv - vt)[dv >= d].max())) for d in DELTAS]


# ----------------------------------------------------------- (G) 位置のずれ -----------------------------------------------------------
def test_field(n):
    h = 1.0 / n
    ut, vt = MT.true_field(n)
    i = np.arange(n)
    X, Y = np.meshgrid((i + 0.5) * h, (i + 0.5) * h, indexing="ij")
    phi = np.cos(2 * np.pi * X) * np.sin(2 * np.pi * Y) + 0.5 * np.sin(4 * np.pi * (X + Y))
    return ut + (phi - np.roll(phi, 1, 0)) / h, vt + (phi - np.roll(phi, 1, 1)) / h


def _col(x, h):
    return np.round(x / h * 2.0).astype(int) // 2                 # 双対のセルの中心の x → 列の番号（u の面・v の面とも）


def shift_fun(n, form):
    h = 1.0 / n
    if form in ("alt", "alt-", "half"):
        amp = {"alt": 8.0, "alt-": -8.0, "half": 4.0}[form] * h * h
        return lambda x, y: amp * np.where(_col(x, h) % 2 == 0, 1.0, -1.0)
    if form == "rand":                                           # 列ごとの符号を乱数で（＋と−は同じ数。種は n で固定）
        sg = np.random.default_rng(1000 + n).permutation(np.repeat([1.0, -1.0], n // 2))
        return lambda x, y: 8.0 * h * h * sg[_col(x, h) % n]
    m = int(form)
    return lambda x, y: 8.0 * h * h * (64.0 * h) ** (m - 2) * (1.0 + 0.5 * np.cos(2 * np.pi * (-B_ * x + A_ * y)))


def shift_diff(n, form, ratio=1e3):
    us, vs = test_field(n)
    p0 = MT.project_rho(us, vs, *dens(n, ratio, "geo"))
    p1 = MT.project_rho(us, vs, *dens(n, ratio, "geo", shift_fun(n, form)))
    du, dv = MT.dist_phys(n)
    return [float(max(np.abs(p0[0] - p1[0])[du >= d].max(), np.abs(p0[1] - p1[1])[dv >= d].max())) for d in DELTAS]


def shift_fields(n, form, ratio=1e3):
    """ずれた密度での射影 − ずれない密度での射影（u・v の面）と、界面からの距離。"""
    us, vs = test_field(n)
    p0 = MT.project_rho(us, vs, *dens(n, ratio, "geo"))
    p1 = MT.project_rho(us, vs, *dens(n, ratio, "geo", shift_fun(n, form)))
    return (p1[0] - p0[0], p1[1] - p0[1]), MT.dist_phys(n)


def _imax(f, dist, d):
    return float(max(np.abs(f[0])[dist[0] >= d].max(), np.abs(f[1])[dist[1] >= d].max()))


def tools3():
    """3 段目の道具の行。"""
    global MODE
    ok = {}
    n = 128
    res = {}
    for mode in ("normal", "tangent"):
        MODE = mode
        Fu, Fv = face_avg_F(n, 1e3)
        MODE = "both"
        dsum = float(abs((np.roll(Fu, -1, 0) - Fu + np.roll(Fv, -1, 1) - Fv).sum()) / np.abs(Fu).sum())
        e = {k: [base_error(m, 1.0, k, mode)[1] for m in (128, 256)] for k in ("geo", "hinv")}
        res[mode] = (dsum, abs(e["geo"][0] - e["hinv"][0]), float(np.log2(e["geo"][0] / e["geo"][1])))
    ok["T4"] = all(r[0] <= 1e-12 and r[1] <= 1e-12 and 1.8 <= r[2] <= 2.2 for r in res.values())
    print("(T4) 場の形 normal・tangent：発散の和（相対）%.1e・%.1e、密度比 1 での geo と hinv の差 %.1e・%.1e、内部の次数 %.2f・%.2f  %s" % (
        res["normal"][0], res["tangent"][0], res["normal"][1], res["tangent"][1], res["normal"][2], res["tangent"][2], "当たり" if ok["T4"] else "外れ"))
    f0 = heavy_fraction(n)
    dev = {}
    for form in ("alt", "alt-", "half", "rand"):
        f1 = heavy_fraction(n, shift_fun(n, form))
        dev[form] = float(abs(0.5 * (f1[0].mean() + f1[1].mean()) - 0.5 * (f0[0].mean() + f0[1].mean())))
    fa, fb = heavy_fraction(n, shift_fun(n, "alt")), heavy_fraction(n, shift_fun(n, "alt-"))
    anti = float(np.abs((fa[0] - f0[0]) + (fb[0] - f0[0])).max() / np.abs(fa[0] - f0[0]).max())
    ok["T5"] = max(dev.values()) <= 1e-6 and anti <= 0.2
    print("(T5) 平均 0 のずれ：重い相の割合の平均の変化 %s、alt と alt- の割合の変化の和（相対、最大）%.2e  %s" % (
        "・".join("%s %.1e" % kv for kv in dev.items()), anti, "当たり" if ok["T5"] else "外れ"))
    fin = all(np.isfinite(_imax(*shift_fields(64, f), DELTAS[0])) for f in ("alt-", "half", "rand")) and all(
        np.isfinite(base_error(64, 1e3, k, m)).all() for k in ("geo", "hinv") for m in ("normal", "tangent"))
    ok["T6"] = bool(fin)
    print("(T6) 通し（値は出さない）：有限 %s  %s" % (fin, "当たり" if ok["T6"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in ok.items()))


def third():
    ns = (64, 128, 256)
    hit = {}
    print("(G3〜G5) 格子の尺度のずれの、原因の切り分け（密度比 1e3、幾何の密度）")
    rec = {}
    for n in ns[1:]:
        (dp, dist), (dm, _), (dh, _), (dr, _), (d2, _) = (shift_fields(n, f) for f in ("alt", "alt-", "half", "rand", "2"))
        odd = (0.5 * (dp[0] - dm[0]), 0.5 * (dp[1] - dm[1]))
        even = (0.5 * (dp[0] + dm[0]), 0.5 * (dp[1] + dm[1]))
        rec[n] = [[_imax(f, dist, d) for d in DELTAS] for f in (dp, odd, even, dh, dr, d2)]
        r = rec[n]
        print("  N = %d：内部 1/32・1/16 ｜ alt %.2e・%.2e ｜ 奇の部分 %.2e・%.2e ｜ 偶の部分 %.2e・%.2e ｜ 半分の振幅 %.2e・%.2e ｜ 乱数の符号 %.2e・%.2e ｜ 滑らか 2 次 %.2e・%.2e" % (
            n, *r[0], *r[1], *r[2], *r[3], *r[4], *r[5]), flush=True)
    r = np.array(rec[256])
    hit["G3"] = bool((r[1] >= 0.8 * r[0]).all() and (r[2] <= 0.35 * r[0]).all())
    hit["G4"] = bool(((r[3] / r[0] >= 0.4) & (r[3] / r[0] <= 0.6)).all())
    hit["G5"] = bool((r[4] <= 0.25 * r[5]).all())
    print("       N = 256 の比：奇／alt %.2f・%.2f、偶／alt %.2f・%.2f、半分／alt %.2f・%.2f、乱数／滑らか 2 次 %.2f・%.2f" % (*(r[1] / r[0]), *(r[2] / r[0]), *(r[3] / r[0]), *(r[4] / r[5])))
    print("(H4・H5) 圧力の場の形を分けた、1 密度の射影の内部の誤差（密度比 1e3）")
    ho = {}
    for mode in ("normal", "tangent"):
        for kind in ("geo", "hinv"):
            vals = np.array([base_error(n, 1e3, kind, mode) for n in ns])
            o = np.log2(vals[:-1] / vals[1:])
            ho[(mode, kind)] = o[-1]
            print("  %s、%s：内部 1/32：%s（次数 %s） ｜ 1/16：%s（次数 %s）" % (
                {"normal": "法線の向きだけ", "tangent": "沿う向きだけ"}[mode], kind, "・".join("%.2e" % x for x in vals[:, 0]), "・".join("%.2f" % x for x in o[:, 0]),
                "・".join("%.2e" % x for x in vals[:, 1]), "・".join("%.2f" % x for x in o[:, 1])), flush=True)
    hit["H4"] = bool((ho[("normal", "geo")] >= 1.7).all() and (ho[("normal", "hinv")] <= 1.4).all())
    hit["H5"] = bool((ho[("tangent", "hinv")] >= 1.7).all() and (ho[("tangent", "geo")] <= 1.4).all())
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in hit.items()))


# ----------------------------------------------------------- 4 段目：位相をずらす対照（平らな界面） -----------------------------------------------------------
def set_xi(lo, hi):
    global XI
    XI = (lo, hi)
    MT.XI = XI


def plane_error_field(n, ratio, kind, mode, theta):
    """界面を z の向きに θh ずらした配置での、射影の誤差の場（= F の射影。正しい答えは 0）と、界面からの距離。"""
    global MODE
    h = 1.0 / n
    set_xi(0.25 + theta * h, 0.75 + theta * h)
    try:
        MODE = mode
        Fu, Fv = face_avg_F(n, ratio)
        MODE = "both"
        ru, rv = dens(n, ratio, kind)
        pu, pv = MT.project_rho(Fu, Fv, ru, rv)
        dist = MT.dist_phys(n)
    finally:
        MODE = "both"
        set_xi(0.25, 0.75)
    return (pu, pv), dist


# ----------------------------------------------------------- 4 段目：曲がった界面（円） -----------------------------------------------------------
CX, CY, RC = 0.5 + 0.0137, 0.5 - 0.0071, 0.25                     # 円の中心（格子とそろえない）・半径。重い相は内側
R0, R1 = 0.1, 0.4                                                # 圧力の場の台
GX16, GW16 = np.polynomial.legendre.leggauss(16)
GX16, GW16 = 0.5 * (GX16 + 1.0), 0.5 * GW16
CMODE = "both"
NG = 8
_SSTAR = {}


def _bump(sig):
    return np.where((sig > 0.0) & (sig < 1.0), np.sin(np.pi * np.clip(sig, 0.0, 1.0)) ** 4, 0.0)


def _cq(r, ratio):
    """q(r) = ρ⁻¹ Q′。both／normal：台 [R0, R1] の 1 山（∫ρq = 0 に合わせる）。tangent：界面の両側に離した 2 山（界面では q = 0）。"""
    if CMODE == "tangent":
        return _bump((r - R0) / 0.1) - ratio * _bump((r - 0.3) / 0.1)
    sg = (r - R0) / (R1 - R0)
    if ratio not in _SSTAR:
        num = den = 0.0
        for a, b, w in ((R0, RC, 1.0), (RC, R1, 1.0 / ratio)):
            rr = a + (b - a) * GX16
            ss = (rr - R0) / (R1 - R0)
            num += w * (b - a) * float((GW16 * _bump(ss) * ss).sum())
            den += w * (b - a) * float((GW16 * _bump(ss)).sum())
        _SSTAR[ratio] = num / den
    return _bump(sg) * (sg - _SSTAR[ratio])


def _cQ(r, ratio):
    """Q(r) = ∫_{R0}^{r} ρ q。区間ごとの 16 点の Gauss。"""
    r = np.clip(r, R0, R1)
    out = np.zeros_like(r)
    for a, b in ((R0, 0.2), (0.2, RC), (RC, 0.3), (0.3, R1)):
        w = 1.0 if b <= RC else 1.0 / ratio
        top = np.clip(r, a, b)
        acc = np.zeros_like(r)
        for gx, gw in zip(GX16, GW16):
            acc += gw * _cq(a + (top - a) * gx, ratio)
        out += w * (top - a) * acc
    return out


def circle_F(x, y, ratio):
    """ρ⁻¹∇p、p = g(θ) Q(r)、g = 1 + 0.5 cos 2θ。"""
    dx, dy = x - CX, y - CY
    r = np.maximum(np.hypot(dx, dy), 1e-12)
    rho = np.where(r < RC, 1.0, 1.0 / ratio)
    c2, s2 = (dx * dx - dy * dy) / r**2, 2.0 * dx * dy / r**2
    g, dg = 1.0 + 0.5 * c2, -s2
    if CMODE == "normal":
        g, dg = np.ones_like(r), np.zeros_like(r)
    fr = g * _cq(r, ratio)
    ft = dg * _cQ(r, ratio) / (rho * r)
    return (fr * dx - ft * dy) / r, (fr * dy + ft * dx) / r


def circle_face_F(n, ratio):
    """ρ⁻¹∇p の、面の辺の上の平均（円を横切る点で辺を分けて Gauss）。"""
    h = 1.0 / n
    gx_, gw_ = (GX, GW) if NG == 8 else (GX16, GW16)
    i = np.arange(n)
    X, Y = np.meshgrid(i * h, i * h, indexing="ij")
    out = []
    for comp in (0, 1):
        if comp == 0:                                            # u の面：x = X、y ∈ [Y, Y + h]
            D, s0, c0 = RC**2 - (X - CX) ** 2, Y, CY
        else:                                                    # v の面：y = Y、x ∈ [X, X + h]
            D, s0, c0 = RC**2 - (Y - CY) ** 2, X, CX
        rt = np.sqrt(np.maximum(D, 0.0))
        t1 = np.where(D > 0.0, np.clip((c0 - rt - s0) / h, 0.0, 1.0), 0.0)
        t2 = np.where(D > 0.0, np.clip((c0 + rt - s0) / h, 0.0, 1.0), 0.0)
        acc = np.zeros_like(X)
        for ta, tb in ((np.zeros_like(t1), t1), (t1, t2), (t2, np.ones_like(t1))):
            for gx, gw in zip(gx_, gw_):
                t = ta + (tb - ta) * gx
                xx, yy = (X, Y + h * t) if comp == 0 else (X + h * t, Y)
                acc += gw * (tb - ta) * circle_F(xx, yy, ratio)[comp]
        out.append(acc)
    return out


def _G(t):
    t = np.clip(t, -RC, RC)
    return 0.5 * (t * np.sqrt(RC * RC - t * t) + RC * RC * np.arcsin(t / RC))


def circle_area(x0, y0, wx, wy):
    """長方形 [x0, x0 + wx] × [y0, y0 + wy] と、円の内側の、重なりの面積（厳密な積分）。"""
    x1, y1 = x0 + wx, y0 + wy
    cand = [x0, x1, CX - RC + 0.0 * x0, CX + RC + 0.0 * x0]
    for yy in (y0, y1):
        d = RC * RC - (yy - CY) ** 2
        rt = np.sqrt(np.maximum(d, 0.0))
        cand += [np.where(d > 0.0, CX - rt, x0), np.where(d > 0.0, CX + rt, x0)]
    xs = np.sort(np.clip(np.stack(cand, axis=-1), x0[..., None], x1[..., None]), axis=-1)
    area = np.zeros_like(x0)
    for k in range(xs.shape[-1] - 1):
        a, b = xs[..., k], xs[..., k + 1]
        tm = 0.5 * (a + b) - CX
        sm = np.sqrt(np.maximum(RC * RC - tm * tm, 0.0))
        top, bot = CY + sm, CY - sm
        dG = _G(b - CX) - _G(a - CX)
        tp = np.where(top >= y1, y1 * (b - a), CY * (b - a) + dG)
        bp = np.where(bot <= y0, y0 * (b - a), CY * (b - a) - dG)
        live = (np.abs(tm) < RC) & (top > y0) & (bot < y1) & (b > a)
        area += np.where(live, tp - bp, 0.0)
    return area


def circle_fraction(n):
    h = 1.0 / n
    return [circle_area(x0, y0, h + 0.0 * x0, h + 0.0 * x0) / h**2 for x0, y0 in dual_corners(n)]


def circle_dist(n):
    h = 1.0 / n
    i = np.arange(n)
    X, Y = np.meshgrid(i * h, i * h, indexing="ij")
    return [np.abs(np.hypot(X - CX, Y + 0.5 * h - CY) - RC), np.abs(np.hypot(X + 0.5 * h - CX, Y - CY) - RC)]


def circle_error(n, ratio, kind, mode):
    global CMODE
    CMODE = mode
    try:
        Fu, Fv = circle_face_F(n, ratio)
    finally:
        CMODE = "both"
    fr = circle_fraction(n)
    if kind == "geo":
        ru, rv = [1.0 / ratio + (1.0 - 1.0 / ratio) * f for f in fr]
    else:
        ru, rv = [1.0 / (f + (1.0 - f) * ratio) for f in fr]
    pu, pv = MT.project_rho(Fu, Fv, ru, rv)
    dist = circle_dist(n)
    return [_imax((pu, pv), dist, d) for d in DELTAS], float(max(np.abs(Fu).max(), np.abs(Fv).max()))


def tools4():
    """4 段目の道具の行。"""
    global NG, CMODE
    ok = {}
    n = 128
    h = 1.0 / n
    fr = circle_fraction(n)
    tot = [float(f.sum() * h * h) for f in fr]
    j = int(np.argmin(np.abs(fr[0] - 0.37)))
    iu, ju = np.unravel_index(j, fr[0].shape)
    sub = (np.arange(600) + 0.5) / 600.0
    xs, ys = np.meshgrid((iu - 0.5 + sub) * h, (ju + sub) * h, indexing="ij")
    brute = float((np.hypot(xs - CX, ys - CY) < RC).mean())
    rng_ok = float(min(fr[0].min(), fr[1].min())) >= -1e-13 and float(max(fr[0].max(), fr[1].max())) <= 1.0 + 1e-13
    ok["T7"] = max(abs(t - np.pi * RC**2) for t in tot) <= 1e-12 and abs(brute - fr[0][iu, ju]) <= 5e-3 and rng_ok
    print("(T7) 円と双対のセルの面積：全ての和 − πR² = %.1e・%.1e、切れたセル 1 つの割合 %.5f（600² 点の数え上げ %.5f）、範囲 [0, 1] %s  %s" % (
        tot[0] - np.pi * RC**2, tot[1] - np.pi * RC**2, fr[0][iu, ju], brute, rng_ok, "当たり" if ok["T7"] else "外れ"))
    res = {}
    for mode in ("both", "tangent"):
        CMODE = mode
        NG = 8
        a = circle_face_F(n, 1e3)
        NG = 16
        b = circle_face_F(n, 1e3)
        NG = 8
        qend = float(abs(_cQ(np.array([R1]), 1e3)[0]) / abs(_cQ(np.array([RC]), 1e3)[0]))
        dsum = float(abs((np.roll(a[0], -1, 0) - a[0] + np.roll(a[1], -1, 1) - a[1]).sum()) / np.abs(a[0]).sum())
        near = [d_ < 2.0 * h for d_ in circle_dist(n)]
        dn = float(max(np.abs(a[c] - b[c])[near[c]].max() for c in (0, 1)) / np.abs(a[0]).max())
        res[mode] = (float(max(np.abs(a[0] - b[0]).max(), np.abs(a[1] - b[1]).max()) / np.abs(a[0]).max()), qend, dsum, dn)
    CMODE = "both"
    ok["T8"] = all(r[0] <= 1e-7 and r[1] <= 1e-12 and r[2] <= 1e-12 and r[3] <= 1e-12 for r in res.values())
    print("(T8) 円の場（both・tangent）：辺の平均の 8 点と 16 点の差（相対）全体 %.1e・%.1e、界面から 2h 以内 %.1e・%.1e、Q(R1)/Q(R) %.1e・%.1e、発散の和（相対）%.1e・%.1e  %s" % (
        res["both"][0], res["tangent"][0], res["both"][3], res["tangent"][3], res["both"][1], res["tangent"][1], res["both"][2], res["tangent"][2], "当たり" if ok["T8"] else "外れ"))
    od = {}
    for mode in ("both", "tangent"):
        e = {k: [circle_error(m, 1.0, k, mode)[0][1] for m in (128, 256)] for k in ("geo", "hinv")}
        od[mode] = (abs(e["geo"][0] - e["hinv"][0]), float(np.log2(e["geo"][0] / e["geo"][1])))
    ok["T9"] = all(v[0] <= 1e-12 and 1.8 <= v[1] <= 2.2 for v in od.values())
    print("(T9) 円、密度比 1：geo と hinv の差 %.1e・%.1e、内部の次数（128 → 256）%.2f・%.2f  %s" % (od["both"][0], od["tangent"][0], od["both"][1], od["tangent"][1], "当たり" if ok["T9"] else "外れ"))
    f0 = heavy_fraction(n)
    set_xi(0.25 + 0.3 * h, 0.75 + 0.3 * h)
    f1 = heavy_fraction(n)
    set_xi(0.25, 0.75)
    e1 = [_imax(*plane_error_field(m, 1.0, "geo", "both", 0.3), DELTAS[1]) for m in (128, 256)]
    back = XI == (0.25, 0.75) and MT.XI == (0.25, 0.75)
    o1 = float(np.log2(e1[0] / e1[1]))
    ok["T10"] = abs(0.5 * (f1[0].mean() + f1[1].mean()) - 0.5) <= 1e-10 and float(np.abs(f1[0] - f0[0]).max()) > 1e-3 and 1.8 <= o1 <= 2.2 and back
    print("(T10) 位相をずらす（θ = 0.3）：重い相の割合の平均 − 0.5 = %.1e、割合の変化の最大 %.3f、密度比 1 の内部の次数 %.2f、XI の戻し %s  %s" % (
        0.5 * (f1[0].mean() + f1[1].mean()) - 0.5, float(np.abs(f1[0] - f0[0]).max()), o1, back, "当たり" if ok["T10"] else "外れ"))
    fin = all(np.isfinite(circle_error(64, 1e3, k, m)[0]).all() for k in ("geo", "hinv") for m in ("both", "normal", "tangent")) and all(
        np.isfinite(_imax(*plane_error_field(64, 1e3, k, m, 0.4), DELTAS[0])) for k, m in (("hinv", "tangent"), ("geo", "both")))
    ok["T11"] = bool(fin)
    print("(T11) 通し（値は出さない）：有限 %s  %s" % (fin, "当たり" if ok["T11"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in ok.items()))


THETAS = (0.0, 0.2, 0.4, 0.6, 0.8)


def fourth():
    hit = {}
    print("(H6) 平らな界面：界面をセルの中で θh ずらす（密度比 1e3）。内部は、界面から 1/16 + h 以上（θ = 0 の界面で測る）")
    rec = {}
    for kind, mode in (("hinv", "tangent"), ("geo", "both")):
        for n in (128, 256):
            fields = []
            for th in THETAS:
                f, dist = plane_error_field(n, 1e3, kind, mode, th)
                fields.append(f)
            dist0 = MT.dist_phys(n)
            d = DELTAS[1] + 1.0 / n
            each = [_imax(f, dist0, d) for f in fields]
            mean = (sum(f[0] for f in fields) / len(fields), sum(f[1] for f in fields) / len(fields))
            rec[(kind, mode, n)] = (each, _imax(mean, dist0, d))
            print("  %s・%s、N = %d：θ ごとの内部の誤差 %s ｜ θ で平均した場の内部の最大 %.2e" % (kind, {"tangent": "沿う向きだけ", "both": "両方"}[mode], n, "・".join("%.2e" % x for x in each), rec[(kind, mode, n)][1]), flush=True)
    sp = {k: max(rec[k + (256,)][0]) / min(rec[k + (256,)][0]) for k in (("hinv", "tangent"), ("geo", "both"))}
    om = {k: float(np.log2(rec[k + (128,)][1] / rec[k + (256,)][1])) for k in sp}
    oe = {k: [float(np.log2(a / b)) for a, b in zip(rec[k + (128,)][0], rec[k + (256,)][0])] for k in sp}
    for k in sp:
        print("  %s・%s：θ ごとの次数 %s、θ の間の最大 ÷ 最小（N = 256）%.2f、平均の場の次数 %.2f" % (k[0], k[1], "・".join("%.2f" % x for x in oe[k]), sp[k], om[k]))
    hit["H6a"] = bool(sp[("hinv", "tangent")] >= 3.0 and om[("hinv", "tangent")] >= 1.6)
    hit["H6b"] = bool(sp[("geo", "both")] <= 2.0 and om[("geo", "both")] <= 1.4)
    print("(K) 曲がった界面（円、半径 0.25、中心は格子とそろえない）：1 密度の射影の内部の誤差")
    ko = {}
    for ratio in (10.0, 1e3):
        for mode in ("both", "normal", "tangent"):
            for kind in ("geo", "hinv"):
                got = [circle_error(n, ratio, kind, mode) for n in (64, 128, 256)]
                vals = np.array([g_[0] for g_ in got])
                o = np.log2(vals[:-1] / vals[1:])
                ko[(ratio, mode, kind)] = o[-1]
                print("  密度比 %g、%s、%s（場の最大 %.2e）：内部 1/32：%s（次数 %s） ｜ 1/16：%s（次数 %s）" % (
                    ratio, {"both": "両方", "normal": "法線の向きだけ", "tangent": "沿う向きだけ"}[mode], kind, got[-1][1], "・".join("%.2e" % x for x in vals[:, 0]), "・".join("%.2f" % x for x in o[:, 0]),
                    "・".join("%.2e" % x for x in vals[:, 1]), "・".join("%.2f" % x for x in o[:, 1])), flush=True)
    hit["K1"] = bool((ko[(1e3, "normal", "geo")] >= 1.7).all())
    hit["K2"] = bool((ko[(1e3, "both", "geo")] <= 1.5).all())
    hit["K3"] = bool((ko[(1e3, "tangent", "hinv")] >= 1.3).all())
    hit["K4"] = bool((ko[(1e3, "both", "hinv")] <= 1.5).all())
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in hit.items()))


# ----------------------------------------------------------- 5 段目：跳びの項つきの面の流束（答えを使う形） -----------------------------------------------------------
def _hcum(t):
    m = XI[1] - XI[0]
    f = np.floor(t)
    return f * m + np.clip(t - f - XI[0], 0.0, m)


def _frac1d(z0, length):
    return (_hcum(z0 + length) - _hcum(z0)) / length


def jump_parts(n, ratio):
    """面ごとの：辺の上の重い相の割合 λ、セルの中心を結ぶ線分の上の割合 ℓ、跳びの項 S、辺の平均の係数 β_e。
    面の流束の正しい形（辺の上の平均）：λ β_h ∂p^h + (1 − λ) β_l ∂p^l。セルの中心の差 Gφ = ℓ ∂p^h + (1 − ℓ) ∂p^l。
    ∂p^h − ∂p^l = J（= [ρ] × (ρ⁻¹∂_n p) × 法線の成分。ここでは正しい解から取る）なので、流束 = β_e Gφ + S、S = J [λ β_h (1 − ℓ) − (1 − λ) β_l ℓ]。"""
    h = 1.0 / n
    i = np.arange(n)
    X, Y = np.meshgrid(i * h, i * h, indexing="ij")
    out = []
    for comp in (0, 1):
        if comp == 0:
            lam = _frac1d(A_ * X + B_ * Y, B_ * h)
            ell = _frac1d(A_ * (X - 0.5 * h) + B_ * (Y + 0.5 * h), A_ * h)
            xc, yc, nc = X, Y + 0.5 * h, A_
        else:
            lam = _frac1d(A_ * X + B_ * Y, A_ * h)
            ell = _frac1d(A_ * (X + 0.5 * h) + B_ * (Y - 0.5 * h), B_ * h)
            xc, yc, nc = X + 0.5 * h, Y, B_
        zc, wc = A_ * xc + B_ * yc, -B_ * xc + A_ * yc
        d0 = np.abs(np.mod(zc - XI[0] + 0.5, 1.0) - 0.5)
        d1 = np.abs(np.mod(zc - XI[1] + 0.5, 1.0) - 0.5)
        zs = np.where(d0 <= d1, XI[0], XI[1])
        g = 1.0 + 0.5 * np.sin(2 * np.pi * wc)
        J = (1.0 - 1.0 / ratio) * g * (np.cos(2 * np.pi * zs) + _q0(ratio)) * nc
        S = J * (lam * (1.0 - ell) - (1.0 - lam) * ratio * ell)
        out.append((lam, ell, S, lam + (1.0 - lam) * ratio))
    return out


def jump_error(n, ratio, variant, theta=0.0):
    """variant：oracle（β_e と S）／edge（β_e だけ）。場は both。"""
    h = 1.0 / n
    set_xi(0.25 + theta * h, 0.75 + theta * h)
    try:
        Fu, Fv = face_avg_F(n, ratio)
        (lu, eu, Su, bu), (lv, ev, Sv, bv) = jump_parts(n, ratio)
        if variant == "edge":
            Su, Sv = 0.0 * Su, 0.0 * Sv
        pu, pv = MT.project_rho(Fu - Su, Fv - Sv, 1.0 / bu, 1.0 / bv)
        dist = MT.dist_phys(n)
    finally:
        set_xi(0.25, 0.75)
    return [_imax((pu, pv), dist, d) for d in DELTAS]


def tools5():
    ok = {}
    n = 128
    h = 1.0 / n
    (lu, eu, Su, bu), (lv, ev, Sv, bv) = jump_parts(n, 1e3)
    dist = MT.dist_phys(n)
    rng = all(float(a.min()) >= -1e-13 and float(a.max()) <= 1.0 + 1e-13 for a in (lu, eu, lv, ev))
    means = [float(a.mean()) for a in (lu, eu, lv, ev)]
    far = float(max(np.abs(Su)[dist[0] > 2.0 * h].max(), np.abs(Sv)[dist[1] > 2.0 * h].max()))
    live = float(max(np.abs(Su).max(), np.abs(Sv).max()))
    ok["T12"] = rng and max(abs(m_ - 0.5) for m_ in means) <= 1e-10 and far == 0.0 and live > 1.0
    print("(T12) 割合 λ・ℓ：範囲 [0, 1] %s、平均 − 0.5 の最大 %.1e、界面から 2h より遠い面の S の最大 %.1e、帯の中の S の最大 %.2e  %s" % (
        rng, max(abs(m_ - 0.5) for m_ in means), far, live, "当たり" if ok["T12"] else "外れ"))
    s1 = jump_parts(n, 1.0)
    e1 = [jump_error(m, 1.0, "oracle")[1] for m in (128, 256)]
    e0 = [base_error(m, 1.0, "geo")[1] for m in (128, 256)]
    ok["T13"] = float(max(np.abs(s1[0][2]).max(), np.abs(s1[1][2]).max())) == 0.0 and abs(e1[0] - e0[0]) <= 1e-12 and abs(e1[1] - e0[1]) <= 1e-12
    print("(T13) 密度比 1：S の最大 %.1e、内部の誤差が 2 段目の形と同じ（差 %.1e・%.1e。次数 %.2f）  %s" % (
        float(max(np.abs(s1[0][2]).max(), np.abs(s1[1][2]).max())), abs(e1[0] - e0[0]), abs(e1[1] - e0[1]), float(np.log2(e1[0] / e1[1])), "当たり" if ok["T13"] else "外れ"))
    fin = all(np.isfinite(jump_error(64, r, v_, th)).all() for r in (10.0, 1e3) for v_ in ("oracle", "edge") for th in (0.0, 0.4))
    ok["T14"] = bool(fin) and XI == (0.25, 0.75)
    print("(T14) 通し（値は出さない）：有限 %s、XI の戻し %s  %s" % (fin, XI == (0.25, 0.75), "当たり" if ok["T14"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in ok.items()))


def fifth():
    hit = {}
    ns = (64, 128, 256)
    print("(J) 平らな斜めの界面、場は両方：面の流束に跳びの項を入れた形（跳びの大きさは正しい解から）と、入れない形")
    jo, jv = {}, {}
    for ratio in (10.0, 1e3):
        for variant in ("oracle", "edge"):
            for th in (0.0, 0.4):
                vals = np.array([jump_error(n, ratio, variant, th) for n in ns])
                o = np.log2(vals[:-1] / vals[1:])
                jo[(ratio, variant, th)], jv[(ratio, variant, th)] = o[-1], vals[-1]
                print("  密度比 %g、%s、θ = %.1f：内部 1/32：%s（次数 %s） ｜ 1/16：%s（次数 %s）" % (
                    ratio, {"oracle": "跳びの項つき", "edge": "辺の平均の係数だけ"}[variant], th, "・".join("%.2e" % x for x in vals[:, 0]), "・".join("%.2f" % x for x in o[:, 0]),
                    "・".join("%.2e" % x for x in vals[:, 1]), "・".join("%.2f" % x for x in o[:, 1])), flush=True)
    geo = np.array(base_error(256, 1e3, "geo"))
    print("  比べる値：geo（2 段目の形）、密度比 1e3、N = 256：%.2e・%.2e" % (geo[0], geo[1]))
    hit["J1"] = all(bool((jo[(1e3, "oracle", th)] >= 1.7).all()) for th in (0.0, 0.4))
    hit["J2"] = all(bool((jo[(1e3, "edge", th)] <= 1.4).all()) for th in (0.0, 0.4))
    hit["J3"] = all(bool((jv[(1e3, "oracle", th)] <= 0.1 * geo).all()) for th in (0.0, 0.4))
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in hit.items()))


# ----------------------------------------------------------- 6 段目：跳びの条件を課す射影（答えを使わない形。順 28 の (c)） -----------------------------------------------------------
# セル (i, j) の 4 つの角（四半分のセル）ごとに、勾配 g = (その角に接する x の面の差、y の面の差) から、界面の法線の流束 F_n と沿う向きの勾配 T を解く：
#   g_x = n_x ρ̄_x F_n + s_x T、g_y = n_y ρ̄_y F_n + s_y T（ρ̄_x・ρ̄_y：差を取る線分の上の ρ の平均。s = (−n_y, n_x)）
# 面の流束 = 1/4 × Σ（その面に接する 4 つの角）の、角の流束の成分。
#   exact：角の流束 = (n_x F_n + β̄_x s_x T、n_y F_n + β̄_y s_y T)（β̄：面の辺の、その角の側の半分の上の 1/ρ の平均）。区分的に 1 次の解に厳密。対称でない。
#   var  ：角のエネルギー = (1/2)(ρ̄_a F_n² + β̄_a T²)（ρ̄_a・β̄_a：四半分のセルの面積の割合から）。流束はその微分。対称・半正定値。
#   area ：線分の上の割合を使わず、面積の割合だけ：M = (1/ρ̄_a) n nᵀ + β̄_a s sᵀ。対称・半正定値。
class PlaneGeo:
    name = "plane"

    def __init__(self, theta=0.0):
        self.theta = theta

    def enter(self, n):
        h = 1.0 / n
        set_xi(0.25 + self.theta * h, 0.75 + self.theta * h)

    def leave(self):
        set_xi(0.25, 0.75)

    def seg(self, x0, y0, axis, length):
        return _frac1d(A_ * x0 + B_ * y0, (A_ if axis == 0 else B_) * length)

    def area(self, x0, y0, wx, wy):
        z0 = A_ * x0 + B_ * y0
        zf = z0 - np.floor(z0)
        out = np.zeros_like(z0)
        for m in (-1, 0, 1, 2):
            out += MT._area_below(XI[1] + m - zf, A_ * wx, B_ * wy) - MT._area_below(XI[0] + m - zf, A_ * wx, B_ * wy)
        return out

    def normal(self, x, y):
        return A_ / NORM + 0.0 * x, B_ / NORM + 0.0 * x

    def faceF(self, n, ratio):
        return face_avg_F(n, ratio)

    def dist(self, n):
        return MT.dist_phys(n)


class CircleGeo:
    name = "circle"

    def enter(self, n):
        pass

    def leave(self):
        pass

    def seg(self, x0, y0, axis, length):
        a0, c0, off = (x0, CX, y0 - CY) if axis == 0 else (y0, CY, x0 - CX)
        w = np.sqrt(np.maximum(RC * RC - off * off, 0.0))
        return np.clip(np.minimum(a0 + length, c0 + w) - np.maximum(a0, c0 - w), 0.0, None) / length

    def area(self, x0, y0, wx, wy):
        return circle_area(x0, y0, wx + 0.0 * x0, wy + 0.0 * x0) / (wx * wy)

    def normal(self, x, y):
        r = np.maximum(np.hypot(x - CX, y - CY), 1e-12)
        return (x - CX) / r, (y - CY) / r

    def faceF(self, n, ratio):
        return circle_face_F(n, ratio)

    def dist(self, n):
        return circle_dist(n)


def corner_tensors(n, ratio, geo, form):
    """角ごとの 2 × 2 の係数。戻り値：M[sx][sy] = (Mxx, Mxy, Myx, Myy)（各 n × n）。"""
    h = 1.0 / n
    i = np.arange(n)
    X, Y = np.meshgrid(i * h, i * h, indexing="ij")              # セルの左下
    rho_of = lambda f: f + (1.0 - f) / ratio                     # noqa: E731
    beta_of = lambda f: f + (1.0 - f) * ratio                    # noqa: E731
    M = [[None, None], [None, None]]
    for sx in (0, 1):
        for sy in (0, 1):
            xf, yf = X + sx * h, Y + sy * h                      # 角に接する x の面の x、y の面の y
            nx, ny = geo.normal(X + (0.25 + 0.5 * sx) * h, Y + (0.25 + 0.5 * sy) * h)
            fa = geo.area(X + 0.5 * sx * h, Y + 0.5 * sy * h, 0.5 * h, 0.5 * h)
            ra, ba = rho_of(fa), beta_of(fa)
            if form == "area":
                M[sx][sy] = (nx * nx / ra + ny * ny * ba, nx * ny * (1.0 / ra - ba), nx * ny * (1.0 / ra - ba), ny * ny / ra + nx * nx * ba)
                continue
            rx = rho_of(geo.seg(xf - 0.5 * h, Y + 0.5 * h, 0, h))        # x の差の線分（セルの中心どうし）
            ry = rho_of(geo.seg(X + 0.5 * h, yf - 0.5 * h, 1, h))        # y の差の線分
            det = nx * nx * rx + ny * ny * ry
            # (F_n, T) = Rinv g、Rinv = (1/det) [[n_x, n_y], [−n_y ρ̄_y, n_x ρ̄_x]]
            r11, r12, r21, r22 = nx / det, ny / det, -ny * ry / det, nx * rx / det
            if form == "exact":
                bx = beta_of(geo.seg(xf, Y + 0.5 * sy * h, 1, 0.5 * h))  # x の面の辺の、角の側の半分
                by = beta_of(geo.seg(X + 0.5 * sx * h, yf, 0, 0.5 * h))  # y の面の辺の、角の側の半分
                M[sx][sy] = (nx * r11 - bx * ny * r21, nx * r12 - bx * ny * r22, ny * r11 + by * nx * r21, ny * r12 + by * nx * r22)
            else:                                                # var：Rinvᵀ diag(ρ̄_a, β̄_a) Rinv
                M[sx][sy] = (ra * r11 * r11 + ba * r21 * r21, ra * r11 * r12 + ba * r21 * r22, ra * r11 * r12 + ba * r21 * r22, ra * r12 * r12 + ba * r22 * r22)
    return M


def tensor_operators(n, M):
    """面の流束の作用素：Fu = Pxx Gx φ + Pxy Gy φ、Fv = Pyx Gx φ + Pyy Gy φ（Gx・Gy：面の差。全て n² × n² の疎行列）。"""
    import scipy.sparse as sp
    h = 1.0 / n
    N2 = n * n
    idx = np.arange(N2).reshape(n, n)
    eye = sp.identity(N2, format="csr")
    def shift(di, dj):                                           # (S q)[i, j] = q[i + di, j + dj]
        return sp.csr_matrix((np.ones(N2), (idx.ravel(), np.roll(np.roll(idx, -di, 0), -dj, 1).ravel())), shape=(N2, N2))
    Gx = (eye - shift(-1, 0)) / h
    Gy = (eye - shift(0, -1)) / h
    Pxx = sp.csr_matrix((N2, N2)); Pxy = sp.csr_matrix((N2, N2)); Pyx = sp.csr_matrix((N2, N2)); Pyy = sp.csr_matrix((N2, N2))
    for sx in (0, 1):
        for sy in (0, 1):
            mxx, mxy, myx, myy = (sp.diags(a.ravel()) for a in M[sx][sy])
            Eu, Ev = shift(sx, 0), shift(0, sy)                  # セル → その角の x の面・y の面の番号
            # 面の流束への寄与：x の面 (i + sx, j) に 1/4 (Mxx g_x + Mxy g_y)、y の面 (i, j + sy) に 1/4 (Myx g_x + Myy g_y)
            Pxx = Pxx + 0.25 * Eu.T @ mxx @ Eu
            Pxy = Pxy + 0.25 * Eu.T @ mxy @ Ev
            Pyx = Pyx + 0.25 * Ev.T @ myx @ Eu
            Pyy = Pyy + 0.25 * Ev.T @ myy @ Ev
    return Gx, Gy, Pxx, Pxy, Pyx, Pyy


def tensor_solve(n, ratio, geo, form, want_ops=False):
    """跳びの条件を課す射影：D 𝔽(φ) = D F を解き、誤差の場 F − 𝔽(φ) の内部の最大を返す。"""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spl
    h = 1.0 / n
    geo.enter(n)
    try:
        M = corner_tensors(n, ratio, geo, form)
        Fu, Fv = geo.faceF(n, ratio)
        dist = geo.dist(n)
    finally:
        geo.leave()
    Gx, Gy, Pxx, Pxy, Pyx, Pyy = tensor_operators(n, M)
    Au, Av = Pxx @ Gx + Pxy @ Gy, Pyx @ Gx + Pyy @ Gy            # φ → 面の流束
    L = (-Gx.T @ Au - Gy.T @ Av).tocsr()                        # 発散 = −Gᵀ（周期）
    if want_ops:
        return L, Au, Av, (Gx, Gy)
    rhs = np.asarray(-Gx.T @ Fu.ravel() - Gy.T @ Fv.ravel())
    Ls = L.tolil()
    Ls[0, :] = 0.0
    Ls[0, 0] = 1.0
    rhs[0] = 0.0
    phi = spl.spsolve(Ls.tocsc(), rhs)
    eu, ev = Fu - (Au @ phi).reshape(n, n), Fv - (Av @ phi).reshape(n, n)
    return [_imax((eu, ev), dist, d) for d in DELTAS]


def tools6():
    ok = {}
    n = 64
    h = 1.0 / n
    # (T15) 密度比 1：3 つの形とも、面ごとに係数 1 つの形（2 段目）と同じ答え
    d15 = {}
    for geo in (PlaneGeo(0.0), CircleGeo()):
        ref = base_error(n, 1.0, "geo") if geo.name == "plane" else circle_error(n, 1.0, "geo", "both")[0]
        for form in ("exact", "var", "area"):
            d15[(geo.name, form)] = float(np.max(np.abs(np.array(tensor_solve(n, 1.0, geo, form)) - np.array(ref))))
    ok["T15"] = max(d15.values()) <= 1e-10
    print("(T15) 密度比 1：テンソルの形 3 つ（平面・円）と、面ごとに係数 1 つの形の、内部の誤差の差の最大 %.1e  %s" % (max(d15.values()), "当たり" if ok["T15"] else "外れ"))
    # (T16) 平らな界面・密度比 1e3：区分的に 1 次の解（F_n・T が定数）の点の値を入れると、exact の面の流束は、正しい値 n F_n + β̄_λ s T に丸めで一致（継ぎ目の外）
    geo = PlaneGeo(0.3)
    ratio, Fn, T = 1e3, 0.7, -0.4
    geo.enter(n)
    try:
        i = np.arange(n)
        Xc, Yc = np.meshgrid((i + 0.5) * h, (i + 0.5) * h, indexing="ij")
        zc = A_ * Xc + B_ * Yc
        cum = _hcum(zc) + (zc - _hcum(zc)) / ratio               # ∫_0^z ρ dz
        pl = Fn * cum / NORM + T * (-B_ * Xc + A_ * Yc) / NORM
        X0, Y0 = np.meshgrid(i * h, i * h, indexing="ij")
        lam_u, lam_v = geo.seg(X0, Y0, 1, h), geo.seg(X0, Y0, 0, h)
        ex_u = (A_ / NORM) * Fn + (lam_u + (1 - lam_u) * ratio) * (-B_ / NORM) * T
        ex_v = (B_ / NORM) * Fn + (lam_v + (1 - lam_v) * ratio) * (A_ / NORM) * T
        res = {}
        for form in ("exact", "var", "area"):
            L, Au, Av, _ = tensor_solve(n, ratio, geo, form, want_ops=True)
            fu, fv = (Au @ pl.ravel()).reshape(n, n), (Av @ pl.ravel()).reshape(n, n)
            sl = (slice(3, n - 3), slice(3, n - 3))
            res[form] = (float(max(np.abs(fu - ex_u)[sl].max(), np.abs(fv - ex_v)[sl].max())), float(abs(L - L.T).max() / abs(L).max()))
    finally:
        geo.leave()
    ok["T16"] = res["exact"][0] <= 1e-9 and res["area"][0] > 1e-3
    print("(T16) 区分的に 1 次の解（密度比 1e3、斜めの界面）：面の流束の、正しい値との差の最大：exact %.1e、var %.1e、area %.1e  %s" % (res["exact"][0], res["var"][0], res["area"][0], "当たり" if ok["T16"] else "外れ"))
    # (T17) 対称性と符号：var・area は対称で、−L が半正定値（乱数のベクトル 5 本）。exact の非対称の大きさは記録
    rng = np.random.default_rng(7)
    psd = {}
    geo.enter(n)
    try:
        for form in ("var", "area"):
            L = tensor_solve(n, ratio, geo, form, want_ops=True)[0]
            psd[form] = min(float(-(x @ (L @ x))) for x in rng.standard_normal((5, n * n)))
    finally:
        geo.leave()
    ok["T17"] = res["var"][1] <= 1e-12 and res["area"][1] <= 1e-12 and min(psd.values()) >= 0.0 and res["exact"][1] > 1e-6
    print("(T17) 対称からのずれ（相対）：exact %.1e、var %.1e、area %.1e。−L の 2 次形式の最小（乱数 5 本）：var %.2e、area %.2e  %s" % (
        res["exact"][1], res["var"][1], res["area"][1], psd["var"], psd["area"], "当たり" if ok["T17"] else "外れ"))
    fin = all(np.isfinite(tensor_solve(n, r, g_, f_)).all() for r in (10.0, 1e3) for g_ in (PlaneGeo(0.4), CircleGeo()) for f_ in ("exact", "var", "area"))
    ok["T18"] = bool(fin) and XI == (0.25, 0.75)
    print("(T18) 通し（値は出さない）：有限 %s、XI の戻し %s  %s" % (fin, XI == (0.25, 0.75), "当たり" if ok["T18"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in ok.items()))


def sixth():
    hit = {}
    ns = (64, 128, 256)
    to = {}
    print("(M) 跳びの条件を課す射影（答えを使わない形）：内部の誤差")
    for geo in (PlaneGeo(0.0), PlaneGeo(0.4), CircleGeo()):
        for ratio in (10.0, 1e3):
            for form in ("exact", "var", "area"):
                vals = np.array([tensor_solve(n, ratio, geo, form) for n in ns])
                o = np.log2(vals[:-1] / vals[1:])
                key = (geo.name + ("%.1f" % geo.theta if geo.name == "plane" else ""), ratio, form)
                to[key] = o[-1]
                print("  %s、密度比 %g、%s：内部 1/32：%s（次数 %s） ｜ 1/16：%s（次数 %s）" % (
                    key[0], ratio, form, "・".join("%.2e" % x for x in vals[:, 0]), "・".join("%.2f" % x for x in o[:, 0]),
                    "・".join("%.2e" % x for x in vals[:, 1]), "・".join("%.2f" % x for x in o[:, 1])), flush=True)
    planes = ("plane0.0", "plane0.4")
    hit["M1"] = all(bool((to[(g_, 1e3, "exact")] >= 1.7).all()) for g_ in planes)
    hit["M2"] = all(bool((to[(g_, 1e3, "var")] >= 1.7).all()) for g_ in planes)
    hit["M3"] = all(bool((to[(g_, 1e3, "area")] <= 1.5).all()) for g_ in planes)
    hit["M4"] = bool((to[("circle", 1e3, "exact")] >= 1.6).all())
    hit["M5"] = bool((to[("circle", 1e3, "var")] >= 1.6).all())
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in hit.items()))


def tools():
    ok = {}
    n = 128
    h = 1.0 / n
    Fu, Fv = face_avg_F(n, 1e3)
    dsum = float(abs((np.roll(Fu, -1, 0) - Fu + np.roll(Fv, -1, 1) - Fv).sum()) / np.abs(Fu).sum())
    e = {k: [base_error(m, 1.0, k)[0] for m in (128, 256)] for k in ("geo", "hinv", "stair")}
    o = float(np.log2(e["geo"][0] / e["geo"][1]))
    same = max(abs(e[k][0] - e["geo"][0]) for k in e)
    ok["T1"] = dsum <= 1e-12 and same <= 1e-12 and 1.8 <= o <= 2.2
    print("(T1) (H)：発散の和（相対）%.1e、密度比 1 で 3 通りの差 %.1e、内部の誤差 %.2e・%.2e（次数 %.2f）  %s" % (dsum, same, e["geo"][0], e["geo"][1], o, "当たり" if ok["T1"] else "外れ"))
    f0 = heavy_fraction(n)
    f1 = heavy_fraction(n, shift_fun(n, "2"))
    mean0, mean1 = float(0.5 * (f0[0].mean() + f0[1].mean())), float(0.5 * (f1[0].mean() + f1[1].mean()))
    exact1 = 0.5 + 2.0 * 8.0 * h * h * NORM                       # 2 本の界面が、平均 8h² ずつ外へ
    zero = MT.project_rho(*test_field(64), *dens(64, 1e3, "geo"))
    zero2 = MT.project_rho(*test_field(64), *dens(64, 1e3, "geo", lambda x, y: 0.0 * x))
    ok["T2"] = abs(mean0 - 0.5) <= 1e-10 and abs(mean1 - exact1) <= 1e-7 and float(np.abs(zero[0] - zero2[0]).max()) == 0.0
    print("(T2) (G)：重い相の割合の平均 %.10f（ずれなし）・%.10f（ずれ 2 次。厳密 %.10f）、ずれ 0 の差 0  %s" % (mean0, mean1, exact1, "当たり" if ok["T2"] else "外れ"))
    fin = all(np.isfinite(shift_diff(64, f)).all() for f in ("2", "3", "4", "alt")) and all(np.isfinite(base_error(64, r, k)).all() for r in (10.0, 1e3) for k in ("geo", "hinv", "stair"))
    ok["T3"] = bool(fin)
    print("(T3) 通し（値は出さない）：有限 %s  %s" % (fin, "当たり" if ok["T3"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in ok.items()))


def main():
    ns = (64, 128, 256)
    hit = {}
    print("(G) 界面の位置のずれへの、内部の解の感度（密度比 1e3、幾何の密度）")
    go = {}
    gvals = {}
    for form in ("2", "3", "4", "alt"):
        vals = np.array([shift_diff(n, form) for n in ns])
        o = np.log2(vals[:-1] / vals[1:])
        go[form], gvals[form] = o, vals
        print("  ずれ %s：内部 1/32：%s（次数 %s） ｜ 1/16：%s（次数 %s）" % (
            "格子の尺度・平均 0（±8h²）" if form == "alt" else "滑らか・%s 次" % form, "・".join("%.2e" % x for x in vals[:, 0]), "・".join("%.2f" % x for x in o[:, 0]),
            "・".join("%.2e" % x for x in vals[:, 1]), "・".join("%.2f" % x for x in o[:, 1])), flush=True)
    hit["G1"] = all(bool((np.abs(go[str(m)] - m) <= 0.35).all()) for m in (2, 3, 4))
    hit["G2"] = bool((gvals["alt"][2:] <= 0.05 * gvals["2"][2:]).all())
    print("(H) 1 つの密度で作る射影の、内部の誤差")
    ho = {}
    for ratio in (10.0, 1e3):
        for kind in ("geo", "hinv", "stair"):
            vals = np.array([base_error(n, ratio, kind) for n in ns])
            o = np.log2(vals[:-1] / vals[1:])
            ho[(ratio, kind)] = o
            print("  密度比 %g、%s：内部 1/32：%s（次数 %s） ｜ 1/16：%s（次数 %s）" % (
                ratio, kind, "・".join("%.2e" % x for x in vals[:, 0]), "・".join("%.2f" % x for x in o[:, 0]),
                "・".join("%.2e" % x for x in vals[:, 1]), "・".join("%.2f" % x for x in o[:, 1])), flush=True)
    hit["H1"] = bool(((ho[(1e3, "geo")] >= 0.6) & (ho[(1e3, "geo")] <= 1.5)).all())
    hit["H2"] = bool(((ho[(1e3, "stair")] >= 0.5) & (ho[(1e3, "stair")] <= 1.5)).all())
    hit["H3"] = bool(((ho[(1e3, "hinv")] >= 0.5) & (ho[(1e3, "hinv")] <= 1.5)).all())
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in hit.items()))


if __name__ == "__main__":
    if "--tools" in sys.argv:
        tools()
    elif "--third-tools" in sys.argv:
        tools3()
    elif "--third" in sys.argv:
        third()
    elif "--fourth-tools" in sys.argv:
        tools4()
    elif "--fourth" in sys.argv:
        fourth()
    elif "--fifth-tools" in sys.argv:
        tools5()
    elif "--fifth" in sys.argv:
        fifth()
    elif "--sixth-tools" in sys.argv:
        tools6()
    elif "--sixth" in sys.argv:
        sixth()
    else:
        main()
