"""#482 順 30（帯の誤差と、変分の形の射影の組み合わせ）の自己点検：帯の中の「応答の核」の形。2 次元・周期・静的。ソルバーは動かさない。
作用素は順 29 の台本（`482_29_variational_issues.py`）、幾何は順 27・28 の台本（`482_27_position_order.py`）。

考え方：射影の前の速度に、帯の中だけの誤差 e が在る時、内部の量 ℓ(U) = Σ c_f U_f（c は内部だけの滑らかな重み）に届く誤差は ℓ(Π e) = Σ_f κ_f e_f、κ = Πᵀ c。
  κ は −Gψ（ψ：随伴の問題の解）。跳びの条件を正しく課す射影なら、帯の面で
     κ_f ≈ ρ̄_f n_f a(s) + s_f b(s)      （ρ̄_f：その面の差を取る線分の上の ρ の平均。n_f・s_f：法線・沿う向きの、その面の成分。a・b は界面に沿って滑らか）
  の形（張り合わせ板の形）になるはず。そうなら、帯の誤差のうち内部に届くのは、重みつきの 0 次のモーメント Σ ρ̄_f n_f e_f と Σ s_f e_f だけで、
  それを合わせた帯の誤差は、「核の、この形からの残り」の割合でしか届かない。
読む量：帯の面（界面から 1.5h 以内）での κ を、次の形に最小 2 乗で合わせた時の、残りの割合 ‖κ − 合わせた形‖₂ ÷ ‖κ‖₂。
  W（張り合わせ板の重み）：ρ̄_f(線分) n_f φ、s_f φ
  U（重みなし：密度一様の時の形）：n_f φ、s_f φ
  Ph（相ごと・重みなし：順 23 の「相ごとのモーメント」）：χ_重 n_f φ、χ_軽 n_f φ、s_f φ（相は面の中心で決める）
  Ar（面積の重み）：ρ̄_f(双対のセルの面積) n_f φ、s_f φ
  φ：界面に沿う滑らかな関数（平面：y の 0〜6 次の三角関数、円：角度の 0〜6 次）×（1、相ごとの法線の距離の 1 次）。界面ごと。

2 段の実行（道具の行を、見込みの固定より前に流す）
  1 段目 `--tools`
    (T1) 密度比 1：どの射影の形でも、W の残りの割合が 0.05 以下（N = 128。核は滑らかな勾配）。
    (T2) 作った核 κ = ρ̄_f n_f a + s_f b（a・b は基底の中、密度比 1e3）：W の残りが 1e-10 以下、U の残りが 0.1 以上（合わせ方が、形の違いを見分ける）。
    (T3) 随伴の整合：乱数の帯の誤差 e で κ·e = c·(Π e)（相対 1e-9）。
    (T4) 通し（N = 64、値は出さない）。

  1 段目の実行の記録（見込みの固定より前。`--tools`、約 7 秒）
    1 回目：(T3) が外れ（κ·e = 7.4949251302e+00、c·(Π e) = 1.9924707911e+00）。他は当たり。
      原因：exact の形は K が対称でないのに、随伴 Πᵀ c に、転置でない解き（順 29 の台本の `proj_t`。var・geo 用）を使っていた。台本の作りの誤り。
      直し：この台本の中で Πᵀ c = c − G K⁻ᵀ Gᵀ 𝔹ᵀ c（転置の解き）にした。順 29 の台本は、`proj_t` を対称な形（geo・var）にしか使っていないので、その結果は変わらない。
    2 回目：
    (T1) 密度比 1、N = 128：W の残りの割合（平面・円 × geo・var・exact）1.1e-03・1.1e-03・1.1e-03・3.7e-03・3.7e-03・3.7e-03  当たり
    (T2) 作った核（張り合わせ板の形、密度比 1e3）：W の残り 2.4e-15、U の残り 0.13  当たり
    (T3) 随伴の整合：κ·e = 1.9924707911e+00、c·(Π e) = 1.9924707911e+00  当たり
    (T4) 通し（値は出さない）：有限 True、XI の戻し True  当たり

  2 段目（引数なし）の見込み（道具の記録のコミット 9e545f6 より後、実行より前に固定。線は動かさない）
    読むのは密度比 1e3、平面と円の両方。密度比 10 は記録。
    (K1) exact：W の残りの割合が N = 128 で 0.2 以下、かつ、N = 128 → 256 で 1.5 分の 1 以下に減る（核は張り合わせ板の形 + O(h)）。確からしさは中。
    (K2) geo（面ごとに係数 1 つ）：W の残りが N = 128 で 0.3 以上、かつ、Ar（面積の重み）の残りが 0.2 以上（核は、どちらの重みの形でもない：順 23 で、モーメントを合わせても効かなかった事の原因）。確からしさは中。
    (K3) exact：U（重みなし）の残りが 0.5 以上、かつ、Ph（相ごと・重みなし）の残りが W の 2 倍以上（重みが要る）。
         注：道具の行 (T2) で、張り合わせ板の形そのものの核でも U の残りは 0.13 だった（重みなしの形でも、かなり合わせられる）。0.5 の線は、それより前に置いた見立てのままにする。
    (K4) var：W の残りが、N = 128 で exact の 1.5 倍以上（変分の形は、帯の面ごとの値が、辺の平均と点ごとには合わないので、核も張り合わせ板の形から離れる）。確からしさは中の下。
    読み：K1 当たり → 跳びの条件を課す射影（厳密な形）では、帯の誤差は、重みつきの 0 次のモーメント 2 つ（Σ ρ̄_f n_f e_f、Σ s_f e_f）を通じてだけ内部に届く（残りは h の 1 次だけ小さい）。
          K1 外れ → 重みつきのモーメントを合わせても、内部に届く分は減らない（定理 30 の「帯の項」の +1 は、言えない）。

  2 段目の実行の記録（4b059a8 の後。約 54 秒）
    (K) 平面 θ=0.3、密度比 10、geo：W の残りの割合 0.044・0.043・0.043（N = 64・128・256）｜ N = 128 での U 0.181、Ph 0.099、Ar 0.036
    (K) 平面 θ=0.3、密度比 10、var：W の残りの割合 0.040・0.040・0.039（N = 64・128・256）｜ N = 128 での U 0.186、Ph 0.100、Ar 0.057
    (K) 平面 θ=0.3、密度比 10、exact：W の残りの割合 0.056・0.055・0.055（N = 64・128・256）｜ N = 128 での U 0.190、Ph 0.099、Ar 0.060
    (K) 平面 θ=0.3、密度比 1000、geo：W の残りの割合 0.125・0.121・0.118（N = 64・128・256）｜ N = 128 での U 0.238、Ph 0.150、Ar 0.103
    (K) 平面 θ=0.3、密度比 1000、var：W の残りの割合 0.242・0.229・0.224（N = 64・128・256）｜ N = 128 での U 0.330、Ph 0.236、Ar 0.239
    (K) 平面 θ=0.3、密度比 1000、exact：W の残りの割合 0.446・0.450・0.450（N = 64・128・256）｜ N = 128 での U 0.516、Ph 0.457、Ar 0.453
    (K) 円、密度比 10、geo：W の残りの割合 0.052・0.048・0.046（N = 64・128・256）｜ N = 128 での U 0.147、Ph 0.090、Ar 0.042
    (K) 円、密度比 10、var：W の残りの割合 0.047・0.050・0.047（N = 64・128・256）｜ N = 128 での U 0.152、Ph 0.098、Ar 0.059
    (K) 円、密度比 10、exact：W の残りの割合 0.053・0.055・0.051（N = 64・128・256）｜ N = 128 での U 0.160、Ph 0.092、Ar 0.061
    (K) 円、密度比 1000、geo：W の残りの割合 0.182・0.181・0.178（N = 64・128・256）｜ N = 128 での U 0.238、Ph 0.193、Ar 0.174
    (K) 円、密度比 1000、var：W の残りの割合 0.599・0.629・0.636（N = 64・128・256）｜ N = 128 での U 0.662、Ph 0.634、Ar 0.632
    (K) 円、密度比 1000、exact：W の残りの割合 0.721・0.766・0.806（N = 64・128・256）｜ N = 128 での U 0.794、Ph 0.767、Ar 0.767
    まとめ：(K1) 外れ  (K2) 外れ  (K3) 外れ  (K4) 外れ
    見込み 4 の全てが外れ。中身：
      (K1) exact の W の残りは、平面 0.45、円 0.77（N = 128）で、格子を細かくしても減らない（0.446・0.450・0.450、0.721・0.766・0.806）。
      (K2) geo の W の残りは 0.12（平面）・0.18（円）で、線 0.3 より小さい。見込みと逆に、geo の核が、3 つの形の中で最も張り合わせ板の形に近い。
      (K3) exact の U の残りは 0.52・0.79（線 0.5 以上の中）だが、Ph は W とほぼ同じ（0.457 対 0.450、0.767 対 0.766）。重みの違いでは、残りは変わらない。
      (K4) var の W の残り（0.23・0.63）は、exact（0.45・0.77）より小さい。見込みと逆。
    読めること：密度が跳ぶと、どの射影の形でも、帯の応答の核に、張り合わせ板の形では表せない、格子の尺度の成分が O(1) の割合で在る（密度比 10：0.04〜0.06、密度比 1e3：0.12〜0.81。格子に依らない）。
      密度比 1 では 0.001〜0.004。「重みつきのモーメントを合わせれば、帯の誤差は 1 次だけ小さく届く」という D の見立ては、成り立たない。

3 段目（位相を増やした読み直し。C の確かめ #513 の 7353620686 を受けて：変分の形の「内部 2 次」は、C の独立の実装では位相しだいで平均 1.0〜1.8 次）
  順 28 の 6 段目の射影の形（exact・var）を、平らな斜めの界面の位相 6 通り（θ = 0・0.1234・0.25・0.4・0.6・0.8）、格子 4 つ（N = 64・128・256・512。密度比 10 は 256 まで）で読む。
  道具の行 `--phase-tools`
    (T5) 順 28 の 6 段目の記録の値（N = 128、密度比 1e3、内部 1/16：var θ = 0 で 5.61e-02、exact θ = 0 で 3.35e-03、var θ = 0.4 で 3.52e-02）を再現（0.5 %）。
    (T6) N = 512 の通し（値は出さない）。
  道具の行の記録（読み方の固定より前。約 13 秒）
    (T5) 順 28 の 6 段目の記録の再現（N = 128、密度比 1e3、内部 1/16）：5.61e-02・3.35e-03・3.52e-02  当たり
    (T6) N = 512 の通し（値は出さない）：有限 True、13 秒  当たり

  3 段目（`--phase`）の読み方（道具の記録のコミット faac2ae より後、実行より前に固定。線は動かさない）
    読む量：内部 1/16 の誤差の次数の、最後の 2 組（密度比 1e3：128 → 256 と 256 → 512。密度比 10：64 → 128 と 128 → 256）。形（exact・var）と密度比ごとに、6 つの位相の全てを見る。
    | 条件 | 読み |
    | 6 つの位相の全てで、最後の 2 組とも 1.7 以上 | その形は 2 次 |
    | どれかの位相で、最後の 2 組の平均が 1.4 以下 | 2 次に届かない位相が在る |
    | それ以外 | 位相に依って不規則（2 次とは言えない） |
    D の見込み：exact は「2 次」（確からしさ 中）。var は「位相に依って不規則」か「2 次に届かない位相が在る」（確からしさ 中の下。C の実装での値と、D の 6 段目の 64 → 128 の組 1.58 から）。
    var が「2 次」以外なら：#513 の 12 節の「変分の形でも 2 次」は、位相 2 つ・格子の組 1 つからの言い過ぎで、取り下げる。

  3 段目の実行の記録（68a02f1 の後。約 124 秒）
    (Φ) 密度比 1000、exact、θ = 0.0000：内部 1/16：1.28e-02・3.35e-03・8.53e-04・2.15e-04（次数 1.93・1.97・1.99）｜ 1/32 の次数 2.41・1.97・1.99
    (Φ) 密度比 1000、exact、θ = 0.1234：内部 1/16：9.06e-02・2.55e-02・6.75e-03・1.75e-03（次数 1.83・1.92・1.95）｜ 1/32 の次数 1.90・1.92・1.96
    (Φ) 密度比 1000、exact、θ = 0.2500：内部 1/16：9.65e-02・2.78e-02・7.43e-03・1.93e-03（次数 1.79・1.90・1.94）｜ 1/32 の次数 1.85・1.91・1.96
    (Φ) 密度比 1000、exact、θ = 0.4000：内部 1/16：6.73e-02・2.03e-02・5.26e-03・1.34e-03（次数 1.73・1.94・1.98）｜ 1/32 の次数 1.88・1.88・1.98
    (Φ) 密度比 1000、exact、θ = 0.6000：内部 1/16：7.86e-02・2.17e-02・5.45e-03・1.36e-03（次数 1.86・1.99・2.00）｜ 1/32 の次数 1.97・1.93・2.00
    (Φ) 密度比 1000、exact、θ = 0.8000：内部 1/16：1.15e-01・3.04e-02・7.79e-03・1.99e-03（次数 1.92・1.97・1.97）｜ 1/32 の次数 1.96・1.97・1.99
        位相の平均の誤差 7.68e-02・2.15e-02・5.59e-03・1.43e-03（次数 1.84・1.94・1.97）。最後の 2 組の次数：最小 1.90、最大 2.00
    (Φ) 密度比 1000、var、θ = 0.0000：内部 1/16：1.68e-01・5.61e-02・1.53e-02・3.77e-03（次数 1.58・1.88・2.02）｜ 1/32 の次数 1.64・1.88・2.03
    (Φ) 密度比 1000、var、θ = 0.1234：内部 1/16：1.86e-01・6.21e-02・1.69e-02・4.19e-03（次数 1.58・1.88・2.01）｜ 1/32 の次数 1.65・1.88・2.03
    (Φ) 密度比 1000、var、θ = 0.2500：内部 1/16：1.82e-01・5.79e-02・1.53e-02・3.71e-03（次数 1.66・1.92・2.05）｜ 1/32 の次数 1.75・1.91・2.07
    (Φ) 密度比 1000、var、θ = 0.4000：内部 1/16：1.20e-01・3.52e-02・8.46e-03・1.80e-03（次数 1.77・2.06・2.23）｜ 1/32 の次数 1.95・1.99・2.24
    (Φ) 密度比 1000、var、θ = 0.6000：内部 1/16：1.40e-01・3.81e-02・8.84e-03・1.85e-03（次数 1.87・2.11・2.26）｜ 1/32 の次数 2.05・2.04・2.27
    (Φ) 密度比 1000、var、θ = 0.8000：内部 1/16：2.14e-01・6.54e-02・1.70e-02・4.10e-03（次数 1.71・1.95・2.05）｜ 1/32 の次数 1.80・1.95・2.07
        位相の平均の誤差 1.68e-01・5.25e-02・1.36e-02・3.23e-03（次数 1.68・1.94・2.07）。最後の 2 組の次数：最小 1.88、最大 2.26
    (Φ) 密度比 10、exact、θ = 0.0000：内部 1/16：6.09e-03・1.55e-03・3.92e-04（次数 1.97・1.99）｜ 1/32 の次数 2.02・1.98
    (Φ) 密度比 10、exact、θ = 0.1234：内部 1/16：6.65e-03・1.71e-03・4.32e-04（次数 1.96・1.98）｜ 1/32 の次数 1.97・1.98
    (Φ) 密度比 10、exact、θ = 0.2500：内部 1/16：6.71e-03・1.73e-03・4.38e-04（次数 1.96・1.98）｜ 1/32 の次数 1.95・1.98
    (Φ) 密度比 10、exact、θ = 0.4000：内部 1/16：5.98e-03・1.56e-03・3.92e-04（次数 1.94・1.99）｜ 1/32 の次数 1.96・1.97
    (Φ) 密度比 10、exact、θ = 0.6000：内部 1/16：6.07e-03・1.58e-03・3.94e-04（次数 1.95・2.00）｜ 1/32 の次数 1.98・1.98
    (Φ) 密度比 10、exact、θ = 0.8000：内部 1/16：6.97e-03・1.77e-03・4.44e-04（次数 1.98・1.99）｜ 1/32 の次数 1.99・2.00
        位相の平均の誤差 6.41e-03・1.65e-03・4.15e-04（次数 1.96・1.99）。最後の 2 組の次数：最小 1.94、最大 2.00
    (Φ) 密度比 10、var、θ = 0.0000：内部 1/16：1.18e-02・3.18e-03・9.02e-04（次数 1.89・1.82）｜ 1/32 の次数 2.23・1.89
    (Φ) 密度比 10、var、θ = 0.1234：内部 1/16：1.16e-02・3.17e-03・9.14e-04（次数 1.88・1.80）｜ 1/32 の次数 2.14・1.84
    (Φ) 密度比 10、var、θ = 0.2500：内部 1/16：1.03e-02・2.80e-03・7.98e-04（次数 1.88・1.81）｜ 1/32 の次数 2.07・1.83
    (Φ) 密度比 10、var、θ = 0.4000：内部 1/16：7.01e-03・1.86e-03・4.80e-04（次数 1.92・1.95）｜ 1/32 の次数 2.23・1.91
    (Φ) 密度比 10、var、θ = 0.6000：内部 1/16：7.34e-03・1.91e-03・4.88e-04（次数 1.94・1.97）｜ 1/32 の次数 2.12・1.94
    (Φ) 密度比 10、var、θ = 0.8000：内部 1/16：1.15e-02・3.08e-03・8.73e-04（次数 1.90・1.82）｜ 1/32 の次数 2.12・1.85
        位相の平均の誤差 9.94e-03・2.67e-03・7.42e-04（次数 1.90・1.84）。最後の 2 組の次数：最小 1.80、最大 1.97
    読み：密度比 1000・exact：2 次  密度比 1000・var：2 次  密度比 10・exact：2 次  密度比 10・var：2 次
    D の見込みの照合：exact「2 次」は当たり。var「不規則か、届かない位相が在る」は外れ（傾き 1:2 では、6 つの位相の全てで、最後の 2 組が 1.80 以上）。
    var の最初の組（64 → 128）は 1.58〜1.87 で、粗い格子では 2 次に見えない。誤差は exact の 1.3〜18 倍（密度比 1e3、N = 512）。

4 段目（C の確かめと同じ 45° の界面。法線 (1, 1)。位相 5 通り θ = 0・0.1234・0.3・0.5・0.7、N = 64〜512、密度比 1e3）
  道具の行 `--slope-tools`
    (T7) 45°：密度比 1 で内部の次数 [1.8, 2.2]（か、誤差が丸め）。exact の面の流束が、区分的に 1 次の解に一致（1e-9）。var が対称（1e-12）。
    (T8) 45° の通し（N = 64、値は出さない）。傾きを元（1:2）に戻している。
  道具の行の記録（読み方の固定より前。約 1 秒）
    1 回目：(T7) が外れ（密度比 1 の内部の次数 −3.47）。原因の確かめ：誤差そのものが 5.3e-15・4.7e-14・5.2e-13（N = 32・64・128）で、丸め。
      45° では、この模型の場（p = g(y − x) Q(x + y)）は、密度比 1 で離散の式に厳密に乗る。「次数 [1.8, 2.2]」の線は、前提（誤差が打ち切りで決まる）が成り立たない所に置いていた。
      (T7) を「誤差が丸め（1e-10 以下）なら次数は読まない」に直して、流し直した。45° の読む行では、滑らかな打ち切りの誤差が無く、界面から来る誤差だけが出る。
    2 回目：
    (T7) 45°：密度比 1 の内部の誤差 4.7e-14・5.2e-13（丸めなら次数は読まない。次数 -3.47）、exact の面の流束の、区分的に 1 次の解との差 1.4e-11、var の対称からのずれ 7.9e-19  当たり
    (T8) 45° の通し（値は出さない）：有限 True、傾きの戻し True  当たり

  4 段目（`--slope`）の読み方（道具の記録のコミット 5198a75 より後、実行より前に固定）
    3 段目と同じ表（内部 1/16、最後の 2 組 = 128 → 256 と 256 → 512、5 つの位相の全て）：全て 1.7 以上 → 「2 次」／どれかの位相で 2 組の平均が 1.4 以下 → 「2 次に届かない位相が在る」／それ以外 → 「不規則」。
    D の見込み：exact は「2 次」（確からしさ 中）。var は「不規則」か「届かない位相が在る」（確からしさ 中の下：C の 45° の実装での値 0.47〜2.39 から。3 段目では、同じ見込みが外れた）。
    var が 45° で「2 次」以外なら：12 節の「変分の形でも 2 次」は、「傾き 1:2 の平面と円では 2 次、45° では位相に依る」に直す。「2 次」なら：C の実装との違い（四半分の面積の取り方など）を、文面の書き方の問題として 12.1 節に補う。

  4 段目の実行の記録（c7a17bd の後。約 105 秒）
    (Φ45) 密度比 1000、exact、θ = 0.0000：内部 1/16：3.74e-04・1.03e-04・2.54e-05・6.52e-06（次数 1.85・2.03・1.96）｜ 1/32 の次数 1.95・1.93・2.01
    (Φ45) 密度比 1000、exact、θ = 0.1234：内部 1/16：9.87e-02・2.76e-02・6.93e-03・1.78e-03（次数 1.84・1.99・1.96）｜ 1/32 の次数 1.91・1.92・2.00
    (Φ45) 密度比 1000、exact、θ = 0.3000：内部 1/16：1.29e-01・3.41e-02・8.96e-03・2.27e-03（次数 1.92・1.93・1.98）｜ 1/32 の次数 1.92・1.96・1.96
    (Φ45) 密度比 1000、exact、θ = 0.5000：内部 1/16：2.50e-03・6.26e-04・1.57e-04・3.93e-05（次数 2.00・2.00・2.00）｜ 1/32 の次数 2.00・2.00・2.00
    (Φ45) 密度比 1000、exact、θ = 0.7000：内部 1/16：1.07e-01・3.13e-02・8.61e-03・2.22e-03（次数 1.78・1.86・1.95）｜ 1/32 の次数 1.78・1.90・1.93
        最後の 2 組の次数：最小 1.86、最大 2.03
    (Φ45) 密度比 1000、var、θ = 0.0000：内部 1/16：3.74e-04・1.03e-04・2.54e-05・6.52e-06（次数 1.85・2.03・1.96）｜ 1/32 の次数 1.95・1.93・2.01
    (Φ45) 密度比 1000、var、θ = 0.1234：内部 1/16：1.00e-01・2.89e-02・7.35e-03・1.90e-03（次数 1.80・1.98・1.95）｜ 1/32 の次数 1.86・1.91・1.99
    (Φ45) 密度比 1000、var、θ = 0.3000：内部 1/16：1.41e-01・4.16e-02・1.13e-02・2.91e-03（次数 1.76・1.88・1.96）｜ 1/32 の次数 1.76・1.91・1.95
    (Φ45) 密度比 1000、var、θ = 0.5000：内部 1/16：1.08e-01・3.97e-02・1.17e-02・3.14e-03（次数 1.44・1.76・1.90）｜ 1/32 の次数 1.44・1.79・1.89
    (Φ45) 密度比 1000、var、θ = 0.7000：内部 1/16：1.18e-01・3.82e-02・1.09e-02・2.85e-03（次数 1.62・1.82・1.93）｜ 1/32 の次数 1.62・1.85・1.92
        最後の 2 組の次数：最小 1.76、最大 2.03
    読み（45°）：exact：2 次  var：2 次
    D の見込みの照合：exact「2 次」は当たり。var「不規則か、届かない位相が在る」は、45° でも外れ（5 つの位相の全てで、最後の 2 組が 1.76 以上）。
    var の最初の組（64 → 128）は 1.44〜1.85。θ = 0 では exact と var が同じ値（界面がセルの角を通り、割合が全て 0 か 1 か 1/2 にそろう位相）。
    C の実装で出た不規則さ（位相 0.1234 で 1.19・1.27・0.47）は、この台本では再現しない。違いの原因は、D は切り分けていない（C の実装を見ていない）。
"""

from __future__ import annotations

import importlib.util
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("v29", os.path.join(_here, "482_29_variational_issues.py"))
V29 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V29)
P27 = V29.P27
KMAX = 6
BAND = 1.5


def face_geometry(n, ratio, geo):
    """面ごとの：中心、法線・沿う向きの成分、線分の上の ρ の平均、界面の番号、界面に沿う座標、符号つきの法線の距離（重い相の側が負）。"""
    h = 1.0 / n
    i = np.arange(n)
    X, Y = np.meshgrid(i * h, i * h, indexing="ij")
    out = []
    geo.enter(n)
    try:
        for comp in (0, 1):
            if comp == 0:
                xc, yc = X, Y + 0.5 * h
                fl = geo.seg(X - 0.5 * h, Y + 0.5 * h, 0, h)
            else:
                xc, yc = X + 0.5 * h, Y
                fl = geo.seg(X + 0.5 * h, Y - 0.5 * h, 1, h)
            nx, ny = geo.normal(xc, yc)
            if geo.name == "plane":
                z = P27.A_ * xc + P27.B_ * yc
                d0 = np.mod(z - P27.XI[0] + 0.5, 1.0) - 0.5
                d1 = np.mod(z - P27.XI[1] + 0.5, 1.0) - 0.5
                iface = np.where(np.abs(d0) <= np.abs(d1), 0, 1)
                sd = np.where(iface == 0, -d0, d1) / P27.NORM        # 重い相は XI[0] ≤ z < XI[1]
                along = 2.0 * np.pi * yc
            else:
                r = np.hypot(xc - P27.CX, yc - P27.CY)
                iface = np.zeros_like(xc, dtype=int)
                sd = r - P27.RC
                along = np.arctan2(yc - P27.CY, xc - P27.CX)
            nf, sf = (nx, -ny) if comp == 0 else (ny, nx)
            out.append(dict(nf=nf.ravel(), sf=sf.ravel(), rl=(fl + (1.0 - fl) / ratio).ravel(), iface=iface.ravel(), along=along.ravel(), sd=sd.ravel(), heavy=(sd < 0.0).ravel()))
    finally:
        geo.leave()
    return {k: np.concatenate([out[0][k], out[1][k]]) for k in out[0]}


def basis(fg, sel):
    cols = []
    al, sd = fg["along"][sel], fg["sd"][sel]
    for kf in sorted(set(fg["iface"][sel])):
        on = (fg["iface"][sel] == kf).astype(float)
        trig = [np.ones_like(al)] + [f(k * al) for k in range(1, KMAX + 1) for f in (np.cos, np.sin)]
        for t in trig:
            for dep in (np.ones_like(sd), sd * fg["heavy"][sel], sd * (~fg["heavy"][sel])):
                cols.append(on * t * dep)
    return np.array(cols).T


def fit_residual(kappa, fg, sel, area_rho, kind):
    Phi = basis(fg, sel)
    nf, sf = fg["nf"][sel][:, None], fg["sf"][sel][:, None]
    if kind == "W":
        A = np.hstack([fg["rl"][sel][:, None] * nf * Phi, sf * Phi])
    elif kind == "U":
        A = np.hstack([nf * Phi, sf * Phi])
    elif kind == "Ph":
        hv = fg["heavy"][sel][:, None].astype(float)
        A = np.hstack([hv * nf * Phi, (1.0 - hv) * nf * Phi, sf * Phi])
    else:
        A = np.hstack([area_rho[sel][:, None] * nf * Phi, sf * Phi])
    y = kappa[sel]
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    return float(np.linalg.norm(y - A @ coef) / np.linalg.norm(y)), A


def interior_weights(op):
    n = op["n"]
    h = 1.0 / n
    i = np.arange(n)
    X, Y = np.meshgrid(i * h, i * h, indexing="ij")
    cu = np.sin(2 * np.pi * (X + 0.3)) * np.cos(2 * np.pi * (Y + 0.5 * h))
    cv = 0.7 * np.cos(2 * np.pi * (X + 0.5 * h)) * np.sin(2 * np.pi * (Y + 0.1)) + 0.5
    cu = np.where(op["dist"][0] >= 1.0 / 16.0, cu, 0.0)
    cv = np.where(op["dist"][1] >= 1.0 / 16.0, cv, 0.0)
    return np.concatenate([cu.ravel(), cv.ravel()])


def kernel(n, ratio, geo, form):
    op = V29.build(n, ratio, geo, form)
    proj, _, lu = V29.projector(op)
    c = interior_weights(op)
    Gr, B = op["Gr"], op["B"]
    kappa = c - Gr @ lu.solve(Gr.T @ (B.T @ c), trans="T")       # Πᵀ c = c − G K⁻ᵀ Gᵀ 𝔹ᵀ c（exact は K が対称でないので、転置の解き）
    fg = face_geometry(n, ratio, geo)
    h = 1.0 / n
    dist = np.concatenate([op["dist"][0].ravel(), op["dist"][1].ravel()])
    sel = dist < BAND * h
    return op, proj, c, kappa, fg, sel


def residuals(n, ratio, geo, form, kinds=("W",)):
    op, proj, c, kappa, fg, sel = kernel(n, ratio, geo, form)
    return [fit_residual(kappa, fg, sel, op["m"], k)[0] for k in kinds]


GEOS = (("平面 θ=0.3", lambda: P27.PlaneGeo(0.3)), ("円", lambda: P27.CircleGeo()))


def tools():
    ok = {}
    r1 = [residuals(128, 1.0, gf(), form)[0] for _, gf in GEOS for form in ("geo", "var", "exact")]
    ok["T1"] = max(r1) <= 0.05
    print("(T1) 密度比 1、N = 128：W の残りの割合（平面・円 × geo・var・exact）%s  %s" % ("・".join("%.1e" % x for x in r1), "当たり" if ok["T1"] else "外れ"))
    op, proj, c, kappa, fg, sel = kernel(64, 1e3, P27.PlaneGeo(0.3), "exact")
    Phi = basis(fg, sel)
    rng = np.random.default_rng(5)
    a, b = Phi @ rng.standard_normal(Phi.shape[1]), Phi @ rng.standard_normal(Phi.shape[1])
    syn = np.zeros_like(kappa)
    syn[sel] = fg["rl"][sel] * fg["nf"][sel] * a + fg["sf"][sel] * b
    rw, ru = fit_residual(syn, fg, sel, op["m"], "W")[0], fit_residual(syn, fg, sel, op["m"], "U")[0]
    ok["T2"] = rw <= 1e-10 and ru >= 0.1
    print("(T2) 作った核（張り合わせ板の形、密度比 1e3）：W の残り %.1e、U の残り %.2f  %s" % (rw, ru, "当たり" if ok["T2"] else "外れ"))
    e = np.where(sel, rng.standard_normal(kappa.size), 0.0)
    lhs, rhs = float(kappa @ e), float(c @ proj(e))
    ok["T3"] = abs(lhs - rhs) <= 1e-9 * max(abs(lhs), abs(rhs))
    print("(T3) 随伴の整合：κ·e = %.10e、c·(Π e) = %.10e  %s" % (lhs, rhs, "当たり" if ok["T3"] else "外れ"))
    fin = all(np.isfinite(residuals(64, r, gf(), f_, ("W", "U", "Ph", "Ar"))).all() for r in (10.0, 1e3) for _, gf in GEOS for f_ in ("geo", "var", "exact"))
    ok["T4"] = bool(fin) and P27.XI == (0.25, 0.75)
    print("(T4) 通し（値は出さない）：有限 %s、XI の戻し %s  %s" % (fin, P27.XI == (0.25, 0.75), "当たり" if ok["T4"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in ok.items()))


def main():
    hit = {}
    W, O = {}, {}
    for gname, gf in GEOS:
        for ratio in (10.0, 1e3):
            for form in ("geo", "var", "exact"):
                w = [residuals(n, ratio, gf(), form)[0] for n in (64, 128, 256)]
                o = residuals(128, ratio, gf(), form, ("U", "Ph", "Ar"))
                W[(gname, ratio, form)], O[(gname, ratio, form)] = w, o
                print("(K) %s、密度比 %g、%s：W の残りの割合 %s（N = 64・128・256）｜ N = 128 での U %.3f、Ph %.3f、Ar %.3f" % (
                    gname, ratio, form, "・".join("%.3f" % x for x in w), o[0], o[1], o[2]), flush=True)
    gs = [g for g, _ in GEOS]
    hit["K1"] = all(W[(g, 1e3, "exact")][1] <= 0.2 and W[(g, 1e3, "exact")][1] / W[(g, 1e3, "exact")][2] >= 1.5 for g in gs)
    hit["K2"] = all(W[(g, 1e3, "geo")][1] >= 0.3 and O[(g, 1e3, "geo")][2] >= 0.2 for g in gs)
    hit["K3"] = all(O[(g, 1e3, "exact")][0] >= 0.5 and O[(g, 1e3, "exact")][1] >= 2.0 * W[(g, 1e3, "exact")][1] for g in gs)
    hit["K4"] = all(W[(g, 1e3, "var")][1] >= 1.5 * W[(g, 1e3, "exact")][1] for g in gs)
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in hit.items()))


# ----------------------------------------------------------- 位相を増やした、射影の形の次数の読み直し -----------------------------------------------------------
PHASES = (0.0, 0.1234, 0.25, 0.4, 0.6, 0.8)


def phase_tools():
    """C の確かめ（#513 の 7353620686：変分の形の次数が、位相に敏感）を受けた読み直しの、道具の行。"""
    import time
    ok = {}
    known = {("var", 0.0): 5.61e-02, ("exact", 0.0): 3.35e-03, ("var", 0.4): 3.52e-02}      # 順 28 の 6 段目の記録（N = 128、密度比 1e3、内部 1/16）
    got = {k: P27.tensor_solve(128, 1e3, P27.PlaneGeo(k[1]), k[0])[1] for k in known}
    ok["T5"] = all(abs(got[k] / known[k] - 1.0) <= 5e-3 for k in known)
    print("(T5) 順 28 の 6 段目の記録の再現（N = 128、密度比 1e3、内部 1/16）：%s  %s" % ("・".join("%.2e" % got[k] for k in known), "当たり" if ok["T5"] else "外れ"))
    t0 = time.time()
    v = P27.tensor_solve(512, 1e3, P27.PlaneGeo(0.1234), "var")
    ok["T6"] = bool(np.isfinite(v).all()) and P27.XI == (0.25, 0.75)
    print("(T6) N = 512 の通し（値は出さない）：有限 %s、%.0f 秒  %s" % (bool(np.isfinite(v).all()), time.time() - t0, "当たり" if ok["T6"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in ok.items()))


def phase_main():
    verdict = {}
    for ratio, ns in ((1e3, (64, 128, 256, 512)), (10.0, (64, 128, 256))):
        for form in ("exact", "var"):
            rows = []
            for th in PHASES:
                vals = np.array([P27.tensor_solve(n, ratio, P27.PlaneGeo(th), form) for n in ns])
                o = np.log2(vals[:-1] / vals[1:])
                rows.append((vals, o))
                print("(Φ) 密度比 %g、%s、θ = %.4f：内部 1/16：%s（次数 %s）｜ 1/32 の次数 %s" % (
                    ratio, form, th, "・".join("%.2e" % x for x in vals[:, 1]), "・".join("%.2f" % x for x in o[:, 1]), "・".join("%.2f" % x for x in o[:, 0])), flush=True)
            mean_err = np.mean([r_[0][:, 1] for r_ in rows], axis=0)
            mo = np.log2(mean_err[:-1] / mean_err[1:])
            last2 = np.array([r_[1][-2:, 1] for r_ in rows])
            print("    位相の平均の誤差 %s（次数 %s）。最後の 2 組の次数：最小 %.2f、最大 %.2f" % ("・".join("%.2e" % x for x in mean_err), "・".join("%.2f" % x for x in mo), last2.min(), last2.max()), flush=True)
            if (last2 >= 1.7).all():
                verdict[(ratio, form)] = "2 次"
            elif (last2.mean(axis=1) <= 1.4).any():
                verdict[(ratio, form)] = "2 次に届かない位相が在る"
            else:
                verdict[(ratio, form)] = "位相に依って不規則（2 次とは言えない）"
    print("読み：" + "  ".join("密度比 %g・%s：%s" % (k_[0], k_[1], v_) for k_, v_ in verdict.items()))


# ----------------------------------------------------------- 45° の界面（C の確かめと同じ傾き） -----------------------------------------------------------
PHASES45 = (0.0, 0.1234, 0.3, 0.5, 0.7)


def set_slope(a, b):
    """界面の法線の向きを (a, b) に替える（順 23・27 の台本の、モジュールの変数を両方とも替える）。"""
    for mod in (P27, P27.MT):
        mod.A_, mod.B_, mod.NORM = float(a), float(b), float(np.hypot(a, b))


def slope_tools():
    ok = {}
    set_slope(1, 1)
    try:
        geo = P27.PlaneGeo(0.1234)
        e1 = [P27.tensor_solve(n, 1.0, geo, "var")[1] for n in (64, 128)]
        o1 = float(np.log2(e1[0] / e1[1]))
        tiny = max(e1) <= 1e-10                                  # 45° では、この場は密度比 1 で離散の式に厳密に乗る（誤差が丸め）
        # 区分的に 1 次の解への厳密さ（順 28 の T16 と同じ確かめを、45° で）
        n, ratio, Fn, T = 64, 1e3, 0.7, -0.4
        h = 1.0 / n
        geo.enter(n)
        try:
            i = np.arange(n)
            Xc, Yc = np.meshgrid((i + 0.5) * h, (i + 0.5) * h, indexing="ij")
            zc = P27.A_ * Xc + P27.B_ * Yc
            cum = P27._hcum(zc) + (zc - P27._hcum(zc)) / ratio
            pl = Fn * cum / P27.NORM + T * (-P27.B_ * Xc + P27.A_ * Yc) / P27.NORM
            X0, Y0 = np.meshgrid(i * h, i * h, indexing="ij")
            lam_u = geo.seg(X0, Y0, 1, h)
            ex_u = (P27.A_ / P27.NORM) * Fn + (lam_u + (1 - lam_u) * ratio) * (-P27.B_ / P27.NORM) * T
            L, Au, Av, _ = P27.tensor_solve(n, ratio, geo, "exact", want_ops=True)
            fu = (Au @ pl.ravel()).reshape(n, n)
            d16 = float(np.abs(fu - ex_u)[3:n - 3, 3:n - 3].max())
            Lv = P27.tensor_solve(n, ratio, geo, "var", want_ops=True)[0]
            sym = float(abs(Lv - Lv.T).max() / abs(Lv).max())
        finally:
            geo.leave()
        fin = all(np.isfinite(P27.tensor_solve(64, 1e3, P27.PlaneGeo(th), f_)).all() for th in PHASES45 for f_ in ("exact", "var"))
    finally:
        set_slope(1, 2)
    back = (P27.A_, P27.B_, P27.MT.A_, P27.MT.B_) == (1.0, 2.0, 1.0, 2.0) and abs(P27.NORM - np.sqrt(5.0)) < 1e-15
    ok["T7"] = (tiny or 1.8 <= o1 <= 2.2) and d16 <= 1e-9 and sym <= 1e-12
    print("(T7) 45°：密度比 1 の内部の誤差 %.1e・%.1e（丸めなら次数は読まない。次数 %.2f）、exact の面の流束の、区分的に 1 次の解との差 %.1e、var の対称からのずれ %.1e  %s" % (
        e1[0], e1[1], o1, d16, sym, "当たり" if ok["T7"] else "外れ"))
    ok["T8"] = bool(fin) and back
    print("(T8) 45° の通し（値は出さない）：有限 %s、傾きの戻し %s  %s" % (fin, back, "当たり" if ok["T8"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in ok.items()))


def slope_main():
    verdict = {}
    set_slope(1, 1)
    try:
        ns = (64, 128, 256, 512)
        for form in ("exact", "var"):
            rows = []
            for th in PHASES45:
                vals = np.array([P27.tensor_solve(n, 1e3, P27.PlaneGeo(th), form) for n in ns])
                o = np.log2(vals[:-1] / vals[1:])
                rows.append((vals, o))
                print("(Φ45) 密度比 1000、%s、θ = %.4f：内部 1/16：%s（次数 %s）｜ 1/32 の次数 %s" % (
                    form, th, "・".join("%.2e" % x for x in vals[:, 1]), "・".join("%.2f" % x for x in o[:, 1]), "・".join("%.2f" % x for x in o[:, 0])), flush=True)
            last2 = np.array([r_[1][-2:, 1] for r_ in rows])
            print("    最後の 2 組の次数：最小 %.2f、最大 %.2f" % (last2.min(), last2.max()), flush=True)
            if (last2 >= 1.7).all():
                verdict[form] = "2 次"
            elif (last2.mean(axis=1) <= 1.4).any():
                verdict[form] = "2 次に届かない位相が在る"
            else:
                verdict[form] = "位相に依って不規則（2 次とは言えない）"
    finally:
        set_slope(1, 2)
    print("読み（45°）：" + "  ".join("%s：%s" % kv for kv in verdict.items()))


if __name__ == "__main__":
    if "--slope-tools" in sys.argv:
        slope_tools()
    elif "--slope" in sys.argv:
        slope_main()
    elif "--tools" in sys.argv:
        tools()
    elif "--phase-tools" in sys.argv:
        phase_tools()
    elif "--phase" in sys.argv:
        phase_main()
    else:
        main()
