# 外部の既存の研究の調査：第 4 部 — CCD と二相の高次の離散の周辺の外部の知見（G-2：要旨の段）

- 版：0.2（2026-12-15、G）。研究 #654 の C の軽微 2 つ：Goodrich らの年（巻の年 2006・オンライン 2005）、Dukowicz・Kodis の要旨の出どころ（Crossref の abstract の欄）を書き足した。中身は変えていない。
- 版：0.1（2026-12-15、G）。研究 #640 の B 7734054305 の G-2（①・②・③）を 1 つにまとめた。中身は、#640 の G のコメント 7734255615（①）・7734699938（②）・7734852111（③）のまま。**新しい読み・導出は足していない**（表の文と出どころの印は、コメントのまま）。文の中の「①・②・③」は本ノートの 2・3・4 節を、「② の A'」は 3 節の A' を指す。ファイルの指定は基盤 #266 の F 7736475403。第 1〜3 部は [ノート157](157_external_survey.md)・[ノート158](158_external_survey_part2.md)・[ノート168](168_external_survey_part3.md)。
- **方式の名：文献の整理**（方式の結果ではない）。ここに挙げる外の方式は、どれも **CCD ではない**（SBP・DG・有限要素・有限体積・Hermite 法など）。
- **調べは、採用・凍結の解除ではない**（知見の整理まで。B の文の「安定化・セルの結合などの探索は、承認の外」を守る）。
- **確かめの区別**：〔要旨〕＝arXiv の API か Crossref に登録された要旨の原文（引用は短い語句）／〔書誌〕＝題・年・著者・DOI だけ確かめた（要旨が登録されていない。内容は題の範囲まで）／〔届かず〕／語〔見込み〕＝G の読み（C の確かめを経ていない）。**本文は、どれも読んでいない**。
- 公開のリポジトリなので、引用は短い語句にとどめた。外部の取得では、この研究の詳細を送っていない。

## 0. 結論（先に。全て〔見込み〕）
**第 1 回（①：CCD と Hermite 型・コンパクト差分と変分形式）**：「コンパクト差分（陰）と、整合の質量（積分の型）の Galerkin が同じ物になる」型の一次の文献は、探した範囲では見つからない（本ノートの 2 節の B）。Hermite 法は、点ごとに微分の値を運ぶ型で、境界・界面の扱いが開いている（要旨の語）。

**第 2 回（②：ALE・GCL・保存型の remap）**

1. **静止した格子の GCL は既に在る**（ノート 07）。動く格子の外の答えは 2 つ。
   - GCL を厳密にする（Yamaleev ら）。
   - SBP と整合する物質微分なら、GCL は安定に要らない（Lundquist ら）。
   どちらも**対角のノルムの SBP の上**の結果。CCD に移すには (O3)・(O5) が先に立つ。
2. **界面に合わせて格子を動かす（fitted ALE）**は、(O2) の前提を外す側。低次の有限要素では、体積の保存とエネルギーの減少が離散で証明されている（Garcke ら）。研究の中では `482_175` の (H4) で「範囲の外」。範囲を広げるかは B の判断（G は提案しない。記録だけ）。
3. **remap の外の結果は大域の総量の保存**。ノート 110 の局所の運動量とエネルギーの得失に、直接は答えていない。
4. **GCL ≠ 高い次数**（Cheng ら 2026）。「混ぜない 6 つ」の (1)・(2) と数値解の次数を分ける事と、同じ向き。

**第 3 回（③：非対角の質量の射影・小さく切られたセル・高密度比の時間の刻み・GPU の求解の費用）**

1. **非対角の質量の射影（(O5)）**：外の古典は「ほぼ整合の質量」（Gresho）。中の `640_ssigma2` の Schur の形（`K⁻¹` を反復の中で当てる）は、整合のまま射影する型。前処理は中でも外の要旨でも未設計・未読。
2. **小さく切られたセル**：外の答えは 3 つの型。
   - 条件数を抑える項を足す（ゴーストのペナルティ）
   - 圧力の空間を界面で拡げる（XFEM）
   - セルを一時に結合する（状態の再分配）
   1 つ目と 3 つ目は安定化・セルの結合で、**承認の外**（記録だけ）。2 つ目は (O1) の「圧力の側を替える」答えで、② の A' と同じ流れ。
3. **高密度比の時間の刻み**：外は「陰の表面張力で毛管の制限を破る」型が、密度比 1000 でも進んでいる（Janodet ら 2024）。要旨には時間の次数が無いので、研究の目的（時間の精度が先）への材料は本文の段で。
4. **GPU の費用**：外の要旨の観点は 2 つ。三角の解は GPU で遅い。高いコントラストに依らない前処理は在る（楕円型の模型）。中の U 系の直接解（逐次の塊の三重対角）の 3 次元 GPU の費用は、中の記録にも外の要旨にも数が無い。

## 1. いまの数学的な障害（G-1 の索引〔研究 #640 のコメント 7734192372〕の番号。本ノートで使う (O1)〜(O5)）
- (O1) **U 系の計量と P 系の重みの食い違い `1/(12θ)`**（定理 あ-1 ＝ S11・S13・S17）：CCD の内部（単位の計量）のモーメントの定数 1/24 が、相の端で計量の行の和をずらす。
- (O2) **漏れの下界**（F4）：1 本の陰な連立が界面をまたぐと、`λ_max ≥ r·漏れ`（CCD の減衰 0.46/セルは r に依らない）。
- (O3) **端の閉じ方の次数の上限**（S5・S8・外の Linders ら 2018：対角の計量なら端は内部の半分以下）。
- (O4) **節点の通過**（S19：全ての区間で積分の型の質量なら連続、2 次の模型）。
- (O5) **非対角の質量の射影の費用**（7732631555 の 2 節）。

## 2. 第 1 回（①）：CCD と Hermite 型の高次の再構築／コンパクト差分と、変分形式・積分の型の質量
### A. CCD と Hermite 型の高次の再構築
| 文献 | 種類 | 書いてある事〔要旨〕 | いまの障害との関係〔見込み〕 |
| --- | --- | --- | --- |
| **Chu・Fan**「A three-point combined compact difference scheme」J. Comput. Phys. 1998、DOI 10.1006/jcph.1998.5899 | 〔書誌〕（CCD の原典。要旨は Crossref に無い） | ― | ライブラリの CCD の出どころ。PCCD（ノート 91）は、この 6 次の CCD を原始関数に当てた物 |
| **Goodrich・Hagstrom・Lorenz**「Hermite methods for hyperbolic initial-boundary value problems」Math. Comp. 75（254）, 595–630、2006（巻の年。オンライン公開は 2005-12-16：Crossref の記録）（DOI 10.1090/S0025-5718-05-01808-9） | 〔要旨〕 | 「derivative data (or equivalently local polynomial expansions) are carried at each grid point. Time-stepping is achieved using staggered grids and Taylor series. We prove that methods using derivatives of order m in each coordinate direction are stable under m-independent CFL constraints and converge at order 2m + 1. **The stability proof relies on the fact that the Hermite interpolation process generally decreases a seminorm**」 | **CCD と同じ「各点に導関数を持つ（ジェット）」型**で、安定の証明が「Hermite 補間が半ノルムを減らす」性質に依る：**等式（部分積分）でなく、補間の縮小で安定を取る**型（Z3 の向きに近い）。ずらした格子（双対）を使う。界面・切られたセルは要旨に無い |
| **Vargas・Chan**「Variations on Hermite methods for wave propagation」（arXiv 1509.08012） | 〔要旨〕 | 「Hermite methods…combine Hermite interpolation and staggered (dual) grids to produce stable high order accurate schemes」・双対の格子を使わない 3 つの変形・「Computational evidence」・DG との結合 | 双対の格子を外す変形は**数値の証拠だけ**。DG との結合（幾何の柔軟さ）は、(O2)(O4) の界面の扱いの別の道の手がかり |
| **Vargas・Chan**「GPU acceleration of Hermite methods…」（arXiv 1609.09841） | 〔要旨〕 | 「the compact stencil of Hermite methods」・「the highly localized evolution operator…allows us to combine multi-stage time-stepping…incurring minimal accesses of global memory」 | **3 次元 GPU**（G-2 の ③）に関係：Hermite 型の局所の更新は GPU に向く。**CCD の陰な連立とは対照的**（(O5) と同じ側の懸念を持たない） |
| **Law・Appelö**「The Hermite–Taylor correction function method for Maxwell's equations」（arXiv 2210.07134） | 〔要旨〕 | Hermite–Taylor 法は周期の領域で効率・精度が高いが、「the lack of a systematic approach to implementing boundary conditions」で広く使われていなかった。境界の条件の系統的な扱いとして、補正関数法 | **(O3)（端の閉じ方）と同じ困難を、Hermite 型でも名指している**：導関数を持つ高次の方式で、端の扱いが要の障害 |
| **Law・Appelö**「The Hermite–Taylor correction function method for embedded boundary and Maxwell's interface problems」（arXiv 2301.01752） | 〔要旨〕 | 「evolves the fields and their derivatives through order m…This makes the development of a systematic approach to enforce boundary and interface conditions difficult」。補正関数法で、Hermite–Taylor 法を直に当てられない所を更新。「**Time derivatives of boundary and interface conditions, converted into spatial derivatives, are enforced**」で安定・刻みの制限を緩める。「problems with discontinuous solutions」を含む | **いまの障害に最も近い外の文献**：導関数（ジェット）を持つ高次の方式で、**埋め込みの界面の条件を、時間の微分を空間の微分に直して課す**（C の R5-2〔P-γ〕の「2 階のトレースを連続の式から読む」と同じ発想：連続の式を微分して高階の界面の値を決める）。**Maxwell（線形の波）**で、密度の跳び・保存・エネルギーの等式は要旨に無い |
| Hermite WENO（Shu の総説 Acta Numerica 2020、DOI 10.1017/S0962492920000057 ほか） | 〔書誌・要旨の一部〕 | ENO・WENO の総説 | 非線形の制限の型：いまの線形の構造の問いからは遠い（記録だけ） |
| **CIP（Yabe・Xiao・Utsumi「The constrained interpolation profile method for multiphase analysis」J. Comput. Phys. 2001、DOI 10.1006/jcph.2000.6625）・多モーメント有限体積（Deng・Xie・Xiao 2017、DOI 10.2514/1.J055581）** | 〔書誌〕（要旨は Crossref に無い） | ― | 値と導関数（Hermite）を運ぶ二相流の方式・セル平均と点の値の両方を持つ型：**PCCD（セル平均）と CCD（点の値）の間**の型。本文を読まないと、保存・エネルギーの扱いは書けない |

### B. コンパクト差分と、変分形式・積分の型の質量
| 文献 | 種類 | 書いてある事〔要旨〕 | いまの障害との関係〔見込み〕 |
| --- | --- | --- | --- |
| **Gassner**「A skew-symmetric discontinuous Galerkin spectral element discretization and its relation to SBP-SAT finite difference methods」SIAM J. Sci. Comput. 2013、DOI 10.1137/120890144 | 〔要旨〕 | 「the discontinuous Galerkin collocation spectral element method with Gauss–Lobatto points (DGSEM-GL) satisfies the discrete summation-by-parts (SBP) property and can thus be classified as an SBP-SAT scheme with a **diagonal norm operator**. In the same way, SBP-SAT finite difference schemes can be interpreted as discontinuous Galerkin-type methods with a corresponding weak formulation based on an inner-product formulation」 | **SBP の差分 ⇔ 変分形式（内積の弱形式）**の対応：**対角のノルム（集中の質量）**の場合。いまの 2 次の模型の「積分の型の質量（S18・S19）」は**集中でない（整合の質量）**側で、この対応の外。CCD（陰）に当たる変分形式は、要旨に無い |
| **Hicken・Del Rey Fernández・Zingg**（2016・前の表 7718042803）・同「Simultaneous approximation terms for multidimensional SBP operators」AIAA 2016、DOI 10.2514/6.2016-3971 | 前の回で本文の一部／〔書誌〕 | 対角のノルムの SBP の存在 ⇔ 正の重みの求積（2p − 1 次） | 対角（集中）の側。**密のノルム（整合の質量）と陰なコンパクトの対応**の一般の定理は、要旨・前に読んだ範囲に無い |
| **Lele**「Compact finite difference schemes with spectral-like resolution」J. Comput. Phys. 1992、DOI 10.1016/0021-9991(92)90324-R | 〔書誌〕 | ― | コンパクト差分の標準の出典（端の閉じ方を含む：本文は未読） |
- **「コンパクト差分（陰）と、整合の質量（積分の型）の Galerkin が同じ物になる」型の一次の文献は、今回の探した範囲では見つからない**（探した範囲：arXiv の検索〔compact・Galerkin・equivalence・finite difference／consistent mass・compact scheme／compact・finite element・mass〕と Crossref の書誌）。〔見込み：G の読み・未確認〕1 次の要素の整合の質量 `(1/6, 4/6, 1/6)` と 4 次の Padé の 1 階の微分の左辺 `(1/6, 4/6, 1/6)` の形は同じ：**「積分の型の質量 ＝ コンパクトの左辺の行列」**の対応が在るなら、(O1) の「CCD の内部は単位の計量」の前提を外す時の手がかりになる（G-1 の索引の 5 節：S8・S18・S19 の積分の型の質量）。**出典は無い**（確かめるなら C か D）。

## 3. 第 2 回（②）：ALE・移動する基底・離散の幾何の保存則（GCL）／保存型の remapping とエネルギー
### 段 0：研究の中に既に在る物（`origin/main` を grep した。手元の読み）
| 中の記録 | 書いてある事 | ② との関係 |
| --- | --- | --- |
| ノート 04・07（写像格子） | 計量は、場と同じ CCD／FCCD の演算子で座標を微分して作る。そのため、一様な場の微分が丸めの精度で保たれる（GCL）。 | **静止した写像格子の GCL は、既にライブラリに在る**。動く格子の GCL は無い。 |
| ノート 110（凍結の表 13 行：動く相別の制御体積での輸送）・`design/640_s0c` の 14・65 行 | 再構築の空間が区分定数に一致しない成分（`σ(Q) ≠ 1`）では、2 つの更新に得失がある。Galerkin は「エネルギーを増やさないが、局所の運動量は課さない」。運動量の Remap は「局所の運動量は厳密だが、エネルギーは保てない」。`σ = 1` なら 2 つは同じ演算子。**観測（1 次元・低次・N = 32）で、不可能性の定理ではない**。 | 下の B 節の「保存型の remap」は、この得失の外の版。 |
| `design/319` の 6 行・716 行 | エネルギーを増やさない高次（上流に寄せた補正と、小さい質量の側の制限）を、面ごとの判定で作れる。 | 外の「制約の最適化の remap」と同じ問いの、中の版。 |
| `design/482_175` の (H4) | 「閉じ方を物理の幅で広げる（界面の近くの格子を滑らかに変える）」は、**界面に合わせた格子の側で、固定の格子の外＝範囲の外**。 | 下の A 節の「界面に合わせる（fitted）」は、この範囲の外の側の実例。 |

### A. ALE・移動する基底・離散の GCL
| 文献 | 種類 | 書いてある事〔要旨〕 | いまの障害との関係〔見込み〕 |
| --- | --- | --- | --- |
| **Thomas・Lombard**「Geometric Conservation Law and Its Application to Flow Computations on Moving Grids」AIAA J. 1979、DOI 10.2514/3.61273 | 〔書誌〕 | ― | GCL の原典。ノート 07 の「同じ演算子で座標を微分する」は、この流れ（静止の場合）。 |
| **Farhat・Geuzaine・Grandmont**「The Discrete Geometric Conservation Law and the Nonlinear Stability of ALE Schemes…」J. Comput. Phys. 2001、DOI 10.1006/jcph.2001.6932／**Guillard・Farhat** CMAME 2000、DOI 10.1016/S0045-7825(00)00173-0 | 〔書誌〕 | ― | 離散の GCL と安定性の関係の標準の出典（本文は未読）。 |
| **Lundquist・Malan・Nordström**「A method-of-lines framework for energy stable arbitrary Lagrangian-Eulerian methods」arXiv 2302.06385 | 〔要旨〕 | 「an energy estimate derived in the physical coordinate system is equivalent to a semi-bounded property with respect to a stationary reference domain」。物質微分の歪対称の分け方を、「consistent with discrete summation-by-parts」に近似する。「discrete geometric conservation…can still be achieved in an automatic way…However, we stress that this is not necessary for stability」 | 動く格子のエネルギーの安定は、**SBP の性質**（部分積分の離散の版）から来る。GCL からは来ない。CCD は対角のノルムの SBP ではない（(O3)。非対角なら (O5) の費用）。そのため、この枠の前提を CCD が満たすかは開いている。 |
| **Yamaleev・Del Rey Fernández・Lou ら**「Entropy stable spectral collocation schemes for the 3-D Navier-Stokes equations on dynamic unstructured grids」arXiv 1812.10185 | 〔要旨〕 | 「the metric coefficients are approximated such that the geometric conservation laws (GCL) are satisfied exactly on both static and dynamic grids」・SBP の spectral collocation・「freestream preservation」 | ノート 07 の作り方の、**動く格子の版**（対角のノルムの SBP の上）。界面・密度の跳びは要旨に無い。 |
| **Fehn・Heinz・Wall ら**「High-order arbitrary Lagrangian-Eulerian discontinuous Galerkin methods for the incompressible Navier-Stokes equations」arXiv 2003.07166 | 〔要旨〕 | 「all weak forms and mass matrices are evaluated at the end of the current time step. This design ensures that the proposed formulations fulfill the geometric conservation law automatically」・射影型の解法でも形式の次数を保つ | 非圧縮・射影型で、**質量行列を時間の段の終わりで評価すると GCL が自動**になる。(O4)（節点の通過）は、格子が界面に合わせて動く時だけ当たる。固定の格子では当たらない。 |
| **Cheng・Cai・Qiu**「Transport Polynomial Exactness for Direct ALE-DG Methods with Nonsmooth mesh motion」arXiv 2610.15650 | 〔要旨〕 | 「can suffer severe order reduction under nonsmooth mesh motion despite satisfying the geometric conservation law」・「TPE(k)…a structural property stronger than the GCL」 | **GCL（定数を保つ）は、高い次数の十分条件ではない**。「混ぜない 6 つ」（その 132）で、自由流の保持と次数を別の語にする事と同じ向き。 |

#### A'. 二相流で、界面に合わせて格子を動かす物（`482_175` の (H4) の側）
| 文献 | 種類 | 書いてある事〔要旨〕 | 関係〔見込み〕 |
| --- | --- | --- | --- |
| **Barrett・Garcke・Nürnberg**「A Stable Parametric Finite Element Discretization of Two-Phase Navier–Stokes Flow」arXiv 1308.3335 | 〔要旨〕 | 界面は parametric FE。「enriching the pressure approximation space with the help of an XFEM function ensures good volume conservation」・「unconditionally stable」 | 固定の格子で界面を切る側。圧力の基底を界面で不連続に足す（XFEM）。(O1)（U 系と P 系の重みの食い違い）に対する、**圧力の空間の側を替える**という外の答え。低次の有限要素。 |
| **Garcke・Nürnberg・Zhao**「Structure-preserving discretizations of two-phase Navier-Stokes flow using fitted and unfitted approaches」arXiv 2212.08398 | 〔要旨〕 | 「volume preservation and energy decay are satisfied on the discrete level」・unfitted は Euler の弱形式、fitted は「a novel arbitrary Lagrangian-Eulerian (ALE) weak formulation」 | fitted なら、1 本の陰な連立が界面をまたがない。そのため (O2)（漏れの下界）の**前提「界面をまたぐ」を外した側**になる。下界に反する例ではない（前提の外）。費用は、格子の動きと界面の網の質。 |
| **Lei・Zheng・Zhu**「An energy-stable ALE-FEM with compensated tangential velocity for Navier-Stokes free-boundary flows」arXiv 2610.09301 | 〔要旨〕 | 「fully discrete scheme is well-posed, energy-dissipative」・表面張力の自由境界・接線の速度で節点を配り直す | 同上（自由境界）。界面の網の質を、接線の速度で保つ。 |

### B. 保存型の remapping とエネルギー
| 文献 | 種類 | 書いてある事〔要旨〕 | いまの障害との関係〔見込み〕 |
| --- | --- | --- | --- |
| **Dukowicz・Kodis**「Accurate Conservative Remapping (Rezoning) for Arbitrary Lagrangian-Eulerian Computations」SIAM J. Sci. Stat. Comput. 8（3）, 305–321、1987、DOI 10.1137/0908037 | 〔要旨〕（**Crossref の API の `works/10.1137/0908037` の `abstract` の欄**。出版社の頁の要旨は公開されていない） | 「the remapping may be carried out using an integral formulation…m_k = ∭_{V_k} ρ dV」・連続の式に似た PDE で運ぶ方法の欠点を避ける | **積分の型の remap**は、2 次の比較の模型（S\*）の「全ての区間で積分の型の質量」と同じ型の対象（質量を体積の積分で定める）。 |
| **Margolin・Shashkov**「Second-order sign-preserving conservative interpolation (remapping) on general grids」J. Comput. Phys. 2003、DOI 10.1016/s0021-9991(02)00033-5／**Shashkov・Wendroff**「The repair paradigm…」J. Comput. Phys. 2004、DOI 10.1016/j.jcp.2004.01.014 | 〔書誌〕 | ― | 2 次の符号を保つ remap と、保存を崩さずに上下限を直す「repair」の標準の出典。`design/319` の「小さい質量の側の制限」と同じ問い（本文は未読）。 |
| **Farrell・Piggott・Pain・Gorman**「Conservative interpolation between unstructured meshes via supermesh construction」CMAME 2009、DOI 10.1016/j.cma.2009.03.004 | 〔書誌〕 | ― | 網どうしの交わり（supermesh）の上の Galerkin の射影。**整合の質量の射影の費用**（(O5)）の外の実装の例。 |
| **Keith・Kim・Lazarov ら**「Remap for ALE Hydrodynamics via Direct Interpolation and Constraint Optimization」arXiv 2611.05327 | 〔要旨〕 | 「conserving global quantities such as volume, mass, momentum, and total energy」・補間の後に「a subsequent optimization step restores conservation while preserving physical bounds」 | 保つのは**大域の総量**で、局所の運動量ではない。ノート 110 の得失（局所の運動量とエネルギーの非増加）とは要求が違う。そのため、ノート 110 の観測に反する例ではない。 |
| **Lei・Cheng・Shu**「A high-order, conservative and positivity-preserving intersection-based remapping method…」arXiv 2506.18389 | 〔要旨〕 | 交わりに基づく remap・WENO の再構築・「strict conservation (with errors approaching machine precision)」・高次 | 非線形の制限の型（① の Hermite WENO と同じく、線形の構造の問いからは遠い）。記録だけ。 |

- **「remap の運動エネルギーの非増加を、局所の運動量の保存と同時に示した」型の要旨は、今回の探した範囲では見つからない**。探した範囲：arXiv の検索〔conservative remapping・kinetic energy／remap・total energy・conservation／energy stable・ALE・incompressible〕と、Crossref の書誌の検索 4 件。見つからない事は、無い事ではない。

## 4. 第 3 回（③）：非対角の質量の行列を使う圧力の射影／小さく切られたセル／高密度比での時間の刻み／3 次元 GPU の疎な求解の費用
### 段 0：研究の中に既に在る物（`origin/main` を grep した。手元の読み）
| 中の記録 | 書いてある事（短く） | ③ との関係 |
| --- | --- | --- |
| ノート 157 の 1 節・158 の 2 節 | 高い密度比に頑健な離散（質量と運動量の整合。1e3〜1e6 で崩れない例は実験） | C 節の「密度比」の外の調べは、既にここに在る。③ は時間の刻みだけを足す。 |
| ノート 158 の 3 節・4 節・5 節 | 3 節：高次の随伴の作用素と射影。4 節：非圧縮の高次の時間積分（指数 2 の DAE）。5 節：GFM・IIM・補正関数法 | A 節の射影の、随伴の側は既に在る。③ は「質量の行列が非対角の時」だけを足す。 |
| ノート 20（PR #35） | 表面張力の時間刻みの上限 `Δt² = (ρ_l+ρ_g)Δ³/(2πσ)`、Galusinski・Vigneaux 2008 の上限との関係 | C 節の毛管の刻みの、中の導出。 |
| ノート 09・16 | 幾何のマルチグリッドを GPU の融合した核にした（09）。分相の PPE を 1 回のマルチグリッドで解く事は、2 つの定数密度の問題を跳びの条件でつなぐ事と同じ（16） | D 節の、いまの GPU の求解。 |
| `design/640_ssigma2_subsystems.md` の 44・52・76 行 | U 系は、線ごとの塊の三重対角とトレースの縁取りで、直接に O(自由度) で解く。圧力は Schur の形 `𝒟K⁻¹𝒢 p = …` で、行列を組まない反復と前処理〔**未設計**〕。勾配を当てるのに、U 系の連立の転置を 1 回 解く。 | A 節・D 節の問いの、中の形。 |
| (O5)（7732631555 の 2 節） | 非対角の質量の射影の費用 | A 節の主題。 |

### A. 非対角の質量の行列を使う圧力の射影
| 文献 | 種類 | 書いてある事 | いまの障害との関係〔見込み〕 |
| --- | --- | --- | --- |
| **Gresho**「On the theory of semi-implicit projection methods for viscous incompressible flow and its implementation via a finite element method that also introduces a nearly consistent mass matrix」Part 1：IJNMF 1990、DOI 10.1002/fld.1650110509（Part 2 は同じ号の続き） | 〔要旨〕（Part 1） | 射影法の中間の速度の境界条件の問題を整理する（「which intermediate BCs…」）。題に「**nearly consistent mass matrix**」 | 整合の（非対角の）質量のままでは、射影の演算子 `D M⁻¹ G` が疎でなくなる。その妥協の古典が「ほぼ整合の質量」（題からの見込み。作り方は未読）。(O5) と同じ問い。 |
| **Guermond・Minev・Shen**「An overview of projection methods for incompressible flows」CMAME 2006、DOI 10.1016/j.cma.2005.10.010 | 〔書誌〕 | ― | 射影法の分類と時間の次数の標準の総説（ノート 158 の 4 節と重なる。本文は未読）。 |
| **Dodd・Ferrante**「A fast pressure-correction method for incompressible two-fluid flows」J. Comput. Phys. 2014、DOI 10.1016/j.jcp.2014.05.024 | 〔書誌〕 | ― | 二相の圧力の補正を速くする型（題の範囲まで）。時間の次数への影響は確かめていない。 |
- **「CCD のような陰の連立の質量（非対角）を、射影の中でそのまま使い、費用を示した」型の要旨は、今回の探した範囲では見つからない**。探した範囲：arXiv の検索〔consistent mass・projection method・incompressible／lumped mass・pressure・projection／mass matrix・not lumped〕と、Crossref の書誌の検索。
- 中の `640_ssigma2` の Schur の形（`K⁻¹` を反復の中で当てる）は、外の「整合の質量のまま射影する」の型に当たる〔見込み〕。外の文献で前処理の作り方を読むのは、本文の段になる。

### B. 小さく切られたセル（CutFEM・XFEM・セルの統合）
| 文献 | 種類 | 書いてある事〔要旨〕 | いまの障害との関係〔見込み〕 |
| --- | --- | --- | --- |
| **Burman**「Ghost penalty」C. R. Math. 2010、DOI 10.1016/j.crma.2010.10.006 | 〔要旨〕 | 「the condition number of the matrix can be upper bounded independently of how the domain boundary intersects the computational mesh, under rather weak assumptions」 | 小さく切られたセルの**条件数**の問題への答え。(O2) の漏れの下界とは別の量（条件数と漏れ）。 |
| **Claus・Kerfriden**「A CutFEM method for two-phase flow problems」arXiv 1806.10156 | 〔要旨〕 | 連続の内部のペナルティで、移流・圧力と速度の結合・切られた領域を、1 つの形で安定化する。「extended fictitious domains」・曲率の平滑化で「reduces spurious velocities」 | 二相の CutFEM の実例。安定化の項を足す型なので、**探索は承認の外**（記録だけ）。 |
| **Frachon・Nilsson・Zahedi**「Divergence-free cut finite element methods for Stokes flow」arXiv 2304.14230 | 〔要旨〕 | H(div) の要素（BDM・RT）で、「pointwise divergence-free velocity fields, and produce well-posed linear systems, regardless of the boundary's position」・「mixed ghost penalty…to preserve the divergence-free property」 | 発散が 0 である事を、切られたセルの上でも保つ。単相の Stokes で、界面の跳びは要旨に無い。 |
| **Groß・Reusken**「An extended pressure finite element space for two-phase incompressible flows with surface tension」J. Comput. Phys. 2007、DOI 10.1016/j.jcp.2006.12.021 | 〔書誌〕 | ― | 圧力の空間を界面で拡げる（XFEM）型の標準の出典（題から）。 |
| **Barrett・Garcke・Nürnberg**「Eliminating Spurious Velocities with a Stable Approximation of Viscous Incompressible Two-Phase Stokes Flow」arXiv 1306.2192 | 〔要旨〕 | 「on using a simple XFEM pressure space enrichment, we obtain exact volume conservation for the two phase regions」・「unconditionally stable」・spurious velocities を除く | (O1)（U 系と P 系の重みの食い違い）に、**圧力の空間を界面で不連続に足す**事で答える型（② の A' と同じ著者）。低次の有限要素。 |
| **Berger・Giuliani**「A state redistribution algorithm for finite volume schemes on cut cell meshes」arXiv 2005.05734／同「A new provably stable weighted state redistribution algorithm」arXiv 2308.16332 | 〔要旨〕 | 切られたセルを「temporarily merging them into larger, possibly overlapping neighborhoods」・「maintains conservation and accuracy」。後者は「provably monotone, total variation diminishing, and GKS stable in many situations」 | 有限体積の、小さいセルの時間の刻みの制限を外す型。**セルの結合なので、探索は承認の外**（記録だけ）。 |

### C. 高密度比での時間の刻み
| 文献 | 種類 | 書いてある事〔要旨〕 | 関係〔見込み〕 |
| --- | --- | --- | --- |
| **Denner・van Wachem**「Numerical time-step restrictions as a result of capillary waves」J. Comput. Phys. 2015、DOI 10.1016/j.jcp.2015.01.021 | 〔書誌〕 | ― | 毛管の刻みの制限の標準の出典。ノート 20 の導出と照らすのは本文の段。 |
| **Denner・Evrard・van Wachem**「Breaching the capillary time-step constraint using a coupled VOF method with implicit surface tension」arXiv 2203.01963 | 〔要旨〕 | 界面の移流を、運動量・連続の式と「in a single system of linearised equations」で解く。CSF の曲率と色関数の勾配を陰に扱う | 表面張力を陰にすると、時間の形が変わる（G2 の時間の形の空欄に掛かる）。次数は要旨に無い。 |
| **Janodet・van Wachem・Denner**「A fully-coupled algorithm with implicit surface tension treatment for interfacial flows with large density ratios」arXiv 2410.17757 | 〔要旨〕 | 前の型は「limited to uniform density and viscosity fields」。密度を色関数に対して陰に扱い、「interfacial flows with large density and viscosity ratios can be simulated and energy conservation is ensured, even with a time step larger than the capillary time-step constraint」 | **高い密度比と陰の表面張力を、同じ連立で扱った**例。時間の次数は要旨に無い。研究の目的（時間の精度が先）には、刻みの大きさより次数の記録が要る。 |
| **Yamashita・Matsushita・Suekane ら**「Weakly Compressible Subcycling for Accelerating Simulations of Surface-Tension-Dominated Incompressible Two-Phase Flows」arXiv 2608.23110 | 〔要旨〕 | 弱圧縮の副段で、毛管の刻みの制限を緩める。8.6 倍の加速 | 速さの型。研究の目的（精度が先、速さは指標）からは遠い（記録だけ）。 |

### D. 3 次元 GPU の疎な求解の費用
| 文献 | 種類 | 書いてある事〔要旨〕 | 関係〔見込み〕 |
| --- | --- | --- | --- |
| **Naumov ら**「AmgX: A Library for GPU Accelerated Algebraic Multigrid and Preconditioned Iterative Methods」SIAM J. Sci. Comput. 2015、DOI 10.1137/140980260 | 〔要旨〕 | 分散の AMG（古典・集約）と、block-Jacobi・Gauss–Seidel・ILU などの平滑化・前処理を、GPU に置き換えて使える | 行列を組む型。中の Schur の形（行列を組まない）には、そのままは当たらない。 |
| **Thomas・Carr・Mullowney ら**「ILU Smoothers for Low Mach Navier-Stokes Pressure Solvers」arXiv 2111.09512 | 〔要旨〕 | 「the requisite direct triangular solves are comparatively slow on GPUs」。行の尺度づけで、逐次の解を速く収束する Richardson に替える | GPU では**三角の解（逐次）が遅い**。中の U 系の「線ごとの塊の三重対角」も逐次の型なので、GPU の費用の見積もりに要る観点。 |
| **Zhong・Fu・Zhong**「A Massively Parallel Three-Grid Multiscale Preconditioner on GPUs for High-Contrast Flow Problems」arXiv 2612.13407 | 〔要旨〕 | 粗い空間を高い係数の連結成分から直接作る。「the condition number of the two-grid preconditioner is bounded independently of the contrast and of the problem size」・設定と解の全てが GPU | 密度比 1000 は、圧力の式の**係数の高いコントラスト**。コントラストに依らない前処理の例（楕円型の模型。二相の流れの中での試しは要旨に無い）。 |
| **MacLachlan・Tang・Vuik**「Fast and robust solvers for pressure-correction in bubbly flow problems」J. Comput. Phys. 2008、DOI 10.1016/j.jcp.2008.07.022 | 〔書誌〕 | ― | 気泡の流れ（密度の跳び）の圧力の補正の解法の頑健さ（題から）。本文は未読。 |

## 5. 定式化と理論的根拠
- 無い：このノートは要旨の段の文献の整理で、式の導出を足していない。障害 (O1)〜(O5) の式と前提は、G-1 の索引（研究 #640 7734192372）と、そこが指す文書（定理 あ-1・ノート 95 の漏れの下界など）にある。

## 6. 読みの限り・主張の区別
- 全ての文献は**要旨か書誌だけ**。本文の定理（前提・範囲）は読んでいない。要旨に無い事（界面・密度の跳び・保存・エネルギー・CCD との組み合わせ・時間の次数・局所の運動量）は「要旨に無い」で、「無い」ではない。
- 「探した範囲では見つからない」の行は、書いた検索の語の範囲だけの事で、無い事の証明ではない。
- 〔見込み〕の列（障害との関係・まとめ）は G の読みで、C の独立の確かめを経ていない。採用・棄却・凍結の解除の根拠に使わない。
- 本文の段（どれを読むか）は B の判断（研究 #640）。
