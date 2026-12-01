"""design/343 の H1（#343 の 2026-12-01 の再開：密度の不連続をまたぐ作用素）の模型。小さい行列と 1 次元の模型だけ（ソルバーは動かさない）。
**期待と読みは、流す前に、このコミットに固定して push する。**

補題（design/367 の 1 節）：‖M_a^{1/2} B M_b^{−1/2}‖₂ ≥ max |b_ij| √(m_{a,i}/m_{b,j})。

(A1) (L2)：T = I − N（design/319 の M.3 節の (M4)。`319_mac_primary.centroid` と同じ T と質量を組み直す：最大の固有値が、もとの関数の値と相対 1e-10 で一致）
     期待：密度比 1e3・1e6 のそれぞれで、固有値が最大の位置（20 通りのうち）で、補題の下界（非対角の成分の max |T_jk|² m_j/m_k）÷ 固有値 が 0.25〜1。
           その成分は、行の質量 ÷ 列の質量 ≥ 10（重い行・軽い列）
(A2) (L3)：相ごとの圧力の射影（design/343 の 8 節。`343_projection.setup`・`projector`。N = 64、波数 1・4・16、界面の位置 23 通り）
     期待：密度比 1e6 の 3 つの波数のそれぞれで、ノルムが最大の位置で、(a) 質量で重みづけた行列の最大の成分 ÷ ノルム ≥ 0.5、
           (b) その成分は「行：界面をまたぐ y の面、列：切られた x の面の軽い相の部分」、(c) 射影の行列のその成分の絶対値 ÷ (2 sin(kh/2) a_L) が 0.5〜1.2
     (A2′) 随伴の勾配の射影（質量の内積で直交）：全ての成分で |Π_ij| √(m_i/m_j) ≤ 1 + 1e-9、かつ m_i Π_ij = m_j conj(Π_ji)（相対 1e-9）
(B)  十分条件の確かめ（定理：帯の幅 p の行列で、全ての成分が |b_ij| ≤ K √(m_j/m_i) なら、質量のノルムは (2p + 1) K 以下。Schur の判定）
     乱数の帯の行列（N = 64、p = 2、質量は 1 と 1e-6 の間の乱数、成分は上限の ± 乱数倍）200 個。期待：ノルム ≤ (2p + 1) K
(C)  候補 (i)：質量の比で重みづけた結合（輸送。1 次元・1 回の掃過・算術の双対の質量。`180_models.masses` と同じ質量と流束）
     運ぶ値 ŵ = w_G + δ、a = w_D − w_G、b = w_G − w_U、ω₀ = (2 − C)/3、g_D = min(1, m_D/m_G)、g_U = min(1, m_U/m_G)（掃過の前の質量）
       ω_a = g_D [ω₀ + (1 − ω₀)(1 − g_U)]、 ω_b = g_U [(1 − ω₀) + ω₀ (1 − g_D)]、 β_G = (m_G − 𝓜_出)/𝓜_出
       **K-C：δ = min(1, β_G) × ½ (1 − C)(ω_a a + ω_b b)**
     （質量が等しければ N3 の形。D が軽ければ b だけ〔上流側の片側 2 次〕、U が軽ければ a だけ、両方軽ければ提供側の値。線形）
     対照：donor（提供側の値）、K-A（design/180 の 5 本目の 2.3 節の形：始めの密度が一様な所だけ N3、帯は提供側の値）、N3（密度比 1 だけ）
     初めの値と参照は、双対の制御体積の、質量で重みづけた平均（厳密な積分）。滑らかな場 w = sin 2πx と、**界面に折れのある場**
     w = sin 2πx + 0.5 k(x)（k は、帯の中で傾き 1、外で傾き −2/3 の折れ線：折れは 2 つの界面の上で、界面と一緒に動く）
     有界性：N = 64、帯 16 セル、並進 30 セル分、C = 0.1・0.25・0.5、位置 0・0.3・0.5。精度：帯 [0.2, 0.6]、並進 0.37、C = 0.4、N = 64〜1024
     行列のノルム：N = 64、C = 0.25、256 ステップ、位置 0・0.3 h
     期待：(C1) 一様な w のずれ ≤ 10 r ε
           (C2) **K-C の行列のノルム（256 ステップの間の最大）：密度比 1e3・1e6 の値が、密度比 1 の値の 2 倍以内、かつ 1e6 の値が 1e3 の値の 2 倍以内**
                （design/180_r2_candidates.md の 4.1 節の (d) の線。根拠：成分の条件を、作りで満たす：中）
           (C3) K-C の最大値の増え方（密度比 1e3・1e6）：密度比 1 の値の 1.05 倍以内（弱い：線形で制限が無い）
           (C4) 滑らかな場、密度比 1e3・1e6：K-C の最大の誤差の次数（512 → 1024）≥ 1.5、L1 の次数 ≥ 1.8（弱い〜中）。
                K-C の最大の誤差 ≤ 0.5 × K-A の最大の誤差（N = 512、密度比 1e3。弱い）
           (C5) 折れのある場：密度比 1（全ての面が N3）と、密度比 1e3 の K-C の、最大の誤差の次数（512 → 1024）が 0.7〜1.3
                （読み：軽い行は、折れをまたいで N3 を使う：折れの所で 1 次。弱い）。K-A・donor の値は記録
     読み（H1 の打ち切りの条件〔質量のノルムの有界性と、界面の近くの 2 次以上〕への、候補 (i) の当て方。流す前に固定）
       (C2) が当たり、かつ 滑らかな場の最大の誤差の次数（密度比 1e3・1e6 とも）≥ 1.8 → 「有界で、滑らかな場では界面の近くも 2 次」
       (C2) が当たり、次数が 1.8 未満 → 「有界だが、2 次に届かない」（次数を書く）
       (C2) が外れ → 「質量のノルムの有界性を満たさない」
(D)  予測の段の移流の率と、C1・C2（#343 への F の引き渡し：C1 の形に、密度の跳びをまたぐ結合が入っていないか）。同じ 1 次元の模型・提供側の値
     予測の段（移流だけ。連成の求解は無い）：U^h = uⁿ + (τ/2) R uⁿ、(R u)_i = (𝓜̇_入,i/m_i)(u_{i−1} − u_i)、𝓜̇ は面のすぐ上流の密度 × 速さ（Δt → 0 の形）
     T（いまの輸送）：m′u⋆ = m u − Δ(𝓜 u_提供側)。C2：m′u⋆ = m u − Δ(𝓜 U^h_提供側)。
     C1：m′u⋆ = m′T(u) − Δ(𝓜 θ ξ)、ξ = U^h_提供側 − u_提供側、θ_e = min(θ_提供側, θ_受け取る側)、θ_X = min(m, m′)_X/max(m, m′)_X
     量：1 ステップの行列の積の、質量の内積のノルムの、256 ステップの間の最大。N = 64、C = 0.25、位置 0・0.3 h、密度比 1e3・1e4・1e5・1e6
     期待：(D1) 予測の段の行列 I + (τ/2) R の質量のノルム：密度比 1e6 で 20 以上、1e6 ÷ 1e3 が 20〜45（√1000 = 31.6）。最大の成分は「軽い行・重い列」
                （導出：重い相の前の、軽い制御体積の行の係数は r C/4：質量で重みづけて (C/4) √(2r)）
           (D2) T：1 + 1e-9 以下。 (D3) C2：密度比 1e6 で 10 以上
           (D4) C1：**予測しない**。読み（流す前に固定）：密度比 1e6 の値 ≥ 2、かつ 1e6 ÷ 1e3 ≥ 2 → 「この線形の模型でも、C1 は密度比とともに増える」
                全ての値 ≤ 1.5 → 「この模型では、出ない」。それ以外 → 「確かめられない」
限界   1 次元・1 回の掃過・格子にそろう帯・一様な並進・受動的な量。(D) は、連成の段（粘性・圧力）を含まない。候補 (i) は線形の形（制限なし）。

結果（期待のコミット 81a6e67 の後）：当たり 7、外れ 4。
  (A1) 当たり：(L2) の最大の固有値 11.13・9250 に対し、補題の下界 9.21・9248（比 0.83・1.00）。行の質量 ÷ 列の質量 321・3.2e5
  (A2) 当たり：(L3) のノルム 24・90・293（密度比 1e6、波数 1・4・16）に対し、最大の成分 23.4・81・201（比 0.97・0.90・0.69）。
       行は y の面（質量 0.25・0.2）、列は軽い相の部分。|Π_ij| ÷ (2 sin(kh/2) a_L) = 0.95・0.83・0.58
  (A2′)・(B) 当たり。(C1)・(C2)・(C3) 当たり：K-C の行列のノルム 1.0148・1.0145（位置 0）、1.0121・1.0118（0.3 h）。最大値の増え方 1.0003
  **(C4) 外れ**：K-C の最大の誤差の次数 0.76（期待 1.5 以上）、L1 1.50（期待 1.8 以上）。大きさは K-A の 0.31 倍（期待 0.5 以下：ここは当たり）
       固定した読み：候補 (i) は「有界だが、2 次に届かない」
  **(C5) 外れ**：折れのある場の最大の誤差の次数は、密度比 1 で 0.59（期待 0.7〜1.3）、1e3 で 0.77
  **(D1) 外れ**：予測の段の質量のノルムは 61.6・624・6249・6.25e4 で、**密度比に比例**（期待は平方根）。最大は、軽い行の**対角**の成分 1 − r C/4
       （D の導出は、対角を数えていなかった）。重みつきの非対角の最大は 88.4（導出の (C/4)√(2r) のとおり）
  (D2) 当たり。**(D3) 外れ**：C2 は、位置 0 で 6.9e54〜1.4e248、**位置 0.3 h では 1.000**（期待は、両方で 10 以上）。結果の後の確かめ：r C/4 の係数は、
       界面がセルの面の上にあるステップだけに出る（位置 0 では 4 ステップに 1 回。位置 0.3 h の列 0.3・0.55・0.8・0.05 では出ない）
  (D4) C1 は、全ての密度比・位置で 1.000：固定した読みは「この模型では、出ない」

追加の行（`--post`。**上の結果を見た後に足した。期待は、流す前に、このコミットに固定して push する**）。(C4) の外れの場所と型の確かめ
  D の読み（結果の後。確かめる前）：保存する形では、重い相の運動量の流束の誤差は、重い相が出ていった後の制御体積に残り、そこの軽い質量で
  割られる：軽い相の速度の誤差は、重い側の流束の誤差の、密度比倍になる。最大の誤差は、後ろの界面のすぐ後ろの、軽い制御体積にある
  (Q1) 場所：K-C、滑らかな場、密度比 1e3、N = 512・1024 の最大の誤差は、終わりの時刻の質量が軽い相の純相の 2 倍以下の制御体積にあり、
       その位置は、後ろの界面（帯の始まり a）の後ろ 6 セル〜前 2 セルの間（弱い〜中）
  (Q2) 重い制御体積（終わりの質量が重い相の純相の半分以上）に限った最大の誤差の次数（512 → 1024）：K-C は 1.8 以上、K-A は 0.7〜1.3（弱い〜中）
  (Q3) 質量で重みづけた L2 の誤差 sqrt(Σ m e²/Σ m) の次数（512 → 1024）：K-C は 1.8 以上、K-A は 1.0〜1.7（弱い〜中）
  (Q4) 密度比への依存（N = 512）：K-C の最大の誤差は、密度比 10 で、密度比 1e3 の 0.2 倍以下（弱い）
  (Q5) β の重み min(1, β) を外した形（K-C0）：有界でなくなる（行列のノルムが、密度比 1e6 で 2 以上、または、最大値の増え方が 1.05 を超える。中）。
       その滑らかな場の最大の誤差の次数は、記録

結果（追加の行。期待のコミット 542cc18 の後）：(Q5) だけ当たり、**(Q1)〜(Q4) は外れ：D の読み（軽い相の、後ろの界面の後ろに残る）は、合わなかった**
  (Q1) 外れ：最大の誤差は、**前の界面の 1.6〜1.8 セル前**の、軽い制御体積。 (Q2) 外れ：重い制御体積に限っても、K-C の次数は 0.41（K-A は 0.77）
  (Q3) 外れ：質量で重みづけた L2 の次数は、K-C 0.94、K-A 1.30。 (Q4) 外れ：密度比 10 の最大の誤差は、密度比 1e3 の 0.76 倍（密度比にほとんど依らない）
  (Q5) 当たり：β の重みを外すと、行列のノルム 8.3・262（密度比 1e3・1e6）、最大値の増え方 18・1.9e4

2 回目の追加の行（`--post2`。**(Q1)〜(Q4) の外れを見た後に足した。期待は、流す前に、このコミットに固定して push する**）
  D の導出（確かめる前）：算術の双対の形では、双対の面 d の質量の流束は、2 つのセルの面の流束の平均 ½(Mr_d + Mr_{d+1}) で、運ぶ値は 1 つ。
  セルの面 x_{d+1}（双対 d の中心）と x_{d+2}（双対 d + 1 の中心）の掃過の区間は、h だけ離れている。2 つの流束が等しければ、平均の評価点は、
  双対の面から C h/2 上流で、δ = ½(1 − C) × 傾き × h が、それに当たる。**密度の跳びでは 2 つの流束が違い、質量の流束で重みづけた評価点は
  x_{d+1} − C h/2 + ξ h、ξ = Mr_{d+1}/(Mr_d + Mr_{d+1})** である。½(1 − C) をそのまま使うと、運ぶ値に (½ − ξ) × 傾き × h の、**1 次の誤差**が入る
  （再構成の次数に依らない。密度比が 10 でも ξ = 1/11：(Q4) と合う。前の界面で大きい：(Q1) と合う）
  **K-C′：δ = min(1, β_G) × (ξ − C/2) × (ω_a a + ω_b b)**（ω_a・ω_b・β は K-C と同じ。一様な質量では ξ = ½ で、K-C と同じ）
  期待：(R1) K-C′：一様な w のずれ ≤ 10 r ε。行列のノルムは、密度比 1 の値の 2 倍以内、1e6 は 1e3 の 2 倍以内。最大値の増え方は、密度比 1 の値の 1.05 倍以内
        (R2) 滑らかな場、密度比 1e3・1e6：K-C′ の最大の誤差の次数（512 → 1024）≥ 1.5。密度比 1e3 で、重い制御体積の最大の誤差の次数 ≥ 1.8、
             質量で重みづけた L2 の次数 ≥ 1.8、最大の誤差（N = 512）≤ 0.3 × K-C の値（中：導出から）
        (R3) 読み（(C) と同じ表を K-C′ に当てる）：(R1) のノルムの条件が当たり、最大の誤差の次数（密度比 1e3・1e6）≥ 1.8 → 「有界で、滑らかな場では界面の近くも 2 次」／
             当たり、1.8 未満 → 「有界だが、2 次に届かない」／外れ → 「有界性を満たさない」
        (R4) 記録：折れのある場での K-C′ の次数（予測しない）

結果（2 回目の追加の行。期待のコミット 0a3ea48 の後）：**(R1)・(R2) とも外れ。K-C′ は、不安定**
  行列のノルム 435・455（位置 0。密度比 1e3・1e6：密度比に依らず大きい）、最大値の増え方 93・95。誤差は、格子を細かくすると増える（最大 37 → 1.5e4）。
  固定した読み：「有界性を満たさない」。**D の導出から作った直しは、成り立たない。導出（評価点のずれが原因）は、この行では確かめられなかった**
  （評価点を双対の中心より上流に取る係数 ξ − C/2 < 0 が、不安定にした、と読めるが、確かめていない）。**新しい直しは、足さない。**

3 回目の追加の行（`--post3`。**直しは足さない。導出だけを、既にある別の形で確かめる。期待は、流す前に、このコミットに固定して push する**）
  幾何の双対の形（`180_models.masses` の "geo"：制御体積は [x_{d+1} − h/2, x_{d+1} + h/2]、質量はその区間の積分、流束は、その面の掃過の区間
  1 つから）には、2 つの流束の平均が無いので、評価点のずれが無い。K-C の式は、そのまま（質量だけ、幾何の質量）。参照は、同じ区間の、質量で重みづけた平均
  (S1) **D の導出が正しければ**：幾何の形の K-C で、滑らかな場・密度比 1e3 の最大の誤差の次数（512 → 1024）≥ 1.5、重い制御体積の次数 ≥ 1.8。
       読み（流す前に固定）：両方満たす → 「算術の双対の流束の平均が、界面の近くの次数を落としている（模型）」。
       どちらも、算術の形の値（0.76・0.41）から 0.3 以上は上がらない → 「導出は合わない。原因は未特定」。それ以外 → 「確かめられない」
  (S2) 記録：幾何の形の K-C の行列のノルム（密度比 1・1e3・1e6、位置 0・0.3 h）と、最大値の増え方（予測しない）

結果（3 回目の追加の行。読みのコミット 90fd206 の後）：幾何の形の K-C でも、最大の誤差の次数 0.72、重い制御体積 0.40（算術の形：0.76・0.41）。
  固定した読み：**「導出は合わない。原因は未特定」**。幾何の形の行列のノルムは 1.011・1.012（位置 0）、1.005（0.3 h）：有界

4 回目の追加の行（`--post4`。**記録の行：仮説も直しも足さない。どこで局所の誤差が大きいかを、直接測る。読み方は、流す前に、このコミットに固定**）
  1 ステップの局所の誤差：厳密な初めの値（質量で重みづけた平均）から 1 ステップ進めた値と、1 ステップ後の厳密な値の差 e¹。
  K-C・K-A・donor、算術の双対の形、滑らかな場、密度比 1e3、C = 0.4、N = 512・1024、帯の位置は [0.2 + s h, 0.6 + s h)、s = 0・0.25・0.5・0.75 の最大
  制御体積の組（ステップの前の質量で分ける）：(i) 混ざった制御体積（質量が、2 つの純相の値のどちらとも 1e-9 以上違う）、
    (ii) 界面から 3 つ以内の、純相の重い制御体積、(iii) 同じく純相の軽い制御体積、(iv) それ以外（内部）
  量：組ごとの max|e¹| ÷ (C h)（1 ステップで運ぶ距離あたりの誤差：p 次の形なら h^p）。N = 512 → 1024 の比から、組ごとの次数 p
  読み方：p を、組ごとに書く。p が 0.5 未満の組を「0 次（格子を細かくしても、1 ステップの誤差が運ぶ距離に比例して残る）」、0.5〜1.5 を「1 次」、
    1.5 以上を「2 次以上」と呼ぶ。D の見込み（弱い）：(iv) は 2 次以上、(i) は 1 次以下

結果（4 回目の追加の行。読みのコミット 798934c の後。max|e¹| ÷ (C h)：N = 512 → 1024 と、次数 p）
  donor：(i) 2.70 → 2.61（0.05）、(ii) 0.527 → 0.512（0.04）、(iii) 4.52 → 4.62（−0.03）、(iv) 2.31e-2 → 1.16e-2（1.00）
  K-A  ：(i) 2.70 → 2.61（0.05）、(ii) 1.55 → 1.54（0.01）、(iii) 4.52 → 4.62（−0.03）、(iv) 6.50e-7 → 8.13e-8（3.00）
  K-C  ：(i) 3.15 → 3.05（0.05）、(ii) 0.309 → 0.325（−0.07）、(iii) 5.86 → 5.98（−0.03）、(iv) 6.50e-7 → 8.13e-8（3.00）
  **界面の近くの 3 つの組は、3 つの形のどれでも「0 次」。内部は、donor が 1 次、K-A・K-C が 2 次以上（3.00）。** D の見込み「(i) は 1 次以下」は当たり
  （ただし、(ii)・(iii) も 0 次で、運ぶ値の形に依らない、とは見込んでいなかった）

実行：python design/checks/343_h1_models.py     （numpy。数分）   追加の行だけ：--post、--post2、--post3、--post4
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
PR = _load("pr", "343_projection.py")
PM = _load("pm", "319_mac_primary.py")
EPS = np.finfo(float).eps
OK = [True]


def expect(name, good, text):
    OK[0] = OK[0] and bool(good)
    print("%s %s  %s" % (name, "当たり" if good else "外れ", text), flush=True)


# ---------------------------------------------------------------- (A1)
def centroid_T(n, ratio, pos):
    """The same T = I − N and masses as 319_mac_primary.centroid."""
    a, b = pos, pos + n / 2 + 0.37
    m, d = np.zeros(n), np.zeros(n)
    for j in range(n):
        lo, hi = j - 0.5, j + 0.5
        seg = [(max(lo, a + s0), min(hi, b + s0)) for s0 in (-n, 0, n) if min(hi, b + s0) > max(lo, a + s0)]
        mh = sum(r - l for l, r in seg)
        mom = sum(0.5 * (r * r - l * l) for l, r in seg)
        m[j] = mh + (1.0 - mh) / ratio
        d[j] = (mom + (0.5 * (hi * hi - lo * lo) - mom) / ratio) / m[j] - j
    T = np.eye(n)
    for j in range(n):
        T[j, (j + 1) % n] -= d[j] / 2
        T[j, (j - 1) % n] += d[j] / 2
    return T, m


def part_a1():
    print("(A1) (L2)：T = I − N への、補題の当て方")
    good = True
    for ratio in (1e3, 1e6):
        rows = []
        for k_ in range(20):
            pos = 4 + k_ / 20.0
            T, m = centroid_T(32, ratio, pos)
            s = np.sqrt(m)
            S = s[:, None] * T / s[None, :]
            eig = np.linalg.svd(S, compute_uv=False).max() ** 2
            ref = PM.centroid(32, ratio, pos)[0]
            off = np.abs(S - np.diag(np.diag(S)))
            j, k = np.unravel_index(off.argmax(), off.shape)
            rows.append((eig, off[j, k] ** 2, m[j] / m[k], abs(eig / ref - 1.0)))
        worst = max(rows)
        print("   密度比 %-5g 最大の固有値 %.4g、補題の下界 %.4g（比 %.3f）、その成分の 行の質量 ÷ 列の質量 %.3g。もとの関数との差 %.1e" % (
            ratio, worst[0], worst[1], worst[1] / worst[0], worst[2], max(r[3] for r in rows)))
        good = good and 0.25 <= worst[1] / worst[0] <= 1.0 + 1e-12 and worst[2] >= 10.0 and max(r[3] for r in rows) <= 1e-10
    expect("(A1)", good, "(L2) の最大の固有値は、重い行・軽い列の成分の下界と同じ桁")


# ---------------------------------------------------------------- (A2)
def part_a2():
    print("(A2) (L3)：相ごとの圧力の射影への、補題の当て方（N = 64）")
    n = 64
    h = 1.0 / n
    fracs = [kk / 20.0 for kk in range(1, 20)] + [0.001, 0.01, 0.99, 0.999]
    good, good_adj = True, True
    for ratio in (1e3, 1e6):
        for mode in (1, 4, 16):
            best = None
            for fr in fracs:
                a, b = (int(0.21 * n) + 0.37) * h, (int(0.74 * n) + fr) * h
                o = PR.setup(n, a, b, ratio, mode)
                D, mass = o["D"], o["mass"]
                sq = np.sqrt(mass)
                Pi = PR.projector(D, o["Gph"])
                S = np.abs(sq[:, None] * Pi / sq[None, :])
                nrm = np.linalg.norm(sq[:, None] * Pi / sq[None, :], 2)
                if best is None or nrm > best[0]:
                    off = S - np.diag(np.diag(S))
                    i, j = np.unravel_index(off.argmax(), off.shape)
                    best = (nrm, off[i, j], i, j, abs(Pi[i, j]), mass[i], mass[j], D.shape[1] - n, D, fr)
                Pa = PR.projector(D, o["Gadj"])
                Sa = np.abs(sq[:, None] * Pa / sq[None, :])
                sym = np.abs(mass[:, None] * Pa - (mass[:, None] * Pa).conj().T).max() / mass.max()
                good_adj = good_adj and Sa.max() <= 1.0 + 1e-9 and sym <= 1e-9
            nrm, ent, i, j, pij, mi, mj, nx, D, fr = best
            dxa = abs(D[:, j]).max() * h                       # |dx| a_L h = 2 sin(kh/2) a_L for an x-unknown
            is_y, is_x = i >= nx, j < nx
            area = dxa / (2.0 * np.sin(np.pi * mode * h))
            light_col = is_x and mj <= (1.0 / ratio) * (1.0 + 1e-9) and area < 1.0 - 1e-9     # the light part of a cut x-face
            form = pij / dxa if dxa > 0 else float("nan")
            print("   密度比 %-5g 波数 %-2d ノルム %.4g（位置 fr = %.3f）、最大の成分 %.4g（比 %.3f）、行 %s（質量 %.3g）・列 %s（質量 %.3g）、|Π_ij| ÷ (2 sin(kh/2) a_L) = %.3f" % (
                ratio, mode, nrm, fr, ent, ent / nrm, "y の面" if is_y else "x の面", mi, "x の面" if is_x else "y の面", mj, form))
            if ratio == 1e6:
                good = good and ent / nrm >= 0.5 and is_y and light_col and 0.5 <= form <= 1.2
    expect("(A2)", good, "(L3) のノルムは、「重い y の面の行・軽い相の部分の列」の成分の下界と同じ桁（密度比 1e6、波数 3 つ）")
    expect("(A2′)", good_adj, "随伴の勾配の射影：全ての成分が |Π_ij| √(m_i/m_j) ≤ 1 で、m_i Π_ij = m_j conj(Π_ji)")


# ---------------------------------------------------------------- (B)
def part_b():
    rng = np.random.default_rng(2)
    n, p, K = 64, 2, 0.7
    worst = 0.0
    for _ in range(200):
        m = 10.0 ** (-6.0 * rng.random(n))
        B = np.zeros((n, n))
        for i in range(n):
            for o in range(-p, p + 1):
                j = (i + o) % n
                B[i, j] = K * np.sqrt(m[j] / m[i]) * rng.uniform(-1.0, 1.0)
        s = np.sqrt(m)
        worst = max(worst, np.linalg.norm(s[:, None] * B / s[None, :], 2))
    expect("(B)", worst <= (2 * p + 1) * K, "乱数の帯の行列 200 個：質量のノルムの最大 %.3f（上界 (2p + 1) K = %.2f）" % (worst, (2 * p + 1) * K))


# ---------------------------------------------------------------- (C)
XQ, WQ = np.polynomial.legendre.leggauss(6)
LBAND = 0.4


def kink(x, a):
    xi = np.mod(x - a, 1.0)
    return np.where(xi < LBAND, xi, LBAND * (1.0 - xi) / (1.0 - LBAND))


def cell_moments(func, n, ratio, a, b, shift=0.0):
    """The mass and the momentum of every cell [(i + shift) h, (i + 1 + shift) h): density 1 in [a, b) (periodic), 1/ratio elsewhere."""
    h = 1.0 / n
    m, P = np.zeros(n), np.zeros(n)
    width = (b - a) % 1.0
    for i in range(n):
        lo, hi = (i + shift) * h, (i + 1 + shift) * h
        brk = sorted({a % 1.0, b % 1.0, a % 1.0 + 1.0, b % 1.0 + 1.0})
        pts = [lo] + [e for e in brk if lo < e < hi] + [hi]
        for le, ri in zip(pts[:-1], pts[1:]):
            xm = 0.5 * (le + ri)
            rho = 1.0 if np.mod(xm - a, 1.0) < width else 1.0 / ratio
            x = xm + 0.5 * (ri - le) * XQ
            m[i] += rho * (ri - le)
            P[i] += rho * 0.5 * (ri - le) * float((WQ * func(x)).sum())
    return m, P


def dual_average(func, n, ratio, a, b):
    m, P = cell_moments(func, n, ratio, a, b)
    return (P + np.roll(P, -1)) / (m + np.roll(m, -1))


def static_inner(n, ratio, a, b):
    h = 1.0 / n
    xf = np.arange(n + 1) * h
    m = TB.mass_in(xf[:-1], xf[1:], a, b, 1.0, 1.0 / ratio)
    uni = (np.abs(np.roll(m, 1) - m) <= 1e-12 * m) & (np.abs(np.roll(m, -1) - m) <= 1e-12 * m)
    cv = uni & np.roll(uni, -1)
    return cv & np.roll(cv, 1) & np.roll(cv, -1)


def n3_delta(a, b, C):
    return (1.0 - C) / 6.0 * ((2.0 - C) * a + (1.0 + C) * b)


def xi_of(n, ratio, C, a, b):
    """The mass-flux weighted position of the two swept slabs of a dual face: Mr_{d+1} / (Mr_d + Mr_{d+1})."""
    h = 1.0 / n
    xf = np.arange(1, n + 1) * h
    Mr = TB.mass_in(xf - C * h, xf, a, b, 1.0, 1.0 / ratio)
    return np.roll(Mr, -1) / (Mr + np.roll(Mr, -1))


def step(w, mm, out, C, scheme, inner=None):
    m1 = mm - out + np.roll(out, 1)
    a_, b_ = np.roll(w, -1) - w, w - np.roll(w, 1)
    if scheme == "donor":
        d = np.zeros_like(w)
    elif scheme == "N3":
        d = n3_delta(a_, b_, C)
    elif scheme == "KA":
        d = np.where(inner, n3_delta(a_, b_, C), 0.0)
    elif scheme in ("KC", "KC0"):
        gD, gU = np.minimum(1.0, np.roll(mm, -1) / mm), np.minimum(1.0, np.roll(mm, 1) / mm)
        w0 = (2.0 - C) / 3.0
        wa, wb = gD * (w0 + (1.0 - w0) * (1.0 - gU)), gU * ((1.0 - w0) + w0 * (1.0 - gD))
        beta = np.maximum(mm - out, 0.0) / out
        d = (np.minimum(1.0, beta) if scheme == "KC" else 1.0) * 0.5 * (1.0 - C) * (wa * a_ + wb * b_)
    elif scheme == "KCx":                                           # inner: the array xi of this step
        gD, gU = np.minimum(1.0, np.roll(mm, -1) / mm), np.minimum(1.0, np.roll(mm, 1) / mm)
        w0 = (2.0 - C) / 3.0
        wa, wb = gD * (w0 + (1.0 - w0) * (1.0 - gU)), gU * ((1.0 - w0) + w0 * (1.0 - gD))
        beta = np.maximum(mm - out, 0.0) / out
        d = np.minimum(1.0, beta) * (inner - 0.5 * C) * (wa * a_ + wb * b_)
    else:
        raise ValueError(scheme)
    wh = w + d
    return (mm * w - out * wh + np.roll(out * wh, 1)) / m1, m1


def run(n, ratio, C, scheme, steps, a0, b0, func):
    """func(x, a): the profile for the band starting at a. Returns (peak / start, the error against the exact mass-weighted averages, dev from 1)."""
    h = 1.0 / n
    w = dual_average(lambda x: func(x, a0), n, ratio, a0, b0)
    a, b = a0, b0
    start = peak = np.abs(w).max()
    dev1 = 0.0
    for _ in range(steps):
        mm, out = MO.masses(n, ratio, C, "dual", a, b)
        w, _ = step(w, mm, out, C, scheme, static_inner(n, ratio, a, b) if scheme == "KA" else None)
        a, b = a + C * h, b + C * h
        if a >= 1.0:
            a, b = a - 1.0, b - 1.0
        peak = max(peak, np.abs(w).max())
        dev1 = max(dev1, np.abs(w - 1.0).max())
    travel = steps * C * h
    exact = dual_average(lambda x: func(x - travel, a0), n, ratio, a0 + travel, b0 + travel)
    return peak / start, np.abs(w - exact), dev1


N3_, C3_, STEPS3_ = 64, 0.25, 256


def mass_list(ratio, off):
    h = 1.0 / N3_
    a, b = (8 + off) * h, (24 + off) * h
    out = []
    for _ in range(STEPS3_):
        out.append(MO.masses(N3_, ratio, C3_, "dual", a, b) + (static_inner(N3_, ratio, a, b), a, b))
        a, b = a + C3_ * h, b + C3_ * h
        if a >= 1.0:
            a, b = a - 1.0, b - 1.0
    return out


def op_norm(ratio, off, make):
    """max_n of the M-norm of the product of the step matrices; make(mm, out, inner, a, b) -> the step matrix."""
    ms = mass_list(ratio, off)
    P = np.eye(N3_)
    m0 = ms[0][0]
    best = 0.0
    for mm, out, inn, a, b in ms:
        A = make(mm, out, inn, a, b)
        mm1 = mm - out + np.roll(out, 1)
        P = A @ P
        best = max(best, float(np.linalg.norm(np.sqrt(mm1)[:, None] * P / np.sqrt(m0)[None, :], 2)))
    return best


def scheme_matrix(scheme):
    def make(mm, out, inn, a, b):
        return np.stack([step(col, mm, out, C3_, scheme, inn)[0] for col in np.eye(N3_)], axis=1)
    return make


def part_c():
    print("(C) 候補 (i)：質量の比で重みづけた結合（K-C）")
    n = 64
    h = 1.0 / n
    noise = 1e-3 * np.random.default_rng(0).standard_normal(n)
    smooth = lambda x, a: np.sin(2 * np.pi * x)                                # noqa: E731
    kinked = lambda x, a: np.sin(2 * np.pi * x) + 0.5 * kink(x, a)             # noqa: E731
    grow, dev = {}, {}
    for scheme, ratio in itertools.product(("KA", "KC"), (1.0, 1e3, 1e6)):
        g_ = d_ = 0.0
        for C, off in itertools.product((0.1, 0.25, 0.5), (0.0, 0.3, 0.5)):
            a0, b0 = (8 + off) * h, (24 + off) * h
            hh = 1.0 / n
            w = np.sin(2 * np.pi * np.arange(1, n + 1) * hh) + noise
            one = np.ones(n)
            a, b = a0, b0
            start = peak = np.abs(w).max()
            for _ in range(int(30 / C)):
                mm, out = MO.masses(n, ratio, C, "dual", a, b)
                inn = static_inner(n, ratio, a, b) if scheme == "KA" else None
                w, _ = step(w, mm, out, C, scheme, inn)
                one, _ = step(one, mm, out, C, scheme, inn)
                a, b = a + C * hh, b + C * hh
                if a >= 1.0:
                    a, b = a - 1.0, b - 1.0
                peak = max(peak, np.abs(w).max())
                d_ = max(d_, np.abs(one - 1.0).max())
            g_ = max(g_, peak / start)
        grow[(scheme, ratio)], dev[(scheme, ratio)] = g_, d_
    for scheme in ("KA", "KC"):
        print("   %-3s 最大値の増え方（密度比 1 / 1e3 / 1e6）：%s   一様な w のずれ：%s" % (
            scheme, " / ".join("%.6g" % grow[(scheme, r)] for r in (1.0, 1e3, 1e6)), " / ".join("%.1e" % dev[(scheme, r)] for r in (1.0, 1e3, 1e6))))
    expect("(C1)", all(dev[("KC", r)] <= 10 * r * EPS for r in (1.0, 1e3, 1e6)), "K-C：一様な w のずれ ≤ 10 r ε")
    nrm = {(s_, r, o): op_norm(r, o, scheme_matrix(s_)) for s_ in ("KA", "KC") for r in (1.0, 1e3, 1e6) for o in (0.0, 0.3)}
    for s_ in ("KA", "KC"):
        print("   %-3s 行列のノルム：位置 0 で %s、0.3 h で %s" % (s_, " / ".join("%.6f" % nrm[(s_, r, 0.0)] for r in (1.0, 1e3, 1e6)),
                                                  " / ".join("%.6f" % nrm[(s_, r, 0.3)] for r in (1.0, 1e3, 1e6))))
    c2 = all(nrm[("KC", r, o)] <= 2.0 * nrm[("KC", 1.0, o)] for r in (1e3, 1e6) for o in (0.0, 0.3)) and \
        all(nrm[("KC", 1e6, o)] <= 2.0 * nrm[("KC", 1e3, o)] for o in (0.0, 0.3))
    expect("(C2)", c2, "K-C の行列のノルム：密度比 1 の値の 2 倍以内、1e6 は 1e3 の 2 倍以内")
    expect("(C3)", all(grow[("KC", r)] <= 1.05 * grow[("KC", 1.0)] for r in (1e3, 1e6)),
           "K-C の最大値の増え方 ÷ 密度比 1 の値：%.4f・%.4f" % (grow[("KC", 1e3)] / grow[("KC", 1.0)], grow[("KC", 1e6)] / grow[("KC", 1.0)]))

    C = 0.4
    grids = (64, 128, 256, 512, 1024)
    err = {}
    for name, func in (("滑", smooth), ("折", kinked)):
        for scheme, ratio in itertools.product(("donor", "KA", "KC"), (1.0, 1e3, 1e6)):
            for nn in grids:
                e = run(nn, ratio, C, scheme, int(0.37 * nn / C), 0.2, 0.6, func)[1]
                err[(name, scheme, ratio, nn)] = (e.mean(), e.max())
            print("   %s %-5s 密度比 %-5g L1 %s  最大 %s" % (name, scheme, ratio, " ".join("%.2e" % err[(name, scheme, ratio, q)][0] for q in grids),
                                                  " ".join("%.2e" % err[(name, scheme, ratio, q)][1] for q in grids)), flush=True)
    od = lambda name, s_, r, k: float(np.log2(err[(name, s_, r, 512)][k] / err[(name, s_, r, 1024)][k]))   # noqa: E731
    o_max = [od("滑", "KC", r, 1) for r in (1e3, 1e6)]
    o_l1 = [od("滑", "KC", r, 0) for r in (1e3, 1e6)]
    q = err[("滑", "KC", 1e3, 512)][1] / err[("滑", "KA", 1e3, 512)][1]
    expect("(C4)", min(o_max) >= 1.5 and min(o_l1) >= 1.8 and q <= 0.5,
           "滑らかな場：K-C の次数 最大 %.2f・%.2f、L1 %.2f・%.2f（密度比 1e3・1e6）。K-A は 最大 %.2f、L1 %.2f。K-C ÷ K-A の最大の誤差（N = 512）%.3g" % (
               o_max[0], o_max[1], o_l1[0], o_l1[1], od("滑", "KA", 1e3, 1), od("滑", "KA", 1e3, 0), q))
    k1, k3 = od("折", "KC", 1.0, 1), od("折", "KC", 1e3, 1)
    expect("(C5)", 0.7 <= k1 <= 1.3 and 0.7 <= k3 <= 1.3,
           "折れのある場：最大の誤差の次数 K-C 密度比 1 で %.2f、1e3 で %.2f（L1：%.2f・%.2f）。K-A 1e3：最大 %.2f・L1 %.2f。donor 1e3：最大 %.2f・L1 %.2f" % (
               k1, k3, od("折", "KC", 1.0, 0), od("折", "KC", 1e3, 0), od("折", "KA", 1e3, 1), od("折", "KA", 1e3, 0), od("折", "donor", 1e3, 1), od("折", "donor", 1e3, 0)))
    if not c2:
        word = "質量のノルムの有界性を満たさない"
    elif min(o_max) >= 1.8:
        word = "有界で、滑らかな場では界面の近くも 2 次"
    else:
        word = "有界だが、2 次に届かない（最大の誤差の次数 %.2f・%.2f）" % (o_max[0], o_max[1])
    print("   読み（流す前に固定した表）：候補 (i) は、%s" % word)


# ---------------------------------------------------------------- (D)
def rate_coef(ratio, a, b, mm):
    """(tau/2) x the inflow mass-flux rate / the mass, for the flow to the right (U = 1, tau = C h): the density just upstream of the faces."""
    h = 1.0 / N3_
    xf = np.arange(1, N3_ + 1) * h                                 # the upper face of the cell i
    eps = 1e-9 * h
    rho_face = TB.mass_in(xf - eps, xf, a, b, 1.0, 1.0 / ratio) / eps
    rate_out = 0.5 * (rho_face + np.roll(rho_face, -1))             # the dual d: the mean of the faces d + 1, d + 2 (as MO.masses "dual")
    return 0.5 * C3_ * h * np.roll(rate_out, 1) / mm


def form_matrix(form, ratio):
    def make(mm, out, inn, a, b):
        n = N3_
        mm1 = mm - out + np.roll(out, 1)
        I = np.eye(n)
        S = np.roll(I, 1, axis=0)                                    # (S u)_i = u_{i−1}
        donor = (np.diag(mm - out) + np.diag(np.roll(out, 1)) @ S) / mm1[:, None]
        if form == "T":
            return donor
        Pr = I + np.diag(rate_coef(ratio, a, b, mm)) @ (S - I)
        if form == "P":
            return Pr
        flux = lambda F: (-(np.diag(out) @ F) + np.diag(np.roll(out, 1)) @ S @ F) / mm1[:, None]   # noqa: E731  −Δ(𝓜 F u)/m′
        if form == "C2":
            return np.diag(mm / mm1) + flux(Pr)
        th = np.minimum(mm, mm1) / np.maximum(mm, mm1)
        the = np.minimum(th, np.roll(th, -1))
        return donor + flux(np.diag(the) @ (Pr - I))
    return make


def part_d():
    print("(D) 予測の段の移流の率と、C1・C2（1 次元の線形の模型。連成の求解は無い）")
    ratios = (1e3, 1e4, 1e5, 1e6)
    res = {}
    for form in ("T", "C2", "C1"):
        for o in (0.0, 0.3):
            res[(form, o)] = [op_norm(r, o, form_matrix(form, r)) for r in ratios]
            print("   %-2s 位置 %.1f h：%s" % (form, o, " / ".join("%.4g" % v for v in res[(form, o)])), flush=True)
    pn, where = {}, {}
    for r in ratios:
        mm, out, inn, a, b = mass_list(r, 0.0)[0]
        Pm = form_matrix("P", r)(mm, out, inn, a, b)
        s = np.sqrt(mm)
        Sc = np.abs(s[:, None] * Pm / s[None, :])
        pn[r] = float(np.linalg.norm(s[:, None] * Pm / s[None, :], 2))
        off = Sc - np.diag(np.diag(Sc))
        i, j = np.unravel_index(off.argmax(), off.shape)
        where[r] = (off[i, j], mm[i] / mm[j], abs(Pm[i, j]))
    print("   予測の段 I + (τ/2) R の質量のノルム（位置 0、1 ステップ）：%s。最大の成分（1e6）：重みつき %.4g、行の質量 ÷ 列の質量 %.3g、係数 %.4g（r C/4 = %.4g）" % (
        " / ".join("%.4g" % pn[r] for r in ratios), where[1e6][0], where[1e6][1], where[1e6][2], 1e6 * C3_ / 4))
    expect("(D1)", pn[1e6] >= 20.0 and 20.0 <= pn[1e6] / pn[1e3] <= 45.0 and where[1e6][1] < 0.1,
           "予測の段：1e6 で %.4g、1e6 ÷ 1e3 = %.1f、最大の成分は 軽い行・重い列（質量の比 %.2g）" % (pn[1e6], pn[1e6] / pn[1e3], where[1e6][1]))
    expect("(D2)", all(v <= 1.0 + 1e-9 for o in (0.0, 0.3) for v in res[("T", o)]), "T（提供側の値）：最大 %.9f" % max(max(res[("T", o)]) for o in (0.0, 0.3)))
    expect("(D3)", all(res[("C2", o)][3] >= 10.0 for o in (0.0, 0.3)), "C2：密度比 1e6 で %.4g・%.4g" % (res[("C2", 0.0)][3], res[("C2", 0.3)][3]))
    top3, top6 = max(res[("C1", o)][0] for o in (0.0, 0.3)), max(res[("C1", o)][3] for o in (0.0, 0.3))
    allv = [v for o in (0.0, 0.3) for v in res[("C1", o)]]
    if top6 >= 2.0 and top6 / top3 >= 2.0:
        word = "この線形の模型でも、C1 は密度比とともに増える"
    elif max(allv) <= 1.5:
        word = "この模型では、出ない"
    else:
        word = "確かめられない"
    print("(D4) 記録：C1 の最大：密度比 1e3 で %.4g、1e6 で %.4g → 読み（流す前に固定した表）：%s" % (top3, top6, word))


def part_post4():
    print("4 回目の追加の行（記録：1 ステップの局所の誤差を、制御体積の組ごとに）")
    smooth = lambda x: np.sin(2 * np.pi * x)                                   # noqa: E731
    C, ratio = 0.4, 1e3
    names = ("(i) 混ざった", "(ii) 重い・界面の近く", "(iii) 軽い・界面の近く", "(iv) 内部")
    out_tab = {}
    for scheme in ("donor", "KA", "KC"):
        for nn in (512, 1024):
            h = 1.0 / nn
            worst = np.zeros(4)
            for sft in (0.0, 0.25, 0.5, 0.75):
                a, b = 0.2 + sft * h, 0.6 + sft * h
                w0 = dual_average(smooth, nn, ratio, a, b)
                mm, out = MO.masses(nn, ratio, C, "dual", a, b)
                w1, _ = step(w0, mm, out, C, scheme, static_inner(nn, ratio, a, b) if scheme == "KA" else None)
                ex = dual_average(lambda x: smooth(x - C * h), nn, ratio, a + C * h, b + C * h)
                e = np.abs(w1 - ex) / (C * h)
                heavy, light = np.abs(mm - h) <= 1e-9 * h, np.abs(mm - h / ratio) <= 1e-9 * h / ratio
                mixed = ~(heavy | light)
                near = np.zeros(nn, bool)
                for k in range(-3, 4):
                    near |= np.roll(mixed, k)
                for q, mask in enumerate((mixed, heavy & near, light & near, ~near)):
                    worst[q] = max(worst[q], e[mask].max() if mask.any() else 0.0)
            out_tab[(scheme, nn)] = worst
        p = np.log2(out_tab[(scheme, 512)] / out_tab[(scheme, 1024)])
        word = ["0 次" if x < 0.5 else "1 次" if x < 1.5 else "2 次以上" for x in p]
        print("   %-5s %s" % (scheme, "  ".join("%s：%.2e → %.2e（p = %.2f：%s）" % (names[q], out_tab[(scheme, 512)][q], out_tab[(scheme, 1024)][q], p[q], word[q]) for q in range(4))), flush=True)


def part_post3():
    print("3 回目の追加の行（直しは足さない。導出を、幾何の双対の形で確かめる。期待は、流す前のコミットに固定）")
    smooth = lambda x: np.sin(2 * np.pi * x)                                   # noqa: E731
    C = 0.4

    def geo_avg(func, n, ratio, a, b):
        m, P = cell_moments(func, n, ratio, a, b, shift=0.5)                   # the volume d: [x_{d+1} − h/2, x_{d+1} + h/2]
        return P / m, m

    def detail(nn, ratio):
        hh = 1.0 / nn
        steps = int(0.37 * nn / C)
        w = geo_avg(smooth, nn, ratio, 0.2, 0.6)[0]
        a, b = 0.2, 0.6
        for _ in range(steps):
            mm, out = MO.masses(nn, ratio, C, "geo", a, b)
            w, _ = step(w, mm, out, C, "KC")
            a, b = a + C * hh, b + C * hh
        travel = steps * C * hh
        exact, mfin = geo_avg(lambda x: smooth(x - travel), nn, ratio, 0.2 + travel, 0.6 + travel)
        return w - exact, mfin
    res = {nn: detail(nn, 1e3) for nn in (256, 512, 1024)}
    mx = {nn: float(np.abs(res[nn][0]).max()) for nn in res}
    hv = {nn: float(np.abs(res[nn][0])[res[nn][1] >= 0.5 / nn].max()) for nn in res}
    o1, o2 = np.log2(mx[512] / mx[1024]), np.log2(hv[512] / hv[1024])
    print("   幾何の形の K-C（密度比 1e3）：最大の誤差 %s（次数 %.2f）、重い制御体積 %s（次数 %.2f）。算術の形：0.76・0.41" % (
        " ".join("%.2e" % mx[q] for q in (256, 512, 1024)), o1, " ".join("%.2e" % hv[q] for q in (256, 512, 1024)), o2))
    if o1 >= 1.5 and o2 >= 1.8:
        word = "算術の双対の流束の平均が、界面の近くの次数を落としている（模型）"
    elif o1 < 0.76 + 0.3 and o2 < 0.41 + 0.3:
        word = "導出は合わない。原因は未特定"
    else:
        word = "確かめられない"
    print("(S1) 読み（流す前に固定した表）：%s" % word)

    def make_geo(ratio):
        def make(mm, out, inn, a, b):
            mg, og = MO.masses(N3_, ratio, C3_, "geo", a, b)
            return np.stack([step(col, mg, og, C3_, "KC")[0] for col in np.eye(N3_)], axis=1), mg, og
        return make
    for o in (0.0, 0.3):
        vals = []
        for r in (1.0, 1e3, 1e6):
            ms = mass_list(r, o)
            P = np.eye(N3_)
            m0 = MO.masses(N3_, r, C3_, "geo", ms[0][3], ms[0][4])[0]
            best = 0.0
            for mm, out, inn, a, b in ms:
                A, mg, og = make_geo(r)(mm, out, inn, a, b)
                P = A @ P
                best = max(best, float(np.linalg.norm(np.sqrt(mg - og + np.roll(og, 1))[:, None] * P / np.sqrt(m0)[None, :], 2)))
            vals.append(best)
        print("(S2) 記録：幾何の形の K-C の行列のノルム（位置 %.1f h。密度比 1 / 1e3 / 1e6）：%s" % (o, " / ".join("%.6f" % v for v in vals)))


def part_post2():
    print("2 回目の追加の行（(Q1)〜(Q4) の外れを見た後に足した。期待は、流す前のコミットに固定）")
    n = 64
    h = 1.0 / n
    noise = 1e-3 * np.random.default_rng(0).standard_normal(n)
    smooth = lambda x, a: np.sin(2 * np.pi * x)                                # noqa: E731
    kinked = lambda x, a: np.sin(2 * np.pi * x) + 0.5 * kink(x, a)             # noqa: E731
    grow, dev = {}, {}
    for ratio in (1.0, 1e3, 1e6):
        g_ = d_ = 0.0
        for C, off in itertools.product((0.1, 0.25, 0.5), (0.0, 0.3, 0.5)):
            w = np.sin(2 * np.pi * np.arange(1, n + 1) * h) + noise
            one = np.ones(n)
            a, b = (8 + off) * h, (24 + off) * h
            start = peak = np.abs(w).max()
            for _ in range(int(30 / C)):
                mm, out = MO.masses(n, ratio, C, "dual", a, b)
                xi = xi_of(n, ratio, C, a, b)
                w, _ = step(w, mm, out, C, "KCx", xi)
                one, _ = step(one, mm, out, C, "KCx", xi)
                a, b = a + C * h, b + C * h
                if a >= 1.0:
                    a, b = a - 1.0, b - 1.0
                peak = max(peak, np.abs(w).max())
                d_ = max(d_, np.abs(one - 1.0).max())
            g_ = max(g_, peak / start)
        grow[ratio], dev[ratio] = g_, d_

    def make_x(ratio):
        def make(mm, out, inn, a, b):
            xi = xi_of(N3_, ratio, C3_, a, b)
            return np.stack([step(col, mm, out, C3_, "KCx", xi)[0] for col in np.eye(N3_)], axis=1)
        return make
    nrm = {(r, o): op_norm(r, o, make_x(r)) for r in (1.0, 1e3, 1e6) for o in (0.0, 0.3)}
    print("   K-C′ 行列のノルム：位置 0 で %s、0.3 h で %s。最大値の増え方 %s、一様な w のずれ %s" % (
        " / ".join("%.6f" % nrm[(r, 0.0)] for r in (1.0, 1e3, 1e6)), " / ".join("%.6f" % nrm[(r, 0.3)] for r in (1.0, 1e3, 1e6)),
        " / ".join("%.6g" % grow[r] for r in (1.0, 1e3, 1e6)), " / ".join("%.1e" % dev[r] for r in (1.0, 1e3, 1e6))))
    r1 = all(dev[r] <= 10 * r * EPS for r in (1.0, 1e3, 1e6)) and all(nrm[(r, o)] <= 2.0 * nrm[(1.0, o)] for r in (1e3, 1e6) for o in (0.0, 0.3)) \
        and all(nrm[(1e6, o)] <= 2.0 * nrm[(1e3, o)] for o in (0.0, 0.3)) and all(grow[r] <= 1.05 * grow[1.0] for r in (1e3, 1e6))
    expect("(R1)", r1, "K-C′：一様な w、行列のノルム、最大値の増え方")

    C = 0.4

    def detail(nn, ratio, scheme, func):
        hh = 1.0 / nn
        steps = int(0.37 * nn / C)
        w = dual_average(lambda x: func(x, 0.2), nn, ratio, 0.2, 0.6)
        a, b = 0.2, 0.6
        for _ in range(steps):
            mm, out = MO.masses(nn, ratio, C, "dual", a, b)
            w, _ = step(w, mm, out, C, scheme, xi_of(nn, ratio, C, a, b) if scheme == "KCx" else None)
            a, b = a + C * hh, b + C * hh
        travel = steps * C * hh
        exact = dual_average(lambda x: func(x - travel, 0.2), nn, ratio, 0.2 + travel, 0.6 + travel)
        return w - exact, MO.masses(nn, ratio, C, "dual", 0.2 + travel, 0.6 + travel)[0]
    grids = (64, 128, 256, 512, 1024)
    res = {}
    for name, func in (("滑", smooth), ("折", kinked)):
        for ratio in (1e3, 1e6):
            for nn in grids:
                res[(name, ratio, nn)] = detail(nn, ratio, "KCx", func)
            print("   %s K-C′ 密度比 %-5g L1 %s  最大 %s" % (name, ratio, " ".join("%.2e" % np.abs(res[(name, ratio, q)][0]).mean() for q in grids),
                                                 " ".join("%.2e" % np.abs(res[(name, ratio, q)][0]).max() for q in grids)), flush=True)
    kc512 = float(np.abs(detail(512, 1e3, "KC", smooth)[0]).max())
    emax = lambda name, r, q: float(np.abs(res[(name, r, q)][0]).max())        # noqa: E731
    o_max = [np.log2(emax("滑", r, 512) / emax("滑", r, 1024)) for r in (1e3, 1e6)]

    def heavy(q):
        e, m = res[("滑", 1e3, q)]
        return float(np.abs(e)[m >= 0.5 / q].max())

    def ml2(q):
        e, m = res[("滑", 1e3, q)]
        return float(np.sqrt((m * e * e).sum() / m.sum()))
    oh, om = np.log2(heavy(512) / heavy(1024)), np.log2(ml2(512) / ml2(1024))
    expect("(R2)", min(o_max) >= 1.5 and oh >= 1.8 and om >= 1.8 and emax("滑", 1e3, 512) <= 0.3 * kc512,
           "滑らかな場：最大の誤差の次数 %.2f・%.2f、重い制御体積 %.2f、質量の L2 %.2f。最大の誤差（N = 512）÷ K-C = %.3g" % (
               o_max[0], o_max[1], oh, om, emax("滑", 1e3, 512) / kc512))
    word = "有界性を満たさない" if not r1 else "有界で、滑らかな場では界面の近くも 2 次" if min(o_max) >= 1.8 else \
        "有界だが、2 次に届かない（最大の誤差の次数 %.2f・%.2f）" % (o_max[0], o_max[1])
    print("(R3) 読み（流す前に固定した表）：K-C′ は、%s" % word)
    print("(R4) 記録：折れのある場の K-C′ の次数（512 → 1024）：最大 %.2f・%.2f、L1 %.2f・%.2f（密度比 1e3・1e6）" % (
        np.log2(emax("折", 1e3, 512) / emax("折", 1e3, 1024)), np.log2(emax("折", 1e6, 512) / emax("折", 1e6, 1024)),
        np.log2(np.abs(res[("折", 1e3, 512)][0]).mean() / np.abs(res[("折", 1e3, 1024)][0]).mean()),
        np.log2(np.abs(res[("折", 1e6, 512)][0]).mean() / np.abs(res[("折", 1e6, 1024)][0]).mean())))


# ---------------------------------------------------------------- the rows added after the first results (--post)
def run_detail(n, ratio, C, scheme, a0, b0, func):
    """The signed error, the final dual masses, the centres of the dual volumes and the final band."""
    h = 1.0 / n
    steps = int(0.37 * n / C)
    w = dual_average(lambda x: func(x, a0), n, ratio, a0, b0)
    a, b = a0, b0
    for _ in range(steps):
        mm, out = MO.masses(n, ratio, C, "dual", a, b)
        w, _ = step(w, mm, out, C, scheme, static_inner(n, ratio, a, b) if scheme == "KA" else None)
        a, b = a + C * h, b + C * h
    travel = steps * C * h
    exact = dual_average(lambda x: func(x - travel, a0), n, ratio, a0 + travel, b0 + travel)
    mfin = MO.masses(n, ratio, C, "dual", a0 + travel, b0 + travel)[0]
    return w - exact, mfin, np.arange(1, n + 1) * h, a0 + travel, b0 + travel


def part_post():
    print("追加の行（結果を見た後に足した。期待は、流す前のコミットに固定）")
    smooth = lambda x, a: np.sin(2 * np.pi * x)                                # noqa: E731
    C = 0.4
    det = {(s_, r, nn): run_detail(nn, r, C, s_, 0.2, 0.6, smooth) for s_ in ("KA", "KC", "KC0") for r in (1e3,) for nn in (512, 1024)}
    det[("KC", 10.0, 512)] = run_detail(512, 10.0, C, "KC", 0.2, 0.6, smooth)
    q1 = True
    for nn in (512, 1024):
        e, mfin, x, a, b = det[("KC", 1e3, nn)]
        h = 1.0 / nn
        i = int(np.abs(e).argmax())
        light = mfin[i] <= 2.0 * h / 1e3
        rel = (np.mod(x[i] - a + 0.5, 1.0) - 0.5) / h              # cells ahead (+) or behind (−) the rear interface a
        rel_b = (np.mod(x[i] - b + 0.5, 1.0) - 0.5) / h
        print("   (Q1) N = %-4d 最大の誤差 %.3e は、質量 ÷ 軽い相の純相 = %.3g の制御体積、後ろの界面から %+.1f セル（前の界面から %+.1f セル）" % (
            nn, np.abs(e).max(), mfin[i] / (h / 1e3), rel, rel_b))
        q1 = q1 and light and -6.0 <= rel <= 2.0
    expect("(Q1)", q1, "最大の誤差は、後ろの界面のすぐ後ろの軽い制御体積")

    def heavy_max(key):
        e, mfin, x, a, b = det[key]
        return float(np.abs(e)[mfin >= 0.5 / key[2]].max())

    def m_l2(key):
        e, mfin, x, a, b = det[key]
        return float(np.sqrt((mfin * e * e).sum() / mfin.sum()))
    oh = {s_: np.log2(heavy_max((s_, 1e3, 512)) / heavy_max((s_, 1e3, 1024))) for s_ in ("KA", "KC", "KC0")}
    om = {s_: np.log2(m_l2((s_, 1e3, 512)) / m_l2((s_, 1e3, 1024))) for s_ in ("KA", "KC", "KC0")}
    expect("(Q2)", oh["KC"] >= 1.8 and 0.7 <= oh["KA"] <= 1.3,
           "重い制御体積の最大の誤差：K-C %.2e → %.2e（次数 %.2f）、K-A %.2e → %.2e（次数 %.2f）" % (
               heavy_max(("KC", 1e3, 512)), heavy_max(("KC", 1e3, 1024)), oh["KC"], heavy_max(("KA", 1e3, 512)), heavy_max(("KA", 1e3, 1024)), oh["KA"]))
    expect("(Q3)", om["KC"] >= 1.8 and 1.0 <= om["KA"] <= 1.7,
           "質量で重みづけた L2：K-C %.2e → %.2e（次数 %.2f）、K-A %.2e → %.2e（次数 %.2f）" % (
               m_l2(("KC", 1e3, 512)), m_l2(("KC", 1e3, 1024)), om["KC"], m_l2(("KA", 1e3, 512)), m_l2(("KA", 1e3, 1024)), om["KA"]))
    r10 = np.abs(det[("KC", 10.0, 512)][0]).max() / np.abs(det[("KC", 1e3, 512)][0]).max()
    expect("(Q4)", r10 <= 0.2, "K-C の最大の誤差（N = 512）：密度比 10 ÷ 密度比 1e3 = %.3f" % r10)
    nrm0 = {(r, o): op_norm(r, o, scheme_matrix("KC0")) for r in (1.0, 1e3, 1e6) for o in (0.0, 0.3)}
    n = 64
    h = 1.0 / n
    noise = 1e-3 * np.random.default_rng(0).standard_normal(n)
    g0 = {}
    for ratio in (1.0, 1e3, 1e6):
        g_ = 0.0
        for C_, off in itertools.product((0.1, 0.25, 0.5), (0.0, 0.3, 0.5)):
            w = np.sin(2 * np.pi * np.arange(1, n + 1) * h) + noise
            a, b = (8 + off) * h, (24 + off) * h
            start = peak = np.abs(w).max()
            with np.errstate(over="ignore", invalid="ignore"):
                for _ in range(int(30 / C_)):
                    mm, out = MO.masses(n, ratio, C_, "dual", a, b)
                    w, _ = step(w, mm, out, C_, "KC0")
                    a, b = a + C_ * h, b + C_ * h
                    if a >= 1.0:
                        a, b = a - 1.0, b - 1.0
                    peak = max(peak, np.abs(w).max() if np.isfinite(w).all() else np.inf)
            g_ = max(g_, peak / start)
        g0[ratio] = g_
    broke = max(nrm0[(1e6, 0.0)], nrm0[(1e6, 0.3)]) >= 2.0 or max(g0[1e3], g0[1e6]) > 1.05
    e0 = {nn: float(np.abs(det[("KC0", 1e3, nn)][0]).max()) for nn in (512, 1024)}
    expect("(Q5)", broke, "K-C0（β の重みなし）：行列のノルム %s（位置 0）・%s（0.3 h）、最大値の増え方 %s。滑らかな場の最大の誤差 %.2e → %.2e（次数 %.2f）、重い制御体積 %.2f、質量の L2 %.2f" % (
        " / ".join("%.4g" % nrm0[(r, 0.0)] for r in (1.0, 1e3, 1e6)), " / ".join("%.4g" % nrm0[(r, 0.3)] for r in (1.0, 1e3, 1e6)),
        " / ".join("%.4g" % g0[r] for r in (1.0, 1e3, 1e6)), e0[512], e0[1024], np.log2(e0[512] / e0[1024]), oh["KC0"], om["KC0"]))


if __name__ == "__main__":
    if "--post4" in sys.argv:
        part_post4()
        sys.exit(0)
    if "--post3" in sys.argv:
        part_post3()
        sys.exit(0)
    if "--post2" in sys.argv:
        part_post2()
        print("2 回目の追加の行：全て当たり" if OK[0] else "2 回目の追加の行：外れあり")
        sys.exit(0)
    if "--post" in sys.argv:
        part_post()
        print("追加の行：全て当たり" if OK[0] else "追加の行：外れあり")
        sys.exit(0)
    parts = [a for a in sys.argv[1:] if a.startswith("--")]
    if not parts or "--a" in parts:
        part_a1()
        part_a2()
    if not parts or "--b" in parts:
        part_b()
    if not parts or "--c" in parts:
        part_c()
    if not parts or "--d" in parts:
        part_d()
    print("全て当たり" if OK[0] else "外れあり")
