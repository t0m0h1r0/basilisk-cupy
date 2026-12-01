"""design/343 の H1 の 2 本目（α：F の判断、PR #434。界面の近くの 1 ステップの局所の誤差が、運ぶ値の形に依らず「0 次」になる原因の特定）。
1 次元・1 ステップの模型だけ（numpy。ソルバーは動かさない。**候補は足さない：原因の切り分けの対照だけ**）。
**読みと予測は、流す前に、このコミットに固定して push する。**

前提（式）：この 1 次元の模型では、質量と、質量の流束は、厳密である（帯の一様な並進）。更新は m′w′ = m w − 𝓜_出 ŵ_出 + 𝓜_入 ŵ_入 で、
  **近似は、運ぶ値 ŵ にしか無い**。したがって、「原因は、運ぶ値の側か」は、問いにならない（必ず、運ぶ値の側である）。
  問いは、**運ぶ値の何が、0 次を作るか**である。監修の案（運ぶ値を、厳密な面の時間平均〔神託〕に置き換える）を、3 段に分ける。

形    幾何の双対（制御体積 d は [x_{d+1} − h/2, x_{d+1} + h/2]、質量はその区間の積分、流出は、上の面の掃過の区間 S_d = [面 − C h, 面] の質量）。
      面ごとに掃過の区間が 1 つなので、読みが単純（算術の双対の形は、(α0)・(α1) だけ、同じ読みで並べる：区間が 2 つ）。
      滑らかな場 w = sin 2πx、密度比 1e3（重い相の密度 1）、C = 0.4、N = 512・1024、帯 [0.2 + s h, 0.6 + s h)、s = 0・0.25・0.5・0.75 の最大。
量    1 ステップの局所の誤差 e¹ = （厳密な初めの値〔質量で重みづけた平均〕から 1 ステップ進めた値）−（1 ステップ後の厳密な値）。
      max|e¹| ÷ (C h) を、制御体積の組ごとに。N = 512 → 1024 の比から次数 p。p < 0.5 を「0 次」、0.5〜1.5 を「1 次」、1.5 以上を「2 次以上」。
      max|e¹| ÷ (C h) が 1e-9 以下の組は「0（丸め）」。
      組：(c) 流入か流出の面の掃過の区間が、界面に切られている制御体積（「切られた区間に接する」）、(n) それ以外で、混ざった制御体積から 3 つ以内、
          (f) それ以外（内部）。
運ぶ値（対照。面 d の掃過の区間 S_d について）
  O1   区間の、質量で重みづけた平均 ∫_S ρ w / ∫_S ρ（= 厳密な運動量の流束 ÷ 質量の流束）
  O2   区間の、重みなしの平均 (1/(C h)) ∫_S w（速度の再構成が、区間の上でどれだけ正確でも、届くのはここまで）
  O3   区間の**質量の重心** x_S での、厳密な点の値 w(x_S)
  O3g  区間の**幾何の中心**での、厳密な点の値
  S3   状態から：提供側 G と上流の隣 U の値を、それぞれの**制御体積の質量の重心** x*_G・x*_U の値と読み、2 点の直線を、区間の質量の重心 x_S で評価
       ŵ = w_G + (x_S − x*_G)(w_G − w_U)/(x*_G − x*_U)。（1 ステップの局所の誤差だけを見る対照。安定性は見ない。候補ではない）
  S3g  同じ 2 点の直線を、位置を全て幾何の中心として評価（= ½(1 − C)(w_G − w_U) を足す形：上流側の片側 2 次。位置を考えない形）
予測（流す前に固定。強さつき）
  (α0) O1（幾何）・O1a（算術）：全ての組で、max|e¹| ÷ (C h) ≤ 1e-9（恒等式：強い）
  (α1) O2（幾何）・O2a（算術）：(c) の組で「0 次」（p < 0.5）。(n)・(f) の組では「0（丸め）」（切られていない区間では、密度が一様で、O2 = O1。中〜強）
  (α2) O3：(c) の組で p ≥ 1.5（質量で重みづけた平均は、質量の重心での値と h² の程度しか違わない。中）。O3g：(c) の組で「0 次」（中）
  (α3) S3：(c)・(n) の組で p ≥ 0.8（弱い〜中）。S3g：(c) の組で「0 次」（中：K-C と同じ型）
読み（流す前に固定。上から順に、当たったものを全て書く。どれにも当たらない行は「確かめられない」）
  R-a  (α0)・(α1) が当たり → 「0 次の元の 1 つは、掃過の区間の中の密度の分布である：界面に切られた区間では、運ぶ値は、区間の質量で重みづけた平均で
        なければならず、速度の（重みなしの）平均を、どれだけ正確に作っても、0 次が残る」
  R-b  加えて O3 が p ≥ 1.5、O3g が 0 次 → 「区間の質量の重心での値を運べば、2 次以上に戻る（厳密な点の値を使った場合）：要るのは、評価の位置である」
  R-c  S3 が (c)・(n) とも p ≥ 0.8、S3g が (c) で 0 次 → 「状態を、制御体積の質量の重心の値と読み、区間の質量の重心で評価する、という位置の扱いで、
        1 ステップの局所の誤差の 0 次は消える（安定性・多ステップは、見ていない）」
        S3 が、(c) か (n) で p < 0.5 → 「位置の扱いだけでは、消えない：別の元が残る」
限界   1 次元、1 ステップ、滑らかな場、格子にそろう界面、受動的な量。1 ステップの局所の誤差が小さいことは、安定性も、全体の次数も、言わない
       （K-C′ は、局所の式から作って不安定だった：design/343_h1_density_jump_operators.md）。対照 S3 は、形として勧めるものではない。

結果（予測のコミット bb8182f の後。max|e¹| ÷ (C h)、N = 512 → 1024）：当たり 2、外れ 2。固定した読みは、R-a・R-b・R-c とも「確かめられない」
  O1・O1a：全ての組で丸め（1e-10 以下）→ (α0) 当たり
  O2 ：(c) 72.9 → 96.1（p = −0.40：0 次）、(n)・(f) 丸め。 O2a：(c) 447 → 293（**p = 0.61：1 次**）、**(n) 4.82 → 18.5**（p = −1.94）→ **(α1) 外れ**（O2a）
  O3 ：(c) 0.328 → 0.0307（p = 3.42）、**(n) 2.44e-3 → 4.80e-3（p = −0.97）**、(f) 6.3e-6 → 1.6e-6（2.00）。O3g：(c) 72.8 → 95.9（0 次）→ (α2) 当たり
  S3 ：(c) 1.79e-2 → 8.98e-3（1.00）、(n) 2.15e-2 → 1.10e-2（0.97）。S3g：(c) 667 → 407（**p = 0.71：1 次**）、(n) 3.22 → 13.7 → **(α3) 外れ**（S3g の語）
  **D の設計の穴（結果を見て分かった）**：帯の位置 0.2・0.6 は、格子と合わない（0.2 × 512 = 102.4、0.2 × 1024 = 204.8）。界面の、セルの中の位置が
  N = 512 と 1024 で違うので、「4 つの位置の最大」が、別の幾何を比べている：p が不規則に出る（−2〜0.7）。大きさ（O2・O3g・S3g は 70〜670、
  O3 は 0.03〜0.3、S3 は 0.01〜0.02）は、次数の語より、はっきり分かれている。
  もう 1 つ：算術の双対では、2 つの区間が切られていなくても、**2 つの区間の密度が違えば**（界面が、2 つの区間の間にある）、重みなしの平均は
  厳密な値と `O(h)` 違う。O2a の (n) の 0 でない値は、これである（組 (c) の定義が、算術の形では足りなかった）。

追加の行（`--post`。**上の結果を見た後に足した。配置の直しだけ：対照は同じ。予測と読みは、流す前に、このコミットに固定して push する**）
  帯を、格子に合う位置 [0.25 + s h, 0.625 + s h) にする（0.25・0.625 は、N = 512・1024 のどちらでも、セルの面の上：s が同じなら、界面のセルの中の位置は
  同じ）。s = 0・0.25・0.5・0.75 の最大。組 (c) は、算術の形では「2 つの区間のどちらかが切られている、または、2 つの区間の質量が違う（相対 1e-9）」
  面に接する制御体積。ほかは同じ。
  予測：(β0) O1・O1a は丸め（強い）。(β1) O2・O2a：(c) は「0 次」、(n)・(f) は「0（丸め）」（中〜強）。
        (β2) O3：(c) は p ≥ 1.5、(n) は p ≥ 0.8（中）。O3g：(c) は「0 次」（中）。
        (β3) S3：(c)・(n) とも p ≥ 0.8（中：最初の実行で 1.00・0.97）。S3g：(c) は「0 次」（中）
  読み：上の R-a・R-b・R-c と同じ表（(α0)〜(α3) を (β0)〜(β3) に読み替える。R-b は、O3 の (n) が p ≥ 0.8 であることも条件に入れる）

結果（追加の行。予測のコミット 2c1e51b の後。帯 [0.25 + s h, 0.625 + s h)。max|e¹| ÷ (C h)、N = 512 → 1024）：当たり 2、外れ 2
  O1・O1a：丸め → (β0) 当たり
  O2 ：(c) 1.37 → 1.38（p = −0.00：0 次）、(n)・(f) 丸め。O2a：(c) 6.75 → 6.80（0 次）、(n)・(f) 丸め → (β1) 当たり
  O3 ：(c) 0.126 → 0.0628（**p = 1.00**）、(n) 5.09e-3 → 2.54e-3（1.00）。O3g：(c) 1.38 → 1.38（0 次）→ **(β2) 外れ**（O3 の (c) は p ≥ 1.5 と予測した）
       D の予測の誤り（結果の後に分かった）：運ぶ値の誤差が h² でも、界面の所では流入と流出の誤差が打ち消さないので、e¹ ÷ (C h) は h¹ である
  S3 ：(c) 2.16e-2 → 1.08e-2（1.00）、(n) 2.30e-2 → 1.15e-2（1.00）。S3g：(c) 6.77 → 3.39（**p = 1.00：1 次**）、**(n) 2.63 → 2.64（0 次）**
       → **(β3) 外れ**（S3g の 0 次は、(c) ではなく (n) の組に出た）
  固定した読み：**R-a は成立**（0 次の元の 1 つは、掃過の区間の中の密度の分布）。R-b・R-c は「確かめられない」（D が置いた線に、値が当たらなかった）
  組 (f) の注意：s = 0.5（界面が制御体積の面の上：混ざった制御体積が無い）では、界面の隣の制御体積が (f) に入る。上の実行の (f) の 1 次
  （O3：9.1e-4 → 4.5e-4 など）は、内部の値ではない。

2 回目の追加の行（`--post2`。**まだ流していない条件での確かめ。予測と読みは、流す前に、このコミットに固定して push する**）
  条件：(密度比, C) = (10, 0.4)・(1e6, 0.4)・(1e3, 0.25)。帯は、格子に合う位置。幾何の双対の形。
  組は、界面からの距離で分ける：(c) 切られた区間に接する、(n) それ以外で、制御体積の中心が、どちらかの界面から 3.5 h 以内、(f) それ以外
  運ぶ値：O2・O3・O3g・S3・S3g と、比べる相手として donor・K-C（`343_h1_models.step`。幾何の質量）
  予測：(γ0) O2：3 条件とも、(c) は「0 次」、(n)・(f) は「0（丸め）」（中〜強）
        (γ1) **S3：3 条件とも、(c)・(n) は p ≥ 0.8、(f) は p ≥ 1.5**（中：上の実行で 1.00・1.00。(f) は、上流側の片側 2 次の内部の値）
        (γ2) S3g：3 条件とも、(c)・(n) の少なくとも 1 つが「0 次」（中）
        (γ3) O3：3 条件とも、(c)・(n) は p ≥ 0.8。O3g：(c) は「0 次」（中）
        (γ4) 記録：donor・K-C の組ごとの値（予測：donor の (f) は p = 0.8〜1.2、K-C の (f) は p ≥ 2.5。(c)・(n) の少なくとも 1 つが「0 次」）
  読み（流す前に固定）：(γ1)・(γ2) が当たり → 「**状態を、制御体積の質量の重心の値と読み、掃過の区間の質量の重心で評価する、という位置の扱いで、
        1 ステップの局所の誤差の 0 次は消えて、1 次になる**（密度比 10〜1e6、C = 0.25・0.4。安定性・多ステップは、見ていない）」
        (γ1) が外れ → 「位置の扱いだけでは、消えない条件がある」。(γ1) が当たり、(γ2) が外れ → 「確かめられない」

結果（2 回目の追加の行。予測のコミット df27147 の後）：**(γ0)〜(γ3) は、4 つとも外れ。固定した読みは「位置の扱いだけでは、消えない条件がある」**
  ただし、外れの中身は、D の条件の作り方の誤りが 2 つ：
  (1) (密度比 1e3, C = 0.25) では、組 (c) が空だった（帯の位置 0・0.25・0.5・0.75 と C = 0.25 では、界面が、掃過の区間の端にしか来ない）。
      空の組は「0（丸め）」になり、(c) についての予測が、全て外れた
  (2) 密度比 1e6 では、(c) の誤差が、大きいまま、h に比例して減る（O2：1020 → 512、O3：125 → 62.7、O3g：1350 → 673、S3g：6780 → 3390。p = 1.00）。
      「0 次」（p < 0.5）の語に当たらない。大きさは、密度比 1e3 の値（O2：1.37）の数百倍
  値（N = 512 → 1024）
  密度比 10、C = 0.4 ：O2 (c) 0.795 → 0.796（0 次）。O3 (c) 1.3e-3 → 6.6e-4、(n) 2.4e-3 → 1.2e-3。**S3 (c) 1.32e-2 → 6.61e-3（0.99）、(n) 1.73e-2 → 8.67e-3（1.00）、
                       (f) 1.5e-4 → 3.8e-5（2.00）**。S3g (c) 0.424 → 0.429、(n) 1.82 → 1.84（0 次）。donor (c) 2.03、(n) 2.61（0 次）。K-C (c) 0.35、(n) 1.52（0 次）
  密度比 1e6、C = 0.4：**S3 (c) 2.17e-2 → 1.09e-2、(n) 2.31e-2 → 1.16e-2、(f) 2.00**。S3g (n) 2.64 → 2.65（0 次）。donor (c)・(n) 3.33（0 次）。K-C (c) 0.40、(n) 2.36（0 次）
  密度比 1e3、C = 0.25：(c) は空。**S3 (n) 4.73e-2 → 2.37e-2（1.00）、(f) 2.00**。S3g (n) 13.5 → 6.78（1.00）。donor (n) 6.63（0 次）。K-C (n) 2.50（0 次）
  **S3 は、組が空でない全ての所で p = 0.99〜1.00、大きさ 0.01〜0.05。donor・K-C は、全ての条件で、界面の近くに 0 次の組がある（0.35〜6.6）。**

3 回目の追加の行（`--post3`。**条件の作りを直した、最後の確かめ。読みは、次数の語ではなく、大きさの比を主にする。予測と読みは、流す前に、このコミットに固定**）
  条件：密度比 10・1e3・1e6 × C = 0.25・0.4 の 6 つ。帯は [0.25 + s h, 0.625 + s h)、**s = 0.1・0.35・0.6・0.85**（s = 0.35 で、どちらの C でも、
  掃過の区間が界面に切られる：組 (c) が空にならない。空なら、その条件は「作れていない」と出して、当たりに数えない）。組は、界面からの距離で分ける
  量：組 (c) と (n) を合わせた「界面の近く」の、max|e¹| ÷ (C h)（N = 512 → 1024）
  予測：(δ1) **S3：6 条件とも、界面の近くの p ≥ 0.8**（中：これまでの 5 つの空でない組で 0.99〜1.00）
        (δ2) **S3 の界面の近くの大きさ（N = 1024）は、6 条件とも、S3g の 0.1 倍以下、かつ、K-C の 0.1 倍以下**（中）
        (δ3) donor・K-C：6 条件とも、界面の近くの大きさ（N = 1024）が、N = 512 の値の 0.7 倍以上（減らない。中）
        (δ4) O2（重みなしの平均）の界面の近くの大きさ（N = 1024）は、6 条件とも 0.1 以上（密度の分布を見ない運ぶ値は、小さくならない。中〜強）
  読み（流す前に固定）：(δ1)・(δ2) が当たり → 「状態を、制御体積の質量の重心の値と読み、掃過の区間の質量の重心で評価する、という位置の扱いで、界面の近くの
        1 ステップの局所の誤差は、1 次になり、大きさは、位置を考えない形の 1/10 以下になる（密度比 10〜1e6、C = 0.25・0.4。安定性・多ステップは、見ていない）」
        (δ1) が外れ → 「位置の扱いだけでは、1 次にならない条件がある」。(δ1) が当たり、(δ2) が外れ → 「1 次にはなるが、大きさは 1/10 に届かない条件がある」

結果（3 回目の追加の行。予測のコミット bd65981 の後）：**(δ1)〜(δ4) は、4 つとも当たり**（6 条件とも、組 (c) は空でない）
  界面の近く〔(c) と (n)〕の max|e¹| ÷ (C h)、N = 512 → 1024
  密度比 10 ・C = 0.25：S3 2.45e-2 → 1.23e-2（p = 1.00）、S3g 1.90 → 1.91、K-C 1.54 → 1.55、donor 3.39 → 3.39、O2 0.629 → 0.630
  密度比 10 ・C = 0.40：S3 1.73e-2 → 8.67e-3（1.00）、S3g 1.73 → 1.74、K-C 1.47 → 1.48、donor 2.34 → 2.33、O2 0.575 → 0.576
  密度比 1e3・C = 0.25：S3 4.70e-2 → 2.36e-2（1.00）、S3g 7.82 → 3.91、K-C 2.98 → 3.00、donor 6.60 → 6.60、O2 1.31 → 1.32
  密度比 1e3・C = 0.40：S3 2.24e-2 → 1.12e-2（1.00）、S3g 11.3 → 5.66、K-C 2.81 → 2.83、donor 3.32 → 3.32、O2 1.14 → 0.828
  密度比 1e6・C = 0.25：S3 4.75e-2 → 2.38e-2（1.00）、S3g 7814 → 3907、K-C 3.02 → 3.04、donor 6.66 → 6.66、O2 848 → 424
  密度比 1e6・C = 0.40：S3 2.25e-2 → 1.12e-2（1.00）、S3g 11330 → 5667、K-C 2.84 → 2.86、donor 3.33 → 3.33、O2 1145 → 572
  固定した読み：「状態を、制御体積の質量の重心の値と読み、掃過の区間の質量の重心で評価する、という位置の扱いで、界面の近くの 1 ステップの局所の誤差は、
  1 次になり、大きさは、位置を考えない形の 1/10 以下になる（密度比 10〜1e6、C = 0.25・0.4。安定性・多ステップは、見ていない）」

実行：python design/checks/343_h1_alpha.py     （numpy。1 分ほど）   追加の行：--post、--post2、--post3
"""

import importlib.util
import pathlib

import numpy as np

_here = pathlib.Path(__file__)


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, _here.with_name(file))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MO = _load("mo", "180_models.py")
HM = _load("hm", "343_h1_models.py")
XQ, WQ = np.polynomial.legendre.leggauss(6)
RATIO, C = 1e3, 0.4
DIST = [False]                                                     # --post2: the classes by the distance from the interfaces
BAND = [0.2, 0.6]
WIDE_C = [False]                                                   # --post: the class (c) of the arithmetic form also where the two slab masses differ
OK = [True]


def expect(name, good, text):
    OK[0] = OK[0] and bool(good)
    print("%s %s  %s" % (name, "当たり" if good else "外れ", text), flush=True)


def smooth(x):
    return np.sin(2 * np.pi * x)


def seg(lo, hi, a, b, func=smooth):
    """(∫ρ, ∫ρ w, ∫ρ x, ∫w, cut) over [lo, hi]: density 1 in [a, b) (periodic with period 1), 1/RATIO elsewhere."""
    width = (b - a) % 1.0
    am, bm = a % 1.0, b % 1.0
    brk = sorted({am + k for k in (-1.0, 0.0, 1.0, 2.0)} | {bm + k for k in (-1.0, 0.0, 1.0, 2.0)})
    inside = [e for e in brk if lo + 1e-14 < e < hi - 1e-14]
    pts = [lo] + inside + [hi]
    m = p = mx = pw = 0.0
    for le, ri in zip(pts[:-1], pts[1:]):
        xm = 0.5 * (le + ri)
        rho = 1.0 if np.mod(xm - a, 1.0) < width else 1.0 / RATIO
        x = xm + 0.5 * (ri - le) * XQ
        wv = func(x)
        half = 0.5 * (ri - le)
        m += rho * (ri - le)
        p += rho * half * float((WQ * wv).sum())
        mx += rho * half * float((WQ * x).sum())
        pw += half * float((WQ * wv).sum())
    return m, p, mx, pw, bool(inside)


def geo_state(n, a, b, func=smooth):
    h = 1.0 / n
    out = [seg((d + 0.5) * h, (d + 1.5) * h, a, b, func) for d in range(n)]
    m = np.array([o[0] for o in out])
    return m, np.array([o[1] for o in out]) / m, np.array([o[2] for o in out]) / m


def slabs(n, a, b, face_of):
    """The swept slabs [face − C h, face] of the faces face_of(d)."""
    h = 1.0 / n
    out = [seg(face_of(d) - C * h, face_of(d), a, b) for d in range(n)]
    M = np.array([o[0] for o in out])
    return dict(M=M, P=np.array([o[1] for o in out]), xs=np.array([o[2] for o in out]) / M, W=np.array([o[3] for o in out]) / (C * h),
                cut=np.array([o[4] for o in out]), xg=np.array([face_of(d) - 0.5 * C * h for d in range(n)]))


def classes(mm, cut_face, h, ab=None):
    """(c) the volumes touching a cut slab, (n) the others within 3 of a mixed volume (--post2: with the centre within 3.5 h of
    an interface), (f) the rest."""
    heavy, light = np.abs(mm - h) <= 1e-9 * h, np.abs(mm - h / RATIO) <= 1e-9 * h / RATIO
    mixed = ~(heavy | light)
    touch = cut_face | np.roll(cut_face, 1)                          # the outflow face d or the inflow face d − 1
    if DIST[0] and ab is not None:
        xc = (np.arange(mm.size) + 1.0) * h
        near = np.zeros(mm.size, bool)
        for e in ab:
            near |= np.abs(np.mod(xc - e + 0.5, 1.0) - 0.5) <= 3.5 * h
    else:
        near = np.zeros(mm.size, bool)
        for k in range(-3, 4):
            near |= np.roll(mixed, k)
    return touch, near & ~touch, ~(near | touch)


def one_step_geo(n, sft, kind):
    h = 1.0 / n
    a, b = BAND[0] + sft * h, BAND[1] + sft * h
    mm, w0, xstar = geo_state(n, a, b)
    sl = slabs(n, a, b, lambda d: (d + 1.5) * h)
    out = sl["M"]
    chk = MO.masses(n, RATIO, C, "geo", a, b)
    assert np.abs(mm - chk[0]).max() <= 1e-13 and np.abs(out - chk[1]).max() <= 1e-13
    if kind == "O1":
        wh = sl["P"] / sl["M"]
    elif kind == "O2":
        wh = sl["W"]
    elif kind == "O3":
        wh = smooth(sl["xs"])
    elif kind == "O3g":
        wh = smooth(sl["xg"])
    elif kind in ("donor", "KC"):
        w1h = HM.step(w0, mm, out, C, kind)[0]
        ex = geo_state(n, a + C * h, b + C * h, lambda x: smooth(x - C * h))[1]
        return np.abs(w1h - ex) / (C * h), classes(mm, sl["cut"], h, (a, b))
    elif kind in ("S3", "S3g"):
        xc = (np.arange(n) + 1.0) * h                                 # the geometric centres
        xg_, xu_ = (xstar, np.roll(xstar, 1)) if kind == "S3" else (xc, np.roll(xc, 1))
        xu_ = np.where(xu_ > xg_, xu_ - 1.0, xu_)                      # the periodic wrap of the upstream neighbour
        xe = sl["xs"] if kind == "S3" else sl["xg"]
        wh = w0 + (xe - xg_) * (w0 - np.roll(w0, 1)) / (xg_ - xu_)
    else:
        raise ValueError(kind)
    mm1 = mm - out + np.roll(out, 1)
    w1 = (mm * w0 - out * wh + np.roll(out * wh, 1)) / mm1
    ex = geo_state(n, a + C * h, b + C * h, lambda x: smooth(x - C * h))[1]
    return np.abs(w1 - ex) / (C * h), classes(mm, sl["cut"], h, (a, b))


def one_step_dual(n, sft, kind):
    """The arithmetic dual: the outflow of the dual d is the mean of the slabs of the cell faces x_{d+1}, x_{d+2}."""
    h = 1.0 / n
    a, b = BAND[0] + sft * h, BAND[1] + sft * h

    def state(a_, b_, func):
        cells = [seg(i * h, (i + 1) * h, a_, b_, func) for i in range(n)]
        m, p = np.array([c[0] for c in cells]), np.array([c[1] for c in cells])
        return 0.5 * (m + np.roll(m, -1)), (p + np.roll(p, -1)) / (m + np.roll(m, -1))
    mm, w0 = state(a, b, smooth)
    sl = slabs(n, a, b, lambda i: (i + 1.0) * h)                       # the upper face of the cell i
    out = 0.5 * (sl["M"] + np.roll(sl["M"], -1))
    chk = MO.masses(n, RATIO, C, "dual", a, b)
    assert np.abs(mm - chk[0]).max() <= 1e-13 and np.abs(out - chk[1]).max() <= 1e-13
    if kind == "O1a":
        wh = 0.5 * (sl["P"] + np.roll(sl["P"], -1)) / out
    elif kind == "O2a":
        wh = 0.5 * (sl["W"] + np.roll(sl["W"], -1))
    else:
        raise ValueError(kind)
    mm1 = mm - out + np.roll(out, 1)
    w1 = (mm * w0 - out * wh + np.roll(out * wh, 1)) / mm1
    ex = state(a + C * h, b + C * h, lambda x: smooth(x - C * h))[1]
    cutf = sl["cut"] | np.roll(sl["cut"], -1)
    if WIDE_C[0]:
        cutf = cutf | (np.abs(sl["M"] - np.roll(sl["M"], -1)) > 1e-9 * sl["M"])
    return np.abs(w1 - ex) / (C * h), classes(mm, cutf, h)


def table(kind):
    f = one_step_dual if kind.endswith("a") else one_step_geo
    res = {}
    for n in (512, 1024):
        worst = np.zeros(3)
        for sft in (0.0, 0.25, 0.5, 0.75):
            e, cls = f(n, sft, kind)
            for q, mask in enumerate(cls):
                if mask.any():
                    worst[q] = max(worst[q], e[mask].max())
        res[n] = worst
    words, ps = [], []
    for q in range(3):
        if res[1024][q] <= 1e-9 and res[512][q] <= 1e-9:
            words.append("0（丸め）")
            ps.append(np.nan)
        else:
            p = float(np.log2(res[512][q] / res[1024][q]))
            ps.append(p)
            words.append("0 次" if p < 0.5 else "1 次" if p < 1.5 else "2 次以上")
    print("   %-4s (c) 切られた区間に接する：%.2e → %.2e（p = %s：%s）  (n) 界面の近く：%.2e → %.2e（p = %s：%s）  (f) 内部：%.2e → %.2e（p = %s：%s）" % (
        kind, res[512][0], res[1024][0], "%.2f" % ps[0] if ps[0] == ps[0] else "—", words[0], res[512][1], res[1024][1],
        "%.2f" % ps[1] if ps[1] == ps[1] else "—", words[1], res[512][2], res[1024][2], "%.2f" % ps[2] if ps[2] == ps[2] else "—", words[2]), flush=True)
    return res, ps, words


def near_max(kind):
    """max over (c) and (n) of e1 / (C h) for N = 512, 1024 (the four shifts SHIFTS), and whether (c) is non-empty."""
    f = one_step_geo
    out, has_c = {}, True
    for n in (512, 1024):
        worst, got_c = 0.0, False
        for sft in SHIFTS:
            e, cls = f(n, sft, kind)
            got_c = got_c or bool(cls[0].any())
            m = cls[0] | cls[1]
            worst = max(worst, float(e[m].max()))
        out[n] = worst
        has_c = has_c and got_c
    return out, has_c


SHIFTS = [0.1, 0.35, 0.6, 0.85]


def post3():
    global RATIO, C
    print("3 回目の追加の行：条件の作りを直した確かめ（予測と読みは、流す前のコミットに固定）。界面の近く〔(c) と (n)〕の max|e¹| ÷ (C h)、N = 512 → 1024")
    BAND[0], BAND[1] = 0.25, 0.625
    DIST[0] = True
    d1 = d2 = d3 = d4 = True
    built = True
    for ratio in (10.0, 1e3, 1e6):
        for cc in (0.25, 0.4):
            RATIO, C = ratio, cc
            R = {k: near_max(k) for k in ("O2", "S3", "S3g", "donor", "KC")}
            ok_c = all(R[k][1] for k in R)
            built = built and ok_c
            v = {k: R[k][0] for k in R}
            p3 = float(np.log2(v["S3"][512] / v["S3"][1024]))
            print("  密度比 %-5g C = %.2f%s：S3 %.3e → %.3e（p = %.2f）、S3g %.3e → %.3e、K-C %.3e → %.3e、donor %.3e → %.3e、O2 %.3e → %.3e" % (
                ratio, cc, "" if ok_c else "（(c) が空：作れていない）", v["S3"][512], v["S3"][1024], p3, v["S3g"][512], v["S3g"][1024],
                v["KC"][512], v["KC"][1024], v["donor"][512], v["donor"][1024], v["O2"][512], v["O2"][1024]), flush=True)
            d1 = d1 and p3 >= 0.8
            d2 = d2 and v["S3"][1024] <= 0.1 * v["S3g"][1024] and v["S3"][1024] <= 0.1 * v["KC"][1024]
            d3 = d3 and all(v[k][1024] >= 0.7 * v[k][512] for k in ("donor", "KC"))
            d4 = d4 and v["O2"][1024] >= 0.1
    if not built:
        print("  条件が作れていない組がある：その分は、当たりに数えない")
    expect("(δ1)", d1 and built, "S3：6 条件とも p ≥ 0.8")
    expect("(δ2)", d2 and built, "S3 の大きさ（N = 1024）≤ 0.1 × S3g、≤ 0.1 × K-C（6 条件）")
    expect("(δ3)", d3 and built, "donor・K-C：N = 1024 の値が、N = 512 の 0.7 倍以上（6 条件）")
    expect("(δ4)", d4 and built, "O2：N = 1024 の値が 0.1 以上（6 条件）")
    if d1 and d2 and built:
        print("読み（流す前に固定した表）：状態を、制御体積の質量の重心の値と読み、掃過の区間の質量の重心で評価する、という位置の扱いで、界面の近くの "
              "1 ステップの局所の誤差は、1 次になり、大きさは、位置を考えない形の 1/10 以下になる（密度比 10〜1e6、C = 0.25・0.4。安定性・多ステップは、見ていない）")
    elif built and not d1:
        print("読み（流す前に固定した表）：位置の扱いだけでは、1 次にならない条件がある")
    elif built:
        print("読み（流す前に固定した表）：1 次にはなるが、大きさは 1/10 に届かない条件がある")
    else:
        print("読み：条件が作れていない（確かめられない）")


def post2():
    global RATIO, C
    print("2 回目の追加の行：まだ流していない条件（予測と読みは、流す前のコミットに固定）。組は、界面からの距離で分ける")
    BAND[0], BAND[1] = 0.25, 0.625
    DIST[0] = True
    g0 = g1 = g2 = g3 = True
    for ratio, cc in ((10.0, 0.4), (1e6, 0.4), (1e3, 0.25)):
        RATIO, C = ratio, cc
        print(" 密度比 %g、C = %.2f" % (RATIO, C))
        T = {k: table(k) for k in ("O2", "O3", "O3g", "S3", "S3g", "donor", "KC")}
        g0 = g0 and T["O2"][2] == ["0 次", "0（丸め）", "0（丸め）"]
        p3 = T["S3"][1]
        g1 = g1 and p3[0] >= 0.8 and p3[1] >= 0.8 and p3[2] >= 1.5
        g2 = g2 and ("0 次" in T["S3g"][2][:2])
        po = T["O3"][1]
        g3 = g3 and po[0] >= 0.8 and po[1] >= 0.8 and T["O3g"][2][0] == "0 次"
    expect("(γ0)", g0, "O2：(c) は 0 次、(n)・(f) は丸め（3 条件）")
    expect("(γ1)", g1, "S3：(c)・(n) は p ≥ 0.8、(f) は p ≥ 1.5（3 条件）")
    expect("(γ2)", g2, "S3g：(c)・(n) の少なくとも 1 つが 0 次（3 条件）")
    expect("(γ3)", g3, "O3：(c)・(n) は p ≥ 0.8。O3g：(c) は 0 次（3 条件）")
    if g1 and g2:
        print("読み（流す前に固定した表）：状態を、制御体積の質量の重心の値と読み、掃過の区間の質量の重心で評価する、という位置の扱いで、"
              "1 ステップの局所の誤差の 0 次は消えて、1 次になる（密度比 10〜1e6、C = 0.25・0.4。安定性・多ステップは、見ていない）")
    elif not g1:
        print("読み（流す前に固定した表）：位置の扱いだけでは、消えない条件がある")
    else:
        print("読み（流す前に固定した表）：確かめられない")
    print("2 回目の追加の行：全て当たり" if OK[0] else "2 回目の追加の行：外れあり")


if __name__ == "__main__":
    import sys
    if "--post3" in sys.argv:
        post3()
        print("3 回目の追加の行：全て当たり" if OK[0] else "3 回目の追加の行：外れあり")
        sys.exit(0)
    if "--post2" in sys.argv:
        post2()
        sys.exit(0)
    post = "--post" in sys.argv
    if post:
        BAND[0], BAND[1] = 0.25, 0.625
        WIDE_C[0] = True
        print("追加の行：帯を、格子に合う位置 [0.25 + s h, 0.625 + s h) にした対照（予測と読みは、流す前のコミットに固定）")
    print("1 ステップの局所の誤差 max|e¹| ÷ (C h)（N = 512 → 1024）。密度比 %g、C = %.1f" % (RATIO, C))
    T = {k: table(k) for k in ("O1", "O1a", "O2", "O2a", "O3", "O3g", "S3", "S3g")}
    a0 = all(max(T[k][0][n].max() for n in (512, 1024)) <= 1e-9 for k in ("O1", "O1a"))
    expect("(α0)", a0, "O1・O1a：全ての組で 1e-9 以下")
    a1 = all(T[k][2][0] == "0 次" and T[k][2][1] == "0（丸め）" and T[k][2][2] == "0（丸め）" for k in ("O2", "O2a"))
    expect("(α1)", a1, "O2・O2a：(c) は 0 次、(n)・(f) は 0（丸め）")
    o3n = T["O3"][1][1]
    a2 = T["O3"][1][0] >= 1.5 and T["O3g"][2][0] == "0 次" and (not post or o3n != o3n or o3n >= 0.8)
    expect("(α2)", a2, "O3 の (c)：p = %.2f、(n)：%s。O3g の (c)：%s" % (T["O3"][1][0], "%.2f" % o3n if o3n == o3n else "—", T["O3g"][2][0]))
    s3c, s3n = T["S3"][1][0], T["S3"][1][1]
    a3 = s3c >= 0.8 and (s3n != s3n or s3n >= 0.8) and T["S3g"][2][0] == "0 次"
    expect("(α3)", a3, "S3 の (c)・(n)：p = %.2f・%s。S3g の (c)：%s" % (s3c, "%.2f" % s3n if s3n == s3n else "—", T["S3g"][2][0]))
    print("読み（流す前に固定した表）")
    if a0 and a1:
        print("  R-a：0 次の元の 1 つは、掃過の区間の中の密度の分布である（界面に切られた区間では、運ぶ値は、区間の質量で重みづけた平均でなければならない）")
    else:
        print("  R-a：確かめられない")
    if a0 and a1 and a2:
        print("  R-b：区間の質量の重心での値を運べば、2 次以上に戻る（厳密な点の値を使った場合）：要るのは、評価の位置である")
    else:
        print("  R-b：確かめられない")
    if T["S3g"][2][0] == "0 次" and s3c >= 0.8 and (s3n != s3n or s3n >= 0.8):
        print("  R-c：位置の扱い（状態は制御体積の質量の重心、評価は区間の質量の重心）で、1 ステップの局所の誤差の 0 次は消える（安定性・多ステップは、見ていない）")
    elif s3c < 0.5 or (s3n == s3n and s3n < 0.5):
        print("  R-c：位置の扱いだけでは、消えない：別の元が残る")
    else:
        print("  R-c：確かめられない")
    print("全て当たり" if OK[0] else "外れあり")
