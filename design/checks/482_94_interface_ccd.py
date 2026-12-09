"""#482 順 94：界面の条件を組み込んだ CCD の成立の可能性（1 次元・静止の界面）―― 係数の存在の条件・階数・次数。門つき（`_template.entry6`）。
**ライブラリのコードは、読む・呼ぶだけ。新しい方式の候補は出さない（閉じ方の族は、存在を調べる為の物）。未監修。**

読んだコード（本文は #518 の 51 節。条件の分岐を 1 行ずつ）
  `basilisk_cupy/discretization/ccd.py`：係数 48〜49 行、`ccd_matrices` 84〜123 行（周期の内部の式 98〜114 行＝この台本の `periodic_MR` が写した物。
    **分岐：周期でない時は 115〜117 行の壁の行**〔`_closure_rows` 55〜81 行〕。この台本では、見込み B4 だけが `extrapolate` の壁の行を呼ぶ）。
  `basilisk_cupy/discretization/ccd_coefficients.py`：`CCD_WALL["extrapolate"]` 28〜37 行（I：`f′_0 + (h/6)f″_0 + f′_1 − (h/6)f″_1 = (−2f_0 + 2f_1)/h`、order 4。
    II：`f″_0 + (3/h)f′_0 + ½f″_1 = (−3f_0 + 3f_1)/h²`、order 2。`terms` の組は（微分の階, 節点））。
  `basilisk_cupy/discretization/phase_ccd.py` の頭の注 1〜25 行（相ごとの CCD：切れた面で線を分け、切れた端は `extrapolate` の閉じ方。**呼んでいない**：関係は本文に）。

設定（h = 1 の単位。界面は節点 j と j+1 の間、`x_Γ = (j + a)h`、0 < a < 1。左が相 −、右が相 +）
  界面の条件（c 個。k = 0..c−1）：`u⁺⁽ᵏ⁾(Γ) = ρ_k u⁻⁽ᵏ⁾(Γ)`（+ 既知の跳び g_k）。ρ_0 = 1（[u] = 0）、ρ_1 = β⁻/β⁺（[βu′] = 0）、ρ_2 = γ⁻/γ⁺（[γu″] = 0：方程式から導く 3 つ目）。
  `V_p^c`：両側が p 次以下の多項式で、c 個の条件（跳び 0）を満たす物の空間。次元 `2(p + 1) − min(c, p + 1)`。
  関係：界面の両側 m 個ずつの節点の `(f, f′, f″)`（データ 6m 個）の間の 1 次の式で、`V_p^c` の全てで成り立つ物。その空間を `ℛ_p`（p について入れ子）。
  閉じ方：界面の両隣の 2 節点の未知数 `(f′_j, f″_j, f′_{j+1}, f″_{j+1})` の行 4 本を、**4 本の独立な関係**に替える。解は、4 本の張る部分空間 `W ⊂ ℛ` だけで決まる（行の入れ替え・定数倍・組み合わせに依らない）。

式（51 節）
  (A) 右辺だけの形：跳び `c_k = [u⁽ᵏ⁾]`（k ≤ K）が既知なら、行列はそのままで、界面をまたぐ行の右辺に `J(x) = Σ c_k (x − x_Γ)ᵏ/k!` の補正を足す。行の欠けは `O(h^K)`：**f′ は K 次、f″ は K − 1 次**（6 次まで）。
  (B) 行列を変える形：`dim ℛ_p = 6m − rank(データの写像)`。p ≤ 3m − 1 では写像は単射（各側の p 次式が、m 個の節点で 3 重の零点を持てない）なので
      **`dim ℛ_p = 6m − 2(p + 1) + min(c, p + 1)`**。
      閉じ方の 4 本は、**節点の組に 3 点が収まる内部の行（4(m − 2) 本。どれも ℛ_6 に入る）と独立**でなければならない：「新しい関係」の数は `dim ℛ_p − 4(m − 2)`。
      4 本の新しい関係が取れる最大の次数（6 まで）**`p_w = min(6, ⌊m + 1 + c/2⌋)`**（片側だけ：`m + 1`）。
      m = 2：片側 3（`W = ℛ_3` はちょうど 4 次元で、ライブラリの `extrapolate` の I・II の張る空間）、c = 2 で 4（`W = ℛ_4` はちょうど 4 次元：一意）、c = 3 でも 4。
      m = 3：片側 4、c = 2・3 で 5。m = 4：片側 5、c = 2・3 で 6。m = 5：片側 6。
      〔直し：1 回目の読みの後〕はじめは、内部の行との独立を落として `p_w = ⌊3m − 3 + c/2⌋`（m = 3 で 6・7）と置いた。3 節点の 6 次の関係は 2 本で、内部の行 I・II そのもの（道具の行 S2）：
      それを閉じ方に使うと、同じ行が 2 回入り、行列がつぶれる（1 回目の読みの m = 3 の行：誤差が 1 のまま）。
  (C) 結合した系では、最も次数の低い行の欠け `O(h^{p_w})`（未知数 `(f′, hf″)` の単位）が効く：**f′ は p_w 次、f″ は p_w − 1 次**。

実行（1 回の起動に 1 種類）
  `--tools`
    (T1) 写した `periodic_MR` の `M⁻¹R` が、ライブラリの周期の `D1`・`D2` と一致（最大の成分の 1e-10 倍以内）。
    (T2) 片側・2 節点：P_4 の関係は 1 つで、ライブラリの `extrapolate` の I の係数（1/6・1・−1/6・−2・2）と一致（1e-10）。P_3 の関係は 2 つで、ライブラリの II（`f″_0 + 3f′_0 + ½f″_1 = −3f_0 + 3f_1`）が、その中に在る（食い違い 1e-12）。
    (T3) 作った解：+ 側の関数の界面での値・1 階・2 階が、− 側の ρ_k 倍（食い違い ÷ その階の微分の最大 ≤ 1e-12。〔直し〕はじめは目標の値で割って 1e-9：小さい目標で割ると、物差しが誤差の読みと合わない）。解析の 1 階・2 階が、細かい差分と一致（1e-5 相対）。
    (T4) m = 2・c = 0 の閉じ方（`W = ℛ_3`）で組んだ行列の解が、界面の無い区間でのライブラリの `ccd_matrices(…, extrapolate, extrapolate)` の解と一致する事：
         相 + の区間（節点 j1+1..j2）だけを取り出し、同じデータで、f′・f″ の差が最大の値の 1e-9 倍以内。
    (T5) 比較の成立：読む格子（96・176・256・336）の全てで、界面の物理の位置と、セルの中の位相が同じ（1e-9）。〔1 回目の読みの後に足した〕
    (T6) 内部の行（節点の組に収まる物）が、6 次の関係の空間に入る（1e-12）。m = 3〜5 の閉じ方で組んだ行列の条件数が、周期の行列の 1e4 倍以下（つぶれていない）。〔1 回目の読みの後に足した〕
    (S1 感度) 次数の読み：界面の無い滑らかな関数で、周期の CCD の f′・f″ の傾きが 6 ± 0.35。同じ読みで、補正なしの跳び（K = −1）は傾き 0.5 未満。
    (S2 感度) 階数の読み：界面の無い 3 節点のデータの写像で、関係の数が P_6：2、P_7：1、P_8：0。ライブラリの係数の行 I は P_6 で成り立ち（1e-12）、P_7 で外れる（1e-3 以上）。行 II は P_7 で成り立つ。
  `--read`：見込みは PRED。 `--measure operator`：消去した作用素の性質（測るだけ）。

実行の記録
  `--tools` 1 回目（コミット 341d475）：(T1) 0.0 ｜ (T2) 1.3e-15・8.9e-16・4.7e-16 ｜ (T3) 8.9e-10・1.1e-8 ｜ (T4) 5.3e-14 ｜ **(S1 感度) 外れ**：滑らかな関数の傾き 6.02・6.01・5.98・**5.38**
    （f″ の 128 → 256 が丸めに埋もれた：波 4π では、6 次の誤差が n = 256 で 3e-12。D の「床」の見積もりが 3 桁甘かった＝記号の式を計算せずに置いた）｜ (S2 感度) 当たり。
    直し：関数の 2 つ目の波を 4π → 12π（記号の式で、n = 256 の誤差 f′ 1.1e-9・f″ 2.6e-9）。「床」の数を、その式から置き直した。**見込みの線（次数・幅・格子・位相）は変えていない。読む行は、まだ流していない。**
  `--tools` 2 回目（コミット 75a2ba7）：(T1) 0.0 ｜ (T2) 同じ ｜ (T3) 1.4e-14・1.3e-8 ｜ (T4) 9.3e-14 ｜ (S1 感度) 6.13・6.04・6.03・6.01 ｜ −0.73・−1.05 ｜ (S2 感度) 当たり。全て当たり。
  `--read` 1 回目（コミット 75a2ba7。格子 32〜256、位相 0.2・0.5・0.8）：**見込み 4 本、外れ 3 本**（A1・B1・B3。B4 は当たり：f′ 2.92・3.03、f″ 1.91・2.03）。
    A1：奇数の K（1・3・5）は全て当たり（例 K = 5：f′ 5.12・5.13、4.86・4.97、5.01・5.03）。偶数の K は、3 つの位相でそろって、1 組目が上・2 組目が下に外れた（K = 2：2.41・1.80、K = 4：4.52・3.91）。
        K = 7 の f″ は 5.62・5.10（見込み 6）。
    B1：数は全て式のとおり。m = 3・c = 2 の 1 組で、特異値が境の近くに在り「読めない」＝外れ。
    B3：m = 2 の 3 つの閉じ方は、見込みの前後 ±0.6 にばらついた（36 行のうち当たり 13）。**m = 3 の 2 つの閉じ方は、誤差が 1 のまま（傾き −3〜2）**。
    切り分け（読みの後）：(a) 測り方：格子ごとに `j1 = round(0.3n)` で界面の物理の位置がずれ（0.297・0.297・0.301）、波 12π の位相で跳びの係数が変わった。**比較が成立していなかった**（D の測り方の誤り）。
        (b) m = 3：D の数え上げの誤り（上の (B) の〔直し〕）。
    直し：(a) 界面の物理の位置を固定し、格子を 16 × (6, 11, 16, 21)・位相を 0.2 の倍数に（道具の行 T5）。(b) 式 (B) と、閉じ方の作り方（内部の行と独立な関係を取る）。B1 は有理数の厳密な階数に。
    **見込み A1・B4 の次数と幅は変えていない。B1 (ii)・B3 の m ≥ 3 の行は、式を直して置き直した（1 回目は外れとして数える）。読むのは、あと 1 回だけ。続けて外れたら、この節の数の読みは止める。**
  `--tools` 3 回目（コミット 8d4b4c7）：(T1) 0.0 ｜ (T2) 同じ ｜ (T3) 3.6e-14・1.7e-8 ｜ (T4) 8.1e-14 ｜ (T5) 1.1e-14 ｜ (T6) 5.6e-16、条件数の最大 4.72e4（周期 1.89e3）｜ (S1 感度) 6.03・6.01・6.00・6.00（n = 336 の誤差 1.6e-10・4.8e-10）、−0.92・−0.95 ｜ (S2 感度) 当たり。全て当たり。
  `--read` 2 回目（コミット 8d4b4c7。最後）：**見込み 4 本、外れ 2 本**（A1・B3。B1・B4 は当たり）。
    A1：24 行のうち当たり 20。**f′ は 24 行の全てで min(K, 6) ± 0.19**（K = 0：0.00〜0.11、1：0.96〜1.01、2：2.00〜2.12、3：2.87〜3.03、4：4.00〜4.19、5：4.81〜5.05、6：6.02〜6.10、7：6.02〜6.08）。
        f″ は、K = 0〜5 で K − 1 ± 0.15（−1.01〜−0.85、−0.06〜0.02、1.00〜1.12、1.97〜2.03、2.99〜3.08、3.91〜4.14）、K = 6 で 5.08〜5.40（a = 0.8 の 5.40 が線の外）、
        **K = 7 で 5.07〜5.28（見込み 6：3 つの位相の全てで外れ）**。K = 6 と K = 7 の f″ の誤差は同じ大きさ（n = 336：1.3e-9〜4.3e-9 と 2.0e-9〜5.1e-9）。
    B1（厳密な階数）：60 組の全てで式のとおり（dim ℛ_p、内部の行が ℛ_6 に入り独立、p_w = min(6, ⌊m + 1 + c/2⌋)）。
    B3：84 行のうち当たり 67、読めない 3。m=2・c=0：12/12（f′ 2.79〜3.14、f″ 1.90〜2.16）。m=2・c=2：11/12（3.69〜4.11、2.59〜3.21。外れの 1 行は ρ = (50, 0.07)・a = 0.8：3.69・3.80、2.59・2.74）。
        m=2・c=3：12/12（3.69〜4.30、2.72〜3.29）。m=3・c=0：12/12（3.75〜4.01、2.71〜3.10）。m=3・c=2：8/12（4.88〜5.44、3.84〜4.41。a = 0.2 の 4 行が f′ 5.30〜5.44）。
        m=4・c=2：4/12、読めない 3（ρ = (1e-3, 1e3) の 3 行は、誤差が 1e-11 相対より小さい。読めた 9 行：f′ 4.97〜6.57、f″ 3.94〜5.53）。m=5・c=0：8/12（5.83〜6.57、4.84〜5.65。a = 0.4 の 4 行が 6.57 → 6.20、5.65 → 5.19）。
    B4：f′ 3.03・3.04、f″ 2.04・2.04。
  **続けて 2 回外れたので、この台本の数の読みは、ここで止めた。`--measure operator`（消去した作用素の性質）は流していない。**
  読みの後の D の見方（確かめていない）：K = 7 の f″ が 5 次に留まるのは、内部の行の打ち切りの項（h⁶ × 7 階の微分）が界面で跳ぶ為、と見ている（滑らかな周期の関数では、その項が滑らかで f″ は 6 次：S1）。
    m ≥ 3・c = 2 と m = 5 の外れは、傾きが見込みへ上から近づく途中に見える（格子を足して確かめてはいない）。
  （はじめに、台本を書いている途中で、D の数え上げの誤りを直した：はじめ「(2,2)・c = 3・p = 6 の関係が 1 つ在るので、界面でも 6 次」と置いたが、
   閉じ方には独立な関係が 4 本要る。見込みを固定する前に、式 (B)(C) を上の形に直した）
"""

from __future__ import annotations

import math
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry6  # noqa: E402

ALPHA1, A1, B1 = 7.0 / 16.0, 15.0 / 16.0, 1.0 / 16.0          # ccd.py 48 行
BETA2, A2, B2 = -1.0 / 8.0, 3.0, -9.0 / 8.0                    # ccd.py 49 行
GRIDS = (96, 176, 256, 336)                                    # 〔直し：1 回目の読みの後〕16 × (6, 11, 16, 21)：界面の物理の位置と、セルの中の位相が、全ての格子で同じになる組
PHASES = ((0.2, 0.6), (0.4, 0.8), (0.8, 0.4))                  # (界面 1 の位相, 界面 2 の位相)。0.2 の倍数（(q − 1)·a が整数）
G1_16, G2_16 = 5, 11                                           # 界面の物理の位置：(5 + a)/16、(11 + a2)/16
RATIOS = ((1.0, 1.0), (0.02, 15.0), (50.0, 0.07), (1e-3, 1e3))  # (ρ_1, ρ_2)
TOL_SLOPE = 0.35
RANK_TOL = 1e-9

TOOLS = {
    "T1": {"長さ": "該当しない：行列の一致"},
    "T2": {"長さ": "該当しない：係数の一致"},
    "T3": {"長さ": "該当しない：静的な関数"},
    "T4": {"長さ": "該当しない：静的。同じデータでの解の一致（n = 96、相 + の区間は 36 節点）"},
    "T5": {"長さ": "該当しない：格子の表の確かめ"},
    "T6": {"長さ": "該当しない：行列の階数・条件数（n = 96）"},
    "S1 感度": {"長さ": "該当しない：静的。格子 96〜336 の最後の 2 組"},
    "S2 感度": {"長さ": "該当しない：行列の階数"},
}

PRED = {
    "A1 右辺だけの形：跳びを K 次まで入れると、f′ は K 次、f″ は K − 1 次": {
        "線": "K = 0..7、位相 3 つ、格子 96〜336 の最後の 2 組の傾き（最大ノルム・全ての節点）：f′ が min(K, 6) ± 0.35、f″ が min(K − 1, 6) ± 0.35（K = 0 の f″ は −1 ± 0.35）。全ての K・位相・組で"
              "（〔直し〕格子は、はじめ 32〜256・位相 0.2・0.5・0.8：格子ごとに界面の物理の位置がずれていた。次数と幅は同じ）",
        "見積もり": "行 I の欠け：`c_{K+1} h^K [(7/16)d^K/K! ∓ (1/16)d^{K−1}/(K−1)! − (15/16)d^{K+1}/(K+1)!]`。右の節点の行（d = −a）では、3 項が同じ符号で、消えない。行 II は h を掛けて同じ次数",
        "感度": "S1 感度",
        "時刻": "該当しない：静的（界面の物理の位置とセルの中の位相は、道具の行 T5 で、全ての格子で同じ）",
        "退化": "誤差が、関数の微分の大きさの 1e-11 倍より小さい組は「読めない」（当たりにしない）",
        "床": 2e3,       # 最小の読む量：6 次・n = 336・波 12π の f″ の誤差（記号の式から 2.6e-9 × (256/336)⁶ = 5e-10 相対）÷ 丸め（ε·9.6n²·|f|/|f″| = 2.6e-13）
    },
    "B1 関係の数と、4 本の新しい関係が取れる最大の次数は、数え上げの式のとおり": {
        "線": "有理数の厳密な階数で、(a, ρ_1, ρ_2) の 3 組・c = 0..3 の全てについて、(i) m = 1〜5、p = 0..min(6, 3m − 1) で `dim ℛ_p = 6m − 2(p + 1) + min(c, p + 1)`、"
              "(ii) m = 2〜5 で、節点の組に収まる内部の行 4(m − 2) 本が `ℛ_6` に入り、独立で、「新しい関係」の数 `dim ℛ_p − 4(m − 2)` が 4 以上になる最大の p（6 まで）が `min(6, ⌊m + 1 + c/2⌋)`",
        "見積もり": "p ≤ 3m − 1 では、各側の p 次式は m 個の節点で 3 重の零点を持てないので、データの写像は単射。内部の行は、片側の 6 次式で成り立つ関係",
        "感度": "S2 感度",
        "時刻": "該当しない：静的",
        "退化": "該当しない：有理数の厳密な階数（境が無い。〔直し〕はじめは浮動小数の特異値の境で数え、1 組が境の近くで「読めない」になった）",
        "床": "該当しない：厳密な階数",
    },
    "B3 行列を変える形の次数：f′ は p_w、f″ は p_w − 1": {
        "線": "作った解（区分的に滑らかで、c = 2 の条件を満たし、3 つ目の条件は満たさない関数。c = 3 の閉じ方には 3 つとも満たす関数）、位相 3 つ、(ρ_1, ρ_2) の 4 組、格子 96〜336 の最後の 2 組の傾き（最大ノルム）："
              "m=2・c=0（p_w 3）は f′ 3・f″ 2。m=2・c=2（4）は 4・3。m=2・c=3（4）は 4・3。m=3・c=0（4）は 4・3。m=3・c=2（5）は 5・4。m=4・c=2（6）は 6・5。m=5・c=0（6）は 6・5。どれも ± 0.35、全ての組で"
              "（〔直し〕はじめの m = 3 の行〔p_w 6・7〕は、D の数え上げの誤り：3 節点の 6 次の関係は内部の行そのもので、行列がつぶれた。1 回目の読みの後に、式を直した）",
        "見積もり": "4 本の新しい関係のうち最も次数の低い物の欠け `O(h^{p_w})`（`(f′, hf″)` の単位）が、4 つの未知数の全てに入る。内部の行は 6 次",
        "感度": "S1 感度",
        "時刻": "該当しない：静的（T5）",
        "退化": "誤差が、関数の微分の大きさの 1e-11 倍より小さい組は「読めない」（当たりにしない）",
        "床": 5e1,       # 最小の読む量：6 次・n = 336 の f′ の誤差（記号の式から 1.1e-9 × (256/336)⁶ = 2e-10 相対）÷ 丸め（ε·2n·|f|/|f′| = 5e-15 に、比が 1e3 の組の桁落ち 1e3 倍を見て 5e-12）= 4e1〜。f″ は 5 次で、これより大きい
    },
    "B4 ライブラリの extrapolate の壁の行（I：4 次、II：2 次）では、f′ は 3 次、f″ は 2 次": {
        "線": "周期でない区間・滑らかな関数・`ccd_matrices(n, h, extrapolate, extrapolate)`：最大ノルムの誤差の傾き（格子 96〜336 の最後の 2 組）が、f′ 3 ± 0.35、f″ 2 ± 0.35",
        "見積もり": "行 II の欠け `O(h²)` に h を掛けた `O(h³)` が、未知数 `(f′, hf″)` の右辺に入る（(C) の m = 2・c = 0 と同じ）",
        "感度": "S1 感度",
        "時刻": "該当しない：静的",
        "退化": "該当しない（誤差は 1e-5 以上）",
        "床": 1e5,       # 最小の読む量：1 回目の読みの n = 256 の値（f′ 3.2e-4、f″ 1.1e-2）÷ 丸め（1e-13・3e-11）の小さい方 3e8 を、3 桁下げた
    },
}


# ---------------------------------------------------------------- 周期の内部の式（ccd.py 98〜114 行の写し）
def periodic_MR(n, h):
    M = np.zeros((2 * n, 2 * n))
    R = np.zeros((2 * n, n))
    for k in range(n):
        km, kp = (k - 1) % n, (k + 1) % n
        i, j = 2 * k, 2 * k + 1
        M[i, i] = 1.0
        M[i, 2 * km] += ALPHA1
        M[i, 2 * kp] += ALPHA1
        M[i, 2 * km + 1] += B1 * h
        M[i, 2 * kp + 1] -= B1 * h
        R[i, kp] += A1 / h
        R[i, km] -= A1 / h
        M[j, j] = 1.0
        M[j, 2 * km + 1] += BETA2
        M[j, 2 * kp + 1] += BETA2
        M[j, 2 * km] += B2 / h
        M[j, 2 * kp] -= B2 / h
        R[j, km] += A2 / h ** 2
        R[j, kp] += A2 / h ** 2
        R[j, k] -= 2 * A2 / h ** 2
    return M, R


def lib(n, h, kind="periodic"):
    from basilisk_cupy.discretization.ccd import ccd_matrices
    return ccd_matrices(n, h, kind, kind)[:2]


def slope(e_coarse, e_fine, ratio=2.0):
    return math.log(e_coarse / e_fine) / math.log(ratio)


# ---------------------------------------------------------------- (B) データの写像と、関係の空間
def basis(p, c, rho):
    """V_p^c の基底。各要素は (自分の側の係数, 向こう側の係数)：s の昇べきの係数の並び。rho[k] = 向こう側 ÷ 自分の側（k < c）。"""
    out = []
    for k in range(p + 1):
        o = np.zeros(p + 1)
        x = np.zeros(p + 1)
        if k < c:
            sc = max(1.0, abs(rho[k]))                    # 大きい比で行が偏らないように、関数ごとに割る
            o[k] = 1.0 / sc
            x[k] = rho[k] / sc
        else:
            o[k] = 1.0
        out.append((o, x))
    for k in range(c, p + 1):
        o = np.zeros(p + 1)
        x = np.zeros(p + 1)
        x[k] = 1.0
        out.append((o, x))
    return out


def _jet(coef, s):
    P = np.polynomial.polynomial
    w = float(P.polyval(s, coef))
    w1 = float(P.polyval(s, P.polyder(coef))) if len(coef) > 1 else 0.0
    w2 = float(P.polyval(s, P.polyder(coef, 2))) if len(coef) > 2 else 0.0
    return w, w1, w2


def datamap(own, oth, p, c, rho):
    """行 = V_p^c の基底、列 = 節点ごとの (A, B, E)：関係 `Σ A_q w′(s_q) + B_q w″(s_q) − E_q w(s_q) = 0`（h = 1 の単位）。
    own・oth は、界面からの位置（h の単位、符号つき）。全ての成分が 0 の行（節点の無い側だけの関数）は除く。行は正規化する。"""
    nodes = [(s, 0) for s in own] + [(s, 1) for s in oth]
    sc = max(1.0, max(abs(s) for s, _ in nodes))          # 多項式は t = s/sc のべきで持つ（条件数を下げる。界面の条件の比は、両側が同じ尺度なので変わらない）
    rows = []
    for o, x in basis(p, c, rho):
        row = np.zeros(3 * len(nodes))
        for q, (s, side) in enumerate(nodes):
            w, w1, w2 = _jet(x if side else o, s / sc)
            row[3 * q], row[3 * q + 1], row[3 * q + 2] = w1 / sc, w2 / sc ** 2, -w
        nrm = float(np.linalg.norm(row))
        if nrm > 0.0:
            rows.append(row / nrm)
    return np.array(rows).reshape(len(rows), 3 * len(nodes))


def nullspace(D, tol=RANK_TOL):
    """(関係の空間の正規直交の基底〔列〕, 境の近くに特異値が在るか)。"""
    ncol = D.shape[1]
    if D.shape[0] == 0:
        return np.eye(ncol), False
    u, sv, vt = np.linalg.svd(D, full_matrices=True)
    r = int((sv >= tol * sv[0]).sum())
    near = bool(((sv > tol * sv[0] * 1e-2) & (sv < tol * sv[0] * 1e2)).any())
    return vt[r:].T.copy(), near


def dim_formula(m, p, c):
    return 6 * m - 2 * (p + 1) + min(c, p + 1)


def pw_formula(m, c):
    """4 本の「新しい」関係（内部の行と独立な物）が取れる最大の次数（6 まで）。"""
    return min(6, (2 * m + 2 + c) // 2)


ROW_I = ((ALPHA1, B1, -A1), (1.0, 0.0, 0.0), (ALPHA1, -B1, A1))          # 内部の行 I：（左隣, 中心, 右隣）の (A, B, E)
ROW_II = ((B2, BETA2, A2), (0.0, 1.0, -2 * A2), (-B2, BETA2, A2))         # 内部の行 II


def existing(m):
    """閉じ方の節点の組（自分の側 m 個：界面から遠ざかる順、向こう側 m 個：同じ）の中に、3 点が収まる内部の行（中心が界面から 2 番目〜m − 1 番目の節点）。
    列 = 行、成分 = 節点ごとの (A, B, E)。4(m − 2) 本。"""
    cols = []
    for side in (0, 1):
        for k in range(1, m - 1):
            # 自分の側（界面の左）：節点の番号 k は左へ k 個。左隣は k + 1、右隣は k − 1。向こう側（右）：左隣は k − 1、右隣は k + 1。
            left, right = (k + 1, k - 1) if side == 0 else (k - 1, k + 1)
            for row in (ROW_I, ROW_II):
                v = np.zeros(6 * m)
                for node, (A, B, E) in zip((left, k, right), row):
                    q = side * m + node
                    v[3 * q], v[3 * q + 1], v[3 * q + 2] = A, B, E
                cols.append(v)
    return np.array(cols).T.reshape(6 * m, len(cols))


def closure_space(own, oth, c, rho):
    """4 本の「新しい」関係の張る空間 W（列が正規直交）、その最も低い次数 p_w、（内部の行を法として）一意か。
    次数 6 から下へ、関係の空間（入れ子）を取り、内部の行（existing）と既に取った物に直交する向きを足していく。"""
    m = len(own)
    assert len(oth) == m
    E = existing(m)
    Eo = np.linalg.svd(E, full_matrices=False)[0] if E.shape[1] else np.zeros((6 * m, 0))
    W = np.zeros((6 * m, 0))
    for p in range(6, -1, -1):
        N, _ = nullspace(datamap(own, oth, p, c, rho))
        if N.shape[1] == 0:
            continue
        base = np.concatenate([Eo, W], axis=1)
        rest = N - base @ (base.T @ N)
        u, sv, _ = np.linalg.svd(rest, full_matrices=False)
        k = int((sv > 1e-6).sum())
        if W.shape[1] + k < 4:
            W = np.concatenate([W, u[:, :k]], axis=1)
            continue
        need = 4 - W.shape[1]
        return np.concatenate([W, u[:, :need]], axis=1), p, k == need
    raise RuntimeError("関係が 4 本取れない")


# ---- 厳密な（有理数の）階数：B1 用
def exact_datamap(m, p, c, a, rho):
    """`datamap` と同じ式を、有理数で（べきの基底、尺度なし）。a・rho は有理数。"""
    import sympy as sp
    own = [-a - k for k in range(m)]
    oth = [1 - a + k for k in range(m)]
    funcs = []                                             # (べき k, 自分の側の係数, 向こう側の係数)
    for k in range(p + 1):
        funcs.append((k, sp.Integer(1), sp.sympify(rho[k]) if k < c else sp.Integer(0)))
    for k in range(c, p + 1):
        funcs.append((k, sp.Integer(0), sp.Integer(1)))
    rows = []
    for k, co, cx in funcs:
        row = []
        for coef, pts in ((co, own), (cx, oth)):
            for q in pts:
                w = coef * q ** k
                w1 = coef * k * q ** (k - 1) if k >= 1 else sp.Integer(0)
                w2 = coef * k * (k - 1) * q ** (k - 2) if k >= 2 else sp.Integer(0)
                row += [w1, w2, -w]
        rows.append(row)
    return sp.Matrix(rows)


def exact_existing(m):
    import sympy as sp
    R = sp.Rational
    rI = ((R(7, 16), R(1, 16), -R(15, 16)), (1, 0, 0), (R(7, 16), -R(1, 16), R(15, 16)))
    rII = ((-R(9, 8), -R(1, 8), 3), (0, 1, -6), (R(9, 8), -R(1, 8), 3))
    cols = []
    for side in (0, 1):
        for k in range(1, m - 1):
            left, right = (k + 1, k - 1) if side == 0 else (k - 1, k + 1)
            for row in (rI, rII):
                v = [0] * (6 * m)
                for node, (A, B, E) in zip((left, k, right), row):
                    q = side * m + node
                    v[3 * q], v[3 * q + 1], v[3 * q + 2] = A, B, E
                cols.append(v)
    return sp.Matrix(cols).T if cols else sp.zeros(6 * m, 0)


# ---------------------------------------------------------------- 作った解
class Sinus:
    """Σ A sin(ωx + φ)。任意の階の微分が解析で出る。"""

    def __init__(self, terms):
        self.terms = terms

    def d(self, x, k=0):
        x = np.asarray(x, dtype=float)
        out = np.zeros_like(x)
        for A, w, ph in self.terms:
            out = out + A * w ** k * np.sin(w * x + ph + k * math.pi / 2)
        return out


UM = Sinus(((1.0, 2 * math.pi, 0.3), (0.5, 12 * math.pi, 1.2)))         # 相 −（周期 1）。〔直し〕2 つ目の波は、はじめ 4π：6 次の f″ の誤差が n = 256 で丸めに埋もれた（道具の行 1 回目）
UP_A = Sinus(((0.7, 12 * math.pi, 1.0 + math.pi / 2), (0.4, 2 * math.pi, 2.0)))  # (A) の相 +（周期 1。条件は課さない）。〔直し〕同じ理由で 4π → 12π


class Plus:
    """(B) の相 +：区間 [g1, g2] で、両端の値・1 階・2 階が、相 − の (ρ_0, ρ_1, k2·ρ_2) 倍（2 階には add2 を足す）になる関数。
    5 次の Hermite の多項式 + 両端で 3 重に消える山 `sin³(π(x − g1)/L)·cos(2πx)`。k2 = 1・add2 = 0 なら、3 つの条件を満たす。"""

    def __init__(self, g1, g2, rho, k2=1.0, add2=0.0):
        self.g1, self.L = g1, g2 - g1
        L = self.L
        tgt = []
        for g in (g1, g2):
            tgt += [rho[0] * float(UM.d(g, 0)), rho[1] * float(UM.d(g, 1)) * L, (k2 * rho[2] * float(UM.d(g, 2)) + add2) * L * L]
        A = np.zeros((6, 6))
        for r, (t, k) in enumerate(((0.0, 0), (0.0, 1), (0.0, 2), (1.0, 0), (1.0, 1), (1.0, 2))):
            for m in range(k, 6):
                A[r, m] = math.factorial(m) / math.factorial(m - k) * (t ** (m - k))
        self.c = np.linalg.solve(A, np.array(tgt))

    def d(self, x, k=0):
        P = np.polynomial.polynomial
        x = np.asarray(x, dtype=float)
        t = (x - self.g1) / self.L
        z = math.pi * t
        zp = math.pi / self.L
        w = 2 * math.pi
        # p = sin³ z = (3 sin z − sin 3z)/4、q = cos(wx)
        p0 = (3 * np.sin(z) - np.sin(3 * z)) / 4
        p1 = (3 * np.cos(z) - 3 * np.cos(3 * z)) / 4 * zp
        p2 = (-3 * np.sin(z) + 9 * np.sin(3 * z)) / 4 * zp ** 2
        q0, q1, q2 = np.cos(w * x), -w * np.sin(w * x), -w * w * np.cos(w * x)
        if k == 0:
            return P.polyval(t, self.c) + p0 * q0
        if k == 1:
            return P.polyval(t, P.polyder(self.c)) / self.L + p1 * q0 + p0 * q1
        if k == 2:
            return P.polyval(t, P.polyder(self.c, 2)) / self.L ** 2 + p2 * q0 + 2 * p1 * q1 + p0 * q2
        raise ValueError(k)


def geometry(n, ph):
    """節点 j1・j2、位相、界面の位置。界面の物理の位置は格子に依らない：(5 + a)/16、(11 + a2)/16。相 + は節点 j1+1..j2。"""
    g1, g2 = (G1_16 + ph[0]) / 16.0, (G2_16 + ph[1]) / 16.0
    j1, j2 = int(math.floor(g1 * n + 1e-9)), int(math.floor(g2 * n + 1e-9))
    return j1, j2, g1 * n - j1, g2 * n - j2, g1, g2


def piecewise(n, a, up, um=UM):
    j1, j2, a1, a2, g1, g2 = geometry(n, a)
    x = np.arange(n) / n
    plus = np.zeros(n, dtype=bool)
    plus[j1 + 1:j2 + 1] = True
    f = [np.where(plus, up.d(x, k), um.d(x, k)) for k in range(3)]
    return x, plus, f


def rel_err(y, f):
    e1 = float(np.abs(y[0::2] - f[1]).max()) / float(np.abs(f[1]).max())
    e2 = float(np.abs(y[1::2] - f[2]).max()) / float(np.abs(f[2]).max())
    return e1, e2


# ---------------------------------------------------------------- (A) 右辺だけの形
def rhs_only(n, a, K):
    """跳びを K 次まで入れた、右辺の補正つきの周期の CCD。K = −1 は補正なし。返す：(f′ の誤差, f″ の誤差)（最大ノルム ÷ 微分の最大）。"""
    h = 1.0 / n
    M, R = periodic_MR(n, h)
    j1, j2, a1, a2, g1, g2 = geometry(n, a)
    x, plus, f = piecewise(n, a, UP_A)
    corr = np.zeros(2 * n)

    def J(g, sign, xq, order):
        """Σ_{k ≤ K} c_k (xq − g)^{k − order}/(k − order)!、c_k = [u⁽ᵏ⁾] = 右 − 左。界面 1：右が +（sign = 1）。界面 2：右が −（sign = −1）。"""
        tot = 0.0
        for k in range(order, K + 1):
            ck = sign * (float(UP_A.d(g, k)) - float(UM.d(g, k)))
            tot += ck * (xq - g) ** (k - order) / math.factorial(k - order)
        return tot

    for g, jl, sign in ((g1, j1, 1.0), (g2, j2, -1.0)):
        q, r = jl, jl + 1                                  # 周期の折り返しはまたがない（j2 + 1 < n）
        xq, xr = q * h, r * h
        # 左の節点 q の行：右隣 r の値を、左の関数の延長に（実際の値 − J）。右の節点 r の行：左隣 q の値を、右の関数の延長に（実際の値 + J）。
        # 式 `Σ M (y + δy) = Σ R (f + δf)` から、右辺の補正は `R δf − M δy`。
        for row_node, nb, xn, sg in ((q, r, xr, -1.0), (r, q, xq, 1.0)):
            d0, d1, d2 = sg * J(g, sign, xn, 0), sg * J(g, sign, xn, 1), sg * J(g, sign, xn, 2)
            for row in (2 * row_node, 2 * row_node + 1):
                corr[row] += R[row, nb] * d0 - M[row, 2 * nb] * d1 - M[row, 2 * nb + 1] * d2
    y = np.linalg.solve(M, R @ f[0] + corr)
    return rel_err(y, f)


# ---------------------------------------------------------------- (B) 行列を変える形の組み立て
def with_closures(n, a, rho, m, c):
    """周期の内部の式の、界面の両隣の 4 節点の行（界面ごとに 4 本）を、関係の空間 W の 4 本に替えた `(M, R, p_w の最小, 一意か)`。rho = (1, ρ_1, ρ_2)：+ ÷ −。
    行は「行 I の単位」（f′ の係数が O(1)）で入れる：M[·, f′] = A、M[·, f″] = B h、R = E / h。"""
    h = 1.0 / n
    M, R = periodic_MR(n, h)
    j1, j2, a1, a2, g1, g2 = geometry(n, a)
    inv = tuple(1.0 / r for r in rho)
    pws, uniq = [], True
    for jl, aa, rr in ((j1, a1, rho), (j2, a2, inv)):         # 自分の側 = 左。界面 1：左が −（向こう ÷ 自分 = ρ）。界面 2：左が +（1/ρ）
        own_idx = [jl - k for k in range(m)]
        oth_idx = [jl + 1 + k for k in range(m)]
        own = [-aa - k for k in range(m)]
        oth = [1.0 - aa + k for k in range(m)]
        W, pw, un = closure_space(own, oth, c, rr)
        pws.append(pw)
        uniq = uniq and un
        idx = [i % n for i in own_idx + oth_idx]
        for t, row in enumerate((2 * jl, 2 * jl + 1, 2 * (jl + 1), 2 * (jl + 1) + 1)):
            M[row, :] = 0.0
            R[row, :] = 0.0
            for q, g in enumerate(idx):
                M[row, 2 * g] += W[3 * q, t]
                M[row, 2 * g + 1] += W[3 * q + 1, t] * h
                R[row, g] += W[3 * q + 2, t] / h
    return M, R, min(pws), uniq


def closure_errors(n, a, rho, m, c, k2=1.0, add2=0.0):
    j1, j2, a1, a2, g1, g2 = geometry(n, a)
    up = Plus(g1, g2, rho, k2, add2)
    x, plus, f = piecewise(n, a, up)
    M, R, pw, un = with_closures(n, a, rho, m, c)
    y = np.linalg.solve(M, R @ f[0])
    return rel_err(y, f)


def last_two(errs, grids=GRIDS):
    return [slope(errs[i], errs[i + 1], grids[i + 1] / grids[i]) for i in (len(errs) - 3, len(errs) - 2)]


# ---------------------------------------------------------------- 道具の行
def tools():
    ok = {}
    n = 32
    h = 1.0 / n
    M, R = periodic_MR(n, h)
    T = np.linalg.solve(M, R)
    D1, D2 = lib(n, h)
    t1 = max(float(np.abs(T[0::2] - D1).max()) / float(np.abs(D1).max()), float(np.abs(T[1::2] - D2).max()) / float(np.abs(D2).max()))
    ok["T1"] = t1 <= 1e-10
    print("(T1) 写した式の M⁻¹R と、ライブラリの D1・D2 の差（相対）%.1e  %s" % (t1, "当たり" if ok["T1"] else "外れ"))

    one = (1.0, 1.0, 1.0)
    N4, _ = nullspace(datamap([0.0, 1.0], [], 4, 0, one))                    # 節点 0・1（片側）。並び：A0 B0 E0 A1 B1 E1
    N3, _ = nullspace(datamap([0.0, 1.0], [], 3, 0, one))
    libI = np.array([1.0, 1.0 / 6.0, -2.0, 1.0, -1.0 / 6.0, 2.0])            # f′_0 + (1/6)f″_0 + f′_1 − (1/6)f″_1 = −2f_0 + 2f_1
    libII = np.array([3.0, 1.0, -3.0, 0.0, 0.5, 3.0])                         # f″_0 + 3f′_0 + ½f″_1 = −3f_0 + 3f_1
    t2a = float(np.abs(N4[:, 0] / N4[0, 0] - libI).max()) if N4.shape[1] == 1 else float("inf")
    t2b = float(np.abs(libII - N3 @ (N3.T @ libII)).max())
    t2c = float(np.abs(libI - N3 @ (N3.T @ libI)).max())
    ok["T2"] = N4.shape[1] == 1 and N3.shape[1] == 2 and t2a <= 1e-10 and t2b <= 1e-12 and t2c <= 1e-12
    print("(T2) 片側・2 節点：P_4 の関係の数 %d（I の係数との差 %.1e）、P_3 の関係の数 %d（II・I が、その空間から外れる大きさ %.1e・%.1e）  %s"
          % (N4.shape[1], t2a, N3.shape[1], t2b, t2c, "当たり" if ok["T2"] else "外れ"))

    worst_c, worst_d = 0.0, 0.0
    for rho12 in RATIOS:
        rho = (1.0,) + rho12
        j1, j2, a1, a2, g1, g2 = geometry(96, PHASES[0])
        up = Plus(g1, g2, rho)
        for g in (g1, g2):
            for k in range(3):
                want_k = rho[k] * float(UM.d(g, k))
                scale_k = float(np.abs(up.d(np.linspace(g1, g2, 201), k)).max())      # その階の微分の最大（誤差を割る物差しと同じ）
                worst_c = max(worst_c, abs(float(up.d(g, k)) - want_k) / scale_k)
        xs = np.linspace(g1 + 0.01, g2 - 0.01, 7)
        e = 1e-5
        d1 = (up.d(xs + e, 0) - up.d(xs - e, 0)) / (2 * e)
        d2 = (up.d(xs + e, 1) - up.d(xs - e, 1)) / (2 * e)
        worst_d = max(worst_d, float(np.abs(d1 - up.d(xs, 1)).max() / np.abs(up.d(xs, 1)).max()), float(np.abs(d2 - up.d(xs, 2)).max() / np.abs(up.d(xs, 2)).max()))
    ok["T3"] = worst_c <= 1e-12 and worst_d <= 1e-5
    print("(T3) 作った解：界面の条件の食い違い（÷ その階の微分の最大）%.1e、解析の微分と差分の差（相対）%.1e  %s" % (worst_c, worst_d, "当たり" if ok["T3"] else "外れ"))

    n = 96
    h = 1.0 / n
    rho = (1.0, 0.02, 15.0)
    j1, j2, a1, a2, g1, g2 = geometry(n, PHASES[0])
    x, plus, f = piecewise(n, PHASES[0], Plus(g1, g2, rho))
    Mc, Rc, pw, un = with_closures(n, PHASES[0], rho, 2, 0)
    y = np.linalg.solve(Mc, Rc @ f[0])
    seg = slice(j1 + 1, j2 + 1)
    D1e, D2e = lib(j2 - j1, h, "extrapolate")
    t4 = max(float(np.abs(y[0::2][seg] - D1e @ f[0][seg]).max()) / float(np.abs(f[1][seg]).max()), float(np.abs(y[1::2][seg] - D2e @ f[0][seg]).max()) / float(np.abs(f[2][seg]).max()))
    ok["T4"] = t4 <= 1e-9 and pw == 3 and un
    print("(T4) m = 2・c = 0 の閉じ方（p_w = %d、一意：%s）の解と、ライブラリの extrapolate の区間の解の差（相対）%.1e  %s" % (pw, un, t4, "当たり" if ok["T4"] else "外れ"))

    t5 = 0.0
    for ph in PHASES:
        gs = [geometry(nn, ph) for nn in GRIDS]
        t5 = max([t5] + [abs(g[2] - ph[0]) for g in gs] + [abs(g[3] - ph[1]) for g in gs] + [abs(g[4] - gs[0][4]) for g in gs] + [abs(g[5] - gs[0][5]) for g in gs])
    ok["T5"] = t5 <= 1e-9
    print("(T5) 比較の成立：全ての格子で、界面の物理の位置と、セルの中の位相が同じ（外れの最大 %.1e）  %s" % (t5, "当たり" if ok["T5"] else "外れ"))

    worst6, cond6 = 0.0, 0.0
    for m_, c_ in ((3, 0), (3, 2), (4, 2), (5, 0)):
        a_ = 0.4
        own = [-a_ - k for k in range(m_)]
        oth = [1.0 - a_ + k for k in range(m_)]
        E = existing(m_)
        D6 = datamap(own, oth, 6, c_, (1.0, 0.02, 15.0))
        worst6 = max(worst6, float(np.abs(D6 @ E).max()))
        Mc, Rc, pw, un = with_closures(96, PHASES[1], (1.0, 0.02, 15.0), m_, c_)
        sv = np.linalg.svd(Mc @ np.diag(np.tile([1.0, 96.0], 96)), compute_uv=False)
        cond6 = max(cond6, sv[0] / sv[-1])
    Mp, Rp = periodic_MR(96, 1.0 / 96)
    svp = np.linalg.svd(Mp @ np.diag(np.tile([1.0, 96.0], 96)), compute_uv=False)
    ok["T6"] = worst6 <= 1e-12 and cond6 <= 1e4 * svp[0] / svp[-1]
    print("(T6) 内部の行が、6 次の関係の空間に入る（食い違い %.1e）。m = 3〜5 の閉じ方の行列が、つぶれていない（条件数の最大 %.2e、周期 %.2e）  %s" % (worst6, cond6, svp[0] / svp[-1], "当たり" if ok["T6"] else "外れ"))

    es = []
    for nn in GRIDS:
        hh = 1.0 / nn
        xx = np.arange(nn) / nn
        D1, D2 = lib(nn, hh)
        es.append((float(np.abs(D1 @ UM.d(xx) - UM.d(xx, 1)).max() / np.abs(UM.d(xx, 1)).max()), float(np.abs(D2 @ UM.d(xx) - UM.d(xx, 2)).max() / np.abs(UM.d(xx, 2)).max())))
    s1 = last_two([e[0] for e in es]) + last_two([e[1] for e in es])
    raw = [rhs_only(nn, PHASES[0], -1)[0] for nn in GRIDS]
    s_raw = last_two(raw)
    ok["S1 感度"] = all(abs(v - 6.0) <= TOL_SLOPE for v in s1) and all(v < 0.5 for v in s_raw)
    print("(S1 感度) 滑らかな関数の傾き %s（n = 336 の誤差 %.1e・%.1e）｜ 補正なしの跳びの傾き %s  %s" % (" ".join("%.2f" % v for v in s1), es[-1][0], es[-1][1], " ".join("%.2f" % v for v in s_raw), "当たり" if ok["S1 感度"] else "外れ"))

    three = [-1.0, 0.0, 1.0]
    cnt = [nullspace(datamap(three, [], p, 0, one))[0].shape[1] for p in (6, 7, 8)]
    rowI = np.array([v for t in ROW_I for v in t])                             # 節点 −1・0・1 の並び：A B E
    rowII = np.array([v for t in ROW_II for v in t])
    rI6 = float(np.abs(datamap(three, [], 6, 0, one) @ rowI).max())
    rI7 = float(np.abs(datamap(three, [], 7, 0, one) @ rowI).max())
    rII7 = float(np.abs(datamap(three, [], 7, 0, one) @ rowII).max())
    ok["S2 感度"] = cnt == [2, 1, 0] and rI6 <= 1e-12 and rI7 >= 1e-3 and rII7 <= 1e-12
    print("(S2 感度) 関係の数 P_6・P_7・P_8：%s ｜ 行 I の食い違い P_6 %.1e・P_7 %.1e ｜ 行 II の食い違い P_7 %.1e  %s" % (cnt, rI6, rI7, rII7, "当たり" if ok["S2 感度"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


# ---------------------------------------------------------------- 読む行
def _read_slopes(label, fn, want1, want2):
    """fn(n, ph) → (e1, e2)。全ての位相で、最後の 2 組の傾きを読む。「読めない」組が在れば、当たりにしない。"""
    good = True
    for ph in PHASES:
        errs = [fn(n, ph) for n in GRIDS]
        e1 = [e[0] for e in errs]
        e2 = [e[1] for e in errs]
        unreadable = min(e1) < 1e-11 or min(e2) < 1e-11
        s1, s2 = last_two(e1), last_two(e2)
        hit = (not unreadable) and all(abs(v - want1) <= TOL_SLOPE for v in s1) and all(abs(v - want2) <= TOL_SLOPE for v in s2)
        good = good and hit
        print("  %s a = %.1f：f′ の傾き %.2f・%.2f（見込み %g）、f″ の傾き %.2f・%.2f（見込み %g）、n = %d の誤差 %.1e・%.1e  %s"
              % (label, ph[0], s1[0], s1[1], want1, s2[0], s2[1], want2, GRIDS[-1], e1[-1], e2[-1], "読めない" if unreadable else ("当たり" if hit else "外れ")))
    return good


def main():
    import sympy as sp
    res = {}
    print("A1（右辺だけの形）")
    okA = True
    for K in range(0, 8):
        okA = _read_slopes("K = %d" % K, lambda n, ph, K=K: rhs_only(n, ph, K), min(K, 6), min(K - 1, 6)) and okA
    res["A1 右辺だけの形：跳びを K 次まで入れると、f′ は K 次、f″ は K − 1 次"] = okA

    print("B1（関係の数と p_w。有理数の厳密な階数）")
    R = sp.Rational
    params = ((R(1, 5), (1, 1, 1)), (R(2, 5), (1, R(1, 50), 15)), (R(4, 5), (1, 1000, R(1, 1000))))
    okB1 = True
    for m in (1, 2, 3, 4, 5):
        Ex = exact_existing(m)
        rE = Ex.rank() if Ex.shape[1] else 0
        for c in range(4):
            hit_all, shown = True, []
            for a, rho in params:
                dims = [6 * m - exact_datamap(m, p, c, a, rho).rank() for p in range(0, 7 if m >= 2 else 3)]
                inside = True
                if Ex.shape[1]:
                    inside = (exact_datamap(m, 6, c, a, rho) * Ex).is_zero_matrix
                hit = all(dims[p] == dim_formula(m, p, c) for p in range(0, min(len(dims), 3 * m)))
                txt = "・".join(str(d) for d in dims)
                if m >= 2:
                    new = [d - rE for d in dims]
                    pw = max(p for p in range(len(new)) if new[p] >= 4)
                    hit = hit and inside and rE == 4 * (m - 2) and pw == pw_formula(m, c)
                    txt += "→新しい関係 %s→p_w %d" % ("・".join(str(v) for v in new), pw)
                hit_all = hit_all and hit
                shown.append(txt)
            okB1 = okB1 and hit_all
            print("  m = %d、c = %d：式 dim ℛ_p %s%s ｜ 読んだ値（3 組）%s  %s"
                  % (m, c, "・".join(str(dim_formula(m, p, c)) for p in range(0, min(7 if m >= 2 else 3, 3 * m))), ("、p_w %d" % pw_formula(m, c)) if m >= 2 else "", " ｜ ".join(shown), "当たり" if hit_all else "外れ"))
    res["B1 関係の数と、4 本の新しい関係が取れる最大の次数は、数え上げの式のとおり"] = okB1

    print("B3（行列を変える形の次数）")
    okB3 = True
    for m, c, w1, w2, k2, add2 in ((2, 0, 3, 2, 2.7, 1.0), (2, 2, 4, 3, 2.7, 1.0), (2, 3, 4, 3, 1.0, 0.0), (3, 0, 4, 3, 2.7, 1.0), (3, 2, 5, 4, 2.7, 1.0), (4, 2, 6, 5, 2.7, 1.0), (5, 0, 6, 5, 2.7, 1.0)):
        for r12 in RATIOS:
            rho = (1.0,) + r12
            okB3 = _read_slopes("m=%d・c=%d ρ = (%g, %g)" % (m, c, r12[0], r12[1]), lambda n, ph, rho=rho, m=m, c=c, k2=k2, add2=add2: closure_errors(n, ph, rho, m, c, k2, add2), w1, w2) and okB3
    res["B3 行列を変える形の次数：f′ は p_w、f″ は p_w − 1"] = okB3

    print("B4（ライブラリの extrapolate の壁の行）")
    es = []
    for nn in GRIDS:
        hh = 1.0 / nn
        x = (np.arange(nn) + 0.5) * hh
        D1, D2 = lib(nn, hh, "extrapolate")
        es.append((float(np.abs(D1 @ UM.d(x) - UM.d(x, 1)).max() / np.abs(UM.d(x, 1)).max()), float(np.abs(D2 @ UM.d(x) - UM.d(x, 2)).max() / np.abs(UM.d(x, 2)).max())))
    s1, s2 = last_two([e[0] for e in es]), last_two([e[1] for e in es])
    okB4 = all(abs(v - 3.0) <= TOL_SLOPE for v in s1) and all(abs(v - 2.0) <= TOL_SLOPE for v in s2)
    print("  f′ の傾き %.2f・%.2f（見込み 3）、f″ の傾き %.2f・%.2f（見込み 2）、n = %d の誤差 %.1e・%.1e  %s" % (s1[0], s1[1], s2[0], s2[1], GRIDS[-1], es[-1][0], es[-1][1], "当たり" if okB4 else "外れ"))
    res["B4 ライブラリの extrapolate の壁の行（I：4 次、II：2 次）では、f′ は 3 次、f″ は 2 次"] = okB4
    return res


# ---------------------------------------------------------------- 測るだけ：消去した作用素の性質
def _weight_null(D, sign):
    """対角の重み H で `HD + sign·DᵀH = 0` になる物が在るか：H ↦ HD + sign·DᵀH の最小の特異値 ÷ 最大と、その H の成分の符号がそろうか、最小 ÷ 最大の成分。"""
    n = D.shape[0]
    L = np.zeros((n * n, n))
    for i in range(n):
        E = np.zeros((n, n))
        E[i, :] += D[i, :]
        E[:, i] += sign * D[i, :]
        L[:, i] = E.ravel()
    u, sv, vt = np.linalg.svd(L, full_matrices=False)
    hv = vt[-1]
    same = bool((hv > 0).all() or (hv < 0).all())
    return sv[-1] / sv[0], same, float(np.abs(hv).min() / np.abs(hv).max())


def main_operator():
    n = 64
    h = 1.0 / n
    D1p, D2p = lib(n, h)
    w = _weight_null(D1p, 1.0)
    w2 = _weight_null(D2p, -1.0)
    Mp, Rp = periodic_MR(n, h)
    svp = np.linalg.svd(Mp @ np.diag(np.tile([1.0, 1.0 / h], n)), compute_uv=False)
    print("対照（周期・界面なし、n = %d）：M の最小の特異値（未知数 (f′, hf″) の単位）%.2e ｜ |hD1| %.3f、|h²D2| %.3f ｜ D1 を歪対称にする対角の重み：最小の特異値 ÷ 最大 %.1e（符号がそろう：%s）｜ D2 を対称にする対角の重み %.1e（%s）"
          % (n, svp[-1], float(np.linalg.norm(h * D1p, 2)), float(np.linalg.norm(h * h * D2p, 2)), w[0], w[1], w2[0], w2[1]))
    for m, c in ((2, 0), (2, 2), (3, 0), (3, 2), (4, 2), (5, 0)):
        for a in PHASES + ((0.02, 0.5), (0.98, 0.5)):
            for r1 in (1.0, 0.02, 50.0, 1e-3, 1e3, 1e-6, 1e6):
                rho = (1.0, r1, 1.0)
                M, R, pw, un = with_closures(n, a, rho, m, c)
                sv = np.linalg.svd(M @ np.diag(np.tile([1.0, 1.0 / h], n)), compute_uv=False)   # 未知数 (f′, hf″) の単位
                T = np.linalg.solve(M, R)
                D1, D2 = T[0::2], T[1::2]
                ev1 = np.linalg.eigvals(D1)
                w1 = _weight_null(D1, 1.0)
                j1, j2, a1, a2, g1, g2 = geometry(n, a)
                beta = np.full(n, r1)                       # β⁻ = ρ_1、β⁺ = 1（ρ_1 = β⁻/β⁺）
                beta[j1 + 1:j2 + 1] = 1.0
                Lb = np.diag(beta) @ D2 / max(1.0, r1)      # (βu′)′ の離散の形（大きさをそろえる）
                ev2 = np.linalg.eigvals(Lb)
                wb = _weight_null(Lb, -1.0)
                print("m=%d・c=%d（p_w %d、一意：%s）a = %.2f ρ_1 = %g：M の最小の特異値 %.2e ｜ |hD1| %.2f（周期 %.2f）、|h²D2| %.2f（周期 %.2f）｜ D1：|D1 + D1ᵀ| ÷ |D1| %.2e、固有値の実部の最大 × h %.2e、歪対称にする対角の重み %.1e（符号がそろう：%s）"
                      "｜ βD2：固有値の実部の最大 × h² %.2e、虚部の最大 × h² %.2e、対称にする対角の重み %.1e（符号がそろう：%s）"
                      % (m, c, pw, un, a[0], r1, sv[-1], float(np.linalg.norm(h * D1, 2)), float(np.linalg.norm(h * D1p, 2)), float(np.linalg.norm(h * h * D2, 2)), float(np.linalg.norm(h * h * D2p, 2)),
                         float(np.linalg.norm(D1 + D1.T, 2) / np.linalg.norm(D1, 2)), float(ev1.real.max()) * h, w1[0], w1[1],
                         float(ev2.real.max()) * h * h, float(np.abs(ev2.imag).max()) * h * h, wb[0], wb[1]))


if __name__ == "__main__":
    entry6(tools, main, {"operator": main_operator}, PRED, TOOLS, __file__)
