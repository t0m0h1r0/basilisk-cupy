"""#482 順 57：「切り替えの時刻」の誤差（帯の集合を、ステップごとに一定で取る形）―― 遅れの恒等式と、消す道ごとの 1 回の確かめ、残りの項の 1 回の確かめ。
門つき（`_template.entry3`：見込みと線〔見積もり・感度の行・比べる時刻つき〕を、道具の行の結果より前に push）。**D の小さい模型（順 53・54 の T2 の配置の格子の模型）で、試作ではない。未監修。**

主張（本文は PR #514 の 10 節）
  輸送を「時間について細かい形」（固定の小さいステップ δ の積）にした上で、空間の形（内部 = K-A、帯 = 提供側）を切り替える集合だけを替える。
  集合が替わる時刻（事象。界面が格子の点を通る時刻 t*_j）に対して、ステップごとに一定の集合を使う形は、「事象の時刻を δ_j だけ遅らせた（進めた）理想の形」と同じ物。
  1 次の摂動：x_形(T) − x_理想(T) = Σ_j δ_j w_j + O(δ²)。w_j = 「事象 j の時刻をずらした時の、終わりの状態の感度」（刻みに依らない）。
    集合をステップの中の割合 θ の配置で取る形：事象のステップの中の位相を s_j とすると、δ_j = (1 − s_j)τ（s_j > θ）、−s_j τ（s_j ≤ θ）。位相が一様なら平均は τ(1/2 − θ)。
    恒等式（位相に依らない）：x_{θ=0} − x_{θ=1} = τ Σ_j w_j + O(τ²) = x_{一様な遅れ τ} − x_理想 + O(τ²)。
  記号（輸送の形。どれも、運ぶ値と質量の流束は δ ごと）：
    F     ：理想（集合を δ ごとに取る。順 53・54 の KAf）
    S(θ)  ：集合を、ステップの中の割合 θ の配置で取って、ステップの間は一定（θ = 0 が順 54 の KAfs）
    L(ℓ)  ：理想の集合を、時間 ℓ だけ一様に遅らせる
    A     ：重み = そのステップの中で「内部」である時間の割合（集合の時間平均。運ぶ値 = 帯の値 + 重み ×（内部の値 − 帯の値））
    R(θ)・RF：位置について連続な重み（集合を、幅 2 セルの箱でならした物）を、割合 θ の配置で取って一定／δ ごと
    M(m)  ：試作の形の輸送（KA1）を、1 ステップの中で m 回に分ける（集合は分けた回ごと）。順 57 の足し (iv)
    帯の形 "LW"：帯の面の運ぶ値を、2 次（提供側 + (1 − C)/2 × 差）にした物（消す道 3 の確かめだけに使う）
  始めの位置 a（セルの単位）：a = 0（T2 そのまま。事象がステップ・小さいステップの境に当たる）、a_ε = 1e-3（面の上の例。事象は境の直前。始めは 1e-5 としたが、直した判定〔体積率の差 1e-9〕で事象を見分けられる大きさに替えた）、
    a* = 10.5/37 + 0.3/148（面からずれた例。事象の位相の平均が 1/2、小さいステップの境に当たらない）。

2 段の実行
  1 段目 `--tools`（単独の命令）
    (T1) 符号の一致：a = 0 で、F・S(0) が、順 54 の KAf・KAfs と、丸めまで同じ（1e-13）。
    (T2) 保存：A・R・LW・M の輸送が、一様な場を変えない（1e-12）、運動量 Σ m q を保つ（1e-12）。
    (T3) 答えの分かっている行（= 消す道 2「事象の時刻でステップを分ける」の確かめ）：事象が全てステップの境の直前に在る配置（N = 32、a_ε、k = 3）では、S(0)・S(1/2)・A が F と同じ（1e-12）。
    (T4) 答えの分かっている行：L(0) = F（0）。事象の数：F の集合が替わる小さいステップの数が、進んだセルの数と同じ。
    (T6) 答えの分かっている行：密度比 1・F（δ = T/(148·128)）・P1c の逐次の差の比が [3.8, 4.2]。
    (S1 感度) 恒等式の読み：L の遅れを τ/2 に替える（わざと合わない遅れ）と、食い違い μ が 0.3 以上になる（N = 32）。
    (S2 感度) 大きさの読み：L の遅れを 2 倍にすると、‖x_L − x_F‖ が [1.6, 2.4] 倍になる（N = 32）。
    (S3 感度) 次数の読み：S(0) と F の差 e_k（N = 32、a*）が 0 でなく、e_1/e_2 が 3 以下（1 次の項が見える。順 54 の KAfs が 1 次である事は記録に在る）。重みを A に替えると、e_2 が 2 割以上変わる（読みが形を見分ける）。
    (S4 感度) 逐次の差の比の読み：密度比 1・P1c で、輸送を KA1 に替えると比が 3 以下（T6 の 4 から変わる）。
    (T5) 通し：読む行の全ての組を、最も小さい大きさで（値は出さない）。

  1 段目の実行の記録
    1 回目（コミット 3d23abf。読む行は流していない）：T3（S(0)・S(1/2)・A と F の差 1.4e-07）・T4（集合が替わった回数 97。進んだセル 8）が外れ。他は当たり。
      原因（切り分け済み）：順 53 の模型の判定 `|Δρ| ≤ 1e-12 |ρ|` は、密度比 1000 の軽い相（ρ = 1e-3）で許容 1e-15。純相のセルの密度の丸めは 2.8e-14（N = 32）・1.1e-13（N = 64）。
      **軽い相の大半が帯に数えられ（N = 32 で、内部の面は u 6・v 5 しか無い）、時刻ごとに入れ替わっていた。** 密度比 10 では、替わった回数は 8 で正しい。
      直し：この台本の `L57.masks`（体積率の差 ≤ 1e-9）。順 53〜55 の台本は、記録として変えない。影響の確かめ直しは `--part Z`。
    2 回目（コミット 5bc4fb7。`--tools` を単独の命令で、終了の値 0、75 秒）：
      (T1) 直す前の判定で、F・S(0) と、順 54 の KAf・KAfs の差の最大 0.0e+00。密度比 10 で、直した判定と直す前の判定の差 0.0e+00  当たり
      (T2) A・R・RF・LW・M の輸送：一様な場と運動量の食い違いの最大 4.1e-14  当たり
      (T3) 事象がステップの境の直前（N = 32・a_ε・k = 3）：S(0)・S(1/2)・A と F の差の最大 0.0e+00  当たり
      (T4) L(0) と F の差 0.0e+00、F の集合が替わった回数：N = 32 で 8（進んだセル 8）、N = 64 で 16（16）。直す前の判定では N = 32 で 97  当たり
      (T6) 密度比 1・F（δ = T/(148·128)）・P1c の比 4.00・4.00  当たり
      (S4 感度) 輸送を KA1 に替えた時の比 2.24・2.13  当たり
      (S1 感度) 遅れを τ/2 に替えた時の食い違い μ = 0.97  当たり
      (S2 感度) 遅れを 2 倍にした時の ‖x_L − x_F‖ の比 2.02  当たり
      (S3 感度) N = 32・a*：S(0) の e_1/e_2 = 2.77（e_2 = 3.1e-04）、形を A に替えた時の e_2 の変化 99 %  当たり
      (T5) 通し：有限 True  当たり

  2 段目（`--part A|A2|B|C|D`）の見込み：下の PRED。
  2 段目の実行の記録
    (A) a*：μ_2 = 0.023、μ_3 = 0.019（比 1.26）。‖x_L(τ_k) − x_F‖ = 3.54e-04・1.77e-04  外れ（μ の線の中。比 1.26 が線 1.4 の下）
    (A) a_ε：μ_2 = 0.325、μ_3 = 0.343（比 0.95）。‖x_L(τ_k) − x_F‖ = 3.40e-04・1.70e-04  外れ
    **P1 恒等式：外れ**（事実：a* では恒等式が 2 % で成り立ち、a_ε では 33 % 食い違う。刻みを半分にしても食い違いは減らない）。
    切り分けの見込み（P1e。この記録のコミットの後、実行の前に固定）：a_ε では、最後の事象が終わりの時刻の 0.009 τ 前に在る。一様な遅れ L(τ) は、その事象の遅れを終わりの時刻で打ち切る
      （S(0) − S(1) には τ の全部が入る）。遅れを「進み」L(−τ) に替えれば打ち切りが無い。
    (A2) a*：μ′_2 = 0.032、μ′_3 = 0.009 ｜ a_ε：μ′_2 = 0.009、μ′_3 = 0.004  **P1e 切り分け：当たり**
      → 恒等式は、打ち切りの無い形で 3 % 以内。P1 の a_ε の 33 % は、最後の事象 1 つの分（= 最後の事象が、全体の約 1/3 を持つ）。
    (B) a = 0：‖x_L(τ_0/4) − x_F‖（重い相の内部 ｜ 帯 ｜ 軽い相の内部）N = 32：1.883e-04 ｜ 1.188e-04 ｜ 1.116e-04、N = 64：1.042e-04 ｜ 1.439e-04 ｜ 1.414e-04、N = 128：3.522e-06 ｜ 8.503e-06 ｜ 8.204e-06
    (B) a*：N = 32：2.916e-04 ｜ 1.149e-04 ｜ 1.126e-04、N = 64：1.151e-04 ｜ 1.436e-04 ｜ 1.419e-04、N = 128：4.454e-06 ｜ 9.212e-06 ｜ 8.161e-06
    **P2 係数：当たり**（記録の KAfs の差に対する比 N = 32：0.81、N = 64：0.96）
    **P3 格子への依り方：外れ**（重い相の内部の比 a = 0：1.81・29.59、a*：2.53・25.84。帯〔記録だけ〕0.83・16.92、0.80・15.59）：N = 64 → 128 で、線 [1.3, 2.6] の 10 倍。
    (C) 1 回目の実行は、a* の組を出した後、a_ε の組の比の計算で 0 割り（k = 4 では事象が全てステップの境に乗り、差が厳密に 0）で止まった。比の関数だけ直して流し直す（線は変えない）。
    (C) 2 回目（N = 64・t = T/4・k = 1〜4。差は e_1〜e_4）
      a*：S(0) と F の差 3.46e-04・1.79e-04・8.61e-05・4.40e-05（比 1.93・2.08・1.96）
      a*：S(1/2) と F の差 3.72e-05・2.99e-05・7.60e-06・4.41e-05（比 1.25・3.93・0.17）〔記録だけ〕
      a*：A と F の差 5.07e-06・1.35e-06・3.37e-07・1.09e-07（比 3.75・4.02・3.09）、e_2(A) ÷ e_2(S(0)) = 0.008
      a*：R(0) と RF の差 3.29e-04・1.60e-04・7.45e-05・3.19e-05（比 2.06・2.15・2.33）〔対照〕。R(1/2) と RF の差 1.32e-05・1.21e-05・1.09e-05・1.04e-05（比 1.09・1.12・1.05）〔記録だけ。刻みで減らない。出所は見ていない〕
      a*：帯を 2 次にした時の ‖x_S(0) − x_F‖（重い相の内部、k = 2）2.951e-05、提供側 1.876e-04、比 0.157
      a_ε：S(0) と F の差 3.00e-04・1.28e-04・4.28e-05・0.00e+00（比 2.35・2.98・inf）  ← 系 3 の式（遅れの平均 = τ_k/2 − τ_0/32：比 2.33・3.00、k = 4 で 0）のとおり
      a_ε：S(1/2) と F の差 5.09e-05・4.38e-05・4.30e-05・0.00e+00（比 1.16・1.02・inf）〔記録だけ〕
      a_ε：A と F の差 4.30e-06・1.01e-06・2.02e-07・0.00e+00（比 4.27・4.98・inf）、e_2(A) ÷ e_2(S(0)) = 0.008
      a_ε：R(0) と RF の差 3.29e-04・1.61e-04・7.54e-05・3.24e-05（比 2.05・2.13・2.33）〔対照〕。R(1/2) と RF の差 1.26e-05・1.08e-05・1.10e-05・1.08e-05〔記録だけ〕
      a_ε：帯を 2 次にした時 1.251e-05、提供側 1.000e-04、比 0.125
      **Q1 時間平均の重み：当たり ｜ Q1c 対照：当たり ｜ Q3 帯の次数：当たり**
      (iv)（N = 64・t = T。差は k = 0 → 1・1 → 2・2 → 3）
      a = 0・重い相の内部：d(M(4)) 6.66e-05・3.04e-05・1.81e-05（比 2.19・1.68）、d(KA1) 1.97e-04・1.01e-04・4.85e-05（比 1.95・2.07）、d(M(4)) ÷ d(KA1) = 0.34・0.30・0.37
      a = 0・帯：d(M(4)) 9.36e-05・3.90e-05・2.56e-05（比 2.40・1.52）、d(KA1) 2.56e-04・1.22e-04・5.99e-05（比 2.10・2.04）、d(M(4)) ÷ d(KA1) = 0.37・0.32・0.43
      a*・重い相の内部：d(M(4)) 6.90e-05・2.86e-05・2.00e-05（比 2.42・1.43）、d(KA1) 2.10e-04・9.34e-05・5.17e-05（比 2.25・1.81）、d(M(4)) ÷ d(KA1) = 0.33・0.31・0.39
      a*・帯：d(M(4)) 1.03e-04・4.25e-05・2.61e-05（比 2.41・1.63）、d(KA1) 2.66e-04・1.29e-04・6.11e-05（比 2.07・2.10）、d(M(4)) ÷ d(KA1) = 0.39・0.33・0.43
      **Q4 輸送だけを 4 回に分ける：外れ**（差の比 0.30〜0.43 は線 [0.2, 0.45] の中。d_1/d_2 が 1.43〜1.68 で、線 [1.7, 2.8] の下：2 より遅い）
    (D)（δ = T/(148·128)、t = T/4。差は k = 0 → 1 から）
    (D) a = 0・N = 128：重い相の内部 差 4.57e-05・1.44e-05・4.56e-06・1.42e-06・4.32e-07・1.31e-07・3.88e-08（比 3.17・3.17・3.21・3.29・3.29・3.39） ｜ 帯 差 2.00e-04・4.25e-05・1.22e-05・4.13e-06・1.45e-06・4.73e-07・1.53e-07（比 4.72・3.48・2.96・2.84・3.07・3.09） ｜ 軽い相の内部 差 1.31e-04・1.48e-05・6.87e-06・3.59e-06・1.42e-06・4.70e-07・1.33e-07（比 8.83・2.16・1.91・2.53・3.02・3.54）
    (D) a = 0・N = 256：重い相の内部 差 3.74e-05・1.48e-05・4.96e-06（比 2.53・2.97） ｜ 帯 差 2.98e-04・8.15e-05・2.02e-05（比 3.66・4.03） ｜ 軽い相の内部 差 2.31e-04・4.41e-05・7.70e-06（比 5.25・5.72）
    (D) a*・N = 128：重い相の内部 差 4.45e-05・1.51e-05・4.49e-06・1.41e-06・4.29e-07・1.28e-07・3.88e-08（比 2.95・3.37・3.18・3.29・3.36・3.30） ｜ 帯 差 1.80e-04・9.63e-05・3.01e-05・1.02e-05・3.59e-06・1.20e-06・2.96e-07（比 1.87・3.20・2.97・2.83・2.99・4.06） ｜ 軽い相の内部 差 1.18e-04・5.96e-05・1.48e-05・4.73e-06・1.62e-06・4.96e-07・1.46e-07（比 1.98・4.03・3.13・2.91・3.27・3.40）
    (D) a*・N = 256：重い相の内部 差 3.70e-05・1.36e-05・5.68e-06（比 2.73・2.39） ｜ 帯 差 2.91e-04・7.73e-05・3.95e-05（比 3.76・1.96） ｜ 軽い相の内部 差 2.27e-04・4.30e-05・2.21e-05（比 5.27・1.94）
      **R1：当たり**（a = 0 の R_4・R_5 = 3.29・3.39、a* の R_4・R_5 = 3.36・3.30）
      **R2：外れ**（N = 256・a = 0 の R_0・R_1 = 2.53・2.97 は線の中。d_k(128) ÷ d_k(256) = 1.22・0.98・0.92 の 1 つ目が線 1.15 の上。a*：1.20・1.11・0.79〔記録だけ〕）
    見込み 10 本：当たり 6（P1e・P2・Q1・Q1c・Q3・R1）、外れ 4（P1・P3・Q4・R2）。2 本続けての外れは無い。
    探索（P3 の外れの後。見込みなし。a*・k = 0・同じ遅れ。全ての面の 2 乗平均）：
      t = T/4：N = 48・64・80・96・128 で 5.85e-04・3.55e-04・2.14e-04・1.28e-04・6.68e-05（N = 64 → 128 で 5.3 分の 1：h の 2.4 乗）
      t = T  ：同 2.26e-04・1.34e-04・6.93e-05・3.07e-05・7.07e-06（N = 64 → 128 で 19 分の 1、N = 48 → 96 で 7.4 分の 1）
      → 敷居ではなく、格子とともに急に（h の 2.4 乗以上で）小さくなる。遅い時刻ほど急。出所は切り分けていない。
    (Z) 確かめ直し（見込みなし。密度比 1000。直す前の判定 → 直した判定。差は k = 0 → 1・1 → 2・2 → 3）
      順 53・54（t = T、a = 0、重い相の内部）：N = 32：KA1 5.34e-04・2.38e-04・1.22e-04 → 同じ、KAf 1.87e-05・5.42e-06・1.53e-06 → 同じ、KAfs 2.33e-04・7.60e-05・4.89e-05 → 2.33e-04・7.59e-05・4.89e-05、
        MID 2.19e-04・7.39e-05・4.79e-05 → 同じ、MIDm 1.28e-04・3.01e-05・1.48e-04 → 同じ。N = 64：KA1 1.97e-04・1.01e-04・4.85e-05 → 同じ、KAf 2.86e-05・9.47e-06・3.01e-06 → 同じ、
        KAfs 1.09e-04・5.68e-05・2.62e-05 → 同じ（比 1.92・2.17 → 1.93・2.16）、MID 9.73e-05・5.29e-05・2.53e-05 → 同じ、MIDm 4.62e-05・1.85e-05・4.04e-06 → 4.62e-05・1.85e-05・4.03e-06。
        帯・軽い相の内部も、表示の 3 桁目が 1 動く範囲（帯の MIDm・N = 32：4.43e-05・8.56e-06 → 4.42e-05・8.58e-06 が最大）。終わりの時刻の領域の面の数は同じ（N = 32：13・38・13、N = 64：45・38・45）。
      順 55（N = 64、全体〔質量〕の比 R_0〜R_4）：n = 0・a = 0.3：1.88・1.93・2.04・2.21・2.41 → 同じ、a = 0：3.13・3.21・3.30・3.41・3.54 → 同じ、a = 0.7：3.13・3.16・3.26・3.40・3.56 → 同じ、
        n = 2・a = 0.3：3.00・3.49・3.59・3.44・3.59 → 同じ、n = 2・a = 0：3.34・3.19・3.46・3.44・3.61 → 同じ（差の値も表示の桁まで同じ）。
      → **判定の誤りは在ったが、順 53〜55 の報告した値は、表示の 3 桁目までしか動かない**（軽い相は動粘性が 10 で、内部の値と帯の値の違いがすぐに消えるため、と読む。確かめていない）。
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
_spec = importlib.util.spec_from_file_location("m54", os.path.join(_here, "482_54_transport_time_form.py"))
M54 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M54)
M = M54.M
UX, UY, W, T_PER, M0 = M.UX, M.UY, M.W, M.T_PER, M.M0
from _template import entry3, time_phase_table  # noqa: E402

A_EPS = 1e-3
A_STAR = 10.5 / 37.0 + 0.3 / 148.0
REC_KAFS = {32: 2.33e-4, 64: 1.09e-4}        # 記録：`482_54_transport_time_form.py` の頭の注「実行の記録」の (E) の行、KAfs・重い相の内部・差の 1 つ目（k = 0 → 1、t = T）

PRED = {
    "P1 恒等式": {
        "線": "N = 64・密度比 1000・t = T/4・a* と a_ε：μ_k = ‖(x_S(0) − x_S(1)) − (x_L(τ_k) − x_F)‖ ÷ ‖x_L(τ_k) − x_F‖（全ての面の 2 乗平均）が、μ_2 ≤ 0.25、μ_3 ≤ 0.15、μ_2/μ_3 ≥ 1.4",
        "見積もり": "余り（2 次の項）は、事象ごとに τ²/2 ×（輸送の作用素 × 切り替えの差）の程度で、相対の大きさ ≈ C_x + C_y = (U_x + U_y) τ N = 1.37 × 64/(1.74·148·2^k)：k = 2 で 0.085、k = 3 で 0.04。線はその 3〜4 倍。刻みを半分で半分",
        "感度": "S1 感度",
        "時刻": "t = T/4。a_ε：終わりに界面が面の上（T2 の読みと同じ型）、a*：面から 0.286 セルずれる。表は実行の時に time_phase_table で出す。両方を同じ線で読む",
    },
    "P1e 切り分け（遅れを進みに替える）": {
        "線": "同じ配置（N = 64・t = T/4・k = 2・3）：μ′_k = ‖(x_S(0) − x_S(1)) + (x_L(−τ_k) − x_F)‖ ÷ ‖x_L(−τ_k) − x_F‖ が、a_ε・a* とも、k = 2・3 で 0.1 以下",
        "見積もり": "1 次では x_L(−τ) − x_F = −τ Σ w_j。打ち切りが無ければ、食い違いは 2 次の項だけ：a* の記録（L(+τ) で 0.023・0.019）と同じ大きさ（0.02〜0.05）",
        "感度": "S1 感度",
        "時刻": "P1 と同じ（a_ε：面の上、a*：面からずれた例）。P1 の外れは、a_ε（面の上）の側で出た",
    },
    "P2 係数（順 54 の記録と）": {
        "線": "N = 32・64、密度比 1000、t = T、a = 0（記録と同じ配置）、k = 0：‖x_L(τ_0/4) − x_F‖（重い相の内部）÷ 記録の KAfs の逐次の差（2.33e-4・1.09e-4）が [0.6, 1.5]",
        "見積もり": "恒等式と、遅れの平均 τ/2 − 一定 から、KAfs の逐次の差（k = 0 → 1）= (τ_0/4)‖Σ w_j‖ = ‖x_L(τ_0/4) − x_F‖。KAfs の差には理想の形そのものの差（記録の KAf：1.87e-5・2.86e-5 = 8 %・26 %）が混じるので、比は 0.74〜1.26 の幅",
        "感度": "S2 感度",
        "時刻": "t = T・a = 0：記録（順 54）と同じで、終わりに界面が面の上、事象がステップの境に当たる（特別な時刻）。面からずれた例（a*）の値は、P3 の行で並べて出す（記録が無いので、この線では読まない）",
    },
    "P3 格子への依り方": {
        "線": "密度比 1000、t = T、同じ遅れ ℓ = T/(148·4)：‖x_L(ℓ) − x_F‖（重い相の内部）の比 N = 32 ÷ 64、64 ÷ 128 が、a = 0 と a* のどちらでも [1.3, 2.6]。読み：1.7 以上 → 帯の次数 q_b = 1 の側（τ·h^{q_b}）、1.3〜1.7 → 移る途中",
        "見積もり": "Σ w_j = 「帯を界面に対してずらした時の、空間だけ離散した解の感度」。帯の中の勾配のつぶれ × セルのペクレ数の因子 Pe/(1 + Pe)（Pe = U h/(2ν)、重い相 ν = 0.01）：N = 32・64・128 で 0.61・0.44・0.28 → 比 1.39・1.56。粘性が勝つ極限では 2.0。記録の KAfs（N = 32 → 64）は 2.14",
        "感度": "S2 感度",
        "時刻": "t = T。a = 0：面の上（T2 の読みと同じ）。a*：面からずれた例。両方を同じ線で読む",
    },
    "Q1 時間平均の重み（消す道 1）": {
        "線": "N = 64・密度比 1000・t = T/4：e_k = ‖x_A − x_F‖（全ての面）の比 e_1/e_2・e_2/e_3 が、a* で [3.0, 5.0]、a_ε で [3.0, 5.8]。かつ e_2(A) ÷ e_2(S(0)) が [0.003, 0.3]",
        "見積もり": "事象ごとの誤差は τ² s(1 − s)/2 ×（交換子）。比 = 4 × ⟨s(1 − s)⟩ の比：a* で 3.91・3.67、a_ε で 4.2・5.0。大きさは S(0) の τ‖輸送の作用素‖/6 × 2 ≈ 0.03〜0.06 倍",
        "感度": "S3 感度",
        "時刻": "t = T/4。a_ε：面の上、a*：面からずれた例。位相が違うので線の上端だけ分けた（見積もりの値のとおり）",
    },
    "Q1c 対照（位置について連続な重みを、ステップの始めで取る）": {
        "線": "【対照：1 次が残る、と見込む形】同じ配置：e_k = ‖x_R(0) − x_RF‖ の比 e_1/e_2・e_2/e_3 が、a*・a_ε とも [1.7, 2.4]",
        "見積もり": "重みが時間について連続でも、始めの配置で取れば平均の遅れは τ/2：誤差 = (τ/2) ∫ Ψ (dL/dt) u dt + O(τ²)。位相の揺らぎが無いので、比は 2.0 ± τ² の項（k = 1 で C ≈ 0.2 → 0.2 程度）",
        "感度": "S3 感度",
        "時刻": "t = T/4。a_ε：面の上、a*：面からずれた例。同じ線",
    },
    "Q3 帯の次数を上げる（消す道 3）": {
        "線": "N = 64・密度比 1000・t = T/4・k = 2：帯の運ぶ値を 2 次にした時の ‖x_S(0) − x_F‖（重い相の内部）が、提供側の時の 0.4 倍以下（a*・a_ε とも）",
        "見積もり": "切り替わる面の運ぶ値の差：提供側 (h/2)u′ → 2 次 h²u″/6。比 = h|u″|/(3|u′|)。厳密解（`cases/r0_shear.py` の `Shear.w_at`）の重い相の帯の端で |u″/u′| ≈ 10〜40 → N = 64 で 0.05〜0.2",
        "感度": "S3 感度",
        "時刻": "t = T/4。a_ε：面の上、a*：面からずれた例。同じ線",
    },
    "Q4 輸送だけを m = 4 回に分ける（足し (iv)）": {
        "線": "N = 64・密度比 1000・t = T・P1c：逐次の差 d_k(M(4)) ÷ d_k(KA1) が k = 1・2、重い相の内部と帯で [0.2, 0.45]。かつ d_1/d_2(M(4)) が [1.7, 2.8]（1 次のまま）。a = 0 と a* の両方",
        "見積もり": "輸送の側の Δt の 1 次（運ぶ値の時刻 + 集合の時刻）は、どちらも輸送の刻み τ/m に比例：1/m = 0.25。残り（理想の形の差。記録：KAf ÷ KA1 = 0.08・0.05）が足されて 0.25〜0.36。比は 2 に近い",
        "感度": "S4 感度",
        "時刻": "t = T。a = 0：面の上（試作の読みと同じ）、a*：面からずれた例。同じ線",
    },
    "R1 残りの項・刻みを 1 段足す": {
        "線": "N = 128・密度比 1000・P1c・F（δ = T/(148·128)）・t = T/4・重い相の内部：k = 0〜7 の逐次の差の比 R_0〜R_5 で、a = 0：R_5 ≥ R_4 − 0.06 かつ R_5 ∈ [3.2, 4.3]。a*：R_5 ≥ R_4 − 0.3 かつ R_5 ≥ 2.8",
        "見積もり": "当てはめの候補ごとの R_5（a = 0。記録 R_0〜R_4 = 3.17・3.17・3.21・3.29・3.31）：(F1) Aτ² + Bτh^q（R_0 に合わせる）→ 2.07。(F2) Aτ² + 分数の次数の項 → R_4 以下。(F3) 漸近の手前（刻みとともに 4 へ）→ R_4 + 0〜0.3。D の見込みは F3",
        "感度": "S4 感度",
        "時刻": "t = T/4。a = 0：面の上（記録の続き）、a*：面からずれた例。線は別（a* は記録が無いので緩い）",
    },
    "R2 残りの項・格子を 1 段足す": {
        "線": "N = 256・同じ形・a = 0・k = 0〜3：R_0・R_1 ∈ [2.3, 3.3]。かつ d_k(N = 128) ÷ d_k(N = 256) ≤ 1.15（k = 0・1・2）。a* は記録だけ",
        "見積もり": "記録の向き：R_0 は N = 64 → 128 で 3.53 → 3.17、d_k(64) ÷ d_k(128) は 1.06・0.95・0.86。延ばすと R_0 ≈ 2.9〜3.1、差の比 ≤ 1。(F1) の当てはめなら R_0 = 3.48、差の比は 1 以上",
        "感度": "S4 感度",
        "時刻": "t = T/4。a = 0：面の上。a*（面からずれた例）は、線なしで値を並べる",
    },
}


class L57(M54.L54):
    def __init__(self, N, ratio, a=0.0, kf=6, band="D", fix=True, m0=M0):
        super().__init__(N, ratio)
        self.a, self.kf, self.band, self.fix, self.m0 = float(a), int(kf), band, fix, int(m0)
        self.delta = T_PER / (self.m0 * 2**kf)                          # m0：1 周期のステップの数の基（T2 は 148。順 58 で替える）

    def initial(self, ratio):
        from cases.r0_shear import Shear
        ex = Shear(n=(1, 2), U=(UX, UY), rho=(1.0, 1.0 / ratio), mu=(self.mu, self.mu))
        d0 = self.a * self.h
        zu, zv = (self.m + 1.0) * self.h - d0, (self.m + 0.5) * self.h - d0
        s5 = math.sqrt(5.0)
        x = np.concatenate([-2.0 / s5 * np.asarray(ex.w_at(zu, 0.0)), 1.0 / s5 * np.asarray(ex.w_at(zv, 0.0))])
        x, _ = self.stage(x, d0, 1e-9)
        return x

    def masks(self, d):
        """帯の集合の判定。順 53 の形（`|Δρ| ≤ 1e-12 |ρ|`）は、密度比 1000 で丸めに負ける（道具の行 T4 の記録）。直した形：体積率の差が 1e-9 以下。"""
        if not self.fix or self.r1 == self.r2:
            return super().masks(d)
        rc = self.cell_rho(d)
        fr = (rc - self.r2) / (self.r1 - self.r2)
        un = np.ones(self.N, bool)
        for k in range(-3, 4):
            un &= np.abs(np.roll(fr, -k) - fr) <= 1e-9
        return un & np.roll(un, 1), un & np.roll(un, 2), rc

    def inter(self, d):
        """内部（K-A）の重み。行：(u, x の面)・(u, y の面)・(v, x の面)・(v, y の面)。"""
        Iu, Iv, _ = self.masks(d)
        return np.array([(Iq & np.roll(Iq, s) & np.roll(Iq, 2 * s)) for Iq in (Iu, Iv) for s in (1, 2)], float)

    def ramp(self, d, ell=2.0, nq=32):
        key = (self.N, self.r2, self.fix, round(d / self.h, 7))                    # 実行の中だけの控え（ファイルには残さない）
        if key not in _RC:
            if len(_RC) > 400000:
                _RC.clear()
            off = ((np.arange(nq) + 0.5) / nq - 0.5) * ell * self.h
            _RC[key] = np.mean([self.inter(d + s) for s in off], axis=0)
        return _RC[key]

    def _sweep57(self, u, v, d, tau, axis, w):
        C, dz, sig, Pu, Pv = self._fluxes(d, tau, axis)
        mu0, mv0 = self.face_rho(self.cell_rho(d))
        out = []
        for q, Pq, m0, wq in ((u, Pu, mu0, w[0 if sig == 1 else 1]), (v, Pv, mv0, w[2 if sig == 1 else 3])):
            qG, qU = np.roll(q, sig), np.roll(q, 2 * sig)
            a, b = q - qG, qG - qU
            dA = (1.0 - C) / 6.0 * ((2.0 - C) * a + (1.0 + C) * b)
            if self.band == "D":
                c_in = qG + wq * dA
            else:
                dB = 0.5 * (1.0 - C) * a
                c_in = qG + dB + wq * (dA - dB)
            Po, c_out = np.roll(Pq, -sig), np.roll(c_in, -sig)
            out.append((m0 * q - Po * c_out + Pq * c_in) / (m0 - Po + Pq))
        return out[0], out[1], d + dz

    def transport(self, u, v, d, tau, mode):
        if not isinstance(mode, tuple):
            return super().transport(u, v, d, tau, mode)
        kind = mode[0]
        if kind == "M":
            for _ in range(int(mode[1])):
                u, v, d = super().transport(u, v, d, tau / mode[1], "KA1")
            return u, v, d
        nsub = int(round(tau / self.delta))
        assert nsub >= 1 and abs(nsub * self.delta - tau) <= 1e-12 * tau, (tau, self.delta)
        dt = tau / nsub
        wfix = None
        if kind == "S":
            wfix = self.inter(d + mode[1] * W * tau)
        elif kind == "R":
            wfix = self.ramp(d + mode[1] * W * tau)
        elif kind == "A":
            dd, cnt, acc = d, self.count, 0.0
            for _ in range(nsub):
                acc = acc + self.inter(dd)
                for ax in ((0, 1) if cnt % 2 == 0 else (1, 0)):
                    dd = dd + (UX * dt if ax == 0 else 2.0 * UY * dt)
                cnt += 1
            wfix = acc / nsub
        for _ in range(nsub):
            if kind == "F":
                w = self.inter(d)
            elif kind == "L":
                w = self.inter(d - W * mode[1])
            elif kind == "RF":
                w = self.ramp(d)
            else:
                w = wfix
            order = (0, 1) if self.count % 2 == 0 else (1, 0)
            self.count += 1
            for axis in order:
                u, v, d = self._sweep57(u, v, d, dt, axis, w)
        return u, v, d

    def run(self, form, k, tmode, x0, frac=1.0):
        self.count = 0
        ns = int(round(self.m0 * 2**k * frac))
        tau = T_PER * frac / ns
        x, d = x0.copy(), self.a * self.h
        for _ in range(ns):
            x, d = self.step(form, x, d, tau, tmode)
        return x, d


_RUNS = {}
_RC = {}


def run(N, ratio, a, k, mode, frac, kf=6, band="D", fix=True):
    key = (N, ratio, a, k, mode, frac, kf, band, fix)
    if key not in _RUNS:
        L = L57(N, ratio, a, kf, band, fix)
        x, d = L.run("P1c", k, mode, L.initial(ratio), frac)
        reg = L.regions(d)
        reg["全ての面"] = np.ones(2 * N, bool)
        _RUNS[key] = (x, reg)
    return _RUNS[key]


def rms(v, mk):
    return float(np.sqrt(np.mean(v[mk] ** 2)))


def tau_of(k, frac=1.0):
    return T_PER * frac / int(round(M0 * 2**k * frac))


def ediff(N, ratio, a, k, mode, ref, frac, region="全ての面", **kw):
    x, reg = run(N, ratio, a, k, mode, frac, **kw)
    y, _ = run(N, ratio, a, k, ref, frac, **kw)
    return rms(x - y, reg[region])


def succ(N, ratio, a, ks, mode, frac, region, **kw):
    xs = [run(N, ratio, a, k, mode, frac, **kw) for k in ks]
    return [rms(xs[i][0] - xs[i + 1][0], xs[0][1][region]) for i in range(len(ks) - 1)]


def ratios(d):
    return [d[i] / d[i + 1] if d[i + 1] > 0 else float("inf") for i in range(len(d) - 1)]   # 差が厳密に 0（事象が全てステップの境に乗る時）は inf


def mismatch(N, ratio, a, k, frac, lag_factor=1.0):
    tau = tau_of(k, frac)
    xF, reg = run(N, ratio, a, k, ("F",), frac)
    x0, _ = run(N, ratio, a, k, ("S", 0.0), frac)
    x1, _ = run(N, ratio, a, k, ("S", 1.0), frac)
    xL, _ = run(N, ratio, a, k, ("L", lag_factor * tau), frac)
    al = reg["全ての面"]
    return rms((x0 - x1) - (xL - xF), al) / rms(xL - xF, al)


def _fmt(d):
    return "・".join("%.2e" % x for x in d)


def _fr(d):
    return "・".join("%.2f" % x for x in d)


def phase_rows(N, a, ks, frac):
    return tuple(("N = %d・a = %.5f・k = %d" % (N, a, k), a, N / (M0 * 2.0**k), int(round(M0 * 2**k * frac))) for k in ks)


def tools():
    ok = {}
    # (T1) 順 54 の符号と同じ
    L4 = M54.L54(32, 1000.0)
    x0 = L4.initial(1000.0)
    worst = 0.0
    for mine, theirs in ((("F",), "KAf"), (("S", 0.0), "KAfs")):
        xa, _ = L4.run("P1c", 1, theirs, x0, 0.125)
        xb, _ = run(32, 1000.0, 0.0, 1, mine, 0.125, fix=False)
        worst = max(worst, float(np.abs(xa - xb).max()))
    w10 = max(float(np.abs(run(32, 10.0, 0.0, 1, mine, 0.125)[0] - run(32, 10.0, 0.0, 1, mine, 0.125, fix=False)[0]).max()) for mine in (("F",), ("S", 0.0)))
    ok["T1"] = worst <= 1e-13 and w10 == 0.0
    print("(T1) 直す前の判定で、F・S(0) と、順 54 の KAf・KAfs の差の最大 %.1e。密度比 10 で、直した判定と直す前の判定の差 %.1e  %s" % (worst, w10, "当たり" if ok["T1"] else "外れ"))
    # (T2) 保存
    worst = 0.0
    rng = np.random.default_rng(3)
    for band, mode in (("D", ("A",)), ("D", ("R", 0.0)), ("D", ("RF",)), ("LW", ("S", 0.0)), ("LW", ("F",)), ("D", ("M", 4))):
        L = L57(32, 1000.0, A_STAR, 6, band)
        d, tau = A_STAR * L.h, tau_of(2)
        for _ in range(12):
            q = rng.uniform(0, 1, (2, 32))
            mu0, mv0 = L.face_rho(L.cell_rho(d))
            u1, v1, d1 = L.transport(q[0], q[1], d, tau, mode)
            mu1, mv1 = L.face_rho(L.cell_rho(d1))
            worst = max(worst, abs(float((mu1 * u1).sum() - (mu0 * q[0]).sum())), abs(float((mv1 * v1).sum() - (mv0 * q[1]).sum())))
            one = np.ones(32)
            u2, v2, _ = L.transport(one, one, d, tau, mode)
            worst = max(worst, float(np.abs(u2 - 1).max()), float(np.abs(v2 - 1).max()))
            d = d1
    ok["T2"] = worst <= 1e-12
    print("(T2) A・R・RF・LW・M の輸送：一様な場と運動量の食い違いの最大 %.1e  %s" % (worst, "当たり" if ok["T2"] else "外れ"))
    # (T3) 事象が全てステップの境の直前（= 事象の時刻でステップを分けた形）
    worst = max(ediff(32, 1000.0, A_EPS, 3, m, ("F",), 0.25) for m in (("S", 0.0), ("S", 0.5), ("A",)))
    ok["T3"] = worst <= 1e-12
    print("(T3) 事象がステップの境の直前（N = 32・a_ε・k = 3）：S(0)・S(1/2)・A と F の差の最大 %.1e  %s" % (worst, "当たり" if ok["T3"] else "外れ"))
    # (T4) L(0) = F、事象の数
    e0 = ediff(32, 1000.0, A_STAR, 2, ("L", 0.0), ("F",), 0.25)
    cnt = {}
    for N, fx in ((32, True), (64, True), (32, False)):
        L = L57(N, 1000.0, A_STAR, fix=fx)
        d, nchg, prev = A_STAR * L.h, 0, None
        for _ in range(M0 * 64 // 4):
            w = L.inter(d)
            nchg += int(prev is not None and not np.array_equal(w, prev))
            prev, d = w, d + W * L.delta
        cnt[(N, fx)] = nchg
    ok["T4"] = e0 == 0.0 and cnt[(32, True)] == 8 and cnt[(64, True)] == 16
    print("(T4) L(0) と F の差 %.1e、F の集合が替わった回数：N = 32 で %d（進んだセル 8）、N = 64 で %d（16）。直す前の判定では N = 32 で %d  %s" % (
        e0, cnt[(32, True)], cnt[(64, True)], cnt[(32, False)], "当たり" if ok["T4"] else "外れ"))
    # (T6)・(S4 感度) 逐次の差の比（密度比 1）
    r6 = ratios(succ(32, 1.0, 0.0, (0, 1, 2, 3), ("F",), 0.25, "全て", kf=7))
    r4 = ratios(succ(32, 1.0, 0.0, (0, 1, 2, 3), "KA1", 0.25, "全て", kf=7))
    ok["T6"] = all(3.8 <= x <= 4.2 for x in r6)
    ok["S4 感度"] = all(x <= 3.0 for x in r4)
    print("(T6) 密度比 1・F（δ = T/(148·128)）・P1c の比 %s  %s" % (_fr(r6), "当たり" if ok["T6"] else "外れ"))
    print("(S4 感度) 輸送を KA1 に替えた時の比 %s  %s" % (_fr(r4), "当たり" if ok["S4 感度"] else "外れ"))
    # (S1 感度)
    m_half = mismatch(32, 1000.0, A_STAR, 2, 0.25, 0.5)
    ok["S1 感度"] = m_half >= 0.3
    print("(S1 感度) 遅れを τ/2 に替えた時の食い違い μ = %.2f  %s" % (m_half, "当たり" if ok["S1 感度"] else "外れ"))
    # (S2 感度)
    t3 = tau_of(3, 0.25)
    r2 = ediff(32, 1000.0, A_STAR, 2, ("L", 2 * t3), ("F",), 0.25) / ediff(32, 1000.0, A_STAR, 2, ("L", t3), ("F",), 0.25)
    ok["S2 感度"] = 1.6 <= r2 <= 2.4
    print("(S2 感度) 遅れを 2 倍にした時の ‖x_L − x_F‖ の比 %.2f  %s" % (r2, "当たり" if ok["S2 感度"] else "外れ"))
    # (S3 感度)
    eS = [ediff(32, 1000.0, A_STAR, k, ("S", 0.0), ("F",), 0.25) for k in (1, 2)]
    eA = [ediff(32, 1000.0, A_STAR, k, ("A",), ("F",), 0.25) for k in (1, 2)]
    ok["S3 感度"] = eS[1] > 1e-8 and eS[0] / eS[1] <= 3.0 and abs(eA[1] / eS[1] - 1.0) >= 0.2
    print("(S3 感度) N = 32・a*：S(0) の e_1/e_2 = %.2f（e_2 = %.1e）、形を A に替えた時の e_2 の変化 %.0f %%  %s" % (eS[0] / eS[1], eS[1], 100 * abs(eA[1] / eS[1] - 1.0), "当たり" if ok["S3 感度"] else "外れ"))
    # (T5) 通し
    fin = True
    for a in (0.0, A_EPS, A_STAR):
        for mode in (("F",), ("S", 0.0), ("S", 1.0), ("S", 0.5), ("L", tau_of(1, 0.125)), ("A",), ("R", 0.0), ("R", 0.5), ("RF",), ("M", 4), "KA1"):
            fin &= bool(np.isfinite(run(32, 1000.0, a, 1, mode, 0.125)[0]).all())
        fin &= bool(np.isfinite(run(32, 1000.0, a, 1, ("S", 0.0), 0.125, band="LW")[0]).all()) and bool(np.isfinite(run(32, 1000.0, a, 1, ("F",), 0.125, kf=7)[0]).all())
    ok["T5"] = fin
    print("(T5) 通し（値は出さない）：有限 %s  %s" % (fin, "当たり" if fin else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


def part_a():
    res = True
    for a, nm in ((A_STAR, "a*"), (A_EPS, "a_ε")):
        time_phase_table(phase_rows(64, a, (2, 3), 0.25))
        mu = [mismatch(64, 1000.0, a, k, 0.25) for k in (2, 3)]
        sz = [ediff(64, 1000.0, a, k, ("L", tau_of(k, 0.25)), ("F",), 0.25) for k in (2, 3)]
        hit = mu[0] <= 0.25 and mu[1] <= 0.15 and mu[0] / mu[1] >= 1.4
        res &= hit
        print("(A) %s：μ_2 = %.3f、μ_3 = %.3f（比 %.2f）。‖x_L(τ_k) − x_F‖ = %s  %s" % (nm, mu[0], mu[1], mu[0] / mu[1], _fmt(sz), "当たり" if hit else "外れ"))
    print("    P1 恒等式：%s" % ("当たり" if res else "外れ"))


def part_a2():
    res = True
    for a, nm in ((A_STAR, "a*"), (A_EPS, "a_ε")):
        mu = []
        for k in (2, 3):
            tau = tau_of(k, 0.25)
            xF, reg = run(64, 1000.0, a, k, ("F",), 0.25)
            x0, x1, xL = (run(64, 1000.0, a, k, m, 0.25)[0] for m in (("S", 0.0), ("S", 1.0), ("L", -tau)))
            al = reg["全ての面"]
            mu.append(rms((x0 - x1) + (xL - xF), al) / rms(xL - xF, al))
        res &= all(x <= 0.1 for x in mu)
        print("(A2) %s：μ′_2 = %.3f、μ′_3 = %.3f" % (nm, mu[0], mu[1]))
    print("    P1e 切り分け：%s" % ("当たり" if res else "外れ"))


def part_b():
    lag = T_PER / (M0 * 4)
    val = {}
    for a, nm in ((0.0, "a = 0"), (A_STAR, "a*")):
        time_phase_table(phase_rows(64, a, (0,), 1.0))
        for N in (32, 64, 128):
            val[(nm, N)] = {reg: ediff(N, 1000.0, a, 0, ("L", lag), ("F",), 1.0, reg) for reg in ("重い相の内部", "帯", "軽い相の内部")}
            print("(B) %s・N = %d：‖x_L(τ_0/4) − x_F‖ 重い相の内部 %.3e ｜ 帯 %.3e ｜ 軽い相の内部 %.3e" % (nm, N, val[(nm, N)]["重い相の内部"], val[(nm, N)]["帯"], val[(nm, N)]["軽い相の内部"]))
    p2 = [val[("a = 0", N)]["重い相の内部"] / REC_KAFS[N] for N in (32, 64)]
    print("    P2 係数：記録の KAfs の差に対する比 N = 32：%.2f、N = 64：%.2f  %s" % (p2[0], p2[1], "当たり" if all(0.6 <= x <= 1.5 for x in p2) else "外れ"))
    p3 = []
    for nm in ("a = 0", "a*"):
        r = [val[(nm, 32)]["重い相の内部"] / val[(nm, 64)]["重い相の内部"], val[(nm, 64)]["重い相の内部"] / val[(nm, 128)]["重い相の内部"]]
        rb = [val[(nm, 32)]["帯"] / val[(nm, 64)]["帯"], val[(nm, 64)]["帯"] / val[(nm, 128)]["帯"]]
        p3 += r
        print("    %s：格子の向きの比（重い相の内部）%s、（帯。記録だけ）%s" % (nm, _fr(r), _fr(rb)))
    print("    P3 格子への依り方：%s" % ("当たり" if all(1.3 <= x <= 2.6 for x in p3) else "外れ"))


def part_c():
    ks = (1, 2, 3, 4)
    q1 = q1c = q3 = True
    for a, nm, top in ((A_STAR, "a*", 5.0), (A_EPS, "a_ε", 5.8)):
        time_phase_table(phase_rows(64, a, ks, 0.25))
        eS = [ediff(64, 1000.0, a, k, ("S", 0.0), ("F",), 0.25) for k in ks]
        eH = [ediff(64, 1000.0, a, k, ("S", 0.5), ("F",), 0.25) for k in ks]
        eA = [ediff(64, 1000.0, a, k, ("A",), ("F",), 0.25) for k in ks]
        eR = [ediff(64, 1000.0, a, k, ("R", 0.0), ("RF",), 0.25) for k in ks]
        eRh = [ediff(64, 1000.0, a, k, ("R", 0.5), ("RF",), 0.25) for k in ks]
        print("(C) %s：S(0) と F の差 %s（比 %s）" % (nm, _fmt(eS), _fr(ratios(eS))))
        print("    %s：S(1/2) と F の差 %s（比 %s）〔記録だけ〕" % (nm, _fmt(eH), _fr(ratios(eH))))
        print("    %s：A と F の差 %s（比 %s）、e_2(A) ÷ e_2(S(0)) = %.3f" % (nm, _fmt(eA), _fr(ratios(eA)), eA[1] / eS[1]))
        print("    %s：R(0) と RF の差 %s（比 %s）〔対照〕。R(1/2) と RF の差 %s（比 %s）〔記録だけ〕" % (nm, _fmt(eR), _fr(ratios(eR)), _fmt(eRh), _fr(ratios(eRh))))
        q1 &= all(3.0 <= x <= top for x in ratios(eA)[:2]) and 0.003 <= eA[1] / eS[1] <= 0.3
        q1c &= all(1.7 <= x <= 2.4 for x in ratios(eR)[:2])
        eD = ediff(64, 1000.0, a, 2, ("S", 0.0), ("F",), 0.25, "重い相の内部")
        eL = ediff(64, 1000.0, a, 2, ("S", 0.0), ("F",), 0.25, "重い相の内部", band="LW")
        print("    %s：帯を 2 次にした時の ‖x_S(0) − x_F‖（重い相の内部、k = 2）%.3e、提供側 %.3e、比 %.3f" % (nm, eL, eD, eL / eD))
        q3 &= eL / eD <= 0.4
    print("    Q1 時間平均の重み：%s ｜ Q1c 対照：%s ｜ Q3 帯の次数：%s" % tuple("当たり" if x else "外れ" for x in (q1, q1c, q3)))
    q4 = True
    for a, nm in ((0.0, "a = 0"), (A_STAR, "a*")):
        time_phase_table(phase_rows(64, a, (0, 1, 2, 3), 1.0))
        for reg in ("重い相の内部", "帯"):
            dM = succ(64, 1000.0, a, (0, 1, 2, 3), ("M", 4), 1.0, reg)
            dK = succ(64, 1000.0, a, (0, 1, 2, 3), "KA1", 1.0, reg)
            sh = [dM[i] / dK[i] for i in range(3)]
            print("    (iv) %s・%s：d(M(4)) %s（比 %s）、d(KA1) %s（比 %s）、d(M(4)) ÷ d(KA1) = %s" % (nm, reg, _fmt(dM), _fr(ratios(dM)), _fmt(dK), _fr(ratios(dK)), _fr(sh)))
            q4 &= all(0.2 <= x <= 0.45 for x in sh[1:3]) and 1.7 <= dM[1] / dM[2] <= 2.8
    print("    Q4 輸送だけを 4 回に分ける：%s" % ("当たり" if q4 else "外れ"))


def part_d():
    out = {}
    for a, nm in ((0.0, "a = 0"), (A_STAR, "a*")):
        time_phase_table(phase_rows(128, a, (0, 7), 0.25))
        for N, ks in ((128, tuple(range(8))), (256, (0, 1, 2, 3))):
            for reg in ("重い相の内部", "帯", "軽い相の内部"):
                out[(nm, N, reg)] = succ(N, 1000.0, a, ks, ("F",), 0.25, reg, kf=7)
            print("(D) %s・N = %d：重い相の内部 差 %s（比 %s） ｜ 帯 差 %s（比 %s） ｜ 軽い相の内部 差 %s（比 %s）" % (
                nm, N, *[f(out[(nm, N, reg)]) for reg in ("重い相の内部", "帯", "軽い相の内部") for f in (_fmt, lambda d: _fr(ratios(d)))]))
            sys.stdout.flush()
    R = ratios(out[("a = 0", 128, "重い相の内部")])
    Rs = ratios(out[("a*", 128, "重い相の内部")])
    r1 = R[5] >= R[4] - 0.06 and 3.2 <= R[5] <= 4.3 and Rs[5] >= Rs[4] - 0.3 and Rs[5] >= 2.8
    R2 = ratios(out[("a = 0", 256, "重い相の内部")])
    g = [out[("a = 0", 128, "重い相の内部")][k] / out[("a = 0", 256, "重い相の内部")][k] for k in range(3)]
    gs = [out[("a*", 128, "重い相の内部")][k] / out[("a*", 256, "重い相の内部")][k] for k in range(3)]
    r2 = all(2.3 <= x <= 3.3 for x in R2[:2]) and all(x <= 1.15 for x in g)
    print("    R1：a = 0 の R_4・R_5 = %.2f・%.2f、a* の R_4・R_5 = %.2f・%.2f  %s" % (R[4], R[5], Rs[4], Rs[5], "当たり" if r1 else "外れ"))
    print("    R2：N = 256・a = 0 の R_0・R_1 = %s、d_k(128) ÷ d_k(256) = %s（a*：%s〔記録だけ〕）  %s" % (_fr(R2[:2]), _fr(g), _fr(gs), "当たり" if r2 else "外れ"))


def part_z():
    """確かめ直し（見込みなし）：順 53・54・55 の主な値を、直す前の判定（丸めに負ける）と、直した判定で並べる。"""
    for N in (32, 64):
        for mode, nm in (("KA1", "KA1"), (("F",), "KAf"), (("S", 0.0), "KAfs"), ("MID", "MID"), ("MIDm", "MIDm")):
            for fx in (False, True):
                dd = {reg: succ(N, 1000.0, 0.0, (0, 1, 2, 3), mode, 1.0, reg, fix=fx) for reg in ("重い相の内部", "帯", "軽い相の内部")}
                nreg = {reg: int(run(N, 1000.0, 0.0, 0, mode, 1.0, fix=fx)[1][reg].sum()) for reg in dd}
                print("(Z) 密度比 1000・N = %d・%s・%s：%s" % (N, nm, "直した判定" if fx else "直す前", " ｜ ".join(
                    "%s〔面 %d〕差 %s（比 %s）" % (reg, nreg[reg], _fmt(dd[reg]), _fr(ratios(dd[reg]))) for reg in dd)))
                sys.stdout.flush()
    sp = importlib.util.spec_from_file_location("m55", os.path.join(_here, "482_55_s_law_map.py"))
    M55 = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(M55)

    class LatNfix(M55.LatN):
        def masks(self, d):
            rc = self.cell_rho(d)
            fr = (rc - self.r2) / (self.r1 - self.r2)
            un = np.ones(self.N, bool)
            for k in sorted({di + self.n * dj for di in (-1, 0, 1) for dj in (-1, 0, 1)}):
                un &= np.abs(np.roll(fr, -k) - fr) <= 1e-9
            return un & np.roll(un, 1), un & np.roll(un, self.n), rc

    for n, a, base in ((0, 0.3, 37), (0, 0.0, 37), (0, 0.7, 37), (2, 0.3, 37), (2, 0.0, 37)):
        for cls, nm in ((M55.LatN, "直す前"), (LatNfix, "直した判定")):
            L = cls(64, 1000.0, n, 0.0, a)
            x0 = L.initial(1000.0)
            xs = [L.runN("P1c", k, "KAf", x0, base) for k in M55.KS]
            Mv = np.concatenate(L.face_rho(L.cell_rho(xs[0][1])))
            dd = [float(np.sqrt((Mv * (xs[i][0] - xs[i + 1][0]) ** 2).sum() / Mv.sum())) for i in range(len(xs) - 1)]
            print("(Z) 順 55：n = %d・密度比 1000・a = %.1f・%s：全体（質量）差 %s（比 %s）" % (n, a, nm, _fmt(dd), _fr(ratios(dd))))
            sys.stdout.flush()


def main():
    part = sys.argv[sys.argv.index("--part") + 1] if "--part" in sys.argv else "A"
    {"A": part_a, "A2": part_a2, "B": part_b, "C": part_c, "D": part_d, "Z": part_z}[part]()


if __name__ == "__main__":
    entry3(tools, main, PRED, __file__)
