"""#482 順 54：輸送の時間の形（G2）。順 53 の模型（T2 の配置の、1 次元の格子への厳密な帰着：`482_53_oblique_lattice.py` の `Lattice`）の上で、
#514 の 5 節の候補から 2 つを比べる。門つき（`_template.entry2`：見込みと線〔見積もりつき〕を、道具の行の結果より前に push）。**D の小さい模型で、試作ではない。**

模型の足し（順 53 との違い）
  - 向きごとの掃引の順を、毎ステップ入れ替える（試作：`prototypes/mac_v2/transport.py` の 82〜83 行：`sweeps = ("x", "y") if self.order % 2 == 0 else ("y", "x")`）。
  - 輸送の形を 2 つ足す（どちらも、質量の流束は KA1 と同じ厳密な値。運動量の流束 = 質量の流束 × 運ぶ値、の形は変えない）：
    **MID（候補 A：#514 の 5 節の (T-A) と (T-B1) を 1 つにした形）**：掃引ごとに、まず半分の掃引（半分の質量の流束、C = 0 の運ぶ値〔内部は K-A の C = 0 の形 (2a + b)/6、帯は提供側〕、
        保存の形）で q̃ を作り、本の掃引の運ぶ値を「q̃ の C = 0 の面の値」にする（中点の形。空間の式がクーラン数に依らない：#514 の定理 2 の型）。
    **BH（候補 B：(T-B1) だけ）**：帯の面の運ぶ値だけを「q̃ の提供側の値」（半ステップ進めた提供側）にし、内部の面は K-A のまま。
  - 試作に入れる場所：`prototypes/mac_v3/p1b.py` の `transport_step` が呼ぶ輸送の、運ぶ値（`ka.py` の `carry`）。P1c の段・連成の解きは変えない。費用：掃引が 2 倍（半分の掃引の分）、解きの数は同じ。

読む量（順 53 と同じ）：同じ格子で刻み τ_k = T/(148·2^k) を半分にした時の、逐次の差（領域ごとの 2 乗平均）と、その比（1 次なら 2、2 次なら 4）。

1 段目 `--tools`（答えの分かっている行・感度の行・通し）
  (T1) 試作の記録との突き合わせ：密度比 1000・N = 64・P1c・KA1（掃引の順を入れ替える形）で、重い相の内部と帯の比が [1.6, 2.5]（記録 1.93・2.09、1.97・2.07）。
  (T2) 密度比 1・P1c・KAf の比（N = 32、t = T/4、k = 0〜3）が [3.6, 4.4]。
  (T3) 輸送だけ（段なし）・密度比 1・滑らかな場・固定の時刻 T/4・N = 32：逐次の差の比が、MID で [3.6, 4.4]、KA1 で 3 以下（#514 の定理 1・2：K-A は E′(0) ≠ 0、中点 + C に依らない空間の式は E′(0) = 0）。
  (T4) 新しい形の輸送：一様な場を変えない、運動量 Σ m′q′ = Σ m q（1e-12。密度比 1000、3 つの配置）。
  (S1 感度) 密度比 1・P1c で、輸送を KAf → KA1 に替えると、比が 3 以下に下がる。
  (T5) 通し（値は出さない）。
読む行は `--part A|B|C|D`。見込みは下の PRED（線と見積もり）。

実行の記録（見込みと線のコミット f282924 を push した後。門 `entry2` を通して）
  1 段目（13 秒）
    (T1) 密度比 1000・N = 64・P1c・KA1（順を入れ替える）：重い相の内部 差 1.97e-04・1.01e-04・4.85e-05（比 1.95・2.07） ｜ 軽い相の内部 差 1.49e-04・6.95e-05・3.50e-05（比 2.14・1.99） ｜ 帯 差 2.56e-04・1.22e-04・5.99e-05（比 2.09・2.04）  当たり
    (T2) 密度比 1・KAf・P1c の比 4.00・4.00  当たり
    (T3) 輸送だけ・密度比 1：MID の比 4.00・4.00、KA1 の比 2.09・2.04  当たり
    (T4) MID・BH の輸送：一様・運動量の食い違いの最大 6.9e-15  当たり
    (S1 感度) 密度比 1・P1c：輸送を KA1 に替えた時の比 2.24・2.13（KAf では上の T2）  当たり
    (T5) 通し（値は出さない）：有限 True  当たり
    道具の行：(T1) 当たり  (T2) 当たり  (T3) 当たり  (T4) 当たり  (S1 感度) 当たり  (T5) 当たり
  2 段目（部分ごと。A 132 秒・B・C 67 秒・D 89 秒）
    (A) 密度比 1、N = 32、P1c、KA1：全て 差 6.69e-05・2.98e-05・1.40e-05（比 2.24・2.13）
    (A) 密度比 1、N = 32、P1c、MID：全て 差 9.03e-05・2.26e-05・5.64e-06（比 4.00・4.00）
    (A) 密度比 1、N = 32、P1c、BH：全て 差 6.69e-05・2.98e-05・1.40e-05（比 2.24・2.13）
    (A) 密度比 1、N = 64、P1c、KA1：全て 差 2.24e-05・8.46e-06・3.60e-06（比 2.64・2.35）
    (A) 密度比 1、N = 64、P1c、MID：全て 差 9.09e-05・2.27e-05・5.68e-06（比 4.00・4.00）
    (A) 密度比 1、N = 64、P1c、BH：全て 差 2.24e-05・8.46e-06・3.60e-06（比 2.64・2.35）
    (A) 密度比 10、N = 32、P1c、KA1：重い相の内部 差 5.76e-04・2.57e-04・1.33e-04（比 2.24・1.94） ｜ 軽い相の内部 差 2.91e-04・1.42e-04・7.04e-05（比 2.04・2.02） ｜ 帯 差 9.95e-04・4.89e-04・2.40e-04（比 2.03・2.03）
    (A) 密度比 10、N = 32、P1c、MID：重い相の内部 差 2.36e-04・8.27e-05・5.32e-05（比 2.86・1.55） ｜ 軽い相の内部 差 1.26e-04・6.80e-05・3.66e-05（比 1.85・1.86） ｜ 帯 差 1.19e-04・6.36e-05・3.18e-05（比 1.87・2.00）
    (A) 密度比 10、N = 32、P1c、BH：重い相の内部 差 2.78e-04・1.03e-04・6.10e-05（比 2.71・1.68） ｜ 軽い相の内部 差 1.42e-04・7.42e-05・3.92e-05（比 1.91・1.90） ｜ 帯 差 1.94e-04・9.80e-05・4.75e-05（比 1.98・2.06）
    (A) 密度比 10、N = 64、P1c、KA1：重い相の内部 差 2.39e-04・1.25e-04・6.11e-05（比 1.91・2.05） ｜ 軽い相の内部 差 2.29e-04・1.24e-04・6.36e-05（比 1.85・1.94） ｜ 帯 差 3.21e-04・1.59e-04・7.95e-05（比 2.01・2.01）
    (A) 密度比 10、N = 64、P1c、MID：重い相の内部 差 1.01e-04・5.93e-05・2.90e-05（比 1.69・2.04） ｜ 軽い相の内部 差 1.36e-04・8.28e-05・4.44e-05（比 1.65・1.86） ｜ 帯 差 1.34e-04・7.15e-05・3.75e-05（比 1.88・1.91）
    (A) 密度比 10、N = 64、P1c、BH：重い相の内部 差 1.51e-04・8.07e-05・3.87e-05（比 1.87・2.09） ｜ 軽い相の内部 差 2.03e-04・1.10e-04・5.62e-05（比 1.85・1.95） ｜ 帯 差 1.92e-04・9.64e-05・4.87e-05（比 2.00・1.98）
    (A) 密度比 100、N = 32、P1c、KA1：重い相の内部 差 5.37e-04・2.40e-04・1.23e-04（比 2.24・1.95） ｜ 軽い相の内部 差 2.55e-04・1.25e-04・6.15e-05（比 2.04・2.03） ｜ 帯 差 9.02e-04・4.44e-04・2.17e-04（比 2.03・2.04）
    (A) 密度比 100、N = 32、P1c、MID：重い相の内部 差 2.20e-04・7.43e-05・4.82e-05（比 2.96・1.54） ｜ 軽い相の内部 差 9.38e-05・5.23e-05・2.71e-05（比 1.79・1.93） ｜ 帯 差 1.25e-04・6.53e-05・3.18e-05（比 1.92・2.06）
    (A) 密度比 100、N = 32、P1c、BH：重い相の内部 差 2.64e-04・9.68e-05・5.69e-05（比 2.73・1.70） ｜ 軽い相の内部 差 1.09e-04・5.85e-05・2.98e-05（比 1.87・1.96） ｜ 帯 差 2.03e-04・1.02e-04・4.86e-05（比 2.00・2.10）
    (A) 密度比 100、N = 64、P1c、KA1：重い相の内部 差 1.99e-04・1.02e-04・4.94e-05（比 1.95・2.07） ｜ 軽い相の内部 差 1.31e-04・6.82e-05・3.62e-05（比 1.92・1.88） ｜ 帯 差 2.55e-04・1.23e-04・6.10e-05（比 2.07・2.02）
    (A) 密度比 100、N = 64、P1c、MID：重い相の内部 差 9.51e-05・5.26e-05・2.52e-05（比 1.81・2.08） ｜ 軽い相の内部 差 1.04e-04・5.89e-05・3.28e-05（比 1.76・1.80） ｜ 帯 差 1.41e-04・7.07e-05・3.59e-05（比 2.00・1.97）
    (A) 密度比 100、N = 64、P1c、BH：重い相の内部 差 1.37e-04・7.12e-05・3.38e-05（比 1.92・2.10） ｜ 軽い相の内部 差 1.55e-04・7.90e-05・4.14e-05（比 1.96・1.91） ｜ 帯 差 1.95e-04・9.39e-05・4.65e-05（比 2.08・2.02）
    (A) 密度比 1000、N = 32、P1c、KA1：重い相の内部 差 5.34e-04・2.38e-04・1.22e-04（比 2.24・1.95） ｜ 軽い相の内部 差 2.55e-04・1.24e-04・6.11e-05（比 2.05・2.04） ｜ 帯 差 8.96e-04・4.40e-04・2.15e-04（比 2.04・2.04）
    (A) 密度比 1000、N = 32、P1c、MID：重い相の内部 差 2.19e-04・7.39e-05・4.79e-05（比 2.97・1.54） ｜ 軽い相の内部 差 1.02e-04・5.24e-05・2.63e-05（比 1.94・1.99） ｜ 帯 差 1.31e-04・6.71e-05・3.23e-05（比 1.96・2.08）
    (A) 密度比 1000、N = 32、P1c、BH：重い相の内部 差 2.65e-04・9.69e-05・5.67e-05（比 2.73・1.71） ｜ 軽い相の内部 差 1.17e-04・5.87e-05・2.90e-05（比 1.99・2.02） ｜ 帯 差 2.10e-04・1.04e-04・4.93e-05（比 2.02・2.11）
    (A) 密度比 1000、N = 64、P1c、KA1：重い相の内部 差 1.97e-04・1.01e-04・4.85e-05（比 1.95・2.07） ｜ 軽い相の内部 差 1.49e-04・6.95e-05・3.50e-05（比 2.14・1.99） ｜ 帯 差 2.56e-04・1.22e-04・5.99e-05（比 2.09・2.04）
    (A) 密度比 1000、N = 64、P1c、MID：重い相の内部 差 9.73e-05・5.29e-05・2.53e-05（比 1.84・2.10） ｜ 軽い相の内部 差 1.26e-04・6.23e-05・3.25e-05（比 2.03・1.92） ｜ 帯 差 1.52e-04・7.34e-05・3.67e-05（比 2.06・2.00）
    (A) 密度比 1000、N = 64、P1c、BH：重い相の内部 差 1.38e-04・7.13e-05・3.38e-05（比 1.93・2.11） ｜ 軽い相の内部 差 1.76e-04・8.18e-05・4.09e-05（比 2.15・2.00） ｜ 帯 差 2.05e-04・9.66e-05・4.72e-05（比 2.12・2.04）
    (A1) MID・密度比 1 の比 4.00・4.00・4.00・4.00
    (A2) MID・密度比 10〜1000 の比：最小 1.54・最大 2.97（24 個）。d(MID) ÷ d(KA1)（密度比 1000・N = 64）0.495・0.526・0.520・0.592・0.601・0.612
    (A3) d(BH) ÷ d(KA1)（密度比 1000、重い相の内部、N = 32・64）0.495・0.407・0.464・0.700・0.709・0.696
    まとめ：(A1) 当たり  (A2) 外れ  (A3) 外れ
    (B) 密度比 10：帯の制御体積の、[0, 1] からのはみ出しの最大（148 ステップ）：KA1 0.00e+00、MID 0.00e+00、BH 0.00e+00
    (B) 密度比 1000：帯の制御体積の、[0, 1] からのはみ出しの最大（148 ステップ）：KA1 0.00e+00、MID 0.00e+00、BH 0.00e+00
    まとめ：(B1) 当たり  (B2) 当たり
    (C) 密度比 1000、N = 64、P1c、KAf、t = T/4：重い相の内部 差 4.84e-05・1.37e-05・3.93e-06・1.09e-06・3.04e-07・7.99e-08（比 3.53・3.49・3.63・3.57・3.80） ｜ 軽い相の内部 差 4.06e-05・2.67e-05・1.24e-05・4.25e-06・1.22e-06・2.96e-07（比 1.52・2.15・2.93・3.48・4.13） ｜ 帯 差 8.42e-05・2.47e-05・1.01e-05・3.63e-06・1.15e-06・3.50e-07（比 3.41・2.45・2.78・3.16・3.28）
    (C) 密度比 1000、N = 128、P1c、KAf、t = T/4：重い相の内部 差 4.57e-05・1.44e-05・4.55e-06・1.42e-06・4.32e-07・1.30e-07（比 3.17・3.17・3.21・3.29・3.31） ｜ 軽い相の内部 差 1.31e-04・1.48e-05・6.85e-06・3.58e-06・1.42e-06・4.53e-07（比 8.84・2.17・1.91・2.53・3.13） ｜ 帯 差 2.00e-04・4.25e-05・1.22e-05・4.13e-06・1.45e-06・5.09e-07（比 4.72・3.48・2.96・2.84・2.86）
    まとめ：(C1) 当たり
    (D) 密度比 1000、N = 128、P1c、KA1：重い相の内部 差 1.22e-04・5.69e-05・2.66e-05（比 2.14・2.14） ｜ 軽い相の内部 差 1.77e-05・1.59e-05・9.76e-06（比 1.11・1.63） ｜ 帯 差 6.88e-05・3.55e-05・1.79e-05（比 1.94・1.98）
    (D) 密度比 1000、N = 128、P1c、KAf：重い相の内部 差 2.61e-05・9.83e-06・3.52e-06（比 2.66・2.80） ｜ 軽い相の内部 差 3.15e-05・5.15e-06・1.35e-06（比 6.11・3.82） ｜ 帯 差 5.35e-05・1.47e-05・4.66e-06（比 3.64・3.15）
    (D) 密度比 1000、N = 128、P1c、MID：重い相の内部 差 4.67e-05・1.35e-05・4.02e-06（比 3.45・3.37） ｜ 軽い相の内部 差 3.70e-05・1.28e-05・4.55e-06（比 2.89・2.81） ｜ 帯 差 5.83e-05・1.78e-05・6.34e-06（比 3.28・2.81）
    (D) 密度比 1000、N = 128、P1c、BH：重い相の内部 差 2.81e-05・1.02e-05・3.61e-06（比 2.75・2.83） ｜ 軽い相の内部 差 3.27e-05・7.19e-06・3.21e-06（比 4.55・2.24） ｜ 帯 差 5.58e-05・1.66e-05・6.34e-06（比 3.36・2.62）
    (C2) d(KAf) ÷ d(KA1)（N = 128、重い相の内部、k = 0〜2）0.215・0.173・0.132
    まとめ：(C2) 外れ
  当たり 4（A1・B1・B2・C1）、外れ 3（A2・A3・C2）。**外れの事実（先に書く。原因は、まだ言わない）**
    (A2) **MID（中点の運ぶ値）は、単相では比 4.00 だが、二相（密度比 10・100・1000）では、N = 32・64 で比 1.54〜2.97（ほぼ 2）のまま。** 差は KA1 の 0.50〜0.61 倍（N = 64）に減るだけ（線 0.5 以下の外）。
         密度比 10・100・1000 で、ほとんど同じ値（N = 32 の重い相の内部の差：2.36e-04・2.20e-04・2.19e-04）。N = 128 では比 3.45・3.37（重い相の内部）、3.28・2.81（帯）に上がる（(D) の行）。
    (A3) BH（帯だけ）の差は KA1 の 0.41〜0.71 倍（線 0.4 以下の外）。比は 1.68〜2.73（N = 32・64）、2.75・2.83（N = 128）。
    (C2) N = 128 の d(KAf) ÷ d(KA1) は 0.215・0.173・0.132（線 [0.25, 0.8] の下）。N = 32・64・128 で 0.033・0.127・0.215（k = 0）：格子とともに大きくなるが、D の見積もり（約 4 倍ずつ）より遅い。
    当たりの中身：(C1) 輸送を時間について細かくしても残る分（KAf）の比は、k = 6 まで 4 に届かない：N = 64 で 3.53・3.49・3.63・3.57・3.80、N = 128 で 3.17・3.17・3.21・3.29・3.31（重い相の内部。τ の 1.7〜1.9 乗）。
              (B1)・(B2) 帯の制御体積の、[0, 1] からのはみ出しは、KA1・MID・BH とも 0（密度比 10・1000。乱数の場 148 ステップ）。
              後から足した確かめ（台本の外で 1 回。値は下）：帯だけの制御体積は 32 個のうち 20〜28 個（読みは空でない）。運ぶ値を、わざと外挿（q_G + ½(q_G − q_U)）にすると、はみ出し 1.8e-03（密度比 10）・0.44（密度比 1000）：読みは、破れを見る。
              **(B) の部分には、感度の行を先に置いていなかった（雛形の決まりの抜け。後から確かめた）。**
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

_spec = importlib.util.spec_from_file_location("m53", os.path.join(os.path.dirname(os.path.abspath(__file__)), "482_53_oblique_lattice.py"))
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)
UX, UY, T_PER, M0, VN = M.UX, M.UY, M.T_PER, M.M0, M.VN

PRED = {
    "A1": {"線": "MID・密度比 1・N = 32・64（t = T、k = 0〜3）：比（全て）が [3.6, 4.4]",
           "見積もり": "#514 の定理 2（中点 + クーラン数に依らない空間の式：E′(0) = 0）と、単相の P1c は 2 次（482_46a の記録 (G) の P1c・EXP：2.04〜2.00）。"
                    "順 53 の記録 (B)：密度比 1・KAf は 4.00・4.00"},
    "A2": {"線": "MID・密度比 10・100・1000・N = 32・64：重い相の内部と帯の比が全て [2.8, 4.6]。かつ、密度比 1000・N = 64 で d_k(MID) ÷ d_k(KA1) ≤ 0.5（k = 0・1・2、領域 2 つ）",
           "見積もり": "順 53 の記録 (B)：KAf（輸送の時間の誤差を除いた上限）の比は 3.02〜3.97、d(KAf) ÷ d(KA1) = 0.05〜0.15。MID は自前の τ² の輸送の誤差を足すので、KAf より少し大きい側"},
    "A3": {"線": "BH・密度比 1000：d_k(BH) ÷ d_k(KA1) ≤ 0.4（重い相の内部、k = 0・1・2、N = 32・64）",
           "見積もり": "帯の提供側の項が消えると、残りは「単相の KA1 の水準 + KAf の水準」：順 53 の記録 (B) から N = 32：(6.7e-5 + 1.9e-5)/5.7e-4 = 0.15、N = 64：(2.2e-5 + 2.9e-5)/2.3e-4 = 0.23"},
    "B1": {"線": "帯の有界性：値が [0, 1] の乱数の場を 1 ステップ運んだ後、全ての面が帯の面である制御体積の値が、KA1 では [−1e-12, 1 + 1e-12]（密度比 10・1000、148 ステップ）",
           "見積もり": "提供側の輸送の補題（#518 の 8.1 節の補題 1：凸結合。流出 ≤ 質量は順 53 の道具の行 T1）"},
    "B2": {"線": "同、MID・BH：密度比 10 では [−1e-12, 1 + 1e-12]。密度比 1000 は記録だけ（破れうる）",
           "見積もり": "半分の掃引と本の掃引の合成で、上流の値の係数は Φ_in[(m_up − ½Φ_in)/m̃_up − ½Φ_out/m̃]。負になるのは、上流の体積が重い相で満たされる途中（r C² ≳ 4）だけ："
                    "密度比 10 では r C² = 0.1〜0.4、密度比 1000 では 10〜40"},
    "C1": {"線": "残る分（P1c・KAf・密度比 1000・t = T/4）：N = 64 の比 R_4（k = 4・5・6 の差から）が [3.4, 4.6]、N = 128 の R_4 が [3.0, 4.6]",
           "見積もり": "順 53 の記録 (A)：N = 32 では 3.67・4.06・2.97・4.04・4.09（k ≥ 3、C ≤ 0.012 で 4）。同じ C になるのは、N = 64 で k = 4、N = 128 で k = 5"},
    "C2": {"線": "N = 128・密度比 1000・t = T・k = 0：重い相の内部で d(KAf) ÷ d(KA1) が [0.25, 0.8]（残る分が、輸送の分と同じ程度になる）",
           "見積もり": "順 53 の記録 (B)：N = 32 で 0.033、N = 64 で 0.127（格子を倍にすると約 4 倍：KAf の差は 1.5 倍、KA1 の差は 0.4 倍）→ N = 128 で 0.4〜0.5"},
    # ---- 外れ（A2・A3）の後の、原因の切り分け（部分 E）。上の記録のコミット 3a94e9a より後、実行より前に固定 ----
    "E1": {"線": "切り分け：KAfs（輸送は KAf と同じ固定の小さいステップの積。**帯の集合だけ、ステップの始めの配置で固定**）・密度比 1000・N = 32・64：重い相の内部と帯の比が [1.6, 2.6]、"
                 "かつ d_k(KAfs) ÷ d_k(KAf) ≥ 2（k = 0・1・2）",
           "見積もり": "仮説：MID に残った Δt の 1 次は、帯の集合（内部の K-A と帯の提供側の切り替え）をステップの始めの配置で取る事による（#514 の 2 節の表の (S4)）。"
                    "正しければ、KAfs は MID の水準に戻る：上の記録で d(MID) ÷ d(KAf) = 2.19e-4/1.87e-5 = 12（N = 32）、9.7e-5/2.9e-5 = 3.4（N = 64）"},
    "E2": {"線": "MIDm（MID で、帯の集合をステップの中央の配置で取る）・密度比 1000・N = 32・64：d_k(MIDm) ÷ d_k(MID) ≤ 0.6（重い相の内部と帯、k = 0・1・2）",
           "見積もり": "集合を始めの配置で取ると、切り替えの時刻が平均 τ/2 遅れる（系統的）。中央の配置で取ると、遅れは (½ − θ)τ で平均 0：1 次の項は、少なくとも半分以下になるはず（式の見積もりは無い）"},
    "E3": {"線": "MIDu（MID で、帯の集合を始めと終わりの配置の和集合にする：#518 の 1 節の X11）・同：d_k(MIDu) ÷ d_k(MID) ≤ 0.6",
           "見積もり": "和集合は、ステップの中央について対称（E2 と同じ理由）。帯が C だけ広がる分の空間の誤差は、単相の KA1 と MID の差の水準（上の記録の密度比 1 の行：6.7e-5 対 9.0e-5）"},
}


class L54(M.Lattice):
    def __init__(self, N, ratio, alternate=True):
        super().__init__(N, ratio)
        self.alternate = alternate
        self.count = 0

    def _fluxes(self, d, tau, axis):
        h = self.h
        if axis == 0:
            C, dz, sig = UX * tau / h, UX * tau, 1
            F = C * self.flux_x(d, dz)
        else:
            C, dz, sig = UY * tau / h, 2.0 * UY * tau, 2
            F = C * self.flux_y(d, dz)
        return C, dz, sig, 0.5 * (np.roll(F, 1) + F), 0.5 * (np.roll(F, 2) + F)

    def _sweep54(self, u, v, d, tau, axis, Iu, Iv, mode):
        C, dz, sig, Pu, Pv = self._fluxes(d, tau, axis)
        mu0, mv0 = self.face_rho(self.cell_rho(d))
        if mode in ("MID", "BH"):
            _, _, _, Puh, Pvh = self._fluxes(d, 0.5 * tau, axis)
        out = []
        for q, Pq, m0, Iq, Ph in ((u, Pu, mu0, Iu, Puh if mode in ("MID", "BH") else None), (v, Pv, mv0, Iv, Pvh if mode in ("MID", "BH") else None)):
            if mode == "D":
                c_in = np.roll(q, sig)
            elif mode == "KA":
                c_in = self._carry(q, sig, C, Iq, "KA")
            else:
                c0 = self._carry(q, sig, 0.0, Iq, "KA", rate=True)            # C = 0 の運ぶ値（内部 (2a + b)/6、帯は提供側）
                Poh = np.roll(Ph, -sig)
                qt = (m0 * q - Poh * np.roll(c0, -sig) + Ph * c0) / (m0 - Poh + Ph)   # 半分の掃引（保存の形）
                if mode == "MID":
                    c_in = self._carry(qt, sig, 0.0, Iq, "KA", rate=True)
                else:                                                         # BH：帯だけ、半ステップ進めた提供側。内部は K-A
                    inter = Iq & np.roll(Iq, sig) & np.roll(Iq, 2 * sig)
                    c_in = np.where(inter, self._carry(q, sig, C, Iq, "KA"), np.roll(qt, sig))
            Po, c_out = np.roll(Pq, -sig), np.roll(c_in, -sig)
            out.append((m0 * q - Po * c_out + Pq * c_in) / (m0 - Po + Pq))
        return out[0], out[1], d + dz

    def transport(self, u, v, d, tau, mode):
        md = {"KA1": "KA", "KAf": "KA", "KAfs": "KA", "D1": "D", "MID": "MID", "BH": "BH", "MIDm": "MID", "MIDu": "MID"}[mode]
        if mode in ("KAf", "KAfs"):
            nsub = int(round(tau / M.DELTA_F))
            assert nsub >= 1 and abs(nsub * M.DELTA_F - tau) <= 1e-12 * tau, (tau, M.DELTA_F)
        else:
            nsub = 1
        Iu, Iv, _ = self.masks(d)                                        # 帯の集合：ステップの始めの配置（試作：`ka.py` の頭の注「from f^n only」）
        if mode == "MIDm":
            Iu, Iv, _ = self.masks(d + 0.5 * M.W * tau)                  # ステップの中央の配置
        elif mode == "MIDu":
            Iu2, Iv2, _ = self.masks(d + M.W * tau)                      # 始めと終わりの和集合（内部 = 両方で内部）
            Iu, Iv = Iu & Iu2, Iv & Iv2
        for _ in range(nsub):
            if mode == "KAf":
                Iu, Iv, _ = self.masks(d)
            order = (0, 1) if (not self.alternate or self.count % 2 == 0) else (1, 0)
            self.count += 1
            for axis in order:
                u, v, d = self._sweep54(u, v, d, tau / nsub, axis, Iu, Iv, md)
        return u, v, d

    def run(self, form, k, tmode, x0, frac=1.0):
        self.count = 0
        return super().run(form, k, tmode, x0, frac)


def diffs(N, ratio, form, tmode, ks, frac=1.0, alternate=True):
    L = L54(N, ratio, alternate)
    x0 = L.initial(ratio)
    xs = [L.run(form, k, tmode, x0, frac) for k in ks]
    reg = L.regions(xs[0][1])
    return {name: [float(np.sqrt(np.mean((xs[i][0] - xs[i + 1][0])[mk] ** 2))) for i in range(len(ks) - 1)] for name, mk in reg.items()}


def ratios(d):
    return [d[i] / d[i + 1] for i in range(len(d) - 1)]


def transport_only(N, mode, ks, frac=0.25):
    """輸送だけ（段なし）・密度比 1：滑らかな場を固定の時刻まで運んだ時の、逐次の差の比。"""
    L = L54(N, 1.0)
    z = (L.m + 1.0) * L.h
    q0 = np.sin(2 * np.pi * z) + 0.3 * np.cos(4 * np.pi * z + 0.5)
    out = []
    for k in ks:
        ns = int(round(M0 * 2**k * frac))
        tau = T_PER * frac / ns
        u, v, d = q0.copy(), q0.copy(), 0.0
        L.count = 0
        for _ in range(ns):
            u, v, d = L.transport(u, v, d, tau, mode)
        out.append(np.concatenate([u, v]))
    dd = [float(np.sqrt(np.mean((out[i] - out[i + 1]) ** 2))) for i in range(len(ks) - 1)]
    return ratios(dd)


def band_bounds(N, ratio, mode, nsteps=148):
    """値が [0, 1] の乱数の場を 1 ステップ運んだ後の、全ての面が帯の面である制御体積の値の、[0, 1] からのはみ出しの最大。"""
    L = L54(N, ratio)
    rng = np.random.default_rng(7)
    tau = T_PER / M0
    d, worst = 0.0, 0.0
    for _ in range(nsteps):
        Iu, Iv, _ = L.masks(d)
        u, v = rng.uniform(0, 1, N), rng.uniform(0, 1, N)
        u1, v1, d1 = L.transport(u, v, d, tau, mode)
        for q1, Iq in ((u1, Iu), (v1, Iv)):
            pure = np.ones(N, bool)
            for sig in (1, 2):
                inter = Iq & np.roll(Iq, sig) & np.roll(Iq, 2 * sig)
                pure &= ~inter & ~np.roll(inter, -sig)
            if pure.any():
                worst = max(worst, float(max(q1[pure].max() - 1.0, -q1[pure].min())))
        d = d1
    return worst


def tools():
    ok = {}
    d1 = diffs(64, 1000.0, "P1c", "KA1", (0, 1, 2, 3))
    r1 = {k: ratios(v) for k, v in d1.items()}
    ok["T1"] = all(1.6 <= x <= 2.5 for k in ("重い相の内部", "帯") for x in r1[k])
    print("(T1) 密度比 1000・N = 64・P1c・KA1（順を入れ替える）：%s  %s" % (" ｜ ".join("%s 差 %s（比 %s）" % (k, "・".join("%.2e" % x for x in d1[k]), "・".join("%.2f" % x for x in r1[k])) for k in d1), "当たり" if ok["T1"] else "外れ"))
    r2 = ratios(diffs(32, 1.0, "P1c", "KAf", (0, 1, 2, 3), frac=0.25)["全て"])
    ok["T2"] = all(3.6 <= x <= 4.4 for x in r2)
    print("(T2) 密度比 1・KAf・P1c の比 %s  %s" % ("・".join("%.2f" % x for x in r2), "当たり" if ok["T2"] else "外れ"))
    t3m, t3k = transport_only(32, "MID", (0, 1, 2, 3)), transport_only(32, "KA1", (0, 1, 2, 3))
    ok["T3"] = all(3.6 <= x <= 4.4 for x in t3m) and all(x <= 3.0 for x in t3k)
    print("(T3) 輸送だけ・密度比 1：MID の比 %s、KA1 の比 %s  %s" % ("・".join("%.2f" % x for x in t3m), "・".join("%.2f" % x for x in t3k), "当たり" if ok["T3"] else "外れ"))
    w4 = 0.0
    L = L54(32, 1000.0)
    rng = np.random.default_rng(3)
    for d, tau in ((0.0, T_PER / M0), (0.1234, T_PER / M0), (0.37, T_PER / (4 * M0))):
        u, v = rng.standard_normal(32), rng.standard_normal(32)
        mu0, mv0 = L.face_rho(L.cell_rho(d))
        for mode in ("MID", "BH"):
            for cnt in (0, 1):
                L.count = cnt
                one = L.transport(np.ones(32), np.ones(32), d, tau, mode)
                L.count = cnt
                u1, v1, d1_ = L.transport(u, v, d, tau, mode)
                mu1, mv1 = L.face_rho(L.cell_rho(d1_))
                w4 = max(w4, float(np.abs(one[0] - 1).max()), float(np.abs(one[1] - 1).max()), abs(float((mu1 * u1).sum() - (mu0 * u).sum())), abs(float((mv1 * v1).sum() - (mv0 * v).sum())))
    ok["T4"] = w4 <= 1e-12
    print("(T4) MID・BH の輸送：一様・運動量の食い違いの最大 %.1e  %s" % (w4, "当たり" if ok["T4"] else "外れ"))
    r5 = ratios(diffs(32, 1.0, "P1c", "KA1", (0, 1, 2, 3), frac=0.25)["全て"])
    ok["S1 感度"] = all(x <= 3.0 for x in r5)
    print("(S1 感度) 密度比 1・P1c：輸送を KA1 に替えた時の比 %s（KAf では上の T2）  %s" % ("・".join("%.2f" % x for x in r5), "当たり" if ok["S1 感度"] else "外れ"))
    fin = True
    for tm in ("KA1", "KAf", "MID", "BH"):
        Ls = L54(16, 100.0)
        x, _ = Ls.run("P1c", 0, tm, Ls.initial(100.0), frac=0.25 / 37 * 4)
        fin = fin and bool(np.isfinite(x).all())
    fin = fin and math.isfinite(band_bounds(16, 100.0, "MID", nsteps=4))
    ok["T5"] = bool(fin)
    print("(T5) 通し（値は出さない）：有限 %s  %s" % (fin, "当たり" if ok["T5"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in ok.items()))
    return ok


def _fmt(d):
    return " ｜ ".join("%s 差 %s（比 %s）" % (k, "・".join("%.2e" % x for x in v), "・".join("%.2f" % x for x in ratios(v))) for k, v in d.items())


def part_a():
    res = {}
    D = {}
    for ratio in (1.0, 10.0, 100.0, 1000.0):
        for N in (32, 64):
            for tm in ("KA1", "MID", "BH"):
                D[(ratio, N, tm)] = diffs(N, ratio, "P1c", tm, (0, 1, 2, 3))
                print("(A) 密度比 %g、N = %d、P1c、%s：%s" % (ratio, N, tm, _fmt(D[(ratio, N, tm)])))
    a1 = [x for N in (32, 64) for x in ratios(D[(1.0, N, "MID")]["全て"])]
    res["A1"] = all(3.6 <= x <= 4.4 for x in a1)
    a2 = [x for r in (10.0, 100.0, 1000.0) for N in (32, 64) for reg in ("重い相の内部", "帯") for x in ratios(D[(r, N, "MID")][reg])]
    a2b = [D[(1000.0, 64, "MID")][reg][k] / D[(1000.0, 64, "KA1")][reg][k] for reg in ("重い相の内部", "帯") for k in range(3)]
    res["A2"] = all(2.8 <= x <= 4.6 for x in a2) and all(x <= 0.5 for x in a2b)
    a3 = [D[(1000.0, N, "BH")]["重い相の内部"][k] / D[(1000.0, N, "KA1")]["重い相の内部"][k] for N in (32, 64) for k in range(3)]
    res["A3"] = all(x <= 0.4 for x in a3)
    print("    (A1) MID・密度比 1 の比 %s" % "・".join("%.2f" % x for x in a1))
    print("    (A2) MID・密度比 10〜1000 の比：最小 %.2f・最大 %.2f（%d 個）。d(MID) ÷ d(KA1)（密度比 1000・N = 64）%s" % (min(a2), max(a2), len(a2), "・".join("%.3f" % x for x in a2b)))
    print("    (A3) d(BH) ÷ d(KA1)（密度比 1000、重い相の内部、N = 32・64）%s" % "・".join("%.3f" % x for x in a3))
    return res


def part_b():
    res = {}
    B = {(r, m): band_bounds(32, r, m) for r in (10.0, 1000.0) for m in ("KA1", "MID", "BH")}
    for r in (10.0, 1000.0):
        print("(B) 密度比 %g：帯の制御体積の、[0, 1] からのはみ出しの最大（148 ステップ）：%s" % (r, "、".join("%s %.2e" % (m, B[(r, m)]) for m in ("KA1", "MID", "BH"))))
    res["B1"] = all(B[(r, "KA1")] <= 1e-12 for r in (10.0, 1000.0))
    res["B2"] = all(B[(10.0, m)] <= 1e-12 for m in ("MID", "BH"))
    return res


def part_c():
    res = {}
    R = {}
    for N in (64, 128):
        d = diffs(N, 1000.0, "P1c", "KAf", tuple(range(7)), frac=0.25)
        R[N] = ratios(d["重い相の内部"])
        print("(C) 密度比 1000、N = %d、P1c、KAf、t = T/4：%s" % (N, _fmt(d)))
    res["C1"] = (3.4 <= R[64][4] <= 4.6) and (3.0 <= R[128][4] <= 4.6)
    return res


def part_d():
    res = {}
    D = {tm: diffs(128, 1000.0, "P1c", tm, (0, 1, 2, 3)) for tm in ("KA1", "KAf", "MID", "BH")}
    for tm, d in D.items():
        print("(D) 密度比 1000、N = 128、P1c、%s：%s" % (tm, _fmt(d)))
    c2 = D["KAf"]["重い相の内部"][0] / D["KA1"]["重い相の内部"][0]
    res["C2"] = 0.25 <= c2 <= 0.8
    print("    (C2) d(KAf) ÷ d(KA1)（N = 128、重い相の内部、k = 0〜2）%s" % "・".join("%.3f" % (D["KAf"]["重い相の内部"][k] / D["KA1"]["重い相の内部"][k]) for k in range(3)))
    return res


def part_e():
    res = {}
    D = {}
    for N in (32, 64):
        for tm in ("KA1", "KAf", "KAfs", "MID", "MIDm", "MIDu"):
            D[(N, tm)] = diffs(N, 1000.0, "P1c", tm, (0, 1, 2, 3))
            print("(E) 密度比 1000、N = %d、P1c、%s：%s" % (N, tm, _fmt(D[(N, tm)])))
    regs = ("重い相の内部", "帯")
    e1r = [x for N in (32, 64) for reg in regs for x in ratios(D[(N, "KAfs")][reg])]
    e1d = [D[(N, "KAfs")][reg][k] / D[(N, "KAf")][reg][k] for N in (32, 64) for reg in regs for k in range(3)]
    res["E1"] = all(1.6 <= x <= 2.6 for x in e1r) and all(x >= 2.0 for x in e1d)
    e2 = [D[(N, "MIDm")][reg][k] / D[(N, "MID")][reg][k] for N in (32, 64) for reg in regs for k in range(3)]
    e3 = [D[(N, "MIDu")][reg][k] / D[(N, "MID")][reg][k] for N in (32, 64) for reg in regs for k in range(3)]
    res["E2"], res["E3"] = all(x <= 0.6 for x in e2), all(x <= 0.6 for x in e3)
    print("    (E1) KAfs の比：最小 %.2f・最大 %.2f。d(KAfs) ÷ d(KAf)：最小 %.2f・最大 %.2f" % (min(e1r), max(e1r), min(e1d), max(e1d)))
    print("    (E2) d(MIDm) ÷ d(MID)：%s" % "・".join("%.2f" % x for x in e2))
    print("    (E3) d(MIDu) ÷ d(MID)：%s" % "・".join("%.2f" % x for x in e3))
    return res


def main():
    parts = {"A": part_a, "B": part_b, "C": part_c, "D": part_d, "E": part_e}
    sel = [a for a in sys.argv[1:] if a in parts] or list(parts)
    res = {}
    for name in sel:
        res.update(parts[name]())
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v else "外れ") for k_, v in res.items()))


if __name__ == "__main__":
    from _template import entry2
    entry2(tools, main, PRED, __file__)
