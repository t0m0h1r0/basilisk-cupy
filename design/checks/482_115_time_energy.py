"""#482 順 115（B 7457828548。行：G3。単相）：CCD の粘性・射影の対 `T₆`・輸送を結んだ時の、時間 2 次とエネルギーの安定の両立の条件。#518 の 79 節。
門つき（`_template.entry9`）。
方式（どれも **CCD から導いた作用素**。CCD そのものは粘性の `D₂` だけ）：周期・一様・単相・2 次元。**点の値の読み**（#484 の 1 節と同じ：u は (x_v, y_c)、
  v は (x_c, y_v)、p は (x_c, y_c)。運ぶ速度が場所で変わると、体積の平均の読みでは「積の平均 ≠ 平均の積」が h² で残るので、積は点の値で作る）。
  1 次元の部品（巡回。記号から作る。κ₁・κ₂ はライブラリの周期の CCD の 1 階・2 階の記号）：
    ずらした差分 `δ = D₀ T₆`（頂点 → 中心 δ_vc、中心 → 頂点 δ_cv = −δ_vcᵀ。`T₆ = 15/8 − (7/16) κ₁ cot(θ/2) − κ₂/32`：#566 で成立した周期の T₆）
    ずらした補間 `ι`（ライブラリの FCCD の 6 次の面の補間 `ccd.py` の `interp_f`：`½(u_l + u_r) + (5h/32)(p_l − p_r) + (h²/64)(q_l + q_r)`。ι_v = ι_cᵀ）
    粘性 `L = D₂`（CCD の 2 階）。
  発散 `D = [δˣ_vc, δʸ_vc]`、勾配 `G = −Dᵀ`、射影した常微分方程式 `z′ = A_z z + Zᵀ f`（Z：`D` の零空間の正規直交の基底。#489 の 1 節：
  各段で射影する Runge–Kutta は、この式に同じ Runge–Kutta を当てた物と同じ〔拘束が時間に依らない時〕）。`A = ν(Lˣ + Lʸ) − N(F)`。
  輸送（運ぶ場 F = (F_u, F_v) は、離散の発散が 0 になるように射影した場）：
    保存の形 `N_c`：u の式 `δˣ_cv((ιˣ_c F_u) ⊙ (ιˣ_c u)) + δʸ_vc((ιˣ_v F_v) ⊙ (ιʸ_v u))`、v の式は添字の入れ替え。
    移流の形 `N_a`：`ιˣ_v((ιˣ_c F_u) ⊙ (δˣ_vc u)) + ιʸ_c((ιˣ_v F_v) ⊙ (δʸ_cv u))`。`N_cᵀ = −N_a`（随伴の関係だけから）。
    歪対称の分けた形 `N_s = ½(N_c + N_a)`（#484 の 2.1 節の形を、CCD から導いた δ・ι で）。
  時間：SDIRK2（γ = 1 − 1/√2。`prototypes/g1/periodic.py` の `run` 111〜119 行の段の形）を、射影した式に。輸送は段の中に陰的に入れる。
型（見込みを当てる配置の型）
  (S) 定常の運ぶ場（場所で変わる。線形・自励）、(V) 時間で変わる運ぶ場（線形・非自励）。
道具の行（`--tools`）
  (T1) 部品の既知の答え：δ の記号 ÷ (2i sin(θ/2)/h) の、厳密な値 (θ/2)/sin(θ/2) からの相対の誤差 ÷ θ⁶ が [8.9e-5, 9.2e-5]（θ = 2πm/64、m = 1〜4。75.2 節・#566）。
       δ_cv = −δ_vcᵀ、ι_v = ι_cᵀ（1e-12）。ι の記号の、厳密な値（半セルのずらし）からの相対の誤差が θ⁶ で減る（m = 2 → 4 の傾き 6 ± 0.3）。
  (T2) 一様な運ぶ速度では、3 つの形が同じ作用素（補題 112-1 の点の値の版：差の最大 ≤ 1e-10 × 作用素の大きさ）。
  (T3) 時間の刻みの既知の答え：粘性だけ（F = 0）・1 モードの初期値で、SDIRK2 の 1 ステップの増幅が、安定関数 `R(z) = (1 + (1 − 2γ) z)/(1 − γ z)²` の値に一致（1e-12）。
  (S1 感度) エネルギーの物差しが、破れを見る：保存の形 `N_c` に、場所で変わる運ぶ場と乱数の u を入れると、`|uᵀ N_c u| ÷ (‖u‖² ‖F‖_∞ / h)` が 1e-3 以上
       （既知の違反：補題 112-2。歪対称の形では 0 になる筈の量）。
  (M0) 型ごとの最小の組（印字）：空間の誤差（N = 8・12）、時間の誤差（N = 8、ステップ数 4・8・16）、保存の形の対称な部分の最大の固有値、
       自励の時のノルムの比（小さい組）、非自励の時のエネルギーの恒等式の残差。

見込み：下の PRED。**段 1（このコミット）は、恒等式の見込み P1・P2 だけ。M0 を出した後、段 2 で、次数と安定の見込みを足して固定する。**

実行の記録
  段 1 の初めの版（c97f4d4。`--tools`、1 秒）：道具の行は全て当たり（T₆ の誤差 ÷ θ⁶ 8.96e-5〜9.15e-5、ι の傾き 6.17、一様な運ぶ速度で 3 つの形の差 7e-16、
    安定関数との差 9e-16、感度 8.1e-3）。M0（N = 8・12）：
    空間の誤差：歪対称 6.9886e-05・7.4687e-06（傾き 5.52）、保存 1.9779e-04・1.6046e-05（6.19）。時間の誤差の比 4.01・4.00（両方の形）。
    **保存の形の対称な部分の固有値 ±3.31（N = 8）・±4.79（N = 12）：半離散の作用素が、散逸的でない**（歪対称の形は 1e-14）。
    自励・N = 8：歪対称は ν = 0 でも比 − 1 = −6.3e-4・−3.9e-3（CFL 0.5・5）。**保存の形は ν = 0 で +3.15e-2・+2.60e-1（増える）**、ν = 0.05 では −8.0e-4・9e-16。
    非自励・歪対称・ν = 0・N = 8：**CFL 0.5・Ω Δt = 1 で比 − 1 = +1.33e-3（増える）**、CFL 5 で −1.18e-2。エネルギーの恒等式の残差 3e-16。
    見込みの軸（格子・Ω Δt）を最小の組で動かす為に、M0 に N = 12 と Ω Δt = 0.25 を足す。
  段 1（1c62cdd。`--tools`、数秒）：道具の行は全て当たり。足した M0：
    自励・N = 12：歪対称 ν = 0 で −6.2e-4・−4.1e-3、ν = 0.05 で −4.0e-3・−3.8e-15。保存 ν = 0 で +1.24e-2・+6.13e-2、ν = 0.05 で −4.0e-3・−3.7e-15。
    非自励・歪対称・ν = 0（CFL 0.5・5 × Ω Δt 1・0.25）：N = 8 で +1.33e-3・+1.64e-4・−1.18e-2・+3.55e-4、N = 12 で +1.48e-3・+6.81e-5・−2.04e-2・−9.81e-3。
    エネルギーの恒等式の残差 ≤ 5.6e-16。
  段 2（24a4873。見込み P3〜P7 を固定）→ 読む行（`--read`、後ろで約 1 分）：**見込み 7 本、外れ 0 本**。`--ack … 0`。
    P1・P2 当たり：|qᵀN_s q| ≤ 3.2e-17、`N_cᵀ + N_a` ≤ 2.4e-16。運動量の総量の変化：射影した場で 歪対称 ≤ 1.5e-16・保存 ≤ 2.5e-16、
                  射影していない場で 歪対称 0.49・0.25（N = 8・12）・保存 ≤ 9.6e-17
    P3 当たり：歪対称 1.3618e-06・1.1947e-07・2.1230e-08（N = 16・24・32。傾き 6.002・6.005）、保存 2.7261e-06・2.2994e-07・4.0117e-08（6.099・6.069）
    P4 当たり：N = 12 の時間の誤差の比 4.012・4.005・4.002（両方の形）
    P5 当たり：歪対称・自励の 54 組の、ノルムの比の最大 − 1 の最大 2.5e-14
    P6 当たり：保存の形の対称な部分の最大の固有値 4.7937・5.7994・7.0018（N = 12・16・24）、CFL 0.5 の比 − 1 = 1.243e-02・1.382e-02
    P7 当たり：恒等式の残差 ≤ 5.6e-16、増える組 5／8（+1.326e-03・+1.644e-04・+3.553e-04、+1.475e-03・+6.806e-05）
  測るだけの行 `--measure extra`（334ed93）：
    (a)(b) 非自励・歪対称・N = 12・CFL 0.5、Ω Δt = 1・0.5・0.25・0.125：ν = 0 の比の最大 − 1 = +1.475e-03・+3.911e-04・+6.806e-05・+1.844e-05、
           400 ステップ後のノルム ÷ 始め = 0.9406・0.9338・0.9391・0.9353。ν = 0.05 の比の最大 − 1 = −1.04e-02〜−1.00e-02。
    (c) ν = 0.05 の、対称な部分の最大の固有値（N = 12・16・24）：保存の形 2.1e-14・2.8e-14・1.8e-14、歪対称の形 5.7e-14・2.1e-14・3.9e-14。
    (d) 運ぶ場の時刻＝段の時刻：誤差 1.109e-03・2.747e-04・6.832e-05・1.699e-05（比 4.04・4.02・4.02）。
        ステップの始め（凍結）：1.198e-02・6.071e-03・3.053e-03・1.530e-03（比 1.97・1.99・1.99）。
"""
from __future__ import annotations

import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import numpy as np  # noqa: E402
from scipy.linalg import expm, null_space  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry9  # noqa: E402

KW, NU, GAM, T_END = 2 * math.pi, 0.05, 1.0 - 1.0 / math.sqrt(2.0), 0.25
TYPES = ["定常の運ぶ場（場所で変わる）", "時間で変わる運ぶ場"]
TS, TV = TYPES

TOOLS = {
    "T1": {"長さ": "N = 64（1 次元の記号）"},
    "T2": {"長さ": "N = 12（2 次元の行列）"},
    "T3": {"長さ": "N = 8、1 ステップ"},
    "S1 感度": {"長さ": "N = 12"},
    "M0": {"長さ": "N = 8・12（印字だけ）"},
}

PRED = {
    "P1 歪対称の分けた形は、エネルギーに寄与しない（どんな運ぶ場でも：発散が 0 でなくても）": {
        "線": "N = 8・12、乱数の u・v と、乱数の運ぶ場 2 種（射影した物・していない物）：`|qᵀ N_s q| ≤ 1e-12 × ‖q‖² ‖N_s‖`。`N_cᵀ + N_a` の最大の成分 ≤ 1e-12 × ‖N_c‖",
        "見積もり": "#484 の 2.2 節の証明（使うのは δ_cv = −δ_vcᵀ・ι_v = ι_cᵀ・重みが対角である事だけ：δ・ι の中身に依らない）",
        "感度": "S1 感度",
        "時刻": "該当しない：作用素の恒等式",
        "退化": "該当しない",
        "床": "該当しない：丸めの量を読む行（線 1e-12 は、倍精度の丸め 1e-16 × 行列の大きさ 1e2〜1e3 の 10 倍以上）",
        "型": [TS],
        "軸": {"格子": [8, 12], "運ぶ場": ["射影した乱数の場", "射影していない乱数の場"]},
        "最小": {TS: "該当しない：見積もりではなく、証明済みの恒等式（#484 の 2.2 節）の値。この読む行そのものが最小の組"},
    },
    "P2 歪対称の分けた形の運動量の総量は、運ぶ場の離散の発散が 0 の時に（その時だけ）保存する": {
        "線": "N = 8・12：射影した運ぶ場で `|1ᵀ N_s q| ≤ 1e-11 × ‖q‖ ‖N_s‖`（u・v の成分ごと）。射影していない運ぶ場では、同じ量が 1e-6 × ‖q‖ ‖N_s‖ より大きい。"
              "保存の形 `N_c` は、どちらの運ぶ場でも `|1ᵀ N_c q|` が丸め",
        "見積もり": "#484 の 2.3 節：`Σ N_s = −½ ⟨q, ι(D F)⟩`（巡回の作用素の交換から）。`D F = 0` で 0",
        "感度": "S1 感度",
        "時刻": "該当しない：作用素の恒等式",
        "退化": "該当しない",
        "床": "該当しない：丸めの量を読む行",
        "型": [TS],
        "軸": {"格子": [8, 12], "運ぶ場": ["射影した乱数の場", "射影していない乱数の場"]},
        "最小": {TS: "該当しない：見積もりではなく、証明済みの恒等式（#484 の 2.3 節）の値。この読む行そのものが最小の組"},
    },
    # ---- 段 2（道具の行 M0〔版 1c62cdd〕の後に足して固定。P1・P2 は変えていない。N ≥ 16 の値は、まだ見ていない）
    "P3 空間の次数は 6（歪対称の形でも、保存の形でも。定常の、場所で変わる運ぶ場）": {
        "線": "半離散の式の、時間について厳密な解の誤差（t = 0.25、両成分の最大）：傾き 16 → 24、24 → 32 が、2 つの形とも [5.4, 6.6]",
        "見積もり": "δ（T₆）・ι（FCCD の補間）・粘性（CCD の D₂）は全て 6 次。点の値で積を作るので、積の誤差は補間の誤差だけ。M0：8 → 12 の傾き 5.52（歪対称）・6.19（保存）",
        "感度": "S1 感度",
        "時刻": "t = T = 0.25（行列の指数関数：時間の刻みは無い）",
        "退化": "誤差が 1e-12 より小さい格子は読まない（見込み：N = 32 で 2e-8 の桁）",
        "床": 1000,
        "型": [TS],
        "軸": {"格子": [16, 24, 32], "形": ["歪対称", "保存"]},
        "最小": {TS: {"組": "この台本の M0：N = 8・12 の誤差 6.9886e-05・7.4687e-06（歪対称。傾き 5.52）、1.9779e-04・1.6046e-05（保存。6.19）", "値": 5.52, "式": 6.0,
                      "軸の値": {"格子": [8, 12], "形": ["歪対称", "保存"]}}},
    },
    "P4 時間 2 次（輸送を SDIRK2 の段の中に陰的に入れた形。拘束は時間に依らない）": {
        "線": "N = 12、ステップ数 8・16・32・64：半離散の厳密な解との差の比 3 つが、2 つの形とも [3.7, 4.3]",
        "見積もり": "#489 の 1 節（各段で射影する方式 ＝ 射影した常微分方程式に同じ方式）と、SDIRK2 の古典の次数 2。線形・自励。M0：N = 8 で 4.01・4.00",
        "感度": "S1 感度",
        "時刻": "t = T = 0.25、Δt = T ÷ ステップ数（厳密）",
        "退化": "該当しない",
        "床": 1000,
        "型": [TS],
        "軸": {"ステップ数": [8, 16, 32, 64], "形": ["歪対称", "保存"]},
        "最小": {TS: {"組": "この台本の M0：N = 8、ステップ数 4・8・16 の誤差 1.1146e-04・2.7770e-05・6.9370e-06（歪対称。比 4.01・4.00）、保存 4.02・4.00", "値": 4.0, "式": 4.0,
                      "軸の値": {"ステップ数": [4, 8, 16], "形": ["歪対称", "保存"]}}},
    },
    "P5 歪対称の形 + 定常の運ぶ場では、質量のノルムは、どの Δt でも増えない（ν = 0 でも）": {
        "線": "歪対称・自励、N = 8・12・16 × ν = 0・0.05 × CFL 0.5・5・50 × 乱数の初期値 3 つ、40 ステップ：ステップごとのノルムの比の最大 ≤ 1 + 1e-12",
        "見積もり": "半離散の作用素 `A_z = Zᵀ(νL − N_s)Z` は、対称な部分が 0 以下（N_s は反対称、L は対称・非正）。SDIRK2 の安定関数は A 安定："
                  "数域が左半平面に在る作用素では `‖R(Δt A)‖₂ ≤ 1`（von Neumann の不等式）。M0：比 − 1 は −4.1e-3〜+1.8e-15",
        "感度": "S1 感度",
        "時刻": "該当しない：力の無い 40 ステップ",
        "退化": "該当しない",
        "床": "該当しない：比 1 との差を読む行（線 1e-12 は丸めの 1e4 倍）",
        "型": [TS],
        "軸": {"格子": [8, 12, 16], "粘性": [0.0, 0.05], "CFL": [0.5, 5.0, 50.0]},
        "最小": {TS: {"組": "この台本の M0：N = 8・12、ν = 0・0.05、CFL 0.5・5：比 − 1 = −6.3e-4・−3.9e-3・−8.0e-4・1.8e-15、−6.2e-4・−4.1e-3・−4.0e-3・−3.8e-15", "値": 1.8e-15, "式": 0.0,
                      "軸の値": {"格子": [8, 12], "粘性": [0.0, 0.05], "CFL": [0.5, 5.0]}}},
    },
    "P6 保存の形 + CCD の面の値では、半離散の作用素が散逸的でない（ν = 0 で、ノルムが増える）": {
        "線": "保存の形・定常の運ぶ場・ν = 0：発散 0 の部分空間の上の、対称な部分の最大の固有値が、N = 12・16・24 で 0.5 a K（= 1.88）以上。"
              "SDIRK2・CFL 0.5・40 ステップの、ノルムの比の最大 − 1 が、N = 12・16 で 1e-3 以上",
        "見積もり": "補題 112-2（流束の差の形で、全ての場でエネルギーが保たれるのは 2 点の平均だけ）：CCD から導いた ι では、対称な部分が 0 でない。"
                  "M0：固有値 ±3.31（N = 8）・±4.79（N = 12）、比 − 1 = +3.15e-2・+1.24e-2（CFL 0.5）",
        "感度": "S1 感度",
        "時刻": "該当しない：作用素の固有値と、力の無い 40 ステップ",
        "退化": "該当しない",
        "床": 1000,
        "型": [TS],
        "軸": {"格子": [12, 16, 24]},
        "最小": {TS: {"組": "この台本の M0：N = 8・12 の、対称な部分の最大の固有値 3.3103・4.7937（÷ aK = 0.878・1.272）。CFL 0.5 の比 − 1 = 3.15e-2・1.24e-2", "値": 4.7937, "式": 1.88,
                      "軸の値": {"格子": [8, 12]}}},
    },
    "P7 運ぶ場が時間で変わると、歪対称の形でも、いまの SDIRK2 ではノルムが増えうる（エネルギーの恒等式どおりに）": {
        "線": "歪対称・非自励・ν = 0、N = 8・12 × CFL 0.5・5 × Ω Δt = 1・0.25：1 ステップのエネルギーの変化が、恒等式 "
              "`2Δt Σ b_i (Z_i, K_i) − Δt²(m₁₁‖K₁‖² + m₂₂‖K₂‖²)`（m₁₁ = (1 − γ)(3γ − 1) = −0.0858、m₂₂ = γ² = +0.0858）に、相対 1e-12 で一致。"
              "8 つの組のうち、ノルムの比の最大 − 1 が 1e-5 以上の組が、4 つ以上",
        "見積もり": "SDIRK2（γ = 1 − 1/√2）は代数的に安定でない（m₁₁ < 0）：時間で変わる（または非線形の）歪対称の作用素では、‖K₁‖ > ‖K₂‖ のステップでノルムが増える。"
                  "M0：比 − 1 = +1.33e-3・+1.64e-4・−1.18e-2・+3.55e-4（N = 8）、+1.48e-3・+6.81e-5・−2.04e-2・−9.81e-3（N = 12）：8 つのうち 5 つが 1e-5 以上",
        "感度": "S1 感度",
        "時刻": "該当しない：力の無い 40 ステップ",
        "退化": "該当しない",
        "床": "該当しない：恒等式の残差（丸め）と、比 1 との差を読む行",
        "型": [TV],
        "軸": {"格子": [8, 12], "CFL": [0.5, 5.0], "Ω Δt": [1.0, 0.25]},
        "最小": {TV: {"組": "この台本の M0：N = 8・12、CFL 0.5・5、Ω Δt = 1・0.25 の 8 つの組（恒等式の残差 ≤ 5.6e-16）", "値": 1.33e-3, "式": 1e-5,
                      "軸の値": {"格子": [8, 12], "CFL": [0.5, 5.0], "Ω Δt": [1.0, 0.25]}}},
    },
}


# ----------------------------------------------------------- 部品 -----------------------------------------------------------
def sym1d(n):
    from basilisk_cupy.discretization.ccd import ccd_matrices
    D1, D2 = ccd_matrices(n, 1.0, "periodic", "periodic")[:2]
    D1 = np.asarray(D1.todense() if hasattr(D1, "todense") else D1)
    D2 = np.asarray(D2.todense() if hasattr(D2, "todense") else D2)
    th = 2 * np.pi * np.fft.fftfreq(n)
    k1 = np.fft.fft(D1[:, 0]).imag
    k2 = -np.fft.fft(D2[:, 0]).real
    with np.errstate(divide="ignore", invalid="ignore"):
        t6 = 15.0 / 8.0 - (7.0 / 16.0) * k1 / np.tan(th / 2) - k2 / 32.0
    t6[0] = 1.0
    e = np.exp(1j * th)
    return {"th": th, "t6": t6, "d_vc": (e - 1.0) * n * t6, "d_cv": (1.0 - 1.0 / e) * n * t6,
            "i_c": (1.0 + e) * (0.5 - k2 / 64.0) + (5.0 / 32.0) * (1j * k1) * (1.0 - e), "L": -k2 * n * n}


def circ(sym):
    """記号（FFT の順）から、実の巡回の行列。"""
    n = sym.size
    c = np.fft.ifft(sym)
    assert np.abs(c.imag).max() <= 1e-9 * max(1.0, np.abs(c.real).max())
    a = np.arange(n)
    return c.real[(a[:, None] - a[None, :]) % n]


_OPS = {}


def ops(n):
    if n in _OPS:
        return _OPS[n]
    s = sym1d(n)
    I = np.eye(n)
    dvc, dcv, ic, L1 = circ(s["d_vc"]), circ(s["d_cv"]), circ(s["i_c"]), circ(s["L"] + 0j)
    iv = ic.T
    X = lambda A: np.kron(A, I)                                           # noqa: E731
    Y = lambda A: np.kron(I, A)                                           # noqa: E731
    O = {"n": n, "Dxvc": X(dvc), "Dxcv": X(dcv), "Ixc": X(ic), "Ixv": X(iv), "Dyvc": Y(dvc), "Dycv": Y(dcv), "Iyc": Y(ic), "Iyv": Y(iv),
         "Lap": X(L1) + Y(L1), "d1": (dvc, dcv, ic, iv), "sym": s}
    O["D"] = np.hstack([O["Dxvc"], O["Dyvc"]])
    O["Z"] = null_space(O["D"])
    _OPS[n] = O
    return O


def adv(O, F, form):
    """運ぶ場 F（2N² の列：u の点の値、v の点の値）の輸送の行列（2N² × 2N²）。form："c"・"a"・"s"。"""
    m = O["n"] ** 2
    Fu, Fv = F[:m], F[m:]
    fxc, fyn, fxn, fyc = O["Ixc"] @ Fu, O["Ixv"] @ Fv, O["Iyv"] @ Fu, O["Iyc"] @ Fv
    out = np.zeros((2 * m, 2 * m))
    if form in ("c", "s"):
        out[:m, :m] += O["Dxcv"] @ (fxc[:, None] * O["Ixc"]) + O["Dyvc"] @ (fyn[:, None] * O["Iyv"])
        out[m:, m:] += O["Dxvc"] @ (fxn[:, None] * O["Ixv"]) + O["Dycv"] @ (fyc[:, None] * O["Iyc"])
    if form in ("a", "s"):
        out[:m, :m] += O["Ixv"] @ (fxc[:, None] * O["Dxvc"]) + O["Iyc"] @ (fyn[:, None] * O["Dycv"])
        out[m:, m:] += O["Ixc"] @ (fxn[:, None] * O["Dxcv"]) + O["Iyv"] @ (fyc[:, None] * O["Dyvc"])
    return 0.5 * out if form == "s" else out


def lap2(O):
    m = O["n"] ** 2
    out = np.zeros((2 * m, 2 * m))
    out[:m, :m] = O["Lap"]
    out[m:, m:] = O["Lap"]
    return out


def pts(n):
    h = 1.0 / n
    i = np.arange(n) * h
    xu, yu = np.meshgrid(i, i + h / 2, indexing="ij")                    # u：(x_v, y_c)
    xv, yv = np.meshgrid(i + h / 2, i, indexing="ij")                    # v：(x_c, y_v)
    return xu, yu, xv, yv


def w_exact(n, amp=0.6, mean=(1.0, 0.5), ph=(0.7, 0.3)):
    """解析の運ぶ場（発散 0）：(U₀ + a sin(Kx + φ₁) cos(Ky + φ₂)、V₀ − a cos(Kx + φ₁) sin(Ky + φ₂))。点の値。"""
    xu, yu, xv, yv = pts(n)
    wu = mean[0] + amp * np.sin(KW * xu + ph[0]) * np.cos(KW * yu + ph[1])
    wv = mean[1] - amp * np.cos(KW * xv + ph[0]) * np.sin(KW * yv + ph[1])
    return np.concatenate([wu.ravel(), wv.ravel()])


def w_fun(x, y, amp=0.6, mean=(1.0, 0.5), ph=(0.7, 0.3)):
    return (mean[0] + amp * np.sin(KW * x + ph[0]) * np.cos(KW * y + ph[1]), mean[1] - amp * np.cos(KW * x + ph[0]) * np.sin(KW * y + ph[1]))


def u_exact(n, t):
    xu, yu, xv, yv = pts(n)
    e = math.exp(-t)
    return np.concatenate([(np.sin(KW * xu) * np.cos(KW * yu) * e).ravel(), (-np.cos(KW * xv) * np.sin(KW * yv) * e).ravel()])


def forcing0(n, nu=NU):
    """f = u_t + (w·∇)u − ν Δu（p = 0 と置いた製造解。t = 0 の値：時間の因子は e^{−t}）。点の値、解析の式。"""
    xu, yu, xv, yv = pts(n)
    wxu, wyu = w_fun(xu, yu)
    wxv, wyv = w_fun(xv, yv)
    su, cu, sv, cv = np.sin(KW * xu), np.cos(KW * xu), np.sin(KW * xv), np.cos(KW * xv)
    syu, cyu, syv, cyv = np.sin(KW * yu), np.cos(KW * yu), np.sin(KW * yv), np.cos(KW * yv)
    c = -1.0 + nu * 2 * KW * KW
    fu = c * su * cyu + wxu * (KW * cu * cyu) + wyu * (-KW * su * syu)
    fv = c * (-cv * syv) + wxv * (KW * sv * syv) + wyv * (-KW * cv * cyv)
    return np.concatenate([fu.ravel(), fv.ravel()])


def reduced(n, form, nu=NU):
    O = ops(n)
    Z = O["Z"]
    F = Z @ (Z.T @ w_exact(n))
    A = nu * lap2(O) - adv(O, F, form)
    return O, Z, Z.T @ A @ Z, F


def space_error(n, form):
    """半離散の式の、時間について厳密な解（行列の指数関数）の、t = T の誤差（両成分の最大。点の値）。"""
    O, Z, Az, F = reduced(n, form)
    g = Z.T @ forcing0(n)
    z0 = Z.T @ u_exact(n, 0.0)
    c = -np.linalg.solve(Az + np.eye(Az.shape[0]), g)
    zT = expm(Az * T_END) @ (z0 - c) + c * math.exp(-T_END)
    return float(np.abs(Z @ zT - u_exact(n, T_END)).max()), zT


def sdirk(Az_of_t, z, tau, steps, g_of_t=None, record=False):
    """SDIRK2（γ = 1 − 1/√2）。Az_of_t：時刻 → 行列（自励なら定数を返す関数）。record：ステップごとのノルムの比の最大と、エネルギーの恒等式の残差の最大。"""
    m = z.size
    I = np.eye(m)
    t = 0.0
    rmax, imax = 0.0, 0.0
    for _ in range(steps):
        A1, A2 = Az_of_t(t + GAM * tau), Az_of_t(t + tau)
        g1 = g_of_t(t + GAM * tau) if g_of_t else 0.0
        g2 = g_of_t(t + tau) if g_of_t else 0.0
        Z1 = np.linalg.solve(I - GAM * tau * A1, z + GAM * tau * g1)
        K1 = (Z1 - z) / (GAM * tau)
        Z2 = np.linalg.solve(I - GAM * tau * A2, z + (1 - GAM) * tau * K1 + GAM * tau * g2)
        if record:
            K2 = (Z2 - z - (1 - GAM) * tau * K1) / (GAM * tau)
            e0, e1 = float(z @ z), float(Z2 @ Z2)
            rmax = max(rmax, math.sqrt(e1 / e0))
            m11 = (1 - GAM) * (3 * GAM - 1)
            pred = 2 * tau * ((1 - GAM) * float(Z1 @ K1) + GAM * float(Z2 @ K2)) - tau * tau * (m11 * float(K1 @ K1) + GAM * GAM * float(K2 @ K2))
            imax = max(imax, abs((e1 - e0) - pred) / e0)
        z = Z2
        t += tau
    return (z, rmax, imax) if record else z


def time_error(n, form, steps):
    O, Z, Az, F = reduced(n, form)
    g = Z.T @ forcing0(n)
    z0 = Z.T @ u_exact(n, 0.0)
    zT = space_error(n, form)[1]
    z = sdirk(lambda t: Az, z0, T_END / steps, steps, lambda t: g * math.exp(-t))
    return float(np.abs(Z @ (z - zT)).max())


def slope(e1, e2, n1, n2):
    return math.log(e1 / e2) / math.log(n2 / n1)


def rand_fields(n, seed):
    rng = np.random.default_rng(seed)
    O = ops(n)
    q = rng.standard_normal(2 * n * n)
    Fr = rng.standard_normal(2 * n * n)
    return O, q, O["Z"] @ (O["Z"].T @ Fr), Fr


def cons_growth(n):
    """保存の形の、発散 0 の部分空間の上の、対称な部分 −(N_c + N_cᵀ)/2 の最大の固有値（ν = 0 の時の、ノルムの成長の率の上限）。÷ max|∇w| の大きさ（a K）。"""
    O, Z, Az, F = reduced(n, "c", nu=0.0)
    ev = np.linalg.eigvalsh((Az + Az.T) / 2)
    return float(ev.max()), float(ev.min())


def norm_ratio_auto(n, form, nu, cfl, steps=40, seed=3):
    O, Z, Az, F = reduced(n, form, nu=nu)
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(Az.shape[0])
    z /= np.linalg.norm(z)
    tau = cfl / (n * np.abs(F).max())
    return sdirk(lambda t: Az, z, tau, steps, record=True)[1:]


def norm_ratio_tv(n, form, cfl, om, steps=40, seed=3, nu=0.0, total=False):
    """時間で変わる運ぶ場 F(t) = F₀ + cos(Ω t) F₁（どちらも射影した場）。返す：ノルムの比の最大、恒等式の残差の最大（total：終わりのノルム ÷ 始めのノルム）。"""
    O = ops(n)
    Z = O["Z"]
    F0 = Z @ (Z.T @ w_exact(n))
    F1 = Z @ (Z.T @ w_exact(n, amp=1.0, mean=(0.0, 0.0), ph=(2.1, 1.3)))
    A0, A1 = Z.T @ (nu * lap2(O) - adv(O, F0, form)) @ Z, -Z.T @ adv(O, F1, form) @ Z
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(A0.shape[0])
    z /= np.linalg.norm(z)
    tau = cfl / (n * (np.abs(F0).max() + np.abs(F1).max()))
    out = sdirk(lambda t: A0 + math.cos(om * t / tau) * A1, z, tau, steps, record=True)
    return float(np.linalg.norm(out[0])) if total else out[1:]


# ----------------------------------------------------------- 道具の行 -----------------------------------------------------------
def tools():
    ok = {}
    s = sym1d(64)
    th = s["th"][1:5]
    ex = (th / 2) / np.sin(th / 2)
    r6 = ((s["d_vc"][1:5] / ((np.exp(1j * th) - 1.0) * 64)).real - ex) / ex / th ** 6
    dvc, dcv, ic, iv = ops(12)["d1"]
    adj = max(float(np.abs(dcv + dvc.T).max()), float(np.abs(iv - ic.T).max()))
    ei = np.abs(s["i_c"][1:5] / np.exp(1j * th / 2) - 1.0)
    si = math.log(ei[3] / ei[1]) / math.log(2.0)
    ok["T1"] = bool(np.all((r6 >= 8.9e-5) & (r6 <= 9.2e-5))) and adj <= 1e-12 * 144 and abs(si - 6.0) <= 0.3
    print("(T1) δ：T₆ の相対の誤差 ÷ θ⁶ = %s。随伴の外れ %.1e。ι の相対の誤差 %s（m = 1〜4）、傾き %.2f  %s"
          % ("・".join("%.3e" % v for v in r6), adj, "・".join("%.2e" % v for v in ei), si, "当たり" if ok["T1"] else "外れ"))
    O = ops(12)
    U = np.concatenate([np.full(144, 1.0), np.full(144, 0.5)])
    Nc, Na, Ns = adv(O, U, "c"), adv(O, U, "a"), adv(O, U, "s")
    d2 = max(float(np.abs(Nc - Na).max()), float(np.abs(Nc - Ns).max())) / float(np.abs(Nc).max())
    ok["T2"] = d2 <= 1e-10
    print("(T2) 一様な運ぶ速度：3 つの形の差の最大 ÷ 作用素の大きさ %.1e  %s" % (d2, "当たり" if ok["T2"] else "外れ"))
    n = 8
    O8 = ops(n)
    Z = O8["Z"]
    Az = Z.T @ (NU * lap2(O8)) @ Z
    lam, V = np.linalg.eigh((Az + Az.T) / 2)
    z0 = V[:, 0]
    tau = 0.01
    z1 = sdirk(lambda t: Az, z0, tau, 1)
    zz = lam[0] * tau
    R = (1 + (1 - 2 * GAM) * zz) / (1 - GAM * zz) ** 2
    d3 = abs(float(z1 @ z0) - R)
    ok["T3"] = d3 <= 1e-12
    print("(T3) 粘性だけ・固有の向き：1 ステップの増幅 %.12f、安定関数 R(z) = %.12f（z = %.4f）、差 %.1e  %s" % (float(z1 @ z0), R, zz, d3, "当たり" if ok["T3"] else "外れ"))
    O, q, Fp, Fr = rand_fields(12, 1)
    Nc = adv(O, Fp, "c")
    s1 = abs(float(q @ Nc @ q)) / (float(q @ q) * np.abs(Fp).max() * 12)
    ok["S1 感度"] = s1 >= 1e-3
    print("(S1 感度) 保存の形・乱数の場：|qᵀ N_c q| ÷ (‖q‖² ‖F‖_∞/h) = %.3e（線 ≥ 1e-3）  %s" % (s1, "当たり" if ok["S1 感度"] else "外れ"))
    m0()
    ok["M0"] = True
    return ok


def m0():
    for form in ("s", "c"):
        e = {n: space_error(n, form)[0] for n in (8, 12)}
        print("(M0) (S・%s) 空間の誤差（時間について厳密）N = 8・12：%.4e・%.4e（傾き %.2f）" % (form, e[8], e[12], slope(e[8], e[12], 8, 12)))
        te = [time_error(8, form, s) for s in (4, 8, 16)]
        print("(M0) (S・%s) 時間の誤差 N = 8、ステップ数 4・8・16：%.4e・%.4e・%.4e（比 %.2f・%.2f）" % (form, te[0], te[1], te[2], te[0] / te[1], te[1] / te[2]))
    for n in (8, 12):
        gmax, gmin = cons_growth(n)
        O, Z, Azs, F = reduced(n, "s", nu=0.0)
        print("(M0) N = %d：保存の形の対称な部分の固有値 %.4e〜%.4e（÷ aK = %.3f）。歪対称の形の対称な部分の最大の成分 %.1e。‖N‖₂ = %.2f"
              % (n, gmin, gmax, gmax / (0.6 * KW), float(np.abs(Azs + Azs.T).max()), float(np.linalg.norm(Azs, 2))))
    for n in (8, 12):
        for form in ("s", "c"):
            for nu in (0.0, NU):
                r = [norm_ratio_auto(n, form, nu, cfl)[0] for cfl in (0.5, 5.0)]
                print("(M0) (S・%s) 自励・N = %d・ν = %.2f：ステップごとのノルムの比の最大 − 1（CFL 0.5・5）：%.2e・%.2e" % (form, n, nu, r[0] - 1, r[1] - 1))
        for cfl in (0.5, 5.0):
            for om in (1.0, 0.25):
                r, idn = norm_ratio_tv(n, "s", cfl, om=om)
                print("(M0) (V・s) 非自励・N = %d・ν = 0・CFL %.1f・Ω Δt = %.2f：ノルムの比の最大 − 1 = %.2e、エネルギーの恒等式の残差 %.1e" % (n, cfl, om, r - 1, idn))


# ----------------------------------------------------------- 読む行 -----------------------------------------------------------
def main():
    res = {}
    key = lambda p: [k for k in PRED if k.startswith(p)][0]                # noqa: E731
    h1 = h2 = True
    for n in (8, 12):
        O, q, Fp, Fr = rand_fields(n, 10 + n)
        m = n * n
        for nm, F in (("射影した場", Fp), ("射影していない場", Fr)):
            Ns, Nc, Na = adv(O, F, "s"), adv(O, F, "c"), adv(O, F, "a")
            nrm = float(np.linalg.norm(Ns, 2))
            e = abs(float(q @ Ns @ q)) / (float(q @ q) * nrm)
            t = float(np.abs(Nc.T + Na).max()) / float(np.abs(Nc).max())
            h1 = h1 and e <= 1e-12 and t <= 1e-12
            ms = max(abs(float((Ns @ q)[:m].sum())), abs(float((Ns @ q)[m:].sum()))) / (np.linalg.norm(q) * nrm)
            mc = max(abs(float((Nc @ q)[:m].sum())), abs(float((Nc @ q)[m:].sum()))) / (np.linalg.norm(q) * nrm)
            good = (ms <= 1e-11) if nm == "射影した場" else (ms >= 1e-6)
            h2 = h2 and good and mc <= 1e-11
            print("P1・P2：N = %d・%s：|qᵀN_s q| %.1e、`N_cᵀ + N_a` %.1e、運動量の総量の変化 歪対称 %.1e・保存の形 %.1e" % (n, nm, e, t, ms, mc))
    print("P1  %s" % ("当たり" if h1 else "外れ"))
    print("P2  %s" % ("当たり" if h2 else "外れ"))
    res[key("P1")] = h1
    res[key("P2")] = h2
    hit = True
    for form, nm in (("s", "歪対称"), ("c", "保存")):
        e = [space_error(n, form)[0] for n in (16, 24, 32)]
        sl = [slope(e[0], e[1], 16, 24), slope(e[1], e[2], 24, 32)]
        good = min(e) >= 1e-12 and all(5.4 <= v <= 6.6 for v in sl)
        hit = hit and good
        print("P3：%s：空間の誤差 %s（N = 16・24・32）、傾き %.3f・%.3f" % (nm, "・".join("%.4e" % v for v in e), sl[0], sl[1]))
    print("P3  %s" % ("当たり" if hit else "外れ"))
    res[key("P3")] = hit
    hit = True
    for form, nm in (("s", "歪対称"), ("c", "保存")):
        te = [time_error(12, form, st) for st in (8, 16, 32, 64)]
        rt = [te[i] / te[i + 1] for i in range(3)]
        hit = hit and all(3.7 <= v <= 4.3 for v in rt)
        print("P4：%s：時間の誤差 %s（N = 12、ステップ数 8・16・32・64）、比 %s" % (nm, "・".join("%.4e" % v for v in te), "・".join("%.3f" % v for v in rt)))
    print("P4  %s" % ("当たり" if hit else "外れ"))
    res[key("P4")] = hit
    worst = -1.0
    for n in (8, 12, 16):
        for nu in (0.0, NU):
            for cfl in (0.5, 5.0, 50.0):
                for seed in (3, 4, 5):
                    worst = max(worst, norm_ratio_auto(n, "s", nu, cfl, seed=seed)[0] - 1.0)
    hit = worst <= 1e-12
    print("P5：歪対称・自励：54 組の、ノルムの比の最大 − 1 の最大 %.2e  %s" % (worst, "当たり" if hit else "外れ"))
    res[key("P5")] = hit
    ev = {n: cons_growth(n)[0] for n in (12, 16, 24)}
    gr = {n: norm_ratio_auto(n, "c", 0.0, 0.5)[0] - 1.0 for n in (12, 16)}
    hit = all(v >= 0.5 * 0.6 * KW for v in ev.values()) and all(v >= 1e-3 for v in gr.values())
    print("P6：保存の形・ν = 0：対称な部分の最大の固有値 %s（N = 12・16・24。÷ aK = %s）、CFL 0.5 の比 − 1 = %s（N = 12・16）  %s"
          % ("・".join("%.4f" % ev[n] for n in (12, 16, 24)), "・".join("%.3f" % (ev[n] / (0.6 * KW)) for n in (12, 16, 24)),
             "・".join("%.3e" % gr[n] for n in (12, 16)), "当たり" if hit else "外れ"))
    res[key("P6")] = hit
    cnt, imax = 0, 0.0
    for n in (8, 12):
        for cfl in (0.5, 5.0):
            for om in (1.0, 0.25):
                r, idn = norm_ratio_tv(n, "s", cfl, om)
                imax = max(imax, idn)
                cnt += int(r - 1.0 >= 1e-5)
                print("    非自励 N = %d・CFL %.1f・Ω Δt = %.2f：比 − 1 = %+.3e、恒等式の残差 %.1e" % (n, cfl, om, r - 1.0, idn))
    hit = imax <= 1e-12 and cnt >= 4
    print("P7：恒等式の残差の最大 %.1e、増える組 %d／8  %s" % (imax, cnt, "当たり" if hit else "外れ"))
    res[key("P7")] = hit
    return res


# ----------------------------------------------------------- 測るだけの行（見込みは無い） -----------------------------------------------------------
def measure_extra():
    """(a) 非自励・歪対称・ν = 0 の、ノルムの成長の Ω Δt への依り方（CFL 0.5、N = 12）と、長い時間（400 ステップ）の合計。
    (b) 同じ組に粘性 ν = 0.05 を入れた時。(c) 保存の形に粘性を入れた時の、半離散の作用素の対称な部分の最大の固有値（N = 12・16・24）。
    (d) 運ぶ場を 1 ステップ遅らせた時（凍結）の、時間の誤差の比（線形の問題なので、ここでは「運ぶ場の時刻を t_n に取る」形）。"""
    n = 12
    for om in (1.0, 0.5, 0.25, 0.125):
        r = norm_ratio_tv(n, "s", 0.5, om)[0] - 1.0
        tot = norm_ratio_tv(n, "s", 0.5, om, steps=400, total=True)
        rv = norm_ratio_tv(n, "s", 0.5, om, nu=NU)[0] - 1.0
        print("(a)(b) 非自励・歪対称・N = 12・CFL 0.5・Ω Δt = %.3f：ν = 0 の比の最大 − 1 = %+.3e、400 ステップ後のノルム ÷ 始め = %.6f。ν = 0.05 の比の最大 − 1 = %+.3e" % (om, r, tot, rv))
    for nn in (12, 16, 24):
        O, Z, Az, F = reduced(nn, "c", nu=NU)
        ev = np.linalg.eigvalsh((Az + Az.T) / 2)
        O, Z, Azs, F = reduced(nn, "s", nu=NU)
        evs = np.linalg.eigvalsh((Azs + Azs.T) / 2)
        print("(c) N = %d・ν = 0.05：対称な部分の最大の固有値 保存の形 %+.4e、歪対称の形 %+.4e（一様な流れのモードの 0 を含む）" % (nn, ev.max(), evs.max()))
    # (d) 運ぶ場の時刻を、段の時刻でなく、ステップの始めに取る（時間で変わる運ぶ場、力なし、ν = 0.05）：細かい刻みの解との差の比
    O = ops(n)
    Z = O["Z"]
    F0 = Z @ (Z.T @ w_exact(n))
    F1 = Z @ (Z.T @ w_exact(n, amp=1.0, mean=(0.0, 0.0), ph=(2.1, 1.3)))
    A0, A1 = Z.T @ (NU * lap2(O) - adv(O, F0, "s")) @ Z, -Z.T @ adv(O, F1, "s") @ Z
    z0 = Z.T @ u_exact(n, 0.0)
    Om = 20.0

    def run(steps, frozen):
        tau = T_END / steps
        A = (lambda t: A0 + math.cos(Om * (math.floor(t / tau - 1e-9) * tau)) * A1) if frozen else (lambda t: A0 + math.cos(Om * t) * A1)
        return sdirk(A, z0, tau, steps)
    ref = run(2048, False)
    for frozen in (False, True):
        e = [float(np.abs(Z @ (run(st, frozen) - ref)).max()) for st in (16, 32, 64, 128)]
        print("(d) 運ぶ場の時刻＝%s：誤差 %s（ステップ数 16・32・64・128）、比 %s"
              % ("ステップの始め（凍結）" if frozen else "段の時刻", "・".join("%.3e" % v for v in e), "・".join("%.2f" % (e[i] / e[i + 1]) for i in range(3))))


if __name__ == "__main__":
    entry9(tools, main, {"extra": measure_extra}, PRED, TOOLS, __file__)
