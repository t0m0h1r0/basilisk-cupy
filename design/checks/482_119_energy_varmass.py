"""#482 順 119（B 7458357375 の 3。行：G2・G7）：時間で変わる質量（密度）の下での、離散のエネルギーの式。#518 の 83 節。門つき（`_template.entry9`）。
模型（**二相の流れではない。構造だけを見る小さい模型**。12 個の制御体積の輪。空間の方式は入らない：CCD・CD に依らない代数）：
  質量 `m′ = −Δ𝓕(t)`（面の質量の流束 𝓕_f(t) > 0 は与える）。運動量 `d(m u)/dt = −Δ(𝓕 ĉ(u)) − ν K u − Dᵀ p`、拘束 `D u = 0`。
  **質量と運動量は、同じ流束 𝓕 で運ぶ**。運ぶ値 `ĉ_f = ½(u_L + u_R) − ½θ(u_R − u_L)`（θ = 0：両側の平均、θ = 1：提供側。𝓕 > 0）。K：輪のラプラシアン（K 1 = 0）。D：3 × 12（D 1 = 0）。
  質量の模型 2 つ：「滑らか」（𝓕 = 1 + 0.5 sin）。「帯」（重い相の帯 [3 + t, 7 + t] が速さ 1 で動く。軽い相の密度 1、重い相の密度 r。𝓕 は時間について階段、質量は折れ線：
  Y7 の配置〔36 節〕の 1 次元の写し。t = 0・1 で、縁が面の上）。
変数の取り方（83.1 節。**時間の方式を、どの変数に当てるか**。どれも、段ごとに拘束 `D U_i = 0` を課し、終わりに、終わりの質量の内積で直交に射影する）
  **g の形**：`s = √m`、`g = s u`。`g′ = A g − Cᵀ p`、`C g = 0`、`A = s⁻¹ [L(𝓕) − ν K] s⁻¹`、`C = D s⁻¹`、`L(𝓕) u = −Δ(𝓕 ĉ(u)) + ½ u Δ𝓕`（θ = 0 で反対称、θ = 1 で「反対称 − 半正定値」）。
          エネルギー `½‖g‖² = ½ Σ m u²`、運動量 `sᵀg`。段の質量の取り方 2 つ：「厳密」（`S_i = √m(t_n + c_i Δt)`）、「RK」（`s′ = −Δ𝓕/(2s)` に、同じ Runge–Kutta）。
  **u の形**：`m u′ = −Δ(𝓕 ĉ) + u Δ𝓕 − ν K u − Dᵀ p`（質量は段の時刻の厳密な値：順 118 の形）。
  **q の形**：`q = m u`、`q′ = −Δ(𝓕 ĉ(q/m)) − ν K (q/m) − Dᵀ p`（保存の形。質量は段の時刻の厳密な値）。
  ステップの写像は線形：行列 Φ にして、**質量のノルムでの作用素のノルム `‖W₁ Φ W₀⁻¹ Π₀‖₂`**（W：その変数を g に直す対角、Π₀：始めの拘束の零空間への直交の射影）＝ 全ての始めの値についてのエネルギーの比の最大の平方根。
分けた形（P1c の型。**36.1 節 (iii) の式〔非粘性・力なし〕を、この模型の作用素で組んだ物**：`L = P₂ T (I − (Δt/2)(I − P₀) A₀)`。
  `A₀ = M₀⁻¹[−Δ(𝓕 ĉ) + u Δ𝓕]`（試作の `advect_rate3` の式の形：古い質量で割る。𝓕 はステップの始めの直後の値）、`P₀`・`P₂`：古い・新しい質量での直交の射影、
  `T`：#507 の形の輸送（√質量の重みの時間平均 ＝ g の形の中点則で圧力なし。流束はステップの時間平均：質量は厳密に `m₀ → m₂`）。素の形：`P₂ T`。
  **T は、作り方から質量のノルムで増やさない（道具の行 T4）。試作の提供側の輸送が持つ、勾配との交換の恒等式〔補題 78-1〕は、この模型の T には無い：K-A の側の状況の写し。**）
時間の方式：81 節の係数の表（`482_117_time_method.py` の TAB）：S-a・S-b・MID・G2・R2A・L3C。
道具の行（`--tools`）
  (T1) 作用素の既知の答え：θ = 0 で `L + Lᵀ` の最大の成分 ≤ 1e-13。θ = 1 で `−(L + Lᵀ)/2` の最小の固有値 ≥ −1e-13。`1ᵀ[L u − ½ u Δ𝓕] = 0`。D 1 = 0、K 1 = 0。
  (T2) 質量の既知の答え：(a) 帯の質量 `m₀ − Δ∫𝓕` が、帯と制御体積の重なりの長さから直に作った質量と 1e-9 × r 以内（r = 1e3・1e6、t を 9 点）。
       (b) 「RK」の取り方の恒等式：1 ステップの `s₁² − [s₀² − Δt Σ b_i Δ𝓕_i] + Δt² Σ M_ij S′_i S′_j` の最大 ≤ 1e-13（L3C・S-a・G2。M = diag(b)A + Aᵀdiag(b) − b bᵀ）。
  (T3) 質量が一定（𝓕 を場所に依らない定数に）の時、3 つの変数の形の S-a が同じ解（差 ≤ 1e-11。16 ステップ）。
  (T4) 分けた形の部品：T が一様な場を一様に運ぶ（`T 1 = 1`：1e-9 以内）、運動量を保つ（`1ᵀ M₂ T = 1ᵀ M₀`：相対 1e-9 以内）、質量のノルムで増やさない（`‖S₂ T S₀⁻¹‖₂ ≤ 1 + 1e-9`）。帯・r = 1e3・1e6・4 ステップ。
  (S1 感度) 物差しが増えを見る：陽的 Euler を g の形に当てると、滑らか・ν = 0・θ = 0・64 ステップで、ステップのノルムの最大 − 1 ≥ 1e-6（既知の違反）。
  (S2 感度) 運動量の物差しが違反を見る：u の形・S-b・滑らか・16 ステップで、運動量の残りの最大 ≥ 1e-6（u の形は保存の形でない：既知の違反）。
  (M0) 最小の組（印字）：下の `m0_print`。

見込み：下の PRED。**段 1（1f3cd1c）は、定理の見込み E1 だけ。段 2（このコミット）で、M0 の印字を見た後に、E2〜E6 を足して固定した。**

実行の記録
  2026-12-06 段 1（1f3cd1c）`--tools`：7 行とも当たり。T1 0・3.8e-16・2.8e-17・1.4e-15。T2 (a) 0、(b) 7.8e-16、質量の最小 0.508。T3 5.0e-15。T4 5.7e-14・3.5e-16・+4.4e-16。
    S1 +1.829e-04。S2 2.595e-06。M0 の数は 83 節の表。
  2026-12-06 段 2（2103406）`--read`：見込み 6 本、外れ 0 本。E1 +6.66e-16（80 組）。E2 +6.66e-16（160 組）。E3 5.9e-16・5.4e-16。
    E4 +4.453e-04〜+6.241e-03（密度比 1e3 の 0.915〜1.042 倍）。E5 3.133〜3.159 倍（u・S-b・4 ステップ：12.12 → 38.25）。
    E6 θ = 0：149.8 → 1501（10.018 倍）、k = 1〜3 の最大 1.002066、素の形 +4.4e-16、‖K_g‖ 0.5305 → 0.5342。θ = 1：43.99 → 437.9（9.954 倍）、‖K_g‖ 0.1598 → 0.1596。
    E3 の（記録）の行の値は、発散 0 に限らない汎関数のノルム：保存の余りとして読むのは、M0 の「運動量の残り」の欄（発散 0 の上）。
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
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry9  # noqa: E402

_spec = importlib.util.spec_from_file_location("p117", os.path.join(_here, "482_117_time_method.py"))
P117 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P117)
TAB = dict(P117.TAB)
TAB["EE"] = (np.array([[0.0]]), np.array([1.0]))             # 陽的 Euler（感度の行だけ）
NC, MC, T_END = 12, 3, 1.0
TG, TU, TQ, TS = "g の形（√質量 × 速度に方式を当てる）", "u の形（速度に方式を当てる）", "q の形（運動量に方式を当てる）", "分けた形（P1c の型の模型）"
FORM = {TG: "g", TU: "u", TQ: "q"}

TOOLS = {
    "T1": {"長さ": "該当しない：12 × 12 の行列の代数"},
    "T2": {"長さ": "(a) t を 9 点。(b) 1 ステップ（Δt = 1/8）"},
    "T3": {"長さ": "ステップ数 16"},
    "T4": {"長さ": "ステップ数 4"},
    "S1 感度": {"長さ": "ステップ数 64"},
    "S2 感度": {"長さ": "ステップ数 16"},
    "M0": {"長さ": "ステップ数 4・8・16・32（印字だけ）"},
}

PRED = {
    "E1 g の形では、代数的に安定な方式は、質量が時間で変わっても（滑らか）、エネルギー ½Σ m u² を増やさない": {
        "線": "g の形・滑らかな質量、S-b・L3C・R2A・MID・G2 × 段の質量の取り方（厳密・RK）× ν = 0・0.05 × θ = 0・1 × ステップ数 8・32："
              "全てのステップで、ステップのノルム ≤ 1 + 1e-12",
        "見積もり": "g の形は、時間に依らない内積の中の式（83.1 節）：`(G_i, K_i) = (G_i, A_i G_i) ≤ 0`（段の拘束 `C_i G_i = 0` で圧力は仕事をしない。`A_i` の対称の部分は、段の質量 S_i > 0 と段の流束 𝓕_i ≥ 0 が何であっても ≤ 0）。"
                  "代数的な安定のエネルギーの恒等式（81 節）と、終わりの直交の射影（ノルムを増やさない）",
        "感度": "S1 感度",
        "時刻": "t = 0〜T = 1 の全てのステップ（Δt = T ÷ ステップ数）",
        "退化": "質量の最小が 0.05 以下の組は読まない（道具の行 T2 で見る）",
        "床": "該当しない：1 との差を読む行（丸めは 1e-15 の程度）",
        "型": [TG],
        "軸": {"方式": ["S-b", "L3C", "R2A", "MID", "G2"], "段の質量": ["厳密", "RK"], "粘性": [0.0, 0.05], "θ": [0.0, 1.0], "ステップ数": [8, 32]},
        "最小": {TG: "該当しない：見積もりではなく、定理（83.2 節の補題 119-1）。読む行そのものが最小の組"},
    },
    "E2 同じ定理は、帯（質量が時間で折れる・流束が跳ぶ）でも、密度比に依らず成り立つ": {
        "線": "g の形・帯、S-b・L3C・R2A・MID・G2 × 密度比 1e3・1e6 × 帯の位置（縁が面の上から始まる・0.37 ずらす）× ν = 0・0.05 × θ = 0・1 × ステップ数 4・16："
              "全てのステップで、ステップのノルム ≤ 1 + 1e-9",
        "見積もり": "補題 119-1 は、段の質量・段の流束の滑らかさも、密度比も使わない（段ごとに S_i > 0・𝓕_i ≥ 0 だけ）",
        "感度": "S1 感度",
        "時刻": "t = 0〜T = 1 の全てのステップ（帯は 1 セル進む）",
        "退化": "無い（質量 ≥ 1）。許しの幅 1e-9 は、最も厳しい密度比 1e6 の丸め（M0：7e-16）の 1e6 倍、最も小さい既知の違反（M0 の S-a：4.4e-4）の 1/4e5",
        "床": "該当しない：1 との差を読む行",
        "型": [TG],
        "軸": {"方式": ["S-b", "L3C", "R2A", "MID", "G2"], "密度比": [1e3, 1e6], "帯の位置": [0.0, 0.37], "粘性": [0.0, 0.05], "θ": [0.0, 1.0], "ステップ数": [4, 16]},
        "最小": {TG: "該当しない：見積もりではなく、定理（補題 119-1）。読む行そのものが最小の組"},
    },
    "E3 「RK」の取り方では、運動量の変化は −Δt² Σ M_ij S′_i·K_j に等しい（M = 0 の方式〔MID・G2〕は厳密に保つ）": {
        "線": "g の形・滑らか・段の質量「RK」、S-a・S-b・L3C・MID・G2 × ν = 0・0.05 × θ = 0・1 × ステップ数 8・32：全てのステップで、"
              "`‖s₁ᵀΦ − s₀ᵀ + Δt² Σ M_ij S′_iᵀ K_j‖ ÷ ‖s₀‖ ≤ 1e-12`。MID・G2 は `‖s₁ᵀΦ − s₀ᵀ‖ ÷ ‖s₀‖ ≤ 1e-12`",
        "見積もり": "`sᵀg` は (s, g) の双 1 次の量で、`s′ᵀg + sᵀg′ = 0` が全ての (s, g, p) で成り立つ（D 1 = 0・K 1 = 0・流束の形）。Runge–Kutta の 2 次の量の恒等式（83.3 節の補題 119-2）",
        "感度": "S2 感度",
        "時刻": "t = 0〜T = 1 の全てのステップ",
        "退化": "無い",
        "床": "該当しない：恒等式の残りを読む行",
        "型": [TG],
        "軸": {"方式": ["S-a", "S-b", "L3C", "MID", "G2"], "粘性": [0.0, 0.05], "θ": [0.0, 1.0], "ステップ数": [8, 32]},
        "最小": {TG: "該当しない：恒等式（補題 119-2）。読む行そのものが最小の組"},
    },
    "E4 いまの形（S-a：代数的に安定でない）は、g の形でも帯で 1 を超えるが、超える分は密度比に依らない": {
        "線": "g の形・帯（縁が面の上から始まる）・S-a・ν = 0、密度比 1e4・1e5 × θ = 0・1 × ステップ数 4・16：ステップのノルムの最大 − 1 が、"
              "(i) 正で 1e-2 以下、(ii) 同じ θ・ステップ数の密度比 1e3 の値の [0.8, 1.25] 倍",
        "見積もり": "S-a の余りは `Δt² μ (‖K₁‖² − ‖K₂‖²)` の型（81 節の補題 117-1）で、`Δt K_i` は `‖g‖` の定数倍で抑えられる（陰的な段：密度比に依らない）。"
                  "M0：密度比 1e6 ÷ 1e3 の比は 1.011・1.04・0.90・0.905",
        "感度": "S1 感度",
        "時刻": "t = 0〜T = 1 の全てのステップ",
        "退化": "無い",
        "床": "該当しない：読む量（4e-4〜6e-3）は、丸め（1e-15）の 1e11 倍以上",
        "型": [TG],
        "軸": {"密度比": [1e4, 1e5], "θ": [0.0, 1.0], "ステップ数": [4, 16]},
        "最小": {TG: {"組": "M0：帯・g・S-a・ν = 0、密度比 1e3 と 1e6、θ = 0・1、4・16 ステップ（道具の行の印字）", "値": 1.011, "式": 1.0,
                      "軸の値": {"密度比": [1e3, 1e6], "θ": [0.0, 1.0], "ステップ数": [4, 16]}}},
    },
    "E5 速度・運動量に方式を当てる形（u・q の形）は、両側の平均の運ぶ値（θ = 0）の帯で、ステップのノルムが密度比の平方根で大きくなる": {
        "線": "u の形・q の形 × S-b・MID、帯（縁が面の上から始まる）・ν = 0・θ = 0、ステップ数 4・16：ステップのノルムの最大の、密度比 1e5 ÷ 1e4 が [2.6, 3.6]。"
              "密度比 1e4 の値は 1 より大きい",
        "見積もり": "M0：密度比 1e3 → 1e6 で、ノルムは 30〜31 倍（1 桁あたり 3.07〜3.15。√10 = 3.16）。式としては導いていない：見えた比を、間の密度比に当てる",
        "感度": "S1 感度",
        "時刻": "t = 0〜T = 1 の全てのステップ",
        "退化": "無い",
        "床": "該当しない：読む量（ノルム 1 以上）は、丸めの 1e15 倍",
        "型": [TU, TQ],
        "軸": {"方式": ["S-b", "MID"], "密度比": [1e4, 1e5], "ステップ数": [4, 16]},
        "最小": {TU: {"組": "M0：帯・u・S-b と MID・θ = 0・ν = 0、密度比 1e3 と 1e6、4・16 ステップ（1 桁あたりの比 = (ノルムの比)^(1/3)。S-b・4 ステップ）", "値": 3.137, "式": 3.162,
                      "軸の値": {"方式": ["S-b", "MID"], "密度比": [1e3, 1e6], "ステップ数": [4, 16]}},
                 TQ: {"組": "M0：帯・q・S-b と MID・θ = 0・ν = 0、密度比 1e3 と 1e6、4・16 ステップ（同じ。S-b・4 ステップ）", "値": 3.144, "式": 3.162,
                      "軸の値": {"方式": ["S-b", "MID"], "密度比": [1e3, 1e6], "ステップ数": [4, 16]}}},
    },
    "E6 分けた形（P1c の型：36.1 節 (iii) の式）は、同じ質量・同じ流束・増やさない輸送でも、縁が面の上のステップで、ノルムが密度比に比例する": {
        "線": "分けた形・帯（縁が面の上から始まる）・4 ステップ、θ = 0・1：(i) k = 0 の P1c の型のノルムの、密度比 1e5 ÷ 1e4 が [9, 11]。(ii) k = 1〜3 のノルムは、密度比 1e4・1e5 とも 1.01 以下。"
              "(iii) 素の形 `P₂T` は、全ての k で 1 + 1e-9 以下。(iv) `‖K_g‖`（k = 0）の、密度比 1e5 ÷ 1e4 が [0.9, 1.1]",
        "見積もり": "`L = P₂T − K_g G`、`‖G₀‖ ∝ r`（古い軽い質量で割った、重い相の流束）、`K_g = P₂T(I − P₀)` は密度比に依らない（41 節と同じ形）。"
                  "M0：密度比 1e3 → 1e4 で 9.72 倍（θ = 0）・9.69 倍（θ = 1）、1e4 → 1e6 で 1 桁あたり 10.02・9.97",
        "感度": "S1 感度",
        "時刻": "ステップ k = 0〜3（Δt = 1/4：4 ステップで帯が 1 セル進む。36 節の Y7 と同じ割合）",
        "退化": "無い",
        "床": "該当しない：読む量（ノルム 1 以上）は、丸めの 1e15 倍",
        "型": [TS],
        "軸": {"密度比": [1e4, 1e5], "θ": [0.0, 1.0]},
        "最小": {TS: {"組": "M0：分けた形・帯・4 ステップ、密度比 1e1〜1e6 の 5 点、θ = 0・1（k = 0 のノルムの 1e4 ÷ 1e3。θ = 0）", "値": 9.72, "式": 10.0,
                      "軸の値": {"密度比": [1e1, 1e2, 1e3, 1e4, 1e6], "θ": [0.0, 1.0]}}},
    },
}


# ----------------------------------------------------------- 模型 -----------------------------------------------------------
def dflux(F):
    return F - np.roll(F, 1)                                               # (Δ𝓕)_i = 𝓕_i − 𝓕_{i−1}（面 f：セル f と f + 1 の間）


def model(kind="smooth", r=1.0, const_flux=False, om=1.3, off=0.0):
    rng = np.random.default_rng(119)
    i = np.arange(NC)
    Dm = rng.standard_normal((MC, NC))
    Dm -= Dm.mean(axis=1, keepdims=True)
    K = 2 * np.eye(NC) - np.roll(np.eye(NC), 1, axis=0) - np.roll(np.eye(NC), -1, axis=0)
    u0 = rng.standard_normal(NC)
    if kind == "smooth":
        m0 = 1.5 + np.cos(2 * math.pi * i / NC + 0.4)                      # 0.5〜2.5
        ph = 2 * math.pi * i / NC
        if const_flux:
            Ff = lambda t: np.full(NC, 0.7)                                # noqa: E731
            IF = lambda t: np.full(NC, 0.7 * t)                            # noqa: E731
        else:
            Ff = lambda t: 1.0 + 0.5 * np.sin(ph + om * t)                 # noqa: E731
            IF = lambda t: t - 0.5 * (np.cos(ph + om * t) - np.cos(ph)) / om   # noqa: E731
    else:                                                                  # 帯：[a + t, b + t]。面 f の位置 x = f + 1
        a, b = 3.0 + off, 7.0 + off                                        # off ≠ 0：縁が、ステップの途中で面を越える
        xf = (i + 1.0)
        m0 = 1.0 + (r - 1.0) * np.clip(np.minimum(i + 1.0, b) - np.maximum(i + 0.0, a), 0.0, None)

        def Ff(t):                                                         # 帯の中：a + t < x ≤ b + t（右からの極限）
            return 1.0 + (r - 1.0) * ((a + t < xf) & (xf <= b + t))

        def IF(t):                                                         # ∫₀ᵗ 𝓕：面が帯の中に在る時間 = [x − b, x − a) ∩ [0, t]
            inside = np.clip(np.minimum(t, xf - a) - np.maximum(0.0, xf - b), 0.0, None)
            return t + (r - 1.0) * inside
    return {"kind": kind, "r": r, "m0": m0, "F": Ff, "IF": IF, "D": Dm, "K": K, "u0": u0}


def band_mass_direct(r, t):
    i = np.arange(NC)
    return 1.0 + (r - 1.0) * np.clip(np.minimum(i + 1.0, 7.0 + t) - np.maximum(i + 0.0, 3.0 + t), 0.0, None)


def Lmat(F, theta):
    """`L u = −Δ(𝓕 ĉ(u)) + ½ u Δ𝓕`、`ĉ_f = ½(u_f + u_{f+1}) − ½θ(u_{f+1} − u_f)`（𝓕 > 0）。"""
    I = np.eye(NC)
    R = np.roll(I, -1, axis=0)                                             # (R u)_f = u_{f+1}
    FC = F[:, None] * (0.5 * (I + R) - 0.5 * theta * (R - I))
    return -(FC - np.roll(FC, 1, axis=0)) + 0.5 * np.diag(dflux(F))


def exact_m(P, t):
    return P["m0"] - dflux(P["IF"](t))


def mmat(name):
    A, b = TAB[name]
    return b[:, None] * A + A.T * b[None, :] - np.outer(b, b)


def s_stages(P, name, t, tau, s):
    """「RK」の取り方：`s′ = −Δ𝓕(t)/(2s)` の段（不動点の反復：滑らかな質量だけ）。返す：(段の S の並び, 段の S′ の並び, s₁)。"""
    A, b = TAB[name]
    c = A.sum(axis=1)
    ns = b.size
    dF = [dflux(P["F"](t + c[i] * tau)) for i in range(ns)]
    Ss = [s.copy() for _ in range(ns)]
    for _ in range(500):
        ds = [-dF[i] / (2 * Ss[i]) for i in range(ns)]
        new = [s + tau * sum(A[i, j] * ds[j] for j in range(ns)) for i in range(ns)]
        dlt = max(float(np.abs(new[i] - Ss[i]).max()) for i in range(ns))
        Ss = new
        if dlt < 1e-15:
            break
    ds = [-dF[i] / (2 * Ss[i]) for i in range(ns)]
    return Ss, ds, s + tau * sum(b[i] * ds[i] for i in range(ns))


def step_map(P, form, name, t, tau, nu, theta, s0=None, smode="ex"):
    """1 ステップの写像の行列 Φ（その変数の上）。返す：(Φ, s₀, s₁, 段の微分の行列の並び)。"""
    A, b = TAB[name]
    c = A.sum(axis=1)
    ns = b.size
    D, K = P["D"], P["K"]
    if smode == "rk":
        Ss, dS, s1 = s_stages(P, name, t, tau, s0)
    else:
        s0 = np.sqrt(exact_m(P, t))
        Ss = [np.sqrt(exact_m(P, t + c[i] * tau)) for i in range(ns)]
        dS = None
        s1 = np.sqrt(exact_m(P, t + tau))
    Aop, Gop, Cop = [], [], []
    for i in range(ns):
        F = P["F"](t + c[i] * tau)
        L, dd, S = Lmat(F, theta), np.diag(dflux(F)), Ss[i]
        m = S * S
        if form == "g":
            Aop.append((L - nu * K) / S[:, None] / S[None, :])
            Gop.append(D.T / S[:, None])
            Cop.append(D / S[None, :])
        elif form == "u":
            Aop.append((L + 0.5 * dd - nu * K) / m[:, None])
            Gop.append(D.T / m[:, None])
            Cop.append(D.copy())
        else:
            Aop.append((L - 0.5 * dd - nu * K) / m[None, :])
            Gop.append(D.T.copy())
            Cop.append(D / m[None, :])
    nb = NC + MC
    big = np.zeros((ns * nb, ns * nb))
    rhs = np.zeros((ns * nb, NC))
    for i in range(ns):
        r0 = i * nb
        big[r0:r0 + NC, r0:r0 + NC] += np.eye(NC)
        big[r0:r0 + NC, r0 + NC:r0 + nb] = Gop[i]
        for j in range(ns):
            c0 = j * nb
            big[r0:r0 + NC, c0:c0 + NC] -= tau * A[i, j] * Aop[i]          # K_i − A_i (y + τ Σ a_ij K_j) + G_i p_i = 0
            big[r0 + NC:r0 + nb, c0:c0 + NC] += tau * A[i, j] * Cop[i]     # C_i (y + τ Σ a_ij K_j) = 0
        rhs[r0:r0 + NC] = Aop[i]
        rhs[r0 + NC:r0 + nb] = -Cop[i]
        if name == "EE":                                                   # 陽的：拘束は、段の微分に課す（C K = 0）
            big[r0 + NC:r0 + nb, :] = 0.0
            big[r0 + NC:r0 + nb, r0:r0 + NC] = Cop[i]
            rhs[r0 + NC:r0 + nb] = 0.0
    sol = np.linalg.solve(big, rhs)
    Ks = [sol[i * nb:i * nb + NC] for i in range(ns)]
    Phi = np.eye(NC) + tau * sum(b[i] * Ks[i] for i in range(ns))
    m1 = s1 * s1                                                           # 終わりの射影（終わりの質量の内積で直交）
    if form == "g":
        Ce, Ge = D / s1[None, :], D.T / s1[:, None]
    elif form == "u":
        Ce, Ge = D, D.T / m1[:, None]
    else:
        Ce, Ge = D / m1[None, :], D.T
    Phi = Phi - Ge @ np.linalg.solve(Ce @ Ge, Ce @ Phi)
    return Phi, s0, s1, (Ks, Ss, dS)


def _w(form, s):
    return {"g": np.ones(NC), "u": s, "q": 1.0 / s}[form]                  # その変数 → g


def pi0(P, s):
    C = P["D"] / s[None, :]
    return np.eye(NC) - C.T @ np.linalg.solve(C @ C.T, C)


def march(P, form, name, steps, nu, theta, smode="ex", record=False):
    """返す：終わりの速度 u（record：＋ ステップのノルムの最大、運動量の残りの最大〔‖Π₀(Ψᵀ s₁ − s₀)‖ ÷ ‖s₀‖、Ψ：g に直した写像〕、ノルムの最小）。"""
    tau = T_END / steps
    s = np.sqrt(exact_m(P, 0.0))
    y = pi0(P, s) @ (s * P["u0"]) / _w(form, s)
    t = 0.0
    nmax, pmax, nmin = 0.0, 0.0, 9.0
    for _ in range(steps):
        Phi, s0, s1, _x = step_map(P, form, name, t, tau, nu, theta, s0=s, smode=smode)
        if record:
            Psi = (_w(form, s1)[:, None] * Phi) / _w(form, s0)[None, :]
            Pi = pi0(P, s0)
            nrm = float(np.linalg.norm(Psi @ Pi, 2))
            nmax, nmin = max(nmax, nrm), min(nmin, nrm)
            pmax = max(pmax, float(np.linalg.norm(Pi @ (Psi.T @ s1 - s0)) / np.linalg.norm(s0)))
        y, s, t = Phi @ y, s1, t + tau
    u = y * _w(form, s) / s
    return (u, nmax, pmax, nmin) if record else u


_REF = {}


def ref_u(P, nu, theta):
    key = (P["kind"], nu, theta)
    if key not in _REF:
        _REF[key] = march(P, "g", "G2", 512, nu, theta)
    return _REF[key]


# ----------------------------------------------------------- 分けた形（P1c の型） -----------------------------------------------------------
def split_parts(P, t, tau, theta):
    """返す：(T, P₀, P₂, A₀, s₀, s₂)。全て u の上の行列。"""
    D = P["D"]
    m0, m2 = exact_m(P, t), exact_m(P, t + tau)
    s0, s2 = np.sqrt(m0), np.sqrt(m2)
    Fbar = (P["IF"](t + tau) - P["IF"](t)) / tau                           # ステップの時間平均の流束：m₂ = m₀ − Δt Δ𝓕̄
    Sb = 0.5 * (s0 + s2)
    At = Lmat(Fbar, theta) / Sb[:, None] / Sb[None, :]
    Cay = np.linalg.solve(np.eye(NC) - 0.5 * tau * At, np.eye(NC) + 0.5 * tau * At)   # g の上の中点則（#507 の形）
    T = (Cay * s0[None, :]) / s2[:, None]

    def proj(m):
        G = D.T / m[:, None]
        return np.eye(NC) - G @ np.linalg.solve(D @ G, D)
    F0 = P["F"](t + 1e-9 * tau)                                            # ステップの始めの直後の流束
    A0 = (Lmat(F0, theta) + 0.5 * np.diag(dflux(F0))) / m0[:, None]
    return T, proj(m0), proj(m2), A0, s0, s2


def split_norms(P, steps, theta):
    """返す：k ごとの (P1c の型のノルム, 素の形のノルム, ‖g の作用素‖, ‖K_g‖)。ノルムは `M₀ → M₂`、発散 0 の上（K_g は全体の上）。"""
    tau = T_END / steps
    out = []
    for k in range(steps):
        T, P0, P2, A0, s0, s2 = split_parts(P, k * tau, tau, theta)
        Gk = 0.5 * tau * (np.eye(NC) - P0) @ A0

        def nrm(Mx, sa, sb, restrict=True):
            X = (sb[:, None] * Mx) / sa[None, :]
            return float(np.linalg.norm(X @ pi0(P, sa) if restrict else X, 2))
        out.append((nrm(P2 @ T @ (np.eye(NC) - Gk), s0, s2), nrm(P2 @ T, s0, s2), nrm(Gk, s0, s0),
                    nrm(P2 @ T @ (np.eye(NC) - P0), s0, s2, restrict=False)))
    return out


# ----------------------------------------------------------- 道具の行 -----------------------------------------------------------
def m0_print():
    P = model()
    for form in ("g", "u", "q"):
        for name in ("S-a", "S-b", "L3C", "MID", "G2"):
            for smode in (("ex", "rk") if form == "g" else ("ex",)):
                row = [march(P, form, name, st, 0.0, 0.0, smode=smode, record=True) for st in (8, 16, 32)]
                ru = ref_u(P, 0.05, 0.0)
                er = [float(np.abs(march(P, form, name, st, 0.05, 0.0, smode=smode) - ru).max()) for st in (8, 16, 32)]
                print("(M0) 滑らか・%s・%s・%s：ν = 0・θ = 0 のノルムの最大 − 1 = %s｜運動量の残り %s｜時間の誤差（ν = 0.05）%s（比 %.2f・%.2f）"
                      % (form, name, {"ex": "厳密", "rk": "RK"}[smode], "・".join("%+.1e" % (x[1] - 1) for x in row),
                         "・".join("%.1e" % x[2] for x in row), "・".join("%.2e" % x for x in er), er[0] / er[1], er[1] / er[2]))
    for r in (1e3, 1e6):
        Pb = model("band", r)
        for form in ("g", "u", "q"):
            for name in ("S-a", "S-b", "L3C", "MID"):
                vals = []
                for th in (0.0, 1.0):
                    for st in (4, 16):
                        vals.append(march(Pb, form, name, st, 0.0, th, record=True)[1] - 1)
                print("(M0) 帯・r = %.0e・%s・%s・ν = 0：ノルムの最大 − 1（θ = 0 の 4・16 ステップ、θ = 1 の 4・16 ステップ）= %s" % (r, form, name, "・".join("%+.2e" % x for x in vals)))
    for th in (0.0, 1.0):
        for r in (1e1, 1e2, 1e3, 1e4, 1e6):
            sn = split_norms(model("band", r), 4, th)
            print("(M0) 分けた形・帯・θ = %.0f・r = %.0e・4 ステップ：P1c の型のノルム（k = 0〜3）%s｜素の形 %s｜‖G_k‖ %s｜‖K_g‖ %s"
                  % (th, r, "・".join("%.4g" % x[0] for x in sn), "・".join("%.6f" % x[1] for x in sn), "・".join("%.3g" % x[2] for x in sn), "・".join("%.3g" % x[3] for x in sn)))


def tools():
    ok = {}
    P = model()
    F = P["F"](0.3)
    L0, L1 = Lmat(F, 0.0), Lmat(F, 1.0)
    a = float(np.abs(L0 + L0.T).max())
    ev = float(np.linalg.eigvalsh(-(L1 + L1.T) / 2).min())
    u = np.random.default_rng(1).standard_normal(NC)
    fl = abs(float((L0 @ u - 0.5 * u * dflux(F)).sum()))
    d1 = max(float(np.abs(P["D"] @ np.ones(NC)).max()), float(np.abs(P["K"] @ np.ones(NC)).max()))
    ok["T1"] = a <= 1e-13 and ev >= -1e-13 and fl <= 1e-12 and d1 <= 1e-13
    print("(T1) θ = 0：L + Lᵀ の最大 %.1e。θ = 1：−(L + Lᵀ)/2 の最小の固有値 %.2e。流束の形の和 %.1e。D 1・K 1 %.1e  %s" % (a, ev, fl, d1, "当たり" if ok["T1"] else "外れ"))
    da = 0.0
    for r in (1e3, 1e6):
        Pb = model("band", r)
        for t in np.linspace(0.0, 1.0, 9):
            da = max(da, float(np.abs(exact_m(Pb, t) - band_mass_direct(r, t)).max()) / r)
    mmin = float(min(exact_m(P, t).min() for t in np.linspace(0, T_END, 65)))
    db = 0.0
    for name in ("L3C", "S-a", "G2"):
        A, b = TAB[name]
        c = A.sum(axis=1)
        s0 = np.sqrt(P["m0"])
        Ss, dS, s1 = s_stages(P, name, 0.0, 0.125, s0)
        M = mmat(name)
        cons = s0 ** 2 - 0.125 * sum(b[i] * dflux(P["F"](c[i] * 0.125)) for i in range(b.size))
        db = max(db, float(np.abs(s1 ** 2 - cons + 0.125 ** 2 * sum(M[i, j] * dS[i] * dS[j] for i in range(b.size) for j in range(b.size))).max()))
    ok["T2"] = da <= 1e-9 and db <= 1e-13 and mmin > 0.05
    print("(T2) (a) 帯の質量：流束の積分からの値と、重なりからの値の差 ÷ r の最大 %.1e。滑らかな質量の最小 %.3f。(b) 「RK」の質量の恒等式の残り %.1e  %s" % (da, mmin, db, "当たり" if ok["T2"] else "外れ"))
    Pc = model(const_flux=True)
    us = [march(Pc, f, "S-a", 16, 0.05, 0.0) for f in ("g", "u", "q")]
    d3 = max(float(np.abs(us[0] - us[1]).max()), float(np.abs(us[0] - us[2]).max()))
    ok["T3"] = d3 <= 1e-11
    print("(T3) 質量が一定：3 つの変数の形の S-a の解の差の最大 %.1e  %s" % (d3, "当たり" if ok["T3"] else "外れ"))
    t4 = [0.0, 0.0, 0.0]
    for r in (1e3, 1e6):
        Pb = model("band", r)
        for th in (0.0, 1.0):
            for k in range(4):
                T, P0, P2, A0, s0, s2 = split_parts(Pb, 0.25 * k, 0.25, th)
                t4[0] = max(t4[0], float(np.abs(T @ np.ones(NC) - 1).max()))
                t4[1] = max(t4[1], float(np.abs((s2 ** 2) @ T - s0 ** 2).max() / (s0 ** 2).max()))
                t4[2] = max(t4[2], float(np.linalg.norm((s2[:, None] * T) / s0[None, :], 2)) - 1)
    ok["T4"] = t4[0] <= 1e-9 and t4[1] <= 1e-9 and t4[2] <= 1e-9
    print("(T4) 分けた形の輸送 T：一様な場のずれ %.1e、運動量の残り %.1e、質量のノルム − 1 の最大 %+.1e  %s" % (t4[0], t4[1], t4[2], "当たり" if ok["T4"] else "外れ"))
    r1 = march(P, "g", "EE", 64, 0.0, 0.0, record=True)[1] - 1.0
    ok["S1 感度"] = r1 >= 1e-6
    print("(S1 感度) 陽的 Euler・g の形・滑らか・ν = 0・θ = 0：ステップのノルムの最大 − 1 = %+.3e  %s" % (r1, "当たり" if ok["S1 感度"] else "外れ"))
    r2 = march(P, "u", "S-b", 16, 0.0, 0.0, record=True)[2]
    ok["S2 感度"] = r2 >= 1e-6
    print("(S2 感度) u の形・S-b・滑らか・16 ステップ：運動量の残りの最大 %.3e  %s" % (r2, "当たり" if ok["S2 感度"] else "外れ"))
    m0_print()
    ok["M0"] = True
    return ok


def main():
    res = {}
    P = model()
    worst = -9.0
    for name in ("S-b", "L3C", "R2A", "MID", "G2"):
        for smode in ("ex", "rk"):
            for nu in (0.0, 0.05):
                for th in (0.0, 1.0):
                    for st in (8, 32):
                        worst = max(worst, march(P, "g", name, st, nu, th, smode=smode, record=True)[1] - 1.0)
    hit = worst <= 1e-12
    print("E1：g の形・滑らか・代数的に安定な 5 つの方式・80 組：ステップのノルムの最大 − 1 の最大 %+.2e  %s" % (worst, "当たり" if hit else "外れ"))
    res[[k for k in PRED if k.startswith("E1")][0]] = hit

    worst, n = -9.0, 0
    for name in ("S-b", "L3C", "R2A", "MID", "G2"):
        for r in (1e3, 1e6):
            for off in (0.0, 0.37):
                Pb = model("band", r, off=off)
                for nu in (0.0, 0.05):
                    for th in (0.0, 1.0):
                        for st in (4, 16):
                            worst = max(worst, march(Pb, "g", name, st, nu, th, record=True)[1] - 1.0)
                            n += 1
    hit = worst <= 1e-9
    print("E2：g の形・帯・代数的に安定な 5 つの方式・%d 組：ステップのノルムの最大 − 1 の最大 %+.2e  %s" % (n, worst, "当たり" if hit else "外れ"))
    res[[k for k in PRED if k.startswith("E2")][0]] = hit

    idw, m0w, defs = 0.0, 0.0, {}
    for name in ("S-a", "S-b", "L3C", "MID", "G2"):
        A, b = TAB[name]
        M = mmat(name)
        for nu in (0.0, 0.05):
            for th in (0.0, 1.0):
                for st in (8, 32):
                    tau, s, t, dmax = T_END / st, np.sqrt(P["m0"]), 0.0, 0.0
                    for _ in range(st):
                        Phi, s0, s1, (Ks, Ss, dS) = step_map(P, "g", name, t, tau, nu, th, s0=s, smode="rk")
                        d = s1 @ Phi - s0
                        f = tau ** 2 * sum(M[i, j] * (dS[i] @ Ks[j]) for i in range(b.size) for j in range(b.size))
                        idw = max(idw, float(np.linalg.norm(d + f) / np.linalg.norm(s0)))
                        dmax = max(dmax, float(np.linalg.norm(d) / np.linalg.norm(s0)))
                        s, t = s1, t + tau
                    if name in ("MID", "G2"):
                        m0w = max(m0w, dmax)
                    defs[(name, nu, th, st)] = dmax
    hit = idw <= 1e-12 and m0w <= 1e-12
    print("E3：恒等式の残りの最大 %.1e。MID・G2 の運動量の変化の最大 %.1e  %s" % (idw, m0w, "当たり" if hit else "外れ"))
    print("    （記録）M ≠ 0 の方式の、1 ステップの運動量の変化 ÷ ‖s₀‖ の最大（ν = 0・θ = 0、8・32 ステップ）：%s"
          % "、".join("%s %.1e・%.1e" % (nm, defs[(nm, 0.0, 0.0, 8)], defs[(nm, 0.0, 0.0, 32)]) for nm in ("S-a", "S-b", "L3C")))
    res[[k for k in PRED if k.startswith("E3")][0]] = hit

    hit, rows = True, []
    for th in (0.0, 1.0):
        for st in (4, 16):
            base = march(model("band", 1e3), "g", "S-a", st, 0.0, th, record=True)[1] - 1.0
            for r in (1e4, 1e5):
                v = march(model("band", r), "g", "S-a", st, 0.0, th, record=True)[1] - 1.0
                rows.append("θ = %.0f・%d ステップ・r = %.0e：%+.3e（1e3 の %.3f 倍）" % (th, st, r, v, v / base))
                hit = hit and (0.0 < v <= 1e-2) and (0.8 <= v / base <= 1.25)
    print("E4：g の形・帯・S-a のノルムの最大 − 1：%s  %s" % ("、".join(rows), "当たり" if hit else "外れ"))
    res[[k for k in PRED if k.startswith("E4")][0]] = hit

    hit, rows = True, []
    for form in ("u", "q"):
        for name in ("S-b", "MID"):
            for st in (4, 16):
                v4 = march(model("band", 1e4), form, name, st, 0.0, 0.0, record=True)[1]
                v5 = march(model("band", 1e5), form, name, st, 0.0, 0.0, record=True)[1]
                rows.append("%s・%s・%d ステップ：%.2f → %.2f（%.3f 倍）" % (form, name, st, v4, v5, v5 / v4))
                hit = hit and v4 > 1.0 and (2.6 <= v5 / v4 <= 3.6)
    print("E5：u・q の形・帯・θ = 0 のノルムの最大（密度比 1e4 → 1e5）：%s  %s" % ("、".join(rows), "当たり" if hit else "外れ"))
    res[[k for k in PRED if k.startswith("E5")][0]] = hit

    hit, rows = True, []
    for th in (0.0, 1.0):
        s4, s5 = split_norms(model("band", 1e4), 4, th), split_norms(model("band", 1e5), 4, th)
        rows.append("θ = %.0f：k = 0 のノルム %.4g → %.4g（%.3f 倍）、k = 1〜3 の最大 %.6f、素の形の最大 − 1 %+.1e、‖K_g‖ %.4f → %.4f"
                    % (th, s4[0][0], s5[0][0], s5[0][0] / s4[0][0], max(x[0] for x in s4[1:] + s5[1:]), max(x[1] for x in s4 + s5) - 1, s4[0][3], s5[0][3]))
        hit = (hit and (9.0 <= s5[0][0] / s4[0][0] <= 11.0) and max(x[0] for x in s4[1:] + s5[1:]) <= 1.01
               and max(x[1] for x in s4 + s5) <= 1 + 1e-9 and (0.9 <= s5[0][3] / s4[0][3] <= 1.1))
    print("E6：分けた形・帯・4 ステップ（密度比 1e4 → 1e5）：%s  %s" % ("。".join(rows), "当たり" if hit else "外れ"))
    res[[k for k in PRED if k.startswith("E6")][0]] = hit
    return res


if __name__ == "__main__":
    entry9(tools, main, {}, PRED, TOOLS, __file__)
