"""#482 順 123（B 7459177639。行：G7・G2・G3）：時間の形の候補 (A3) の、最小の実験 (a)(b) の仕様の数。#518 の 86 節。門つき（`_template.entry10`：欄「固定」つき）。
**新しい方式は作っていない**：85 節の組み方（A3・A1m・A2）と、81 節の方式（S-a・S-b・MID）を、79.5 節の空間の作り（点の値の読み。差分 `δ`・補間 `ι` は「CCD から導いた作用素」、粘性は CCD の `D₂`。
`482_115_time_energy.py` の `ops`・`adv`・`lap2` を呼ぶ）の上に載せた、密な行列の計算。**流れの解き手は呼ばない。A の本の見込みの数は、この台本の出力。**
(a) 単相（密度が一様）：79.5 節の本そのもの（定常の、場所で変わる運ぶ場 w を離散の射影に 1 回掛けた物。歪対称の形 `N_s`。ν = 0.05。製造解 `u = e^{−t}(sin Kx cos Ky, −cos Kx sin Ky)`、T = 0.25）。
    発散 0 の基底 Z の上の式 `z′ = (A_V + A_T) z + g e^{−t}`、`A_V = ν Zᵀ Δ_h Z`（対称・半負定値）、`A_T = −Zᵀ N_s Z`（反対称）。時間の形：
      (A3)  `z ← R_a(Δt/2 · A_V) z`（S-a、力なし）→ 中点則 `z ← (I − Δt/2 A_T)⁻¹[(I + Δt/2 A_T) z + Δt g e^{−(t_n + Δt/2)}]` → `z ← R_a(Δt/2 · A_V) z`。
      (A1m) 中点則を全体に（`A_V + A_T`、力は `t_n + Δt/2`）。 S-b・S-a：全体に（力は段の時刻）。
(b) 密度が滑らかに変わる・界面なし：同じ点・同じ作用素。運ぶ速度は一様 `W = (1, 0.5)`、密度 `ρ(x, t) = ρ₀(x − Wt)`、`ρ₀ = exp(c sin(Kx + 0.7) cos(Ky + 0.3))`（密度比 `e^{2c}`）。
    質量の流束（点の値）`F = (ρ W_x〔u の点〕, ρ W_y〔v の点〕)`。**離散の質量**（u・v の点ごと）：`m_{n+1} = m_n − Δt N_c(F(t_n + Δt/2)) 1`（`N_c`：保存の形。`1ᵀN_c = 0`）、`m_0` = ρ₀ の点の値。
    運ぶ項 `L(F) = −N_s(F)`（どんな F でも反対称：補題 115-1。`L 1 = −½ N_c 1`）。粘性 `V = μ Δ_h`（μ = 0.05：対称・`V 1 = 0`）。拘束 `D u = 0`。`s = √m`、`g = s u`。
      (A1m) `S = ½(s_n + s_{n+1})`、`K = S⁻¹(L(F_中) + V)S⁻¹ G − S⁻¹Dᵀp + S⁻¹f(t_中)`、`G = g_n + (Δt/2)K`、`D S⁻¹G = 0`、`ĝ = g_n + Δt K`、終わりに `D s_{n+1}⁻¹ g = 0` へ直交に射影。
      (A3)  [質量 `m_n` を止めた S-a の半ステップ（粘性 + 拘束）] → [(A1m) で `V = 0`（力 f はここ）] → [質量 `m_{n+1}` で S-a の半ステップ]。
      (A2)  S-b・S-a を丸ごと：段の √質量は、その時刻の**解析の**密度の点の値の平方根（端も）。段の流束は、その時刻の F。
    製造解（時間の次数の行）：`u` は (a) と同じ、`p = 0`、`f = ρ(u_t + W·∇u) − μΔu`（解析の式・点の値）。
読む量：(a) 1 ステップの写像のノルム − 1（力なし）、硬い粘性のモード（`v = (−1)^i`：x の向きに 1 点ごとに符号が替わる、y に一様な場）の 1 ステップの倍率、時間の誤差（時間について厳密な半離散の解との差）。
        (b) ステップの写像の、質量のノルムでの作用素のノルム − 1、運動量の残り（x・y）、一様な流れ `(1, 0.5)` の残り、総質量の変化、逐次の差の比（時間の次数）。
道具の行（`--tools`）
  (K1) (a) の S-a が、`482_115_time_energy.py` の `time_error`（79.5 節の V-5 の数の出所）と同じ誤差：N = 8、ステップ数 8・16、差 ≤ 1e-12。
  (K2) (b) の作りの既知の答え：密度が一様（c = 0）なら、(A1m) の 1 ステップの写像が、(a) の中点則の写像（Z の上）と同じ：N = 6、差 ≤ 1e-10。
  (K3) (b) の作用素：`L + Lᵀ` の最大の成分 ≤ 1e-11、`1ᵀ N_c` の最大 ≤ 1e-11、`L 1 + ½ N_c 1` の最大 ≤ 1e-11（N = 6、密度比 100、t = 0.1）。
  (S1 感度) (b) の物差しが違反を見る：(A2)・S-b（N = 6、密度比 3、4 ステップ）で、一様な流れの残り ≥ 1e-8、運動量の残り ≥ 1e-8。
  (M0) 最小の組（印字）：(a) N = 8、(b) N = 6。
見込み：下の PRED。**段 1（e55459e・e753701）は、定理の見込み H1 だけ。段 2（このコミット）で、M0 の印字を見た後に、H2〜H4 を足して固定した。**

実行の記録
  2026-12-06 段 1（e55459e）`--tools`：K1〜K3・S1 は当たり、M0 の途中で止まった（(b) の密度比 100・N = 6 で、離散の質量が負：平方根が取れない）。
    e753701（退化の組を読まない作り・質量の最小の印字）で通った：K1 2.6e-15、K2 6.7e-16、K3 1.1e-14・1.3e-14・1.3e-14、S1 2.57e-03・8.04e-04。
    M0：(a) N = 8 の比 3.99〜4.02、硬いモードの倍率 1.01e-06・1.00・5.00e-04・5.00e-04。(b) 離散の質量の最小 ÷ 始めの最小：密度比 3・10 は 0.988 以上、密度比 100 は −4.43（N = 6）・−0.44（N = 8）。
  段 2（f9f1855）`--read`：見込み 4 本、外れ 0 本。`--ack … 0`。H1 (a) +1.7e-14、(b) +8.9e-16・1.2e-15・3.8e-15・2.1e-16（密度比 100 の 4 組は退化：読まない）。
    H2 比 3.998〜4.014、S-a に対して 32.53・3.99・1.94 倍、硬いモードの倍率 1.27e-06・1.00・5.01e-04・5.01e-04。H3 +1.1e-15・1.4e-15・4.3e-15・2.1e-16。
    H4 比 4.031・4.006（A1m）、3.951・3.989（A3）。(A2)・S-b：6.24e-04・7.55e-05（密度比 3）、1.35e-03・6.10e-04（密度比 10）。
  測るだけの行 `--measure spec`（f9f1855）・`--measure diffs`（6a9d98f）：N = 12 の数は、#518 の 86.2・86.3 節の表。
  測るだけの行 `--measure split`（de04be5。置き方「釣」は、この版で固定してから流した）：右辺つき 16・32・64 ステップの倍率：(A1m) 3.99、(A3)・中 32.47・32.53・32.55、(A3)・釣 10.97・10.99・11.00。
    右辺 0：(A1m) 2.05・2.06・2.06、(A3) 1.92・1.93・1.93（いまの形の誤差 7.0725e-04・1.7665e-04・4.4137e-05）。
  測るだけの行 `--measure v1`・`v7`・`v4`（7ac96ed。A の #518 7462432782 の求め）：数は #518 の 79.5 節の「本で読む時の数」
    （V-4：主 1.361849e-06・1.195691e-07・2.132152e-08〔傾き 6.000・5.993、前提 +0.0129〕、対照 2.726174e-06・2.300193e-07・4.020853e-08。V-1：保存 8.102217e-03。V-7：比 4.042・4.020／2.016・1.983）。
  2026-12-06 `--measure bbook`（756c603。`--tools`・`--read`〔4 本とも当たり〕・`--ack … 0` の後。11 秒。A の #518 7464193385）：
    場ごとの運動量の変化 r の最大（始めの場 ＝ 製造解の t = 0、右辺 0）：密度比 3・8 ステップ：A1m 5.315e-17、A3 5.341e-17、A2:S-b 5.891e-05、A2:S-a 5.746e-05。3・16：3.711e-17、3.718e-17、7.597e-06、7.347e-06。
      10・8：1.728e-16、1.026e-16、1.204e-04、1.177e-04。10・16：1.146e-16、1.107e-16、1.555e-05、1.516e-05。エネルギーの比 − 1 の最大（A1m）：−1.887e-01・−9.924e-02・−1.327e-01・−6.783e-02。
    密度比 10 の逐次の差（8-16・16-32・32-64）：A1m 5.7952e-04・1.4370e-04・3.5882e-05（比 4.033・4.005）、A3 4.2297e-03・1.0594e-03・2.6446e-04（3.993・4.006）、A2:S-b 6.9379e-04・1.7051e-04・4.2704e-05（4.069・3.993）。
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
from _template import entry10  # noqa: E402


def _load(tag, fn):
    sp = importlib.util.spec_from_file_location(tag, os.path.join(_here, fn))
    md = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(md)
    return md


P115 = _load("p115", "482_115_time_energy.py")
P117 = _load("p117", "482_117_time_method.py")
TAB = P117.TAB
KW, NU, T_END = P115.KW, P115.NU, P115.T_END
W = (1.0, 0.5)
TA, TB = "(a) 単相・周期・定常の運ぶ場（歪対称の形）", "(b) 密度が滑らかに変わる・界面なし・一様な運ぶ速度"
METH_A = ("A3", "A1m", "S-b", "S-a")

TOOLS = {
    "K1": {"長さ": "N = 8、ステップ数 8・16"},
    "K2": {"長さ": "N = 6、1 ステップ"},
    "K3": {"長さ": "N = 6（行列の代数）"},
    "S1 感度": {"長さ": "N = 6、ステップ数 4"},
    "M0": {"長さ": "(a) N = 8、(b) N = 6（印字だけ）"},
}

PRED = {
    "H1（定理）(a) の (A3)・(A1m)・S-b と、(b) の (A1m)・(A3) は、1 ステップの写像のノルムが 1 以下。(b) の 2 つは、総質量・運動量・一様な流れを丸めで保つ": {
        "線": "(a) N = 12、ν = 0・0.05、CFL = 0.5・5・50：(A3)・(A1m)・S-b のノルム ≤ 1 + 1e-12。"
              "(b) N = 8、密度比 3・100、μ = 0・0.05、ステップ数 4・8 の全てのステップ：(A1m)・(A3) のノルム ≤ 1 + 1e-10、運動量の残り（x・y）≤ 1e-10、一様な流れの残り ≤ 1e-10、総質量の変化 ÷ 総質量 ≤ 1e-12",
        "見積もり": "補題 119-1（代数的に安定 + 反対称の運ぶ項 + 段の拘束）、補題 119-2（M = 0）、補題 122-1。(A3) は、3 つの部分のそれぞれが増やさない（質量を止めた対称な粘性 + 拘束に S-a：正規な作用素に A 安定）",
        "感度": "S1 感度",
        "時刻": "(a) 1 ステップの写像（定常なので、どのステップも同じ）。(b) t = 0〜T = 0.25 の全てのステップ",
        "退化": "(b)：離散の質量の最小が、始めの最小の 0.2 倍以下になった組は読まない（M0 で見る）",
        "床": "該当しない：1・0 との差を読む行（許しの幅 1e-10 は、道具の行 S1 の違反の値の 1/100 以下である事を、M0 で見る）",
        "型": [TA, TB],
        "固定": {"(a) の運ぶ場": "79.5 節の定常の場（振幅 0.6・平均 (1, 0.5)）を離散の射影に掛けた物 1 つ", "(a) の格子": "N = 12", "(b) の運ぶ速度": "一様 (1, 0.5)",
                 "(b) の密度の形": "exp(c sin(Kx + 0.7) cos(Ky + 0.3)) の並進 1 つ", "(b) の格子": "N = 8", "(b) の流束の時刻": "ステップの中点", "T": "0.25", "領域": "周期・一辺 1"},
        "軸": {"粘性": [0.0, 0.05], "CFL": [0.5, 5.0, 50.0], "密度比": [3.0, 100.0], "ステップ数": [4, 8]},
        "最小": {TA: "該当しない：見積もりではなく、定理（補題 119-1 と 79 節）", TB: "該当しない：見積もりではなく、定理（補題 119-1・119-2・122-1）"},
    },
    "H2 (a) 単相：4 つの時間の形は、どれも時間 2 次。誤差の大きさは (A3) が最も大きい。硬い粘性のモードを減らすのは (A3)・S-b・S-a で、(A1m) は減らさない": {
        "線": "N = 12、ν = 0.05：(i) 時間の誤差の比 2 つ（ステップ数 16 → 32、32 → 64）が、(A3)・(A1m)・S-b・S-a の全てで [3.7, 4.3]。"
              "(ii) 32 ステップの誤差の、S-a に対する倍率：(A3) [16, 64]、(A1m) [2, 8]、S-b [1.5, 2.5]。(iii) 硬い粘性のモードの 1 ステップの倍率（`νΔt/h² = 1e3`）：(A3) ≤ 1e-4、S-b・S-a ≤ 1e-2、(A1m) ≥ 0.99",
        "見積もり": "線形の式に、2 次の方式と、対称な分けた組み。M0（N = 8、ステップ数 8・16・32）：比 3.99〜4.02、S-a に対する倍率 31.8・3.9・1.9、硬いモードの倍率 1.0e-6・1.00・5.0e-4・5.0e-4。"
                  "時間の誤差は、格子にほとんど依らない（79.5 節の V-5 と同じ読み）",
        "感度": "S1 感度",
        "時刻": "t = T = 0.25（Δt = T ÷ ステップ数）。硬いモードは 1 ステップ",
        "退化": "無い",
        "床": 1e4,   # 時間の誤差の最小（S-a・64 ステップ：1e-7 の程度）÷ 基準（行列の指数関数：1e-13 の程度）は 1e6
        "型": [TA],
        "固定": {"運ぶ場": "79.5 節の定常の場（振幅 0.6・平均 (1, 0.5)）を離散の射影に掛けた物 1 つ", "製造解": "e^{−t}(sin Kx cos Ky, −cos Kx sin Ky)、p = 0", "格子": "N = 12", "ν": "0.05", "T": "0.25",
                 "(A3) の力の置き場所": "中点則の部分（時刻 t_n + Δt/2）だけ", "硬いモード": "v = (−1)^i（x に 1 点ごとに符号が替わる、y に一様）1 つ"},
        "軸": {"時間の形": ["A3", "A1m", "S-b", "S-a"], "ステップ数": [16, 32, 64]},
        "最小": {TA: {"組": "M0：N = 8、ステップ数 8・16・32、4 つの時間の形（(A3) の比の 1 つ目）", "値": 3.991, "式": 4.0,
                      "軸の値": {"時間の形": ["A3", "A1m", "S-b", "S-a"], "ステップ数": [8, 16, 32]}}},
    },
    "H3（定理）(b) の (A1m)・(A3)：密度比 3・10 で、ノルム・総質量・運動量・一様な流れ": {
        "線": "(b) N = 8、密度比 3・10、μ = 0・0.05、ステップ数 4・8 の全てのステップ：ノルム ≤ 1 + 1e-10、運動量の残り（x・y）≤ 1e-10、一様な流れの残り ≤ 1e-10、総質量の変化 ÷ 総質量 ≤ 1e-12",
        "見積もり": "H1 と同じ（補題 119-1・119-2・122-1）。H1 の密度比 100 は、N = 6・8 で離散の質量が負になる（M0：最小の比 −4.4・−0.44）：退化で読めないので、密度比 10 を足す",
        "感度": "S1 感度",
        "時刻": "t = 0〜T = 0.25 の全てのステップ",
        "退化": "離散の質量の最小が、始めの最小の 0.2 倍以下の組は読まない（M0：密度比 3・10 は 0.99 以上）",
        "床": "該当しない：1・0 との差を読む行（道具の行 S1 の違反の値 8e-4 以上に対して、許しの幅 1e-10）",
        "型": [TB],
        "固定": {"運ぶ速度": "一様 (1, 0.5)", "密度の形": "exp(c sin(Kx + 0.7) cos(Ky + 0.3)) の並進 1 つ", "格子": "N = 8", "流束の時刻": "ステップの中点", "T": "0.25", "領域": "周期・一辺 1"},
        "軸": {"密度比": [3.0, 10.0], "粘性": [0.0, 0.05], "ステップ数": [4, 8]},
        "最小": {TB: "該当しない：見積もりではなく、定理"},
    },
    "H4 (b)：(A1m)・(A3) は時間 2 次。対照の (A2)・S-b は、運動量と一様な流れを丸めで保たない": {
        "線": "(b) N = 8、μ = 0.05：(i) 密度比 3 の逐次の差の比 2 つ（ステップ数 8・16・32・64 から、後ろの 2 つ）が、(A1m)・(A3) で [3.6, 4.4]。"
              "(ii) (A2)・S-b の、8 ステップの運動量の残り・一様な流れの残りが、密度比 3・10 のどちらでも 1e-5 以上",
        "見積もり": "M0（N = 6）：逐次の差の比 4.09・4.02（A1m）、3.84・3.96（A3）。(A2)・S-b の残り 6.7e-4・4.1e-4（密度比 3、8 ステップ）、2.6e-3・3.7e-3（密度比 10）",
        "感度": "S1 感度",
        "時刻": "t = T = 0.25 の解の、逐次の差。残りは全てのステップの最大",
        "退化": "H3 と同じ",
        "床": 1e6,   # 逐次の差の最小（1e-5 の程度）÷ 丸め（1e-13 の程度）
        "型": [TB],
        "固定": {"運ぶ速度": "一様 (1, 0.5)", "密度の形": "exp(c sin(Kx + 0.7) cos(Ky + 0.3)) の並進 1 つ", "格子": "N = 8", "製造解": "(a) と同じ u、p = 0", "μ": "0.05", "T": "0.25",
                 "(A2) の段の質量": "解析の密度の点の値", "(A3) の力の置き場所": "中点則の部分だけ"},
        "軸": {"組み方": ["A1m", "A3", "A2:S-b"], "密度比": [3.0, 10.0], "ステップ数": [8, 16, 32, 64]},
        "最小": {TB: {"組": "M0：N = 6、密度比 3・10、ステップ数 4・8・16・32、(A1m)・(A3)・(A2)・S-b（(A1m) の比の 2 つ目）", "値": 4.017, "式": 4.0,
                      "軸の値": {"組み方": ["A1m", "A3", "A2:S-b"], "密度比": [3.0, 10.0], "ステップ数": [4, 8, 16, 32]}}},
    },
}


# ----------------------------------------------------------- (a) 単相 -----------------------------------------------------------
_A = {}


def a_parts(n, nu):
    if (n, nu) not in _A:
        O = P115.ops(n)
        Z = O["Z"]
        F = Z @ (Z.T @ P115.w_exact(n))
        _A[(n, nu)] = (O, Z, nu * (Z.T @ P115.lap2(O) @ Z), -(Z.T @ P115.adv(O, F, "s") @ Z), F)
    return _A[(n, nu)]


def rk_phi(name, A, tau):
    """Runge–Kutta（TAB[name]）を `z′ = A z` に当てた、1 ステップの写像の行列。"""
    At, b = TAB[name]
    s, m = b.size, A.shape[0]
    K = np.linalg.solve(np.eye(s * m) - tau * np.kron(At, A), np.kron(np.ones((s, 1)), A))
    return np.eye(m) + tau * sum(b[i] * K[i * m:(i + 1) * m] for i in range(s))


def a_phi(method, AV, AT, tau):
    if method == "A3":
        Rv = rk_phi("S-a", AV, 0.5 * tau)
        return Rv @ rk_phi("MID", AT, tau) @ Rv
    return rk_phi({"A1m": "MID", "S-b": "S-b", "S-a": "S-a"}[method], AV + AT, tau)


def a_march(method, n, steps, nu=NU):
    O, Z, AV, AT, F = a_parts(n, nu)
    g = Z.T @ P115.forcing0(n, nu)
    z = Z.T @ P115.u_exact(n, 0.0)
    tau = T_END / steps
    if method == "A3":
        Rv = rk_phi("S-a", AV, 0.5 * tau)
        I = np.eye(z.size)
        Mi, Mp = np.linalg.inv(I - 0.5 * tau * AT), I + 0.5 * tau * AT
        for k in range(steps):
            z = Rv @ z
            z = Mi @ (Mp @ z + tau * g * math.exp(-(k * tau + 0.5 * tau)))
            z = Rv @ z
        return z
    name = {"A1m": "MID", "S-b": "S-b", "S-a": "S-a"}[method]
    return P117.step_rk(name, lambda t: AV + AT, z, tau, steps, lambda t: g * math.exp(-t))


def a_time_error(method, n, steps):
    O, Z, AV, AT, F = a_parts(n, NU)
    return float(np.abs(Z @ (a_march(method, n, steps) - P115.space_error(n, "s")[1])).max())


def a_norm(method, n, nu, cfl):
    O, Z, AV, AT, F = a_parts(n, nu)
    return float(np.linalg.norm(a_phi(method, AV, AT, cfl / (n * np.abs(F).max())), 2)) - 1.0


def a_stiff(method, n, nu=NU, fac=1e3):
    """硬い粘性のモード `v = (−1)^i`（v の点、x の番号 i）の、1 ステップ（`νΔt/h² = fac`）の倍率。"""
    O, Z, AV, AT, F = a_parts(n, nu)
    v = np.zeros((2, n, n))
    v[1] = ((-1.0) ** np.arange(n))[:, None]
    w = Z.T @ v.reshape(-1)
    assert abs(np.linalg.norm(w) - np.linalg.norm(v)) <= 1e-9 * np.linalg.norm(v)      # 発散 0 の中に在る
    return float(np.linalg.norm(a_phi(method, AV, AT, fac / (nu * n * n)) @ w) / np.linalg.norm(w))


# ----------------------------------------------------------- (b) 密度が変わる -----------------------------------------------------------
def rho_pts(n, t, c):
    xu, yu, xv, yv = P115.pts(n)
    r0 = lambda x, y: np.exp(c * np.sin(KW * (x - W[0] * t) + 0.7) * np.cos(KW * (y - W[1] * t) + 0.3))   # noqa: E731
    return np.concatenate([r0(xu, yu).ravel(), r0(xv, yv).ravel()])


def flux_pts(n, t, c):
    r = rho_pts(n, t, c)
    m2 = n * n
    return np.concatenate([r[:m2] * W[0], r[m2:] * W[1]])


def b_forcing(n, t, c, mu):
    xu, yu, xv, yv = P115.pts(n)
    e = math.exp(-t)
    r = rho_pts(n, t, c)
    m2 = n * n
    out = []
    for (x, y, comp) in ((xu, yu, 0), (xv, yv, 1)):
        sx, cx, sy, cy = np.sin(KW * x), np.cos(KW * x), np.sin(KW * y), np.cos(KW * y)
        if comp == 0:
            u, ux, uy = sx * cy, KW * cx * cy, -KW * sx * sy
        else:
            u, ux, uy = -cx * sy, KW * sx * sy, -KW * cx * cy
        rr = (r[:m2] if comp == 0 else r[m2:]).reshape(n, n)
        out.append((rr * e * (-u + W[0] * ux + W[1] * uy) + mu * 2 * KW * KW * e * u).ravel())
    return np.concatenate(out)


def b_exact(n, t):
    return P115.u_exact(n, t)


class B:
    """(b) の 1 本：格子 n、密度比 ratio、粘性 mu、ステップ数 steps。"""

    def __init__(self, n, ratio, mu, steps):
        self.n, self.c, self.mu, self.steps, self.tau = n, 0.5 * math.log(ratio), mu, steps, T_END / steps
        self.O = P115.ops(n)
        self.Dr = self.O["D"][:-1]                       # 周期の圧力の定数の分（行の和が 0）を 1 行落とす：核は同じ
        self.Lap = P115.lap2(self.O)
        self.one = np.ones(2 * n * n)
        ms = [rho_pts(n, 0.0, self.c)]
        for k in range(steps):
            ms.append(ms[-1] - self.tau * (P115.adv(self.O, flux_pts(n, (k + 0.5) * self.tau, self.c), "c") @ self.one))
        self.m = ms
        self.mmin = float(min(x.min() for x in ms) / ms[0].min())       # 離散の質量の最小 ÷ 始めの最小（0.2 以下は退化：読まない）
        self.bad = self.mmin <= 0.2

    def solve(self, name, tau, s0, Ss, LVs, s1, rhs, fs=None):
        """g の形の 1 ステップ（段の √質量 Ss、段の作用素 L + V の並び LVs、端の √質量）。rhs：g（列か行列）。fs：段の力（点の値）の並び。"""
        At, b = TAB[name]
        ns, nu_, nc = b.size, s0.size, self.Dr.shape[0]
        nb = nu_ + nc
        big = np.zeros((ns * nb, ns * nb))
        R = np.zeros((ns * nb,) + rhs.shape[1:])
        for i in range(ns):
            Ai = LVs[i] / Ss[i][:, None] / Ss[i][None, :]
            Ci = self.Dr / Ss[i][None, :]
            r0 = i * nb
            big[r0:r0 + nu_, r0:r0 + nu_] += np.eye(nu_)
            big[r0:r0 + nu_, r0 + nu_:r0 + nb] = Ci.T
            for j in range(ns):
                c0 = j * nb
                big[r0:r0 + nu_, c0:c0 + nu_] -= tau * At[i, j] * Ai
                big[r0 + nu_:r0 + nb, c0:c0 + nu_] += tau * At[i, j] * Ci
            R[r0:r0 + nu_] = Ai @ rhs
            if fs is not None:
                R[r0:r0 + nu_] += (fs[i] / Ss[i]).reshape((-1,) + (1,) * (rhs.ndim - 1))
            R[r0 + nu_:r0 + nb] = -(Ci @ rhs)
        sol = np.linalg.solve(big, R)
        out = rhs + tau * sum(b[i] * sol[i * nb:i * nb + nu_] for i in range(ns))
        C1 = self.Dr / s1[None, :]
        return out - C1.T @ np.linalg.solve(C1 @ C1.T, C1 @ out)

    def step(self, arr, k, rhs, force=False):
        """ステップ k（t_k → t_{k+1}）。返す：(写像を当てた物, s₀, s₁)。arr："A1m"・"A3"・"A2:S-b"・"A2:S-a"。"""
        n, tau, t = self.n, self.tau, k * self.tau
        zero = np.zeros_like(self.Lap)
        if arr.startswith("A2"):
            name = arr.split(":")[1]
            cs = TAB[name][0].sum(axis=1)
            s0, s1 = np.sqrt(rho_pts(n, t, self.c)), np.sqrt(rho_pts(n, t + tau, self.c))
            Ss = [np.sqrt(rho_pts(n, t + ci * tau, self.c)) for ci in cs]
            LVs = [-P115.adv(self.O, flux_pts(n, t + ci * tau, self.c), "s") + self.mu * self.Lap for ci in cs]
            fs = [b_forcing(n, t + ci * tau, self.c, self.mu) for ci in cs] if force else None
            return self.solve(name, tau, s0, Ss, LVs, s1, rhs, fs), s0, s1
        s0, s1 = np.sqrt(self.m[k]), np.sqrt(self.m[k + 1])
        Sm = 0.5 * (s0 + s1)
        LT = -P115.adv(self.O, flux_pts(n, t + 0.5 * tau, self.c), "s")
        fm = [b_forcing(n, t + 0.5 * tau, self.c, self.mu)] if force else None
        if arr == "A1m":
            return self.solve("MID", tau, s0, [Sm], [LT + self.mu * self.Lap], s1, rhs, fm), s0, s1
        x = self.solve("S-a", 0.5 * tau, s0, [s0, s0], [self.mu * self.Lap] * 2, s0, rhs) if self.mu > 0 else rhs
        x = self.solve("MID", tau, s0, [Sm], [LT + zero], s1, x, fm)
        x = self.solve("S-a", 0.5 * tau, s1, [s1, s1], [self.mu * self.Lap] * 2, s1, x) if self.mu > 0 else x
        return x, s0, s1

    def props(self, arr):
        """全てのステップの最大：(ノルム − 1, 運動量の残り x・y の大きい方, 一様な流れの残り, 総質量の変化 ÷ 総質量, 質量の最小 ÷ 始めの最小)。"""
        n, m2 = self.n, self.n * self.n
        if self.bad:
            return (float("nan"),) * 4 + (self.mmin,)
        I = np.eye(2 * m2)
        ex, ey = np.concatenate([np.ones(m2), np.zeros(m2)]), np.concatenate([np.zeros(m2), np.ones(m2)])
        cu = W[0] * ex + W[1] * ey
        w = [-9.0, 0.0, 0.0]
        for k in range(self.steps):
            Phi, s0, s1 = self.step(arr, k, I)
            C0 = self.Dr / s0[None, :]
            Pi = I - C0.T @ np.linalg.solve(C0 @ C0.T, C0)
            w[0] = max(w[0], float(np.linalg.norm(Phi @ Pi, 2)) - 1.0)
            for e in (ex, ey):
                w[1] = max(w[1], float(np.linalg.norm(Phi.T @ (s1 * e) - s0 * e) / np.linalg.norm(s0 * e)))
            w[2] = max(w[2], float(np.abs((Phi @ (s0 * cu)) / s1 - cu).max()))
        dm = abs(float(self.m[-1].sum() - self.m[0].sum())) / float(self.m[0].sum())
        return w[0], w[1], w[2], dm, self.mmin

    def march(self, arr):
        """製造解の力つきで t = T まで。返す：速度（点の値）。"""
        s = np.sqrt(self.m[0]) if not arr.startswith("A2") else np.sqrt(rho_pts(self.n, 0.0, self.c))
        g = s * b_exact(self.n, 0.0)
        for k in range(self.steps):
            g, s0, s1 = self.step(arr, k, g, force=True)
        return g / s1


def b_order(arr, n, ratio, mu, steps3):
    us = [B(n, ratio, mu, st).march(arr) for st in steps3]
    d = [float(np.abs(us[i] - us[i + 1]).max()) for i in range(len(us) - 1)]
    return d, float(np.abs(us[-1] - b_exact(n, T_END)).max())


# ----------------------------------------------------------- 道具の行 -----------------------------------------------------------
def m0_print():
    n = 8
    for meth in METH_A:
        e = [a_time_error(meth, n, st) for st in (8, 16, 32)]
        print("(M0)(a) N = %d・%s：時間の誤差 %s（比 %.3f・%.3f）｜ノルム − 1（ν = 0.05：CFL 0.5・5・50）%s、（ν = 0）%s｜硬い粘性のモードの倍率 %.2e"
              % (n, meth, "・".join("%.4e" % x for x in e), e[0] / e[1], e[1] / e[2], "・".join("%+.1e" % a_norm(meth, n, NU, c) for c in (0.5, 5.0, 50.0)),
                 "・".join("%+.1e" % a_norm(meth, n, 0.0, c) for c in (0.5, 5.0, 50.0)), a_stiff(meth, n)))
    n = 6
    for ratio in (3.0, 10.0, 100.0):
        for nn in (6, 8):
            print("(M0)(b) 離散の質量の最小 ÷ 始めの最小（N = %d・密度比 %.0f、4・8 ステップ）：%s" % (nn, ratio, "・".join("%.3f" % B(nn, ratio, 0.05, st).mmin for st in (4, 8))))
    for ratio in (3.0, 10.0):
        for arr in ("A1m", "A3", "A2:S-b", "A2:S-a"):
            row = []
            for st in (4, 8):
                bb = B(n, ratio, 0.05, st)
                p = bb.props(arr)
                row.append(("%d：退化（質量の最小の比 %.2f）" % (st, bb.mmin)) if bb.bad else "%d：ノルム − 1 %+.1e・運動量 %.1e・一様な流れ %.1e・総質量 %.1e（質量の最小の比 %.2f）" % ((st,) + p))
            print("(M0)(b) N = %d・密度比 %.0f・μ = 0.05・%s：%s" % (n, ratio, arr, "、".join(row)))
    for arr in ("A1m", "A3", "A2:S-b"):
        d, ex = b_order(arr, n, 3.0, 0.05, (4, 8, 16, 32))
        print("(M0)(b) N = %d・密度比 3・%s：逐次の差 %s（比 %.3f・%.3f）、32 ステップの製造解との差 %.3e" % (n, arr, "・".join("%.3e" % x for x in d), d[0] / d[1], d[1] / d[2], ex))


def tools():
    ok = {}
    d = max(abs(a_time_error("S-a", 8, st) - P115.time_error(8, "s", st)) for st in (8, 16))
    ok["K1"] = d <= 1e-12
    print("(K1) (a) の S-a の誤差 − `482_115` の `time_error`（N = 8、8・16 ステップ）%.1e  %s" % (d, "当たり" if ok["K1"] else "外れ"))
    n = 6
    bb = B(n, 1.0, 0.05, 4)
    I = np.eye(2 * n * n)
    Phi = bb.step("A1m", 0, I)[0]
    O, Z, AV, AT, F = a_parts(n, 0.05)
    Fb = flux_pts(n, 0.0, 0.0)                                           # 密度 1：流束 = 一様な W（発散 0）
    ATb = -(Z.T @ P115.adv(O, Fb, "s") @ Z)
    d2 = float(np.abs(Z.T @ Phi @ Z - rk_phi("MID", AV + ATb, bb.tau)).max())
    ok["K2"] = d2 <= 1e-10
    print("(K2) (b)・密度が一様：(A1m) の写像 − (a) の中点則の写像（Z の上。N = 6）%.1e  %s" % (d2, "当たり" if ok["K2"] else "外れ"))
    Fq = flux_pts(n, 0.1, 0.5 * math.log(100.0))
    Nc, Ns = P115.adv(O, Fq, "c"), P115.adv(O, Fq, "s")
    one = np.ones(2 * n * n)
    k3 = (float(np.abs(Ns + Ns.T).max()), float(np.abs(one @ Nc).max()), float(np.abs(-Ns @ one + 0.5 * (Nc @ one)).max()))
    ok["K3"] = max(k3) <= 1e-11
    print("(K3) (b) の作用素（密度比 100）：`N_s + N_sᵀ` %.1e、`1ᵀN_c` %.1e、`L1 + ½N_c1` %.1e  %s" % (k3 + ("当たり" if ok["K3"] else "外れ",)))
    p = B(n, 3.0, 0.05, 4).props("A2:S-b")
    ok["S1 感度"] = p[1] >= 1e-8 and p[2] >= 1e-8
    print("(S1 感度) (b)・(A2)・S-b（N = 6、密度比 3、4 ステップ）：運動量の残り %.2e、一様な流れの残り %.2e  %s" % (p[1], p[2], "当たり" if ok["S1 感度"] else "外れ"))
    m0_print()
    ok["M0"] = True
    return ok


def main():
    wa = max(a_norm(meth, 12, nu, cfl) for meth in ("A3", "A1m", "S-b") for nu in (0.0, NU) for cfl in (0.5, 5.0, 50.0))
    wb = [0.0, 0.0, 0.0, 0.0]
    for ratio in (3.0, 100.0):
        for mu in (0.0, 0.05):
            for st in (4, 8):
                bb = B(8, ratio, mu, st)
                if bb.bad:
                    print("    H1：(b) N = 8・密度比 %.0f・μ = %.2f・%d ステップは退化（質量の最小の比 %.3f）：読まない" % (ratio, mu, st, bb.mmin))
                    continue
                for arr in ("A1m", "A3"):
                    p = bb.props(arr)
                    wb = [max(wb[i], p[i]) for i in range(4)]
    hit = wa <= 1e-12 and wb[0] <= 1e-10 and wb[1] <= 1e-10 and wb[2] <= 1e-10 and wb[3] <= 1e-12
    print("H1：(a) ノルム − 1 の最大 %+.1e（18 組）。(b) ノルム − 1 %+.1e、運動量 %.1e、一様な流れ %.1e、総質量 %.1e（退化でない組だけ）  %s" % (wa, wb[0], wb[1], wb[2], wb[3], "当たり" if hit else "外れ"))
    keys = list(PRED)
    res = {keys[0]: hit}

    n = 12
    E = {meth: [a_time_error(meth, n, st) for st in (16, 32, 64)] for meth in METH_A}
    St = {meth: a_stiff(meth, n) for meth in METH_A}
    hit = all(3.7 <= r_ <= 4.3 for meth in METH_A for r_ in (E[meth][0] / E[meth][1], E[meth][1] / E[meth][2]))
    rel = {meth: E[meth][1] / E["S-a"][1] for meth in METH_A}
    hit = hit and (16 <= rel["A3"] <= 64) and (2 <= rel["A1m"] <= 8) and (1.5 <= rel["S-b"] <= 2.5)
    hit = hit and St["A3"] <= 1e-4 and St["S-b"] <= 1e-2 and St["S-a"] <= 1e-2 and St["A1m"] >= 0.99
    print("H2：%s  %s" % ("。".join("%s：誤差 %s（比 %.3f・%.3f）、S-a の %.2f 倍、硬いモードの倍率 %.2e" % (meth, "・".join("%.4e" % x for x in E[meth]), E[meth][0] / E[meth][1], E[meth][1] / E[meth][2], rel[meth], St[meth])
                                 for meth in METH_A), "当たり" if hit else "外れ"))
    res[keys[1]] = hit

    wb = [-9.0, 0.0, 0.0, 0.0]
    for ratio in (3.0, 10.0):
        for mu in (0.0, 0.05):
            for st in (4, 8):
                bb = B(8, ratio, mu, st)
                assert not bb.bad
                for arr in ("A1m", "A3"):
                    p = bb.props(arr)
                    wb = [max(wb[i], p[i]) for i in range(4)]
    hit = wb[0] <= 1e-10 and wb[1] <= 1e-10 and wb[2] <= 1e-10 and wb[3] <= 1e-12
    print("H3：(b) N = 8・密度比 3・10（16 組）：ノルム − 1 %+.1e、運動量 %.1e、一様な流れ %.1e、総質量 %.1e  %s" % (wb[0], wb[1], wb[2], wb[3], "当たり" if hit else "外れ"))
    res[keys[2]] = hit

    hit, rows = True, []
    for arr in ("A1m", "A3"):
        d, ex = b_order(arr, 8, 3.0, 0.05, (8, 16, 32, 64))
        hit = hit and all(3.6 <= r_ <= 4.4 for r_ in (d[0] / d[1], d[1] / d[2]))
        rows.append("%s：逐次の差 %s（比 %.3f・%.3f）" % (arr, "・".join("%.3e" % x for x in d), d[0] / d[1], d[1] / d[2]))
    for ratio in (3.0, 10.0):
        p = B(8, ratio, 0.05, 8).props("A2:S-b")
        hit = hit and p[1] >= 1e-5 and p[2] >= 1e-5
        rows.append("(A2)・S-b・密度比 %.0f：運動量 %.2e、一様な流れ %.2e" % (ratio, p[1], p[2]))
    print("H4：%s  %s" % ("。".join(rows), "当たり" if hit else "外れ"))
    res[keys[3]] = hit
    return res


def measure_spec():
    """測るだけ：86 節の仕様の表に写す数（実験の配置そのもの：(a) N = 12、(b) N = 12）。"""
    n = 12
    print("—— (a) 単相：N = 12、ν = 0.05、T = 0.25 ——")
    for meth in METH_A:
        e = [a_time_error(meth, n, st) for st in (8, 16, 32, 64)]
        print("(a) %s：時間の誤差（ステップ数 8・16・32・64）%s、比 %s｜ノルム − 1（ν = 0.05：CFL 0.5・5・50）%s、（ν = 0）%s｜硬い粘性のモードの倍率 %.3e"
              % (meth, "・".join("%.4e" % x for x in e), "・".join("%.3f" % (e[i] / e[i + 1]) for i in range(3)), "・".join("%+.1e" % a_norm(meth, n, NU, c) for c in (0.5, 5.0, 50.0)),
                 "・".join("%+.1e" % a_norm(meth, n, 0.0, c) for c in (0.5, 5.0, 50.0)), a_stiff(meth, n)))
    O, Z, AV, AT, F = a_parts(n, NU)
    print("(a) 空間の誤差（時間について厳密。79.5 節の V-4 の N = 12 の値）%.4e。運ぶ場の最大 %.4f（CFL = 最大 × Δt × N）" % (P115.space_error(n, "s")[0], float(np.abs(F).max())))
    print("—— (b) 密度が滑らかに変わる：N = 12、μ = 0.05、T = 0.25 ——")
    for ratio in (3.0, 10.0):
        for st in (8, 16):
            bb = B(n, ratio, 0.05, st)
            for arr in ("A1m", "A3", "A2:S-b", "A2:S-a"):
                p = bb.props(arr)
                print("(b) 密度比 %.0f・%d ステップ・%s：ノルム − 1 %+.2e、運動量の残り %.2e、一様な流れの残り %.2e、総質量の変化 %.1e（質量の最小の比 %.3f）" % ((ratio, st, arr) + p))
    for arr in ("A1m", "A3", "A2:S-b"):
        d, ex = b_order(arr, n, 3.0, 0.05, (8, 16, 32, 64))
        print("(b) 密度比 3・%s：逐次の差（8-16・16-32・32-64）%s、比 %.3f・%.3f。64 ステップの製造解との差 %.3e" % (arr, "・".join("%.4e" % x for x in d), d[0] / d[1], d[1] / d[2], ex))


def a_march_split(place, n, steps, nu=NU, forced=True):
    """(A3) の、右辺の置き場所を替えた形（B の #145 7459432766 の 2：切り分け 1 つ。置き方は、流す前にここで固定）。
    place = "中"：右辺の全部を中点則の部分に（86.1 節の仕様）。
    place = "釣"：**釣り合う置き方**：右辺を `f = f_T + f_V` に分ける。`f_V = −νΔu_製造解`（粘性の項と釣り合う分）は、2 つの粘性の半ステップに（S-a の段の時刻で）、
                  `f_T = (u_製造解)_t + (w·∇)u_製造解`（運ぶ項・時間の変化と釣り合う分）は、中点則の部分に（時刻 t_n + Δt/2）。
    forced = False：右辺 0（始めの値は同じ：自由な減衰）。"""
    O, Z, AV, AT, F = a_parts(n, nu)
    gA = Z.T @ P115.forcing0(n, nu)
    gT = Z.T @ P115.forcing0(n, 0.0)                                     # ν = 0 の右辺：u_t + (w·∇)u の分
    gV = gA - gT                                                        # −νΔu の分
    if not forced:
        gA, gT, gV = 0 * gA, 0 * gT, 0 * gV
    z = Z.T @ P115.u_exact(n, 0.0)
    tau = T_END / steps
    I = np.eye(z.size)
    Mi, Mp = np.linalg.inv(I - 0.5 * tau * AT), I + 0.5 * tau * AT
    Rv = rk_phi("S-a", AV, 0.5 * tau)
    for k in range(steps):
        t = k * tau
        if place == "中":
            z = Rv @ z
            z = Mi @ (Mp @ z + tau * gA * math.exp(-(t + 0.5 * tau)))
            z = Rv @ z
        else:
            z = P117.step_rk("S-a", lambda s_: AV, z, 0.5 * tau, 1, lambda s_, t0=t: gV * math.exp(-(t0 + s_)))
            z = Mi @ (Mp @ z + tau * gT * math.exp(-(t + 0.5 * tau)))
            z = P117.step_rk("S-a", lambda s_: AV, z, 0.5 * tau, 1, lambda s_, t0=t + 0.5 * tau: gV * math.exp(-(t0 + s_)))
    return z


def measure_split():
    """測るだけ：(A3) の時間の誤差の、いまの形に対する倍率の出所（右辺 0 の時／右辺の置き場所）。N = 12、ν = 0.05、T = 0.25。"""
    from scipy.linalg import expm
    n = 12
    O, Z, AV, AT, F = a_parts(n, NU)
    z0 = Z.T @ P115.u_exact(n, 0.0)
    zT = P115.space_error(n, "s")[1]                                     # 右辺つきの、時間について厳密な半離散の解
    zF = expm((AV + AT) * T_END) @ z0                                    # 右辺 0 の、時間について厳密な解
    err = lambda z, ref: float(np.abs(Z @ (z - ref)).max())            # noqa: E731
    for st in (16, 32, 64):
        tau = T_END / st
        sa = err(a_march("S-a", n, st), zT)
        mid = err(a_march("A1m", n, st), zT)
        a3m, a3b = err(a_march_split("中", n, st), zT), err(a_march_split("釣", n, st), zT)
        print("右辺つき・%d ステップ：S-a %.4e｜(A1m) %.4e（%.2f 倍）｜(A3)・右辺は中点則だけ %.4e（%.2f 倍）｜(A3)・釣り合う置き方 %.4e（%.2f 倍）" % (st, sa, mid, mid / sa, a3m, a3m / sa, a3b, a3b / sa))
        fsa = err(rk_phi("S-a", AV + AT, tau) @ z0 if st == 1 else np.linalg.matrix_power(rk_phi("S-a", AV + AT, tau), st) @ z0, zF)
        fmid = err(np.linalg.matrix_power(rk_phi("MID", AV + AT, tau), st) @ z0, zF)
        fa3 = err(a_march_split("中", n, st, forced=False), zF)
        print("右辺 0・%d ステップ（自由な減衰）：S-a %.4e｜(A1m) %.4e（%.2f 倍）｜(A3) %.4e（%.2f 倍）。解の大きさ %.3e" % (st, fsa, fmid, fmid / fsa, fa3, fa3 / fsa, float(np.abs(Z @ zF).max())))


def sa_fast(Az, g, z, steps):
    """S-a（いまの形）を、定数の行列・右辺 `g e^{−t}` に。行列の分解は 1 回。"""
    from scipy.linalg import lu_factor, lu_solve
    GAM = P115.GAM
    tau = T_END / steps
    lu = lu_factor(np.eye(Az.shape[0]) - GAM * tau * Az)
    for k in range(steps):
        t = k * tau
        Z1 = lu_solve(lu, z + GAM * tau * g * math.exp(-(t + GAM * tau)))
        K1 = (Z1 - z) / (GAM * tau)
        z = lu_solve(lu, z + (1 - GAM) * tau * K1 + GAM * tau * g * math.exp(-(t + tau)))
    return z


def measure_v4():
    """測るだけ（A の #518 7462432782 の 1）：79.5 節の V-4 を、本（S-a・4096 ステップ）で読む時の数。主（歪対称）と対照（保存）。"""
    sl = lambda e0, e1, n0, n1: math.log(e0 / e1) / math.log(n1 / n0)   # noqa: E731
    for form, nm in (("s", "主（歪対称）"), ("c", "対照（保存）")):
        E, Ex = {}, {}
        for n in (16, 24, 32):
            O, Z, Az, F = P115.reduced(n, form)
            g, z0, ue = Z.T @ P115.forcing0(n), Z.T @ P115.u_exact(n, 0.0), P115.u_exact(n, T_END)
            Ex[n] = P115.space_error(n, form)[0]
            for st in ((2048, 4096) if n == 32 else (4096,)):
                E[(n, st)] = float(np.abs(Z @ sa_fast(Az, g, z0, st) - ue).max())
        print("V-4・%s：S-a・4096 ステップの誤差（N = 16・24・32）%s、傾き %.3f・%.3f｜時間について厳密 %s｜前提：N = 32 の 2048 ステップ %.6e、(e(2048) − e(4096)) ÷ e(4096) = %+.2e｜丸めの積もり 1.3e-16 × 4096 ÷ e(32) = %.1e"
              % (nm, "・".join("%.6e" % E[(n, 4096)] for n in (16, 24, 32)), sl(E[(16, 4096)], E[(24, 4096)], 16, 24), sl(E[(24, 4096)], E[(32, 4096)], 24, 32),
                 "・".join("%.6e" % Ex[n] for n in (16, 24, 32)), E[(32, 2048)], (E[(32, 2048)] - E[(32, 4096)]) / E[(32, 4096)], 1.3e-16 * 4096 / E[(32, 4096)]))


def measure_v7():
    """測るだけ（同 3）：V-7（時間で変わる運ぶ場 `F(t) = F₀ + cos(Ωt) F₁`。運ぶ場の時刻を、段の時刻で／ステップの始めで）。`482_115` の `--measure extra` の (d) と同じ配置。"""
    n, Om = 12, 20.0
    O = P115.ops(n)
    Z = O["Z"]
    F0 = Z @ (Z.T @ P115.w_exact(n))
    F1 = Z @ (Z.T @ P115.w_exact(n, amp=1.0, mean=(0.0, 0.0), ph=(2.1, 1.3)))
    A0, A1 = Z.T @ (NU * P115.lap2(O) - P115.adv(O, F0, "s")) @ Z, -Z.T @ P115.adv(O, F1, "s") @ Z
    z0 = Z.T @ P115.u_exact(n, 0.0)

    def run(steps, frozen):
        tau = T_END / steps
        A = (lambda t: A0 + math.cos(Om * (math.floor(t / tau - 1e-9) * tau)) * A1) if frozen else (lambda t: A0 + math.cos(Om * t) * A1)
        return P115.sdirk(A, z0, tau, steps)
    ref = run(2048, False)
    print("V-7 の配置：N = 12、ν = 0.05、右辺 0、始めの値 = 製造解の t = 0 の値（射影）、T = 0.25、Ω = 20、F₁ の最大 %.4f、F₀ の最大 %.4f" % (float(np.abs(F1).max()), float(np.abs(F0).max())))
    for frozen in (False, True):
        xs = [run(st, frozen) for st in (16, 32, 64, 128)]
        e = [float(np.abs(Z @ (x - ref)).max()) for x in xs]
        d = [float(np.abs(Z @ (xs[i] - xs[i + 1])).max()) for i in range(3)]
        print("V-7・運ぶ場の時刻＝%s：細かい解（段の時刻・2048 ステップ）との差 %s（比 %s）｜逐次の差（16-32・32-64・64-128）%s（比 %.3f・%.3f）"
              % ("ステップの始め" if frozen else "段の時刻", "・".join("%.4e" % v for v in e), "・".join("%.2f" % (e[i] / e[i + 1]) for i in range(3)),
                 "・".join("%.4e" % v for v in d), d[0] / d[1], d[1] / d[2]))


def measure_v1():
    """測るだけ（同 4）：V-1（乱数の q と、射影した乱数の運ぶ場）。`482_115` の道具の行 S1 と同じ種（`rand_fields(12, 1)`）。"""
    for n, seed in ((12, 1), (16, 1)):
        O, q, Fp, Fr = P115.rand_fields(n, seed)
        den = float(q @ q) * float(np.abs(Fp).max()) * n
        vs, vc = abs(float(q @ P115.adv(O, Fp, "s") @ q)) / den, abs(float(q @ P115.adv(O, Fp, "c") @ q)) / den
        print("V-1・N = %d・種 %d：`|qᵀN q| ÷ (‖q‖² ‖F‖_∞/h)`：歪対称 %.2e、保存 %.6e。‖F‖_∞ = %.6f、‖q‖² = %.6f、離散の発散の最大 %.1e" % (n, seed, vs, vc, float(np.abs(Fp).max()), float(q @ q), float(np.abs(O["D"] @ Fp).max())))


def measure_diffs():
    """測るだけ：A が本で読める形の数（逐次の差、一様な流れから始めた 1 ステップ目の乱れ）。配置は 86 節の仕様と同じ（N = 12）。"""
    n = 12
    O, Z, AV, AT, F = a_parts(n, NU)
    for meth in METH_A:
        us = [Z @ a_march(meth, n, st) for st in (8, 16, 32, 64)]
        d = [float(np.abs(us[i] - us[i + 1]).max()) for i in range(3)]
        print("(a) %s：逐次の差（8-16・16-32・32-64 ステップ。両成分の最大）%s、比 %.3f・%.3f。64 ステップの製造解との差 %.4e"
              % (meth, "・".join("%.4e" % x for x in d), d[0] / d[1], d[1] / d[2], float(np.abs(us[-1] - P115.u_exact(n, T_END)).max())))
    m2 = n * n
    cu = np.concatenate([np.full(m2, W[0]), np.full(m2, W[1])])
    for ratio in (3.0, 10.0):
        for st in (8, 16):
            bb = B(n, ratio, 0.05, st)
            row = []
            for arr in ("A1m", "A3", "A2:S-b", "A2:S-a"):
                s0 = np.sqrt(bb.m[0]) if not arr.startswith("A2") else np.sqrt(rho_pts(n, 0.0, bb.c))
                g1, _s0, s1 = bb.step(arr, 0, s0 * cu)
                row.append("%s %.3e" % (arr, float(np.abs(g1 / s1 - cu).max())))
            print("(b) 密度比 %.0f・%d ステップ：一様な流れ (1, 0.5) から始めた 1 ステップ目の、速度の乱れの最大：%s" % (ratio, st, "、".join(row)))


def measure_bbook():
    """測るだけ：(b) の本で A が読める形の数（A の #518 7464193385）。配置は 86.3 節と同じ（N = 12、μ = 0.05、T = 0.25）。
    B-3・B-4 の「場ごとの値」：始めの場 ＝ 製造解の t = 0 の点の値（`b_exact(n, 0)`）、右辺 0 で T まで。ステップ n → n + 1 ごとに
      運動量：`r = |Σ m_{n+1} u_{n+1} − Σ m_n u_n| ÷ (√(Σ m_n) × √(Σ m_n (u_n² + v_n²)))`（成分 x・y ごと。Σ は、その成分の点の上。分母の 1 つ目は、その成分の点の質量の和の平方根＝`‖s_n e‖₂`、2 つ目は `‖g_n‖₂`）。
      エネルギー：`Σ m_{n+1}(u_{n+1}² + v_{n+1}²) ÷ Σ m_n (u_n² + v_n²) − 1`。
      質量 m は、(A1m)・(A3) では離散の質量（差分で進めた物）、(A2) では解析の密度の点の値。全てのステップの最大を印字する。
    B-5 の密度比 10 の行（記録の行）。"""
    n = 12
    m2 = n * n
    ex, ey = np.concatenate([np.ones(m2), np.zeros(m2)]), np.concatenate([np.zeros(m2), np.ones(m2)])
    for ratio in (3.0, 10.0):
        for st in (8, 16):
            bb = B(n, ratio, 0.05, st)
            for arr in ("A1m", "A3", "A2:S-b", "A2:S-a"):
                s = np.sqrt(bb.m[0]) if not arr.startswith("A2") else np.sqrt(rho_pts(n, 0.0, bb.c))
                g = s * b_exact(n, 0.0)
                wr, we = 0.0, -9.0
                for k in range(st):
                    g1, s0, s1 = bb.step(arr, k, g)
                    for e in (ex, ey):
                        wr = max(wr, abs(float(e @ (s1 * g1) - e @ (s0 * g))) / (float(np.linalg.norm(s0 * e)) * float(np.linalg.norm(g))))
                    we = max(we, float(g1 @ g1) / float(g @ g) - 1.0)
                    g = g1
                p_ = bb.props(arr)
                print("(b) 密度比 %.0f・%d ステップ・%s：〔場ごと：始めの場 ＝ 製造解の t = 0、右辺 0〕運動量の変化 r の最大 %.3e、エネルギーの比 − 1 の最大 %+.3e｜〔作用素〕運動量の残り %.3e、`‖ΦΠ‖₂ − 1` %+.2e"
                      % (ratio, st, arr, wr, we, p_[1], p_[0]))
    for arr in ("A1m", "A3", "A2:S-b"):
        d, ex_ = b_order(arr, n, 10.0, 0.05, (8, 16, 32, 64))
        print("(b) 密度比 10・%s：逐次の差（8-16・16-32・32-64）%s、比 %.3f・%.3f。64 ステップの製造解との差 %.3e" % (arr, "・".join("%.4e" % x for x in d), d[0] / d[1], d[1] / d[2], ex_))


if __name__ == "__main__":
    entry10(tools, main, {"spec": measure_spec, "diffs": measure_diffs, "split": measure_split, "v4": measure_v4, "v7": measure_v7, "v1": measure_v1, "bbook": measure_bbook}, PRED, TOOLS, __file__)
