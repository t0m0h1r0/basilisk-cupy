"""#482 順 122（B 7458904511〔本文は「順 120」〕。行：G7・G2）：保存・エネルギーの安定・時間 2 次・硬い成分の減衰を、`g = √m u` の形で、どこまで同時に満たせるか。#518 の 85 節。門つき（`_template.entry9`）。
模型：`482_119_energy_varmass.py` の物（12 個の制御体積の輪、拘束 3 本。「滑らか」と「帯」。**二相の流れではない。空間の方式に依らない代数**）。
組み方（**既に在る時間の方式の、並べと組み方だけ。新しい方式は作っていない**）
  (A1) `(s, g)` の組に、同じ Runge–Kutta（段の √質量 `S_i` は `ṡ = −Δ𝓕/(2s)` の段。終わりの質量は `s_{n+1}²`：この組み方では、質量も方式が進める）。
  (A2) 質量は保存の形で別に進め（模型では、厳密な値）、`g` だけに方式を当てる：`S_i = √m(t_n + c_iΔt)`、終わりは `√m(t_{n+1})`。
  (A1m) (A1) の中点則で、流束をステップの時間平均に取った物（＝ #507 の形：`S = ½(s_n + s_{n+1})`。質量は保存の更新そのもの）。
  (A3) 対称な分けた組み（Strang）：[質量を止めた、粘性 + 拘束の半ステップ（L 安定の方式：S-a か S-b）] → [運ぶ項 + 拘束の 1 ステップ（A1m。粘性なし）] → [新しい質量で、粘性 + 拘束の半ステップ]。
  流束は、段の時刻の値（ステップの中の値：ステップの端では、中へ 1e-9 Δt ずらして取る。帯〔縁が面の上から始まる〕では、ステップの中で一定）。
読む量（1 ステップの写像 Φ〔g の上〕。s₀・s₁：その組み方が持つ、ステップの端の √質量）
  ノルム `‖Φ Π₀‖₂`（エネルギー）／運動量の残り `‖Π₀(Φᵀs₁ − s₀)‖ ÷ ‖s₀‖`／一様な流れの残り `max|Φs₀ ÷ s₁ − 1|`（速度の単位）／質量の残り（(A1) だけ：`Σ s_n²` の変化 ÷ 動いた質量）／
  時間の誤差（滑らか・ν = 0.05・θ = 0、基準は 119 の台本の `ref_u`）／硬い粘性の成分の倍率（ν = 1e6、8 ステップの 1 ステップ目：発散 0 の中の、粘性の作用素の最大の固有ベクトルに Φ を当てた大きさ）。
道具の行（`--tools`）
  (K1) この台本の `gstep`（段の質量・流束を引数で渡す）が、119 の台本の `step_map`（g の形・「厳密」）と同じ行列：S-b・L3C・MID、滑らか、差 ≤ 1e-9
       （この台本は、ステップの端の段の流束を 1e-9 Δt だけ中へずらして取る：L3C で 1e-11 の程度の差が出る。式の誤りなら 1e-2 の程度）。
  (K2) `(s)` の段のニュートン法が、119 の台本の不動点の反復と同じ値（滑らか：S-b・G2 で差 ≤ 1e-12。L3C は、段がステップの端に在り、この台本は流束を 1e-9 Δt ずらして取るので ≤ 1e-9
       〔線の直し（読む行の前）：はじめは 3 つとも 1e-12 と置いて、L3C の 2.9e-12 で外れた。K1 と同じ、ずらしの分〕）。帯（密度比 1e3）の解で、質量の恒等式（補題 119-2 (a)）の残り ÷ 質量 ≤ 1e-12。
  (K3) 既知の答え：(A1m)（#507 の形）は、帯（密度比 1e3・1e6）で、運動量の残り・一様な流れの残りが、どちらも 1e-9 以下。
  (S1 感度) 運動量・一様な流れの物差しが違反を見る：(A2)・S-b・滑らか・8 ステップで、どちらも 1e-8 以上。
  (S2 感度) 質量の物差しが違反を見る：(A1)・S-b・滑らか・8 ステップで、総質量の変化 ≤ −1e-10（補題 119-2 (a) の符号：減る）。
  (S3 感度) 硬い成分の物差しが、減衰しない方式を見る：(A1m) の倍率 ≥ 0.9（中点則：`R(∞) = −1`）。
  (M0) 最小の組（印字）：下の `m0_print`。
見込み：下の PRED。**段 1（a5fed0b〜9099231）は、代数の見込み Z1 だけ。段 2（このコミット）で、M0 の印字を見た後に、Z2〜Z4 を足して固定した。**

実行の記録
  2026-12-06 段 1 `--tools`：a5fed0b で K2 外れ（ニュートン法 − 不動点 2.9e-12）。4e4b5a2（止め方を丸めまでに）でも同じ：原因は、L3C の段の流束の 1e-9 Δt のずらし（K2 の注）。
    9099231（K2 の L3C の線を 1e-9 に）で 7 行とも当たり：K1 4.9e-13、K2 0・2.9e-12・1.4e-16、K3 2.1e-14、S1 1.02e-05・3.07e-05、S2 −1.862e-06、S3 0.9999。M0 の数は 85 節の表。
  段 2（89204f9）`--read`：門が「流さない」（Z2 の欄「床」が文だった）。8314929（数 1e5 に：線・見積もりは同じ）で流した：見込み 4 本、外れ 0 本。`--ack … 0`。
    Z1 ノルム − 1 +6.7e-16、線に合わないステップ 0。Z2 (A1m)：比 3.997・3.999、帯の残り 2.2e-16・2.8e-14、倍率 0.9999。(A3)〔S-a〕〔S-b〕：比 3.997・3.999、帯 3.4e-16・2.8e-14、倍率 0.0000。
    Z3 運動量 1.58e-02〜5.68e-02、一様な流れ 0.775〜31.4（16 組）。Z4 ρ* = 0.975311：密度比 1e2 の 3 組は解けた（質量 −1.36e-03・−7.72e-05・−1.98e-06）、1e4・1e5 の 6 組は解けない。
  測るだけの行 `--measure leak`（8314929）・`--measure ie`（989994d）：数は 85.3 節・85.5 節の表（保存の形の陰的 Euler：帯・密度比 1e6 でノルム − 1 ≤ 6.7e-16、運動量 ≤ 2.9e-16、時間の比 1.993・1.997、倍率 0.0000）。
"""
from __future__ import annotations

import importlib.util
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry9  # noqa: E402

_spec = importlib.util.spec_from_file_location("p119", os.path.join(_here, "482_119_energy_varmass.py"))
Q = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(Q)
TAB, NC, MC, T_END = Q.TAB, Q.NC, Q.MC, Q.T_END
TA1, TA2, TA3 = "(A1)：(s, g) に同じ方式", "(A2)：質量は保存の形で別に、g だけに方式", "(A1m)・(A3)：中点則（#507 の形）と、それを挟む分けた組み"

TOOLS = {
    "K1": {"長さ": "1 ステップ（Δt = 1/8）"},
    "K2": {"長さ": "1 ステップ（滑らか Δt = 1/8、帯 Δt = 1/4）"},
    "K3": {"長さ": "ステップ数 4"},
    "S1 感度": {"長さ": "ステップ数 8"},
    "S2 感度": {"長さ": "ステップ数 8"},
    "S3 感度": {"長さ": "ステップ数 8 の 1 ステップ目"},
    "M0": {"長さ": "滑らか：ステップ数 8・16。帯：ステップ数 4・16（(A1)・S-b は 4・16・64）（印字だけ）"},
}

PRED = {
    "Z1 補題 122-1：ノルムが 1 以下で総質量が同じなら、「運動量を保つ」と「一様な流れを保つ」は同じ事（片方の残りが 0 なら、もう片方も 0）": {
        "線": "滑らか・帯（密度比 1e3）、ν = 0・0.05、θ = 0・1、ステップ数 4・16 の全てのステップ：全ての組でノルム ≤ 1 + 1e-9。"
              "(A1m)・(A3)：運動量の残り `‖Φᵀs₁ − s₀‖ ÷ ‖s₀‖` と、一様な流れの残り `‖Φs₀ − s₁‖ ÷ ‖s₀‖` が、どちらも 1e-9 以下。(A2) の S-b・L3C・MID：どちらも 1e-9 より大きい",
        "見積もり": "`‖Φ‖ ≤ 1`、`‖s₁‖ = ‖s₀‖ = σ` の時、`a = ‖Φᵀs₁ − s₀‖`、`b = ‖Φs₀ − s₁‖` について `a² ≤ b² + 2σb`、`b² ≤ a² + 2σa`（85.1 節の補題 122-1）：a = 0 ⇔ b = 0。"
                  "(A1m)・(A3) は一様な流れを保つ作り（b = 0）、(A2) は段の √質量が `s` の方式の段でないので b ≠ 0",
        "感度": "S1 感度",
        "時刻": "t = 0〜T = 1 の全てのステップ",
        "退化": "総質量が同じでない組み方（(A1) の M ≠ 0）は、この見込みの外",
        "床": "該当しない：0 との差を読む行",
        "型": [TA2, TA3],
        "軸": {"質量の模型": ["滑らか", "帯"], "粘性": [0.0, 0.05], "θ": [0.0, 1.0], "ステップ数": [4, 16]},
        "最小": {TA2: "該当しない：見積もりではなく、補題 122-1（代数）", TA3: "該当しない：見積もりではなく、補題 122-1（代数）"},
    },
    "Z2 (A1m)（#507 の形）と (A3)（それを、質量を止めた L 安定の半ステップで挟む）は、丸めの水準の保存・エネルギー・時間 2 次を同時に持つ。硬い粘性の成分を減らすのは (A3) だけ": {
        "線": "(i) 滑らか・ν = 0.05・θ = 0・1・ステップ数 16・32・64、(A1m)・(A3)〔S-a〕・(A3)〔S-b〕：ノルム ≤ 1 + 1e-12、運動量・一様な流れの残り ≤ 1e-12、θ = 0 の時間の誤差の比 2 つ（16 → 32、32 → 64）が [3.7, 4.3]。"
              "(ii) 帯・密度比 1e4・1e5・θ = 0・1・ν = 0・0.05・ステップ数 8・32：ノルム ≤ 1 + 1e-9、運動量・一様な流れの残り ≤ 1e-9。(iii) 硬い粘性の成分の倍率：(A3) の 2 つは 0.01 以下、(A1m) は 0.9 以上",
        "見積もり": "(A1m) は補題 119-1・119-2（M = 0）。(A3) は、3 つの部分のそれぞれがノルムを増やさず・一様な流れを保ち（粘性と拘束は、一様な場に働かない）、対称な組み（Strang）なので 2 次。"
                  "半ステップは L 安定（`R(∞) = 0`）。M0：比 3.99、ノルム − 1 ≤ 7e-16、残り ≤ 2e-14、倍率 0.000・1.000",
        "感度": "S1 感度",
        "時刻": "t = 0〜T = 1 の全てのステップ。時間の誤差は t = T",
        "退化": "無い。許しの幅 1e-9（帯）は、密度比 1e6 の丸め（M0：2e-14）の 5e4 倍、(A2) の残り（M0：1.6e-2 以上）の 1e-7",
        "床": 1e5,   # 時間の誤差：最小の読む量（64 ステップ：2e-5 の程度）÷ 基準の解の誤差（G2・512 ステップ：1e-10 の程度）
        "型": [TA3],
        "軸": {"密度比": [1e4, 1e5], "θ": [0.0, 1.0], "粘性": [0.0, 0.05], "ステップ数": [8, 16, 32, 64], "粘性の半ステップの方式": ["S-a", "S-b"]},
        "最小": {TA3: {"組": "M0：滑らか（θ = 0、8・16 ステップ、ν = 0 と 0.05）と帯（密度比 1e3・1e6、θ = 1、4・16 ステップ）の (A1m)・(A3)〔S-a・S-b〕（時間の誤差の比）", "値": 3.99, "式": 4.0,
                      "軸の値": {"密度比": [1e3, 1e6], "θ": [0.0, 1.0], "粘性": [0.0, 0.05], "ステップ数": [4, 8, 16], "粘性の半ステップの方式": ["S-a", "S-b"]}}},
    },
    "Z3 (A2)（質量は保存の形で別に、g だけに方式）は、帯で、運動量と一様な流れを保たない：残りは、刻みを細かくしても丸めに近づかない": {
        "線": "帯・密度比 1e4・1e5・θ = 1・ν = 0・ステップ数 8・32、S-b・L3C・R2A・MID：運動量の残り ≥ 1e-3、一様な流れの残り ≥ 0.1（速度の単位）。ノルムは 1 + 1e-9 以下",
        "見積もり": "段の √質量 `√m(t_n + c_iΔt)` は、`ṡ = −Δ𝓕/(2s)` の方式の段ではない（1 ステップで質量が何倍にもなる制御体積で、差が 1 の程度）。"
                  "M0（密度比 1e3・1e6、4・16 ステップ）：運動量の残り 1.6e-2〜8.3e-2、一様な流れの残り 0.53〜140。16 ステップの値 × (1/2)^0.7 を 32 ステップの目安に",
        "感度": "S1 感度",
        "時刻": "t = 0〜T = 1 の全てのステップ",
        "退化": "無い",
        "床": "該当しない：読む量（1e-3 以上）は、丸め（1e-14）の 1e11 倍",
        "型": [TA2],
        "軸": {"方式": ["S-b", "L3C", "R2A", "MID"], "密度比": [1e4, 1e5], "ステップ数": [8, 32]},
        "最小": {TA2: {"組": "M0：帯・θ = 1・(A2) の S-b・L3C・R2A・MID、密度比 1e3・1e6、4・16 ステップ（運動量の残りの最小：R2A・1e3・16 ステップ）", "値": 1.6e-2, "式": 1.0e-2,
                      "軸の値": {"方式": ["S-b", "L3C", "R2A", "MID"], "密度比": [1e3, 1e6], "ステップ数": [4, 16]}}},
    },
    "Z4 (A1) の S-b は、制御体積が 1 ステップで質量の ρ* = 0.975311 より多くを失うと、√質量の段の式に実数の解が無い（解ける ⇔ ρ < ρ*）": {
        "線": "帯・(A1)・S-b、密度比 1e2・1e4・1e5 × ステップ数 8・32・128 の 9 組：ニュートン法の「解けた・解けない」が、`ρ < ρ*`（ρ：1 ステップで出て行く質量 ÷ 始めの質量の最大）と、9 組とも一致。"
              "見込み：密度比 1e2 の 3 組は解ける（ρ = 0.925・0.756・0.436）、1e4・1e5 の 6 組は解けない（ρ ≥ 0.987）",
        "見積もり": "S-b の段は制御体積ごとの 2 次方程式：第 2 段の判別式 `c² − 2γρ m_n`（台本の `sb_disc`）が、ρ > ρ* で負。入って来る側（質量が増える）は、いつも解ける。M0：9 組（密度比 1e1・1e2・1e3 × 4・16・64 ステップ）で一致",
        "感度": "S2 感度",
        "時刻": "t = 0〜T = 1 の全てのステップ（1 つでも解けなければ「解けない」）",
        "退化": "ρ と ρ* の差が 0.005 より小さい組は読まない（線の 9 組には無い）",
        "床": "該当しない：解ける・解けないの 2 値",
        "型": [TA1],
        "軸": {"密度比": [1e2, 1e4, 1e5], "ステップ数": [8, 32, 128]},
        "最小": {TA1: {"組": "M0：帯・(A1)・S-b、密度比 1e1・1e2・1e3 × ステップ数 4・16・64（一致した組の数）", "値": 9, "式": 9,
                      "軸の値": {"密度比": [1e1, 1e2, 1e3], "ステップ数": [4, 16, 64]}}},
    },
}


# ----------------------------------------------------------- 部品 -----------------------------------------------------------
def gstep(P, name, tau, nu, theta, s0, Ss, Fs, s1):
    """g の形の 1 ステップ：段の √質量 Ss・段の流束 Fs・端の √質量 s0・s1 を、引数で渡す。返す：Φ（終わりの射影つき）。"""
    A, b = TAB[name]
    ns = b.size
    D, K = P["D"], P["K"]
    Aop = [(Q.Lmat(Fs[i], theta) - nu * K) / Ss[i][:, None] / Ss[i][None, :] for i in range(ns)]
    Cop = [D / Ss[i][None, :] for i in range(ns)]
    nb = NC + MC
    big = np.zeros((ns * nb, ns * nb))
    rhs = np.zeros((ns * nb, NC))
    for i in range(ns):
        r0 = i * nb
        big[r0:r0 + NC, r0:r0 + NC] += np.eye(NC)
        big[r0:r0 + NC, r0 + NC:r0 + nb] = Cop[i].T
        for j in range(ns):
            c0 = j * nb
            big[r0:r0 + NC, c0:c0 + NC] -= tau * A[i, j] * Aop[i]
            big[r0 + NC:r0 + nb, c0:c0 + NC] += tau * A[i, j] * Cop[i]
        rhs[r0:r0 + NC] = Aop[i]
        rhs[r0 + NC:r0 + nb] = -Cop[i]
    sol = np.linalg.solve(big, rhs)
    Phi = np.eye(NC) + tau * sum(b[i] * sol[i * nb:i * nb + NC] for i in range(ns))
    C1 = D / s1[None, :]
    return Phi - C1.T @ np.linalg.solve(C1 @ C1.T, C1 @ Phi)


def stage_flux(P, name, t, tau):
    c = TAB[name][0].sum(axis=1)
    return [P["F"](t + min(max(ci, 1e-9), 1 - 1e-9) * tau) for ci in c]


def newton_s(P, name, t, tau, s):
    """`ṡ = −Δ𝓕/(2s)` の段（制御体積ごとのニュートン法）。返す：(Ss, dS, s1, 解けたか)。"""
    A, b = TAB[name]
    ns = b.size
    dF = np.array([Q.dflux(F) for F in stage_flux(P, name, t, tau)])           # (ns, NC)
    c = A.sum(axis=1)
    S = np.array([np.sqrt(np.clip(s * s - c[i] * tau * dF[i], 1e-12, None)) for i in range(ns)])
    ok = False
    best = np.inf
    for _ in range(80):
        R = S - s[None, :] + tau * (A @ (dF / (2 * S)))
        rmax = float(np.abs(R / s[None, :]).max())
        if rmax <= 4e-16 or (rmax <= 1e-13 and rmax >= best):               # 丸めまで（下がらなくなったら止める）
            ok = True
            break
        best = min(best, rmax)
        J = np.eye(ns)[:, :, None] - tau * A[:, :, None] * (dF / (2 * S * S))[None, :, :]   # (i, j, セル)
        dx = np.linalg.solve(np.moveaxis(J, 2, 0), np.moveaxis(-R, 1, 0)[:, :, None])[:, :, 0]
        S = S + np.moveaxis(dx, 0, 1)
        if not np.isfinite(S).all() or (S <= 0).any():
            break
    dS = -dF / (2 * S)
    return [S[i] for i in range(ns)], [dS[i] for i in range(ns)], s + tau * (b @ dS), ok and bool((S > 0).all())


def sb_disc(rho):
    """S-b の √質量の段の式（制御体積 1 つ、ステップの中で流束が一定、`ρ = ΔtΔ𝓕 ÷ m_n`：1 ステップで出て行く質量の割合）の、第 2 段の判別式 ÷ m_n。負なら、実数の解が無い。
    第 1 段：`S₁² − sS₁ + γΔtΔ𝓕/2 = 0` の大きい方の根。第 2 段：`S₂² − cS₂ + γΔtΔ𝓕/2 = 0`、`c = s − (1 − 2γ)ΔtΔ𝓕/(2S₁)`。"""
    gam = TAB["S-b"][0][0, 0]
    d1 = 1.0 - 2 * gam * rho
    if d1 < 0:
        return -1.0
    s1 = 0.5 * (1.0 + np.sqrt(d1))
    c = 1.0 - (1 - 2 * gam) * rho / (2 * s1)
    return c * c - 2 * gam * rho


def rho_star():
    lo, hi = 0.5, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if sb_disc(mid) > 0 else (lo, mid)
    return 0.5 * (lo + hi)


def one_step(P, arr, name, t, tau, nu, theta, s):
    """返す：(Φ, s₀, s₁, 解けたか)。arr："A1"・"A2"・"A1m"・"A3"（A3 の name は、粘性の半ステップの方式）。"""
    if arr == "A1":
        Ss, _dS, s1, ok = newton_s(P, name, t, tau, s)
        if not ok:
            return None, s, s, False
        return gstep(P, name, tau, nu, theta, s, Ss, stage_flux(P, name, t, tau), s1), s, s1, True
    s0, s1 = np.sqrt(Q.exact_m(P, t)), np.sqrt(Q.exact_m(P, t + tau))
    if arr == "A2":
        c = TAB[name][0].sum(axis=1)
        Ss = [np.sqrt(Q.exact_m(P, t + ci * tau)) for ci in c]
        return gstep(P, name, tau, nu, theta, s0, Ss, stage_flux(P, name, t, tau), s1), s0, s1, True
    Fbar = (P["IF"](t + tau) - P["IF"](t)) / tau
    Sm = 0.5 * (s0 + s1)
    if arr == "A1m":
        return gstep(P, "MID", tau, nu, theta, s0, [Sm], [Fbar], s1), s0, s1, True
    ns = TAB[name][1].size
    zero = [np.zeros(NC)] * ns
    V0 = gstep(P, name, 0.5 * tau, nu, theta, s0, [s0] * ns, zero, s0)
    V1 = gstep(P, name, 0.5 * tau, nu, theta, s1, [s1] * ns, zero, s1)
    Tm = gstep(P, "MID", tau, 0.0, theta, s0, [Sm], [Fbar], s1)
    return V1 @ Tm @ V0, s0, s1, True


def run(P, arr, name, steps, nu, theta):
    """返す：辞書（ノルムの最大、運動量の残りの最大、一様な流れの残りの最大、2 つの残りのノルムの差の最大、総質量の変化、動いた質量、終わりの速度、解けたか）。"""
    tau = T_END / steps
    s = np.sqrt(Q.exact_m(P, 0.0))
    g = Q.pi0(P, s) @ (s * P["u0"])
    out = {"norm": 0.0, "mom": 0.0, "free": 0.0, "pair": 0.0, "ok": True}
    m_start = float((s * s).sum())
    for k in range(steps):
        Phi, s0, s1, ok = one_step(P, arr, name, k * tau, tau, nu, theta, s)
        if not ok:
            out["ok"] = False
            break
        Pi = Q.pi0(P, s0)
        out["norm"] = max(out["norm"], float(np.linalg.norm(Phi @ Pi, 2)))
        a, b = float(np.linalg.norm(Phi.T @ s1 - s0)), float(np.linalg.norm(Phi @ s0 - s1))
        out["mom"] = max(out["mom"], float(np.linalg.norm(Pi @ (Phi.T @ s1 - s0)) / np.linalg.norm(s0)))
        out["free"] = max(out["free"], float(np.abs((Phi @ s0) / s1 - 1).max()))
        out["pair"] = max(out["pair"], abs(a - b) / float(np.linalg.norm(s0)))
        g, s = Phi @ g, s1
    out["dmass"] = float((s * s).sum()) - m_start
    out["moved"] = float(np.abs(Q.exact_m(P, T_END) - Q.exact_m(P, 0.0)).sum()) / 2.0
    out["u"] = g / s
    return out


def stiff(P, arr, name, nu=1e6, steps=8):
    """硬い粘性の成分の倍率：発散 0 の中の、粘性の作用素の最大の固有ベクトル w に、1 ステップ目の Φ を当てた `‖Φw‖ ÷ ‖w‖`。"""
    s = np.sqrt(Q.exact_m(P, 0.0))
    Pi = Q.pi0(P, s)
    Kg = Pi @ (P["K"] / s[:, None] / s[None, :]) @ Pi
    w = np.linalg.eigh(0.5 * (Kg + Kg.T))[1][:, -1]
    Phi = one_step(P, arr, name, 0.0, T_END / steps, nu, 0.0, s)[0]
    return float(np.linalg.norm(Phi @ w) / np.linalg.norm(w))


ROWS = [("A1", "MID"), ("A1", "G2"), ("A1", "S-b"), ("A1", "L3C"), ("A1", "R2A"), ("A1", "S-a"),
        ("A2", "S-b"), ("A2", "L3C"), ("A2", "R2A"), ("A2", "MID"), ("A2", "S-a"),
        ("A1m", "MID"), ("A3", "S-a"), ("A3", "S-b")]


def m0_print():
    rs = rho_star()
    print("(M0) S-b の √質量の段の式が解ける限り：出て行く割合 ρ < ρ* = %.6f（判別式の根。ρ = 0.9・0.97・0.99 の判別式 %+.4f・%+.4f・%+.4f）" % (rs, sb_disc(0.9), sb_disc(0.97), sb_disc(0.99)))
    for r in (1e1, 1e2, 1e3):
        row = []
        for st in (4, 16, 64):
            okk, dm, rho = a1_band(r, st)
            row.append("%d ステップ：ρ = %.4f、%s" % (st, rho, ("解けた・総質量の変化 ÷ 動いた質量 %+.3e" % dm) if okk else "解けない"))
        print("(M0) 帯・r = %.0e・(A1)・S-b：%s" % (r, "。".join(row)))
    P = Q.model()
    ru = Q.ref_u(P, 0.05, 0.0)
    for arr, name in ROWS:
        r = [run(P, arr, name, st, 0.0, 0.0) for st in (8, 16)]
        e = [float(np.abs(run(P, arr, name, st, 0.05, 0.0)["u"] - ru).max()) for st in (8, 16)]
        print("(M0) 滑らか・%s・%s：ノルム − 1 %s｜運動量の残り %s｜一様な流れの残り %s｜総質量の変化 ÷ 動いた質量 %s｜時間の誤差 %s（比 %.2f）｜硬い成分の倍率 %.3f"
              % (arr, name, "・".join("%+.1e" % (x["norm"] - 1) for x in r), "・".join("%.1e" % x["mom"] for x in r), "・".join("%.1e" % x["free"] for x in r),
                 "・".join("%+.1e" % (x["dmass"] / x["moved"]) for x in r), "・".join("%.2e" % x for x in e), e[0] / e[1], stiff(P, arr, name)))
    for rr in (1e3, 1e6):
        Pb = Q.model("band", rr)
        for arr, name in ROWS:
            row = []
            for st in (4, 16):
                x = run(Pb, arr, name, st, 0.0, 1.0)
                row.append("解けない" if not x["ok"] else "ノルム − 1 %+.1e・運動量 %.1e・一様な流れ %.1e・質量 %+.2e" % (x["norm"] - 1, x["mom"], x["free"], x["dmass"] / x["moved"]))
            print("(M0) 帯・r = %.0e・θ = 1・%s・%s：4 ステップ〔%s〕16 ステップ〔%s〕" % (rr, arr, name, row[0], row[1]))


def a1_band(r, steps, name="S-b"):
    """(A1) を帯に：(解けたか, 総質量の変化 ÷ 動いた質量, 出て行く割合の最大 ρ)。ρ = 1 ステップで出て行く質量 ÷ 始めの質量（制御体積ごとの最大。全てのステップ）。"""
    Pb = Q.model("band", r)
    x = run(Pb, "A1", name, steps, 0.0, 1.0)
    tau = T_END / steps
    rho = max(float(((Q.exact_m(Pb, k * tau) - Q.exact_m(Pb, (k + 1) * tau)) / Q.exact_m(Pb, k * tau)).max()) for k in range(steps))
    return x["ok"], x["dmass"] / x["moved"], rho


def tools():
    ok = {}
    P = Q.model()
    d = 0.0
    for name in ("S-b", "L3C", "MID"):
        Phi = one_step(P, "A2", name, 0.3, 0.125, 0.05, 1.0, None)[0]
        d = max(d, float(np.abs(Phi - Q.step_map(P, "g", name, 0.3, 0.125, 0.05, 1.0)[0]).max()))
    ok["K1"] = d <= 1e-9
    print("(K1) `gstep` − 119 の台本の `step_map`（S-b・L3C・MID）%.1e  %s" % (d, "当たり" if ok["K1"] else "外れ"))
    s = np.sqrt(P["m0"])
    d2 = d2e = 0.0
    for name in ("S-b", "L3C", "G2"):
        Ss, dS, s1, okn = newton_s(P, name, 0.0, 0.125, s)
        Sf, dSf, s1f = Q.s_stages(P, name, 0.0, 0.125, s)
        dd = max(float(np.abs(s1 - s1f).max()), max(float(np.abs(Ss[i] - Sf[i]).max()) for i in range(len(Ss))), 0.0 if okn else 1.0)
        if name == "L3C":
            d2e = dd
        else:
            d2 = max(d2, dd)
    Pb = Q.model("band", 1e3)
    sb = np.sqrt(Pb["m0"])
    d3 = 0.0
    for name in ("S-b", "L3C", "R2A"):
        A, b = TAB[name]
        Ss, dS, s1, okn = newton_s(Pb, name, 0.0, 0.25, sb)
        M = Q.mmat(name)
        Fs = stage_flux(Pb, name, 0.0, 0.25)
        cons = sb ** 2 - 0.25 * sum(b[i] * Q.dflux(Fs[i]) for i in range(b.size))
        res = s1 ** 2 - cons + 0.25 ** 2 * sum(M[i, j] * dS[i] * dS[j] for i in range(b.size) for j in range(b.size))
        d3 = max(d3, float(np.abs(res).max() / (sb ** 2).max()), 0.0 if okn else 1.0)
    ok["K2"] = d2 <= 1e-12 and d2e <= 1e-9 and d3 <= 1e-12
    print("(K2) ニュートン法 − 不動点の反復（滑らか）：S-b・G2 %.1e、L3C %.1e。帯（r = 1e3）の解の、質量の恒等式の残り ÷ 質量 %.1e  %s" % (d2, d2e, d3, "当たり" if ok["K2"] else "外れ"))
    d4 = 0.0
    for rr in (1e3, 1e6):
        for th in (0.0, 1.0):
            x = run(Q.model("band", rr), "A1m", "MID", 4, 0.0, th)
            d4 = max(d4, x["mom"], x["free"])
    ok["K3"] = d4 <= 1e-9
    print("(K3) (A1m)・帯（r = 1e3・1e6、θ = 0・1）：運動量・一様な流れの残りの最大 %.1e  %s" % (d4, "当たり" if ok["K3"] else "外れ"))
    x = run(P, "A2", "S-b", 8, 0.0, 0.0)
    ok["S1 感度"] = x["mom"] >= 1e-8 and x["free"] >= 1e-8
    print("(S1 感度) (A2)・S-b・滑らか・8 ステップ：運動量の残り %.2e、一様な流れの残り %.2e  %s" % (x["mom"], x["free"], "当たり" if ok["S1 感度"] else "外れ"))
    x = run(P, "A1", "S-b", 8, 0.0, 0.0)
    ok["S2 感度"] = x["dmass"] <= -1e-10
    print("(S2 感度) (A1)・S-b・滑らか・8 ステップ：総質量の変化 %+.3e  %s" % (x["dmass"], "当たり" if ok["S2 感度"] else "外れ"))
    sv = stiff(P, "A1m", "MID")
    ok["S3 感度"] = sv >= 0.9
    print("(S3 感度) (A1m)（中点則）の、硬い粘性の成分の倍率 %.4f  %s" % (sv, "当たり" if ok["S3 感度"] else "外れ"))
    m0_print()
    ok["M0"] = True
    return ok


def main():
    worst_norm, bad = 0.0, 0
    for kind in ("smooth", "band"):
        P = Q.model() if kind == "smooth" else Q.model("band", 1e3)
        for arr, name in (("A2", "S-b"), ("A2", "L3C"), ("A2", "MID"), ("A1m", "MID"), ("A3", "S-b")):
            for nu in (0.0, 0.05):
                for th in (0.0, 1.0):
                    for st in (4, 16):
                        tau = T_END / st
                        for k in range(st):
                            Phi, s0, s1, _ok = one_step(P, arr, name, k * tau, tau, nu, th, None)
                            worst_norm = max(worst_norm, float(np.linalg.norm(Phi @ Q.pi0(P, s0), 2)) - 1.0)
                            n0 = float(np.linalg.norm(s0))
                            a, b = float(np.linalg.norm(Phi.T @ s1 - s0)) / n0, float(np.linalg.norm(Phi @ s0 - s1)) / n0
                            if (arr in ("A1m", "A3")) != (a <= 1e-9 and b <= 1e-9) or (arr == "A2") != (a > 1e-9 and b > 1e-9):
                                bad += 1
    hit = worst_norm <= 1e-9 and bad == 0
    print("Z1：ノルム − 1 の最大 %+.1e。線に合わないステップの数 %d  %s" % (worst_norm, bad, "当たり" if hit else "外れ"))
    keys = list(PRED)
    res = {keys[0]: hit}

    Ps = Q.model()
    ru = Q.ref_u(Ps, 0.05, 0.0)
    hit, rows = True, []
    for arr, name in (("A1m", "MID"), ("A3", "S-a"), ("A3", "S-b")):
        w = [0.0, 0.0, 0.0]
        for th in (0.0, 1.0):
            for st in (16, 32, 64):
                x = run(Ps, arr, name, st, 0.05, th)
                w = [max(w[0], x["norm"] - 1), max(w[1], x["mom"]), max(w[2], x["free"])]
        e = [float(np.abs(run(Ps, arr, name, st, 0.05, 0.0)["u"] - ru).max()) for st in (16, 32, 64)]
        wb = [0.0, 0.0, 0.0]
        for rr in (1e4, 1e5):
            Pb = Q.model("band", rr)
            for th in (0.0, 1.0):
                for nu in (0.0, 0.05):
                    for st in (8, 32):
                        x = run(Pb, arr, name, st, nu, th)
                        wb = [max(wb[0], x["norm"] - 1), max(wb[1], x["mom"]), max(wb[2], x["free"])]
        sv = stiff(Ps, arr, name)
        good = (w[0] <= 1e-12 and w[1] <= 1e-12 and w[2] <= 1e-12 and all(3.7 <= r_ <= 4.3 for r_ in (e[0] / e[1], e[1] / e[2]))
                and wb[0] <= 1e-9 and wb[1] <= 1e-9 and wb[2] <= 1e-9 and ((sv <= 0.01) if arr == "A3" else (sv >= 0.9)))
        hit = hit and good
        rows.append("%s〔%s〕：滑らか（ノルム − 1 %+.1e、運動量 %.1e、一様な流れ %.1e、誤差 %.3e・%.3e・%.3e〔比 %.3f・%.3f〕）、帯（%+.1e、%.1e、%.1e）、硬い成分の倍率 %.4f"
                    % (arr, name, w[0], w[1], w[2], e[0], e[1], e[2], e[0] / e[1], e[1] / e[2], wb[0], wb[1], wb[2], sv))
    print("Z2：%s  %s" % ("。".join(rows), "当たり" if hit else "外れ"))
    res[keys[1]] = hit

    hit, rows = True, []
    for name in ("S-b", "L3C", "R2A", "MID"):
        for rr in (1e4, 1e5):
            for st in (8, 32):
                x = run(Q.model("band", rr), "A2", name, st, 0.0, 1.0)
                hit = hit and x["mom"] >= 1e-3 and x["free"] >= 0.1 and x["norm"] <= 1 + 1e-9
                rows.append("%s・%.0e・%d：%.2e／%.2e" % (name, rr, st, x["mom"], x["free"]))
    print("Z3：(A2)・帯の、運動量の残り／一様な流れの残り（方式・密度比・ステップ数）：%s  %s" % ("、".join(rows), "当たり" if hit else "外れ"))
    res[keys[2]] = hit

    rs = rho_star()
    hit, rows = True, []
    for rr in (1e2, 1e4, 1e5):
        for st in (8, 32, 128):
            okk, dm, rho = a1_band(rr, st)
            hit = hit and (okk == (rho < rs)) and abs(rho - rs) >= 0.005
            rows.append("%.0e・%d：ρ = %.4f、%s" % (rr, st, rho, ("解けた（質量 %+.2e）" % dm) if okk else "解けない"))
    print("Z4：(A1)・S-b・帯（ρ* = %.6f）：%s  %s" % (rs, "、".join(rows), "当たり" if hit else "外れ"))
    res[keys[3]] = hit
    return res


def ie_q_step(P, t, tau, nu, theta):
    """保存の形（質量と運動量 `q = m u`）の陰的 Euler：`m₁u₁ − m₀u₀ = Δt[−Δ(𝓕̄ ĉ(u₁)) − νK u₁ − Dᵀp]`、`D u₁ = 0`、`m₁ = m₀ − ΔtΔ𝓕̄`（𝓕̄：ステップの時間平均）。返す：g の上の写像 Φ、s₀、s₁。"""
    D, K = P["D"], P["K"]
    m0, m1 = Q.exact_m(P, t), Q.exact_m(P, t + tau)
    Fbar = (P["IF"](t + tau) - P["IF"](t)) / tau
    Lq = Q.Lmat(Fbar, theta) - 0.5 * np.diag(Q.dflux(Fbar)) - nu * K            # −Δ(𝓕 ĉ(u)) − νK u
    big = np.zeros((NC + MC, NC + MC))
    big[:NC, :NC] = np.diag(m1) - tau * Lq
    big[:NC, NC:] = tau * D.T
    big[NC:, :NC] = D
    rhs = np.zeros((NC + MC, NC))
    rhs[:NC] = np.diag(m0)
    Pu = np.linalg.solve(big, rhs)[:NC]                                          # u₁ = Pu u₀
    s0, s1 = np.sqrt(m0), np.sqrt(m1)
    return (s1[:, None] * Pu) / s0[None, :], s0, s1


def measure_ie():
    """測るだけ：保存の形の陰的 Euler（1 次）の行（表の比べの行）。"""
    for kind, P in (("滑らか", Q.model()), ("帯・r = 1e3", Q.model("band", 1e3)), ("帯・r = 1e6", Q.model("band", 1e6))):
        for th in (0.0, 1.0):
            row = []
            for st in (4, 16):
                tau = T_END / st
                w = [0.0, 0.0, 0.0]
                for k in range(st):
                    Phi, s0, s1 = ie_q_step(P, k * tau, tau, 0.0, th)
                    w = [max(w[0], float(np.linalg.norm(Phi @ Q.pi0(P, s0), 2)) - 1), max(w[1], float(np.linalg.norm(Q.pi0(P, s0) @ (Phi.T @ s1 - s0)) / np.linalg.norm(s0))),
                         max(w[2], float(np.abs((Phi @ s0) / s1 - 1).max()))]
                row.append("%d：ノルム − 1 %+.1e・運動量 %.1e・一様な流れ %.1e" % (st, w[0], w[1], w[2]))
            print("陰的 Euler（保存の形）・%s・θ = %.0f・ν = 0：%s" % (kind, th, "、".join(row)))
    P = Q.model()
    ru = Q.ref_u(P, 0.05, 0.0)
    e = []
    for st in (16, 32, 64):
        tau = T_END / st
        s = np.sqrt(Q.exact_m(P, 0.0))
        g = Q.pi0(P, s) @ (s * P["u0"])
        for k in range(st):
            Phi, s0, s1 = ie_q_step(P, k * tau, tau, 0.05, 0.0)
            g = Phi @ g
        e.append(float(np.abs(g / s1 - ru).max()))
    s = np.sqrt(Q.exact_m(P, 0.0))
    Pi = Q.pi0(P, s)
    Kg = Pi @ (P["K"] / s[:, None] / s[None, :]) @ Pi
    w = np.linalg.eigh(0.5 * (Kg + Kg.T))[1][:, -1]
    Phi = ie_q_step(P, 0.0, T_END / 8, 1e6, 0.0)[0]
    print("陰的 Euler（保存の形）・滑らか・ν = 0.05・θ = 0：時間の誤差 %s（比 %.3f・%.3f）。硬い粘性の成分の倍率 %.4f"
          % ("・".join("%.3e" % x for x in e), e[0] / e[1], e[1] / e[2], float(np.linalg.norm(Phi @ w) / np.linalg.norm(w))))


def measure_leak():
    """測るだけ：(A1) の、質量と運動量の余りの大きさと符号（解ける範囲）。"""
    for name in ("S-b", "L3C", "R2A", "S-a", "G2"):
        for rr in (1e1, 1e2):
            row = []
            for st in (4, 16, 64):
                Pb = Q.model("band", rr)
                x = run(Pb, "A1", name, st, 0.0, 1.0)
                row.append("%d：%s" % (st, "解けない" if not x["ok"] else "質量 %+.3e・運動量 %.2e・ノルム − 1 %+.1e" % (x["dmass"] / x["moved"], x["mom"], x["norm"] - 1)))
            print("(A1)・%s・帯・r = %.0e（総質量の変化 ÷ 動いた質量・運動量の残り）：%s" % (name, rr, "、".join(row)))
    P = Q.model()
    for name in ("S-b", "L3C", "R2A", "S-a"):
        row = []
        for st in (8, 16, 32):
            x = run(P, "A1", name, st, 0.0, 0.0)
            row.append("%d：質量 %+.3e・運動量 %.2e" % (st, x["dmass"] / x["moved"], x["mom"]))
        print("(A1)・%s・滑らか：%s" % (name, "、".join(row)))


if __name__ == "__main__":
    entry9(tools, main, {"leak": measure_leak, "ie": measure_ie}, PRED, TOOLS, __file__)
