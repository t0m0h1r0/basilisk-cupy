"""#482 順 126（B 7463296612。行：G2・G7）：界面のセルの速い変化を、変数・式の取り方で無くせるか（構造の整理まで）。#518 の 89 節。門つき（`_template.entry10`）。
**新しい方式の候補は出していない**：(2) の「在る・無い」を言う為に、運ぶ値の重みを替えた式を、模型の上で 1 回比べるだけ。格子・質量は試作（MAC・VOF）を呼んで読んだ物（`482_125_source.py` の `BandF`）：**CCD ではない**。
模型：88 節の帯の並進（Y7 の型、N = 32、a = 0、提供側の値）の、**拘束なし**（運ぶ項だけ：u・v の線ごとの 1 次元の式。88 節で、提供側の値の低下は、拘束なしでも同じと分かった）。
式（89.1 節。制御体積 i、1 ステップ。`m₀ → m₁`、`q = m u`）
  保存の形：`m₁u₁ − m₀u₀ = F_{i−1} v_{i−1} − F_i v_i`（F：1 ステップの質量の流束、v_i：制御体積 i が下流へ渡す値＝そのステップの間の、制御体積 i の速度の「平均」）。
  `v = λ u₀ + (1 − λ) u₁` と書いた時の重み λ（`x = m₁/m₀`）：
    幾何（#507 の形＝ (A1m)）：`λ = √m₀/(√m₀ + √m₁) = 1/(1 + √x)`。エネルギーの恒等式を閉じる、ただ 1 つの平均（補題 126-1）。
    対数（運動量と質量がステップの中で時間の 1 次式である時の、`q(t)/m(t)` の厳密な時間平均）：`λ = −1/(x − 1) + x ln x/(x − 1)²`。
    算術（運動量に中点則：`v = (q₀ + q₁)/(m₀ + m₁)` ＝ 83 節の q の形）：`λ = 1/(1 + x)`。
  速い変数（89.1 節）：重い相が入って来る軽い制御体積の速度。入る値 c・出る流束が小さい時 `u(t) − c = (u₀ − c) m₀/m(t)`。1 ステップで質量が `1 + a` 倍（`a ≈ C ×（密度比 − 1）`）。
    幾何の平均と、厳密な時間平均の差：`φ(a) = 1/√(1 + a) − ln(1 + a)/a`（`u₀ − c = 1` あたり）。小さい a で `a²/24`、a ≈ 20〜30 で最大 0.066、大きい a で `1/√a`。
道具の行（`--tools`）
  (K1) この台本の「幾何」の式が、`482_125_source.py` の `BandF.step(…, constrained=False)`（(A1m)・拘束なし）と同じ写像（密度比 100・1e3、C = 1/4・1/16、全てのステップ：差 ≤ 1e-9）。
  (K2) 「対数」の重みの式が、`(q₀ + θΔq)/(m₀ + θΔm)` の θ ∈ [0, 1] の数値の積分（Gauss 64 点）と合う（x = 1.001・2・30・1001：差 ≤ 1e-10。式の誤りなら 1e-2 の程度）。x → 1 で 1/2。
  (K3) 補題 126-1 の代数：乱数の `(m₀, m₁, u₀, u₁)` 1000 組で、恒等式 `½m₁u₁² − ½m₀u₀² = v(m₁u₁ − m₀u₀) − ½v²(m₁ − m₀)` の残りが、幾何の重みで ≤ 1e-12（相対）、対数・算術の重みで ≥ 1e-4 の組が在る。
  (K4)〔測るだけの行 `exact` の後で足した：3a02a24 の `--measure exact` を読んだ後〕局所の閉じた解の式（`exact_ring`）の、既知の答え：制御体積 6 個の輪 20 組（質量 1e-2〜1・流束 ≤ 0.9 m₀）で、
      式の「渡す値 v」「終わりの値 u₁」が、制御体積ごとの式 `m(θ)u′ = F_in(c − u)`（c ＝ 式の v の上流の値）を RK4 で積分した時間平均・終わりの値と合う（相対 ≤ 1e-7）。感度：対数の重みの v との差が 1e-3 以上。
  (K5)〔同じく後で足した。**`exact` の行のノルム − 1 ≤ 4.4e-16 を見た後**なので、見込みではなく、代数の確かめの行〕補題 126-2 の収支：`E₁ − E₀ = −Σ ½F_in⟨(c − u)²⟩ − Σ ½F_out(⟨u²⟩ − ⟨u⟩²)`
      （⟨·⟩：ステップの中の時間平均。RK4 の軌道の Simpson）の残りが相対 ≤ 1e-7。感度：2 つ目の項を落とすと 1e-4 以上。2 つの項は制御体積ごとに ≥ 0。反例の探し：乱数の輪 2000 組（半分は、軽い制御体積に重い流束）で `E₁ ≤ E₀`。
  (S1 感度) 次数の物差しが 1 次を見る：重みを λ = 0（`v = u₁`：陰的 Euler の型）にすると、逐次の差の比（密度比 10、C = 1/8 → 1/16 → 1/32）が 3 以下。
  (M0) 最小の組（印字）：密度比 100。φ の測った値、3 つの重みの比の並び・1 ステップのノルム。
見込み：下の PRED。**段 1（4b59171）は、代数の見込み Y0 だけ。段 2（このコミット）で、M0（密度比 100）の後に、密度比 1e3 の見込み Y1〜Y3 を足して固定した。**

実行の記録
  2026-12-06 段 1（4b59171）`--tools`（24 秒）：K1 9.5e-14、K2 1.0e-13・0.500000000、K3 幾何 1.5e-15・対数 0.807・算術 0.981、S1 1.93：4 行とも当たり。
    M0（密度比 100）：φ：C = 1/4・1/16・1/64（a = 24.75・6.19・1.55）で、測った値 0.06633・0.05504・0.02274、式 0.06690・0.05539・0.02283（比 0.991・0.994・0.996）。
      比（C = 1/2 → … → 1/512）：擾乱 L：幾何 2.71・2.23・2.30・2.62・3.07・3.52・3.82、**対数 4.10・3.89・3.80・3.80・3.85・3.92・3.97**、算術 2.72・1.77・1.78・2.15・2.71・3.31・3.73
                                  擾乱 S：幾何 3.85・3.49・3.03・2.93・3.19・3.57・3.83、対数 3.39・2.85・2.65・2.82・3.19・3.58・3.84、算術 2.70・2.47・2.55・2.82・3.21・3.59・3.85
      1 ステップの質量のノルムの最大（C = 1/4・1/16）：3 つの重みとも 1.000000（6 桁まで）。
  2026-12-06 段 2（8d95baf）`--read`（114 秒）：見込み 4 本、外れ 0 本。`--ack … 0`。
    Y0：2 つの根 − 式の値 4.6e-13、2 つ目の根の重みの符号が逆：当たり。
    Y1（密度比 1e3）：a = 249.75・62.44・15.61・3.90 で、測った φ 0.04074・0.05903・0.06540・0.04434、式 0.04107・0.05917・0.06547・0.04437（比 0.992・0.998・0.999・0.999）：当たり。
    Y2（密度比 1e3・擾乱 L）：対数 4.18・4.02・3.96・3.91・3.85・3.79・3.77・3.81・3.89（差 9.18e-03 → 4.32e-08）、幾何 3.34・2.14・1.72・1.73・1.87・2.10・2.44・2.89・3.37（9.86e-03 → 4.98e-06）：当たり。
    Y3（密度比 1e3・擾乱 S）：対数 3.92・3.71・3.13・2.48・2.24・2.33・2.61・3.01・3.44（5.54e-03 → 3.49e-07）、幾何 3.99・3.97・3.81・3.26・2.53・2.31・2.51・2.92・3.39（5.28e-03 → 1.85e-07）：当たり。
  2026-12-06 `--measure norm`（8d95baf）：1 ステップの質量のノルムの最大 − 1（密度比 1e2・1e3・1e5、C = 1/4・1/16・1/64）：幾何・対数・算術とも ≤ 6.7e-16。
  2026-12-06 `--measure where`（8d95baf。密度比 100、C = 1/16 と 1/32 の差の 2 乗の割合）：L・幾何：前の縁 ±2 個 0.967・後ろ 0.000・ほか 0.033。L・対数：0.958・0.000・0.042。
    S・幾何：0.219・0.630・0.152。S・対数：0.068・0.883・0.049。
  2026-12-06 `--measure exact`（3a02a24。見込みは置いていない）：局所の閉じた解の式の比：
    密度比 100：L 4.05・3.90・3.82・3.82・3.88・3.95・3.98（差 5.71e-03 → 4.05e-07）、S 3.91・3.97・3.99・3.99・4.00・4.00・4.00（6.04e-03 → 3.82e-07）。
    密度比 1e3（C = 1/2 → … → 1/2048）：L 4.08・4.04・4.02・3.98・3.90・3.82・3.80・3.86・3.93（5.52e-03 → 2.44e-08）、S 3.92・3.98・3.99・4.00・4.00・4.00・4.00・4.00・4.00（6.02e-03 → 2.37e-08）。
    1 ステップの質量のノルムの最大 − 1 ≤ 4.4e-16、一様な場のずれ ≤ 2.9e-13、運動量の残り ≤ 2.2e-16（密度比 1e2・1e3、C = 1/4・1/16・1/64）。
  2026-12-06 `--tools`（c9074ea。29 秒。K4・K5 を足した後）：K4 1.3e-14（感度 4.59e-02）、K5 収支の残り 4.9e-14（感度 1.07e-02、散逸の項の最小 4.6e-12、反例の探しの最大 −2.05e-03）：当たり。ほかの行は前と同じ値。
    `--measure exact` を c9074ea で流し直し：3a02a24 の印字と同じ（`exact_ring` に出しただけで、式は同じ）。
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

_spec = importlib.util.spec_from_file_location("p125", os.path.join(_here, "482_125_source.py"))
P125 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P125)
TY = "帯の並進（試作の格子・質量。a = 0）・運ぶ項だけ（拘束なし）・提供側の値"
FIX = {"配置": "Y7 の型（帯の幅 N/4・U = (1, 0)・周期・格子にそろう平らな帯）1 つ", "格子": "N = 32（固定）", "波数": "m = 4", "帯の位置": "a = 0", "拘束": "なし（運ぶ項だけ。u・v の線ごと）",
       "運ぶ値": "提供側", "読む時刻": "帯が 1 セル進んだ時刻", "擾乱": "線形。L・S"}

TOOLS = {
    "K1": {"長さ": "N = 32、C = 1/4・1/16、全てのステップ"},
    "K2": {"長さ": "該当しない：式と数値の積分"},
    "K3": {"長さ": "該当しない：乱数 1000 組の代数"},
    "S1 感度": {"長さ": "N = 32、C = 1/8・1/16・1/32、1 セル"},
    "K4": {"長さ": "該当しない：制御体積 6 個の輪 20 組、1 ステップ（RK4 20000 分割）"},
    "K5": {"長さ": "該当しない：同じ輪 20 組の収支と、乱数の輪 2000 組の 1 ステップ"},
    "M0": {"長さ": "N = 32、密度比 100、C = 1/2〜1/512（印字だけ）"},
}

PRED = {
    "Y0（補題 126-1）エネルギーの恒等式を閉じる「平均」は、√質量の重み（幾何）だけ": {
        "線": "乱数の `(m₀, m₁, u₀, u₁)` 2000 組（質量の比 1e-3〜1e3）：恒等式を v について解いた 2 つの根が、`(√m₀u₀ + √m₁u₁)/(√m₀ + √m₁)` と `(√m₁u₁ − √m₀u₀)/(√m₁ − √m₀)` に、相対 1e-9 以内で一致。"
              "2 つ目の根は、`u₀`・`u₁` の重みの符号が逆（平均ではない）",
        "見積もり": "恒等式は v の 2 次方程式 `½(m₁ − m₀)v² − (m₁u₁ − m₀u₀)v + ½(m₁u₁² − m₀u₀²) = 0`：判別式は `m₀m₁(u₁ − u₀)²`（89.2 節）",
        "感度": "S1 感度",
        "時刻": "該当しない（1 ステップの代数）",
        "退化": "`|m₁ − m₀| ≤ 1e-6 m₀` または `|u₁ − u₀| ≤ 1e-6` の組は読まない",
        "床": "該当しない：代数の残りを読む行",
        "型": [TY],
        "固定": "無い：制御体積 1 つの代数で、配置に依らない",
        "軸": {"質量の比": [1e-3, 1e3]},
        "最小": {TY: "該当しない：見積もりではなく、補題（2 次方程式の根）"},
    },
    "Y1 (A1m) が、重い相の入り始める軽い制御体積から下流へ渡す値は、厳密な時間平均から `φ(a) = 1/√(1 + a) − ln(1 + a)/a` だけずれる（密度比 1e3 でも）": {
        "線": "N = 32・密度比 1e3・v の線の、縁の 1 つ先の制御体積（始めの値 1、まわり 0）・最初の 1 ステップ、C = 1/4・1/16・1/64・1/256（a = 250・62・16・3.9）：測った φ ÷ 式の φ が [0.95, 1.05]",
        "見積もり": "質量が 1 + a 倍になる間、その制御体積の速度は `u₀ m₀/m(t)` で下がる（入る値 0）。厳密な時間平均は `ln(1 + a)/a`、(A1m) の段の値（√質量の重み）は `1/√(1 + a)`。M0（密度比 100、a = 25・6.2・1.5）：測った値 ÷ 式 = 0.991・0.994・0.996",
        "感度": "S1 感度",
        "時刻": "最初の 1 ステップ（縁が面の上から始まる）",
        "退化": "無い",
        "床": 1e6,   # 読む量（φ：0.01〜0.07）÷ 細かい刻みの解の誤差（256 分：1e-6 の程度）は 1e4 以上
        "型": [TY],
        "固定": dict(FIX, 密度比="1e3", 制御体積="v の線の、帯の前の縁の 1 つ先の 1 つ", 始めの場="その制御体積だけ 1"),
        "軸": {"C": [0.25, 0.0625, 0.015625, 0.00390625]},
        "最小": {TY: {"組": "M0：密度比 100、C = 1/4・1/16・1/64（測った φ ÷ 式の φ。C = 1/4）", "値": 0.991, "式": 1.0,
                      "軸の値": {"C": [0.25, 0.0625, 0.015625]}}},
    },
    "Y2 渡す値を、厳密な時間平均（対数の重み）に替えると、縁の近くの擾乱では、比の低下が消える（密度比 1e3）": {
        "線": "N = 32・密度比 1e3・擾乱 L、C = 1/2 → … → 1/2048：対数の重みの比（9 つ）が全て 3.3 以上。同じ組の幾何の重み（(A1m)）の比の最小は 2.0 以下",
        "見積もり": "M0（密度比 100・擾乱 L）：対数 4.10・3.89・3.80・3.80・3.85・3.92・3.97、幾何 2.71・2.23・2.30・2.62・3.07・3.52・3.82。88 節：密度比 1e3・拘束なし・幾何の最小 1.72",
        "感度": "S1 感度",
        "時刻": "帯が 1 セル進んだ時刻",
        "退化": "逐次の差が 1e-11 より小さい組は読まない",
        "床": 1e4,
        "型": [TY],
        "固定": dict(FIX, 密度比="1e3", 擾乱="L の 1 つ"),
        "軸": {"重み": ["対数", "幾何"]},
        "最小": {TY: {"組": "M0：密度比 100・擾乱 L、対数と幾何の重み、C = 1/2〜1/512（対数の重みの比の最小）", "値": 3.80, "式": 4.0,
                      "軸の値": {"重み": ["対数", "幾何"]}}},
    },
    "Y3 滑らかな擾乱では、対数の重みに替えても、比の低下が残る（速い変数の平均の取り方だけが出所ではない）": {
        "線": "N = 32・密度比 1e3・擾乱 S、C = 1/2 → … → 1/2048：対数の重みの比の最小が 3.0 以下",
        "見積もり": "M0（密度比 100・擾乱 S）：対数 3.39・2.85・2.65・2.82・3.19・3.58・3.84（最小 2.65）、幾何 3.85・3.49・3.03・2.93・3.19・3.57・3.83（最小 2.93）。出所の式は、持っていない：密度比 100 の向きを、1e3 に当てる",
        "感度": "S1 感度",
        "時刻": "帯が 1 セル進んだ時刻",
        "退化": "逐次の差が 1e-11 より小さい組は読まない",
        "床": 1e4,
        "型": [TY],
        "固定": dict(FIX, 密度比="1e3", 擾乱="S の 1 つ", 重み="対数"),
        "軸": {"C": [0.5, 0.00048828125]},
        "最小": {TY: {"組": "M0：密度比 100・擾乱 S・対数の重み、C = 1/2〜1/512（比の最小）", "値": 2.65, "式": 2.65,
                      "軸の値": {"C": [0.5, 0.001953125]}}},
    },
}


def lam(kind, m0, m1):
    """`v = λ u₀ + (1 − λ) u₁` の重み λ（配列）。"""
    x = m1 / m0
    if kind == "geo":
        return 1.0 / (1.0 + np.sqrt(x))
    if kind == "arith":
        return 1.0 / (1.0 + x)
    if kind == "ie":
        return np.zeros_like(x)
    d = x - 1.0
    small = np.abs(d) < 1e-5
    ds = np.where(small, 1.0, d)
    out = -1.0 / ds + x * np.log(x) / (ds * ds)
    return np.where(small, 0.5 - d / 6.0, out)


def phi(a, p=1.0):
    """幾何の平均 − 厳密な時間平均（`u₀ − c = 1`。`u(t) = (1 + a t)^{−p}`）。"""
    u1 = (1.0 + a) ** (-p)
    ut = (1.0 + math.sqrt(1.0 + a) * u1) / (1.0 + math.sqrt(1.0 + a))
    ub = math.log(1.0 + a) / a if abs(p - 1.0) < 1e-12 else ((1.0 + a) ** (1.0 - p) - 1.0) / (a * (1.0 - p))
    return ut - ub


def exact_ring(m0, m1, F):
    """1 本の輪（制御体積 n 個、面の流束 F_i ≥ 0：i → i+1）の、局所の閉じた解の 1 ステップ。返す：(写像 T〔u₁ = T u₀〕, Vm〔v = Vm u₀〕)。"""
    n = len(m0)
    I = np.eye(n)
    Rm = np.roll(I, 1, axis=0)
    G = np.diag(F) - Rm @ np.diag(F)
    d = m1 / m0 - 1.0
    Lg = np.where(np.abs(d) < 1e-8, 1.0 - 0.5 * d, np.log1p(d) / np.where(np.abs(d) < 1e-8, 1.0, d))
    beta = F / m0
    Wt = np.where(beta > 1e-12, -np.expm1(-beta * Lg) / np.where(beta > 1e-12, beta, 1.0), Lg)
    Vm = np.linalg.solve(I - np.diag(1.0 - Wt) @ Rm, np.diag(Wt))         # v_i = (1 − W_i) v_{i−1} + W_i u₀_i
    return (np.diag(m0) - G @ Vm) / m1[:, None], Vm                       # m₁u₁ = m₀u₀ − (G v)：保存の形のまま


def _ring_traj(m0, F, u0, c, steps=20000):
    """独立の方法（道具の行 K4・K5）：制御体積ごとの式 `m(θ) u′ = F_in (c − u)`（θ ∈ [0, 1]、`m(θ) = m₀ + (F_in − F_out) θ`、c は与えた一定の値）を、
    古典の RK4 で積分する。返す：(u の終わりの値, u の時間平均, u² の時間平均, (c − u)² の時間平均)（平均は Simpson）。"""
    Fin = np.roll(F, 1)
    dm = Fin - F
    f = lambda th, u: Fin * (c - u) / (m0 + dm * th)                      # noqa: E731
    h = 1.0 / steps
    U = np.empty((steps + 1, len(m0)))
    U[0] = u = u0.copy()
    for j in range(steps):
        th = j * h
        k1 = f(th, u)
        k2 = f(th + 0.5 * h, u + 0.5 * h * k1)
        k3 = f(th + 0.5 * h, u + 0.5 * h * k2)
        k4 = f(th + h, u + h * k3)
        u = u + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        U[j + 1] = u
    w = np.ones(steps + 1)
    w[1:-1:2], w[2:-1:2] = 4.0, 2.0
    w *= h / 3.0
    return u, w @ U, w @ (U * U), w @ ((c - U) ** 2)


def _rand_ring(rng, n=6):
    m0 = 10 ** rng.uniform(-2.0, 0.0, n)
    F = rng.uniform(0.0, 0.9, n) * m0                                     # F_i ≤ 0.9 m₀_i ⇒ m₁ > 0
    return m0, m0 + np.roll(F, 1) - F, F, rng.standard_normal(n)


def step_u(B, k, kind):
    """運ぶ項だけ・提供側・保存の形の 1 ステップ（速度 u の上、4n × 4n）。返す：(写像, m₀, m₁)。"""
    n = B.n
    m0, m1, F = B.mass(k), B.mass(k + 1), B.flux(k)
    T = np.zeros((4 * n, 4 * n))
    I = np.eye(n)
    Rm = np.roll(I, 1, axis=0)                                            # (Rm w)_i = w_{i−1}
    for b in range(4):
        sl = slice(b * n, (b + 1) * n)
        G = np.diag(F[sl]) - Rm @ np.diag(F[sl])                          # (G v)_i = F_i v_i − F_{i−1} v_{i−1}
        if kind == "exact":
            # 局所の閉じた解（測るだけの行 `exact`）：制御体積の中の式 `m(t) u′ = F_in (c − u)`（入る値 c は、ステップの間 一定と置く）の厳密な解
            #   `u(t) − c = (u₀ − c)(m₀/m(t))^p`、`p = F_in/(F_in − F_out)`。下流へ渡す値 v ＝ その時間平均 `c + (u₀ − c) W`。
            #   `W = −expm1(−β L)/β`、`β = F_out/m₀`、`L = ln(m₁/m₀)/(m₁/m₀ − 1)`（質量が変わらない時 L = 1）。c ＝ 上流の制御体積の v。
            T[sl, sl] = exact_ring(m0[sl], m1[sl], F[sl])[0]
            continue
        la = lam(kind, m0[sl], m1[sl])
        T[sl, sl] = np.linalg.solve(np.diag(m1[sl]) + G @ np.diag(1.0 - la), np.diag(m0[sl]) - G @ np.diag(la))
    return T, m0, m1


def march_u(ratio, C, ic, kind, n=32, m=4):
    B = P125.get(n, ratio, m, C)
    u = B.x0(ic)
    n0 = float(np.linalg.norm(np.sqrt(B.mass(0)) * u))
    for k in range(B.nc):
        u = step_u(B, k, kind)[0] @ u
    return np.sqrt(B.mass(B.nc)) * u / n0                                # 1 セル進んだ配置のまま比べる（どの C でも同じ配置）


def seq(ratio, ic, kind, Cs):
    xs = [march_u(ratio, C, ic, kind) for C in Cs]
    return [float(np.linalg.norm(xs[j] - xs[j + 1])) for j in range(len(Cs) - 1)]


def norm_max(ratio, C, kind, n=32, m=4):
    B = P125.get(n, ratio, m, C)
    w = 0.0
    for k in range(B.nc):
        T, m0, m1 = step_u(B, k, kind)
        w = max(w, float(np.linalg.norm(np.sqrt(m1)[:, None] * T / np.sqrt(m0)[None, :], 2)))
    return w


def phi_meas(ratio, C, sub=256, n=32, m=4):
    """重い相が入り始める軽い制御体積（v の線、縁の 1 つ先）で：(A1m) の段の値 − 細かい刻みの解の時間平均。返す：(測った φ, a, 式の φ)。"""
    B, Bf = P125.get(n, ratio, m, C), P125.get(n, ratio, m, C / sub)
    i = 2 * n + 3 * n // 8                                                # vc の線の、帯の前の縁の 1 つ先
    m0, m1 = B.mass(0), B.mass(1)
    u = np.zeros(4 * n)
    u[i] = 1.0
    u1 = step_u(B, 0, "geo")[0] @ u
    la = lam("geo", m0, m1)[i]
    ut = la * 1.0 + (1.0 - la) * u1[i]
    acc, uf = 0.0, u.copy()
    for j in range(sub):
        un = step_u(Bf, j, "geo")[0] @ uf
        acc += 0.5 * (uf[i] + un[i])                                      # 細かい刻みの中の値（台形）
        uf = un
    a = m1[i] / m0[i] - 1.0
    p = ratio / (ratio - 1.0)
    return ut - acc / sub, a, phi(a, p)


def rat(d):
    return [d[j] / d[j + 1] if d[j + 1] > 0 else float("inf") for j in range(len(d) - 1)]


def _r(v):
    return "・".join("%.2f" % x for x in v)


CS = tuple(2.0 ** -j for j in range(1, 10))


def tools():
    ok = {}
    w = 0.0
    for ratio in (100.0, 1e3):
        for C in (0.25, 0.0625):
            B = P125.get(32, ratio, 4, C)
            for k in range(B.nc):
                T, m0, m1 = step_u(B, k, "geo")
                Pg = B.step(k, 1.0, "A1m", constrained=False)
                w = max(w, float(np.abs(np.sqrt(m1)[:, None] * T / np.sqrt(m0)[None, :] - Pg).max()))
    ok["K1"] = w <= 1e-9
    print("(K1) 「幾何」の式（保存の形）− `BandF` の (A1m)・拘束なし：差の最大 %.1e  %s" % (w, "当たり" if ok["K1"] else "外れ"))
    xg, wg = np.polynomial.legendre.leggauss(64)
    th, wt = 0.5 * (xg + 1.0), 0.5 * wg
    d2 = 0.0
    for x in (1.001, 2.0, 30.0, 1001.0):
        for (u0, u1) in ((1.0, 0.0), (0.3, -1.7)):
            m0_, m1_ = 1.0, x
            q0, q1 = m0_ * u0, m1_ * u1
            num = float((wt * (q0 + th * (q1 - q0)) / (m0_ + th * (m1_ - m0_))).sum()) if x < 5 else None
            la = float(lam("log", np.array([m0_]), np.array([m1_]))[0])
            if num is None:                                               # 大きい比：積分を区間に分ける
                num = 0.0
                edges = np.concatenate([[0.0], np.logspace(-6, 0, 25)])
                for a_, b_ in zip(edges[:-1], edges[1:]):
                    t = a_ + (b_ - a_) * th
                    num += float(((b_ - a_) * wt * (q0 + t * (q1 - q0)) / (m0_ + t * (m1_ - m0_))).sum())
            d2 = max(d2, abs(la * u0 + (1 - la) * u1 - num))
    lim = float(lam("log", np.array([1.0]), np.array([1.0 + 1e-9]))[0])
    ok["K2"] = d2 <= 1e-10 and abs(lim - 0.5) <= 1e-8
    print("(K2) 「対数」の重みの式 − 数値の積分：差の最大 %.1e。x → 1 の値 %.9f  %s" % (d2, lim, "当たり" if ok["K2"] else "外れ"))
    rng = np.random.default_rng(126)
    res = {"geo": 0.0, "log": 0.0, "arith": 0.0}
    for _ in range(1000):
        m0_, m1_ = 10 ** rng.uniform(-1.5, 1.5, 2)
        u0, u1 = rng.standard_normal(2)
        lhs = 0.5 * m1_ * u1 * u1 - 0.5 * m0_ * u0 * u0
        sc = 0.5 * m1_ * u1 * u1 + 0.5 * m0_ * u0 * u0
        for kind in res:
            la = float(lam(kind, np.array([m0_]), np.array([m1_]))[0])
            v = la * u0 + (1 - la) * u1
            res[kind] = max(res[kind], abs(lhs - (v * (m1_ * u1 - m0_ * u0) - 0.5 * v * v * (m1_ - m0_))) / sc)
    ok["K3"] = res["geo"] <= 1e-12 and res["log"] >= 1e-4 and res["arith"] >= 1e-4
    print("(K3) エネルギーの恒等式の残りの最大（相対。乱数 1000 組）：幾何 %.1e、対数 %.2e、算術 %.2e  %s" % (res["geo"], res["log"], res["arith"], "当たり" if ok["K3"] else "外れ"))
    d = seq(10.0, "S", "ie", (0.125, 0.0625, 0.03125))
    ok["S1 感度"] = d[1] > 0 and d[0] / d[1] <= 3.0
    print("(S1 感度) 重み λ = 0（陰的 Euler の型）・密度比 10・擾乱 S：比 %.2f  %s" % (d[0] / d[1], "当たり" if ok["S1 感度"] else "外れ"))
    rng = np.random.default_rng(1264)
    e4, e4v, e5, e5s, dis_min = 0.0, 0.0, 0.0, 0.0, np.inf
    for _ in range(20):
        m0_, m1_, F_, u0_ = _rand_ring(rng)
        T_, Vm_ = exact_ring(m0_, m1_, F_)
        v_, u1_ = Vm_ @ u0_, T_ @ u0_
        c_ = np.roll(v_, 1)
        ue, mu, mu2, mcu2 = _ring_traj(m0_, F_, u0_, c_)
        sc = float(np.abs(u0_).max())
        e4 = max(e4, float(np.abs(mu - v_).max()) / sc, float(np.abs(ue - u1_).max()) / sc)
        la = lam("log", m0_, m1_)
        e4v = max(e4v, float(np.abs(la * u0_ + (1 - la) * u1_ - v_).max()) / sc)
        E0, E1 = 0.5 * float(m0_ @ (u0_ * u0_)), 0.5 * float(m1_ @ (u1_ * u1_))
        d_sp = 0.5 * np.roll(F_, 1) * mcu2                                 # 空間（提供側）の散逸：½ F_in ⟨(c − u)²⟩
        d_j = 0.5 * F_ * (mu2 - v_ * v_)                                   # Jensen の差：½ F_out (⟨u²⟩ − ⟨u⟩²)
        e5 = max(e5, abs(E1 - E0 + float(d_sp.sum() + d_j.sum())) / E0)
        e5s = max(e5s, abs(E1 - E0 + float(d_sp.sum())) / E0)
        dis_min = min(dis_min, float(d_sp.min()), float(d_j.min()))
    ok["K4"] = e4 <= 1e-7 and e4v >= 1e-3
    print("(K4) 局所の閉じた解の式 − RK4 の積分（輪 20 組：渡す値・終わりの値。相対）：差の最大 %.1e。感度：対数の重みの渡す値との差の最大 %.2e  %s" % (e4, e4v, "当たり" if ok["K4"] else "外れ"))
    up = -np.inf
    for _ in range(2000):
        m0_, m1_, F_, u0_ = _rand_ring(rng)
        if rng.uniform() < 0.5:                                           # 半分は、軽い制御体積に重い流束が入る組（質量が 1 ステップで大きく増える）
            j = int(rng.integers(len(m0_)))
            m0_[j] *= 10 ** rng.uniform(-3.0, -1.0)
            F_[j] = min(F_[j], 0.9 * m0_[j])
            m1_ = m0_ + np.roll(F_, 1) - F_
        u1_ = exact_ring(m0_, m1_, F_)[0] @ u0_
        up = max(up, (0.5 * float(m1_ @ (u1_ * u1_)) - 0.5 * float(m0_ @ (u0_ * u0_))) / (0.5 * float(m0_ @ (u0_ * u0_))))
    ok["K5"] = e5 <= 1e-7 and e5s >= 1e-4 and dis_min >= -1e-12 and up <= 1e-12
    print("(K5) 補題 126-2 のエネルギーの収支 `E₁ − E₀ + Σ ½F_in⟨(c − u)²⟩ + Σ ½F_out(⟨u²⟩ − ⟨u⟩²)` の残り（相対、輪 20 組）%.1e。感度：Jensen の差の項を落とした時の残り %.2e。"
          "散逸の項の最小 %.1e。反例の探し（乱数の輪 2000 組）：`(E₁ − E₀)/E₀` の最大 %+.2e  %s" % (e5, e5s, dis_min, up, "当たり" if ok["K5"] else "外れ"))
    for C in (0.25, 0.0625, 0.015625):
        pm, a, pf = phi_meas(100.0, C)
        print("(M0) 密度比 100・C = 1/%d：a = %.3f、測った φ %.5f、式の φ %.5f（比 %.3f）" % (int(round(1 / C)), a, pm, pf, pm / pf))
    for ic in ("L", "S"):
        for kind, nm in (("geo", "幾何（(A1m)）"), ("log", "対数"), ("arith", "算術")):
            d = seq(100.0, ic, kind, CS)
            print("(M0) 密度比 100・擾乱 %s・%s：比（C = 1/2 → … → 1/512）%s｜差 %.2e → %.2e｜1 ステップの質量のノルムの最大（C = 1/4・1/16）%.6f・%.6f"
                  % (ic, nm, _r(rat(d)), d[0], d[-1], norm_max(100.0, 0.25, kind), norm_max(100.0, 0.0625, kind)))
    ok["M0"] = True
    return ok


def main():
    rng = np.random.default_rng(1260)
    worst, opp, n = 0.0, True, 0
    while n < 2000:
        m0_, m1_ = 10 ** rng.uniform(-1.5, 1.5, 2)
        u0, u1 = rng.standard_normal(2)
        if abs(m1_ - m0_) <= 1e-6 * m0_ or abs(u1 - u0) <= 1e-6:
            continue
        n += 1
        A_, B_, C_ = 0.5 * (m1_ - m0_), -(m1_ * u1 - m0_ * u0), 0.5 * (m1_ * u1 * u1 - m0_ * u0 * u0)
        roots = np.sort(np.roots([A_, B_, C_]).real)
        s0, s1 = math.sqrt(m0_), math.sqrt(m1_)
        cand = np.sort([(s0 * u0 + s1 * u1) / (s0 + s1), (s1 * u1 - s0 * u0) / (s1 - s0)])
        worst = max(worst, float(np.abs(roots - cand).max() / max(np.abs(cand).max(), 1e-12)))
        opp = opp and ((-s0) / (s1 - s0)) * (s1 / (s1 - s0)) < 0             # 2 つ目の根の、u₀・u₁ の重みの符号が逆
    hit = worst <= 1e-9 and opp
    print("Y0：恒等式の 2 つの根 − 式の 2 つの値（相対の差の最大、2000 組）%.1e。2 つ目の根の重みの符号が逆：%s  %s" % (worst, opp, "当たり" if hit else "外れ"))
    keys = list(PRED)
    res = {keys[0]: hit}
    hit, rows = True, []
    for C in (0.25, 0.0625, 0.015625, 0.00390625):
        pm, a, pf = phi_meas(1e3, C)
        hit = hit and 0.95 <= pm / pf <= 1.05
        rows.append("C = 1/%d：a = %.2f、測った φ %.5f、式 %.5f（比 %.3f）" % (int(round(1 / C)), a, pm, pf, pm / pf))
    print("Y1：%s  %s" % ("、".join(rows), "当たり" if hit else "外れ"))
    res[keys[1]] = hit
    C11 = tuple(2.0 ** -j for j in range(1, 12))
    dl, dg = seq(1e3, "L", "log", C11), seq(1e3, "L", "geo", C11)
    hit = min(dl) >= 1e-11 and min(rat(dl)) >= 3.3 and min(rat(dg)) <= 2.0
    print("Y2：密度比 1e3・擾乱 L：対数 %s（差 %.2e → %.2e）｜幾何 %s（差 %.2e → %.2e）  %s" % (_r(rat(dl)), dl[0], dl[-1], _r(rat(dg)), dg[0], dg[-1], "当たり" if hit else "外れ"))
    res[keys[2]] = hit
    ds, dsg = seq(1e3, "S", "log", C11), seq(1e3, "S", "geo", C11)
    hit = min(ds) >= 1e-11 and min(rat(ds)) <= 3.0
    print("Y3：密度比 1e3・擾乱 S：対数 %s（差 %.2e → %.2e）｜幾何 %s（差 %.2e → %.2e）  %s" % (_r(rat(ds)), ds[0], ds[-1], _r(rat(dsg)), dsg[0], dsg[-1], "当たり" if hit else "外れ"))
    res[keys[3]] = hit
    return res


def measure_norm():
    """測るだけ：3 つの重みの、1 ステップの写像の、質量のノルムの最大 − 1（帯が 1 セル進む間の全てのステップ）。"""
    for ratio in (100.0, 1e3, 1e5):
        for C in (0.25, 0.0625, 0.015625):
            print("密度比 %.0e・C = 1/%d：ノルムの最大 − 1：幾何 %+.2e、対数 %+.2e、算術 %+.2e" % (ratio, int(round(1 / C)), norm_max(ratio, C, "geo") - 1, norm_max(ratio, C, "log") - 1, norm_max(ratio, C, "arith") - 1))


def measure_exact():
    """測るだけ（(2) の「在る・無い」の材料。**候補として出す物ではない**）：下流へ渡す値を、制御体積の中の式の厳密な解の時間平均にした式（`step_u` の kind = "exact"）。"""
    one = np.ones(4 * 32)
    for ratio, Cs in ((100.0, CS), (1e3, tuple(2.0 ** -j for j in range(1, 12)))):
        for ic in ("L", "S"):
            d, dg = seq(ratio, ic, "exact", Cs), seq(ratio, ic, "geo", Cs)
            print("密度比 %.0e・擾乱 %s・局所の閉じた解：比 %s｜差 %.2e → %.2e（幾何の重みの差 %.2e → %.2e）" % (ratio, ic, _r(rat(d)), d[0], d[-1], dg[0], dg[-1]))
        for C in (0.25, 0.0625, 0.015625):
            B = P125.get(32, ratio, 4, C)
            w = [0.0, 0.0]
            for k in range(B.nc):
                T, m0, m1 = step_u(B, k, "exact")
                w[0] = max(w[0], float(np.abs(T @ one - 1.0).max()))
                w[1] = max(w[1], float(np.abs(m1 @ T - m0).max() / m0.max()))
            print("    密度比 %.0e・C = 1/%d：1 ステップの質量のノルムの最大 − 1 = %+.2e、一様な場のずれ %.1e、運動量の残り %.1e" % (ratio, int(round(1 / C)), norm_max(ratio, C, "exact") - 1, w[0], w[1]))


def measure_where():
    """測るだけ：逐次の差が、前の縁（重い相が入って行く側）と後ろの縁（重い相が出て行く側）のどちらに在るか。密度比 100、C = 1/16 と 1/32 の差。"""
    n = 32
    for ic in ("L", "S"):
        for kind, nm in (("geo", "幾何"), ("log", "対数")):
            x1, x2 = march_u(100.0, 0.0625, ic, kind), march_u(100.0, 0.03125, ic, kind)
            d2 = (x1 - x2) ** 2
            tot = float(d2.sum())
            fr, bk = np.zeros(n, bool), np.zeros(n, bool)
            for j in range(-2, 3):
                fr[(3 * n // 8 + 1 + j) % n] = True                       # 1 セル進んだ後の前の縁
                bk[(n // 8 + 1 + j) % n] = True
            print("擾乱 %s・%s：差の 2 乗の割合：前の縁の ±2 個 %.3f、後ろの縁の ±2 個 %.3f、ほか %.3f。u の線 %.3f、v の線 %.3f"
                  % (ic, nm, float(d2[np.tile(fr, 4)].sum()) / tot, float(d2[np.tile(bk, 4)].sum()) / tot, 1 - float(d2[np.tile(fr | bk, 4)].sum()) / tot,
                     float(d2[:2 * n].sum()) / tot, float(d2[2 * n:].sum()) / tot))


if __name__ == "__main__":
    entry10(tools, main, {"norm": measure_norm, "where": measure_where, "exact": measure_exact}, PRED, TOOLS, __file__)
