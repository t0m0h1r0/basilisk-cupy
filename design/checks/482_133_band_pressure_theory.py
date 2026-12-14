"""#482 順 133（B 7480853909、#145 の B 7480842399 の 3。行：G2）：帯だけの圧力の理論の一式のうち、数で確かめる所（機構と、尺度の式）。#518 の 99 節。門つき（`_template.entry10`）。
**模型まで。採用の提案ではない。凍結した形（時間の重みを含む）には入っていない。** 格子・質量・離散の発散は試作（MAC・VOF）を呼んで読んだ物：**CCD ではない**。
測る量（この台本で初めて測る）：**圧力の力をステップの間 一定と置く事の、解への効き `D_π(C, 密度比) = ‖x_形 P(C) − x_形 Pπ(Q)(C)‖`**
  （同じ刻み C の、形 P の解と、圧力を小区間ごとに解いた形〔91 節。小区間 Q = 64〕の解の差。質量のノルム ÷ 始めのノルム。帯が 1 セル進んだ時刻。a = 0・擾乱 L）。
  形 P の誤差は、`（圧力を解像した形の誤差）+（D_π に当たる分）` に分かれる：前者は、刻みについて素直な 2 次（93.3 節：形 Pπ(8) の誤差の比は 3.6〜3.9）。**次数の低下を作るのは、D_π の側。**
理論（99.1 節）
  補題 133-1（証明した。道具の行 K4 は、別の道〔常微分方程式を数値で積分〕での確かめ）：流束を止めた 1 ステップの中の厳密な運動（保存の形）
    `d(M(θ)u)/dθ = T u − Dᵀπ(θ)`、`D u(θ) = 0`（T ＝ 運ぶ行列：セル i は、渡す側のセルの値を流束 `F_in` で受け、自分の値を `F_out` で出す。`M(θ) = M₀ + θ(F_in − F_out)`）の終わりの値は、
    **`u(1) = 「(M₀u₀ + T⟨u⟩)/M₁ の、終わりの質量 M₁ での射影」`、`⟨u⟩ = ∫₀¹ u dθ`**。
    （証明：零空間の基底 Z で `u = Zy`。式に Zᵀ を掛けて θ で積分：`ZᵀM₁Z y(1) = ZᵀM₀Z y₀ + ZᵀT Z⟨y⟩`。圧力は `ZᵀDᵀ = 0` で消える。）
    ⇒ **圧力の時間の形 `π(θ)` が終わりの値に効くのは、「渡す値＝速度の時間平均 ⟨u⟩」を通してだけ。** 形 P は、`⟨u⟩` を「圧力は一定」と置いた閉じた形で作る（その `⟨u⟩` に拘束を掛ける）：
    形 P と、ステップの中を厳密に解いた形（小区間 → ∞）の違いは、`⟨u⟩` の違いだけ。
  尺度の式（**導いた式ではなく、大きさの見積もり。見込みの元**）：時間平均が速く変わる渡す側は、重い相が入り始めた軽い制御体積（89 節：`a = C ×（密度比 − 1）÷（そのステップの始めの質量）`、
    速度は `1/(1 + aθ)` の形で θ ≲ 1/a の内に動く）。圧力の応答を、終わりの値が同じ 1 次式に替えた時の時間平均の食い違いの割合を
    `g(a) = [1 − ln(1 + a)/a] − a/(2(1 + a))`（小さい a で `a²/6`、大きい a で 1/2）と置く。このセルが下流へ渡す流束は、**軽い相の流束（∝ C × 1）**：
    運動量の食い違いは `∝ C g(a_k) ×（速度の差：ステップ k で 1/(1 + kx) 倍）`、質量のノルム ÷ 始めのノルム（重い帯が主：∝ √密度比）で
    **`T(密度比, C) = C × S(x, 1/C) ÷ √密度比`、`x = C（密度比 − 1）`、`S(x, n) = Σ_{k=0}^{n−1} g(a_k)/(1 + kx)`、`a_k = x/(1 + kx)`。**
    読み：`x ≫ 1` で `T ≈ C/(2√密度比)`（1 次・大きさは √密度比 で下がる）、`x ≪ 1` で `T ≈ C² √密度比 / 12`（2 次）。
    ⇒ 形 P の低下の窓は `6/密度比 ≲ C ≲ 定数/√密度比`（93.3 節の「低下の場所が、密度比とともに細かい側へ動く」と同じ向き）。
道具の行（`--tools`）
  (K1) 既に在る記録の再現：形 P の誤差（93.3 節：密度比 100、C = 1/4・1/8・1/16 で 2.146e-03・7.511e-04・2.481e-04）と ±1 %。
  (K2) 式 `g(a)` の確かめ：`1 − 1/(1 + aθ)` の時間平均と、終わりの値が同じ 1 次式の時間平均の差を、数値の積分で（a = 0.1・1・10・100：差 ≤ 1e-10）。`g(0.01) ÷ (a²/6)` が 1 ± 0.02、`g(1e6)` が 0.5 ± 1e-3。
       `S` の端：`S(x, n) ÷ (x/12)` が x = 1e-3・n = 4096 で 1 ± 0.05 か（この式は ρ ≫ 1 の時の物なので、係数 1/12 は x n ≫ 1 の時だけ：ここでは `Σ` を直に足した値と、積分の式 `(x/12)(1 − 1/(1 + nx)²)` を比べる）。
  (K3) 小区間の数についての収束：密度比 100・C = 1/4・1/16 で、`D_π` を Q = 32 と 64 で測った差 ÷ 値 ≤ 0.02。
  (K4) 補題 133-1 の、別の道での確かめ：乱数の系（輪の 7 セル・拘束 3・質量は密度比 1e3 まで・流束は乱数）で、零空間の常微分方程式を RK4（4000 段）で積分した終わりの値 − 補題の式：相対 ≤ 1e-8（20 組）。
       既知の違反：補題の式の `⟨u⟩` に、始めの値 `u₀` を入れると合わない事（差 ≥ 1e-3）＝ 物差しが、渡す値への依り方を見る。
  (S1 感度)・(S2 感度)：`482_128` と同じ。
  (M0) 最小の組（印字）：密度比 30・100 の `D_π`（C = 1/4 〜 1/32：粗い側）と、尺度の式 `T`、`D_π ÷ T`。細かい側（見込み Y0 を当てる範囲）は、ここでは流さない。
見込み：下の PRED。**段 1 は、Y0（細かい側は 2 次）だけ：`D_π` を 1 度も測る前に固定した。⇒ 外れ（3 次だった：7.82・7.97、7.42・7.86）。**
  段 2（このコミット。Y0 を読み、測るだけの行 scan・sub・width〔どれも、見た密度比・波数の下見〕を流した後に固定）：Y1（小区間の尺度：見ていない密度比）・Y2（帯の幅：見ていない波数）。
  **Y0 が外れているので、Y1・Y2 のどちらかが外れたら、#482 の止める決まり（続けて 2 本）で止める。**
  〔記録〕この台本の最初の下書き（コミットしていない）は、「事象は 1 セルに 1 回 ⇒ 細かい側は 3 乗」と置いていた。流す前に、ステップごとの和を取り直して 2 乗に直した（`a_k ∼ x` のステップは `1/x` 個ある）。
  大きさの `1/√密度比` も、93.3 節の記録（低下の場所が細かい側へ動く）と向きが合わない事に気づいて、渡す流束を軽い相の物に直した後の形。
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


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_here, fn))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P129 = _load("p129", "482_129_cost_and_local.py")
P127 = P129.P127
QBIG = 64
TY = "帯の並進の模型（拘束つき・提供側。形 P と、圧力を小区間ごとに解いた形 Pπ の差）"
TY2 = "帯の並進の模型（拘束つき・提供側。帯だけの形 Ploc と、全体で解く形 Pπ の差）"
FIX = {"配置": "Y7 の型（帯の幅 N/4・U = (1, 0)・周期・格子にそろう平らな帯）", "格子": "N = 32（固定）", "波数": "m = 4", "帯の位置": "a = 0", "運ぶ値": "提供側", "粘性": "0", "擾乱": "線形・縁の近く（L）",
       "読む時刻": "帯が 1 セル進んだ時刻", "小区間": "Q = 64（圧力を解像した側）"}

TOOLS = {
    "K1": {"長さ": "N = 32、密度比 100、C = 1/4・1/8・1/16、1 セル"},
    "K2": {"長さ": "該当しない：式と数値の積分"},
    "K3": {"長さ": "N = 32、密度比 100、C = 1/4・1/16、1 セル"},
    "K4": {"長さ": "該当しない：未知数 7 の乱数の系（1 ステップ）"},
    "K5": {"長さ": "N = 32、密度比 1（単位の場を 1 セル分 流す）と密度比 1e3（質量の配置）、C = 1/4"},
    "S1 感度": {"長さ": "N = 32、C = 1/8・1/16・1/32、1 セル"},
    "S2 感度": {"長さ": "N = 32、密度比 100、C = 1/4、全てのステップ"},
    "M0": {"長さ": "N = 32、密度比 30・100、C = 1/4〜1/32（印字だけ）"},
}

PRED = {
    "Y0（理論から。`D_π` を測る前に固定）`C × 密度比 ≤ 0.8` の側では、圧力を一定と置く事の効き `D_π` は、刻みの 2 乗で減る（形 P と形 Pπ は、どちらも漸近では 2 次）": {
        "線": "N = 32・a = 0・擾乱 L・密度比 30・100：`C × 密度比 ≤ 0.8` の刻み（密度比 30：C = 1/64・1/128・1/256。100：C = 1/128・1/256・1/512）での `D_π` の、刻みを半分にした時の比 2 つが、どちらの密度比でも [3.4, 4.5]",
        "見積もり": "尺度の式 `T = C S(x, 1/C)/√密度比`（x ≪ 1 で `C² √密度比/12`）の比：密度比 30 で 3.94・3.99、100 で 3.86・3.96（道具の行 M0 の下に、式の値を印字）",
        "感度": "S1 感度",
        "時刻": "帯が 1 セル進んだ時刻",
        "退化": "`D_π` が 1e-10 より小さい組は読まない",
        "床": 1e4,
        "型": [TY],
        "固定": dict(FIX, 範囲="C × 密度比 ≤ 0.8"),
        "軸": {"密度比": [30.0, 100.0]},
        "最小": {TY: "該当しない：見積もりではなく、理論の式（`D_π` を測る前の見込み。粗い側の M0 は、この範囲を含まない）"},
    },
    "Y1（段 2。下見 sub〔密度比 100・300〕の後に固定）小区間 q の形 Pπ(q) に残る、圧力の時刻の効きは、刻み C/q の形 P の物と同じ大きさ：見ていない密度比 1e3・1e4 でも": {
        "線": "N = 32・a = 0・擾乱 L・密度比 1e3・1e4 × C = 1/4・1/8・1/16 × q = 2・4・8（18 組）：`D^(q)(C) ÷ D_π(C/q)` が、全て [0.90, 1.15]",
        "見積もり": "下見（密度比 100・300 の 18 組）は 1.008〜1.043（密度比・q に、ほぼ依らない。C が細かいほど 1 に近い）",
        "感度": "S1 感度",
        "時刻": "帯が 1 セル進んだ時刻",
        "退化": "`D_π(C/q)` が 1e-10 より小さい組は読まない",
        "床": 1e4,
        "型": [TY],
        "固定": dict(FIX, 刻み="C = 1/4・1/8・1/16", 小区間の数="q = 2・4・8"),
        "軸": {"密度比": [1e3, 1e4]},
        "最小": {TY: {"組": "密度比 100・300 × C = 1/4・1/8・1/16 × q = 2・4・8（測るだけの行 sub）の `D^(q)(C) ÷ D_π(C/q)`：18 組で 1.008〜1.043。値＝最大、式＝仮説の値 1", "値": 1.043, "式": 1.0,
                      "軸の値": {"密度比": [100.0, 300.0]}}},
    },
    "Y2（段 2。下見 width〔波数 4・6〕の後に固定）帯に限る事で失う分の割合 `λ_w` は、帯を 1 セル広げるごとに、離散の Poisson の倍率の 2 乗 `r(m)²` で減る：見ていない波数 2・8 でも": {
        "線": "N = 32・a = 0・擾乱 L・密度比 1e3・C = 1/8・q = 8：`λ_{w+1} ÷ λ_w`（波数 2：w = 2→3・3→4・4→5。波数 8：w = 2→3・3→4）の 5 つが、全て `r(m)²` の ±15 % の内（波数 2：r² = 0.460 → [0.391, 0.529]。波数 8：r² = 0.0718 → [0.0610, 0.0826]）",
        "見積もり": "下見：波数 4（r² = 0.2237）で 0.228・0.225・0.224、波数 6（r² = 0.1197）で 0.120・0.120・0.120（w = 2→3・3→4・4→5）",
        "感度": "S1 感度",
        "時刻": "帯が 1 セル進んだ時刻",
        "退化": "`‖x_形 P − x_形 Pπ(q)‖` が 1e-10 より小さい組は読まない",
        "床": 1e3,
        "型": [TY2],
        "固定": dict(FIX, 刻み="C = 1/8", 小区間の数="q = 8", 密度比="1e3", 波数="（軸）"),
        "軸": {"波数": [2, 8]},
        "最小": {TY2: {"組": "密度比 1e3・C = 1/8・q = 8、波数 4・6、w = 0〜5（測るだけの行 width）の `λ_{w+1} ÷ λ_w`：w ≥ 2 で 0.228・0.225・0.224（波数 4：r² = 0.2241）、0.120・0.120・0.120（波数 6：r² = 0.1199）。値＝r² から最も離れた物、式＝その波数の r²", "値": 0.228, "式": 0.2241,
                       "軸の値": {"波数": [4, 6]}}},
    },
}


def g_fun(a):
    """渡す値（時間平均）の食い違い：`1 − 1/(1 + aθ)` の平均 − 終わりの値が同じ 1 次式の平均。"""
    return (1.0 - math.log1p(a) / a) - a / (2.0 * (1.0 + a))


def s_fun(x, n):
    return sum(g_fun(x / (1.0 + k * x)) / (1.0 + k * x) for k in range(n))


def t_fun(ratio, C):
    """尺度の式 `T = C × S(x, 1/C) ÷ √密度比`（大きさの見積もり。係数は置いていない）。"""
    return C * s_fun(C * (ratio - 1.0), int(round(1.0 / C))) / math.sqrt(ratio)


def d_pi(ratio, C, q=QBIG):
    return float(np.linalg.norm(P129.march(ratio, C, "P") - P129.march(ratio, C, "Ppi", q)))


def d_row(ratio, Cs, tag=""):
    d = [d_pi(ratio, C) for C in Cs]
    t = [t_fun(ratio, C) for C in Cs]
    print("%s密度比 %g（C = %s。`C × 密度比` %s）" % (tag, ratio, "・".join("1/%d" % int(round(1 / C)) for C in Cs), "・".join("%.3g" % (C * ratio) for C in Cs)))
    print("      `D_π` %s｜比 %s" % ("・".join("%.3e" % x for x in d), "・".join("%.2f" % (d[i] / d[i + 1]) for i in range(len(d) - 1))))
    print("      式 `T` %s｜比 %s｜`D_π ÷ T` %s" % ("・".join("%.3e" % x for x in t), "・".join("%.2f" % (t[i] / t[i + 1]) for i in range(len(t) - 1)), "・".join("%.3f" % (d[i] / t[i]) for i in range(len(d)))))
    return d


def lemma_case(seed, wrong=False):
    """補題 133-1 の、別の道での確かめ：輪の系の零空間の常微分方程式を RK4 で積分した終わりの値と、補題の式の相対の差。`wrong`：式の `⟨u⟩` に `u₀` を入れる（既知の違反）。"""
    rng = np.random.default_rng(seed)
    n, mc = 7, 3
    D = rng.standard_normal((mc, n))
    Z = np.linalg.svd(D)[2][mc:].T
    F = 10.0 ** rng.uniform(0.0, 3.0, n)            # F[i]：セル i−1 → セル i の流束
    T = np.zeros((n, n))
    for i in range(n):
        T[i, i - 1] += F[i]
        T[i, i] -= F[(i + 1) % n]
    dM = F - np.roll(F, -1)
    M0 = 10.0 ** rng.uniform(0.0, 3.0, n) + np.maximum(-dM, 0.0)
    y = rng.standard_normal(n - mc)
    u0 = Z @ y
    st = np.concatenate([y, np.zeros(n - mc)])

    def rhs(th, s_):
        yy = s_[:n - mc]
        A = Z.T @ ((M0 + th * dM)[:, None] * Z)
        return np.concatenate([np.linalg.solve(A, Z.T @ (T @ (Z @ yy)) - Z.T @ (dM * (Z @ yy))), yy])
    ns = 4000
    h = 1.0 / ns
    for j in range(ns):
        th = j * h
        k1 = rhs(th, st)
        k2 = rhs(th + h / 2, st + h / 2 * k1)
        k3 = rhs(th + h / 2, st + h / 2 * k2)
        k4 = rhs(th + h, st + h * k3)
        st = st + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    M1 = M0 + dM
    ua = u0 if wrong else Z @ st[n - mc:]
    free = (M0 * u0 + T @ ua) / M1
    proj = Z @ np.linalg.solve(Z.T @ (M1[:, None] * Z), Z.T @ (M1 * free))
    return float(np.linalg.norm(Z @ st[:n - mc] - proj) / np.linalg.norm(proj))


def place_check(n=32):
    """座標・添字・物理の位置の対応の、既知の正解（B の #482 7535694493 の 4。測るだけの行 `where`・`far` が、戻り値の添字を場所として読む為の土台）。
    (i) 単位の場を流す：密度比 1（質量は一様）・拘束なし・提供側の値で、1 つの列（v の線）・1 つの面（u の線）にだけ 1 を置いた場を、帯が 1 セル進む間（`nc` ステップ）流す。
        保存の形の輸送は、重心を、1 ステップにクーラン数だけ進める（流れは、添字の増える向き：`482_123c_band.py` の `ring_L` の注）：**既知の正解＝流した後の重心は `i₀ + 1`、
        `Sb` を掛けた戻り値の座標では `i₀`**（戻り値の添字 i ＝ 始めの配置の列 i）。
    (ii) 質量の配置：配置の定義「帯 [N/8, 3N/8)」（`482_125_source.py` の頭の注）から、**既知の正解＝始めの質量の重い添字は、v の線で N/8〜3N/8 − 1、u の線で N/8〜3N/8**
        （u の添字 j は、v の列 j − 1 と j の間の面：両端の N/8・3N/8 は、半分 重い＝質量の比 (1 + 密度比)/(2 密度比)）。終わりの時刻の質量（流した座標）は、1 つ先へずれる。
    返す：(重心のずれの最大, 重い添字の組が正解と合うか, 端の面の質量の比 − 正解)。"""
    Bu = P129.P125.get(n, 1.0, 4, 0.25)
    idx = np.arange(n)
    i0, dev = n // 2, 0.0
    for blk in (0, 2):
        g = np.zeros(4 * n)
        g[blk * n + i0] = 1.0
        for k in range(Bu.nc):
            g = Bu.step(k, 1.0, "A1m", constrained=False) @ g
        lab, ret = g[blk * n:(blk + 1) * n], (Bu.Sb @ g)[blk * n:(blk + 1) * n]
        dev = max(dev, abs(float(lab @ idx / lab.sum()) - (i0 + 1)), abs(float(ret @ idx / ret.sum()) - i0))
    ratio = 1e3
    Bm = P129.P125.get(n, ratio, 4, 0.25)
    m0, m1 = Bm.mass(0), Bm.mass(Bm.nc)
    hv = lambda mm, blk: [j for j in range(n) if mm[blk * n + j] > 0.25 * float(mm.max())]                                  # noqa: E731
    sets = (hv(m0, 2) == list(range(n // 8, 3 * n // 8)) and hv(m0, 0) == list(range(n // 8, 3 * n // 8 + 1))
            and hv(m1, 2) == list(range(n // 8 + 1, 3 * n // 8 + 1)) and hv(Bm.Sb @ m1, 2) == list(range(n // 8, 3 * n // 8)))
    half = max(abs(float(m0[j] / m0[n // 4]) - (1.0 + ratio) / (2.0 * ratio)) for j in (n // 8, 3 * n // 8))
    return dev, sets, half


def tools():
    ok = {}
    rec = {0.25: 2.146e-03, 0.125: 7.511e-04, 0.0625: 2.481e-04}
    e1 = max(abs(P129.err(100.0, C, "P") / v - 1.0) for C, v in rec.items())
    ok["K1"] = e1 <= 0.01
    print("(K1) 形 P の誤差（密度比 100）− 93.3 節の記録：相対の差の最大 %.1e  %s" % (e1, "当たり" if ok["K1"] else "外れ"))
    xg, wg = np.polynomial.legendre.leggauss(64)
    th, wt = 0.5 * (xg + 1.0), 0.5 * wg
    e2 = 0.0
    for a in (0.1, 1.0, 10.0, 100.0):
        num = 0.0
        edges = np.concatenate([[0.0], np.logspace(-6, 0, 25)])
        for lo, hi in zip(edges[:-1], edges[1:]):
            t = lo + (hi - lo) * th
            num += float(((hi - lo) * wt * (1.0 - 1.0 / (1.0 + a * t))).sum())
        e2 = max(e2, abs((num - 0.5 * (1.0 - 1.0 / (1.0 + a))) - g_fun(a)))
    lo_, hi_ = g_fun(0.01) / (0.01 ** 2 / 6.0), g_fun(1e6)
    xs, nn = 1e-3, 4096
    sm = s_fun(xs, nn) / ((xs / 12.0) * (1.0 - 1.0 / (1.0 + nn * xs) ** 2))
    ok["K2"] = e2 <= 1e-10 and abs(lo_ - 1.0) <= 0.02 and abs(hi_ - 0.5) <= 1e-3 and abs(sm - 1.0) <= 0.05
    print("(K2) 式 `g(a)` − 数値の積分：差の最大 %.1e。`g(0.01) ÷ (a²/6)` %.4f、`g(1e6)` %.6f、`S(1e-3, 4096)` ÷ 積分の式 %.4f  %s" % (e2, lo_, hi_, sm, "当たり" if ok["K2"] else "外れ"))
    e3 = max(abs(d_pi(100.0, C, 32) / d_pi(100.0, C, 64) - 1.0) for C in (0.25, 0.0625))
    ok["K3"] = e3 <= 0.02
    print("(K3) `D_π` の、小区間の数（32 と 64）についての差 ÷ 値（密度比 100・C = 1/4・1/16）：%.1e  %s" % (e3, "当たり" if ok["K3"] else "外れ"))
    e4 = max(lemma_case(sd) for sd in range(20))
    v4 = min(lemma_case(sd, True) for sd in range(20))
    ok["K4"] = e4 <= 1e-8 and v4 >= 1e-3
    print("(K4) 補題 133-1：RK4 で積分した終わりの値 − 補題の式（20 組）相対の差の最大 %.1e。既知の違反（`⟨u⟩` に `u₀` を入れる）差の最小 %.1e  %s" % (e4, v4, "当たり" if ok["K4"] else "外れ"))
    d = P127.seq(10.0, "S", "IE", (0.125, 0.0625, 0.03125))
    ok["S1 感度"] = d[1] > 0 and d[0] / d[1] <= 3.0
    print("(S1 感度) 陰的 Euler・密度比 10・擾乱 S：比 %.2f  %s" % (d[0] / d[1], "当たり" if ok["S1 感度"] else "外れ"))
    nbad = P127.norm_max(100.0, 0.25, "Rbad") - 1.0
    ok["S2 感度"] = nbad >= 1e-3
    print("(S2 感度) 質量を入れない射影（既知の違反）・密度比 100・C = 1/4：ノルムの最大 − 1 = %+.3e  %s" % (nbad, "当たり" if ok["S2 感度"] else "外れ"))
    CP = (0.25, 0.125, 0.0625, 0.03125)
    for ratio in (30.0, 100.0):
        d_row(ratio, CP, "(M0) ")
    ok["M0"] = True
    dev, sets, half = place_check()
    ok["K5"] = dev <= 1e-9 and sets and half <= 1e-9
    print("(K5) 座標の対応：単位の場を 1 セル分 流した後の重心 − 既知の正解（流した座標 `i₀ + 1`・戻り値の座標 `i₀`。u・v の線の最大）%.1e。質量の重い添字の組が正解と合う：%s。"
          "端の面の質量の比 − `(1 + 密度比)/(2 密度比)` %.1e  %s" % (dev, sets, half, "当たり" if ok["K5"] else "外れ"))
    return ok


def main():
    keys = list(PRED)
    res = {}
    hit = True
    for ratio, Cs in ((30.0, (1 / 64, 1 / 128, 1 / 256)), (100.0, (1 / 128, 1 / 256, 1 / 512))):
        d = d_row(ratio, Cs, "    ")
        hit = hit and min(d) >= 1e-10 and all(3.4 <= d[i] / d[i + 1] <= 4.5 for i in (0, 1))
    print("Y0：`C × 密度比 ≤ 0.8` の側の、`D_π` の比（刻みを半分に）が [3.4, 4.5]  %s" % ("当たり" if hit else "外れ"))
    res[keys[0]] = hit
    v = []
    for ratio in (1e3, 1e4):
        v += sub_rows(ratio)
    hit1 = all(0.90 <= x <= 1.15 for x in v)
    print("Y1：`D^(q)(C) ÷ D_π(C/q)`（密度比 1e3・1e4 の 18 組）最小 %.3f・最大 %.3f：[0.90, 1.15]  %s" % (min(v), max(v), "当たり" if hit1 else "外れ"))
    res[keys[1]] = hit1
    hit2 = True
    for m, ws in ((2, (0, 1, 2, 3, 4, 5)), (8, (0, 1, 2, 3, 4))):
        lv = width_row(1e3, 0.125, 8, m, ws)
        r2 = r_poisson(m) ** 2
        rr = [lv[i + 1] / lv[i] for i in range(2, len(ws) - 1)]
        okm = all(0.85 * r2 <= x <= 1.15 * r2 for x in rr)
        print("    波数 %d：w ≥ 2 の隣との比 %s、`r²` = %.4f（±15 %%：[%.4f, %.4f]）  %s" % (m, "・".join("%.4f" % x for x in rr), r2, 0.85 * r2, 1.15 * r2, "内" if okm else "外"))
        hit2 = hit2 and okm
    print("Y2：帯に限る事で失う分は、1 セルごとに `r(m)²` で減る（波数 2・8）  %s" % ("当たり" if hit2 else "外れ"))
    res[keys[2]] = hit2
    return res


def measure_scan():
    """測るだけ（見込みは置いていない。Y0 の外れの後の、形の下見）：密度比 300〜1e6 の `D_π`（粗い側）を、小区間 Q = 64・256（C = 1/4・1/8 は 1024 も）で。"""
    CP = (0.25, 0.125, 0.0625, 0.03125)
    for ratio in (300.0, 1e3, 1e4, 1e5, 1e6):
        print("密度比 %g（C = 1/4・1/8・1/16・1/32。`C × 密度比` %s）" % (ratio, "・".join("%.3g" % (C * ratio) for C in CP)))
        for q in (64, 256, 1024):
            Cs = CP if q < 1024 else CP[:2]
            d = [d_pi(ratio, C, q) for C in Cs]
            print("    Q = %4d：`D_π` %s｜比 %s｜`D_π ÷ C` %s" % (q, "・".join("%.3e" % x for x in d), "・".join("%.2f" % (d[i] / d[i + 1]) for i in range(len(d) - 1)),
                                                        "・".join("%.3e" % (d[i] / Cs[i]) for i in range(len(d)))), flush=True)
        eP = [float(np.linalg.norm(P129.march(ratio, CP[i], "P") - P129.march(ratio, CP[i + 1], "P"))) for i in range(3)]
        print("    形 P の逐次の差 %s｜比 %s" % ("・".join("%.3e" % x for x in eP), "・".join("%.2f" % (eP[i] / eP[i + 1]) for i in range(2))), flush=True)


def d_sub(ratio, C, q, Q=QBIG):
    """小区間 q の形 Pπ(q) に残る、圧力の時刻の効き：`D^(q)(C) = ‖x_形 Pπ(q)(C) − x_形 Pπ(Q)(C)‖`。"""
    return float(np.linalg.norm(P129.march(ratio, C, "Ppi", q) - P129.march(ratio, C, "Ppi", Q)))


def sub_rows(ratio, Cs=(0.25, 0.125, 0.0625), qs=(2, 4, 8), tag="    "):
    """尺度の仮説「小区間 q の形の、圧力の時刻の効きは、刻み C/q の形 P の物と同じ大きさ」：`D^(q)(C) ÷ D_π(C/q)` を並べる。返す：比の並び。"""
    out = []
    for C in Cs:
        row = []
        for q in qs:
            ds, dp = d_sub(ratio, C, q), d_pi(ratio, C / q)
            row.append(ds / dp)
            out.append(ds / dp)
        print("%s密度比 %g・C = 1/%d：`D^(q)(C) ÷ D_π(C/q)`（q = %s）%s｜`D^(q)` %s" % (
            tag, ratio, int(round(1 / C)), "・".join("%d" % q for q in qs), "・".join("%.3f" % r for r in row),
            "・".join("%.3e" % d_sub(ratio, C, q) for q in qs)), flush=True)
    return out


def measure_sub():
    """測るだけ（見込みは置いていない。尺度の仮説の、見た密度比〔100・300〕での下見）。"""
    for ratio in (100.0, 300.0):
        sub_rows(ratio)


_SOLM = {}


def march_m(ratio, C, form, q, w, m, n=32, ic="L"):
    """`P129.march` と同じ（界面に沿う波数 m を替えられる物。控えの鍵に m を入れる）。"""
    key = (ratio, C, form, q, w, m, n, ic)
    if key not in _SOLM:
        B = P129.P125.get(n, ratio, m, C)
        g = np.sqrt(B.mass(0)) * B.x0(ic)
        n0 = float(np.linalg.norm(g))
        for k in range(B.nc):
            g = P129.gmap(B, k, form, q, w) @ g
        _SOLM[key] = B.Sb @ g / n0
    return _SOLM[key]


def r_poisson(m, n=32):
    """離散の Poisson の解（界面に沿う波数 m の 1 つの波）が、界面から 1 セル離れるごとに掛かる倍率：`r + 1/r = 4 − 2cos(2πm/n)` の小さい方。"""
    return math.exp(-math.acosh(2.0 - math.cos(2.0 * math.pi * m / n)))


def lam(ratio, C, q, w, m):
    """帯に限る事で失う分の割合：`λ_w = ‖x_形 Ploc(q, w) − x_形 Pπ(q)‖ ÷ ‖x_形 P − x_形 Pπ(q)‖`（帯が空なら 1、全てのセルなら 0）。"""
    xg = march_m(ratio, C, "Ppi", q, None, m)
    return float(np.linalg.norm(march_m(ratio, C, "Ploc", q, w, m) - xg) / np.linalg.norm(march_m(ratio, C, "P", 1, None, m) - xg))


def width_row(ratio, C, q, m, ws=(0, 1, 2, 3, 4, 5), tag="    "):
    v = [lam(ratio, C, q, w, m) for w in ws]
    print("%s密度比 %g・C = 1/%d・q = %d・波数 m = %d（`2πm/N` = %.3f。Poisson の倍率 r = %.3f）：`λ_w`（w = %s）%s｜隣との比 %s" % (
        tag, ratio, int(round(1 / C)), q, m, 2 * math.pi * m / 32, r_poisson(m), "・".join("%d" % w for w in ws), "・".join("%.3e" % x for x in v),
        "・".join("%.3f" % (v[i + 1] / v[i]) for i in range(len(v) - 1))), flush=True)
    return v


def measure_width():
    """測るだけ（見込みは置いていない。見た波数 m = 4 での、帯の幅についての下見）。"""
    for ratio, C in ((1e3, 0.125), (1e3, 0.0625), (100.0, 0.125)):
        width_row(ratio, C, 8, 4)
    width_row(1e3, 0.125, 8, 6)          # 2 つ目の波数（最小の組が、波数の軸を動かす為）


def measure_subref():
    """測るだけ（B の #482 7481968930：Y1 の外れを見分ける行。1 回だけ）。密度比 1e4 の `D^(q)(C) ÷ D_π(C/q)` を、参照の小区間 Q = 64（読む行と同じ）・256・1024 で。
    比が 1 に戻れば、外れは物差し（参照の小区間が足りない）。戻らなければ、仮説の側。Q = 1024 は、C/q ≥ 1/64 の 8 組だけ（C = 1/16・q = 8 は、計算の時間の為に除く）。"""
    ratio, Cs, qs = 1e4, (0.25, 0.125, 0.0625), (2, 4, 8)
    for Q in (64, 256, 1024):
        for C in Cs:
            row = []
            for q in qs:
                if Q == 1024 and C / q < 1.0 / 64 - 1e-12:
                    row.append("―")
                    continue
                row.append("%.3f" % (d_sub(ratio, C, q, Q) / d_pi(ratio, C / q, Q)))
            print("    密度比 %g・参照 Q = %4d・C = 1/%d：`D^(q)(C) ÷ D_π(C/q)`（q = 2・4・8）%s" % (ratio, Q, int(round(1 / C)), "・".join(row)), flush=True)


def measure_wneed():
    """式の値だけ（新しい計算は無い。B の #482 7482453542：費用の利点が、格子・波長でどう変わるかの分析の材料）。
    帯に限る事で失う分 `λ_w ≈ λ₀ r²ʷ` を ε 以下にする帯の幅 `w = ln(λ₀/ε) ÷ (2|ln r|)`（λ₀ = 0.8：width の行の w = 0 の値の上の端）。
    `r`：界面に沿う波長（セルの数）ごとの、離散の Poisson の倍率。帯のセルの割合：帯の幅 `2w + 1` ÷ 界面に直交する向きの格子の数 N⊥（界面 1 本・箱の端から端まで）。"""
    lam0 = 0.8
    print("界面に沿う波長（セル）｜r²｜ε = 5 % の w｜ε = 20 % の w｜w ÷ 波長（ε = 5 %）｜帯のセルの割合（ε = 5 %。N⊥ = 32・128・512）")
    for lt in (4, 8, 16, 32, 64, 128, 256):
        r = math.exp(-math.acosh(2.0 - math.cos(2.0 * math.pi / lt)))
        w5 = math.log(lam0 / 0.05) / (2.0 * abs(math.log(r)))
        w20 = math.log(lam0 / 0.20) / (2.0 * abs(math.log(r)))
        fr = ["%.2f" % min(1.0, (2 * math.ceil(w5) + 1) / nn) for nn in (32, 128, 512)]
        print("    %4d｜%.4f｜%.1f（切り上げ %d）｜%.1f（切り上げ %d）｜%.3f｜%s" % (lt, r * r, w5, math.ceil(w5), w20, math.ceil(w20), w5 / lt, "・".join(fr)))


def measure_where():
    """測るだけ（見込みは置いていない。#482 の順 161：B の 7528718730 の 1。129 節）：圧力の時刻の効き `x_形 P − x_形 Pπ(256)`（質量のノルムの座標）の 2 乗が、どの制御体積に在るか。
    場所の取り方は、台本 `482_126` の測るだけの行 `where` と同じ：前の縁＝1 セル進んだ後の、帯の前の縁の列（`3N/8 + 1`）の ±2 個。後ろの縁＝同じく `N/8 + 1` の ±2 個。
    ずれ j ごとの割合（j = −2〜+2）と、u の線・v の線の割合も出す。"""
    n = 32
    # 〔足し：#482 の A の 7534852125 以後の対応表の確かめ〕`march` の戻り値は `Sb @ g`（`482_129` の 239 行。`Sb` ＝ `482_74` の `shift_back`：(Sb x)_i = x_{i+1}）：
    # 戻り値の添字 i ＝ 終わりの時刻の列 i + 1 ＝ 始めの時刻の配置の列 i。戻り値の座標での質量は、始めの質量 `mass(0)`。重い列（質量が最大の半分より大）を印字する。
    Bm = P129.P125.get(n, 1e3, 4, 0.25)
    m0 = Bm.mass(0)
    hv = lambda blk: [j for j in range(n) if m0[blk * n + j] > 0.5 * float(m0.max())]                                      # noqa: E731
    print("配置（戻り値の添字。密度比 1e3）：u の線の重い添字 %s｜v の線の重い添字 %s｜`Sb` を掛けた後の質量 ＝ 始めの質量（差の最大 %.1e）"
          % (hv(0), hv(2), float(np.abs(Bm.Sb @ Bm.mass(Bm.nc) - m0).max())))
    for ratio in (1e3, 1e5):
        for C in (0.25, 0.0625):
            d2 = (P129.march(ratio, C, "P") - P129.march(ratio, C, "Ppi", 256)) ** 2
            tot = float(d2.sum())
            nb = d2.size // n
            col = d2.reshape(nb, n).sum(axis=0) / tot
            fr = [float(col[(3 * n // 8 + 1 + j) % n]) for j in range(-2, 3)]
            bk = [float(col[(n // 8 + 1 + j) % n]) for j in range(-2, 3)]
            print("密度比 %g・C = 1/%d（`D_π` = %.3e）：前の縁の ±2 個 %.3f（j = −2〜+2：%s）｜後ろの縁の ±2 個 %.3f（%s）｜ほか %.3f｜u の線 %.3f・v の線 %.3f"
                  % (ratio, int(round(1 / C)), math.sqrt(tot), sum(fr), "・".join("%.3f" % x for x in fr), sum(bk), "・".join("%.3f" % x for x in bk), 1.0 - sum(fr) - sum(bk),
                     float(d2[:2 * n].sum()) / tot, float(d2[2 * n:].sum()) / tot), flush=True)


def measure_far():
    """測るだけ（見込みは置いていない。#482 の順 165：B の 7529992834 の 2 節の 1。133 節）：圧力の時刻の効き `d = x_形 P − x_形 Pπ(256)`（質量のノルムの座標）の、
    帯の前の縁の近く（列 `3N/8 + 1` の ±2 個）と、離れた所（前の縁の列からも、後ろの縁の列 `N/8 + 1` からも 4 個以上。帯の外＝軽い側だけ）の、ノルムと、刻みを半分にした時の比。
    あわせて、前の縁から軽い側へ k 個離れた列の、振幅（列の 2 乗の和の平方根）と、隣の列との比（並べる物：波数 m = 4 の離散の Poisson の倍率 r(4)）。場所の取り方は、行 `where` と同じ。"""
    n = 32
    jf, jb = 3 * n // 8 + 1, n // 8 + 1
    dist = lambda j, j0: min((j - j0) % n, (j0 - j) % n)                          # noqa: E731
    near = np.array([dist(j, jf) <= 2 for j in range(n)])
    out = np.array([not (n // 8 <= j < 3 * n // 8 + 1) for j in range(n)])       # 帯（1 セル進んだ後）の外
    far = np.array([dist(j, jf) >= 4 and dist(j, jb) >= 4 for j in range(n)]) & out
    print("離れた所の列の数 %d（N = 32）。r(4) = %.4f" % (int(far.sum()), r_poisson(4)))
    Cs = (0.25, 0.125, 0.0625, 0.03125)
    for ratio in (1e3, 1e5):
        nn, ff, prof = [], [], None
        for C in Cs:
            d2 = (P129.march(ratio, C, "P") - P129.march(ratio, C, "Ppi", 256)) ** 2
            col = d2.reshape(d2.size // n, n).sum(axis=0)
            nn.append(math.sqrt(float(col[near].sum())))
            ff.append(math.sqrt(float(col[far].sum())))
            if C == 0.125:
                prof = [math.sqrt(float(col[(jf + k) % n])) for k in range(0, 11)]
        print("密度比 %g（C = 1/4・1/8・1/16・1/32）" % ratio)
        print("    前の縁の ±2 個：%s｜比 %s" % ("・".join("%.3e" % x for x in nn), "・".join("%.2f" % (nn[i] / nn[i + 1]) for i in range(3))))
        print("    離れた所（軽い側）：%s｜比 %s｜離れた所 ÷ 前の縁 %s" % ("・".join("%.3e" % x for x in ff), "・".join("%.2f" % (ff[i] / ff[i + 1]) for i in range(3)),
                                                         "・".join("%.4f" % (ff[i] / nn[i]) for i in range(4))))
        print("    C = 1/8：前の縁から軽い側へ k 個（k = 0〜10）の列の振幅 %s" % "・".join("%.2e" % x for x in prof))
        print("    隣の列との比（k → k + 1）%s" % "・".join("%.3f" % (prof[k + 1] / prof[k]) for k in range(10)), flush=True)


if __name__ == "__main__":
    entry10(tools, main, {"scan": measure_scan, "sub": measure_sub, "width": measure_width, "subref": measure_subref, "wneed": measure_wneed, "where": measure_where, "far": measure_far},
            PRED, TOOLS, __file__)
