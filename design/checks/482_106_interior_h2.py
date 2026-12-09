"""#482 順 106（模型 (d)：随伴の対 + ライブラリの片側の閉じ方。内部の誤差の h² の成分は、界面のどの量から来るか）。#518 の 69 節。門つき（`_template.entry7`）。
方式：CCD〔結合〕から導いた `T = I − (h²/24)D₂` を、随伴の対に（`482_101_adjoint_library.py` の `build` を、そのまま呼ぶ。作用素は変えない）。
模型：1 次元・周期・静止の界面 2 つ（x₁ = (5 + a₁)/16、x₂ = (11 + a₂)/16。相 +〔β = r〕は x₁ < x < x₂、相 −〔β = 1〕は外）。
      `(1/h) Dm T F̃ = f`、`F̃ = b ∘ (Tᵀ Gd u)`、`b = 1/(TᵀR)`。製造解：`βu′ = F = sin(6πx) + c₀`、f = F′ = 6π cos(6πx)（節点の点の値）。

置く式（定理 101-1 の (b)(c) を、界面ごとに分けた物。**流す前に固定**。69.1 節）
  界面 Γ（切られた区間の左側の割合 a、左の相 β_L・右の相 β_R、`[1/β] = 1/β_R − 1/β_L`）をまたぐ、解の誤差 e = u_h − u の跳び（c の分を除く）：
      **J_Γ = (h²/2) B₂(a) [1/β] f(x_Γ) + O(h³)、 B₂(a) = a² − a + 1/6**
  流束の定数（内部の流束の誤差）：**c = −Σ_Γ J_Γ ÷ Σ_g R_g**、Σ_g R_g = (x₂ − x₁)/r + 1 − (x₂ − x₁)。
  内部の解の誤差：`e(x) = α + c ∫₀ˣ dx/β + Σ_{Γ < x} J_Γ + O(h⁴)`（区分的に 1 次。相ごとに傾き c/β、界面ごとに跳び J）。
  直し（右辺だけ。行列は変えない）：切られた区間の勾配の式に、既知の量 γ_Γ = −J_Γ を足す：`F̃ = b ∘ Tᵀ(Gd u − γ)`、右辺は `f + (1/h) Dm T (b ∘ Tᵀγ)`。

道具の行（`--tools`）
  (T1) `T = I`（基準）では、c は、解かずに和だけで出る（流束は発散の式の和、c は周期の条件）：解いて測った c と、和で出した c が一致（相対 1e-6）。
  (T2) c の測り方：内部の面（切られた区間から 10 より遠い）の `F_h − F*` の平均。そのばらつき（最大 − 最小）が、|c| の 5 % 以下（N = 336、比 10、(d)）。
  (T5) 比べの成立：格子 96・176・256・336 で、切片の集合が同じ（1 次元）。
  (S1 感度) 切られた区間の抵抗の割合を 0.1 ずらす（R だけ）と、c が、式の見積もり `−F(x₁) δR ÷ ΣR`（δR = 0.1 h (1 − 1/r)）だけ動く（比 [0.7, 1.3]、動きは 1e-9 以上。N = 176、比 10）。
            〔直し〕はじめの線「|c| が 10 倍以上」は、大きさを計算せずに置いた物で、外れた（5 倍。この位置では F(x₁) = 0.15 と小さい）。動きの式を先に書いて、線にした。見込みは変えない。
  (F1 床) N = 336・比 1e3・(d)：|c| ÷ 右辺に丸めの大きさの乱れ（相対 1e-14）を入れた時の c の変化 ≥ 10。
  (M0) 最小の組の値（位相 (0.4, 0.8)、比 10、N = 96・176）：解の誤差の際・内部（印字だけ）。

見込み：下の PRED（X1〜X4）。

実行の記録
  式と見込み X1〜X4 を固定した版 1e9d2c2。道具の行は 2 回：
   1 回目（1e9d2c2）：S1 外れ（線「|c| が 10 倍以上」は、大きさを計算せずに置いた物：5 倍）。線を、動きの式から置き直した（99768c6）。見込みは変えていない。
   2 回目（99768c6。`--tools`、約 15 秒）：全て当たり。
    (T1) T = I：解いて測った c = −9.384148e-05、和で出した c = −9.384148e-05（相対の差 2.4e-10）
    (T2) (d)・N = 336・比 10：c = −8.5553e-06、内部の面でのばらつき 2.4e-08（0.28 %）
    (T5) 格子 96・176・256・336 で切片の集合が同じ  (S1) 動き −1.166e-04、式の見積もり −1.167e-04（比 1.00）  (F1) c = −1.012e-05、乱れによる変化 2.5e-14
  読む行（99768c6。`--read`、約 50 秒）：見込み 4 本、外れ 3 本（X2・X3・X4）。`--ack … 3` を付けた。止めた。
    X1 当たり：c_測 ÷ c_式（N = 96・176・256・336）＝ 1.046・1.025・1.017・1.013｜0.921・0.955・0.969・0.976｜0.892・0.942・0.960・0.970（比 10。比 1e3 も 3 桁まで同じ）
    X2 外れ：比 1 で、c_測 の傾き 4.70〜4.76（線の中）、際 1.94〜2.06（線の中）、**内部の解 2.55〜2.61（線 ≥ 3.6）**
    X3 外れ：区分的に 1 次の成分を引いた残りの傾き 1.56〜1.84（線 ≥ 3.5）。合わせた s ÷ c_測 は 0.998〜1.001（線の中）
    X4 外れ：直した後の c ÷ 直す前 0.013〜0.031（線の中）、際 1.90〜2.06（線の中）、**内部の解 2.07〜2.29（線 ≥ 2.6）**。直した後の c の傾きは 2.95〜3.01
    外れの 3 本は、どれも「内部の解の次数」の読み。原因の候補（確かめていない）：内部を「切られた区間から 10 節点より遠い」と、節点の数で取った
    （際の誤差の、節点ごとに減る尾が残る。比 1 の 内部 ÷ 際 が 8.6e-3・4.6e-3・3.8e-3・3.7e-3 と一定に近づく）。値の表は #518 の 69 節。
  読み直し（360640b。`--measure reread`、約 80 秒。F の知らせによる 1 回。内部＝界面から物理の距離 1/16 より遠い節点：72・132・192・252 個。線・見込みは同じ）
    線のとおりの語：X1 当たり・X2 当たり・X3 当たり・X4 当たり。はじめの読み（X2・X3・X4 外れ）は「道具の誤り（領域の取り方）」。
    対ごとの傾き（96→176・176→256・256→336。6 組の幅）：内部 2.80〜4.41・1.91〜2.13・1.95〜2.00｜1 次の成分を引いた残り 7.69〜7.71・12.59〜12.70・4.00〜5.75
      ｜h² の項を直した後の内部 7.39〜8.19・3.22〜4.56・2.97〜3.02。比 1：内部 7.78〜7.88・4.56〜4.89・3.07〜3.09｜残り 7.71〜7.74・11.90〜12.10・6.12〜6.39。
    粗い格子（N = 96：内部の端が界面から 6 節点）は尾で傾きが大きく出る：X2 の線（96 → 336 の傾き ≥ 3.6：5.84〜5.90）は、次数の読みではない。
    比 1 の最後の対 3.1 の原因の候補（確かめていない）：誤差から全節点の平均を引く取り方（際の h² × 数節点 ÷ N = h³ の定数）。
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
from _template import entry7, phases_match  # noqa: E402

_spec = importlib.util.spec_from_file_location("p101", os.path.join(_here, "482_101_adjoint_library.py"))
P101 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P101)
W, PH = P101.W, P101.PH
GRIDS = (96, 176, 256, 336)
RATIOS = (10.0, 1e3)

TOOLS = {
    "T1": {"長さ": "N = 176（和で出す c は格子に依らず厳密な式）"},
    "T2": {"長さ": "N = 336（内部の面は 290 以上）"},
    "T5": {"長さ": "読む行の格子 4 つ"},
    "S1 感度": {"長さ": "N = 176、比 10（ずれ 0.1 の効きは F(x₁) × 0.1 h の大きさ：1e-4。床は 1e-13）"},
    "F1 床": {"長さ": "N = 336、比 1e3（最も厳しい組）"},
    "M0": {"長さ": "N = 96・176（印字だけ）"},
}

_COMMON = {
    "時刻": "該当しない：静的な問題",
    "最小": "該当しない：数え上げの見込みではない（式の係数と次数の見込み）",
    "感度": "S1 感度",
}
PRED = {
    "X1 流束の定数 c は、式 c = −ΣJ ÷ ΣR（J = (h²/2) B₂(a) [1/β] f(x_Γ)）に合う": dict(_COMMON, **{
        "線": "(d)、比 10・1e3、位相 3 つ（6 組）：N = 336 で c_測 ÷ c_式 が [0.85, 1.15]、かつ |c_測 ÷ c_式 − 1| が N = 96 より N = 336 で小さい",
        "見積もり": "定理 101-1 の (b)：c = [Σ R(Tτ^G) + …] ÷ ΣR。相の塊の和 (h/β)(h/12)[F′]、切られた区間の 1 次のモーメント (h²/2)a(1 − a)[1/β]F′ を、界面ごとにまとめると B₂(a)。"
                  "次の項は h の 1 次だけ小さい（h × 6π ≈ 0.06：N = 336）",
        "退化": "|c_式| が、その組の |J| の和の 1 % より小さい（2 つの界面が打ち消す）組は「読めない」",
        "床": 100,
    }),
    "X2 比 1 では、c は h² の成分を持たず、内部の解は 4 次": dict(_COMMON, **{
        "線": "(d)、比 1、位相 3 つ：|c_測| の傾き（96 → 336）≥ 3.5、内部の解の誤差の傾き（96 → 336）≥ 3.6。際の傾きは [1.65, 2.35]",
        "見積もり": "[1/β] = 0 で J = 0（h³ の項も [1/β] に比例する見込み）。内部は発散の側の 4 次、際は勾配の側の端の欠け（h²、局所）",
        "退化": "誤差が床（1e-12）に届いた格子は除く",
        "床": 10,
    }),
    "X3 比 ≠ 1 の内部の解の誤差は、区分的に 1 次の成分（相ごとの定数 + c ∫dx/β）で尽きる": dict(_COMMON, **{
        "線": "(d)、比 10・1e3、位相 3 つ：内部の節点で、e から、最小二乗で合わせた (α₊, α₋, s ∫dx/β) を引いた残りの最大の傾き（96 → 336）≥ 3.5。"
              "合わせた s ÷ c_測 が [0.95, 1.05]（N = 336）",
        "見積もり": "定理 101-1 の (c)：Gd e = T⁻ᵀ[(TᵀR)(d − τ^G)]。内部では d = c + O(h⁴)、τ^G = O(h⁴)",
        "退化": "該当しない：内部の節点は 250 以上",
        "床": 10,
    }),
    "X4 切られた区間に、既知の γ = −J（h² の項だけ）を右辺として足すと、内部は 3 次以上、際は 2 次のまま": dict(_COMMON, **{
        "線": "(d)、比 10・1e3、位相 3 つ：直した後の |c_測| ÷ 直す前の |c_測| ≤ 0.2（N = 336）、内部の解の誤差の傾き（96 → 336）≥ 2.6、際の傾きは [1.65, 2.35]",
        "見積もり": "J の h² の項が消え、h³ の項が残る。際は、勾配の側の端の欠け（局所の h²）が残る。**h³ の項の式は導いていない：4 次に届くかは置けない**",
        "退化": "X1 で「読めない」とした組は除く",
        "床": 10,
    }),
}


def b2(a):
    return a * a - a + 1.0 / 6.0


def formula(n, ph, r):
    """(J₁, J₂, c) の式の値。Γ₁：左 β = 1・右 β = r。Γ₂：左 β = r・右 β = 1。"""
    g1, g2, a1, a2, x1, x2 = P101.geometry(n, ph)
    h = 1.0 / n
    f = lambda x: W * math.cos(W * x)                                     # noqa: E731
    J1 = 0.5 * h * h * b2(a1) * (1.0 / r - 1.0) * f(x1)
    J2 = 0.5 * h * h * b2(a2) * (1.0 - 1.0 / r) * f(x2)
    SR = (x2 - x1) / r + 1.0 - (x2 - x1)
    return J1, J2, -(J1 + J2) / SR


def c0_of(ph, r):
    g1, g2, a1, a2, x1, x2 = P101.geometry(96, ph)
    Lp, Lm = x2 - x1, 1.0 - (x2 - x1)
    ip = (-math.cos(W * x2) + math.cos(W * x1)) / W
    return -(ip / r - ip) / (Lp / r + Lm)


INNER = "cells"                                                           # 内部の領域の取り方："cells"（切られた区間から 10 節点より遠い：はじめの読み）／"phys"（界面から物理の距離 1/16 より遠い：読み直し）


def run(n, ph, r, mode="adjoint", corrected=False, shift_R=0.0, noise=0.0, seed=0):
    """解いて、(c の測った値, c のばらつき, 解の誤差の際・内部, 合わせた s, 合わせた後の残り) を返す。"""
    L, b, T, info = P101.build(n, ph, r, mode)
    g1, g2, a1, a2, x1, x2, beta, R = info
    h = 1.0 / n
    if shift_R != 0.0:                                                     # 感度：切られた区間の抵抗の割合だけをずらす
        R = R.copy()
        R[g1] = (a1 + shift_R) * h + (1 - a1 - shift_R) * h / r
        Dm0 = np.eye(n) - np.roll(np.eye(n), 1, axis=0)
        Tg = T.T
        b = 1.0 / (Tg @ R)
        L = (Dm0 @ T @ np.diag(b) @ Tg @ (-Dm0.T)) / h
    x, u, f = P101.exact(n, ph, r)
    Dm = np.eye(n) - np.roll(np.eye(n), 1, axis=0)
    Gd = -Dm.T
    rhs = f.copy()
    gam = np.zeros(n)
    if corrected:
        J1, J2, _ = formula(n, ph, r)
        gam[g1], gam[g2] = -J1, -J2
        rhs = rhs + (Dm @ T @ (b * (T.T @ gam))) / h
    if noise:
        rhs = rhs * (1.0 + noise * np.random.default_rng(seed).standard_normal(n))
    sol = np.linalg.lstsq(L, rhs - rhs.mean(), rcond=1e-13)[0]
    e = sol - u
    e = e - e.mean()
    xm = (np.arange(n) + 0.5) / n
    Fh = b * (T.T @ (Gd @ sol - gam))
    d = Fh - (np.sin(W * xm) + c0_of(ph, r))
    idx = np.arange(n)
    df = np.minimum(np.minimum(np.abs(idx - g1), n - np.abs(idx - g1)), np.minimum(np.abs(idx - g2), n - np.abs(idx - g2)))
    far_f = df > 10
    nd = np.minimum(np.minimum(np.abs(idx - g1), np.abs(idx - g1 - 1)), np.minimum(np.abs(idx - g2), np.abs(idx - g2 - 1))) <= 10
    us = np.abs(u - u.mean()).max()
    c = float(d[far_f].mean())
    spread = float(d[far_f].max() - d[far_f].min())
    # 区分的に 1 次の成分を合わせる：相 +（節点 g1+1..g2）、相 −（節点 g2+1..n−1, 0..g1）。X = ∫dx/β を、相 − で途切れないように取る
    SR = (x2 - x1) / r + 1.0 - (x2 - x1)
    X = np.where(x <= x1, x + SR, np.where(x <= x2, x1 + (x - x1) / r, x1 + (x2 - x1) / r + (x - x2)))
    plus = (idx > g1) & (idx <= g2)
    far_n = ~nd
    if INNER == "phys":                                                   # E の読みの仕様の [内部]：両方の界面から δ = 1/16 より離れた節点（物理の距離。#145 の 7451002268）
        dph = np.minimum(np.abs(np.mod(x - x1 + 0.5, 1.0) - 0.5), np.abs(np.mod(x - x2 + 0.5, 1.0) - 0.5))
        far_n = dph > 1.0 / 16.0
    A = np.stack([plus.astype(float), (~plus).astype(float), X], axis=1)[far_n]
    coef = np.linalg.lstsq(A, e[far_n], rcond=None)[0]
    resid = e[far_n] - A @ coef
    return dict(c=c, spread=spread, near=float(np.abs(e[nd]).max() / us), inner=float(np.abs(e[far_n]).max() / us),
                s=float(coef[2]), resid=float(np.abs(resid).max() / us), n_inner=int(far_n.sum()))


def c_by_sum(n, ph, r):
    """T = I の時の c を、解かずに：F_h = F₀ + h Σ f（発散の式の和）、Σ_g R_g F_h,g = 0（周期）。F* との差の、内部の平均を返す。"""
    L, b, T, info = P101.build(n, ph, r, "identity")
    g1, g2, a1, a2, x1, x2, beta, R = info
    x, u, f = P101.exact(n, ph, r)
    h = 1.0 / n
    fz = f - f.mean()
    S = h * np.cumsum(fz)                                                  # (Dm F)_i = F_i − F_{i−1} = h f_i → F_g = F₋₁ + h Σ_{i ≤ g} f_i
    F = S - (R @ S) / R.sum()
    xm = (np.arange(n) + 0.5) / n
    d = F - (np.sin(W * xm) + c0_of(ph, r))
    idx = np.arange(n)
    df = np.minimum(np.minimum(np.abs(idx - g1), n - np.abs(idx - g1)), np.minimum(np.abs(idx - g2), n - np.abs(idx - g2)))
    return float(d[df > 10].mean())


def slope(v1, v2, n1=GRIDS[0], n2=GRIDS[-1]):
    if not (v1 > 0 and v2 > 0):
        return float("nan")
    return math.log(v1 / v2) / math.log(n2 / n1)


def tools():
    ok = {}
    c_solve, c_sum = run(176, PH[1], 10.0, "identity")["c"], c_by_sum(176, PH[1], 10.0)
    ok["T1"] = abs(c_solve - c_sum) <= 1e-6 * abs(c_sum)
    print("(T1) T = I：解いて測った c = %.6e、和で出した c = %.6e（相対の差 %.1e）  %s" % (c_solve, c_sum, abs(c_solve - c_sum) / abs(c_sum), "当たり" if ok["T1"] else "外れ"))
    o = run(336, PH[1], 10.0)
    ok["T2"] = o["spread"] <= 0.05 * abs(o["c"])
    print("(T2) (d)・N = 336・比 10：内部の面の F_h − F* の平均 %.4e、ばらつき %.1e（%.2f %%）  %s" % (o["c"], o["spread"], 100 * o["spread"] / abs(o["c"]), "当たり" if ok["T2"] else "外れ"))
    t5 = all(phases_match(GRIDS, (1,), lambda N, ph=ph: [(5 + ph[0]) / 16.0, (11 + ph[1]) / 16.0], show=False) for ph in PH)
    ok["T5"] = bool(t5)
    print("(T5) 比べの成立（切片の集合）：格子 %s で同じ %s  %s" % ("・".join(map(str, GRIDS)), t5, "当たり" if ok["T5"] else "外れ"))
    c0, c1 = run(176, PH[1], 10.0)["c"], run(176, PH[1], 10.0, shift_R=0.1)["c"]
    g1, g2, a1, a2, x1, x2 = P101.geometry(176, PH[1])
    est = -(math.sin(W * (g1 + 0.5) / 176) + c0_of(PH[1], 10.0)) * (0.1 / 176) * (1.0 - 1.0 / 10.0) / ((x2 - x1) / 10.0 + 1.0 - (x2 - x1))
    ok["S1 感度"] = 0.7 <= (c1 - c0) / est <= 1.3 and abs(c1 - c0) >= 1e-9
    print("(S1 感度) 切られた区間の抵抗の割合を 0.1 ずらす：c = %.3e → %.3e（動き %.3e、式の見積もり %.3e、比 %.2f）  %s" % (c0, c1, c1 - c0, est, (c1 - c0) / est, "当たり" if ok["S1 感度"] else "外れ"))
    ca, cb = run(336, PH[1], 1e3)["c"], run(336, PH[1], 1e3, noise=1e-14, seed=5)["c"]
    fl = abs(ca) / max(abs(ca - cb), 1e-300)
    ok["F1 床"] = fl >= 10
    print("(F1 床) N = 336・比 1e3：c = %.3e、丸めの大きさの乱れによる変化 %.1e（比 %.0f）  %s" % (ca, abs(ca - cb), fl, "当たり" if ok["F1 床"] else "外れ"))
    r0 = [run(N, PH[1], 10.0) for N in (96, 176)]
    print("(M0) (d)・位相 (0.4, 0.8)・比 10：解の誤差 際 %.2e → %.2e｜内部 %.2e → %.2e" % (r0[0]["near"], r0[1]["near"], r0[0]["inner"], r0[1]["inner"]))
    ok["M0"] = True
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


def main():
    res = {}
    hit = {"X1": True, "X2": True, "X3": True, "X4": True}
    for r in RATIOS:
        for ph in PH:
            rows = [run(N, ph, r) for N in GRIDS]
            cor = [run(N, ph, r, corrected=True) for N in GRIDS]
            fm = [formula(N, ph, r) for N in GRIDS]
            q = [o["c"] / f[2] for o, f in zip(rows, fm)]
            degenerate = abs(fm[-1][0] + fm[-1][1]) < 0.01 * (abs(fm[-1][0]) + abs(fm[-1][1]))
            ok1 = degenerate or (0.85 <= q[-1] <= 1.15 and abs(q[-1] - 1) < abs(q[0] - 1))
            hit["X1"] &= ok1
            print("X1 比 %g 位相 %s：c_測 %s｜c_式 %s｜比 %s｜J₁・J₂（式、N = 336）%.3e・%.3e%s  %s"
                  % (r, ph, "・".join("%.4e" % o["c"] for o in rows), "・".join("%.4e" % f[2] for f in fm), "・".join("%.3f" % v for v in q),
                     fm[-1][0], fm[-1][1], "｜読めない（打ち消し）" if degenerate else "", "当たり" if ok1 else "外れ"))
            s3 = slope(rows[0]["resid"], rows[-1]["resid"])
            sr = rows[-1]["s"] / rows[-1]["c"]
            ok3 = s3 >= 3.5 and 0.95 <= sr <= 1.05
            hit["X3"] &= ok3
            print("X3 比 %g 位相 %s：内部の解の誤差 %s（傾き %.2f）｜区分的に 1 次の成分を引いた残り %s（傾き %.2f）｜合わせた s ÷ c_測 %.4f｜際 %s（傾き %.2f）  %s"
                  % (r, ph, "・".join("%.2e" % o["inner"] for o in rows), slope(rows[0]["inner"], rows[-1]["inner"]), "・".join("%.2e" % o["resid"] for o in rows), s3, sr,
                     "・".join("%.2e" % o["near"] for o in rows), slope(rows[0]["near"], rows[-1]["near"]), "当たり" if ok3 else "外れ"))
            cr = abs(cor[-1]["c"]) / abs(rows[-1]["c"])
            s4i, s4n = slope(cor[0]["inner"], cor[-1]["inner"]), slope(cor[0]["near"], cor[-1]["near"])
            ok4 = degenerate or (cr <= 0.2 and s4i >= 2.6 and 1.65 <= s4n <= 2.35)
            hit["X4"] &= ok4
            print("X4 比 %g 位相 %s：直した後 c %s（直す前との比、N = 336：%.3f）｜内部 %s（傾き %.2f）｜際 %s（傾き %.2f）  %s"
                  % (r, ph, "・".join("%.3e" % o["c"] for o in cor), cr, "・".join("%.2e" % o["inner"] for o in cor), s4i, "・".join("%.2e" % o["near"] for o in cor), s4n, "当たり" if ok4 else "外れ"))
    for ph in PH:
        rows = [run(N, ph, 1.0) for N in GRIDS]
        keep = [o for o in rows if o["inner"] > 1e-12]
        sc = slope(abs(rows[0]["c"]), abs(rows[-1]["c"]))
        si = slope(keep[0]["inner"], keep[-1]["inner"], GRIDS[0], GRIDS[len(keep) - 1])
        sn = slope(rows[0]["near"], rows[-1]["near"])
        ok2 = sc >= 3.5 and si >= 3.6 and 1.65 <= sn <= 2.35
        hit["X2"] &= ok2
        print("X2 比 1 位相 %s：c_測 %s（傾き %.2f）｜内部 %s（傾き %.2f）｜際 %s（傾き %.2f）  %s"
              % (ph, "・".join("%.3e" % o["c"] for o in rows), sc, "・".join("%.2e" % o["inner"] for o in rows), si, "・".join("%.2e" % o["near"] for o in rows), sn, "当たり" if ok2 else "外れ"))
    for k in PRED:
        res[k] = bool(hit[k.split()[0]])
    return res


def pair_slopes(v):
    return "・".join("%.2f" % slope(v[i], v[i + 1], GRIDS[i], GRIDS[i + 1]) for i in range(len(v) - 1))


def main_reread():
    """読み直し（F の知らせ、順 106 の報告 #482 7451722076 の後。1 回だけ）：内部の領域を、物理の距離（界面から 1/16 より遠い）に替えるだけ。
    線・見込みの文は main と同じ（main をそのまま呼ぶ）。はじめの読み（節点の数で取った物）の語は、記録に「道具の誤り（領域の取り方）」として並べる。
    足すのは、記録だけの印字：隣り合う格子の対ごとの傾き（粗い格子では、領域の端が界面に近く、際の誤差の尾が残る為）。"""
    global INNER
    INNER = "phys"
    try:
        res = main()
        for r in (1.0,) + RATIOS:
            for ph in PH:
                rows = [run(N, ph, r) for N in GRIDS]
                cor = [run(N, ph, r, corrected=True) for N in GRIDS] if r != 1.0 else None
                print("記録 比 %g 位相 %s：内部の節点の数 %s｜対ごとの傾き：内部 %s｜1 次の成分を引いた残り %s%s"
                      % (r, ph, "・".join(str(o["n_inner"]) for o in rows), pair_slopes([o["inner"] for o in rows]), pair_slopes([o["resid"] for o in rows]),
                         "" if cor is None else "｜直した後の内部 %s" % pair_slopes([o["inner"] for o in cor])))
        print("読み直し（内部 = 物理の距離 1/16 より遠い節点）：" + "  ".join("%s %s" % (k.split()[0], "当たり" if v else "外れ") for k, v in res.items()))
    finally:
        INNER = "cells"
    return {}


if __name__ == "__main__":
    entry7(tools, main, {"reread": main_reread}, PRED, TOOLS, __file__)
