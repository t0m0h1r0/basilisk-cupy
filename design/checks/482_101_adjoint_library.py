"""#482 順 100 の続き（F の知らせ：随伴として作る形に、ライブラリの片側の閉じ方を入れた、1 次元・静止の界面の解く模型）：A の模型の前に、D が、
構造（対称・符号・保存・重みの正値）を小さい行列で確かめ、次数の見込みの「最小の組」を 1 つだけ実際に解く。門つき（`_template`）。
**方式：CCD〔結合〕から導いた `T = I − (h²/24)D₂`（相ごとに、ライブラリの `extrapolate` の閉じ方）を、随伴の対 `L = −(1/h)(ΔT) b (ΔT)ᵀ` に入れた形（59・61 節）。
A の模型の代わりではない（格子 2 つ・位相 1 つ・比 1 つだけ）。ライブラリのコードは、呼ぶだけ。新しい方式の採用ではない。未監修。**

読んだコード：`basilisk_cupy/discretization/ccd.py` 48〜49 行、`ccd_matrices` 84〜123 行（**`extrapolate` の壁の行 116〜118 行を使う**。周期の行は使わない）。

形（62 節。節点 `x_i = ih`、区間 g = 節点 g と g + 1 の間。β = 1（相 −）・r（相 +）。切られた区間 2 つ：位相 a）
  `(Gd u)_g = u_{g+1} − u_g`、`(Dm F)_i = F_i − F_{i−1}`、`Gd = −Dmᵀ`。`R_g = ∫_g dx/β`。
  `T`：相ごとの塊（その相の区間だけ）に `I − (h²/24)D₂^{extrapolate}`、切られた区間は 1。`b = 1/(TᵀR)`。
  流束 `F̃ = b ∘ (Tᵀ Gd u)`、式 `(1/h) Dm T F̃ = f(x_i)`。`L = −(1/h)(Dm T) b (Dm T)ᵀ`。
  製造解：`F = βu′ = sin(6πx) + c₀`（界面をまたいで滑らか。`c₀` は u の周期から）、`f = F′`。

実行（1 回の起動に 1 種類）
  `--tools`
    (T1) 既知の答え：`T = I`（2 点の流束・抵抗の形＝基準）にすると、解の誤差の傾き（n = 96 → 176、位相 (0.4, 0.8)、比 10）が 2 ± 0.35。
    (S1 感度) 対称の物差し：勾配の側を `Tᵀ` でなく `T` にした形（随伴でない）は、`‖L − Lᵀ‖/‖L‖` が 1e-3 以上。
    (M0 最小の組：値を出すだけ) 随伴の対 + ライブラリの閉じ方で、同じ組（n = 96 → 176、位相 (0.4, 0.8)、比 10）の、解の誤差の傾き（全領域・最大ノルム）。
  `--read`：見込みは PRED（構造だけ）。 `--measure grad`：〔順 104 (a) の最小の組〕界面の際の勾配を 3 つの道で（式の流束 ÷ β／解の 2 点の差／解に片側の CCD の 1 階）。 `--measure flux`：〔順 101 (i) の最小の組〕解と流束の誤差を、界面の際・内部・全体の L2 に分けた値（測るだけ。位相 1 つ・比 10・格子 4 つ）。

実行の記録
  `--tools` 1 回目（コミット 47df8cc）：**(T1) 外れ**（基準の傾き 0.99、誤差 8.6e-2）。D の組み方の誤り：差の行列 `Dm` の向きが逆（`roll(−1)`）で、区間の番号と抵抗 `R_g` が 1 つずれていた。
    (M0) の値（0.99）も、同じ誤りの下の物で、使わない。`roll(1)` に直した。
  `--tools` 2 回目（コミット f61863b）：(T1) 基準の傾き 2.00（誤差 3.16e-3 → 9.43e-4）｜ (S1 感度) 4.97e-1 ｜ **(M0 最小の組) 傾き 1.91（誤差 8.16e-3 → 2.57e-3）**：基準の誤差の 2.58 倍・2.73 倍。全て当たり。
  `--read`（コミット f61863b。見込み 1 本、当たり）：Y1 の 9 組の全てで、対称からの外れ 3.5e-16〜4.8e-16、固有値の最大 ÷ 大きさ ≤ 8.5e-17、列の和 ≤ 2.5e-16、`b h/β` 0.754〜1.457。
  `--read`（コミット de8f43e。同じ見込み：当たり）→ `--ack 0` → `--measure flux`（測るだけ。位相 (0.4, 0.8)、比 10、格子 96・176・256・336。誤差は絶対の値）
    基準（T = I）：解・際 2.21e-4・6.60e-5・3.12e-5・1.81e-5（傾き 2.00・2.00・2.00）｜ 解・内部 1.88e-4・5.58e-5・2.63e-5・1.57e-5（2.01・2.00・1.89）
      流束・際 1.70e-3・4.47e-4・2.11e-4・1.23e-4（2.20・2.00・2.00）｜ 流束・内部 1.70e-3・5.09e-4・2.41e-4・1.40e-4（1.99・2.00・2.00）｜ 流束の L2 1.14e-3〜9.31e-5（2.00）
      界面の両隣の流束の差の残り 6.24e-4・1.02e-4・3.31e-5・1.47e-5（2.99・3.00・3.00）
    随伴の対 + ライブラリの閉じ方：解・際 5.71e-4・1.80e-4・8.59e-5・5.00e-5（1.91・1.97・1.99）｜ 解・内部 3.15e-5・1.17e-5・5.95e-6・3.58e-6（1.63・1.81・1.87）
      流束・際 1.44e-3・4.31e-4・2.04e-4・1.18e-4（1.99・2.00・2.00）｜ 流束・内部 1.00e-4・3.07e-5・1.47e-5・8.57e-6（1.96・1.97・1.98）｜ 流束の L2 1.77e-4〜1.07e-5（2.28・2.22・2.18）
      界面の両隣の流束の差の残り 2.60e-5・1.28e-6・1.97e-7・5.05e-8（4.98・4.99・5.00）
  `--read`（コミット 37e0b13。同じ見込み：当たり）→ `--ack 0` → `--measure grad`（測るだけ。位相 (0.4, 0.8)、比 10、格子 96・176・256・336。勾配 u′ の誤差の絶対の値。相の中の区間・節点だけ：界面をまたがない）
    基準（T = I）：(1) 式の流束 ÷ β 際 1.70e-3・4.47e-4・2.11e-4・1.23e-4（傾き 2.20・2.00・2.00）、内部 1.70e-3〜1.40e-4（2.00）｜ (2) 解の 2 点の差：(1) と同じ値 ｜ (3) 解に片側の CCD の 1 階 際 3.32e-3・9.25e-4・4.38e-4・2.54e-4（2.11・2.00・2.01）、内部 3.32e-3〜2.71e-4（2.00）
    随伴の対 + ライブラリの閉じ方：(1) 式の流束 ÷ β 際 1.37e-4・3.39e-5・1.54e-5・8.81e-6（2.30・2.11・2.05）、内部 1.00e-4・3.07e-5・1.47e-5・8.57e-6（1.96・1.97・1.98）
      **(2) 解の 2 点の差 際 9.84e-2・5.54e-2・3.83e-2・2.92e-2（0.95・0.99・1.00）**、内部 1.69e-3・7.62e-4・4.30e-4・2.94e-4（1.32・1.53・1.39）
      **(3) 解に片側の CCD の 1 階 際 2.34e-1・1.33e-1・9.20e-2・7.03e-2（0.93・0.98・0.99）**、内部 1.51e-3・1.20e-3・8.90e-4・6.96e-4（0.38・0.80・0.90）
    **D の導出の下書き（「流束は界面の際で 1 次」）は、この値で誤りと分かった**：数値の流束は、発散の式だけで（定数を除いて）決まるので、勾配の側の端の 1 次の欠けは、流束には出ず、解に `h²` で出る（63 節）。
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

W = 6 * math.pi
PH = ((0.2, 0.6), (0.4, 0.8), (0.8, 0.4))

TOOLS = {
    "T1": {"長さ": "該当しない：静的。格子 96 → 176（1 波長あたり 32 点以上）"},
    "S1 感度": {"長さ": "該当しない：行列の対称性"},
    "M0": {"長さ": "該当しない：静的。格子 96 → 176 の 1 組だけ（最小の組）"},
}

PRED = {
    "Y1 構造：対称・半負定値・保存・重みの正値": {
        "線": "n = 96、位相 3 つ、比 r = 1・10・1e3（9 組）の全てで：`‖L − Lᵀ‖ ÷ ‖L‖` ≤ 1e-10、固有値の最大 ≤ 1e-9 × 固有値の大きさの最大、`|1ᵀL| ÷ 列の絶対値の和` ≤ 1e-10、`min b_f h/β_f` > 0.5",
        "見積もり": "定理 59-1（`T` に依らない）。`b_f h/β_f = 1/w_f`、ライブラリの閉じ方の列の和 `w_f` は 0.687〜1.327（61 節：測った値）→ 0.75〜1.46",
        "感度": "S1 感度",
        "時刻": "該当しない",
        "退化": "相の区間が 16 より短い組は読まない（列の和の値は、長さ 32・64 で測った物）",
        "床": "該当しない：行列の恒等式（丸め 1e-13、線 1e-10）",
    },
}


def geometry(n, ph):
    x1, x2 = (5 + ph[0]) / 16.0, (11 + ph[1]) / 16.0
    g1, g2 = int(math.floor(x1 * n + 1e-9)), int(math.floor(x2 * n + 1e-9))
    return g1, g2, x1 * n - g1, x2 * n - g2, x1, x2


def build(n, ph, r, mode="adjoint"):
    """(L, b, T, 情報)。mode："adjoint"（随伴の対 + ライブラリの閉じ方）、"identity"（T = I）、"nonadjoint"（勾配の側に T そのもの）。"""
    from basilisk_cupy.discretization.ccd import ccd_matrices
    h = 1.0 / n
    g1, g2, a1, a2, x1, x2 = geometry(n, ph)
    beta = np.ones(n)
    beta[g1 + 1:g2] = r
    R = h / beta
    R[g1] = a1 * h + (1 - a1) * h / r
    R[g2] = a2 * h / r + (1 - a2) * h
    T = np.eye(n)
    if mode != "identity":
        for idx in (list(range(g1 + 1, g2)), list(range(g2 + 1, n)) + list(range(0, g1))):
            m = len(idx)
            D2 = ccd_matrices(m, h, "extrapolate", "extrapolate")[1]
            T[np.ix_(idx, idx)] = np.eye(m) - (h * h / 24.0) * D2
    Dm = np.eye(n) - np.roll(np.eye(n), 1, axis=0)         # (Dm F)_i = F_i − F_{i−1}。〔直し〕はじめ roll(−1)：F_i − F_{i+1} になり、区間の番号が 1 つずれていた（道具の行 T1 が止めた）
    Gd = -Dm.T
    Tg = T if mode == "nonadjoint" else T.T
    b = 1.0 / (Tg @ R)
    L = (Dm @ T @ np.diag(b) @ Tg @ Gd) / h
    return L, b, T, (g1, g2, a1, a2, x1, x2, beta, R)


def exact(n, ph, r):
    """節点の厳密な u と f。F = sin(Wx) + c₀、u′ = F/β、u は周期・連続。"""
    g1, g2, a1, a2, x1, x2 = geometry(n, ph)
    Lp, Lm = x2 - x1, 1.0 - (x2 - x1)
    ip = (-math.cos(W * x2) + math.cos(W * x1)) / W          # ∫ sin over 相 +
    im = -ip                                                   # 周期の全体で ∫ sin = 0
    c0 = -(ip / r + im) / (Lp / r + Lm)
    x = np.arange(n) / n

    def prim(xx):                                              # ∫₀^x F
        return (1.0 - np.cos(W * xx)) / W + c0 * xx
    u = np.empty(n)
    for i, xx in enumerate(x):
        if xx <= x1:
            u[i] = prim(xx)
        elif xx <= x2:
            u[i] = prim(x1) + (prim(xx) - prim(x1)) / r
        else:
            u[i] = prim(x1) + (prim(x2) - prim(x1)) / r + (prim(xx) - prim(x2))
    return x, u, W * np.cos(W * x)


def err(n, ph, r, mode):
    L, b, T, info = build(n, ph, r, mode)
    x, u, f = exact(n, ph, r)
    sol = np.linalg.lstsq(L, f - f.mean(), rcond=1e-13)[0]
    e = sol - u
    e = e - e.mean()
    return float(np.abs(e).max() / np.abs(u - u.mean()).max())


def slope(mode, ph=PH[1], r=10.0, n1=96, n2=176):
    e1, e2 = err(n1, ph, r, mode), err(n2, ph, r, mode)
    return math.log(e1 / e2) / math.log(n2 / n1), e1, e2


def tools():
    ok = {}
    s, e1, e2 = slope("identity")
    ok["T1"] = abs(s - 2.0) <= 0.35
    print("(T1) T = I（基準）の傾き %.2f（誤差 %.2e → %.2e）  %s" % (s, e1, e2, "当たり" if ok["T1"] else "外れ"))
    L = build(96, PH[1], 10.0, "nonadjoint")[0]
    a = float(np.abs(L - L.T).max() / np.abs(L).max())
    ok["S1 感度"] = a >= 1e-3
    print("(S1 感度) 随伴でない形の対称からの外れ %.2e  %s" % (a, "当たり" if ok["S1 感度"] else "外れ"))
    s, e1, e2 = slope("adjoint")
    ok["M0"] = True
    print("(M0 最小の組) 随伴の対 + ライブラリの閉じ方：傾き %.2f（誤差 %.2e → %.2e。n = 96 → 176、位相 (0.4, 0.8)、比 10）  値だけ" % (s, e1, e2))
    print("道具の行：" + "  ".join("(%s) %s" % (k, "当たり" if v else "外れ") for k, v in ok.items()))
    return ok


def main():
    res = {}
    okY = True
    for ph in PH:
        for r in (1.0, 10.0, 1e3):
            L, b, T, info = build(96, ph, r)
            g1, g2 = info[0], info[1]
            beta, h = info[6], 1.0 / 96
            sym = float(np.abs(L - L.T).max() / np.abs(L).max())
            ev = np.linalg.eigvalsh(0.5 * (L + L.T))
            cons = float(np.abs(L.sum(axis=0)).max() / np.abs(L).sum(axis=0).max())
            pure = np.ones(96, dtype=bool)
            pure[[g1, g2]] = False
            bn = (b * h / beta)[pure]
            hit = sym <= 1e-10 and ev.max() <= 1e-9 * abs(ev.min()) and cons <= 1e-10 and bn.min() > 0.5
            okY = okY and hit
            print("Y1 a = %.1f、r = %g：対称からの外れ %.1e、固有値の最大 ÷ 大きさ %.1e、列の和 %.1e、b h/β の範囲 %.3f〜%.3f（切られた区間を除く）  %s"
                  % (ph[0], r, sym, ev.max() / abs(ev.min()), cons, bn.min(), bn.max(), "当たり" if hit else "外れ"))
    res["Y1 構造：対称・半負定値・保存・重みの正値"] = okY
    return res


def main_flux():
    """測るだけ（順 101 (i) の最小の組）：解・流束の誤差を、界面の際（切られた区間から 10 区間以内）・内部（それ以外）・全体の L2 に分けて。位相 (0.4, 0.8)、比 10。"""
    grids = (96, 176, 256, 336)
    ph, r = PH[1], 10.0
    rows = {}
    for mode in ("identity", "adjoint"):
        out = []
        for n in grids:
            L, b, T, info = build(n, ph, r, mode)
            g1, g2, a1, a2, x1, x2, beta, R = info
            x, u, f = exact(n, ph, r)
            sol = np.linalg.lstsq(L, f - f.mean(), rcond=1e-13)[0]
            e = sol - u
            e = e - e.mean()
            Dm = np.eye(n) - np.roll(np.eye(n), 1, axis=0)
            Gd = -Dm.T
            xm = (np.arange(n) + 0.5) / n
            c0 = None
            # 厳密な流束（区間の中点の F）。c₀ は exact と同じ式
            Lp, Lm = x2 - x1, 1.0 - (x2 - x1)
            ip = (-math.cos(W * x2) + math.cos(W * x1)) / W
            c0 = -(ip / r - ip) / (Lp / r + Lm)
            Fex = np.sin(W * xm) + c0
            Fh = b * (T.T @ (Gd @ sol))
            ef = Fh - Fex
            idx = np.arange(n)
            dist = np.minimum(np.minimum(np.abs(idx - g1), n - np.abs(idx - g1)), np.minimum(np.abs(idx - g2), n - np.abs(idx - g2)))
            near = dist <= 10
            nd = np.minimum(np.minimum(np.abs(idx - g1), np.abs(idx - g1 - 1)), np.minimum(np.abs(idx - g2), np.abs(idx - g2 - 1))) <= 10
            # 界面での流束の跳びの残り：切られた区間の両隣の流束の差から、厳密な差を引いた物
            jr = max(abs((Fh[g1 + 1] - Fh[g1 - 1]) - (Fex[g1 + 1] - Fex[g1 - 1])), abs((Fh[g2 + 1] - Fh[g2 - 1]) - (Fex[g2 + 1] - Fex[g2 - 1])))
            out.append((float(np.abs(e[nd]).max()), float(np.abs(e[~nd]).max()), float(np.abs(ef[near]).max()), float(np.abs(ef[~near]).max()),
                        float(np.sqrt(np.mean(ef ** 2))), float(jr)))
        rows[mode] = out
        names = ("解・際", "解・内部", "流束・際", "流束・内部", "流束・全体の L2", "界面の両隣の流束の差の残り")
        for k, nm in enumerate(names):
            v = [o[k] for o in out]
            sl = [math.log(v[i] / v[i + 1]) / math.log(grids[i + 1] / grids[i]) for i in range(3)]
            print("%s %s：%s ｜ 傾き %s" % ("基準（T = I）" if mode == "identity" else "随伴の対 + ライブラリの閉じ方", nm, "・".join("%.2e" % z for z in v), "・".join("%.2f" % z for z in sl)))


def main_grad():
    """測るだけ（順 104 (a) の最小の組）：界面の際の勾配を、3 つの道で。位相 (0.4, 0.8)、比 10、格子 4 つ。**勾配は相ごと（片側の値だけ）**。
    (1) 式の流束 ÷ β（各相の中の区間）。(2) 数値解の 2 点の差 ÷ h（各相の中の区間。界面をまたがない）。(3) 数値解に、相ごとにライブラリの片側の CCD の 1 階を当てた物（節点）。
    厳密な値：区間の中点・節点の u′ = F/β。際＝切られた区間から 10 以内。"""
    from basilisk_cupy.discretization.ccd import ccd_matrices
    grids = (96, 176, 256, 336)
    ph, r = PH[1], 10.0
    for mode, nm in (("identity", "基準（T = I）"), ("adjoint", "随伴の対 + ライブラリの閉じ方")):
        out = []
        for n in grids:
            h = 1.0 / n
            L, b, T, info = build(n, ph, r, mode)
            g1, g2, a1, a2, x1, x2, beta, R = info
            x, u, f = exact(n, ph, r)
            sol = np.linalg.lstsq(L, f - f.mean(), rcond=1e-13)[0]
            Dm = np.eye(n) - np.roll(np.eye(n), 1, axis=0)
            Gd = -Dm.T
            Lp, Lm = x2 - x1, 1.0 - (x2 - x1)
            ip = (-math.cos(W * x2) + math.cos(W * x1)) / W
            c0 = -(ip / r - ip) / (Lp / r + Lm)
            xm = (np.arange(n) + 0.5) / n
            pure = np.ones(n, dtype=bool)
            pure[[g1, g2]] = False
            gex_face = (np.sin(W * xm) + c0) / beta                       # 相の中の区間の中点の u′
            idx = np.arange(n)
            dist = np.minimum(np.minimum(np.abs(idx - g1), n - np.abs(idx - g1)), np.minimum(np.abs(idx - g2), n - np.abs(idx - g2)))
            near = (dist <= 10) & pure
            far = (dist > 10) & pure
            g_flux = b * (T.T @ (Gd @ sol)) / beta
            g_diff = (Gd @ sol) / h
            e1, e2 = np.abs(g_flux - gex_face), np.abs(g_diff - gex_face)
            # (3) 相ごとの片側の CCD の 1 階（節点）。相 +：節点 g1+1..g2、相 −：節点 g2+1..n−1, 0..g1
            e3n, e3f = 0.0, 0.0
            for nodes, bk in ((list(range(g1 + 1, g2 + 1)), r), (list(range(g2 + 1, n)) + list(range(0, g1 + 1)), 1.0)):
                D1 = ccd_matrices(len(nodes), h, "extrapolate", "extrapolate")[0]
                gnum = D1 @ sol[nodes]
                xn = np.array(nodes) / n
                gexn = (np.sin(W * xn) + c0) / bk
                en = np.abs(gnum - gexn)
                k = np.arange(len(nodes))
                dn = np.minimum(k, len(nodes) - 1 - k)
                e3n, e3f = max(e3n, float(en[dn <= 10].max())), max(e3f, float(en[dn > 10].max()))
            out.append((float(e1[near].max()), float(e1[far].max()), float(e2[near].max()), float(e2[far].max()), e3n, e3f))
        names = ("(1) 式の流束 ÷ β・際", "(1) 同・内部", "(2) 解の 2 点の差・際", "(2) 同・内部", "(3) 解に片側の CCD の 1 階・際", "(3) 同・内部")
        for k, lab in enumerate(names):
            v = [o[k] for o in out]
            sl = [math.log(v[i] / v[i + 1]) / math.log(grids[i + 1] / grids[i]) for i in range(3)]
            print("%s %s：%s ｜ 傾き %s" % (nm, lab, "・".join("%.2e" % z for z in v), "・".join("%.2f" % z for z in sl)))


if __name__ == "__main__":
    entry6(tools, main, {"flux": main_flux, "grad": main_grad}, PRED, TOOLS, __file__)
