"""#482 自選 順 147（#482 7501241104。行：G2・G7）：形 P（拘束つきの、閉じた形の渡す値）の 1 ステップの連立は、どの密度比・どの刻みでも、一意に解けるか。#518 の 112 節。門つき（`_template.entry12`）。
**方式（同一性）**：89〜94 節と同じ、拘束つきの帯の並進の模型の時間の形 P（と、Pπ の小区間）。格子・質量・発散は試作（MAC・VOF）を呼んで読んだ物：**CCD ではなく、CCD から導いた作用素でもない**。
  **新しい方式・解き方は作っていない**（既に在る連立の、可解性の証明と、模型の段での確かめ）。
連立（90 節。台本 `482_127_closed_form_constrained.py` の `Step.parts("P")`）：渡す値 v と圧力 π について
  `A v + X Dᵀπ = W u₀`、`D v = 0`、`A = I − (1 − W) R`（R：渡す側を選ぶ行列。行の和 1）、`X = (1 − W)/F_in`（対角・正）。
  発散 0 の空間の基底 Z で `v = Zy`：**`K y = Zᵀ X⁻¹ W u₀`、`K = Zᵀ (X⁻¹A) Z`**。
理論（112.1 節）
  補題 147-1（制御体積ごとの不等式：証明）：質量 `m₀ > 0`・`m₁ = m₀ + F_in − F_out > 0`、流束 `F_in ≥ 0`・`F_out ≥ 0` の時、**`1/X > ½(F_in + F_out)`**。
    〔満ちる側（`F_in ≥ F_out`）：`1/X = F_in/(1 − W) > F_in ≥ ½(F_in + F_out)`（`0 < W ≤ 1`）。空く側（`F_out > F_in`）：`κ = (F_out − F_in)/m₀ ∈ (0, 1)`、`r = F_out/(F_out − F_in) ≥ 1` で `W = [1 − (1 − κ)^r]/(κ r)`、
     求める式は `W > 1/(2r − 1)`。`[1 − (1 − κ)^r]/κ` は κ について減る（凹な関数 ÷ κ）ので `W > 1/r ≥ 1/(2r − 1)`（r > 1 で狭義）。`F_in = 0`（r = 1）は、`X = (1/m₀)∫₀¹(1 − θ)/(1 − κθ)dθ < 1/m₀`、`½F_out = ½κm₀ < m₀`。〕
  定理 147-2（形 P の連立は、一意に解ける：証明）：`X⁻¹A = diag(F_in/(1 − W)) − diag(F_in) R`。`vᵀ(X⁻¹A)v = Σ_i v_i²/X_i − Σ_{j→i} F_{j→i} v_i v_j ≥ Σ_i v_i² [1/X_i − ½F_in,i − ½F_out,i] > 0`（補題 147-1）。
    ⇒ **`X⁻¹A` の対称な部分は正定値**、`K = Zᵀ(X⁻¹A)Z` も：正則。**密度比・刻みに依らない**（要るのは、質量が正である事だけ）。
  系（小区間ごとの連立）：形 Pπ・Ploc の、小区間ごとの連立（入る値 c を与えた時）は、同じ形（質量・流束が小区間の物）：一意に解ける。**入る値の結び（`c = R⟨u⟩`：ステップ全体の時間平均）の一意は、ここでは証明していない**（測るだけの行 `outer`）。
道具の行（`--tools`）
  (K1) 補題 147-1 の、台本の係数（`482_127` の `coef`）での確かめ：乱数の `(m₀, F_in, F_out)` 20 万組（質量の比 1e-6〜1e6、空く側は `m₁/m₀` を 1e-9 まで）で、余裕 `1 − ½(F_in + F_out) X` の最小 > 0。
  (K2) 式 `X⁻¹A = diag(F_in/(1 − W)) − diag(F_in) R` の確かめ（模型の 1 つの段。差 ≤ 1e-12 × 最大）と、`K` ＝ 台本の `parts("P")` の中の K（同じ式で作り直した物の、解 V の差 ≤ 1e-10）。
  (S1 感度) 物差しが、負を見る：既知の違反（`X` を `4/(F_in + F_out)` に替える：余裕が −1）で、余裕の最小 < 0。対称な行列 `[[1, 2], [2, 1]]` の最小の固有値が −1。
見込み：下の PRED（定理からの堅い行 T0 だけ。段 1 で固定）。
"""
from __future__ import annotations

import importlib.util
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry12  # noqa: E402


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_here, fn))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P129 = _load("p129", "482_129_cost_and_local.py")
P128 = P129.P128
P127 = P129.P127
P125 = P129.P125
TY = "帯の並進の模型（拘束つき・提供側。形 P の 1 ステップの連立）"
FIX = {"配置": "Y7 の型（帯の幅 N/4・U = (1, 0)・周期・格子にそろう平らな帯）", "格子": "N = 32", "波数": "m = 4", "帯の位置": "a = 0", "運ぶ値": "提供側", "粘性": "0", "読む段": "帯が 1 セル進む間の、全ての段"}
RATIOS, CS = (1e2, 1e3, 1e6), (0.25, 0.5, 0.9)


def margin(m0, m1, Fin, Fout):
    """補題 147-1 の余裕 `1 − ½(F_in + F_out) X`（台本の係数で）。"""
    _W, _W2, X = P127.coef(m0, m1, Fin, Fout)
    return 1.0 - 0.5 * (Fin + Fout) * X


def step_check(ratio, C):
    """模型の全ての段について：(余裕の最小, `X^{1/2}(X⁻¹A)X^{1/2}` の対称な部分の、発散 0 の空間の上の最小の固有値, K の条件数の最大)。"""
    B = P125.get(32, ratio, 4, C)
    mg, ev, cd = np.inf, np.inf, 0.0
    for k in range(B.nc):
        st = P127.Step(B, k)
        mg = min(mg, float(margin(st.m0, st.m1, st.Fin, st.F).min()))
        Xs = np.sqrt(st.X)
        S = (st.Av * Xs[None, :]) / Xs[:, None]                          # X^{-1/2} A X^{1/2}（無次元）
        Zx = np.linalg.qr(st.Z / Xs[:, None])[0]                         # y = X^{-1/2} v の空間の、正規直交の基底
        Ks = Zx.T @ S @ Zx
        ev = min(ev, float(np.linalg.eigvalsh(0.5 * (Ks + Ks.T)).min()))
        K = st.Z.T @ ((st.Av @ st.Z) / st.X[:, None])
        cd = max(cd, float(np.linalg.cond(K)))
    return mg, ev, cd


TOOLS = {
    "K1": {"長さ": "該当しない：係数の式（乱数 20 万組）"},
    "K2": {"長さ": "N = 32、密度比 1e3、C = 1/4、1 つの段"},
    "S1 感度": {"長さ": "該当しない：既知の違反"},
}

PRED = {
    "T0（定理 147-2：証明）形 P の 1 ステップの連立は、模型のどの段でも、制御体積ごとの余裕が正で、行列の対称な部分が正定値": {
        "線": "N = 32・a = 0・密度比 1e2・1e3・1e6 × C = 1/4・1/2・0.9 の 9 組の、全ての段：余裕 `1 − ½(F_in + F_out)X` の最小 > 1e-6、`X^{-1/2} A X^{1/2}` の対称な部分の、発散 0 の空間の上の最小の固有値 > 1e-9",
        "見積もり": "補題 147-1（余裕 > 0）と定理 147-2（最小の固有値 ≥ 余裕の最小）。丸めの分を、線に入れた",
        "感度": "S1 感度",
        "時刻": "全ての段",
        "退化": "無い",
        "床": 1e3,
        "型": [TY],
        "固定": FIX,
        "軸": {"密度比": [1e2, 1e3, 1e6], "刻み": [0.25, 0.5, 0.9]},
        "最小": {TY: "該当しない：数え上げ・見積もりではなく、定理（証明）"},
        "参照": "無い：行列の固有値と、係数の不等式で読む（参照の解を使わない）",
        "切り方": "無い：全ての制御体積・全ての段で読む（切らない）",
    },
}


def tools():
    ok = {}
    rng = np.random.default_rng(1)
    n = 200000
    m0 = 10.0 ** rng.uniform(-6, 6, n)
    fill = rng.random(n) < 0.5
    Fout = m0 * 10.0 ** rng.uniform(-6, 0, n) * np.where(fill, 10.0 ** rng.uniform(0, 6, n), 1.0)   # 満ちる側は、流束が質量より大きい組も
    kap = np.where(fill, 0.0, 1.0 - 10.0 ** rng.uniform(-9, 0, n))                                  # 空く側：m₁/m₀ = 1 − κ を 1e-9 まで
    Fout = np.where(fill, Fout, np.maximum(Fout, kap * m0))
    Fin = np.where(fill, Fout + m0 * 10.0 ** rng.uniform(-6, 6, n), Fout - kap * m0)
    keep = Fin > 1e-12 * Fout
    mg = margin(m0[keep], (m0 + Fin - Fout)[keep], Fin[keep], Fout[keep])
    ok["K1"] = bool(np.all(np.isfinite(mg))) and float(mg.min()) > 0.0
    print("(K1) 補題 147-1：余裕 `1 − ½(F_in + F_out)X` の最小（乱数 %d 組。満ちる側 %d・空く側 %d）%.3e  %s" % (int(keep.sum()), int((fill & keep).sum()), int((~fill & keep).sum()), float(mg.min()), "当たり" if ok["K1"] else "外れ"))
    B = P125.get(32, 1e3, 4, 0.25)
    st = P127.Step(B, 0)
    lhs = st.Av / st.X[:, None]
    rhs = np.diag(st.Fin / (1.0 - st.W)) - np.diag(st.Fin) @ st.R
    e2 = float(np.abs(lhs - rhs).max() / np.abs(lhs).max())
    K = st.Z.T @ ((st.Av @ st.Z) / st.X[:, None])
    V = st.Z @ np.linalg.solve(K, st.Z.T * (st.W / st.X)[None, :])
    e2b = float(np.abs(V - st.parts("P")["V"]).max() / np.abs(V).max())
    ok["K2"] = e2 <= 1e-12 and e2b <= 1e-10
    print("(K2) `X⁻¹A − [diag(F_in/(1 − W)) − diag(F_in)R]`（相対）%.1e、作り直した K の解 − 台本の `parts(\"P\")` の V（相対）%.1e  %s" % (e2, e2b, "当たり" if ok["K2"] else "外れ"))
    bad = 1.0 - 0.5 * (st.Fin + st.F) * (4.0 / (st.Fin + st.F))
    ev = float(np.linalg.eigvalsh(np.array([[1.0, 2.0], [2.0, 1.0]])).min())
    ok["S1 感度"] = float(bad.min()) < 0.0 and abs(ev + 1.0) <= 1e-12
    print("(S1 感度) 既知の違反（X を 4/(F_in + F_out) に）：余裕の最小 %+.2f。`[[1, 2], [2, 1]]` の最小の固有値 %+.2f  %s" % (float(bad.min()), ev, "当たり" if ok["S1 感度"] else "外れ"))
    return ok


def main():
    keys = list(PRED)
    hit = True
    for ratio in RATIOS:
        for C in CS:
            mg, ev, cd = step_check(ratio, C)
            okc = mg > 1e-6 and ev > 1e-9
            hit = hit and okc
            print("    密度比 %.0e・C = %-4g：余裕の最小 %.4f｜対称な部分の最小の固有値（無次元）%.4f｜K の条件数の最大 %.2e  %s" % (ratio, C, mg, ev, cd, "内" if okc else "外"), flush=True)
    print("T0：形 P の連立の、余裕と正定値性（9 組・全ての段）  %s" % ("当たり" if hit else "外れ"))
    return {keys[0]: hit}


def measure_outer():
    """測るだけ（証明していない所）：形 Pπ(q) の、入る値の結び `c = R⟨u⟩` の行列 `I − A_c R` の、最小の特異値と条件数（模型の全ての段。台本 `482_128` の `Sub.p_pi` と同じ式で `A_c` を作る）。"""
    for ratio in RATIOS:
        for q in (4, 16):
            B = P125.get(32, ratio, 4, 0.25)
            smin, cmax = np.inf, 0.0
            for k in range(B.nc):
                sb = P128.Sub(B, k, q)
                Z, nz = sb.Z, 4 * sb.n
                Uu, Uc = np.eye(nz), np.zeros((nz, nz))
                Ac = np.zeros((nz, nz))
                for j in range(q):
                    W, _W2, X = P127.coef(sb.m[j], sb.m[j + 1], sb.Fin, sb.F)
                    Kk = (Z.T / X[None, :]) @ Z
                    Yu = np.linalg.solve(Kk, Z.T * (W / X)[None, :])
                    Yc = np.linalg.solve(Kk, Z.T * ((1.0 - W) / X)[None, :])
                    Vu, Vc = Z @ Yu @ Uu, Z @ (Yu @ Uc + Yc)
                    Ac += Vc / q
                    Pj = sb._proj(sb.m[j + 1])
                    Uu, Uc = (Pj @ (sb.m[j][:, None] * Uu - sb.F[:, None] * Vu), Pj @ (sb.m[j][:, None] * Uc + np.diag(sb.Fin) - sb.F[:, None] * Vc))
                sv = np.linalg.svd(np.eye(nz) - Ac @ sb.R, compute_uv=False)
                smin, cmax = min(smin, float(sv.min())), max(cmax, float(sv.max() / sv.min()))
            print("    密度比 %.0e・q = %-2d・C = 1/4：`I − A_c R` の最小の特異値（全ての段の最小）%.3e、条件数の最大 %.2e" % (ratio, q, smin, cmax), flush=True)


if __name__ == "__main__":
    entry12(tools, main, {"outer": measure_outer}, PRED, TOOLS, __file__)
