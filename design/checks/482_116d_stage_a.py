"""#482 順 116 の続き：段 a（ユーザーの承認 その 71。B の #145 7459396278 の 1・#482 7459403011。行：G2）。#518 の 80.9 節。門つき（`_template.entry10`）。
**運ぶ値の時刻の直し（中点：MID）と、時間の重み（重み＝そのステップの中で内部である時間の割合）を合わせた形の、模型 1 回。**
模型：順 53・54・57 の、T2 の配置の格子の模型（`482_57_switch_time.py` の `L57`：斜めの界面 (1, 2)・運ぶ速度 (1, 0.37)・密度比 1000・粘度は一様・時間の段は P1c）。**D の小さい模型で、試作ではない。**
承認の 3 条件の中だけ：(i) 混ぜるのは、**運ぶ値の面の式の選び**だけ（面の運ぶ値 = 提供側の値 + w ×（内部の式 − 提供側の値）。w は面ごとの数）。(ii) 質量の流束・運動量への変換・再構築には入れない（輸送の保存の形・質量は、基準のまま）。
  (iii) w が 0・1 でないのは、そのステップの中で「内部」と「帯」が入れ替わる面だけ：その数は 1 ステップに界面が進むセルの数に比例し、Δt → 0 で硬い切り替えに戻る。
輸送の形（どれも 1 ステップに 1 回。`("MA", nq, η, p)` がこの台本で足す物。ほかは順 54・57 の物）
  KA1          ：基準（試作の形：運ぶ値は 1 ステップの掃過の形、集合はステップの始め）。源 (α)(β)(γ)。
  MID          ：運ぶ値を時間の中点で（半分の掃引で進めた値から、C = 0 の式）。集合はステップの始め。(α) を直した形：残りは (β)(γ)。
  ("MA", nq)   ：**MID の運ぶ値 + 時間の重み**。`w = (1/nq) Σ_j 内部の印(d + WΔt (j + ½)/nq)`（ステップの中の nq 個の時刻での、内部の印の平均）。半分の掃引と本の掃引で、同じ w。
  ("MA", nq, η, p)：通過の時刻に誤差を入れた形：重みを取る時刻の窓を `η Δt (Δt/Δt₀)^p` だけ遅らせる（p = 0：誤差が Δt に比例。p = 1：Δt² に比例。Δt₀ = k = 0 の刻み）。
  ("F",)・("S", 0)・("A",)：順 57 の物（輸送を固定の小さい刻みの積にした上で、集合を、小さい刻みごと〔理想〕／ステップの始めで固定〔(β) だけ残す〕／時間の重み〔(β) を直す〕）。
読む量：**`E_k(形) = ‖x_形(τ_k) − x_MA(τ_6)‖`（合わせた形を、64 倍細かい刻みで解いた解との差。全ての面の 2 乗平均）**。逐次の差 `d_k = ‖x(τ_k) − x(τ_{k+1})‖`（領域ごと：試作で読める量）。
  〔基準の直し（読む行の前）：はじめは、順 57 と同じ `e_k = ‖x_形 − x_F‖`（同じ刻みの「理想の形」F との差）を読む作りだった。段 1 の M0（N = 32）で、MID と MA の `e_k` が刻みに依らない値
   （3.65e-05・5e-05）に止まった：**F は、時間について厳密ではない**（輸送の刻みを T/(148·64) に固定した形で、その刻みの (α) の誤差を持つ。KA1 の `e_4` = 1.09e-04 = ¾ × (KA1 の τ_4 の誤差) から、
   F の誤差は 3.65e-05：MID の止まった値と同じ）。F と輸送の形が違う物（MID・MA）の誤差は、F との差では読めない。どの形も Δt → 0 で同じ極限（空間だけ離散した式）に行くので、基準を MA の細かい解に替えた〕
  `τ_k = T/(148·2^k)`。輸送の 1 ステップの写像の、質量のノルムでの作用素のノルム（過渡の増幅の読み）。
道具の行（`--tools`）
  (T1) 既知の答え：`("MA", …)` の重みを、ステップの始めの印そのもの（硬い切り替え）にすると、順 54 の MID と同じ解（N = 32、差 ≤ 1e-12）。
  (T2) 既知の答え（成立の (2) の物差し）：`("MA", 64)` の輸送が、一様な場を変えず（≤ 1e-12）、運動量 `Σ m q` を保つ（≤ 1e-12）。N = 32、密度比 1000、12 ステップ。
  (T3) 既知の答え：密度比 1（集合が替わらない：重みは全て 1）では、`("MA", 64)` は MID と同じ（N = 32、差 ≤ 1e-12）。
       〔作りの直し（読む行の前）：はじめは「a_ε・k = 3 では事象がステップの境の直前なので、重みは 0・1 だけ」と置いて外れた（差 8.3e-05）。a_ε の事象は、境の 3.7 % 手前
        （1 ステップに進むセル 0.027 に対して、ずれ 1e-3）：64 個の時刻で取る重みは 0.96 になり、0・1 ではない。順 57 の T3 は、重みを 8 個の時刻（小さい刻みの始め）で取るので 1 になった〕
  (T4) 重みの取り方の細かさ：`("MA", 64)` と `("MA", 256)` の解の差が、`E_2(MA)` の 0.2 倍以下（N = 32、a*、k = 2）。
  (S1 感度) 次数の物差しが 1 次を見る：基準の KA1 の `E_1/E_2`（N = 32、a*）が 3 以下（KA1 が 1 次である事は、試作の記録 #541 に在る）。
  (S2 感度) ノルムの物差しが増えを見る：運ぶ値をわざと外挿（提供側 + ½(提供側 − 上流)）にした輸送の、質量のノルムが 1 + 1e-3 以上（N = 32、密度比 1000）。
  (M0) 最小の組（印字）：N = 32 の、e_k・逐次の差・ノルム。
見込み：下の PRED。**段 1（e9566f8 と、このコミット）は、恒等式の見込み J2 だけ。M0（N = 32）の後、段 2 で、N = 64 の見込みを足して固定してから読む。**

実行の記録
  2026-12-06 段 1（e9566f8）`--tools`（174 秒）：T1 0、T2 6.9e-15、T4 0.085 倍、S1 2.77、S2 1.9690 は当たり。**T3 が外れ**（8.3e-05：作りの誤り。上の T3 の注）。読む行は流していない。
    M0（N = 32。基準が F の時の `e_k`、k = 1〜4）：a*：KA1 1.591e-03・7.311e-04・3.583e-04・1.094e-04、S(0) 8.603e-04・3.101e-04・1.811e-04・0、MID 8.452e-04・2.979e-04・1.720e-04・3.654e-05、
      A 1.513e-05・3.646e-06・1.213e-06・0、**MA 6.920e-05・5.284e-05・5.370e-05・5.117e-05（刻みに依らない）**。a_ε：MID …・3.634e-05・3.649e-05、MA 5.918e-05・4.289e-05・4.233e-05・4.206e-05。
      → F は時間について厳密でない（上の「基準の直し」）。逐次の差（重い相の内部、k = 0→1→2→3）：a*：KA1 1.690e-03・1.427e-03・4.060e-04、MID 1.133e-03・1.285e-03・2.590e-04、MA 1.639e-04・3.167e-05・1.316e-05、F 4.326e-05・1.080e-05・2.712e-06。
      帯：KA1 1.649e-03・7.825e-04・4.069e-04、MID 3.750e-04・2.105e-04・1.019e-04、MA 1.346e-04・6.586e-05・2.574e-05、F 1.165e-04・4.269e-05・1.568e-05。
    M0 輸送の質量のノルムの最大（N = 32、a*、τ_0）：密度比 10・1e3：KA1・MID・MA・提供側とも 1.000000。**密度比 1e5：KA1 1.000000、MID 2.285590、MA 2.285622、提供側 1.000000。**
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
from _template import entry10  # noqa: E402

_spec = importlib.util.spec_from_file_location("p57", os.path.join(_here, "482_57_switch_time.py"))
P57 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P57)
UX, UY, W, T_PER, M0 = P57.UX, P57.UY, P57.W, P57.T_PER, P57.M0
A_STAR, A_EPS = P57.A_STAR, P57.A_EPS
TY = "T2 の配置の格子の模型（密度比 1000・P1c・帯は提供側）"
FIX = {"配置": "T2（界面の向き (1, 2)・運ぶ速度 (1, 0.37)）1 つ", "密度比": "1000（ノルムの行だけ 10・1e5 も）", "粘度": "一様", "時間の段": "P1c", "帯の運ぶ値": "提供側",
       "読む時刻": "t = T/4", "始めの位置": "a*（面からずれた例）と a_ε（面の上）の 2 つ", "重みの取り方": "ステップの中の 64 個の時刻の平均", "理想の形の小さい刻み": "T/(148·64)"}

TOOLS = {
    "T1": {"長さ": "N = 32、t = T/8（k = 1）"},
    "T2": {"長さ": "N = 32、12 ステップ"},
    "T3": {"長さ": "N = 32、t = T/4（k = 3）"},
    "T4": {"長さ": "N = 32、t = T/4（k = 2）"},
    "S1 感度": {"長さ": "N = 32、t = T/4（k = 1・2）"},
    "S2 感度": {"長さ": "N = 32、12 ステップ"},
    "M0": {"長さ": "N = 32、t = T/4（k = 0〜4）（印字だけ）"},
}

PRED = {
    "J2（恒等式。成立の (2)）合わせた形の輸送は、一様な場を変えず、運動量 Σ m q を保つ（質量の流束は基準のまま）": {
        "線": "N = 32・64、密度比 10・1000、a = a*・a_ε、`τ_0`・`τ_2`、乱数の場 12 ステップ：一様な場のずれ ≤ 1e-12、運動量の変化 ≤ 1e-12（相対）",
        "見積もり": "運ぶ値を替えても、輸送は `m′q′ = m q − (出る流束 × 運ぶ値) + (入る流束 × 運ぶ値)` の形のまま（面の運ぶ値は、両側の制御体積で同じ数）。一様な場では、内部の式も提供側の値も同じ値：重みに依らない",
        "感度": "S2 感度",
        "時刻": "1 ステップごと（12 ステップ）",
        "退化": "無い",
        "床": "該当しない：0 との差を読む行",
        "型": [TY],
        "固定": {"配置": "T2 の 1 つ", "場": "値が [0, 1] の乱数", "重みの取り方": "64 個の時刻の平均"},
        "軸": {"格子": [32, 64], "密度比": [10.0, 1000.0]},
        "最小": {TY: "該当しない：見積もりではなく、恒等式"},
    },
}


class LC(P57.L57):
    """`L57` に、`("MA", nq[, η, p])`（MID の運ぶ値 + 時間の重み）と、`("X",)`（運ぶ値をわざと外挿にした形：感度の行だけ）を足す。"""
    tau0 = P57.tau_of(0)
    wmode = "avg"                                                          # "start"：重み = ステップの始めの印（T1 の行だけ）

    def _sweep_ma(self, u, v, d, tau, axis, w, extrap=False):
        C, dz, sig, Pu, Pv = self._fluxes(d, tau, axis)
        _, _, _, Puh, Pvh = self._fluxes(d, 0.5 * tau, axis)
        mu0, mv0 = self.face_rho(self.cell_rho(d))
        out = []
        for q, Pq, m0, wq, Ph in ((u, Pu, mu0, w[0 if sig == 1 else 1], Puh), (v, Pv, mv0, w[2 if sig == 1 else 3], Pvh)):
            def carry0(x):
                xG, xU = np.roll(x, sig), np.roll(x, 2 * sig)
                if extrap:
                    return xG + 0.5 * (xG - xU)
                return xG + wq * (2.0 * (x - xG) + (xG - xU)) / 6.0     # 提供側 + w ×（内部の式〔C = 0〕 − 提供側）
            c0 = carry0(q)
            Poh = np.roll(Ph, -sig)
            qt = (m0 * q - Poh * np.roll(c0, -sig) + Ph * c0) / (m0 - Poh + Ph)   # 半分の掃引（保存の形）
            c_in = carry0(qt)
            Po = np.roll(Pq, -sig)
            out.append((m0 * q - Po * np.roll(c_in, -sig) + Pq * c_in) / (m0 - Po + Pq))
        return out[0], out[1], d + dz

    def transport(self, u, v, d, tau, mode):
        if not (isinstance(mode, tuple) and mode[0] in ("MA", "X")):
            return super().transport(u, v, d, tau, mode)
        if mode[0] == "X":
            w = self.inter(d)
        elif self.wmode == "start":
            w = self.inter(d)
        else:
            nq = int(mode[1])
            eta, p = (mode[2], mode[3]) if len(mode) >= 4 else (0.0, 0)
            lag = eta * tau * (tau / self.tau0) ** p
            w = np.mean([self.inter(d + W * (tau * (j + 0.5) / nq - lag)) for j in range(nq)], axis=0)
        order = (0, 1) if self.count % 2 == 0 else (1, 0)
        self.count += 1
        for axis in order:
            u, v, d = self._sweep_ma(u, v, d, tau, axis, w, extrap=(mode[0] == "X"))
        return u, v, d


_RUNS = {}
MA = ("MA", 64)


def run(N, ratio, a, k, mode, frac=0.25, wmode="avg"):
    key = (N, ratio, a, k, mode, frac, wmode)
    if key not in _RUNS:
        L = LC(N, ratio, a)
        L.wmode = wmode
        x, d = L.run("P1c", k, mode, L.initial(ratio), frac)
        reg = L.regions(d)
        reg["全ての面"] = np.ones(2 * N, bool)
        _RUNS[key] = (x, reg)
    return _RUNS[key]


def rms(v, mk):
    return float(np.sqrt(np.mean(v[mk] ** 2)))


def ediff(N, ratio, a, k, mode, region="全ての面"):
    x, reg = run(N, ratio, a, k, mode)
    y, _ = run(N, ratio, a, k, ("F",))
    return rms(x - y, reg[region])


KREF = 6


def eref(N, a, k, mode, region="全ての面"):
    """`E_k = ‖x_形(τ_k) − x_MA(τ_6)‖`（密度比 1000、t = T/4）。"""
    x, reg = run(N, 1000.0, a, k, mode)
    y, _ = run(N, 1000.0, a, KREF, MA)
    return rms(x - y, reg[region])


def etable(N, a, nm, ks=(1, 2, 3, 4), extra=()):
    out = {}
    print("N = %d・%s：E_k = ‖x(τ_k) − x_MA(τ_6)‖（k = %s。全ての面）" % (N, nm, "・".join(str(k) for k in ks)))
    for lab, mode in (("KA1（基準：(α)(β)(γ)）", "KA1"), ("MID（(α) を直した）", "MID"), ("MA（合わせた形）", MA)) + tuple(extra):
        e = [eref(N, a, k, mode) for k in ks]
        out[lab.split("（")[0]] = e
        print("    %s：%s（比 %s）" % (lab, _f(e), _r(ratios(e))))
    return out


def succ(N, ratio, a, ks, mode, region):
    xs = [run(N, ratio, a, k, mode) for k in ks]
    return [rms(xs[i][0] - xs[i + 1][0], xs[0][1][region]) for i in range(len(ks) - 1)]


def ratios(d):
    return [d[i] / d[i + 1] if d[i + 1] > 0 else float("inf") for i in range(len(d) - 1)]


def _f(d):
    return "・".join("%.3e" % x for x in d)


def _r(d):
    return "・".join("%.2f" % x for x in d)


def tnorm(N, ratio, a, mode, k=0, nsteps=37):
    """輸送の 1 ステップの写像の、質量のノルムでの作用素のノルムの、nsteps ステップの最大（刻み τ_k）。"""
    L = LC(N, ratio, a)
    tau, d, worst = P57.tau_of(k), a * L.h, 0.0
    for s_ in range(nsteps):
        m0 = np.concatenate(L.face_rho(L.cell_rho(d)))
        T = np.zeros((2 * N, 2 * N))
        d1 = d
        for j in range(2 * N):
            e = np.zeros(2 * N)
            e[j] = 1.0
            L.count = s_
            u1, v1, d1 = L.transport(e[:N], e[N:], d, tau, mode)
            T[:, j] = np.concatenate([u1, v1])
        m1 = np.concatenate(L.face_rho(L.cell_rho(d1)))
        worst = max(worst, float(np.linalg.norm(np.sqrt(m1)[:, None] * T / np.sqrt(m0)[None, :], 2)))
        d = d1
    return worst


def conserve(N, ratio, a, k, mode, nsteps=12, seed=3):
    L = LC(N, ratio, a)
    rng = np.random.default_rng(seed)
    d, tau, worst = a * L.h, P57.tau_of(k), 0.0
    one = np.ones(N)
    for s_ in range(nsteps):
        q = rng.uniform(0, 1, (2, N))
        mu0, mv0 = L.face_rho(L.cell_rho(d))
        L.count = s_
        u1, v1, d1 = L.transport(q[0], q[1], d, tau, mode)
        mu1, mv1 = L.face_rho(L.cell_rho(d1))
        worst = max(worst, abs(float((mu1 * u1).sum() - (mu0 * q[0]).sum())) / float((mu0 * q[0]).sum()), abs(float((mv1 * v1).sum() - (mv0 * q[1]).sum())) / float((mv0 * q[1]).sum()))
        L.count = s_
        u2, v2, _ = L.transport(one, one, d, tau, mode)
        worst = max(worst, float(np.abs(u2 - 1).max()), float(np.abs(v2 - 1).max()))
        d = d1
    return worst


def table(N, a, nm, ks=(1, 2, 3, 4)):
    eK = [ediff(N, 1000.0, a, k, "KA1") for k in ks]
    eS = [ediff(N, 1000.0, a, k, ("S", 0.0)) for k in ks]
    eM = [ediff(N, 1000.0, a, k, "MID") for k in ks]
    eA = [ediff(N, 1000.0, a, k, ("A",)) for k in ks]
    eC = [ediff(N, 1000.0, a, k, MA) for k in ks]
    print("N = %d・%s：理想の形との差 e_k（k = %s。全ての面）" % (N, nm, "・".join(str(k) for k in ks)))
    for lab, e in (("KA1（基準：(α)(β)）", eK), ("S(0)（(β) だけ）", eS), ("MID（(α) を直した：(β) が残る）", eM), ("A（(β) を直した。輸送は細かい刻み）", eA), ("MA（合わせた形）", eC)):
        print("    %s：%s（比 %s）" % (lab, _f(e), _r(ratios(e))))
    print("    倍率（k = 2）：MID ÷ KA1 = %.3f、MA ÷ MID = %.3f、MA ÷ KA1 = %.4f、A ÷ S(0) = %.4f、MA ÷ A = %.2f" % (eM[1] / eK[1], eC[1] / eM[1], eC[1] / eK[1], eA[1] / eS[1], eC[1] / eA[1]))
    return {"KA1": eK, "S0": eS, "MID": eM, "A": eA, "MA": eC}


def succ_table(N, a, nm, ks=(0, 1, 2, 3)):
    out = {}
    for reg in ("重い相の内部", "帯"):
        row = []
        for lab, mode in (("KA1", "KA1"), ("MID", "MID"), ("MA", MA), ("F", ("F",))):
            d = succ(N, 1000.0, a, ks, mode, reg)
            out[(reg, lab)] = d
            row.append("%s %s（比 %s）" % (lab, _f(d), _r(ratios(d))))
        print("N = %d・%s・%s：逐次の差 d_k（k = %s）：%s" % (N, nm, reg, "→".join(str(k) for k in ks), "｜".join(row)))
    return out


def tools():
    ok = {}
    xa, _ = run(32, 1000.0, A_STAR, 1, MA, 0.125, wmode="start")
    xb, _ = run(32, 1000.0, A_STAR, 1, "MID", 0.125)
    d1 = float(np.abs(xa - xb).max())
    ok["T1"] = d1 <= 1e-12
    print("(T1) 重みをステップの始めの印にした MA − 順 54 の MID（N = 32）%.1e  %s" % (d1, "当たり" if ok["T1"] else "外れ"))
    d2 = conserve(32, 1000.0, A_STAR, 2, MA)
    ok["T2"] = d2 <= 1e-12
    print("(T2) MA の輸送：一様な場・運動量の食い違いの最大 %.1e  %s" % (d2, "当たり" if ok["T2"] else "外れ"))
    xa, _ = run(32, 1.0, A_STAR, 2, MA)
    xb, _ = run(32, 1.0, A_STAR, 2, "MID")
    d3 = float(np.abs(xa - xb).max())
    ok["T3"] = d3 <= 1e-12
    print("(T3) 密度比 1（N = 32・k = 2）：MA − MID %.1e  %s" % (d3, "当たり" if ok["T3"] else "外れ"))
    x64, reg = run(32, 1000.0, A_STAR, 2, MA)
    x256, _ = run(32, 1000.0, A_STAR, 2, ("MA", 256))
    d4, e2 = rms(x64 - x256, reg["全ての面"]), eref(32, A_STAR, 2, MA)
    ok["T4"] = d4 <= 0.2 * e2
    print("(T4) 重みの取り方 64 個と 256 個の解の差 %.2e（E_2(MA) = %.2e の %.3f 倍）  %s" % (d4, e2, d4 / e2, "当たり" if ok["T4"] else "外れ"))
    eS = [eref(32, A_STAR, k, "KA1") for k in (1, 2)]
    ok["S1 感度"] = eS[1] > 0 and eS[0] / eS[1] <= 3.0
    print("(S1 感度) KA1 の E_1/E_2（N = 32・a*）%.2f  %s" % (eS[0] / eS[1], "当たり" if ok["S1 感度"] else "外れ"))
    nx = tnorm(32, 1000.0, A_STAR, ("X",), nsteps=12)
    ok["S2 感度"] = nx >= 1.0 + 1e-3
    print("(S2 感度) 運ぶ値を外挿にした輸送の、質量のノルムの最大（N = 32、12 ステップ）%.4f  %s" % (nx, "当たり" if ok["S2 感度"] else "外れ"))
    for a, nm in ((A_STAR, "a*"), (A_EPS, "a_ε")):
        etable(32, a, nm)
    for rr in (10.0, 1000.0, 1e5):
        print("(M0) 輸送の質量のノルムの最大（N = 32、a*、τ_0、37 ステップ）・密度比 %.0e：KA1 %.6f、MID %.6f、MA %.6f、提供側 %.6f"
              % (rr, tnorm(32, rr, A_STAR, "KA1"), tnorm(32, rr, A_STAR, "MID"), tnorm(32, rr, A_STAR, MA), tnorm(32, rr, A_STAR, "D1")))
    ok["M0"] = True
    return ok


def main():
    worst = 0.0
    for N in (32, 64):
        for rr in (10.0, 1000.0):
            for a in (A_STAR, A_EPS):
                for k in (0, 2):
                    worst = max(worst, conserve(N, rr, a, k, MA))
    hit = worst <= 1e-12
    print("J2：MA の輸送の、一様な場・運動量の食い違いの最大（16 組）%.1e  %s" % (worst, "当たり" if hit else "外れ"))
    return {list(PRED)[0]: hit}


if __name__ == "__main__":
    entry10(tools, main, {}, PRED, TOOLS, __file__)
