"""#482 順 137（B 7482453542、#145 の B 7482453111 の 1。行：G6）：条件 10 の、既に在る本（段 1b）と**別の**最小の確かめの設計。#518 の 102 節。門つき（`_template.entry11`）。
**方式（同一性）**：案 A′ の段 1b の形（A の `prototypes/cutcell2d`：`model`・`stage1`・`stage1b`・`tline` を**呼ぶだけ**）。切られたセルの帯は、相ごとの部分セルの 2 次の形で、**CCD ではなく、CCD から導いた作用素でもない**。
  純相の内部は **CCD から導いた作用素**（線ごとの `T = I − (h²/24)D₂`）。問題はスカラーの拡散（圧力の射影ではない）・静的。**新しい方式・直しは作っていない**：替えるのは、**配置（帯の幅）と製造解だけ**。
既に在る本が見分けられなかった機構（102.1 節）：製造解 `u = V(ψ) cos(2πw)` は、界面に沿う向き w の平均が 0。
  (a) 右辺の総和は、並進 (0, 1/2) で恒等的に 0（98 節）。(b) **帯の 2 次の誤差の、界面に沿う平均の成分**（内部へ、距離で減らずに入る成分：S1 の主な部分）も、同じ理由で 0。
  (c) 「遠」（界面からの距離 > 1/4）は、帯の幅が等しい配置では空。(d) S1（帯の誤差の広がり：`T` に依らない）と S3（塊の縁の層：(M) だけ）は、[内部] が界面から 5〜7 セルで始まる格子では重なる。
新しい問題（1 つ）：配置 (1, 2)・位相 a = 1/4（段 1 と同じ数え方）・比 10。**「+」の相の帯を細く**：界面は `ψ = k + (6 + a)/16` と `k + (10 + a)/16`（段 1 は 4・12）（「−」の相の幅 0.335、距離の最大 0.168）。
  **製造解 `u = V(ψ)[c_m + cos(2πw + θ)]`、`c_m = 1`、`θ = 0.7`**（V は段 1 と同じ：`βV′ = sin 2πψ + c₀`。跳びの条件は同じ形で満たす）。右辺は段 1b と同じ作り（切られていないセル：点の値 × 面積。切られた部分セル：積分）。
  腕：(M)・(C1)・(C0)（段 1b と同じ 3 つ。(C1) と (C0) の差 ＝ 点の値と積分の混在の、`T` の無い時の効き：対照）。
読む量：[切られたセル]・[近傍]（切られていない・距離 ≤ 1/16）・[内部]（距離 > 1/16）・**[遠]（距離 > 1/8：「−」の相に在る）** の誤差（L∞ ÷ 解の最大。定数は [内部] の平均で引く：A と同じ）、
  界面からのセルの数ごとの誤差（層の形）、右辺の総和、**厳密解を入れた時の、セルごとの残り `ρ = K φ* + f`（`φ*`：厳密解の、部分セルの重心での点の値）の分布**（領域ごとの最大と場所。和は右辺の総和に等しい）。
道具の行（`--tools`）
  (K1) 既に在る記録の再現：`c_m = 0`・`θ = 0`・段 1 の配置（帯の幅が等しい）・比 10・位相 1/4・N = 48 で、98.1 節の値（(M) の [際セル] 1.028e-02・[内部] 1.552e-02、(C0) の [際セル] 1.045e-02・[内部] 2.859e-03）と ±0.5 %。
  (K2) 新しい製造解：界面の両側で u と `β∂_n u` が連続（差 ≤ 1e-12）、右辺の式 ＝ 流束の発散の数値の微分（≤ 1e-5 × 最大）。
  (K3) 領域が在る：[遠]（距離 > 1/8）の部分セルの数が、N = 48・80・112 で 0 でない。距離の最大 0.1677 ± 0.005。
  (K4) 残りの作り：行列を作らない `K_T φ`（塊ごとの T）＝ A の `K_T_dense` × φ（N = 48。差 ≤ 1e-9 × 最大）。`K_T` の列の和 ≤ 1e-9（残りの和 ＝ 右辺の和、の前提）。
  (S1 感度) 次数の物差しが 2 次を見る：段 1 の配置・`c_m = 0` の (C0) の [内部] の傾き（N = 48 → 80）が [1.6, 2.4]（98.1 節：1.95）。
  (M0) 最小の組（印字。N = 48・80。新しい問題）：3 つの腕の領域ごとの誤差、層の形、右辺の総和、残りの分布。
見込み：下の PRED。**段 1（0139ff7・5526b5e）は、恒等式 Z0 だけ。**
  段 2（このコミット。M0〔N = 48・80〕の後に固定。読むのは N = 112・144）：P1（(M) の [近傍] は (C0) の 2 倍以上）・P2（(M) の [遠] は (C0) の半分以下）・
  P3（右辺の総和は `h³`）・P4（(M) の、厳密解を入れた時の残りは、界面から 1〜4 セルの切られていないセルで、格子を細かくしても相対 0.3 以上）。
  **(M) の [遠] の傾き（112 → 144）には、見込みを置かない**（帯に引かれた 2 次の成分が残るか・4 次に入るかは、尺度の議論では決まらない：読む行の印字に並べる。#422 の D の記録 7481993233 の後の決め）。
"""
from __future__ import annotations

import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
import scipy.sparse.linalg as spl  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry11  # noqa: E402
from prototypes.cutcell2d import model as Mo  # noqa: E402
from prototypes.cutcell2d import stage1 as S1  # noqa: E402
from prototypes.cutcell2d import stage1b as SB  # noqa: E402
from prototypes.cutcell2d import tline as TL  # noqa: E402

CFG, A_PH, RATIO, CM, TH = (1, 2), 0.25, 10.0, 1.0, 0.7
NEAR, FAR = 1.0 / 16, 1.0 / 8
TY = "案 A′ の段 1b の形・スカラーの拡散・静的・斜めの直線の界面（(1, 2)）・細い帯の配置・界面に沿う平均を持つ製造解"
FIX = {"配置": "(1, 2)・位相 a = 1/4・界面 ψ = k + 6.25/16・k + 10.25/16（「+」の相の幅 0.112、「−」の相の幅 0.335）", "比": "10", "製造解": "u = V(ψ)[1 + cos(2πw + 0.7)]（V は段 1 と同じ）",
       "右辺": "段 1b と同じ作り", "γ": "1/(2β)（段 1 のまま）", "定数": "[内部]（距離 > 1/16）の平均で引く"}


class ExactMean(Mo.Exact):
    """`u = V(ψ) G(w)`、`G = c_m + cos(2πw + θ)`（c_m = 0・θ = 0 で、A の `Exact`）。"""

    def __init__(self, g, cm=CM, th=TH):
        super().__init__(g)
        self.cm, self.th = cm, th

    def G(self, w):
        return self.cm + np.cos(2 * np.pi * w + self.th)

    def u(self, x, y):
        g = self.g
        return self.V(g.psi(x, y)) * self.G(-g.q * x + g.p * y)

    def flux(self, x, y, beta):
        g = self.g
        s, w = g.psi(x, y), -g.q * x + g.p * y
        W = np.sin(2 * np.pi * s) + self.c0
        Gw, dG = self.G(w), -2 * np.pi * np.sin(2 * np.pi * w + self.th)
        Vs = self.V(s)
        return W * Gw * g.p + beta * Vs * dG * (-g.q), W * Gw * g.q + beta * Vs * dG * g.p


def source(g, ex, x, y, beta):
    s, w = g.psi(x, y), -g.q * x + g.p * y
    return (g.p ** 2 + g.q ** 2) * (2 * np.pi * np.cos(2 * np.pi * s) * ex.G(w) - 4 * np.pi ** 2 * beta * ex.V(s) * np.cos(2 * np.pi * w + ex.th))


def beta_of(g, s):
    """`Geo.beta` の、配列の版（界面の上の点は使わない）。"""
    z = np.asarray(s) - np.floor(s)
    return np.where((z > g.xi0) & (z < g.xi1), g.r, 1.0)


def geo_new(a=A_PH, r=RATIO):
    return Mo.Geo(CFG[0], CFG[1], (6 + a) / 16.0, (10 + a) / 16.0, r)


_CASE = {}


class Case:
    def __init__(self, n, new=True, r=RATIO):
        self.n = n
        self.g = geo_new(A_PH, r) if new else S1.geo(CFG, A_PH, r)
        self.m = Mo.Mesh(n, self.g)
        self.ex = ExactMean(self.g) if new else ExactMean(self.g, 0.0, 0.0)
        self.F, self.f0 = Mo.exact_fluxes(self.m, self.ex)
        f = self.f0.copy()
        for P, c in enumerate(self.m.cells):
            if not c["cut"]:
                f[P] = float(source(self.g, self.ex, c["xc"][0], c["xc"][1], c["beta"])) * c["area"]
        self.f = f
        xc = self.m.centroids()
        self.xc = xc
        self.u = self.ex.u(xc[:, 0], xc[:, 1])
        self.dist = self.g.dist(xc[:, 0], xc[:, 1])
        self.cut = np.array([c["cut"] for c in self.m.cells])
        self.sol = {}

    def solve(self, form):
        if form not in self.sol:
            self.sol[form] = Mo.solve(self.m, self.f0, self.ex) if form == "C0" else SB._solve(self.m, self.f, self.ex, form)[0]
        return self.sol[form]

    def err(self, form):
        e = self.solve(form)[0] - self.u
        return (e - e[self.dist > NEAR].mean()) / np.abs(self.u).max()

    def masks(self):
        d, cut = self.dist, self.cut
        return {"切られたセル": cut, "近傍": (~cut) & (d <= NEAR), "内部": d > NEAR, "遠": d > FAR}

    def regs(self, form):
        e = np.abs(self.err(form))
        return {k: (float(e[mk].max()) if mk.any() else None) for k, mk in self.masks().items()}

    def profile(self, form, kmax=14):
        e = np.abs(self.err(form))
        k = np.floor(self.dist * self.n + 1e-9).astype(int)
        return [float(e[(~self.cut) & (k == j)].max()) if ((~self.cut) & (k == j)).any() else float("nan") for j in range(kmax + 1)]

    def kt_apply(self, phi):
        """行列を作らない `K_T φ`（A の `K_T_dense` と同じ式：塊の外は `D M⁻¹ Dᵀ`、塊は `D T diag(b) Tᵀ Dᵀ`）。"""
        m = self.m
        D, M = m.operators()
        D, M = sp.csr_matrix(D), sp.csr_matrix(M)
        blks, _ = TL.blocks(m)
        inb = np.zeros(m.nF, bool)
        for (_, _, dofs, _) in blks:
            inb[dofs] = True
        rest = np.flatnonzero(~inb)
        g = D.T @ phi
        F = np.zeros(m.nF)
        F[rest] = spl.spsolve(M[rest][:, rest].tocsc(), g[rest])
        diag = M.diagonal()
        for (_, _, dofs, per) in blks:
            T = TL.checked_system(len(dofs), m.h, per)[2]
            bb = 1.0 / (T.T @ diag[dofs])
            F[dofs] = T @ (bb * (T.T @ g[dofs]))
        return D @ F

    def resid(self, form="M"):
        """厳密解を入れた時の、セルごとの残り `ρ = K φ* + f`（÷ 面積 ÷ 右辺の点の値の最大）。(M)：`K_T` と段 1b の右辺。(C1)：`K`（T = I）と段 1b の右辺。(C0)：`K` と積分の右辺。"""
        m = self.m
        if form == "M":
            kp = self.kt_apply(self.u)
        else:
            D, M = m.operators()
            D, M = sp.csr_matrix(D), sp.csr_matrix(M)
            kp = D @ spl.spsolve(M.tocsc(), D.T @ self.u)
        rhs = self.f0 if form == "C0" else self.f
        area = np.array([c["area"] for c in m.cells])
        smax = float(np.abs(self.f / area).max())
        return (kp + rhs) / area / smax, float((kp + rhs).sum()), float(rhs.sum()), float(np.abs(rhs).sum())

    def edge_mask(self):
        """塊の縁のセル：切られていないセルで、切られたセルと面（自由度）を共有する物。"""
        m = self.m
        cutdof = set()
        for c in m.cells:
            if c["cut"]:
                for d in c["edges"]:
                    cutdof.add(d[0])
        return np.array([(not c["cut"]) and any(d[0] in cutdof for d in c["edges"]) for c in m.cells])


def case(n, new=True, r=RATIO):
    key = (n, new, r)
    if key not in _CASE:
        _CASE[key] = Case(n, new, r)
    return _CASE[key]


def slope(e1, e2, n1, n2):
    return math.log(e1 / e2) / math.log(n2 / n1)


REG = ("切られたセル", "近傍", "内部", "遠")
FORMS = ("M", "C1", "C0")

TOOLS = {
    "K1": {"長さ": "該当しない：静的（N = 48）"},
    "K2": {"長さ": "該当しない：製造解の式（点 200 個）"},
    "K3": {"長さ": "該当しない：幾何（N = 48・80・112）"},
    "K4": {"長さ": "該当しない：作用素の式（N = 48）"},
    "S1 感度": {"長さ": "該当しない：静的（N = 48・80）"},
    "M0": {"長さ": "該当しない：静的（N = 48・80。印字だけ）"},
}

PRED = {
    "Z0（恒等式）厳密解を入れた時のセルごとの残りの和は、右辺の総和に等しい（`K_T` の列の和が 0）": {
        "線": "新しい問題・(M)・N = 48・80：`|Σρ − Σ右辺| ÷ Σ|右辺|` ≤ 1e-9",
        "見積もり": "`K_T` は対称で、定数の場が零空間（A の道具の行 T3：列の和 1e-12）：`1ᵀ K_T φ* = 0`",
        "感度": "S1 感度",
        "時刻": "該当しない：静的",
        "退化": "無い",
        "床": 1e3,
        "型": [TY],
        "固定": FIX,
        "軸": {"格子": [48, 80]},
        "最小": {TY: "該当しない：恒等式（列の和は、道具の行 K4 で N = 48 を見る）"},
        "参照": "無い：恒等式の残差（参照の解を使わない）",
    },
    "P1（段 2）`T` を結ぶと、界面の近くの誤差が増える：(M) の [近傍] は、(C0) の [近傍] の 2 倍以上": {
        "線": '新しい問題・N = 112・144：(M) の [近傍] の誤差 ÷ (C0) の [近傍] の誤差 ≥ 2（どちらの格子でも）',
        "見積もり": 'M0：N = 48・80 で 6.29・5.07（98 節の配置では 2.1〜2.9）',
        "感度": "S1 感度",
        "時刻": "該当しない：静的",
        "退化": "解きの残差が読む誤差の 1/10 を超える格子は読まない",
        "床": 1e3,
        "型": [TY],
        "固定": FIX,
        "軸": {"格子": [112, 144]},
        "最小": {TY: {"組": 'M0：N = 48・80 の (M) ÷ (C0) の [近傍]（6.29・5.07）。値＝小さい方、式＝線の値', "値": 5.07, "式": 2.0, "軸の値": {"格子": [48, 80]}}},
        "参照": "無い：製造解（厳密解）との差で読む（数値の参照の解を使わない）",
    },
    "P2（段 2）層の外では、(M) は (C0) より小さい：(M) の [遠] は、(C0) の [遠] の半分以下": {
        "線": '新しい問題・N = 112・144：(M) の [遠] の誤差 ÷ (C0) の [遠] の誤差 ≤ 0.5（どちらの格子でも）',
        "見積もり": 'M0：N = 48・80 で 0.84・0.19（層が [遠] の外へ出て行く。層の外の背景は N = 80 で 5e-5 ほど：(C0) の 3.5e-4 の 1/7）',
        "感度": "S1 感度",
        "時刻": "該当しない：静的",
        "退化": "解きの残差が読む誤差の 1/10 を超える格子は読まない",
        "床": 1e3,
        "型": [TY],
        "固定": FIX,
        "軸": {"格子": [112, 144]},
        "最小": {TY: {"組": 'M0：N = 48・80 の (M) ÷ (C0) の [遠]（0.84・0.19）。値＝細かい方、式＝線の値', "値": 0.19, "式": 0.5, "軸の値": {"格子": [48, 80]}}},
        "参照": "無い：製造解（厳密解）との差で読む（数値の参照の解を使わない）",
    },
    "P3（段 2）右辺の総和は、0 ではなく、`h³` で減る（界面に沿う平均が在ると、対称では消えない。主な項 `h²` は、帯の両側で打ち消す）": {
        "線": '新しい問題・(M) の右辺：`Σ右辺 ÷ Σ|右辺|` の傾き（80 → 112・112 → 144）が、どちらも [2.5, 3.5]。値は 1e-9 より大きい',
        "見積もり": 'M0：N = 48・80 で +8.892e-05・+1.920e-05（傾き 3.00）。式：`Σ右辺 = −(h²/24)∮_{帯の縁}∂_n f + O(h⁴)` で、`∂_n f` が界面で連続なら、帯の両側の和は帯の厚さ（h）の分だけ残る',
        "感度": "S1 感度",
        "時刻": "該当しない：静的",
        "退化": "解きの残差が読む誤差の 1/10 を超える格子は読まない",
        "床": 1e3,
        "型": [TY],
        "固定": FIX,
        "軸": {"格子": [112, 144]},
        "最小": {TY: {"組": 'M0：N = 48 → 80 の `Σ右辺 ÷ Σ|右辺|` の傾き（3.00）。値＝その傾き、式＝3', "値": 3.0, "式": 3.0, "軸の値": {"格子": [48, 80]}}},
        "参照": "無い：製造解（厳密解）との差で読む（数値の参照の解を使わない）",
    },
    "P4（段 2）局所の食い違い：(M) に厳密解を入れた時の残りは、界面から 1〜4 セルの切られていないセルで、格子を細かくしても小さくならない（(C1) では小さい）": {
        "線": '新しい問題・N = 112・144：(M) の切られていないセルの残り `|ρ|`（÷ 面積 ÷ 右辺の最大）の最大 ≥ 0.3 で、その場所は界面から 1〜4 セル。(C1) の切られていないセルの最大は ≤ 0.1',
        "見積もり": 'M0：(M) 1.617・1.307（場所：2.12・2.80 セル）、(C1) 3.556e-02・3.093e-02（N = 48・80）',
        "感度": "S1 感度",
        "時刻": "該当しない：静的",
        "退化": "解きの残差が読む誤差の 1/10 を超える格子は読まない",
        "床": 1e3,
        "型": [TY],
        "固定": FIX,
        "軸": {"格子": [112, 144]},
        "最小": {TY: {"組": 'M0：N = 48・80 の (M) の切られていないセルの残りの最大（1.617・1.307）。値＝細かい方、式＝線の値', "値": 1.307, "式": 0.3, "軸の値": {"格子": [48, 80]}}},
        "参照": "無い：製造解（厳密解）との差で読む（数値の参照の解を使わない）",
    },
}


def tools():
    ok = {}
    c = case(48, new=False)
    rec = {("M", "際セル"): 1.028e-02, ("M", "内部"): 1.552e-02, ("C0", "際セル"): 1.045e-02, ("C0", "内部"): 2.859e-03}
    e1 = 0.0
    for form in ("M", "C0"):
        rows = SB._errs(c.m, c.g, c.ex, c.F, *c.solve(form))
        for rg in ("際セル", "内部"):
            e1 = max(e1, abs(rows[("Q1", rg)][0] / rec[(form, rg)] - 1.0))
    ok["K1"] = e1 <= 5e-3
    print("(K1) `c_m = 0`・段 1 の配置・比 10・N = 48：A の `_errs` の値 − 98.1 節の記録（4 つ）相対の差の最大 %.1e  %s" % (e1, "当たり" if ok["K1"] else "外れ"))
    g = geo_new()
    ex = ExactMean(g)
    rng = np.random.default_rng(1)
    e2 = 0.0
    nrm = np.array([g.p, g.q]) / math.hypot(g.p, g.q)
    for lev in (g.xi0, g.xi1):
        w = rng.uniform(-1, 1, 50)
        x0 = (lev * g.p - g.q * w) / (g.p ** 2 + g.q ** 2)
        y0 = (lev * g.q + g.p * w) / (g.p ** 2 + g.q ** 2)
        ep = 1e-9
        xa, ya, xb, yb = x0 - ep * nrm[0], y0 - ep * nrm[1], x0 + ep * nrm[0], y0 + ep * nrm[1]
        ba, bb = beta_of(g, g.psi(xa, ya)), beta_of(g, g.psi(xb, yb))
        fa, fb = ex.flux(xa, ya, ba), ex.flux(xb, yb, bb)
        e2 = max(e2, float(np.abs(ex.u(xa, ya) - ex.u(xb, yb)).max()), float(np.abs((fa[0] - fb[0]) * nrm[0] + (fa[1] - fb[1]) * nrm[1]).max()))
    x, y = rng.uniform(0, 1, 200), rng.uniform(0, 1, 200)
    keep = g.dist(x, y) > 0.01
    x, y = x[keep], y[keep]
    be = beta_of(g, g.psi(x, y))
    d = 1e-4
    div = (ex.flux(x + d, y, be)[0] - ex.flux(x - d, y, be)[0] + ex.flux(x, y + d, be)[1] - ex.flux(x, y - d, be)[1]) / (2 * d)
    sv = source(g, ex, x, y, be)
    e2b = float(np.abs(div - sv).max() / np.abs(sv).max())
    ok["K2"] = e2 <= 1e-6 and e2b <= 1e-5
    print("(K2) 新しい製造解：界面の両側の u・`β∂_n u` の差（幅 1e-9）%.1e、右辺の式 − 流束の発散の数値の微分（相対）%.1e  %s" % (e2, e2b, "当たり" if ok["K2"] else "外れ"))
    cnt = []
    dmax = 0.0
    for n in (48, 80, 112):
        cc = case(n)
        cnt.append(int((cc.dist > FAR).sum()))
        dmax = max(dmax, float(cc.dist.max()))
    ok["K3"] = min(cnt) > 0 and abs(dmax - 0.1677) <= 0.005
    print("(K3) [遠]（距離 > 1/8）の部分セルの数（N = 48・80・112）%s、距離の最大 %.4f  %s" % ("・".join("%d" % v for v in cnt), dmax, "当たり" if ok["K3"] else "外れ"))
    cc = case(48)
    K, _D = TL.K_T_dense(cc.m)
    kp = cc.kt_apply(cc.u)
    e4 = float(np.abs(kp - K @ cc.u).max() / np.abs(kp).max())
    e4b = float(np.abs(K.sum(axis=0)).max() / np.abs(K).max())
    ok["K4"] = e4 <= 1e-9 and e4b <= 1e-9
    print("(K4) 行列を作らない `K_T φ` − `K_T_dense` × φ（N = 48・相対）%.1e、`K_T` の列の和 ÷ 最大の成分 %.1e  %s" % (e4, e4b, "当たり" if ok["K4"] else "外れ"))
    c80 = case(80, new=False)
    s1 = slope(SB._errs(c.m, c.g, c.ex, c.F, *c.solve("C0"))[("Q1", "内部")][0], SB._errs(c80.m, c80.g, c80.ex, c80.F, *c80.solve("C0"))[("Q1", "内部")][0], 48, 80)
    ok["S1 感度"] = 1.6 <= s1 <= 2.4
    print("(S1 感度) 段 1 の配置・`c_m = 0` の (C0) の [内部] の傾き（N = 48 → 80）%.2f  %s" % (s1, "当たり" if ok["S1 感度"] else "外れ"))
    m0_print((48, 80))
    ok["M0"] = True
    return ok


def m0_print(ns):
    print("(M0) 新しい問題（細い帯・界面に沿う平均つき）：領域ごとの誤差の最大（L∞ ÷ 解の最大）")
    for form in FORMS:
        rr = [case(n).regs(form) for n in ns]
        print("      (%s) %s" % (form, "｜".join("[%s] %s%s" % (k, "・".join("%.3e" % r[k] for r in rr), ("（傾き %s）" % "・".join("%.2f" % slope(rr[i][k], rr[i + 1][k], ns[i], ns[i + 1]) for i in range(len(ns) - 1))) if len(ns) > 1 else "") for k in REG)), flush=True)
    for n in ns:
        for form in ("M", "C0"):
            print("      層の形（界面からのセルの数 0〜14。切られていないセルの誤差の最大）N = %d・(%s)：%s" % (n, form, "・".join("%.2e" % v for v in case(n).profile(form))), flush=True)
    for n in ns:
        cc = case(n)
        em = cc.edge_mask()
        for form in FORMS:
            rho, srho, srhs, sabs = cc.resid(form)
            a = np.abs(rho)
            msk = {"切られたセル": cc.cut, "塊の縁のセル": em, "ほかの切られていないセル": (~cc.cut) & (~em)}
            j = int(np.argmax(np.where(~cc.cut, a, 0.0)))
            print("      残り `ρ`（÷ 面積 ÷ 右辺の最大）N = %d・(%s)：%s｜切られていないセルの最大の場所：界面から %.2f セル｜Σρ ÷ Σ|右辺| %+.3e・Σ右辺 ÷ Σ|右辺| %+.3e" % (
                n, form, "・".join("[%s] 最大 %.3e・平均 %+.3e" % (k, float(a[mk].max()), float(rho[mk].mean())) for k, mk in msk.items()), cc.dist[j] * n, srho / sabs, srhs / sabs), flush=True)


def uncut_max(cc, form):
    rho, srho, srhs, sabs = cc.resid(form)
    a = np.where(~cc.cut, np.abs(rho), 0.0)
    j = int(np.argmax(a))
    return float(a[j]), float(cc.dist[j] * cc.n), srho, srhs, sabs


def main():
    keys = list(PRED)
    res = {}
    hit = True
    for n in (48, 80):
        _rho, srho, srhs, sabs = case(n).resid("M")
        v = abs(srho - srhs) / sabs
        hit = hit and v <= 1e-9
        print("    N = %d・(M)：`|Σρ − Σ右辺| ÷ Σ|右辺|` %.1e（Σ右辺 ÷ Σ|右辺| %+.3e）" % (n, v, srhs / sabs))
    print("Z0：残りの和 ＝ 右辺の総和  %s" % ("当たり" if hit else "外れ"))
    res[keys[0]] = hit
    ns = (80, 112, 144)
    m0_print(ns)
    R = {(n, f): case(n).regs(f) for n in ns for f in FORMS}
    for form in FORMS:
        print("    (%s) の [遠]：%s｜傾き（80 → 112・112 → 144）%.2f・%.2f（**見込みは置いていない**）" % (
            form, "・".join("%.3e" % R[(n, form)]["遠"] for n in ns), slope(R[(80, form)]["遠"], R[(112, form)]["遠"], 80, 112), slope(R[(112, form)]["遠"], R[(144, form)]["遠"], 112, 144)))
    v1 = [R[(n, "M")]["近傍"] / R[(n, "C0")]["近傍"] for n in (112, 144)]
    res[keys[1]] = all(x >= 2.0 for x in v1)
    print("P1：(M) ÷ (C0) の [近傍]（N = 112・144）%.2f・%.2f（線 ≥ 2）  %s" % (v1[0], v1[1], "当たり" if res[keys[1]] else "外れ"))
    v2 = [R[(n, "M")]["遠"] / R[(n, "C0")]["遠"] for n in (112, 144)]
    res[keys[2]] = all(x <= 0.5 for x in v2)
    print("P2：(M) ÷ (C0) の [遠]（N = 112・144）%.3f・%.3f（線 ≤ 0.5）  %s" % (v2[0], v2[1], "当たり" if res[keys[2]] else "外れ"))
    rk = []
    um = {}
    for n in ns:
        for form in ("M", "C1"):
            um[(n, form)] = uncut_max(case(n), form)
        rk.append(um[(n, "M")][3] / um[(n, "M")][4])
    sl = [slope(abs(rk[0]), abs(rk[1]), 80, 112), slope(abs(rk[1]), abs(rk[2]), 112, 144)]
    res[keys[3]] = all(2.5 <= x <= 3.5 for x in sl) and min(abs(x) for x in rk) > 1e-9
    print("P3：`Σ右辺 ÷ Σ|右辺|`（N = 80・112・144）%s｜傾き %.2f・%.2f（線 [2.5, 3.5]）  %s" % ("・".join("%+.3e" % x for x in rk), sl[0], sl[1], "当たり" if res[keys[3]] else "外れ"))
    ok4 = all(um[(n, "M")][0] >= 0.3 and 1.0 <= um[(n, "M")][1] <= 4.0 and um[(n, "C1")][0] <= 0.1 for n in (112, 144))
    res[keys[4]] = ok4
    print("P4：切られていないセルの残りの最大（N = 112・144）(M) %s（場所：界面から %s セル）、(C1) %s  %s" % (
        "・".join("%.3f" % um[(n, "M")][0] for n in (112, 144)), "・".join("%.2f" % um[(n, "M")][1] for n in (112, 144)),
        "・".join("%.3e" % um[(n, "C1")][0] for n in (112, 144)), "当たり" if ok4 else "外れ"))
    return res


def measure_moment():
    """測るだけ（見込みなし。[遠] に残る 2 次の成分の出所の目安）：厳密解を入れた時の残りの、界面に直交する向きの 1 次のモーメント（界面ごと・単位の長さあたり・`1/β` の重みつき・× N²）を、
    切られたセルの分（3 つの腕で同じ：帯の 2 次の形の分＝S1 の元）と、切られていないセルの分（(M) では塊の端の閉じ方の分＝S3 の元）に分けて並べる。
    遠くの誤差の、界面に沿う平均の成分は、界面の両側の解の「ずれ」で決まり、ずれは、この 1 次のモーメントに比例する（1 次元の Green の関数：0 次のモーメント＝総和は `h³`）。"""
    for n in (80, 112, 144):
        cc = case(n)
        g = cc.g
        nrm = math.hypot(g.p, g.q)
        z = cc.g.psi(cc.xc[:, 0], cc.xc[:, 1])
        z = z - np.floor(z)
        beta = np.array([c["beta"] for c in cc.m.cells])
        area = np.array([c["area"] for c in cc.m.cells])
        for form in FORMS:
            rho = cc.resid(form)[0]
            out = []
            for lev in (g.xi0, g.xi1):
                sd = ((z - lev + 0.5) % 1.0 - 0.5) / nrm
                near = np.abs(sd) <= 8.0 / n
                mom = rho * area * sd / beta * n * n / nrm        # ÷ 界面の長さ（箱の中：|(p, q)|）
                out.append((float(mom[near & cc.cut].sum()), float(mom[near & ~cc.cut].sum())))
            print("    N = %3d・(%s)：残りの 1 次のモーメント（× N²）界面 1：切られたセル %+.4f・切られていないセル %+.4f｜界面 2：切られたセル %+.4f・切られていないセル %+.4f" % (
                n, form, out[0][0], out[0][1], out[1][0], out[1][1]), flush=True)


if __name__ == "__main__":
    entry11(tools, main, {"moment": measure_moment}, PRED, TOOLS, __file__)
