"""#482 順 149（B 7505277191。行：G6。道 P の 2 項目目）：塊の端 ―― 1 次元に落ちる場合の、誤差の厳密な式（定理 149-1）と、条件を満たす端の重みの確かめ。#518 の 114 節。門つき（`_template.entry12`）。
**方式（同一性）**：案 A′ の段 1b の形を、格子にそろう界面・界面に沿って一様な解（109 節の例）について、**1 本の線の式に落とした物**（落とし方は、A の `model.py` の `M_P` の式を手で 1 次元にした：道具の行 K1 が、2 次元の連立の値〔109 節〕を再現する事で確かめる）。
  切られたセルの帯は 2 次の形で CCD ではない。純相の内部は CCD から導いた作用素（線ごとの `T = I − (h²/24)D₂`：A の `tline.checked_system` を呼ぶ）。
  **替える物は 1 つ**：塊の重み `b = 1/(Tᵀw)` の w の、塊の端の 3 成分（114.2 節）。T・閉じ方・帯の式・発散は変えない。新しい方式の採用の提案ではない（道 P の理論の段）。
腕：(M)＝段 1b のまま（右辺は点の値 × 幅、誤差は重心の値と）／(MI)＝行列は (M)、右辺は積分、誤差はセルの平均と（113 節の段 1）／(MW)＝(MI) + 端の重み（114.2 節）。
道具の行（`--tools`）
  (K1) 1 次元への落としの確かめ：(M) の [遠]（距離 > 1/8）の誤差と、x についての傾きが、2 次元の連立の値（109.2 節・N = 80：2.338e-05・+2.589e-05）と ±0.5 %。
  (K2) 端の重みの式：1・x・x² について、求積の条件の残差 ≤ 1e-13（α = 0・0.25・0.5・0.75・1）。重みが正（α を 0〜1 で 101 点）。
  (K3) `b = 1/(Tᵀw)` で、塊の行の和が w になる：`‖(T diag(b) Tᵀ) w − 1‖` ≤ 1e-10（N = 80 の全ての塊）。
  (S1 感度) 次数の物差しが 2 次を見る：(MI) の [遠] の傾き（N = 80 → 144）が [1.6, 2.4]…ではなく、**既知の 2 次の腕 (C0)（T = I・積分の右辺）の [遠] の傾き（N = 80 → 144）が [1.6, 2.4]**。
  (M0) 最小の組（印字。N = 48・80）：(MI)・(MW) の [遠] の誤差。
  (K5) ずらした読みの関数の、既知の答え。(N0) 最小の組の 2（印字。N = 80・112）：(MW) の、全てのセルの誤差の最大を、名目の読み・ずらした読みで（114.5 節：端の重みは、端のセルの読みの点をずらす事に当たる、の確かめの段 1）。
見込み：下の PRED。**段 1（このコミット）**：Z0（定理 149-1 の恒等式）と、T1（端の重みで `b > 0`：114.2 節で「まだ確かめていない」と書いた前提。D の見込みは「正」）。**段 2（N0 の後に固定）**：N1（名目の読みでは、端のセルで 1 次：式の値と ±5 %）・N2（ずらした読みでは 2 次のまま）。離れた所の次数の見込みは、置かない（測るだけの行 `far`）。
"""
from __future__ import annotations

import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry12  # noqa: E402
from prototypes.cutcell2d import model as Mo  # noqa: E402
from prototypes.cutcell2d import tline as TL  # noqa: E402

RATIO, A_PH = 10.0, 0.25
XI0, XI1 = (6 + A_PH) / 16.0, (10 + A_PH) / 16.0
FAR = 1.0 / 8
NEAR = 1.0 / 16
TY = "1 本の線に落とした、案 A′ の段 1b の形（格子にそろう界面・界面に沿って一様な解）"
FIX = {"配置": "周期の 1 本の線・界面 x = 6.25/16・10.25/16（間が係数 10 の相）", "比": "10", "製造解": "u = V(x)（段 1 と同じ V）", "γ": "1/(2β)", "定数": "距離 > 1/16 の平均で引く"}
GX, GW = np.polynomial.legendre.leggauss(8)


def end_weights(alpha):
    """塊の端の 3 面（縁の面から数えて −3・−2・−1）の重み（× h/β）。114.2 節。"""
    a3 = alpha ** 3
    return np.array([7.0 / 8 - a3 / 12, 4.0 / 3 + a3 / 6, 19.0 / 24 - a3 / 12])


class Line:
    def __init__(self, n, arm):
        self.n, self.arm, self.h = n, arm, 1.0 / n
        h = self.h
        g = Mo.Geo(1, 0, XI0, XI1, RATIO)
        self.ex = ex = Mo.Exact(g)
        beta = lambda x: RATIO if XI0 < (x % 1.0) < XI1 else 1.0          # noqa: E731
        # セル：(左, 右, β)。切られたセルは 2 つ
        cells, faces = [], []                                              # faces：面の位置（重複なし。順に）
        cut_i = {int(math.floor(XI0 * n)): XI0, int(math.floor(XI1 * n)): XI1}
        for i in range(n):
            xl, xr = i * h, (i + 1) * h
            faces.append(xl)
            if i in cut_i:
                xg = cut_i[i]
                cells.append((xl, xg, beta(0.5 * (xl + xg)), True))
                faces.append(xg)
                cells.append((xg, xr, beta(0.5 * (xg + xr)), True))
            else:
                cells.append((xl, xr, beta(0.5 * (xl + xr)), False))
        self.cells, self.xf = cells, np.array(faces)
        nP, nF = len(cells), len(faces)
        fidx = {round(x, 14): k for k, x in enumerate(faces)}
        D = np.zeros((nP, nF))
        L = np.zeros(nP, int)
        Rr = np.zeros(nP, int)
        for P, (xl, xr, _b, _c) in enumerate(cells):
            L[P], Rr[P] = fidx[round(xl, 14)], fidx[round(xr % 1.0, 14)]
            D[P, Rr[P]] += 1.0
            D[P, L[P]] -= 1.0
        self.D, self.L, self.R = D, L, Rr
        # 質量の行列（1 次元の流束の単位：2 次元の M × h）
        M = np.zeros((nF, nF))
        for P, (xl, xr, b, cut) in enumerate(cells):
            al = (xr - xl) / h
            blk = h * np.array([[al / 4 + 0.25, al / 4 - 0.25], [al / 4 - 0.25, al / 4 + 0.25]]) / b
            for a_, fa in enumerate((L[P], Rr[P])):
                for b_, fb in enumerate((L[P], Rr[P])):
                    M[fa, fb] += blk[a_, b_]
        self.M = M
        # 塊：両側が、切られていない・同じ相のセルの面
        left_cell = {Rr[P]: P for P in range(nP)}
        right_cell = {L[P]: P for P in range(nP)}
        good = np.array([(not cells[left_cell[f]][3]) and (not cells[right_cell[f]][3]) and cells[left_cell[f]][2] == cells[right_cell[f]][2] for f in range(nF)])
        blocks, run = [], []
        start = int(np.flatnonzero(~good)[0])
        for t in range(1, nF + 1):
            f = (start + t) % nF
            if good[f]:
                run.append(f)
            if (not good[f] or t == nF) and run:
                blocks.append(run)
                run = []
        self.blocks = [r for r in blocks if len(r) >= TL.MIN_BLOCK]
        inb = np.zeros(nF, bool)
        for r in self.blocks:
            inb[r] = True
        self.rest = np.flatnonzero(~inb)
        # 塊ごとの T と b
        self.T, self.b, self.w = [], [], []
        diag = np.diag(M).copy()
        for r in self.blocks:
            T = TL.checked_system(len(r), h, False)[2]
            w = diag[r].copy()
            if arm == "MW":
                # 左の端：その塊の最初の面の左隣が縁の面。切られたセルのうち、この相の側の割合
                aL = self._alpha(r[0], -1)
                aR = self._alpha(r[-1], +1)
                w[:3] *= end_weights(aL)[::-1]
                w[-3:] *= end_weights(aR)
            self.T.append(T)
            self.w.append(w)
            self.b.append(1.0 / (T.T @ w))
        # 厳密な流束・値・右辺
        self.Fs = np.sin(2 * np.pi * self.xf) + ex.c0
        xc = np.array([0.5 * (c[0] + c[1]) for c in cells])
        self.xc = xc
        self.upt = ex.V(xc)
        self.ubar = np.array([sum(0.5 * wq * float(ex.V(0.5 * (c[0] + c[1]) + 0.5 * (c[1] - c[0]) * q)) for q, wq in zip(GX, GW)) for c in cells])
        self.cut = np.array([c[3] for c in cells])
        f0 = D @ self.Fs
        fpt = f0.copy()
        for P, c in enumerate(cells):
            if not c[3]:
                fpt[P] = 2 * np.pi * math.cos(2 * np.pi * xc[P]) * h
        self.f = fpt if arm == "M" else f0
        self.dist = np.minimum.reduce([np.abs(((xc - x + 0.5) % 1.0) - 0.5) for x in (XI0, XI1)])
        self._phi = None

    def _alpha(self, f, side):
        """塊の端の面 f の、外側（side = −1：左、+1：右）に在る切られた部分セル（この相の側）の幅 ÷ h。縁の面は f + side。"""
        e = (f + side) % len(self.xf)
        for P, c in enumerate(self.cells):
            if c[3] and ((side < 0 and self.R[P] == e) or (side > 0 and self.L[P] == e)):
                return (c[1] - c[0]) / self.h
        raise RuntimeError("塊の端の隣に、切られたセルが無い")

    def flux(self, phi):
        g = self.D.T @ phi
        Phi = np.zeros(len(self.xf))
        Phi[self.rest] = np.linalg.solve(self.M[np.ix_(self.rest, self.rest)], g[self.rest])
        for r, T, b in zip(self.blocks, self.T, self.b):
            Phi[r] = T @ (b * (T.T @ g[r]))
        return Phi

    def K(self):
        nP = len(self.cells)
        Kx = np.column_stack([self.D @ self.flux(np.eye(nP)[:, k]) for k in range(nP)])
        return Kx

    def solve(self):
        if self._phi is None:
            nP = len(self.cells)
            K = self.K()
            vol = np.array([c[1] - c[0] for c in self.cells])
            A = np.zeros((nP + 1, nP + 1))
            A[:nP, :nP] = K
            A[:nP, -1] = 1.0
            A[-1, :nP] = vol
            self._phi = np.linalg.solve(A, np.r_[-self.f, 0.0])[:nP]
        return self._phi

    def err(self):
        ref = self.upt if self.arm == "M" else np.where(self.cut, self.upt, self.ubar)
        e = self.solve() - ref
        return (e - e[self.dist > NEAR].mean()) / np.abs(self.upt).max()

    def shifts(self):
        """(MW) の、塊の端のセルの読みの点のずれ（114.5 節の式）。端の面から 2 つ目のセル：界面の向きへ `(5/24 + α³/12)h`、3 つ目：界面と逆へ `(1/8 + α³/12)h`。ほかの腕は 0。"""
        sft = np.zeros(len(self.cells))
        if self.arm != "MW":
            return sft
        rc = {self.L[P]: P for P in range(len(self.cells))}
        for r in self.blocks:
            aL, aR = self._alpha(r[0], -1), self._alpha(r[-1], +1)
            sft[rc[r[0]]] = -(5.0 / 24 + aL ** 3 / 12) * self.h                # 左の端（界面は左）
            sft[rc[r[1]]] = +(1.0 / 8 + aL ** 3 / 12) * self.h
            sft[rc[r[-2]]] = +(5.0 / 24 + aR ** 3 / 12) * self.h               # 右の端（界面は右）
            sft[rc[r[-3]]] = -(1.0 / 8 + aR ** 3 / 12) * self.h
        return sft

    def ref_shift(self, sft):
        """切られていないセル：ずらした区間の平均。切られた部分セル：重心の値（そのまま）。"""
        out = np.where(self.cut, self.upt, self.ubar).astype(float)
        for P in np.flatnonzero(sft != 0.0):
            xl, xr = self.cells[P][0] + sft[P], self.cells[P][1] + sft[P]
            out[P] = sum(0.5 * wq * float(self.ex.V(0.5 * (xl + xr) + 0.5 * (xr - xl) * q)) for q, wq in zip(GX, GW))
        return out

    def all_max(self, shifted):
        """全てのセルの誤差の最大（÷ 解の最大）。定数は、[遠]（距離 > 1/8）の平均で引く。shifted：(MW) の端のセルを、ずらした読みと比べる。"""
        ref = self.ref_shift(self.shifts() if shifted else np.zeros(len(self.cells)))
        e = self.solve() - ref
        return float(np.abs(e - e[self.dist > FAR].mean()).max() / np.abs(self.upt).max())

    def shift_formula(self):
        """名目の読みでの、端のセルの誤差の式の値：`|ずれ| × |u′|` の最大 ÷ 解の最大（u′ = F*/β を、セルの中点で）。"""
        sft = self.shifts()
        idx = np.flatnonzero(sft != 0.0)
        du = np.array([(math.sin(2 * np.pi * self.xc[P]) + self.ex.c0) / self.cells[P][2] for P in idx])
        return float(np.abs(sft[idx] * du).max() / np.abs(self.upt).max())

    def far(self):
        return float(np.abs(self.err()[self.dist > FAR]).max())

    def xslope(self):
        e = self.err()
        mk = self.dist > FAR
        x = np.where(self.xc[mk] < XI1, self.xc[mk] + 1.0, self.xc[mk])
        return float(np.linalg.lstsq(np.vstack([x, np.ones_like(x)]).T, e[mk], rcond=None)[0][0])


_L = {}


def line(n, arm):
    if (n, arm) not in _L:
        _L[(n, arm)] = Line(n, arm)
    return _L[(n, arm)]


class LineC0(Line):
    """既知の 2 次の腕：T = I・積分の右辺（感度の行）。"""

    def __init__(self, n):
        super().__init__(n, "MI")
        self.blocks, self.T, self.b = [], [], []
        self.rest = np.arange(len(self.xf))


def slope(e1, e2, n1, n2):
    return math.log(abs(e1) / abs(e2)) / math.log(n2 / n1)


TOOLS = {
    "K1": {"長さ": "該当しない：静的（N = 80）"},
    "K2": {"長さ": "該当しない：重みの式"},
    "K3": {"長さ": "該当しない：静的（N = 80）"},
    "S1 感度": {"長さ": "該当しない：静的（N = 80・144）"},
    "M0": {"長さ": "該当しない：静的（N = 48・80。印字だけ）"},
    "K5": {"長さ": "該当しない：静的（N = 80）"},
    "N0": {"長さ": "該当しない：静的（N = 80・112。印字だけ）"},
}

PRED = {
    "Z0（定理 149-1：恒等式）相の区間をまたぐ誤差の変化は、行の和 `w = M1` を重みとする求積の誤差に等しい": {
        "線": "(MI)・(MW)・N = 144：(i) 解いた流束について `max|F − F* − c|`、(ii) `|c − (−Σδ ÷ Σw)|`、(iii) 2 つの相の区間のそれぞれで `|Σ_f δ_f − [Σ_f w_f F*(x_f) − (1/β)∫F* dx]|` が、どれも ≤ 1e-10（δ_f：流束の関係の食い違い。界面の面は、その相の側の分）",
        "見積もり": "定理 149-1 の (iii)：セルの平均の差の重みの関数は、足すと 1。M は対称（行の和 ＝ 列の和）",
        "感度": "S1 感度",
        "時刻": "該当しない：静的",
        "退化": "無い",
        "床": 1e4,
        "型": [TY],
        "固定": FIX,
        "軸": {"腕": ["MI", "MW"]},
        "最小": {TY: "該当しない：恒等式"},
        "参照": "無い：恒等式の残差（参照の解を使わない）",
        "切り方": "無い：相の区間の全ての面で足す（切らない）",
    },
    "T1（114.2 節の「まだ確かめていない」前提。D の見込み：成り立つ）端の重みを入れても、塊の重み `b = 1/(Tᵀw)` は、全て正": {
        "線": "(MW)・N = 80・144・208・272：全ての塊で `min(Tᵀw ÷ (h/β)) > 0.1`",
        "見積もり": "w は一様な値から最大 1/3 だけずれる。`Tᵀw = w − (h²/24)D₂ᵀw`：`D₂ᵀ` の端の行の大きさが 10/h² の程度までなら、ずれは 0.15 以下（**見積もり。外れうる**）",
        "感度": "S1 感度",
        "時刻": "該当しない：静的",
        "退化": "無い",
        "床": 1e2,
        "型": [TY],
        "固定": FIX,
        "軸": {"格子": [80, 144, 208, 272]},
        "最小": {TY: "該当しない：最小の組からの見込みではない（式からの見積もり。台本を流す前に置いた）"},
        "参照": "無い：重みそのものを読む",
        "切り方": "無い：全ての塊・全ての面で読む（切らない）",
    },
    "N1（段 2。最小の組 N0〔N = 80・112〕の後に固定。114.5 節）(MW) の、名目の読み（セルの平均）での誤差は、塊の端のセルで 1 次：大きさは式 `|ずれ| × |u′|`、ずれ ＝ `(5/24 + α³/12)h`・`(1/8 + α³/12)h`": {
        "線": "(MW)・N = 144・208・272：全てのセルの誤差の最大（÷ 解の最大。定数は [遠] の平均で引く）÷ 式の値（`shift_formula`）が、どれも [0.95, 1.05]",
        "見積もり": "面 f で `e_右 − e_左 = δ_f + c w_f`、端の面では `δ_f = (w_f − h/β)F* + O(h²)`（行の和が、読みの点の間隔からずれる分）。`Σ(w_f − 1) = 0` なので、ずれるのは、端の面から 2 つ目・3 つ目のセルだけ",
        "感度": "S1 感度",
        "時刻": "該当しない：静的",
        "退化": "無い",
        "床": 1e2,
        "型": [TY],
        "固定": FIX,
        "軸": {"格子": [144, 208, 272]},
        "最小": {TY: {"組": "(MW)・N = 80・112（名目の読みの最大 9.919e-03・5.830e-03、式の値 9.922e-03・5.823e-03）", "値": 5.830e-03, "式": 5.823e-03, "軸の値": {"格子": [80, 112]}}},
        "参照": "無い：厳密解と比べる（参照の解を使わない）",
        "切り方": "無い：全てのセルの最大（切らない。定数だけ、[遠] の平均で引く）",
    },
    "N2（段 2。N0 の後に固定。114.5 節）(MW) の端のセルを、ずらした点の読みと比べると、全てのセルの誤差は 2 次のまま": {
        "線": "(MW)・ずらした読み：全てのセルの誤差の最大の傾き（N = 144 → 208、208 → 272）が、どちらも 1.6 以上",
        "見積もり": "ずらした読みでは、端の面の関係の食い違いは `O(h²)`（1 次式に厳密）。帯の 2 次の形はそのまま。最小の組（N = 80 → 112）の傾き 1.90",
        "感度": "S1 感度",
        "時刻": "該当しない：静的",
        "退化": "無い",
        "床": 1e2,
        "型": [TY],
        "固定": FIX,
        "軸": {"格子": [144, 208, 272]},
        "最小": {TY: {"組": "(MW)・ずらした読み・N = 80 → 112 の傾き（5.833e-04 → 3.082e-04）", "値": 1.90, "式": 2.0, "軸の値": {"格子": [80, 112]}}},
        "参照": "無い：厳密解と比べる（参照の解を使わない）",
        "切り方": "無い：全てのセルの最大（切らない。定数だけ、[遠] の平均で引く）",
    },
}


def phase_parts(ln):
    """相（β）ごとに：(Σδ, Σ w F*, (1/β)∫F*, Σw)。δ_f = (M F*)_f − (参照の値の、右 − 左)。界面の面は、両側の部分セルの分に分ける（その側の `M_P` の行と、界面の値 u_Γ）。"""
    nF, h = len(ln.xf), ln.h
    MF = np.zeros(nF)
    wrow = np.zeros(nF)
    MF[ln.rest] = ln.M[np.ix_(ln.rest, ln.rest)] @ ln.Fs[ln.rest]
    wrow[ln.rest] = ln.M[np.ix_(ln.rest, ln.rest)].sum(axis=1)
    for r, T, b in zip(ln.blocks, ln.T, ln.b):
        Mb = np.linalg.inv(T @ np.diag(b) @ T.T)
        MF[r] = Mb @ ln.Fs[r]
        wrow[r] = Mb.sum(axis=1)
    ref = ln.upt if ln.arm == "M" else np.where(ln.cut, ln.upt, ln.ubar)
    lc = {ln.R[P]: P for P in range(len(ln.cells))}
    rc = {ln.L[P]: P for P in range(len(ln.cells))}
    out = {RATIO: [0.0, 0.0, 0.0, 0.0], 1.0: [0.0, 0.0, 0.0, 0.0]}
    for f in range(nF):
        Pl, Pr = lc[f], rc[f]
        bl, br = ln.cells[Pl][2], ln.cells[Pr][2]
        if bl == br:
            o = out[bl]
            o[0] += MF[f] - (ref[Pr] - ref[Pl])
            o[1] += wrow[f] * ln.Fs[f]
            o[3] += wrow[f]
            continue
        ug = float(ln.ex.V(ln.xf[f]))
        al = (ln.cells[Pl][1] - ln.cells[Pl][0]) / h                       # 左の部分セル：界面は、その右の面
        o = out[bl]
        o[0] += (h / bl) * ((al / 4 - 0.25) * ln.Fs[ln.L[Pl]] + (al / 4 + 0.25) * ln.Fs[f]) - (ug - ref[Pl])
        o[1] += (h / bl) * (al / 2) * ln.Fs[f]
        o[3] += (h / bl) * (al / 2)
        al = (ln.cells[Pr][1] - ln.cells[Pr][0]) / h                       # 右の部分セル：界面は、その左の面
        o = out[br]
        o[0] += (h / br) * ((al / 4 + 0.25) * ln.Fs[f] + (al / 4 - 0.25) * ln.Fs[ln.R[Pr]]) - (ref[Pr] - ug)
        o[1] += (h / br) * (al / 2) * ln.Fs[f]
        o[3] += (h / br) * (al / 2)
    prim = lambda x: -math.cos(2 * np.pi * x) / (2 * np.pi) + ln.ex.c0 * x   # noqa: E731
    out[RATIO][2] = (prim(XI1) - prim(XI0)) / RATIO
    out[1.0][2] = prim(XI0 + 1.0) - prim(XI1)
    return out


def tools():
    ok = {}
    l80 = line(80, "M")
    e1 = max(abs(l80.far() / 2.338e-05 - 1.0), abs(l80.xslope() / 2.589e-05 - 1.0))
    ok["K1"] = e1 <= 5e-3
    print("(K1) 1 次元に落とした (M)（N = 80）の [遠]・x についての傾き − 2 次元の連立の値（109.2 節）：相対の差の最大 %.1e  %s" % (e1, "当たり" if ok["K1"] else "外れ"))
    e2, wmin = 0.0, np.inf
    for al in (0.0, 0.25, 0.5, 0.75, 1.0):
        w = end_weights(al)
        x = np.array([-3.0, -2.0, -1.0])
        tgt = (3.0, -73.0 / 12, 14.0 - al ** 3 / 6)
        e2 = max(e2, abs(w.sum() - tgt[0]), abs(w @ x - tgt[1]), abs(w @ x ** 2 - tgt[2]))
    for al in np.linspace(0, 1, 101):
        wmin = min(wmin, float(end_weights(al).min()))
    ok["K2"] = e2 <= 1e-13 and wmin > 0.7
    print("(K2) 端の重み：求積の条件の残差の最大 %.1e、重みの最小（α = 0〜1）%.4f  %s" % (e2, wmin, "当たり" if ok["K2"] else "外れ"))
    lw = line(80, "MW")
    e3 = max(float(np.abs(T @ (b * (T.T @ w)) - 1.0).max()) for T, b, w in zip(lw.T, lw.b, lw.w))
    ok["K3"] = e3 <= 1e-10
    print("(K3) `(T diag(b) Tᵀ) w − 1` の最大（(MW)・N = 80）%.1e  %s" % (e3, "当たり" if ok["K3"] else "外れ"))
    s1 = slope(LineC0(80).far(), LineC0(144).far(), 80, 144)
    ok["S1 感度"] = 1.6 <= s1 <= 2.4
    print("(S1 感度) 既知の 2 次の腕（T = I・積分の右辺）の [遠] の傾き（N = 80 → 144）%.2f  %s" % (s1, "当たり" if ok["S1 感度"] else "外れ"))
    print("(M0) [遠] の誤差（N = 48・80）：(MI) %.3e・%.3e｜(MW) %.3e・%.3e" % (line(48, "MI").far(), line(80, "MI").far(), line(48, "MW").far(), line(80, "MW").far()))
    ok["M0"] = True
    lm = line(80, "MW")
    e5 = float(np.abs(lm.ref_shift(np.zeros(len(lm.cells))) - np.where(lm.cut, lm.upt, lm.ubar)).max())
    z = np.zeros(len(lm.cells))
    P0 = int(np.flatnonzero(~lm.cut)[5])
    z[P0] = 0.3 * lm.h
    xm = lm.xc[P0] + 0.3 * lm.h
    e5b = abs(lm.ref_shift(z)[P0] - float(lm.ex.V(xm))) / lm.h ** 2          # ずらした区間の平均 − ずらした中点の値 = O(h²)
    ok["K5"] = e5 == 0.0 and e5b < 5.0 and int((lm.shifts() != 0).sum()) == 4 * len(lm.blocks)
    print("(K5) ずらした読みの関数：ずれ 0 でセルの平均との差 %.1e、ずれ 0.3h の時の（区間の平均 − 中点の値）÷ h² %.2f、(MW) でずらすセルの数 %d（塊 %d 個 × 4）  %s"
          % (e5, e5b, int((lm.shifts() != 0).sum()), len(lm.blocks), "当たり" if ok["K5"] else "外れ"))
    for n in (80, 112):
        lw = line(n, "MW")
        print("(N0) N = %d・全てのセルの誤差の最大（÷ 解の最大）：(MI) 名目の読み %.3e｜(MW) 名目の読み %.3e、式の値 %.3e、ずらした読み %.3e"
              % (n, line(n, "MI").all_max(False), lw.all_max(False), lw.shift_formula(), lw.all_max(True)))
    ok["N0"] = True
    return ok


def main():
    keys = list(PRED)
    res = {}
    worst = 0.0
    for arm in ("MI", "MW"):
        ln = line(144, arm)
        pp = phase_parts(ln)
        Fh = -ln.flux(ln.solve())                                           # 離散の流束（M F = −Dᵀφ）
        dF = Fh - ln.Fs
        c = float(dF.mean())
        e_i = float(np.abs(dF - c).max())                                  # (i) F = F* + c·1
        c_th = -(pp[RATIO][0] + pp[1.0][0]) / (pp[RATIO][3] + pp[1.0][3])
        e_ii = abs(c - c_th)                                               # (ii) c = −Σδ ÷ Σw
        e_iii = max(abs(pp[b][0] - (pp[b][1] - pp[b][2])) for b in pp)     # (iii) 相の区間ごと：Σδ ＝ 求積の誤差
        worst = max(worst, e_i, e_ii, e_iii)
        print("    (%s) N = 144：(i) `F − F* − c` の最大 %.1e｜(ii) c %+.6e、`−Σδ ÷ Σw` %+.6e、差 %.1e｜(iii) 相ごとの `Σδ`（係数 10 の相・係数 1 の相）%+.6e・%+.6e、求積の誤差との差の最大 %.1e"
              % (arm, e_i, c, c_th, e_ii, pp[RATIO][0], pp[1.0][0], e_iii))
    res[keys[0]] = worst <= 1e-10
    print("Z0：定理 149-1 の (i)(ii)(iii)  %s" % ("当たり" if res[keys[0]] else "外れ"))
    bmin = np.inf
    for n in (80, 144, 208, 272):
        ln = line(n, "MW")
        v = min(float(((T.T @ w) / w[len(w) // 2]).min()) for T, w in zip(ln.T, ln.w))                # 塊の中ほどの重み（＝ h/β）で割る
        bmin = min(bmin, v)
        print("    N = %d：`Tᵀw ÷ (h/β)` の最小（全ての塊）%.4f" % (n, v))
    res[keys[1]] = bmin > 0.1
    print("T1：端の重みで `b > 0`  %s" % ("当たり" if res[keys[1]] else "外れ"))
    ns = (144, 208, 272)
    nom = [line(n, "MW").all_max(False) for n in ns]
    frm = [line(n, "MW").shift_formula() for n in ns]
    sh = [line(n, "MW").all_max(True) for n in ns]
    rat = [a_ / b_ for a_, b_ in zip(nom, frm)]
    print("    (MW) 名目の読み：全てのセルの誤差の最大 %s｜式の値 %s｜比 %s" % ("・".join("%.4e" % v for v in nom), "・".join("%.4e" % v for v in frm), "・".join("%.4f" % v for v in rat)))
    res[keys[2]] = all(0.95 <= r_ <= 1.05 for r_ in rat)
    print("N1：名目の読みでは、端のセルで 1 次（式の値と ±5 %%）  %s" % ("当たり" if res[keys[2]] else "外れ"))
    sl = [slope(sh[i], sh[i + 1], ns[i], ns[i + 1]) for i in range(2)]
    print("    (MW) ずらした読み：全てのセルの誤差の最大 %s｜傾き %s｜（比べる物：(MI) 名目の読み %s）"
          % ("・".join("%.4e" % v for v in sh), "・".join("%.2f" % v for v in sl), "・".join("%.4e" % line(n, "MI").all_max(False) for n in ns)))
    res[keys[3]] = all(v >= 1.6 for v in sl)
    print("N2：ずらした読みでは 2 次のまま  %s" % ("当たり" if res[keys[3]] else "外れ"))
    return res


def measure_far():
    """測るだけ：同じ位相の格子（N = 80・144・208・272・528）での、(M)・(MI)・(MW) の [遠] の誤差と、x についての傾き。"""
    ns = (80, 144, 208, 272, 528)
    for arm in ("M", "MI", "MW"):
        fa = [line(n, arm).far() for n in ns]
        xs = [line(n, arm).xslope() for n in ns]
        print("    (%s) [遠] %s｜傾き %s｜x についての傾き %s" % (arm, "・".join("%.3e" % v for v in fa), "・".join("%.2f" % slope(fa[i], fa[i + 1], ns[i], ns[i + 1]) for i in range(len(ns) - 1)),
                                                     "・".join("%+.3e" % v for v in xs)), flush=True)


def measure_alpha():
    """測るだけ：`Tᵀw ÷ (h/β)` の最小を、一般の α で。w は (α_左³, α_右³) の 1 次式なので、`Tᵀw` の各成分もそう：4 つの角（α = 0・1）で正なら、全ての α で正。
    塊の長さ（面の数）は、短い物から長い物まで。h は、T の中で `h²D₂` の形でしか入らない（値は 1/80 を置く）。"""
    h = 1.0 / 80
    for nb in (TL.MIN_BLOCK, 8, 9, 12, 20, 59, 200):
        T = TL.checked_system(nb, h, False)[2]
        vals = {}
        for aL in (0.0, 1.0):
            for aR in (0.0, 1.0):
                w = np.ones(nb)
                w[:3] *= end_weights(aL)[::-1]
                w[-3:] *= end_weights(aR)
                vals[(aL, aR)] = float((T.T @ w).min())
        scan = np.inf
        for aL in np.linspace(0, 1, 21):
            for aR in np.linspace(0, 1, 21):
                w = np.ones(nb)
                w[:3] *= end_weights(aL)[::-1]
                w[-3:] *= end_weights(aR)
                scan = min(scan, float((T.T @ w).min()))
        print("    塊の面の数 %3d：角 (0,0)・(0,1)・(1,0)・(1,1) の最小 %.4f・%.4f・%.4f・%.4f｜α を 21 × 21 点で振った最小 %.4f"
              % (nb, vals[(0.0, 0.0)], vals[(0.0, 1.0)], vals[(1.0, 0.0)], vals[(1.0, 1.0)], scan), flush=True)


if __name__ == "__main__":
    entry12(tools, main, {"far": measure_far, "alpha": measure_alpha}, PRED, TOOLS, __file__)
