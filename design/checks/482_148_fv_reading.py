"""#482 順 148（B 7505080591。行：G6。道 P の段 0：D の 3 項目の 1 つ目）：界面の帯の流束の高次化と、線ごとの T の塊の端の閉じ方の整合を、1 つの設計として作れるか ―― そのうち、**数で確かめる所（段 1：読みの統一）**。#518 の 113 節。門つき（`_template.entry12`）。
**方式（同一性）**：案 A′ の段 1b の形（A の `prototypes/cutcell2d` を呼ぶだけ：切られたセルの帯は 2 次の形で CCD ではない。純相の内部は CCD から導いた作用素＝線ごとの T）。**行列は、段 1b の (M) のまま。替えるのは、読み（右辺と、解を何と比べるか）だけ。**
段 1（113.1 節）：**全てのセルで「面の積分の流束・セルの平均」の読みに統一する。**
  命題 148-1（証明：記号の計算）：周期・一様な塊の中で、面の上の積分の流束 `F*` と、セルの平均の差 `Δū` の関係は、線に沿う 1 次元の作用素だけ：`F* = β 𝒯² Δū`、`𝒯 = (z/2)/sinh(z/2)`、`z = h∂`（線に直交する向きの平均は、両辺で打ち消す）。
    線ごとの T の流束 `β T Tᵀ Δφ` は、`T² − 𝒯² = O(z⁴)`：**φ をセルの平均と読んでも、4 次で整合する**（点の値と読んだ時と、同じ行列）。
  系：切られていないセルの右辺を「積分」（段 1 の右辺 `f0 = D F*`）にし、解を「セルの平均」と比べれば、107 節の源項 `r_mix`（点の値と積分の混在）は、**全てのセルで恒等的に 0**（`F^ref = F*` を全ての面で取れる）。右辺の総和も丸め。
  ⇒ 腕 (MI)：行列は (M)、右辺は積分（(C0) と同じ右辺）、比べる相手は、切られていないセルはセルの平均・切られた部分セルは重心の値。
道具の行（`--tools`）
  (K1) 既に在る記録の再現：102 節の問題・N = 80 の (M) の [遠]・[近傍]（6.610e-05・4.725e-03）±0.5 %。
  (K2) セルの平均の求積：Gauss 6 点と 8 点の差 ≤ 1e-13（N = 48 の切られていないセル）。
  (K3) 系の恒等式（N = 48・80）：(MI) の残り `ρ̄ = K_T ū* + f0` ＝ `D(F* − F_h(ū*))`（差 ≤ 1e-12 × 最大）、右辺の総和 ÷ Σ|右辺| ≤ 1e-12。
  (K4 切り方) 塊の端の取り方が、端の食い違いを覆う：(MI) の流束の食い違い `F* − F_h(ū*)` について、x の向きの最初の行の塊で、端から 12 面まで（両端）の和 ÷ 塊の全ての面の和が [0.9, 1.1]（N = 144。110.3 節の教訓）。
  (S1 感度) 読みの違いを、物差しが見る：塊の中（端から 12 面より中）の面の流束の食い違い ÷ 流束の最大が、セルの平均の読みでは 1e-4 以下、**点の値の読み（`φ*` に重心の値を入れ、`F^ref = F*` のまま）では 1e-4 より大きい**（N = 80）。
  (M0) 最小の組（印字。N = 48・80。102 節の問題）：(MI) の領域ごとの誤差（[近傍]・[内部]・[遠]）と、(M)・(C0) の同じ行。
見込み：下の PRED。**段 1（このコミット）は、恒等式 Z0 だけ。** 次数・大きさの見込みは、M0 の後に、段 2 で固定する。
"""
from __future__ import annotations

import importlib.util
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
from _template import entry12  # noqa: E402

_spec = importlib.util.spec_from_file_location("p137", os.path.join(_here, "482_137_cond10_new_check.py"))
P137 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P137)
Mo, SB, TL = P137.Mo, P137.SB, P137.TL
NEAR, FAR = P137.NEAR, P137.FAR
TY = P137.TY
FIX = dict(P137.FIX, 行列="段 1b の (M) のまま", 読み="右辺は積分（段 1 の右辺）。解は、切られていないセルではセルの平均、切られた部分セルでは重心の値と比べる")
EDGE = 12


def cell_avg(cc, npt=6):
    """切られていないセルは、厳密解のセルの平均（Gauss の積）。切られた部分セルは、重心の値。"""
    gx, gw = np.polynomial.legendre.leggauss(npt)
    h = cc.m.h
    out = cc.u.copy()
    idx = np.flatnonzero(~cc.cut)
    xc = cc.xc[idx]
    acc = np.zeros(len(idx))
    for a, wa in zip(gx, gw):
        for b, wb in zip(gx, gw):
            acc += 0.25 * wa * wb * cc.ex.u(xc[:, 0] + 0.5 * h * a, xc[:, 1] + 0.5 * h * b)
    out[idx] = acc
    return out


class FV:
    def __init__(self, n):
        self.cc = cc = P137.case(n)
        m = cc.m
        self.ubar = cell_avg(cc)
        D, M = m.operators()
        self.D, self.Msp = sp.csr_matrix(D), sp.csr_matrix(M)
        self.blks, _short = TL.blocks(m)
        self._sol = None

    def flux(self, phi):
        """(M) の流束の形 `Φ(φ)`（107 節と同じ式）。"""
        m = self.cc.m
        inb = np.zeros(m.nF, bool)
        for (_o, _l, dofs, _p) in self.blks:
            inb[dofs] = True
        rest = np.flatnonzero(~inb)
        g = self.D.T @ phi
        Phi = np.zeros(m.nF)
        Phi[rest] = spl.spsolve(self.Msp[rest][:, rest].tocsc(), g[rest])
        diag = self.Msp.diagonal()
        for (_o, _l, dofs, per) in self.blks:
            T = TL.checked_system(len(dofs), m.h, per)[2]
            bb = 1.0 / (T.T @ diag[dofs])
            Phi[dofs] = T @ (bb * (T.T @ g[dofs]))
        return Phi

    def dF(self, phi):
        return self.cc.F + self.flux(phi)                     # F* − F_h(φ)、F_h = −Φ

    def mid_mask(self, edge=EDGE):
        m = self.cc.m
        mk = np.zeros(m.nF, bool)
        for (_o, _l, dofs, per) in self.blks:
            if per:
                mk[dofs] = True
            else:
                mk[dofs[edge:len(dofs) - edge]] = True
        return mk

    def solve(self):
        if self._sol is None:
            cc = self.cc
            self._sol = SB._solve(cc.m, cc.f0, cc.ex, "M")[0][0]
        return self._sol

    def err(self):
        cc = self.cc
        e = self.solve() - self.ubar
        return (e - e[cc.dist > NEAR].mean()) / np.abs(cc.u).max()

    def regs(self):
        cc = self.cc
        e = np.abs(self.err())
        mk = cc.masks()
        return {k: float(e[mk[k]].max()) for k in ("近傍", "内部", "遠")}


_F = {}


def fv(n):
    if n not in _F:
        _F[n] = FV(n)
    return _F[n]


def slope(e1, e2, n1, n2):
    return math.log(e1 / e2) / math.log(n2 / n1)


TOOLS = {
    "K1": {"長さ": "該当しない：静的（N = 80）"},
    "K2": {"長さ": "該当しない：求積（N = 48）"},
    "K3": {"長さ": "該当しない：静的（N = 48・80）"},
    "K4 切り方": {"長さ": "該当しない：静的（N = 144。端から 12 面までの和 ÷ 全体）"},
    "S1 感度": {"長さ": "該当しない：静的（N = 80）"},
    "M0": {"長さ": "該当しない：静的（N = 48・80。印字だけ）"},
}

PRED = {
    "Z0（命題 148-1 の系：恒等式）読みを統一すると、残りは流束の発散の形だけになり、右辺の総和は 0": {
        "線": "102.1 節の問題・(MI)・N = 112：`ρ̄ − D(F* − F_h(ū*))` ≤ 1e-12 × 最大、`Σ右辺 ÷ Σ|右辺|` ≤ 1e-12",
        "見積もり": "右辺 `f0 = D F*`（段 1 の右辺の定義）。`K_T ū* = D Φ(ū*)`（流束の形）。代数",
        "感度": "S1 感度",
        "時刻": "該当しない：静的",
        "退化": "無い",
        "床": 1e2,
        "型": [TY],
        "固定": FIX,
        "軸": {"格子": [112]},
        "最小": {TY: "該当しない：恒等式（道具の行 K3 で N = 48・80 を見る）"},
        "参照": "無い：恒等式の残差（参照の解を使わない）",
        "切り方": "無い：全てのセルで読む（切らない）",
    },
}


def tools():
    ok = {}
    c80 = P137.case(80)
    rv = c80.regs("M")
    e1 = max(abs(rv["遠"] / 6.610e-05 - 1.0), abs(rv["近傍"] / 4.725e-03 - 1.0))
    ok["K1"] = e1 <= 5e-3
    print("(K1) 102 節の問題・N = 80：(M) の [遠]・[近傍] − 102.2 節の値（相対の差の最大）%.1e  %s" % (e1, "当たり" if ok["K1"] else "外れ"))
    c48 = P137.case(48)
    e2 = float(np.abs(cell_avg(c48, 6) - cell_avg(c48, 8)).max())
    ok["K2"] = e2 <= 1e-13
    print("(K2) セルの平均の求積：6 点と 8 点の差の最大（N = 48）%.1e  %s" % (e2, "当たり" if ok["K2"] else "外れ"))
    e3, e3b = 0.0, 0.0
    for n in (48, 80):
        f_ = fv(n)
        cc = f_.cc
        rho = f_.D @ f_.flux(f_.ubar) + cc.f0
        e3 = max(e3, float(np.abs(rho - f_.D @ f_.dF(f_.ubar)).max() / np.abs(rho).max()))
        e3b = max(e3b, abs(float(cc.f0.sum())) / float(np.abs(cc.f0).sum()))
    ok["K3"] = e3 <= 1e-12 and e3b <= 1e-12
    print("(K3) (MI) の残り − `D(F* − F_h(ū*))`（相対。N = 48・80 の最大）%.1e、右辺の総和 ÷ Σ|右辺| %.1e  %s" % (e3, e3b, "当たり" if ok["K3"] else "外れ"))
    f144 = fv(144)
    d = f144.dF(f144.ubar)
    cov = None
    for (o, l, dofs, per) in f144.blks:
        if o == "x" and l == 0 and not per and len(dofs) > 2 * EDGE:
            v = d[dofs]
            cov = float((v[:EDGE].sum() + v[-EDGE:].sum()) / v.sum())
            break
    ok["K4 切り方"] = cov is not None and 0.9 <= cov <= 1.1
    print("(K4 切り方) x の向きの最初の行の塊（N = 144）：端から 12 面まで（両端）の和 ÷ 全ての面の和 %s  %s" % ("%.3f" % cov if cov is not None else "―", "当たり" if ok["K4 切り方"] else "外れ"))
    f80 = fv(80)
    mk = f80.mid_mask()
    fmax = float(np.abs(f80.cc.F).max())
    a = float(np.abs(f80.dF(f80.ubar)[mk]).max() / fmax)
    b = float(np.abs(f80.dF(f80.cc.u)[mk]).max() / fmax)
    ok["S1 感度"] = a <= 1e-4 < b
    print("(S1 感度) 塊の中の面の流束の食い違い ÷ 流束の最大（N = 80）：セルの平均の読み %.1e、点の値の読み %.1e  %s" % (a, b, "当たり" if ok["S1 感度"] else "外れ"))
    m0_print((48, 80))
    ok["M0"] = True
    return ok


def m0_print(ns):
    print("(M0) 102 節の問題：領域ごとの誤差の最大（L∞ ÷ 解の最大）。(MI)＝行列は (M)・右辺は積分・セルの平均と比べる")
    rows = {"MI": [fv(n).regs() for n in ns], "M": [P137.case(n).regs("M") for n in ns], "C0": [P137.case(n).regs("C0") for n in ns]}
    for nm, rr in rows.items():
        print("      (%s) %s" % (nm, "｜".join("[%s] %s%s" % (k, "・".join("%.3e" % r[k] for r in rr), ("（傾き %s）" % "・".join("%.2f" % slope(rr[i][k], rr[i + 1][k], ns[i], ns[i + 1]) for i in range(len(ns) - 1))) if len(ns) > 1 else "") for k in ("近傍", "内部", "遠"))), flush=True)


def main():
    keys = list(PRED)
    f_ = fv(112)
    cc = f_.cc
    rho = f_.D @ f_.flux(f_.ubar) + cc.f0
    a = float(np.abs(rho - f_.D @ f_.dF(f_.ubar)).max() / np.abs(rho).max())
    b = abs(float(cc.f0.sum())) / float(np.abs(cc.f0).sum())
    print("    N = 112：`ρ̄ − D(F* − F_h(ū*))`（相対）%.1e、右辺の総和 ÷ Σ|右辺| %.1e" % (a, b))
    hit = a <= 1e-12 and b <= 1e-12
    print("Z0：読みの統一の恒等式  %s" % ("当たり" if hit else "外れ"))
    return {keys[0]: hit}


if __name__ == "__main__":
    entry12(tools, main, {}, PRED, TOOLS, __file__)
