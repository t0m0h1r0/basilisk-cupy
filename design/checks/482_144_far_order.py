"""#482 順 144（B 7488729843。行：G6）：2 次元で、界面の帯の次数が q の時、界面から離れた純相の内部の次数は、いくつまで取れるか ―― 反例の側の確かめ。#518 の 109 節。門つき（`_template.entry11`）。
**方式（同一性）**：案 A′ の段 1b の形（A の `prototypes/cutcell2d` を呼ぶだけ：切られたセルの帯は 2 次の形で CCD ではない。純相の内部は CCD から導いた作用素＝線ごとの T）。
  **新しい作り・直しは無い**：替えるのは、配置（格子にそろう界面 (1, 0)）と製造解（界面に沿って一様）だけ。
理論（109.1 節）：誤差の表示 `e(x) = −Σ_面 [G_h(x, c⁺) − G_h(x, c⁻)] δF_面 − Σ_セル G_h(x, c) r_mix`（107 節の分解と、`K_T` の一般化逆 `G_h` の対称）。
  離れた所の誤差の主な項は、界面の近くの「流束の食い違いの、界面に直交する向きの平均」が作る、2 重の層の場：その平均が 0 でない限り、**離れた所の次数は、帯（と塊の端）の流束の食い違いの次数で止まる**。
反例の側（この台本）：**格子にそろう界面・界面に沿って一様な解 `u = V(ψ)`、ψ = x**。式は y に依らず、1 次元の式に落ちる（2 次元の式の、特別な場合）。
  この時、離れた所の誤差は、解析では「相ごとに 1 次式」（1 次元の調和な関数）で、**その傾きが `h²` で減れば、「帯が 2 次なら、離れた所も 2 次で止まる例」になる。**
  配置：(1, 0)・位相 1/4・比 10・界面 `x = k + 6.25/16`・`k + 10.25/16`（「−」の相の幅 0.75、距離の最大 0.375）。[遠]＝距離 > 1/8。腕：(M)・(C0)。
道具の行（`--tools`）
  (K1) 既に在る記録の再現：(1, 2)・102 節の製造解・N = 80 で、(M) の [遠]・[近傍] が 102.2 節の値（6.610e-05・4.725e-03）と ±0.5 %（この台本の Case の作りの確かめ）。
  (K2) 一様な解：界面の両側で u と `β∂_n u` が連続（差 ≤ 1e-6）、右辺の式 ＝ 流束の発散の数値の微分（≤ 1e-5）、**解・右辺が y に依らない**（y をずらした差 ≤ 1e-13）。
  (K3) 式が 1 次元に落ちる：(M) の解が y に依らない（同じ x の列の中の、解の最大 − 最小 ÷ 解の最大 ≤ 1e-9。N = 48）。
  (S1 感度) 次数の物差しが 2 次を見る：102 節の問題の (C0) の [遠] の傾き（N = 48 → 80）が [1.6, 2.4]（102.2 節：2.05）。
  (M0) 最小の組（印字。N = 48・80。(1, 0)・一様な解）：(M)・(C0) の [近傍]・[遠] の誤差、[遠] の中の誤差が x の 1 次式である度合い。
見込み：下の PRED。**段 1（このコミット）は、対称からの恒等式 Z0 だけ。** 次数の見込みは、M0 の後に、段 2 で固定する。
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import numpy as np  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry11  # noqa: E402

_spec = importlib.util.spec_from_file_location("p137", os.path.join(_here, "482_137_cond10_new_check.py"))
P137 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P137)
Mo, SB = P137.Mo, P137.SB
NEAR, FAR = P137.NEAR, P137.FAR
TY = "案 A′ の段 1b の形・スカラーの拡散・静的・格子にそろう界面（(1, 0)）・細い帯の配置・界面に沿って一様な製造解"
FIX = {"配置": "(1, 0)・位相 a = 1/4・界面 x = k + 6.25/16・k + 10.25/16（「−」の相の幅 0.75）", "比": "10", "製造解": "u = V(ψ)、ψ = x（V は段 1 と同じ。y に依らない）",
       "右辺": "段 1b と同じ作り", "γ": "1/(2β)（段 1 のまま）", "定数": "[内部]（距離 > 1/16）の平均で引く"}


class ExactUni(Mo.Exact):
    """`u = V(ψ)`（界面に沿って一様）。"""

    def u(self, x, y):
        return self.V(self.g.psi(x, y)) + 0.0 * y

    def flux(self, x, y, beta):
        g = self.g
        W = np.sin(2 * np.pi * g.psi(x, y)) + self.c0 + 0.0 * y
        return W * g.p, W * g.q


def source_uni(g, x, y):
    return (g.p ** 2 + g.q ** 2) * 2 * np.pi * np.cos(2 * np.pi * g.psi(x, y)) + 0.0 * y


class CaseU:
    def __init__(self, n, r=10.0, a=0.25):
        self.n = n
        self.g = Mo.Geo(1, 0, (6 + a) / 16.0, (10 + a) / 16.0, r)
        self.m = Mo.Mesh(n, self.g)
        self.ex = ExactUni(self.g)
        self.F, self.f0 = Mo.exact_fluxes(self.m, self.ex)
        f = self.f0.copy()
        for P, c in enumerate(self.m.cells):
            if not c["cut"]:
                f[P] = float(source_uni(self.g, c["xc"][0], c["xc"][1])) * c["area"]
        self.f = f
        self.xc = self.m.centroids()
        self.u = self.ex.u(self.xc[:, 0], self.xc[:, 1])
        self.dist = self.g.dist(self.xc[:, 0], self.xc[:, 1])
        self.cut = np.array([c["cut"] for c in self.m.cells])
        self.sol = {}

    def solve(self, form):
        if form not in self.sol:
            self.sol[form] = Mo.solve(self.m, self.f0, self.ex) if form == "C0" else SB._solve(self.m, self.f, self.ex, form)[0]
        return self.sol[form]

    def err(self, form):
        e = self.solve(form)[0] - self.u
        return (e - e[self.dist > NEAR].mean()) / np.abs(self.u).max()

    def regs(self, form):
        e = np.abs(self.err(form))
        mk = {"近傍": (~self.cut) & (self.dist <= NEAR), "遠": self.dist > FAR}
        return {k: float(e[v].max()) for k, v in mk.items()}

    def linfit(self, form):
        """[遠] の中の誤差を、x の 1 次式に当てた時の、傾き（÷ 解の最大）と、当てはめの残り ÷ 誤差の幅。"""
        e = self.err(form)
        mk = self.dist > FAR
        x = self.xc[mk, 0]
        x = np.where(x < self.g.xi1, x + 1.0, x)             # 「−」の相の区間をつなぐ（周期）
        A = np.vstack([x, np.ones_like(x)]).T
        co, *_ = np.linalg.lstsq(A, e[mk], rcond=None)
        res = float(np.abs(e[mk] - A @ co).max())
        return float(co[0]), res / max(float(np.ptp(e[mk])), 1e-300)


_C = {}


def caseu(n):
    if n not in _C:
        _C[n] = CaseU(n)
    return _C[n]


def slope(e1, e2, n1, n2):
    return math.log(abs(e1) / abs(e2)) / math.log(n2 / n1)


TOOLS = {
    "K1": {"長さ": "該当しない：静的（N = 80）"},
    "K2": {"長さ": "該当しない：製造解の式（点 200 個）"},
    "K3": {"長さ": "該当しない：静的（N = 48）"},
    "S1 感度": {"長さ": "該当しない：静的（N = 48・80）"},
    "M0": {"長さ": "該当しない：静的（N = 48・80。印字だけ）"},
}

PRED = {
    "Z0（対称からの恒等式）格子にそろう界面・界面に沿って一様な右辺では、(M) の解は y に依らない（式が 1 次元に落ちる）": {
        "線": "(1, 0)・一様な解・(M)・N = 80：同じ x の列の中の、解の最大 − 最小 ÷ 解の最大 ≤ 1e-9",
        "見積もり": "式・格子・界面は、y の向きの 1 セルの並進で変わらず、右辺は y に依らない。解は定数を除いて一意（零空間は定数だけ：74.8 節）なので、解も並進で変わらない",
        "感度": "S1 感度",
        "時刻": "該当しない：静的",
        "退化": "無い",
        "床": 1e2,
        "型": [TY],
        "固定": FIX,
        "軸": {"格子": [80]},
        "最小": {TY: "該当しない：対称からの恒等式（道具の行 K3 で N = 48 を見る）"},
        "参照": "無い：解そのものの、列の中のばらつき（参照の解を使わない）",
    },
}


def tools():
    ok = {}
    c80 = P137.case(80)
    rv = c80.regs("M")
    e1 = max(abs(rv["遠"] / 6.610e-05 - 1.0), abs(rv["近傍"] / 4.725e-03 - 1.0))
    ok["K1"] = e1 <= 5e-3
    print("(K1) (1, 2)・102 節の問題・N = 80：(M) の [遠]・[近傍] − 102.2 節の値（相対の差の最大）%.1e  %s" % (e1, "当たり" if ok["K1"] else "外れ"))
    cu = caseu(48)
    g, ex = cu.g, cu.ex
    rng = np.random.default_rng(1)
    e2 = 0.0
    for lev in (g.xi0, g.xi1):
        y0 = rng.uniform(0, 1, 50)
        ep = 1e-9
        fa, fb = ex.flux(lev - ep + 0 * y0, y0, 1.0), ex.flux(lev + ep + 0 * y0, y0, 1.0)
        e2 = max(e2, float(np.abs(ex.u(lev - ep + 0 * y0, y0) - ex.u(lev + ep + 0 * y0, y0)).max()), float(np.abs(fa[0] - fb[0]).max()))
    x, y = rng.uniform(0, 1, 200), rng.uniform(0, 1, 200)
    keep = g.dist(x, y) > 0.01
    x, y = x[keep], y[keep]
    d = 1e-4
    div = (ex.flux(x + d, y, 1.0)[0] - ex.flux(x - d, y, 1.0)[0] + ex.flux(x, y + d, 1.0)[1] - ex.flux(x, y - d, 1.0)[1]) / (2 * d)
    sv = source_uni(g, x, y)
    e2b = float(np.abs(div - sv).max() / np.abs(sv).max())
    e2c = max(float(np.abs(ex.u(x, y) - ex.u(x, y + 0.3)).max()), float(np.abs(source_uni(g, x, y) - source_uni(g, x, y + 0.3)).max()))
    ok["K2"] = e2 <= 1e-6 and e2b <= 1e-5 and e2c <= 1e-13
    print("(K2) 一様な解：界面の両側の u・`β∂_n u` の差 %.1e、右辺の式 − 流束の発散の数値の微分（相対）%.1e、y をずらした差 %.1e  %s" % (e2, e2b, e2c, "当たり" if ok["K2"] else "外れ"))
    phi = cu.solve("M")[0]
    xr = np.round(cu.xc[:, 0] * 1e9).astype(np.int64)
    spread = 0.0
    for v in np.unique(xr):
        col = phi[xr == v]
        spread = max(spread, float(col.max() - col.min()))
    e3 = spread / float(np.abs(cu.u).max())
    ok["K3"] = e3 <= 1e-9
    print("(K3) (M) の解は y に依らない：同じ x の列の中の、解の最大 − 最小 ÷ 解の最大（N = 48）%.1e  %s" % (e3, "当たり" if ok["K3"] else "外れ"))
    s1 = slope(P137.case(48).regs("C0")["遠"], c80.regs("C0")["遠"], 48, 80)
    ok["S1 感度"] = 1.6 <= s1 <= 2.4
    print("(S1 感度) 102 節の問題の (C0) の [遠] の傾き（N = 48 → 80）%.2f  %s" % (s1, "当たり" if ok["S1 感度"] else "外れ"))
    m0_print((48, 80))
    ok["M0"] = True
    return ok


def m0_print(ns):
    print("(M0) (1, 0)・界面に沿って一様な解：領域ごとの誤差の最大（L∞ ÷ 解の最大）と、[遠] の中の誤差の 1 次式への当てはめ")
    for form in ("M", "C0"):
        rr = [caseu(n).regs(form) for n in ns]
        lf = [caseu(n).linfit(form) for n in ns]
        print("      (%s) %s｜[遠] の誤差の、x についての傾き %s（格子への傾き %s）｜1 次式からの外れ ÷ 誤差の幅 %s" % (
            form, "｜".join("[%s] %s（傾き %s）" % (k, "・".join("%.3e" % r[k] for r in rr), "・".join("%.2f" % slope(rr[i][k], rr[i + 1][k], ns[i], ns[i + 1]) for i in range(len(ns) - 1))) for k in ("近傍", "遠")),
            "・".join("%+.3e" % v[0] for v in lf), "・".join("%.2f" % slope(lf[i][0], lf[i + 1][0], ns[i], ns[i + 1]) for i in range(len(ns) - 1)), "・".join("%.2e" % v[1] for v in lf)), flush=True)


def ycheck(n):
    cu = caseu(n)
    phi = cu.solve("M")[0]
    xr = np.round(cu.xc[:, 0] * 1e9).astype(np.int64)
    spread = 0.0
    for v in np.unique(xr):
        col = phi[xr == v]
        spread = max(spread, float(col.max() - col.min()))
    return spread / float(np.abs(cu.u).max())


def main():
    keys = list(PRED)
    v = ycheck(80)
    print("    N = 80：同じ x の列の中の、解の最大 − 最小 ÷ 解の最大 %.1e" % v)
    print("Z0：解は y に依らない  %s" % ("当たり" if v <= 1e-9 else "外れ"))
    return {keys[0]: v <= 1e-9}


def measure_far():
    """測るだけ（見込みは置いていない：M0〔N = 48・80〕は層が [遠] に掛かっていて、次数を置けない）。同じ位相の格子（N = 16q、q = 5・9・13・17：`6.25q` の小数部が同じ）で、
    (1, 0)・一様な解の、(M)・(C0) の [遠] の誤差と、[遠] の奥（距離 > 1/4）の誤差、誤差の x についての傾き。"""
    ns = (80, 144, 208, 272)
    for form in ("M", "C0"):
        far, deep, lf = [], [], []
        for n in ns:
            cu = caseu(n)
            e = np.abs(cu.err(form))
            far.append(float(e[cu.dist > FAR].max()))
            deep.append(float(e[cu.dist > 0.25].max()))
            lf.append(cu.linfit(form))
            print("    (%s) N = %d：[遠] %.3e｜距離 > 1/4 %.3e｜[遠] の誤差の x についての傾き %+.3e｜1 次式からの外れ ÷ 誤差の幅 %.2e" % (form, n, far[-1], deep[-1], lf[-1][0], lf[-1][1]), flush=True)
        sl = lambda v: "・".join("%.2f" % slope(v[i], v[i + 1], ns[i], ns[i + 1]) for i in range(len(ns) - 1))   # noqa: E731
        print("    (%s) 格子への傾き：[遠] %s｜距離 > 1/4 %s｜x についての傾き %s" % (form, sl(far), sl(deep), sl([v[0] for v in lf])), flush=True)


if __name__ == "__main__":
    entry11(tools, main, {"far": measure_far}, PRED, TOOLS, __file__)
