"""#482 順 145（B 7488954535。行：G6）：107 節の成分の読みを、**格子にそろう例 1 つに限って**行う ―― 離れた所の 2 次の元は、帯の面か、塊の端の面か、両方か。#518 の 110 節。門つき（`_template.entry11`）。
**方式（同一性）**：109 節と同じ例（A の `prototypes/cutcell2d` を呼ぶだけ：切られたセルの帯は 2 次の形で CCD ではない。純相の内部は CCD から導いた作用素＝線ごとの T。(1, 0)・位相 1/4・比 10・界面に沿って一様な解）。
  **新しい作り・直し・高次の帯の式・パラメータの探しは無い。D の最小の組での模型の読みで、A の正式の本の結果ではない。段 1b・#598 の記録は読んでいない。**
読む量（**このコミットで固定。成分を 1 度も読む前**）
  成分 X ∈ {帯・短・端・中・混}（107 節：帯の面／T = I の短い塊の面／塊の端〔端から 6 面以内〕／塊の中／源項）ごとに、`K_T e_X = −（成分の右辺）` を解き、
  **[遠]（距離 > 1/8）の中の誤差を x の 1 次式に当てた時の、x についての傾き `s_X`**（定数の取り方に依らない。109.2 節で、全体の誤差は x の 1 次式に近づく事を見た：その傾きが、離れた所の 2 次の成分の大きさ）。
  和は恒等式で `Σ_X s_X = s_全体`。**分け前 `a = s_帯/s_全体`、`b = s_端/s_全体`、ほかの 3 つ（短・中・混）の分け前の絶対値の最大 `c`。**
読みの表（**固定。結果を見て変えない**。格子ごとの語を先に作り、同じ位相の格子の細かい方の 2 つ〔N = 144・208〕で同じ語の時だけ、その語を取る）
  | 順 | 条件 | 語 |
  | 0 | 道具の行（107 節の恒等式・和 ＝ 全体・109 節の値の再現）が 1 つでも外れ、または、全体の傾き `s_全体` の格子への傾き（144 → 208）が [1.6, 2.4] の外 | 読まない |
  | 1 | `|a − 1| ≤ 0.3` かつ `|b| ≤ 0.3` かつ `c ≤ 0.3` | **帯が元** |
  | 2 | `|b − 1| ≤ 0.3` かつ `|a| ≤ 0.3` かつ `c ≤ 0.3` | **端が元** |
  | 3 | `|a| > 0.3` かつ `|b| > 0.3` かつ `c ≤ 0.3`（打ち消しを含む：その時は「成分が全体より大きい」と添える） | **両方** |
  | 4 | それ以外（短・中・混のどれかの分け前が 0.3 を超える、2 つの格子で語が違う、など） | **読めない** |
分解の規則への依り方（B の求め：1 行）：測るだけの行 `rules` で、(i) 決め事 2 を替えた規則 B（縁の面の「厳密な流束」を、点の値の型に。食い違いは、切られたセルの側の源項になる）、(ii) 塊の端の取り方を 3 面・12 面に、の時の語。
  決め事 1（塊の面は点の値の型）は、替えると成り立たない（107 節の S1）ので、替えない。
道具の行（`--tools`。**成分の値は印字しない**）
  (K1) 109 節の値の再現（N = 80）：全体の [遠] 2.338e-05・x についての傾き +2.589e-05 と ±0.5 %。
  (K2) 107 節の恒等式（N = 80。規則 A・B）：分解の残差 ≤ 1e-12、流束の成分の右辺の総和 ≤ 1e-12、源項は、規則 A では切られたセルで・規則 B では切られていないセルで ≤ 1e-9（塊の縁でないセルは、どちらも ≤ 1e-6）。
  (K3) 和 ＝ 全体（N = 80）：`Σ_X s_X − s_全体` ≤ 1e-6 × `|s_全体|`、成分の誤差の和 − 全体の誤差 ≤ 1e-7。
  (S1 感度) 読みの関数の既知の答え：分け前 (1, 0, 0) → 帯が元、(0, 1, 0) → 端が元、(0.6, 0.4, 0) → 両方、(1.8, −0.8, 0) → 両方、(0.5, 0.1, 0.4) → 読めない、(1.2, 0.1, 0.35) → 読めない。
見込み：下の PRED。Z0（恒等式）と、**P1（109 節に書いた D の見込み：この例の 2 次の元は、帯の側）**。P1 の元は、1 次元の形 (d) の結果（70 節：塊の端の閉じ方の分は、離れた所へ `h⁵` でしか入らない）で、
  案 A′ の帯は形 (d) とは別の式なので、**外れうる**（最小の組からの見込みではない）。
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
from _template import entry11  # noqa: E402


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_here, fn))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P144 = _load("p144", "482_144_far_order.py")
P137 = P144.P137
SB, TL = P137.SB, P137.TL
NEAR, FAR = P144.NEAR, P144.FAR
PARTS = ("帯", "短", "端", "中", "混")
SER = (1.0, -1.0 / 24, 7.0 / 5760, -31.0 / 967680)
TY = P144.TY
FIX = dict(P144.FIX, 腕="(M)", 塊の端="端から 6 面以内", 分解の規則="107 節の決め事 1・2（規則 A）", 読む量="[遠] の中の誤差の、x についての傾き")
LIM = 0.3


def word(a, b, c):
    """読みの表の 1〜4（格子 1 つ）。"""
    if abs(a - 1.0) <= LIM and abs(b) <= LIM and c <= LIM:
        return "帯が元"
    if abs(b - 1.0) <= LIM and abs(a) <= LIM and c <= LIM:
        return "端が元"
    if abs(a) > LIM and abs(b) > LIM and c <= LIM:
        return "両方"
    return "読めない"


def dn_uni(ex, x, y, beta, n):
    """`∂_x^n u`、`u = V(x)`（(1, 0)・界面に沿って一様）。n ≥ 1。"""
    s = ex.g.psi(x, y)
    return ((2 * np.pi) ** (n - 1) * np.sin(2 * np.pi * s + (n - 1) * np.pi / 2) + (ex.c0 if n == 1 else 0.0)) / beta + 0.0 * y


class Split:
    def __init__(self, cu, edge=6, rule="A"):
        self.cu, m = cu, cu.m
        h = m.h
        D, M = m.operators()
        self.D, M = sp.csr_matrix(D), sp.csr_matrix(M)
        blks, _short = TL.blocks(m)
        inb = np.zeros(m.nF, bool)
        cat = np.full(m.nF, "帯", dtype=object)
        cutdof = np.zeros(m.nF, bool)
        uncdof = np.zeros(m.nF, bool)
        for c in m.cells:
            for d in c["edges"]:
                (cutdof if c["cut"] else uncdof)[d[0]] = True
        cat[~cutdof] = "短"
        for (_o, _l, dofs, per) in blks:
            inb[dofs] = True
            for i, d in enumerate(dofs):
                cat[d] = "中" if (per or (edge <= i < len(dofs) - edge)) else "端"
        self.cat = cat
        rest = np.flatnonzero(~inb)
        g = self.D.T @ cu.u
        Phi = np.zeros(m.nF)
        Phi[rest] = spl.spsolve(M[rest][:, rest].tocsc(), g[rest])
        diag = M.diagonal()
        for (_o, _l, dofs, per) in blks:
            T = TL.checked_system(len(dofs), h, per)[2]
            bb = 1.0 / (T.T @ diag[dofs])
            Phi[dofs] = T @ (bb * (T.T @ g[dofs]))
        Fref = cu.F.copy()
        point = (~cutdof) | (cutdof & uncdof if rule == "B" else np.zeros(m.nF, bool))   # 規則 B：縁の面も点の値の型
        idx = np.flatnonzero(point)
        seg = [m.dof_seg[d] for d in idx]
        ax = np.array([s_[0][0] for s_ in seg])
        ay = np.array([s_[0][1] for s_ in seg])
        bx = np.array([s_[1][0] for s_ in seg])
        by = np.array([s_[1][1] for s_ in seg])
        ov = np.array([s_[2] for s_ in seg])
        vert = np.abs(ax - bx) < 1e-12
        xm, ym = 0.5 * (ax + bx), 0.5 * (ay + by)
        # 縁の面の中点は、界面から h の何分の 1 か離れている：相は、切られていない側のセルの相（面の中点の相）
        beta = P137.beta_of(cu.g, cu.g.psi(xm, ym))
        G = np.zeros(len(idx))
        for t, co in enumerate(SER):
            G += co * h ** (2 * t) * np.where(vert, dn_uni(cu.ex, xm, ym, beta, 2 * t + 1), 0.0)   # y の向きの面：u は y に依らないので 0
        sgn = np.where(vert, ov[:, 0], ov[:, 1])
        assert np.all(np.abs(np.abs(sgn) - 1.0) < 1e-12)
        Fref[idx] = sgn * h * beta * G
        self.edge_dofs = cutdof & uncdof
        self.dF = Fref + Phi
        self.rho = self.D @ Phi + cu.f
        self.rmix = cu.f - self.D @ Fref
        self.comp = {k: self.D @ np.where(cat == k, self.dF, 0.0) for k in ("帯", "短", "端", "中")}
        self.comp["混"] = self.rmix
        self.area = np.array([c["area"] for c in m.cells])
        self.smax = float(np.abs(cu.f / self.area).max())
        self._err = None

    def identities(self):
        cu = self.cu
        sc = float(np.abs(self.rho).max())
        sabs = float(np.abs(cu.f).sum())
        em = P137.Case.edge_mask(cu)
        rel = np.abs(self.rmix) / self.area / self.smax
        return {"分解": float(np.abs(self.rho - sum(self.comp.values())).max() / sc),
                "流束の総和": max(abs(float(self.comp[k].sum())) for k in ("帯", "短", "端", "中")) / sabs,
                "源項：切られたセル": float(rel[cu.cut].max()), "源項：縁の切られていないセル": float(rel[(~cu.cut) & em].max()),
                "源項：ほか": float(rel[(~cu.cut) & (~em)].max())}

    def errors(self):
        if self._err is None:
            cu = self.cu
            self._err = {k: SB._solve(cu.m, v, None, "M")[0][0] / np.abs(cu.u).max() for k, v in self.comp.items()}
        return self._err


def xslope(cu, e):
    mk = cu.dist > FAR
    x = cu.xc[mk, 0]
    x = np.where(x < cu.g.xi1, x + 1.0, x)
    A = np.vstack([x, np.ones_like(x)]).T
    return float(np.linalg.lstsq(A, e[mk], rcond=None)[0][0])


_S = {}


def split(n, edge=6, rule="A"):
    key = (n, edge, rule)
    if key not in _S:
        _S[key] = Split(P144.caseu(n), edge, rule)
    return _S[key]


def shares(n, edge=6, rule="A"):
    """返す：(成分ごとの傾き, 全体の傾き, a, b, c)。"""
    S = split(n, edge, rule)
    cu = S.cu
    sl = {k: xslope(cu, v) for k, v in S.errors().items()}
    tot = xslope(cu, cu.err("M"))
    return sl, tot, sl["帯"] / tot, sl["端"] / tot, max(abs(sl[k] / tot) for k in ("短", "中", "混"))


def slope(e1, e2, n1, n2):
    return math.log(abs(e1) / abs(e2)) / math.log(n2 / n1)


def reading(ns, edge=6, rule="A", tag="", show=True):
    """格子ごとの語と、細かい方の 2 つでの語。返す：(語, 格子ごとの語, 全体の傾きの、格子への傾き)。"""
    rows = {n: shares(n, edge, rule) for n in ns}
    if show:
        for n in ns:
            sl, tot, a, b, c = rows[n]
            print("%sN = %3d：`s_X`（帯・短・端・中・混）%s｜全体 %+.3e｜分け前 a（帯）%+.3f・b（端）%+.3f・ほかの最大 c %.3f｜語：%s" % (
                tag, n, "・".join("%+.3e" % sl[k] for k in PARTS), tot, a, b, c, word(a, b, c)), flush=True)
    ws = {n: word(*rows[n][2:]) for n in ns}
    n1, n2 = ns[-2], ns[-1]
    st = slope(rows[n1][1], rows[n2][1], n1, n2)
    if not (1.6 <= st <= 2.4):
        w = "読まない"
    elif ws[n1] == ws[n2]:
        w = ws[n1]
        if w == "両方" and (abs(rows[n2][2]) + abs(rows[n2][3]) > 2.0):
            w += "（打ち消しを含む：成分が全体より大きい）"
    else:
        w = "読めない"
    return w, ws, st


NS = (80, 144, 208)
TOOLS = {
    "K1": {"長さ": "該当しない：静的（N = 80）"},
    "K2": {"長さ": "該当しない：静的（N = 80）"},
    "K3": {"長さ": "該当しない：静的（N = 80）"},
    "S1 感度": {"長さ": "該当しない：読みの関数の既知の答え"},
}

PRED = {
    "Z0（恒等式）成分ごとの傾きの和は、全体の傾きに等しい": {
        "線": "(1, 0)・一様な解・(M)・規則 A・N = 144・208：`|Σ_X s_X − s_全体| ≤ 1e-6 × |s_全体|`",
        "見積もり": "`K_T e = −ρ` の線形と、1 次式への当てはめの線形",
        "感度": "S1 感度",
        "時刻": "該当しない：静的",
        "退化": "無い",
        "床": 1e2,
        "型": [TY],
        "固定": FIX,
        "軸": {"格子": [144, 208]},
        "最小": {TY: "該当しない：恒等式（道具の行 K3 で N = 80 を見る）"},
        "参照": "無い：恒等式の残差（参照の解を使わない）",
    },
    "P1（109 節に書いた D の見込み。成分を読む前に固定）格子にそろう例の、離れた所の 2 次の元は、帯の側：読みの表の語は「帯が元」": {
        "線": "(1, 0)・一様な解・(M)・規則 A・塊の端 6 面：同じ位相の格子 N = 144・208 の両方で、読みの表の語が「帯が元」（`|a − 1| ≤ 0.3`・`|b| ≤ 0.3`・`c ≤ 0.3`）",
        "見積もり": "1 次元の形 (d) では、内部の誤差は界面の解の跳びの離散の誤り J で決まり、塊の端の閉じ方の分は J に `h⁵` でしか入らない（70 節の (仮)：数は合う）。この例は 1 次元に落ち、線ごとの T・閉じ方は同じ。**帯の式は形 (d) と別なので、外れうる**",
        "感度": "S1 感度",
        "時刻": "該当しない：静的",
        "退化": "全体の傾きの、格子への傾き（144 → 208）が [1.6, 2.4] の外なら、読まない（外れに数える）",
        "床": 1e2,
        "型": [TY],
        "固定": FIX,
        "軸": {"格子": [144, 208]},
        "最小": {TY: "該当しない：最小の組からの見込みではない（1 次元の既に在る結果からの見込み。成分は、B の決めで、読みの形を固定するまで 1 度も読んでいない）"},
        "参照": "無い：成分どうしの比（参照の解を使わない）",
    },
}


def tools():
    ok = {}
    cu = P144.caseu(80)
    e = np.abs(cu.err("M"))
    far, st = float(e[cu.dist > FAR].max()), xslope(cu, cu.err("M"))
    e1 = max(abs(far / 2.338e-05 - 1.0), abs(st / 2.589e-05 - 1.0))
    ok["K1"] = e1 <= 5e-3
    print("(K1) 109 節の値の再現（N = 80）：全体の [遠]・x についての傾き − 記録（相対の差の最大）%.1e  %s" % (e1, "当たり" if ok["K1"] else "外れ"))
    ia, ib = split(80, 6, "A").identities(), split(80, 6, "B").identities()
    ok["K2"] = (max(ia["分解"], ib["分解"]) <= 1e-12 and max(ia["流束の総和"], ib["流束の総和"]) <= 1e-12 and ia["源項：切られたセル"] <= 1e-9
                and ib["源項：縁の切られていないセル"] <= 1e-6 and max(ia["源項：ほか"], ib["源項：ほか"]) <= 1e-6)
    print("(K2) 107 節の恒等式（N = 80）：分解 %.1e・%.1e、流束の成分の右辺の総和 %.1e・%.1e（規則 A・B）。源項：規則 A の切られたセル %.1e、規則 B の縁の切られていないセル %.1e、塊の縁でないセル %.1e・%.1e  %s" % (
        ia["分解"], ib["分解"], ia["流束の総和"], ib["流束の総和"], ia["源項：切られたセル"], ib["源項：縁の切られていないセル"], ia["源項：ほか"], ib["源項：ほか"], "当たり" if ok["K2"] else "外れ"))
    S = split(80)
    sl = {k: xslope(cu, v) for k, v in S.errors().items()}
    e3 = abs(sum(sl.values()) - st) / abs(st)
    tot = sum(S.errors().values())
    e3b = float(np.abs((tot - tot[cu.dist > NEAR].mean()) - cu.err("M")).max())
    ok["K3"] = e3 <= 1e-6 and e3b <= 1e-7
    print("(K3) 和 ＝ 全体（N = 80）：`|Σ s_X − s_全体| ÷ |s_全体|` %.1e、成分の誤差の和 − 全体の誤差 %.1e  %s" % (e3, e3b, "当たり" if ok["K3"] else "外れ"))
    known = (((1.0, 0.0, 0.0), "帯が元"), ((0.0, 1.0, 0.0), "端が元"), ((0.6, 0.4, 0.0), "両方"), ((1.8, -0.8, 0.0), "両方"), ((0.5, 0.1, 0.4), "読めない"), ((1.2, 0.1, 0.35), "読めない"))
    ok["S1 感度"] = all(word(*k) == w for k, w in known)
    print("(S1 感度) 読みの関数の既知の答え 6 つ：%s  %s" % ("・".join(word(*k) for k, _w in known), "当たり" if ok["S1 感度"] else "外れ"))
    return ok


def main():
    keys = list(PRED)
    res = {}
    w, ws, st = reading(NS, tag="    ")
    z = max(abs(sum(shares(n)[0].values()) - shares(n)[1]) / abs(shares(n)[1]) for n in (144, 208))
    res[keys[0]] = z <= 1e-6
    print("Z0：`|Σ s_X − s_全体| ÷ |s_全体|` の最大（N = 144・208）%.1e  %s" % (z, "当たり" if res[keys[0]] else "外れ"))
    print("    全体の傾きの、格子への傾き（144 → 208）%.2f｜格子ごとの語：%s" % (st, "・".join("N = %d：%s" % (n, ws[n]) for n in NS)))
    print("**読みの表での語（規則 A・塊の端 6 面・N = 144・208）：%s**" % w)
    res[keys[1]] = (w == "帯が元")
    print("P1：語は「帯が元」  %s" % ("当たり" if res[keys[1]] else "外れ"))
    return res


def measure_rules():
    """測るだけ：分解の規則への依り方。規則 B（縁の面を点の値の型に）、塊の端の取り方 3 面・12 面。N = 144・208。"""
    for tag, edge, rule in (("規則 B（縁の面の厳密な流束を、点の値の型に）", 6, "B"), ("塊の端 ＝ 端から 3 面", 3, "A"), ("塊の端 ＝ 端から 12 面", 12, "A")):
        w, ws, st = reading((144, 208), edge, rule, tag="    [%s] " % tag)
        print("    [%s] 語：%s" % (tag, w), flush=True)


def measure_n272():
    """測るだけ：同じ位相の、もう 1 つ細かい格子（N = 272）での分け前（規則 A・塊の端 6 面）。"""
    reading((208, 272), tag="    ")


def measure_seq():
    """測るだけ（道具の診断：「読めない」の後。塊の端の取り方が、閉じ方の食い違いを覆っているか）：x の向きの最初の行の塊について、
    流束の食い違い `δF ÷ max|F*|` の、端からの並び（12 面）と、端から k 面までの和 ÷ 塊の全ての面の和（k = 3・6・12）。N = 144。"""
    S = split(144)
    cu = S.cu
    fmax = float(np.abs(cu.F).max())
    blks, _short = TL.blocks(cu.m)
    for (o, l, dofs, per) in blks:
        if o == "x" and l == 0:
            d = S.dF[dofs] / fmax
            tot = float(d.sum())
            print("    塊（面 %d 個）：端からの並び %s｜隣との比 %s" % (len(dofs), "・".join("%+.2e" % v for v in d[:12]), "・".join("%+.2f" % (d[i + 1] / d[i]) for i in range(4, 11))))
            print("      反対の端からの並び %s" % "・".join("%+.2e" % v for v in d[::-1][:12]))
            print("      端から k 面までの和（両端）÷ 全ての面の和：%s（全ての面の和 %+.3e）" % ("・".join("k = %d：%+.2f" % (k, (d[:k].sum() + d[-k:].sum()) / tot) for k in (3, 6, 12)), tot), flush=True)


if __name__ == "__main__":
    entry11(tools, main, {"rules": measure_rules, "n272": measure_n272, "seq": measure_seq}, PRED, TOOLS, __file__)
