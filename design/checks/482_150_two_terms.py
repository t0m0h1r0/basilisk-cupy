"""#482 順 150（B 7505277191・決め 7505680997。行：G6。道 P の 3 項目目）：定理 150-1 の 2 つの項を、別々に測る。#518 の 115 節。門つき（`_template.entry12`）。
**方式（同一性）**：案 A′ の段 1b の形（A の `prototypes/cutcell2d`：切られたセルの帯は 2 次の形で、CCD ではなく、CCD から導いた作用素でもない。純相の内部は CCD から導いた作用素＝線ごとの `T = I − (h²/24)D₂`）を、
  113 節の段 1 の読み（腕 (MI)：行列は (M) のまま・右辺は積分・値はセルの平均と比べる）で。方式は変えない（読みの台本）。
**測る物**：定理 150-1 の証明の代数は、Green 関数の所を、任意の厳密解 w に替えても成り立つ：`F_h(w)ᵀδ(u) = F*(w)ᵀδ(u) − E(w)ᵀ M E(u)`。
  連続の Green 関数の式は手元に無いので、**w = u（同じ製造解）の型**で測る：`−f̄ᵀe = F_h(u)ᵀδ(u) = T1 + T2`、`T1 := F*ᵀδ`（質量の行列の、求積の側の項）、`T2 := −EᵀME ≤ 0`（流束の誤差の側の項）。
  `δ = M F* + Dᵀû`（流束の関係の食い違い）、`E = F_h − F*`（流束の誤差）、M＝連立の質量の行列（塊は `(T diag(b) Tᵀ)⁻¹`、ほかは `M_P` の和）。**面で切らない：全ての面の和**。
  **この型で分かる事**：2 つの項の大きさと次数（T2 の層の分は、115.2 節の数え方では `h³`）。**分からない事**：離れた 1 点の誤差そのものの分け（Green 関数の型）。
問題 2 つ：(斜め) 102 節の問題（(1, 2)・細い「+」の相・比 10）。(線) 114 節の、1 本の線に落とした問題（腕 (MI)・(MW)。台本 `482_149` の `Line`）。
道具の行（`--tools`）
  (K1) 約束の確かめ（斜め・N = 48）：`D F* − f̄`、解いた流束の `D E`（÷ 右辺の最大）が小さい。台本の流束 `−Φ(φ)` と、A の解きが返す流束の差（相対）≤ 1e-8。
  (K2) 質量の行列の掛け算の確かめ：乱数 x について `M Φ(x) − Dᵀx`（相対）≤ 1e-10（斜め・N = 48、線・N = 80）。
  (S1 感度) 恒等式の物差しが、解でない物を見る：φ を 1e-3（相対）だけ乱すと、`|F_hᵀδ + f̄ᵀe| ÷ |T1|` が 1e-4 を超える。
  (M0) 最小の組（印字。斜め・N = 48）：T1・T2（÷ `F*ᵀMF*`）。
  (K3)(K4)(M1) 道 ア の候補の型（123 節）：腕 (MK)＝(MI) + 界面の面の行に、既知の右辺の項 `r = (h²/12)[f/β]`。(K3) 線：流束の定数の誤差が、既知の項を入れた定理 149-1 の式に一致。(K4) 斜め：`F*ᵀr` が、121.2 節の式の値と ±3 %（r の向き・単位の確かめ）。(M1) 最小の組（印字）。
  (K6) 頂点を回る和の物差し（124 節）：1 次式では 0、1 つの面にだけ 1 を置くと 1。
  (S2 感度) 既知の項の符号を逆にすると、離れた所の誤差が増える。(K5 切り方) [遠] の境（1/8・5/32）に、比が依らない。
見込み：下の PRED（**Z0・X1 は恒等式。L1・O1 は、段 2：最小の組 M1 の後に固定した、道 ア の候補の型の見込み**。Z0＝w = u の型の代数。X1＝線では、T2 がモーメントの積）。**次数の見込みは置かない**（115.2 節の `h³` は数え方で、式からの堅い行ではない：測るだけの行で見る）。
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
from _template import entry12  # noqa: E402


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_here, fn))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P148 = _load("p148", "482_148_fv_reading.py")
P149 = _load("p149", "482_149_block_end_weights.py")
TL, SB = P148.TL, P148.SB
TY2, TY1 = P148.TY, P149.TY
FIX = {**{"斜め・" + k: v for k, v in P148.FIX.items()}, **{"線・" + k: v for k, v in P149.FIX.items()}, "型": "w = u（同じ製造解）", "和": "全ての面（切らない）"}


class Ob:
    """斜めの問題（102 節）・腕 (MI)。"""

    def __init__(self, n):
        self.fv = fv = P148.fv(n)
        cc, m = fv.cc, fv.cc.m
        self.n, self.cc = n, cc
        inb = np.zeros(m.nF, bool)
        self.blk = []
        diag = fv.Msp.diagonal()
        for (_o, _l, dofs, per) in fv.blks:
            inb[dofs] = True
            T = TL.checked_system(len(dofs), m.h, per)[2]
            bb = 1.0 / (T.T @ diag[dofs])
            self.blk.append((np.asarray(dofs), (T * bb[None, :]) @ T.T))          # M_塊⁻¹ = T diag(b) Tᵀ
        self.rest = np.flatnonzero(~inb)
        self.Mrr = fv.Msp[self.rest][:, self.rest].tocsr()
        self._r = None

    def Mapply(self, x):
        y = np.zeros_like(x)
        y[self.rest] = self.Mrr @ x[self.rest]
        for dofs, Minv in self.blk:
            y[dofs] = np.linalg.solve(Minv, x[dofs])
        return y

    def raw(self):
        if self._r is None:
            cc = self.cc
            self._r = SB._solve(cc.m, cc.f0, cc.ex, "M")[0]
        return self._r

    def parts(self, phi=None):
        fv, cc = self.fv, self.cc
        if phi is None:
            phi = self.raw()[0]
        Fs = cc.F
        Fh = -fv.flux(phi)
        E = Fh - Fs
        uhat = fv.ubar
        delta = self.Mapply(Fs) + fv.D.T @ uhat
        en = float(Fs @ self.Mapply(Fs))
        return {"T1": float(Fs @ delta) / en, "T2": float(E @ delta) / en, "T2b": -float(E @ self.Mapply(E)) / en,
                "tot": float(Fh @ delta) / en, "lhs": -float(cc.f0 @ (phi - uhat)) / en, "E": E, "Fh": Fh, "en": en}


class Ln:
    """1 本の線に落とした問題（114 節）。腕 (MI)・(MW)。"""

    def __init__(self, n, arm):
        self.ln = ln = P149.line(n, arm)
        self.Mrr = ln.M[np.ix_(ln.rest, ln.rest)]
        self.blk = [(np.asarray(r), (T * b[None, :]) @ T.T) for r, T, b in zip(ln.blocks, ln.T, ln.b)]

    def Mapply(self, x):
        ln = self.ln
        y = np.zeros_like(x)
        y[ln.rest] = self.Mrr @ x[ln.rest]
        for r, Minv in self.blk:
            y[r] = np.linalg.solve(Minv, x[r])
        return y

    def parts(self):
        ln = self.ln
        phi = ln.solve()
        Fs = ln.Fs
        Fh = -ln.flux(phi)
        E = Fh - Fs
        uhat = np.where(ln.cut, ln.upt, ln.ubar)
        delta = self.Mapply(Fs) + ln.D.T @ uhat
        one = np.ones_like(Fs)
        m11 = float(one @ self.Mapply(one))
        en = float(Fs @ self.Mapply(Fs))
        return {"T1": float(Fs @ delta) / en, "T2": float(E @ delta) / en, "T2b": -float(E @ self.Mapply(E)) / en,
                "tot": float(Fh @ delta) / en, "lhs": -float(ln.f @ (phi - uhat)) / en,
                "c_rms": math.sqrt(float(E @ self.Mapply(E)) / m11), "c_th": abs(float(delta.sum())) / m11, "en": en}


def lead_formula(n, p, q, xi0, xi1, r, c0, g2):
    """121.2 節の式（道 X の順 155）：本来の読みの点で 1 次式に厳密な、対称な質量の行列なら、`F*(w)ᵀδ(u)` の主な項は、行列のほかの成分に依らず
    `(h²/12) ∫_Γ (J_w·n) [f_u/β] ds`。w = u・製造解 `u = V(ψ)G(w)`（`βV′ = sin 2πψ + c0`）では、
    `(h²/12)(p² + q²)² 2π ⟨G²⟩ (1 − 1/r) [cos(2πξ₀)(sin(2πξ₀) + c0) − cos(2πξ₁)(sin(2πξ₁) + c0)]`。"""
    k = lambda xi: math.cos(2 * math.pi * xi) * (math.sin(2 * math.pi * xi) + c0)          # noqa: E731
    return (1.0 / n) ** 2 / 12.0 * (p * p + q * q) ** 2 * 2 * math.pi * g2 * (1.0 - 1.0 / r) * (k(xi0) - k(xi1))


class ObK:
    """斜めの問題・腕 (MK)＝(MI) + 界面の面の行に、既知の右辺の項 `r = (h²/12)[f/β]`（123 節：道 ア の候補の型。行列・読みは (MI) のまま）。
    `M F + Dᵀφ = r`、`D F = f̄` は、右辺を `f̄ − D M⁻¹ r` に替えた (MI) の解きと同じ。r は、界面の線分の中点での `f/β` の跳び（面の向きの出る側 − 入る側）。"""

    def __init__(self, n):
        import scipy.sparse.linalg as spl
        self.o = o = ob(n)
        cc, m = o.cc, o.cc.m
        inc = {}
        for P, c in enumerate(m.cells):
            for (d, sg, _L, _nu, mid) in c["edges"]:
                inc.setdefault(d, []).append((sg, c["beta"], mid))
        r = np.zeros(m.nF)
        self.gam = []
        for d, lst in inc.items():
            if len(lst) == 2 and lst[0][1] != lst[1][1]:
                (s0, b0, mid), (_s1, b1, _m) = lst
                bf, bt = (b0, b1) if s0 > 0 else (b1, b0)                      # 面の向きの出る側・入る側の係数
                src = lambda b: float(P148.P137.source(cc.g, cc.ex, mid[0], mid[1], b)) / b    # noqa: E731
                r[d] = m.h ** 2 / 12.0 * (src(bf) - src(bt))
                self.gam.append(d)
        self.r = r
        Mr = np.zeros(m.nF)
        Mr[o.rest] = spl.spsolve(o.Mrr.tocsc(), r[o.rest])
        self.Mir = Mr                                                          # M⁻¹ r（塊の面では r = 0）
        self.f = cc.f0 - o.fv.D @ Mr
        self._phi = None

    def phi(self):
        if self._phi is None:
            cc = self.o.cc
            self._phi = SB._solve(cc.m, self.f, cc.ex, "M")[0][0]
        return self._phi

    def regs(self, known=True, thr=None):
        cc, fv = self.o.cc, self.o.fv
        e = (self.phi() if known else fv.solve()) - fv.ubar
        e = np.abs((e - e[cc.dist > P148.NEAR].mean()) / np.abs(cc.u).max())
        mk = cc.masks()
        out = {k: float(e[mk[k]].max()) for k in ("近傍", "内部", "遠")}
        if thr is not None:
            out["遠"] = float(e[cc.dist > thr].max())
        return out


class LnK:
    """線の問題・腕 (MK)：(MI) + 界面の面の行に `r = (h²/12)[f/β]`（f = F*′ = 2π cos 2πx。左 − 右）。"""

    def __init__(self, n, sign=1.0):
        self.l = l = lnn(n, "MI")
        ln = l.ln
        r = np.zeros(len(ln.xf))
        for xg in (P149.XI0, P149.XI1):
            k = int(np.argmin(np.abs(ln.xf - xg)))
            bl = P149.RATIO if P149.XI0 < (xg - 1e-9) < P149.XI1 else 1.0
            br = P149.RATIO if P149.XI0 < (xg + 1e-9) < P149.XI1 else 1.0
            r[k] = sign * ln.h ** 2 / 12.0 * 2 * math.pi * math.cos(2 * math.pi * xg) * (1.0 / bl - 1.0 / br)
        self.r = r
        Mr = np.zeros_like(r)
        Mr[ln.rest] = np.linalg.solve(l.Mrr, r[ln.rest])
        nP = len(ln.cells)
        vol = np.array([c[1] - c[0] for c in ln.cells])
        A = np.zeros((nP + 1, nP + 1))
        A[:nP, :nP] = ln.K()
        A[:nP, -1] = 1.0
        A[-1, :nP] = vol
        self.phi = np.linalg.solve(A, np.r_[-(ln.f - ln.D @ Mr), 0.0])[:nP]
        self.F = Mr - ln.flux(self.phi)

    def c_pair(self):
        """(解いた流束の定数の誤差 c、定理 149-1 に既知の項を入れた式 `−(Σδ − Σr) ÷ 1ᵀM1`)。"""
        l, ln = self.l, self.l.ln
        uhat = np.where(ln.cut, ln.upt, ln.ubar)
        delta = l.Mapply(ln.Fs) + ln.D.T @ uhat
        one = np.ones_like(ln.Fs)
        return float((self.F - ln.Fs).mean()), -float(delta.sum() - self.r.sum()) / float(one @ l.Mapply(one))

    def far(self, known=True, thr=None):
        ln = self.l.ln
        e = (self.phi if known else ln.solve()) - np.where(ln.cut, ln.upt, ln.ubar)
        e = (e - e[ln.dist > P149.NEAR].mean()) / np.abs(ln.upt).max()
        return float(np.abs(e[ln.dist > (P149.FAR if thr is None else thr)]).max()), float(np.abs(e).max())


# ---------------------------------------------------------------- 頂点を回る和（道 カ の 1 項目目：124 節）
def loop_points(m, lo=0.25, hi=0.75):
    """界面の線分の端（界面が格子の線を切る点）で、4 つの部分セルが出会う点。返す：[(点, [(セル, 次のセルとの間の面, 次のセルでのその面の符号), ...])]。
    窓 [lo, hi]² の中の点だけ（周期の折り返しを避ける）。"""
    Mo = P148.Mo
    inc, betas = {}, {}
    for P, c in enumerate(m.cells):
        for (d, sg, _L, _nu, _mid), (a, b) in zip(c["edges"], Mo._edge_segments(c)):
            betas.setdefault(d, set()).add(c["beta"])
            for end in (a, b):
                inc.setdefault((round(float(end[0]), 9), round(float(end[1]), 9)), []).append((P, d, sg))
    inter = {d for d, bs in betas.items() if len(bs) == 2}
    out = []
    for y, lst in inc.items():
        cells = sorted({P for P, _d, _s in lst})
        dofs = {d for _P, d, _s in lst}
        if len(cells) != 4 or len(dofs) != 4 or not (dofs & inter) or not (lo < y[0] < hi and lo < y[1] < hi):
            continue
        cells.sort(key=lambda P: math.atan2(m.cells[P]["xc"][1] - y[1], m.cells[P]["xc"][0] - y[0]))
        ring = []
        for i in range(4):
            Pa, Pb = cells[i], cells[(i + 1) % 4]
            da = {d for P, d, _s in lst if P == Pa}
            sh = [(d, sg) for P, d, sg in lst if P == Pb and d in da]
            if len(sh) != 1:
                ring = None
                break
            ring.append((Pa, sh[0][0], sh[0][1]))
        if ring:
            out.append((y, ring))
    return out


def loop_sums(m, g, Msp, mode):
    """`Σ (回る向きの符号) × (M F*)_面 ÷ h²`：流束の関係の食い違いが、セルの値の差に吸えるなら 0（読みの値の差は、回ると消える）。
    mode：'n'＝u = n/β（J = n̂）、't'＝u = t（J = β t̂）：1 次式。'T'＝u = ½(t² − n²)（J = β(t t̂ − n n̂)）、'N'＝u = n t/β（J = t n̂ + n t̂）：区分的に調和な 2 次式（f = 0）。
    n・t は、その点を原点にした、界面の法線・沿う向きの座標。"""
    Mo = P148.Mo
    nx, ny = g.p / g.gn, g.q / g.gn
    tx, ty = -ny, nx
    res = []
    for y, ring in loop_points(m):
        F = np.zeros(m.nF)
        for P, _d, _s in ring:
            c = m.cells[P]
            for (d, sg, Ln, nu, mid) in c["edges"]:
                n_ = (mid[0] - y[0]) * nx + (mid[1] - y[1]) * ny
                t_ = (mid[0] - y[0]) * tx + (mid[1] - y[1]) * ty
                b = c["beta"]
                J = {"n": (nx, ny), "t": (b * tx, b * ty), "T": (b * (t_ * tx - n_ * nx), b * (t_ * ty - n_ * ny)), "N": (t_ * nx + n_ * tx, t_ * ny + n_ * ty)}[mode]
                F[d] = sg * Ln * (J[0] * nu[0] + J[1] * nu[1])
        MF = Msp @ F
        res.append(sum(sg * MF[d] for _P, d, sg in ring) / m.h ** 2)
    return np.array(res)


_O, _N = {}, {}
_OK = {}


def obk(n):
    if n not in _OK:
        _OK[n] = ObK(n)
    return _OK[n]




def ob(n):
    if n not in _O:
        _O[n] = Ob(n)
    return _O[n]


def lnn(n, arm):
    if (n, arm) not in _N:
        _N[(n, arm)] = Ln(n, arm)
    return _N[(n, arm)]


def slope(a, b, n1, n2):
    return math.log(abs(a) / abs(b)) / math.log(n2 / n1)


TOOLS = {
    "K1": {"長さ": "該当しない：静的（N = 48）"},
    "K2": {"長さ": "該当しない：静的（斜め N = 48・線 N = 80）"},
    "S1 感度": {"長さ": "該当しない：静的（N = 48）"},
    "M0": {"長さ": "該当しない：静的（N = 48。印字だけ）"},
    "K3": {"長さ": "該当しない：静的（線 N = 144）"},
    "K4": {"長さ": "該当しない：静的（斜め N = 48・80）"},
    "M1": {"長さ": "該当しない：静的（斜め N = 48・80、線 N = 80・144。印字だけ）"},
    "S2 感度": {"長さ": "該当しない：静的（線 N = 144）"},
    "K5 切り方": {"長さ": "該当しない：静的（斜め N = 80・線 N = 144。[遠] の境 1/8 と 5/32。斜めの問題の「−」の相の幅は 0.335 で、3/16 より遠いセルは無い）"},
    "K6": {"長さ": "該当しない：静的（斜め N = 48）"},
}

PRED = {
    "Z0（定理 150-1 の代数：w = u の型）`−f̄ᵀe = F_hᵀδ = F*ᵀδ − EᵀME`": {
        "線": "斜め・N = 48・80：(i) `|F_hᵀδ + f̄ᵀe|`、(ii) `|Eᵀδ + EᵀME|` が、どちらも `|T1|` の 1e-6 倍以下（解きの打ち切り 1e-12 の分を見込む）",
        "見積もり": "115.1 節の証明の式で、Green 関数を、同じ問題の解に替えた物（`K e = −DM⁻¹δ`・`D E = 0`・`M E + Dᵀe = −δ`）",
        "感度": "S1 感度",
        "時刻": "該当しない：静的",
        "退化": "無い",
        "床": 1e2,
        "型": [TY2],
        "固定": FIX,
        "軸": {"格子": [48, 80]},
        "最小": {TY2: "該当しない：恒等式"},
        "参照": "無い：恒等式の残差（参照の解を使わない）",
        "切り方": "無い：全ての面で足す（切らない）",
    },
    "X1（115.1 節：1 次元に落ちる場合）流束の誤差の側の項は、モーメントの積：`EᵀME = (Σδ)² ÷ 1ᵀM1`": {
        "線": "線・N = 144・腕 (MI)・(MW)：`|√(EᵀME ÷ 1ᵀM1) − |Σδ| ÷ 1ᵀM1|` ≤ 1e-11（流束は 1 の程度）",
        "見積もり": "定理 149-1 の (i)(ii)：`E = c·1`、`c = −Σδ ÷ Σw`、`Σw = 1ᵀM1`",
        "感度": "S1 感度",
        "時刻": "該当しない：静的",
        "退化": "無い",
        "床": 1e2,
        "型": [TY1],
        "固定": FIX,
        "軸": {"腕": ["MI", "MW"]},
        "最小": {TY1: "該当しない：恒等式"},
        "参照": "無い：恒等式の残差（参照の解を使わない）",
        "切り方": "無い：全ての面で足す（切らない）",
    },
    "L1（段 2。最小の組 M1〔線 N = 80・144〕の後に固定。123 節）線：既知の右辺の項 `r = (h²/12)[f/β]` を足すと、離れた所は 3 次以上になり、本来の読みでの全てのセルの誤差は 2 次のまま": {
        "線": "線・(MK)：[遠] の傾き（N = 144 → 208、208 → 272、272 → 528）が、どれも 2.6 以上。全てのセルの誤差の最大（本来の読み：セルの平均・部分セルは重心の値）の傾きが、同じ対で、どれも 1.6 以上",
        "見積もり": "定理 149-1 に既知の項を入れると、`c = −(Σδ − Σr) ÷ 1ᵀM1`。`Σδ` の `h²` の項は `(h²/12)[1/β]F*′` で、`F*′ = f`：r がそれを消す。残りは `h³` 以下（次数の下界：3）。行列・読みは変えないので、界面の近くは今の 2 次のまま",
        "感度": "S2 感度",
        "時刻": "該当しない：静的",
        "退化": "無い",
        "床": 1e2,
        "型": [TY1],
        "固定": FIX,
        "軸": {"格子": [144, 208, 272, 528]},
        "最小": {TY1: {"組": "線・(MK)・N = 80 → 144 の [遠] の傾き（2.939e-06 → 2.627e-07）", "値": 4.11, "式": 3.0, "軸の値": {"格子": [80, 144]}}},
        "参照": "無い：厳密解と比べる（参照の解を使わない）",
        "切り方": {"境": "[遠]＝界面から 1/8 より遠いセル", "道具": "K5 切り方"},
    },
    "O1（段 2。最小の組 M1〔斜め N = 48・80〕の後に固定。123 節）斜め：既知の右辺の項を足すと、離れた所の誤差が下がり、界面の近くは悪くならない": {
        "線": "斜め（102 節の問題）：(MK) の [遠] ÷ (MI) の [遠] が、N = 112・144 で、どちらも 0.6 以下。(MK) の [近傍] ÷ (MI) の [近傍] が、N = 112・144 で、どちらも 1.3 以下",
        "見積もり": "121.2 節の命題 X-2（形式の導出）：離れた所の `h²` の主な項は `(h²/12)∫_Γ (J_g·n)[f_u/β] ds` で、r がそれを消す。残りが主な項に対して `64/N` の程度（測るだけの行 `lead` の比から）なら、比は `(64/N)/(1 + 64/N)` ＝ 0.36・0.31（N = 112・144）。最小の組の N = 80 では 0.354（式 0.44）。**形式の導出の上の見積もりで、外れうる**",
        "感度": "S2 感度",
        "時刻": "該当しない：静的",
        "退化": "無い",
        "床": 1e2,
        "型": [TY2],
        "固定": FIX,
        "軸": {"格子": [112, 144]},
        "最小": {TY2: {"組": "斜め・N = 48・80 の、(MK) の [遠] ÷ (MI) の [遠]（0.909・0.354）", "値": 0.354, "式": 0.444, "軸の値": {"格子": [48, 80]}}},
        "参照": "無い：厳密解と比べる（参照の解を使わない）",
        "切り方": {"境": "[遠]＝界面から 1/8 より遠いセル、[近傍]＝界面から 1/16 以内の切られていないセル", "道具": "K5 切り方"},
    },
}


def tools():
    ok = {}
    o = ob(48)
    cc, fv = o.cc, o.fv
    p = o.parts()
    sc = float(np.abs(cc.f0).max())
    a1 = float(np.abs(fv.D @ cc.F - cc.f0).max()) / sc
    a2 = float(np.abs(fv.D @ p["E"]).max()) / sc
    Fa = np.asarray(o.raw()[1])
    a3 = float(np.abs(p["Fh"] - Fa).max() / np.abs(Fa).max())
    ok["K1"] = a1 <= 1e-10 and a2 <= 1e-8 and a3 <= 1e-8
    print("(K1) 斜め・N = 48：`D F* − f̄` %.1e、`D E` %.1e（÷ 右辺の最大）。台本の流束 − A の解きの流束（相対）%.1e  %s" % (a1, a2, a3, "当たり" if ok["K1"] else "外れ"))
    rng = np.random.default_rng(0)
    x = rng.standard_normal(cc.m.nP)
    g = fv.D.T @ x
    b1 = float(np.abs(o.Mapply(fv.flux(x)) - g).max() / np.abs(g).max())
    l = lnn(80, "MI")
    x1 = rng.standard_normal(len(l.ln.cells))
    g1 = l.ln.D.T @ x1
    b2 = float(np.abs(l.Mapply(l.ln.flux(x1)) - g1).max() / np.abs(g1).max())
    ok["K2"] = b1 <= 1e-10 and b2 <= 1e-10
    print("(K2) `M Φ(x) − Dᵀx`（相対。乱数 x）：斜め %.1e、線 %.1e  %s" % (b1, b2, "当たり" if ok["K2"] else "外れ"))
    phi = o.raw()[0]
    q = o.parts(phi + 1e-3 * np.abs(phi).max() * rng.standard_normal(len(phi)))
    s0 = abs(p["tot"] - p["lhs"]) / abs(p["T1"])
    s1 = abs(q["tot"] - q["lhs"]) / abs(p["T1"])
    ok["S1 感度"] = s1 > 1e-4 and s0 <= 1e-6
    print("(S1 感度) `|F_hᵀδ + f̄ᵀe| ÷ |T1|`：解 %.1e、φ を 1e-3 だけ乱した物 %.1e  %s" % (s0, s1, "当たり" if ok["S1 感度"] else "外れ"))
    print("(M0) 斜め・N = 48：T1 %+.4e、T2 %+.4e（÷ `F*ᵀMF*`）" % (p["T1"], p["T2"]))
    ok["M0"] = True
    lk = LnK(144)
    c1, c2 = lk.c_pair()
    ok["K3"] = abs(c1 - c2) <= 1e-11
    print("(K3) 線・(MK)・N = 144：解いた流束の定数の誤差 c %+.6e、式 `−(Σδ − Σr) ÷ 1ᵀM1` %+.6e、差 %.1e  %s" % (c1, c2, abs(c1 - c2), "当たり" if ok["K3"] else "外れ"))
    rk = []
    for n in (48, 80):
        k_ = obk(n)
        g, ex = k_.o.cc.g, k_.o.cc.ex
        rk.append(float(k_.o.cc.F @ k_.r) / lead_formula(n, g.p, g.q, g.xi0, g.xi1, g.r, ex.c0, ex.cm ** 2 + 0.5))
    ok["K4"] = all(0.97 <= v <= 1.03 for v in rk) and len(obk(48).gam) > 0
    print("(K4) 斜め：`F*ᵀr` ÷ 式 `(h²/12)∫_Γ (J_u·n)[f_u/β] ds`（N = 48・80）%.4f・%.4f（界面の面 %d 個・%d 個）  %s"
          % (rk[0], rk[1], len(obk(48).gam), len(obk(80).gam), "当たり" if ok["K4"] else "外れ"))
    for n in (48, 80):
        a_, b_ = obk(n).regs(False), obk(n).regs(True)
        print("(M1) 斜め・N = %d：(MI) [近傍] %.3e・[内部] %.3e・[遠] %.3e｜(MK) [近傍] %.3e・[内部] %.3e・[遠] %.3e" % (n, a_["近傍"], a_["内部"], a_["遠"], b_["近傍"], b_["内部"], b_["遠"]))
    for n in (80, 144):
        lk = LnK(n)
        print("(M1) 線・N = %d：(MI) [遠] %.3e・全て %.3e｜(MK) [遠] %.3e・全て %.3e" % ((n,) + lk.far(False) + lk.far(True)))
    ok["M1"] = True
    fm, fp, fi = LnK(144, -1.0).far(True)[0], LnK(144).far(True)[0], LnK(144).far(False)[0]
    ok["S2 感度"] = fm > 1.5 * fi and fp < 0.5 * fi
    print("(S2 感度) 線・N = 144 の [遠]：(MI) %.3e、既知の項の符号を逆にした物 %.3e（増える）、正しい符号 %.3e（減る）  %s" % (fi, fm, fp, "当たり" if ok["S2 感度"] else "外れ"))
    q1 = [obk(80).regs(True, t)["遠"] / obk(80).regs(False, t)["遠"] for t in (1.0 / 8, 5.0 / 32)]
    q2 = [LnK(144).far(True, t)[0] / LnK(144).far(False, t)[0] for t in (1.0 / 8, 5.0 / 32)]
    o48 = ob(48)
    ln_ = loop_sums(o48.cc.m, o48.cc.g, o48.fv.Msp, "n")
    lt_ = loop_sums(o48.cc.m, o48.cc.g, o48.fv.Msp, "t")
    ring0 = loop_points(o48.cc.m)[0][1]
    v = np.zeros(o48.cc.m.nF)
    v[ring0[0][1]] = 1.0
    sens = abs(sum(sg * v[d] for _P, d, sg in ring0))
    ok["K6"] = len(ln_) > 0 and float(np.abs(ln_).max()) <= 1e-9 and float(np.abs(lt_).max()) <= 1e-9 and sens == 1.0
    print("(K6) 頂点を回る和の物差し（斜め・N = 48・点 %d 個）：1 次式 2 つ（u = n/β・u = t）で `|和| ÷ h²` の最大 %.1e・%.1e（1 次式に厳密）。1 つの面にだけ 1 を置くと、和 %.1f（吸えない物を見る）  %s"
          % (len(ln_), float(np.abs(ln_).max()), float(np.abs(lt_).max()), sens, "当たり" if ok["K6"] else "外れ"))
    ok["K5 切り方"] = max(q1) / min(q1) <= 1.5 and max(q2) / min(q2) <= 1.5
    print("(K5 切り方) [遠] の境を 1/8 → 5/32 にした時の、(MK) ÷ (MI)：斜め・N = 80 %.3f → %.3f、線・N = 144 %.4f → %.4f（境に依らない：比 1.5 倍以内）  %s"
          % (q1[0], q1[1], q2[0], q2[1], "当たり" if ok["K5 切り方"] else "外れ"))
    return ok


def main():
    keys = list(PRED)
    res = {}
    worst = 0.0
    for n in (48, 80):
        p = ob(n).parts()
        e1 = abs(p["tot"] - p["lhs"]) / abs(p["T1"])
        e2 = abs(p["T2"] - p["T2b"]) / abs(p["T1"])
        worst = max(worst, e1, e2)
        print("    斜め・N = %d：(i) %.1e、(ii) %.1e（÷ |T1|）｜T1 %+.6e、T2 %+.6e、和 %+.6e、`−f̄ᵀe` %+.6e" % (n, e1, e2, p["T1"], p["T2"], p["tot"], p["lhs"]))
    res[keys[0]] = worst <= 1e-6
    print("Z0：w = u の型の恒等式  %s" % ("当たり" if res[keys[0]] else "外れ"))
    worst = 0.0
    for arm in ("MI", "MW"):
        p = lnn(144, arm).parts()
        d = abs(p["c_rms"] - p["c_th"])
        worst = max(worst, d)
        print("    線・(%s)・N = 144：`√(EᵀME ÷ 1ᵀM1)` %.6e、`|Σδ| ÷ 1ᵀM1` %.6e、差 %.1e" % (arm, p["c_rms"], p["c_th"], d))
    res[keys[1]] = worst <= 1e-11
    print("X1：線では、T2 ＝ モーメントの積  %s" % ("当たり" if res[keys[1]] else "外れ"))
    ns = (144, 208, 272, 528)
    fk = [LnK(n).far(True) for n in ns]
    fi = [LnK(n).far(False) for n in ns]
    s_far = [slope(fk[i][0], fk[i + 1][0], ns[i], ns[i + 1]) for i in range(3)]
    s_all = [slope(fk[i][1], fk[i + 1][1], ns[i], ns[i + 1]) for i in range(3)]
    print("    線 (MK) [遠] %s｜傾き %s｜全てのセル（本来の読み）%s｜傾き %s" % ("・".join("%.3e" % v[0] for v in fk), "・".join("%.2f" % v for v in s_far),
                                                       "・".join("%.3e" % v[1] for v in fk), "・".join("%.2f" % v for v in s_all)))
    print("    線 (MI) [遠] %s｜全てのセル %s" % ("・".join("%.3e" % v[0] for v in fi), "・".join("%.3e" % v[1] for v in fi)))
    res[keys[2]] = all(v >= 2.6 for v in s_far) and all(v >= 1.6 for v in s_all)
    print("L1：線・既知の項で、離れた所 3 次以上・本来の読みで 2 次のまま  %s" % ("当たり" if res[keys[2]] else "外れ"))
    okk = True
    for n in (112, 144):
        a_, b_ = obk(n).regs(False), obk(n).regs(True)
        qf, qn = b_["遠"] / a_["遠"], b_["近傍"] / a_["近傍"]
        okk = okk and qf <= 0.6 and qn <= 1.3
        print("    斜め・N = %d：(MI) [近傍] %.3e・[内部] %.3e・[遠] %.3e｜(MK) [近傍] %.3e・[内部] %.3e・[遠] %.3e｜[遠] の比 %.3f、[近傍] の比 %.3f"
              % (n, a_["近傍"], a_["内部"], a_["遠"], b_["近傍"], b_["内部"], b_["遠"], qf, qn))
    res[keys[3]] = okk
    print("O1：斜め・既知の項で、離れた所が下がり、近くは悪くならない  %s" % ("当たり" if res[keys[3]] else "外れ"))
    return res


def _row(tag, ns, ps):
    t1 = [p["T1"] for p in ps]
    t2 = [p["T2"] for p in ps]
    print("    %s T1 %s｜傾き %s" % (tag, "・".join("%+.3e" % v for v in t1), "・".join("%.2f" % slope(t1[i], t1[i + 1], ns[i], ns[i + 1]) for i in range(len(ns) - 1))), flush=True)
    print("    %s T2 %s｜傾き %s｜T2 ÷ T1 %s" % (tag, "・".join("%+.3e" % v for v in t2), "・".join("%.2f" % slope(t2[i], t2[i + 1], ns[i], ns[i + 1]) for i in range(len(ns) - 1)),
                                           "・".join("%+.3f" % (b / a) for a, b in zip(t1, t2))), flush=True)


def measure_terms():
    """測るだけ：斜めの問題（N = 48・80・112・144）の T1・T2（÷ `F*ᵀMF*`）と傾き。"""
    ns = (48, 80, 112, 144)
    _row("斜め", ns, [ob(n).parts() for n in ns])


def measure_line():
    """測るだけ：線の問題（N = 80・144・208・272・528）の T1・T2。腕 (MI)・(MW)。"""
    ns = (80, 144, 208, 272, 528)
    for arm in ("MI", "MW"):
        _row("線 (%s)" % arm, ns, [lnn(n, arm).parts() for n in ns])


def measure_lead():
    """測るだけ（道 X の順 155。121.2 節）：`T1 × F*ᵀMF*`（＝ `F*ᵀδ`）÷ 式の値。線 (MI)（N = 80〜528）と、斜め（N = 48〜144）。"""
    ex1 = P149.line(80, "MI").ex
    ns = (80, 144, 208, 272, 528)
    rat = []
    for n in ns:
        pp = lnn(n, "MI").parts()
        rat.append(pp["T1"] * pp["en"] / lead_formula(n, 1, 0, P149.XI0, P149.XI1, P149.RATIO, ex1.c0, 1.0))
    print("    線 (MI)：`F*ᵀδ` ÷ 式の値 %s（N = %s）" % ("・".join("%.4f" % v for v in rat), "・".join(str(n) for n in ns)), flush=True)
    ns = (48, 80, 112, 144)
    rat, val = [], []
    for n in ns:
        o = ob(n)
        g, ex = o.cc.g, o.cc.ex
        pp = o.parts()
        fm = lead_formula(n, g.p, g.q, g.xi0, g.xi1, g.r, ex.c0, ex.cm ** 2 + 0.5)
        rat.append(pp["T1"] * pp["en"] / fm)
        val.append((pp["T1"] * pp["en"], fm))
    print("    斜め：`F*ᵀδ` %s｜式の値 %s｜比 %s（N = %s）" % ("・".join("%+.4e" % v[0] for v in val), "・".join("%+.4e" % v[1] for v in val),
                                                 "・".join("%.4f" % v for v in rat), "・".join(str(n) for n in ns)), flush=True)


def measure_loops():
    """測るだけ（道 カ の 1 項目目。124 節）：区分的に調和な 2 次式 2 つ（T・N：f = 0。既知の右辺の項は、これらには何も足さない）について、界面が格子の線を切る点を回る
    `Σ ± (M F*)_面 ÷ h²`。0 でなければ、その食い違いは、セルの値の差に吸えない（流束の誤差が相対 1 次のまま残る）。斜め（(1, 2)）と、格子にそろう界面（(1, 0)）。行列は段 1b の (M) のまま。"""
    import scipy.sparse as sp
    Mo = P148.Mo
    for n in (48, 80):
        o = ob(n)
        for md in ("T", "N"):
            r = loop_sums(o.cc.m, o.cc.g, o.fv.Msp, md)
            print("    斜め (1, 2)・N = %d・モード %s：点 %d 個、`|和| ÷ h²` の最大 %.4e・最小 %.4e・平均の大きさ %.4e" % (n, md, len(r), float(np.abs(r).max()), float(np.abs(r).min()), float(np.abs(r).mean())), flush=True)
    for n in (48, 80):
        g = Mo.Geo(1, 0, P149.XI0, P149.XI1, P149.RATIO)
        m = Mo.Mesh(n, g)
        Msp = sp.csr_matrix(m.operators()[1])
        for md in ("n", "T", "N"):
            r = loop_sums(m, g, Msp, md)
            print("    格子にそろう (1, 0)・N = %d・モード %s：点 %d 個、`|和| ÷ h²` の最大 %.4e" % (n, md, len(r), float(np.abs(r).max()) if len(r) else float("nan")), flush=True)


if __name__ == "__main__":
    entry12(tools, main, {"terms": measure_terms, "line": measure_line, "lead": measure_lead, "loops": measure_loops}, PRED, TOOLS, __file__)
