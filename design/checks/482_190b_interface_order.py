"""#482 順 190 の足し（B の #482 7684118436：(D-4) の「作れるか」の確かめを 1 本）：順 187 と同じ環の模型で、**解の誤差の次数**を 4 升目。
`design/482_190_interface_order_vs_norm.md` の 190.9 節。門つき（`_template.entry12`）。1 回だけ。
**方式（同一性）**：1 次元の環・密度の帯の並進・拘束なし・時間は厳密（Radau）の、**半離散の線形の方式**（順 190 の族）。純相の基は、流束の形の対称な面の値（2 点の平均／4 点・4 次）。
  縁の近くは、補題 190-2 の構成（窓 ±2 セルの中の、密な行列 X）。**CCD ではない・CCD から導いた作用素でもない。試作の結果ではない。採用の候補の設計ではない。**
升目（B の 7684118436）
  (a) 配った質量（2 次の B スプライン：`μ_i = ∫ρ B₂`。自由度の読みは、セルの中心の値）＋ 4 点の基 ＋ 補題の閉じ方。
  (b) 厳密な重なりの質量（読みは、質量の重みの平均＝質量の重心の値：順 187 の写し）＋ 4 点の基 ＋ 補題の閉じ方。
  (c) 配った質量（読みは、セルの中心の値）＋ 2 点の基 ＋ 補題の閉じ方。
  (d) 密度比 1 の対照（4 点の基・2 点の基）。
模型（順 187 の `RingX` をそのまま）：セルの幅 1・速さ 1・環の長さ N、帯の後ろの縁 `N/8 + φ`・幅 `5N/16 + ½`、運ばれる量 `sin(2π(x − t)/N)`、進める長さ `N/8`（＝ 環の 1/8）、N = 16・32・64・128、位相 φ = 0.2・0.5・0.8。
読み（**流す前に固定。B の文「同じ読み（運動量を保つ写し）」との違いを、ここに書く**）：
  始めの値と、比べる値には、**その方式の自由度の定義の読み**を使う（定理 190-1 の (H3) の読み）：(b) は質量の重みの平均（順 187 と同じ写し）。(a)(c) は、セルの中心の値。
  理由：(a)(c) の質量は、3 セルに配った物で、「セルごとの運動量 ÷ 質量」は自由度の定義でない（自由度は中心の値。全体の運動量 `Σ μ_i u_i` は、配った意味で保つ）。
  (a) を「配った重みの平均 `∫ρB₂u ÷ μ_i`」で読んだ値は、測るだけの行 `alt` に並べる（見込みなし）。
  誤差：全体の L∞／縁から 1/16 の内の L∞／質量のノルム（その方式の質量 μ で。相対）。次数は、細かい側の 2 対（32 → 64、64 → 128）。
補題の閉じ方（流す前に固定）：窓は、縁の在るセル ±2（5 セル）。`Ỹ = γ z zᵀ + (q − γz) zᵀ − z (q − γz)ᵀ`、`X = Ỹ − sym(K_基)|_窓`。
  主の行：`z = (y − ȳ)/‖y − ȳ‖²`（文書 190.3 節の構成そのもの）。測るだけの行 `alt`：質量の重みの `z = M(y − ȳ_μ)/((y − ȳ_μ)ᵀM(y − ȳ_μ))`（同じ補題の中の、別の取り方）。
**見込み・読み方・打ち切り（流す前に固定。見込みの量は、試しで計算していない：流してよいのは道具の行だけ）**
  P1（B の線）：(a)・密度比 1e3：質量のノルムの次数が、細かい 2 対 × 位相 3 つの 6 個とも 1.8 以上。
       見積もり：窓の行は 1 次の場に厳密（行の打ち切りは、2 次の項から）。窓に居る時間は 5 セル分：1 回の通過で入る誤差は `Δ²` の程度。
       心配（見積もりに入れていない）：閉じ方 X は密で、軽いセルの行に、重い側の大きさの成分が入る：誤差の係数が、密度比の程度（質量のノルムでは、その平方根の程度）大きくなり得る。次数は 2 のまま、と見ている。
  P2：(a)・密度比 1e3：エネルギー `½Σμu²` の変化 `|E(終わり)/E(始め) − 1|` が、どの N・位相でも 1e-6 以下（`sym(K) = 0`：時間の積分の許容だけ）。
  P3：(c)・密度比 1e3：エネルギーの増え方が、式のとおり：`ΔE_式 = T(1 − ε)(g_前² − g_後²)(1/8 − 1/24)`（`g = (2π/N)cos(2π × 縁の位置/N)`：厳密解の、縁での傾き。T = N/8）。
       線：N = 64・128、位相 3 つの 6 個とも、`ΔE ÷ ΔE_式` が [0.5, 2]。見積もり：系 190-5（γ は一定）と、厳密解の傾き。数値の解の傾きのずれは `O(Δ)`。
  P4：(b)・密度比 1e3：エネルギーの変化は、ならして 0（γ は、1 セルを横切る間の平均が 0。進める長さは、セルの整数個）：N = 128、位相 3 つとも `|ΔE| ≤ 0.5 |ΔE_式(c)|`。
       心配：厳密な重なりの質量では、切られたセルの質量が小さい時刻が在り、その近くの解の傾きが、厳密解から外れ得る（見積もりに入れていない）。
  P5（対照 (d)）：密度比 1・位相 0.5・N = 64 → 128 の質量のノルムの次数：4 点の基は 3.5 以上、2 点の基は [1.9, 2.1]。
  読み方（先に固定）：
    (a) の語：「届く」＝ P1・P2 とも当たり。「届かない」＝ P1 の 6 個のどれかが 1.5 以下。ほかは「決まらない」。
    理論の語：「理論のとおり」＝ P3・P4 とも当たり、かつ、道具の行 Y2 の符号（(b)(c) で `sym(K)` に正の固有値が在る・(a) で無い）。外れたら「理論の側を見直す」（B の文のとおり）。
    (b)(c) の誤差の次数は、理論が決めない：測るだけ（`table`）。
    測るだけ（`table`）：4 升目の、3 つのノルムの誤差と次数・`sym(K)` の最大の固有値（区間の中点で）・重みなしの速度の最大（事象の時刻ごと。始めの最大に対する比）・順 187 の記録（2 点・閉じ方なし）との並び。
  打ち切り：1 回。道具の行が外れたら、流さない。見込みが外れても、取り直さない（外れとして書く）。
道具の行（`--tools`）
  (Y1) 答えの分かっている行：厳密な重なりの質量・2 点の基・閉じ方なし（＝順 187 の空間の模型）で、この台本の積分（u の形）と、順 187 の台本の積分（√質量 × u の形）の、終わりの値の差 ≤ 1e-6（N = 16・32、密度比 1e3、位相 0.5）。
  (Y2) 構成の確かめ（N = 32、密度比 1e3・10、位相 3 つ、時刻 5 つ〔0.13・0.57・1.37・2.71・3.9：縁がセルの境に在る時刻を避ける。始めの版の 0.5 は、位相 0.5 で後ろの縁が境に在る時刻で、数値の微分がまたいだ：1 回 直した。数値の微分の刻みも 1e-5 → 1e-6 に直した：重い部分の長さ 0.01 の時刻で、重心の速さの打ち切りが 3.4e-6〔見積もりと一致〕で、線 1e-6 を超えた：線は変えていない〕）：質量の率は、数値の微分と合う（1e-6）・配った質量の流束は 0 以上で、重い側の奥で 1・質量の率 ＝ 面の流束の差（1e-12）。
       閉じた後：窓の行は 1 次の場に厳密（1e-9）・一様な場と全体の運動量を保つ（1e-11）・`sym(K)` は、縁ごとに階数 1 以下で、固有値は `γ‖z‖²`。
       γ の値：(a) `|γ| ≤ 1e-10`、(c) `γ ÷ (1 − ε) = ±1/12`（前の縁 ＋・後ろの縁 −。1e-9）、(b) `γ = ±(1 − ε)[1/24 − ½(x_s − x_重心)²]`（1e-8）。1 次のモーメントの整合 `|1ᵀq| ≤ 1e-10`。
  (Y3 参照) 時間の積分：(a)(b)(c)・N = 16・32・64・128・密度比 1e3・位相 0.5 で、Radau の許容 1e-10 と 1e-12 の、終わりの値の差（相対）≤ 1e-7。
  (Y4) 密度比 1：閉じ方 X は 0（1e-12）。2 つの質量の表し方は、同じ行列（1e-12）。
  (S1 感度) 閉じ方を外した (a)（配った質量 ＋ 4 点の基だけ）は、窓の行が 1 次の場に厳密でない：残りの最大が 1e-3 以上（N = 32、密度比 1e3）。P1 の線の側の感度は、順 187 の記録（2 点・閉じ方なし：0.91〜0.98 次）。
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry12  # noqa: E402


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_here, fn))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


M187 = _load("m187_190b", "482_187_p2_ring.py")
RingX, NS, PHIS = M187.RingX, M187.NS, M187.PHIS
HW = 2                                                                      # 窓の半分の幅（セル）


def B2(z):
    a = np.abs(z)
    return np.where(a <= 0.5, 0.75 - a * a, np.where(a <= 1.5, 0.5 * (1.5 - a) ** 2, 0.0))


def C2(z):
    """∫_{−∞}^z B₂。"""
    z = np.clip(z, -1.5, 1.5)
    return np.where(z <= -0.5, (z + 1.5) ** 3 / 6.0, np.where(z <= 0.5, 1.0 / 6.0 + 0.75 * (z + 0.5) - (z ** 3 + 0.125) / 3.0, 1.0 - (1.5 - z) ** 3 / 6.0))


class Sch:
    """方式 1 つ。rep："exact"（厳密な重なりの質量・読みは重心）／"b2"（配った質量・読みは中心）。base：2・4。clo：補題の閉じ方を足すか。zk："e"・"m"。"""

    def __init__(self, n, ratio, phi, rep, base, clo=True, zk="e"):
        self.R = RingX(n, ratio, phi)
        self.n, self.eps, self.rep, self.base, self.clo, self.zk = n, 1.0 / ratio, rep, base, clo, zk
        self.xc = np.arange(n) + 0.5
        self._t = 0.0
        self.tm = None                                                       # 区間の中点（縁の在るセル・窓・流束の跳びの位置は、区間の中で固定）

    def geom(self, t):
        """質量 μ・その率 μ′・読みの位置のずれ d・その率 d′・面の質量の流束 F（面 f ＝ セル f と f+1 の間）。"""
        n, eps, R = self.n, self.eps, self.R
        lo, hi = R.lohi(t)
        tm = t if self.tm is None else self.tm
        lom, him = R.lohi(tm)
        if self.rep == "exact":
            ln = np.zeros(n); fm = np.zeros(n); lnd = np.zeros(n); fmd = np.zeros(n)
            i = np.arange(n, dtype=float)
            for sh in (-n, 0, n):
                a, b = np.maximum(i, lo + sh), np.minimum(i + 1.0, hi + sh)
                on = b > a
                ad = (i == math.floor(lom + sh)).astype(float)               # 後ろの縁が、このセルの中（区間の中点で決める）
                bd = (i == math.floor(him + sh)).astype(float)               # 前の縁が、このセルの中
                ln += np.where(on, b - a, 0.0)
                fm += np.where(on, (b * b - a * a) / 2.0 - self.xc * (b - a), 0.0)
                lnd += bd - ad
                fmd += (hi + sh) * bd - (lo + sh) * ad - self.xc * (bd - ad)
            mu = eps + (1.0 - eps) * ln
            mud = (1.0 - eps) * lnd
            d = (1.0 - eps) * fm / mu
            dd = ((1.0 - eps) * fmd - mud * d) / mu
            return mu, mud, d, dd, R.flux(tm)
        s0 = np.zeros(n); s1 = np.zeros(n)
        for sh in (-n, 0, n):
            s0 += C2(hi + sh - self.xc) - C2(lo + sh - self.xc)
            s1 += B2(hi + sh - self.xc) - B2(lo + sh - self.xc)
        mu, mud = eps + (1.0 - eps) * s0, (1.0 - eps) * s1
        fa = int(math.floor(hi + 0.5 * (n - R.wb))) % n                      # 軽い相の真ん中の面
        F = np.empty(n); F[fa] = eps
        for j in range(1, n):
            f = (fa + j) % n
            F[f] = F[(f - 1) % n] - mud[f]
        return mu, mud, np.zeros(n), np.zeros(n), F

    def kbase(self, mud, F):
        n = self.n
        f = np.arange(n); L, Rr = f, (f + 1) % n
        T = np.zeros((n, n))
        if self.base == 2:
            cols, ws = (L, Rr), (0.5, 0.5)
        else:
            cols, ws = (L, Rr, (L - 1) % n, (Rr + 1) % n), (7.0 / 12.0, 7.0 / 12.0, -1.0 / 12.0, -1.0 / 12.0)
        for c, w in zip(cols, ws):
            np.add.at(T, (Rr, c), F * w)
            np.add.at(T, (L, c), -F * w)
        return T - 0.5 * np.diag(mud)

    def window(self, edge):
        e0 = math.floor(edge if self.tm is None else edge + (self.tm - self._t))
        off = np.arange(-HW, HW + 1)
        offx = np.arange(-HW - 3, HW + 4)
        return (e0 + off) % self.n, e0 + off + 0.5, (e0 + offx) % self.n, e0 + offx + 0.5

    def closure(self, K0, g, edge):
        """縁 1 つの窓の X と、γ・1ᵀq・z。"""
        mu, mud, d, dd, _ = g
        W, xw, E, xe = self.window(edge)
        y = xw + d[W] - edge
        ulin = np.zeros(self.n); ulin[E] = xe + d[E] - edge
        target = 0.5 * mud[W] * y + mu[W] * (dd[W] - 1.0)
        rho2 = target - K0[W] @ ulin
        NW = 0.5 * (K0 + K0.T)[np.ix_(W, W)]
        q = NW @ y + rho2
        gam = float(y @ q)
        if self.zk == "e":
            yc = y - y.mean(); z = yc / (yc @ yc)
        else:
            yc = y - (mu[W] @ y) / mu[W].sum(); z = mu[W] * yc / (yc @ (mu[W] * yc))
        r = q - gam * z
        Y = gam * np.outer(z, z) + np.outer(r, z) - np.outer(z, r)
        return W, Y - NW, gam, float(q.sum()), z

    def K(self, t, info=False):
        self._t = t
        g = self.geom(t)
        K0 = self.kbase(g[1], g[4])
        K = K0.copy()
        out = []
        if self.clo:
            lo, hi = self.R.lohi(t)
            for edge in (hi, lo):                                            # 前の縁・後ろの縁
                W, X, gam, a1, z = self.closure(K0, g, edge)
                K[np.ix_(W, W)] += X
                out.append((W, X, gam, a1, z))
        return (K, g, K0, out) if info else (K, g)

    def A(self, t):
        K, g = self.K(t)
        return (K - 0.5 * np.diag(g[1])) / g[0][:, None]

    def read(self, t):
        """その方式の自由度の定義の読み：exact は質量の重みの平均、b2 は中心の値。"""
        if self.rep == "exact":
            return self.R.uavg(t)
        return np.sin(self.R.k * (self.xc - t))

    def read_b2avg(self, t, nq=400):
        """配った重みの平均 `∫ρ B₂ u ÷ μ_i`（数値の積分）。"""
        n, eps, R = self.n, self.eps, self.R
        lo, hi = R.lohi(t)
        zz = (np.arange(3 * nq) + 0.5) / nq - 1.5
        x = self.xc[:, None] + zz[None, :]
        rho = np.full(x.shape, eps)
        for sh in (-n, 0, n):
            rho = np.where((x > lo + sh) & (x < hi + sh), 1.0, rho)
        w = rho * B2(zz)[None, :]
        return (w * np.sin(R.k * (x - t))).sum(1) / w.sum(1)


def run(n, ratio, phi, rep, base, clo=True, zk="e", rtol=1e-10, alt=False):
    S = Sch(n, ratio, phi, rep, base, clo, zk)
    R = S.R
    T = n / 8.0
    rd = (lambda t: S.read_b2avg(t)) if alt else S.read
    u = rd(0.0)
    S._t = 0.0
    mu0 = S.geom(0.0)[0]
    E0, umax0 = 0.5 * float(mu0 @ (u * u)), float(np.abs(u).max())
    ks = [0.0] + R.events(0.0, T) + [T]
    lam, umax, Emax = [], umax0, 0.0
    for ta, tb in zip(ks[:-1], ks[1:]):
        S.tm = 0.5 * (ta + tb)
        Kmid = S.K(S.tm)[0]
        lam.append(float(np.linalg.eigvalsh(0.5 * (Kmid + Kmid.T)).max()))
        u = solve_ivp(lambda t, yv: S.A(t) @ yv, (ta, tb), u, method="Radau", rtol=rtol, atol=1e-3 * rtol, jac=lambda t, yv: S.A(t)).y[:, -1]
        umax = max(umax, float(np.abs(u).max()))
        Emax = max(Emax, abs(0.5 * float(S.geom(tb)[0] @ (u * u)) / E0 - 1.0))
    S.tm = None
    mu = S.geom(T)[0]
    ue = rd(T)
    nr = R.near(T)
    E1 = 0.5 * float(mu @ (u * u))
    return {"linf": float(np.abs(u - ue).max()), "near": float(np.abs(u - ue)[nr].max()),
            "mass": float(np.linalg.norm(np.sqrt(mu) * (u - ue)) / np.linalg.norm(np.sqrt(mu) * ue)),
            "dE": E1 - E0, "E0": E0, "Emax": Emax, "umax": umax / umax0, "lam": max(lam) / (1.0 - S.eps) if ratio > 1.0 else max(lam), "u": u}


def dE_formula(n, ratio, phi):
    """(c) のエネルギーの変化の式：T (1 − ε)(g_前² − g_後²)(1/8 − 1/24)。"""
    R = RingX(n, ratio, phi)
    k = R.k
    gl, gt = k * math.cos(k * (R.lo0 + R.wb)), k * math.cos(k * R.lo0)
    return (n / 8.0) * (1.0 - 1.0 / ratio) * (gl * gl - gt * gt) * (1.0 / 8.0 - 1.0 / 24.0)


CELLS = {"a": ("b2", 4), "b": ("exact", 4), "c": ("b2", 2)}


def _job(arg):
    key, kw = arg
    r = run(*key, **kw)
    return (key, tuple(sorted(kw.items()))), {k: v for k, v in r.items() if k != "u"}


def _slope(a, b):
    return math.log(a / b) / math.log(2.0)


def _pool(jobs, nproc=8):
    import multiprocessing as mp
    with mp.get_context("fork").Pool(nproc) as pool:
        return dict(pool.imap_unordered(_job, sorted(jobs, key=lambda x: -x[0][0]), chunksize=1))


def _get(res, key, **kw):
    return res[(key, tuple(sorted(kw.items())))]


TOOLS = {
    "Y1": {"長さ": "N = 16・32、密度比 1e3、位相 0.5、長さ 1/8（厳密な重なりの質量・2 点・閉じ方なし）"},
    "Y2": {"長さ": "該当しない：行列の確かめ（N = 32、密度比 1e3・10、位相 3 つ、時刻 5 つ）"},
    "Y3 参照": {"長さ": "N = 16・32・64・128、密度比 1e3、位相 0.5、長さ 1/8、升目 (a)(b)(c)"},
    "Y4": {"長さ": "該当しない：行列の確かめ（N = 32、密度比 1、位相 0.5、時刻 3 つ）"},
    "S1 感度": {"長さ": "該当しない：行列の確かめ（N = 32、密度比 1e3、位相 3 つ、時刻 5 つ）"},
}

TY = "1 次元の環・密度の帯の並進・拘束なし・時間は厳密。純相は流束の形の対称な面の値（2 点／4 点）、縁の近くは補題 190-2 の閉じ方（窓 ±2）"
_NOMIN = "該当しない：B の条件（#482 7684118436）で、1 回・流す前に固定。見込みの量は、固定の前に試しで計算しない。見積もりは、順 190 の式だけ"
_FIX = {"領域": "長さ 1・周期（セルの幅 1/N）", "帯": "後ろの縁 1/8 + φ/N・幅 5/16 + 1/(2N)", "運ばれる量": "sin 2π(x − t)", "時間": "厳密（Radau・許容 1e-10）", "窓": "縁の在るセル ±2", "z": "y − ȳ を、長さの 2 乗で割った物"}


def _pred(line, est, axes, floor, ref_axes):
    return {"線": line, "見積もり": est, "感度": "S1 感度", "時刻": "長さ 1/8 だけ進んだ時刻（縁の位相は、始めと同じ）", "退化": "誤差・エネルギーの変化が、時間の積分の限り（相対 1e-7）より小さい時は、次数・比を読まない（その時は外れと数える。P2 は、小さい事そのものが線）",
            "床": floor, "型": [TY], "固定": _FIX, "軸": axes, "最小": {TY: _NOMIN}, "参照": ref_axes if isinstance(ref_axes, str) else {"道具": "Y3 参照", "範囲": ref_axes}, "切り方": "無い：全てのセル（縁の近くの L∞ だけ、読む範囲の定義）"}


PRED = {
    "P1（見積もり：窓の行は 1 次の場に厳密・通過 1 回で入る誤差は Δ² の程度）(a) 配った質量 ＋ 4 点の基 ＋ 補題の閉じ方：密度比 1e3 で、質量のノルムの次数が 1.8 以上": _pred(
        "密度比 1e3・位相 0.2・0.5・0.8・対（32 → 64）（64 → 128）：質量のノルムの次数が、6 個とも 1.8 以上",
        "行の打ち切りは 2 次の項から（1 次の場に厳密）。窓に居る時間は 5 セル分。全体で 2 次。X の軽い行の大きい成分で、係数は大きくなり得る（次数は変えない、と見ている）",
        {"密度比": [1e3], "格子": [32, 64, 128]}, 100.0, {"密度比": [1e3], "格子": [16, 32, 64, 128]}),
    "P2（見積もり：sym(K) = 0）(a)：エネルギーの変化が、時間の積分の許容の程度": _pred(
        "密度比 1e3・N = 16〜128・位相 3 つ：`|E(終わり)/E(始め) − 1| ≤ 1e-6`",
        "補題 190-2 の構成で `sym(K) = γ z zᵀ`、(a) は `γ = 0`（系 190-5）：半離散のエネルギーは厳密に保つ。残るのは、Radau の許容（1e-10）の積み上がり",
        {"密度比": [1e3], "格子": [16, 32, 64, 128]}, "該当しない：小さい事そのものが線（上限の線 1e-6 は、参照の限り 1e-7 の 10 倍）", {"密度比": [1e3], "格子": [16, 32, 64, 128]}),
    "P3（見積もり：系 190-5 の γ = (1 − ε)(1/8 − 1/24) と、厳密解の縁での傾き）(c) 配った質量 ＋ 2 点の基：エネルギーの増え方が、式のとおり": _pred(
        "密度比 1e3・N = 64・128・位相 3 つ：`ΔE ÷ ΔE_式` が、6 個とも [0.5, 2]。`ΔE_式 = T(1 − ε)(g_前² − g_後²)/12`",
        "エネルギーの率は、縁ごとに `γ ×（解の、窓の中の傾き）²`。γ は一定（前の縁 ＋・後ろの縁 −）、傾きは、解と縁が同じ速さで動くので一定。数値の解の傾きのずれは `O(Δ)`",
        {"密度比": [1e3], "格子": [64, 128]}, 1000.0, {"密度比": [1e3], "格子": [16, 32, 64, 128]}),
    "P4（見積もり：γ の、1 セルを横切る間の平均は 0）(b) 厳密な重なりの質量 ＋ 4 点の基：エネルギーの変化は、ならして 0": _pred(
        "密度比 1e3・N = 128・位相 3 つ：`|ΔE| ≤ 0.5 × |ΔE_式(c)|`",
        "前の縁の γ は `(1 − ε)[1/24 − ½(x_s − x_重心)²]`：1 セルを横切る間の積分は 0。進める長さは、セルの整数個（16）。切られたセルの質量が小さい時刻の、解の傾きの外れは、入れていない",
        {"密度比": [1e3], "格子": [128]}, "該当しない：小さい事そのものが線（比べる相手 `ΔE_式(c)` は、エネルギーの 1e-5 の程度で、参照の限り 1e-7 の 100 倍）", {"密度比": [1e3], "格子": [16, 32, 64, 128]}),
    "P5（対照 (d)。見積もり：位相の速さの誤差）密度比 1：4 点の基は 4 次、2 点の基は 2 次": _pred(
        "密度比 1・位相 0.5・N = 64 → 128 の質量のノルムの次数：4 点の基は 3.5 以上、2 点の基は [1.9, 2.1]",
        "一様な密度では、帯は何もしない（道具の行 Y4：X = 0）。中心の差分の位相の速さの誤差：4 点は `(kΔ)⁴`、2 点は `(kΔ)²`",
        {"密度比": [1.0], "格子": [64, 128]}, 100.0, "無い：密度比 1 では、系は硬くない（時間の積分の限りは、密度比 1e3 の参照の行より小さい）"),
}


def _lin_res(S, t, c0=0.7, g1=1.3):
    """閉じた後の行列の、窓の行の、1 次の場に対する残りの最大（縁ごとに）。"""
    K, g, K0, out = S.K(t, info=True)
    mu, mud, d, dd, _ = g
    lo, hi = S.R.lohi(t)
    res = 0.0
    for edge in (hi, lo):
        W, xw, E, xe = S.window(edge)
        u = np.zeros(S.n); u[E] = c0 + g1 * (xe + d[E] - edge)
        tgt = 0.5 * mud * u + mu * g1 * (dd - 1.0)
        res = max(res, float(np.abs((K @ u - tgt)[W]).max()))
    return res


def tools():
    ok = {}
    # (Y1) 順 187 の空間の模型の再現
    d1 = 0.0
    for n in (16, 32):
        r = run(n, 1e3, 0.5, "exact", 2, clo=False)
        ref = M187.space_run(n, 1e3, 0.5)
        uref = ref["g"] / np.sqrt(ref["R"].mass(n / 8.0))
        d1 = max(d1, float(np.abs(r["u"] - uref).max()))
    ok["Y1"] = d1 <= 1e-6
    print("(Y1) 厳密な重なりの質量・2 点・閉じ方なし：この台本の積分 − 順 187 の台本の積分（N = 16・32）：%.1e（線 1e-6）  %s" % (d1, "当たり" if ok["Y1"] else "外れ"), flush=True)
    # (Y2) 構成の確かめ
    w = {"率": 0.0, "流束": 0.0, "収支": 0.0, "行": 0.0, "保存": 0.0, "階数": 0.0, "a": 0.0, "c": 0.0, "b": 0.0, "q": 0.0}
    fpos, sign_ok = True, True
    for ratio in (1e3, 10.0):
        eps = 1.0 / ratio
        for phi in PHIS:
            for t in (0.13, 0.57, 1.37, 2.71, 3.9):
                for ck, (rep, base) in CELLS.items():
                    S = Sch(32, ratio, phi, rep, base)
                    K, g, K0, out = S.K(t, info=True)
                    mu, mud, d, dd, F = g
                    h = 1e-6                                                 # 打ち切りの見積もり：h²/6 × 3ε/(s + ε)⁴（s ＝ 重い部分の長さの最小 0.01、ε = 1e-3）＝ 3.4e-8。丸め：1e-16/h ＝ 1e-10
                    gp, gm = S.geom(t + h), S.geom(t - h)
                    w["率"] = max(w["率"], float(np.abs((gp[0] - gm[0]) / (2 * h) - mud).max()), float(np.abs((gp[2] - gm[2]) / (2 * h) - dd).max()))
                    fpos = fpos and bool(F.min() >= eps * (1.0 - 1e-9)) and abs(F.max() - 1.0) <= 1e-12
                    w["収支"] = max(w["収支"], float(np.abs(np.roll(F, 1) - F - mud).max()))
                    w["行"] = max(w["行"], _lin_res(S, t))
                    w["保存"] = max(w["保存"], float(np.abs(K.sum(0) + 0.5 * mud).max()), float(np.abs(K.sum(1) - 0.5 * mud).max()))
                    Ks = 0.5 * (K + K.T)
                    lo, hi = S.R.lohi(t)
                    for (W, X, gam, a1, z), edge, sgn in zip(out, (hi, lo), (1.0, -1.0)):
                        Ks = Ks.copy(); Ks[np.ix_(W, W)] -= gam * np.outer(z, z)
                        w["q"] = max(w["q"], abs(a1))
                        gn = gam / (1.0 - eps)
                        if ck == "a":
                            w["a"] = max(w["a"], abs(gn))
                        elif ck == "c":
                            w["c"] = max(w["c"], abs(gn - sgn / 12.0))
                        else:
                            cen = int(math.floor(edge)) % 32
                            xs_minus_cm = (edge - math.floor(edge) - 0.5) - d[cen]
                            w["b"] = max(w["b"], abs(gn - sgn * (1.0 / 24.0 - 0.5 * xs_minus_cm ** 2)))
                    w["階数"] = max(w["階数"], float(np.abs(Ks).max()))
    ok["Y2"] = (w["率"] <= 1e-6 and fpos and w["収支"] <= 1e-12 and w["行"] <= 1e-9 and w["保存"] <= 1e-11 and w["階数"] <= 1e-11
                and w["a"] <= 1e-10 and w["c"] <= 1e-9 and w["b"] <= 1e-8 and w["q"] <= 1e-10)
    print("(Y2) 質量の率 − 数値の微分 %.1e（1e-6）、流束は 0 以上・重い側で 1：%s、質量の率 − 流束の差 %.1e（1e-12）、窓の行の残り %.1e（1e-9）、一様な場・運動量 %.1e（1e-11）、sym(K) − Σγzzᵀ %.1e（1e-11）" % (
        w["率"], "はい" if fpos else "いいえ", w["収支"], w["行"], w["保存"], w["階数"]), flush=True)
    print("     γ：(a) |γ|/(1−ε) %.1e（1e-10）、(c) γ/(1−ε) ∓ 1/12 %.1e（1e-9）、(b) γ − 式 %.1e（1e-8）、|1ᵀq| %.1e（1e-10）  %s" % (w["a"], w["c"], w["b"], w["q"], "当たり" if ok["Y2"] else "外れ"), flush=True)
    # (Y3 参照) 時間の積分
    jobs = [((n, 1e3, 0.5, rep, base), {"rtol": tol}) for n in NS for (rep, base) in CELLS.values() for tol in (1e-10, 1e-12)]
    import multiprocessing as mp
    with mp.get_context("fork").Pool(8) as pool:
        rs = pool.starmap(_run_u, jobs)
    d3 = max(float(np.linalg.norm(rs[2 * j] - rs[2 * j + 1]) / np.linalg.norm(rs[2 * j + 1])) for j in range(len(jobs) // 2))
    ok["Y3 参照"] = d3 <= 1e-7
    print("(Y3 参照) 升目 (a)(b)(c)・N = 16〜128・密度比 1e3：Radau の許容 1e-10 と 1e-12 の、終わりの値の差（相対）の最大 %.1e（線 1e-7）  %s" % (d3, "当たり" if ok["Y3 参照"] else "外れ"), flush=True)
    # (Y4) 密度比 1
    d4x, d4k = 0.0, 0.0
    for t in (0.2, 1.1, 3.3):
        Ka, _, _, oa = Sch(32, 1.0, 0.5, "b2", 4).K(t, info=True)
        Kb, _, _, ob = Sch(32, 1.0, 0.5, "exact", 4).K(t, info=True)
        d4x = max([d4x] + [float(np.abs(o[1]).max()) for o in oa + ob])
        d4k = max(d4k, float(np.abs(Ka - Kb).max()))
    ok["Y4"] = d4x <= 1e-12 and d4k <= 1e-12
    print("(Y4) 密度比 1：閉じ方 X の最大 %.1e（1e-12）、2 つの質量の表し方の行列の差 %.1e（1e-12）  %s" % (d4x, d4k, "当たり" if ok["Y4"] else "外れ"), flush=True)
    # (S1 感度) 閉じ方を外すと、行は厳密でない
    s1 = min(_lin_res(Sch(32, 1e3, phi, "b2", 4, clo=False), t) for phi in PHIS for t in (0.13, 0.57, 1.37, 2.71, 3.9))
    ok["S1 感度"] = s1 >= 1e-3
    print("(S1 感度) 閉じ方を外した (a)：窓の行の、1 次の場に対する残りの最大（位相・時刻ごとの最小）%.3e（1e-3 以上）  %s" % (s1, "当たり" if ok["S1 感度"] else "外れ"), flush=True)
    return ok


def _run_u(key, kw):
    return run(*key, **kw)["u"]


def _all():
    jobs = [((n, 1e3, p, rep, base), {}) for (rep, base) in CELLS.values() for p in PHIS for n in NS]
    jobs += [((n, 1.0, 0.5, "b2", base), {}) for base in (4, 2) for n in NS]
    return _pool(jobs)


def main():
    keys = list(PRED)
    res = _all()
    out = {}
    # P1
    sl = []
    for p in PHIS:
        e = [_get(res, (n, 1e3, p, "b2", 4))["mass"] for n in (32, 64, 128)]
        sl += [_slope(e[0], e[1]), _slope(e[1], e[2])]
    lim = 1e-7
    deg = any(_get(res, (n, 1e3, p, "b2", 4))["mass"] < lim for p in PHIS for n in (32, 64, 128))
    out[keys[0]] = bool(min(sl) >= 1.8 and not deg)
    print("P1：(a)・密度比 1e3：質量のノルムの次数（位相 0.2・0.5・0.8 × 対 2 つ）%s（線：6 個とも 1.8 以上）%s  %s" % (
        "・".join("%.2f" % s for s in sl), "（退化：誤差が積分の限りより小さい）" if deg else "", "当たり" if out[keys[0]] else "外れ"))
    # P2
    e2 = max(max(abs(_get(res, (n, 1e3, p, "b2", 4))["dE"] / _get(res, (n, 1e3, p, "b2", 4))["E0"]), _get(res, (n, 1e3, p, "b2", 4))["Emax"]) for p in PHIS for n in NS)
    out[keys[1]] = bool(e2 <= 1e-6)
    print("P2：(a)・密度比 1e3：エネルギーの変化（終わりと、事象の時刻ごとの最大。相対）の最大 %.1e（線 1e-6）  %s" % (e2, "当たり" if out[keys[1]] else "外れ"))
    # P3
    r3 = [_get(res, (n, 1e3, p, "b2", 2))["dE"] / dE_formula(n, 1e3, p) for n in (64, 128) for p in PHIS]
    out[keys[2]] = bool(all(0.5 <= x <= 2.0 for x in r3))
    print("P3：(c)・密度比 1e3：ΔE ÷ ΔE_式（N = 64・128 × 位相 3 つ）%s（線：6 個とも [0.5, 2]）  %s" % ("・".join("%.3f" % x for x in r3), "当たり" if out[keys[2]] else "外れ"))
    # P4
    r4 = [abs(_get(res, (128, 1e3, p, "exact", 4))["dE"]) / abs(dE_formula(128, 1e3, p)) for p in PHIS]
    out[keys[3]] = bool(max(r4) <= 0.5)
    print("P4：(b)・密度比 1e3・N = 128：|ΔE| ÷ |ΔE_式(c)|（位相 3 つ）%s（線：0.5 以下）  %s" % ("・".join("%.3f" % x for x in r4), "当たり" if out[keys[3]] else "外れ"))
    # P5
    s4 = _slope(_get(res, (64, 1.0, 0.5, "b2", 4))["mass"], _get(res, (128, 1.0, 0.5, "b2", 4))["mass"])
    s2 = _slope(_get(res, (64, 1.0, 0.5, "b2", 2))["mass"], _get(res, (128, 1.0, 0.5, "b2", 2))["mass"])
    out[keys[4]] = bool(s4 >= 3.5 and 1.9 <= s2 <= 2.1)
    print("P5：密度比 1・N = 64 → 128 の質量のノルムの次数：4 点の基 %.2f（線 3.5 以上）、2 点の基 %.2f（線 [1.9, 2.1]）  %s" % (s4, s2, "当たり" if out[keys[4]] else "外れ"))
    a_word = "届く" if (out[keys[0]] and out[keys[1]]) else ("届かない" if min(sl) <= 1.5 else "決まらない")
    t_word = "理論のとおり" if (out[keys[2]] and out[keys[3]]) else "理論の側を見直す"
    print("できあがりの語：(a) ＝ %s。理論 ＝ %s（道具の行 Y2 の符号は、`--tools` の出力）" % (a_word, t_word))
    return out


def measure_table():
    """測るだけ：4 升目の、3 つのノルムの誤差と次数・sym(K) の最大の固有値・重みなしの速度の最大・エネルギーの変化。順 187 の記録（2 点・閉じ方なし）を並べる。"""
    res = _all()
    ref = _pool([((n, 1e3, p, "exact", 2), {"clo": False}) for p in PHIS for n in NS])
    labs = {"a": "(a) 配った質量 ＋ 4 点 ＋ 閉じ方", "b": "(b) 厳密な重なり ＋ 4 点 ＋ 閉じ方", "c": "(c) 配った質量 ＋ 2 点 ＋ 閉じ方"}
    for p in PHIS:
        for ck, (rep, base) in CELLS.items():
            rr = [_get(res, (n, 1e3, p, rep, base)) for n in NS]
            for key, lab in (("mass", "質量のノルム"), ("near", "縁から 1/16 の内の L∞"), ("linf", "全体の L∞")):
                e = [r[key] for r in rr]
                print("密度比 1e3・位相 %.1f・%s・%s｜%s｜次数 %s" % (p, labs[ck], lab, "・".join("%.3e" % x for x in e), "・".join("%.2f" % _slope(a, b) for a, b in zip(e[:-1], e[1:]))), flush=True)
            print("    sym(K) の最大の固有値 ÷ (1−ε)（区間の中点の最大）%s｜重みなしの速度の最大（始めに対する比）%s｜ΔE/E₀ %s｜ΔE ÷ ΔE_式(c) %s" % (
                "・".join("%.2e" % r["lam"] for r in rr), "・".join("%.3f" % r["umax"] for r in rr), "・".join("%+.2e" % (r["dE"] / r["E0"]) for r in rr),
                "・".join("%+.3f" % (r["dE"] / dE_formula(n, 1e3, p)) for r, n in zip(rr, NS))), flush=True)
        rr = [_get(ref, (n, 1e3, p, "exact", 2), clo=False) for n in NS]
        for key, lab in (("mass", "質量のノルム"), ("near", "縁から 1/16 の内の L∞")):
            e = [r[key] for r in rr]
            print("密度比 1e3・位相 %.1f・（順 187 の形：厳密な重なり ＋ 2 点・閉じ方なし）・%s｜%s｜次数 %s" % (p, lab, "・".join("%.3e" % x for x in e), "・".join("%.2f" % _slope(a, b) for a, b in zip(e[:-1], e[1:]))), flush=True)
    for base in (4, 2):
        e = [_get(res, (n, 1.0, 0.5, "b2", base))["mass"] for n in NS]
        print("(d) 密度比 1・位相 0.5・%d 点の基・質量のノルム｜%s｜次数 %s" % (base, "・".join("%.3e" % x for x in e), "・".join("%.2f" % _slope(a, b) for a, b in zip(e[:-1], e[1:]))), flush=True)


def measure_alt():
    """測るだけ（見込みなし）：(a) を、(1) 配った重みの平均の読みで、(2) 質量の重みの z で。"""
    jobs = [((n, 1e3, p, "b2", 4), kw) for p in PHIS for n in NS for kw in ({"alt": True}, {"zk": "m"})]
    res = _pool(jobs)
    for kw, lab in (({"alt": True}, "配った重みの平均の読み"), ({"zk": "m"}, "質量の重みの z")):
        for p in PHIS:
            rr = [_get(res, (n, 1e3, p, "b2", 4), **kw) for n in NS]
            for key, nm in (("mass", "質量のノルム"), ("near", "縁から 1/16 の内の L∞")):
                e = [r[key] for r in rr]
                print("(a)・%s・位相 %.1f・%s｜%s｜次数 %s" % (lab, p, nm, "・".join("%.3e" % x for x in e), "・".join("%.2f" % _slope(a, b) for a, b in zip(e[:-1], e[1:]))), flush=True)
            print("    重みなしの速度の最大（始めに対する比）%s｜ΔE/E₀ %s" % ("・".join("%.3f" % r["umax"] for r in rr), "・".join("%+.2e" % (r["dE"] / r["E0"]) for r in rr)), flush=True)


if __name__ == "__main__":
    entry12(tools, main, {"table": measure_table, "alt": measure_alt}, PRED, TOOLS, __file__)
