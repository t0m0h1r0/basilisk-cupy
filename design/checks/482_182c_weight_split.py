"""#482 順 182 の取り直し（B の #482 7676802691。C の代数の確かめ 7676791628 を受けた 1 回。行：G2・G7 → CCD）：順 182 の局所の形 LOCw を、**分ける時刻だけ替えて**流す。
`design/482_182_local_exponent.md` の 182.9 節。門つき（`_template.entry12`）。1 回だけ（B の打ち切り：この 1 回で終わり）。
**方式（同一性）**：順 182 と同じ半離散の系（既に在る帯の並進の模型：N = 32・波数 4・粘性 0・格子にそろう帯・拘束つき・運ぶ値は両側の平均〔歪対称〕）・同じ窓の座標・同じ因子（窓の塊の 2 段目の指数 L ＋ 残りの積分の Cayley 変換 G）。
  **CCD ではない・CCD から導いた作用素でもない。試作のソルバーの結果ではない。提供側の値の方式でもない。採用の提案ではない。**
定義（文書 182.9 節）
  重み：`W(t) = ∫_{t_a}^{t} ‖(A_T)_II(θ)‖_F dθ`（窓の塊の生成子の大きさ：窓の中の量だけ。C の代数の模型 `A = f(t)(α + ρ)` では `∫ f` に比例）。`t(w)` ＝ `W(t) = w W(t_b)` の解（w ∈ [0, 1]）。
  重みの変数での対称な 1 段 `S[w_a → w_b]`：`w_m = (w_a + w_b)/2`、`S = L[t(w_m) → t(w_b)] · G[t(w_a) → t(w_b)] · L[t(w_a) → t(w_m)]`（`w_b < w_a` の時は、時間を戻る向きの積分）。
  LOCwh（B の (1)）：`S[0 → 1]`：**重みの半分の時刻で分けた対称な並び**。因子は、順 182 の LOCw と同じ数（L 2 回・G 1 回）。
  LOCws（B の (2)）：重みの変数での **4 次の合成**。`s = 1/(4 − 4^{1/3})`、`S[1−s → 1] · S[1−2s → 1−s] · S[2s → 1−2s] · S[s → 2s] · S[0 → s]`（Suzuki の 5 段：L 10 回・G 5 回）。
    〔B・C の文は「4 次の合成」。C の代数の確かめは Yoshida の 3 段。3 段は、途中の端が `w = 1.35`（区間の外：次の事象の向こう）へ出るので、ここでは、端が全て [0, 1] の中に在る 5 段を取った（流す前の選び）。〕
  LOCwm：順 182 の形（時間の中点で分ける）。道具の行 V2 だけに使う（新しい求積で、順 182 の記録を再現する）。
  求積：順 182 は、区間の両端へ細かくした点（320 点）。ここでは、**事象の時刻**（質量の式が替わる時刻：`1/√(ε + τ)` の出どころ）へ向けて幅を 4 倍ずつにした小さい区間ごとの Gauss–Legendre 10 点（同じ並びを、事象の間の 1 セルに当て、
    積分の範囲に入る分だけ使う）。点の数を減らす為（合成の段が 5 倍）。道具の行 V2 で、順 182 の記録を再現する事を確かめる。
配置・物差し・参照・次数の定義：順 182 と同じ（密度比 1e3・1e6、帯の位置 0 と k/7 の平均、擾乱 L・S、1 セル、C = 1/4〜1/64、質量のノルム、`3 × 1e-8` より小さい誤差は読まない）。対照：CAY1・MAG2（順 182 と同じ作り）。
**見込み・読み方・打ち切り（流す前に固定。見込みの量〔LOCwh・LOCws の誤差〕は、試しで 1 度も計算していない：B の条件）**
  見積もり：(お1) C の代数（同じ時間の形を持つ時）：時間の中点の並びは事象 1 つにつき刻みの 1 次、重みの半分なら 1.5 次、4 次の合成なら 2.5 次。(お2) 順 182 の記録で、この仕組みと矛盾しないのは、密度比 1e3・擾乱 L・位置 0（1.19・1.27）。
       次数が 1 を割る升目（密度比 1e6 の全て・擾乱 S）は、この仕組みでは説明できない（D の 182.5 節・C の (3)：C の模型では、重みの半分で分けても変わらない）。
  P1：LOC2h（密度比 1e3・擾乱 L・位置 0）の `p₂` が 1.42 以上（順 182 の記録 1.27 から 0.15 以上 上がる。見積もり：1 次の項が消えて 1.5）。
  P2：LOC2h（密度比 1e6・擾乱 S・位置 0）の `p₂` が 0.8 未満（順 182 の記録 0.50 のまま：分ける時刻では直らない）。
  予想する語（流す前の書き置き）：(は)（升目で分かれる：擾乱 L・位置 0 は上がり、1 を割っていた升目は変わらない）。4 次の合成が、1 を割っていた升目を直すかは、分からない。
  読み方（B の 3 つ。測るだけの行 `tab`。升目 ＝ 密度比 2 × 擾乱 2 × 位置 2 種の 8 つ。**LOC2 で読む**。LOC1 は並べ、語が違えば書く）。形が升目で「CAY1 を超える」＝ `min(p₁, p₂) ≥`（CAY1 の `min(p₁, p₂)`）かつ
       `e(1/64) ≤`（CAY1 の `e(1/64)`）。上から順に当てる：
       読めた升目が半分より少ない →「読めない」。
       LOC2h・LOC2s とも、8 升目の全てで CAY1 を超え、かつ、LOC2s の `min(p₁, p₂) ≥ 2.0` の升目が 1 つ以上 →「**(い) 分ける時刻の事（直る）**」。
       LOC2h・LOC2s とも、8 升目の全てで `min(p₁, p₂) < 1.4` →「**(ろ) 変わらない（この族では直らない）**」：この族の局所化を閉じる（B の決め）。
       どちらでもない →「**(は) 升目で分かれる**」：升目ごとに、どの形が CAY1 を超え・1.4 以上・2.0 以上かを並べる。
  数える物（測るだけの行 `tab` の終わり）：1 区間あたりの、局所の指数の回数と、全体の解き（G）の回数。保つ量（`Σ m u²`・拘束：作りから）。
  打ち切り：この 1 回で終わり。P1・P2 が外れても、`tab` は 1 回 流して記録する。道具の行が外れたら、流さない。
道具の行（`--tools`）
  (V1) 答えの分かっている行（C の代数：#482 7676791628）：乱数の歪対称の α（窓の塊）・ρ（残り）と `f = 1/√(ε + τ)`（ε = 1e-9）で、`A = f (α + ρ)`。厳密な写像 `exp(∫f (α + ρ))` との差の、Δ = 1e-2・1e-3・1e-4 の傾き：
       時間の中点 0.9〜1.1、重みの半分 1.4〜1.6、4 次の合成 2.3〜2.7（C の数：1.01・1.00／1.49・1.50／Yoshida で 2.45・2.49）。α・ρ は、2 ノルムを 1 にそろえる（線の見積もり：Δ = 1e-2 で重み `w = 2√Δ = 0.2`。
       時間の中点の主な項 `0.83 Δ ‖[α, ρ]‖` に対して、次の項は `w³/12` の程度 ＝ 7e-4：傾きのずれは 0.1 より小さい）。
       〔流す前の試しでの直し（開示）：最初の下書きは、α・ρ の大きさをそろえていなかった（乱数のまま：ノルム 5 前後）。道具の行の試しで、時間の中点の傾きが 1.16・1.04：粗い側の 1.16 が線 1.1 を超えた
        （`w ‖α‖` が 1 の程度で、漸近の範囲の外。C の数の線を、自分の行列の大きさの見積もりなしに写していた）。⇒ 大きさを 1 にそろえた。この試しで見たのは、代数の模型の数だけ（帯の模型の LOCwh・LOCws の誤差は、見ていない）。〕
  (V2) 答えの分かっている行（求積の取り替え）：LOC2m（時間の中点・新しい求積）が、順 182 の記録（密度比 1e3・擾乱 L・位置 0 の LOC2：C = 1/4 で 5.741e-03、1/16 で 1.095e-03）を、1％ 以内で再現する。MAG2 も（1.974e-04・4.915e-06）。
  (V3 参照) 窓の座標の Radau（許容 1e-13）と、順 181 の参照の差 ≤ 1e-8。密度比 1e3・1e6、位置 0・3/7、w = 2・1、擾乱 L・S（4 本）。
  (V4) 作り：重みの時計（`W(t(w)) = w W(t_b)`：差 ≤ 1e-9 × `W(t_b)`、`t(w)` は w について増える）。合成の割合の和 1・端が [0, 1] の中。LOCwh・LOCws の 1 区間の写像の `UᵀU − I` ≤ 1e-10。密度比 1e6・位置 3/7・C = 1/4 の全ての区間・w = 1・2。
  (S1 感度) 物差しが次数を見る：MID の誤差（密度比 1e3・擾乱 L・位置 0・C = 1/16）が、MAG2 の 3 倍以上。
"""
from __future__ import annotations

import importlib.util
import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
from scipy.linalg import expm  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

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


M182 = _load("m182_182c", "482_182_local_exponent.py")
M181 = M182.M181
Sys, omega, ref_map, Win, curl_basis, cay = M182.Sys, M182.omega, M182.ref_map, M182.Win, M182.curl_basis, M182.cay
s_pair, u0_of, mnorm, to_u, orders, radau_T = M182.s_pair, M182.u0_of, M182.mnorm, M182.to_u, M182.orders, M182.radau_T
CS, APH, WS, DREF = M182.CS, M182.APH, M182.WS, M182.DREF
BRK = np.array(M181._brk)
XG, WG = np.polynomial.legendre.leggauss(10)
SZ = 1.0 / (4.0 - 4.0 ** (1.0 / 3.0))
SUZ = (0.0, SZ, 2.0 * SZ, 1.0 - 2.0 * SZ, 1.0 - SZ, 1.0)
FORMS = ("CAY1", "LOC1h", "LOC2h", "LOC1s", "LOC2s", "MAG2")


def panels(te0, te1, xa, xb):
    """`[min, max]` の中の、事象の時刻 te0・te1 へ向けて細かくした小さい区間の端（昇順）。"""
    lo, hi = (xa, xb) if xa <= xb else (xb, xa)
    bk = te0 + (te1 - te0) * BRK
    tol = 1e-13 * (te1 - te0)
    inner = bk[(bk > lo + tol) & (bk < hi - tol)]
    return np.concatenate([[lo], inner, [hi]])


def nodes(te0, te1, xa, xb):
    """`∫_{xa}^{xb}` の点と重み（xa から xb の順。xb < xa なら重みは負）。"""
    p = panels(te0, te1, xa, xb)
    t = np.concatenate([a + (b - a) * 0.5 * (XG + 1.0) for a, b in zip(p[:-1], p[1:])])
    w = np.concatenate([(b - a) * 0.5 * WG for a, b in zip(p[:-1], p[1:])])
    if xb < xa:
        return t[::-1], -w[::-1]
    return t, w


def mag2q(Af, xa, xb, d, te0, te1):
    acc = np.zeros((d, d))
    O2 = np.zeros((d, d))
    for t_, w_ in zip(*nodes(te0, te1, xa, xb)):
        A = Af(t_)
        O2 += 0.5 * w_ * (A @ acc - acc @ A)
        acc = acc + w_ * A
    return acc + O2


def clock(Af, ta, tb, te0, te1):
    """重みの時計：`t(w)`（w ∈ [0, 1]）と、`W(t)`。"""
    p = panels(te0, te1, ta, tb)
    f = lambda t: float(np.linalg.norm(Af(t)))                               # noqa: E731

    def part(a, b):
        return float(sum((b - a) * 0.5 * w_ * f(a + (b - a) * 0.5 * (x_ + 1.0)) for x_, w_ in zip(XG, WG)))
    cum = np.concatenate([[0.0], np.cumsum([part(a, b) for a, b in zip(p[:-1], p[1:])])])

    def W(t):
        k = int(min(max(np.searchsorted(p, t, side="right") - 1, 0), p.size - 2))
        return float(cum[k] + part(p[k], t))

    def t_of(w):
        if w <= 0.0:
            return ta
        if w >= 1.0:
            return tb
        tg = w * cum[-1]
        k = int(min(max(np.searchsorted(cum, tg, side="right") - 1, 0), p.size - 2))
        return float(brentq(lambda t: cum[k] + part(p[k], t) - tg, p[k], p[k + 1], xtol=1e-15 * (tb - ta) + 1e-18, rtol=1e-15))
    return t_of, W, float(cum[-1])


def sym_step(AIf, ATf, d, nz, xa, xm, xb, te0, te1):
    """重みの変数での対称な 1 段：`L[xm → xb] · G[xa → xb] · L[xa → xm]`。"""
    U1 = expm(mag2q(AIf, xa, xm, d, te0, te1))
    U2 = expm(mag2q(AIf, xm, xb, d, te0, te1))
    OR = np.zeros((nz, nz))
    for t_, w_ in zip(*nodes(te0, te1, xa, xb)):
        OR += w_ * ATf(t_)
    OR[:d, :d] = 0.0
    U = cay(OR)
    U[:, :d] = U[:, :d] @ U1
    U[:d, :] = U2 @ U[:d, :]
    return U


def compose(AIf, ATf, d, nz, ta, tb, te0, te1, kind):
    """1 区間の写像（座標 g）。kind："m"（時間の中点）・"h"（重みの半分）・"s"（重みの変数での 4 次の合成）。"""
    if kind == "m":
        return sym_step(AIf, ATf, d, nz, ta, 0.5 * (ta + tb), tb, te0, te1)
    t_of = clock(AIf, ta, tb, te0, te1)[0]
    if kind == "h":
        return sym_step(AIf, ATf, d, nz, ta, t_of(0.5), tb, te0, te1)
    U = np.eye(nz)
    for wa, wb in zip(SUZ[:-1], SUZ[1:]):
        U = sym_step(AIf, ATf, d, nz, t_of(wa), t_of(0.5 * (wa + wb)), t_of(wb), te0, te1) @ U
    return U


def event_cell(Sy, ta, tb):
    te0 = math.floor(Sy.a + 0.5 * (ta + tb)) - Sy.a
    return te0, te0 + 1.0


def loc_piece(Wn, ta, tb, kind):
    Sy = Wn.Sy
    te0, te1 = event_cell(Sy, ta, tb)
    U = compose(Wn.AII, lambda t: Wn.tco(t)[2], Wn.d, Wn.nz, ta, tb, te0, te1, kind)
    return Wn.Z @ Wn.tco(tb)[1] @ U @ Wn.tco(ta)[0] @ Wn.Zp, U


_RUN = {}


def run_key(ratio, a, Cs=CS, kinds=("h", "s"), ws=WS):
    Sy = Sys(ratio, a)
    Cb = curl_basis(Sy.B)
    nu = 4 * Sy.n
    I = np.eye(Sy.nz)
    out = {"u0": {ic: u0_of(Sy, ic) for ic in ("L", "S")}}
    Ur = I.copy()
    for k in range(4):
        Ur = ref_map(Sy, k * 0.25, (k + 1) * 0.25) @ Ur
    Pr = to_u(Sy, 0.0, 1.0, Ur)
    out["ref"] = {ic: Pr @ out["u0"][ic] for ic in ("L", "S")}
    loc = ["LOC%d%s" % (w, kd) for w in ws for kd in kinds]
    forms = ["MID", "CAY1", "MAG2"] + loc
    for C in Cs:
        n = int(round(1.0 / C))
        acc = {f: np.eye(nu) for f in forms}
        for k in range(n):
            for ta, tb in Sy.pieces(k * C, (k + 1) * C):
                rt = Sy.rates(ta, tb)
                S0, Si1 = s_pair(Sy, ta)[0], s_pair(Sy, tb)[1]
                Am = Sy.Ac(0.5 * (ta + tb), rt[2], rt[3])
                O1, O12 = omega(Sy, ta, tb, True, rt=rt)
                for f, U in (("MID", cay((tb - ta) * Am)), ("CAY1", cay(O1)), ("MAG2", expm(O12))):
                    acc[f] = (Sy.Z @ Si1 @ U @ S0 @ Sy.Z.T) @ acc[f]
                for w in ws:
                    Wn = Win(Sy, Cb, ta, tb, w, rt=rt)
                    for kd in kinds:
                        acc["LOC%d%s" % (w, kd)] = loc_piece(Wn, ta, tb, kd)[0] @ acc["LOC%d%s" % (w, kd)]
        for f in forms:
            for ic in ("L", "S"):
                out[(f, C, ic)] = acc[f] @ out["u0"][ic]
    return out


def _job(arg):
    key, Cs, kinds, ws = arg
    return key, run_key(key[0], key[1], Cs, kinds, ws)


def many(keys):
    import multiprocessing as mp
    keys = [k for k in dict.fromkeys(keys) if k not in _RUN]
    if keys:
        with mp.get_context("fork").Pool(min(8, len(keys))) as pool:
            for k, v in pool.imap_unordered(_job, [(k, CS, ("h", "s"), WS) for k in keys], chunksize=1):
                _RUN[k] = v
    return _RUN


def err(ratio, a, form, C, ic):
    r = _RUN[(ratio, a)]
    return mnorm(Sys(ratio, a), 1.0, r[(form, C, ic)] - r["ref"][ic])


def cell(ratio, ic, form, cls):
    poss = (0.0,) if cls == "0" else APH
    return [float(np.sqrt(np.mean([err(ratio, a, form, C, ic) ** 2 for a in poss]))) for C in CS]


def algebra_slopes():
    """C の代数の模型：`A = f (α + ρ)`、`f = 1/√(ε + τ)`。3 つの並びの、厳密な写像との差と傾き。"""
    rng = np.random.default_rng(11)
    d, nz, eps = 5, 10, 1e-9
    a = rng.standard_normal((d, d))
    al = np.zeros((nz, nz))
    al[:d, :d] = a - a.T
    al /= float(np.linalg.norm(al, 2))                                       # 大きさ 1（Δ = 1e-2 で、重み w = 0.2 が小さい側に在るように）
    r = rng.standard_normal((nz, nz))
    ro = r - r.T
    ro[:d, :d] = 0.0
    ro /= float(np.linalg.norm(ro, 2))
    f = lambda t: 1.0 / math.sqrt(eps + t)                                   # noqa: E731
    res = {}
    for kind in ("m", "h", "s"):
        e = []
        for dl in (1e-2, 1e-3, 1e-4):
            U = compose(lambda t: f(t) * al[:d, :d], lambda t: f(t) * (al + ro), d, nz, 0.0, dl, 0.0, 1.0, kind)
            w = 2.0 * (math.sqrt(eps + dl) - math.sqrt(eps))
            e.append(float(np.linalg.norm(U - expm(w * (al + ro)), 2)))
        res[kind] = (e, [math.log10(e[0] / e[1]), math.log10(e[1] / e[2])])
    return res


TOOLS = {
    "V1": {"長さ": "該当しない：1 区間の写像の代数（Δ = 1e-2・1e-3・1e-4 の 3 つ。傾きは、隣り合う 2 組）"},
    "V2": {"長さ": "N = 32、密度比 1e3、位置 0、擾乱 L、C = 1/4・1/16、1 セル"},
    "V3 参照": {"長さ": "N = 32、密度比 1e3・1e6、位置 0・3/7、w = 2・1、擾乱 L・S、1 セル"},
    "V4": {"長さ": "N = 32、密度比 1e6、位置 3/7、C = 1/4 の全ての区間、w = 1・2"},
    "S1 感度": {"長さ": "N = 32、密度比 1e3、擾乱 L、位置 0、C = 1/16、1 セル"},
}

TY = "帯の並進の模型（N = 32・拘束つき・両側の平均〔歪対称〕）。窓の中の循環の部分空間の上の指数と、残りの Cayley 変換を、窓の生成子の重みの変数で並べた形（LOCwh・LOCws）"
_FIX = {"格子": "N = 32・波数 4", "帯": "幅 N/4", "運ぶ値": "両側の平均", "拘束": "在る（離散の発散 0）", "窓の幅": "質量の変わる節点の列 ± 2 列（LOC2）", "重み": "窓の塊の生成子の Frobenius のノルムの積分",
        "求積": "事象の時刻へ向けて細かくした小さい区間ごとの Gauss–Legendre 10 点"}
_NOMIN = "該当しない：B の条件（#482 7676802691）で、見込みの量を、固定の前に試しで計算しない。見積もりは、C の代数（7676791628）と、順 182 の記録の数だけ"
_REF = {"道具": "V3 参照", "範囲": {"密度比": [1e3, 1e6], "位置": [0.0, 3.0 / 7.0]}}

PRED = {
    "P1（見積もり：(お1)(お2)。1 次の項が消える）LOC2h の細かい側の次数は、1.42 以上": {
        "線": "密度比 1e3・擾乱 L・位置 0：LOC2h の `p₂ ≥ 1.42`",
        "見積もり": "C の代数：重みの半分で分けると 1.5 次。順 182 の記録（時間の中点）は 1.27：0.15 以上 上がる",
        "感度": "S1 感度", "時刻": "1 セル進んだ時刻（位置 0：事象が始めと終わりの時刻に在る配置。位置 k/7 は `tab` で並べる）",
        "退化": "誤差が `3 × 1e-8` より小さい時は読めない（外れと数える）", "床": 1000.0,   # 読む量の最小（順 182 の LOC2 の C = 1/64 の記録 1.9e-04 の 1/10 と見て 2e-05）÷ 参照の限り 1e-8 の、半分
        "型": [TY], "固定": dict(_FIX), "軸": {"密度比": [1e3], "位置": [0.0]}, "最小": {TY: _NOMIN}, "参照": _REF,
        "切り方": "無い：拘束の空間の全ての成分のノルム",
    },
    "P2（見積もり：(お2)。1 を割る升目は、この仕組みでは説明できない）LOC2h の細かい側の次数は、0.8 未満のまま": {
        "線": "密度比 1e6・擾乱 S・位置 0：LOC2h の `p₂ < 0.8`",
        "見積もり": "順 182 の記録（時間の中点）は 0.50。C の拘束なしの模型では、重みの半分で分けても変わらない（7676791628 の (3)）",
        "感度": "S1 感度", "時刻": "1 セル進んだ時刻（P1 と同じ配置）",
        "退化": "誤差が `3 × 1e-8` より小さい時は読めない（外れと数える）", "床": 1e4,      # 順 182 の記録 4.7e-03 の 1/10 と見て 4.7e-04 ÷ 1e-8 の、1/5
        "型": [TY], "固定": dict(_FIX), "軸": {"密度比": [1e6], "位置": [0.0]}, "最小": {TY: _NOMIN}, "参照": _REF,
        "切り方": "無い：拘束の空間の全ての成分のノルム",
    },
}


def tools():
    import multiprocessing as mp
    ok = {}
    al = algebra_slopes()
    ok["V1"] = all(0.9 <= x <= 1.1 for x in al["m"][1]) and all(1.4 <= x <= 1.6 for x in al["h"][1]) and all(2.3 <= x <= 2.7 for x in al["s"][1])
    print("(V1) 代数の模型（差｜傾き）：時間の中点 %s｜%s、重みの半分 %s｜%s、4 次の合成 %s｜%s  %s" % (
        "・".join("%.2e" % x for x in al["m"][0]), "・".join("%.2f" % x for x in al["m"][1]), "・".join("%.2e" % x for x in al["h"][0]), "・".join("%.2f" % x for x in al["h"][1]),
        "・".join("%.2e" % x for x in al["s"][0]), "・".join("%.2f" % x for x in al["s"][1]), "当たり" if ok["V1"] else "外れ"), flush=True)
    jobs = [(1e3, 0.0, 2, "L"), (1e3, 3.0 / 7.0, 1, "S"), (1e6, 0.0, 1, "S"), (1e6, 3.0 / 7.0, 2, "L")]
    with mp.get_context("fork").Pool(8) as pool:
        fut = pool.apply_async(run_key, (1e3, 0.0, (0.25, 1.0 / 16), ("m",), (2,)))
        refs = dict(pool.imap_unordered(_job, [((r_, a_), (), (), ()) for r_, a_ in [(1e3, 3.0 / 7.0), (1e6, 0.0), (1e6, 3.0 / 7.0)]], chunksize=1))
        rad = dict(pool.imap_unordered(radau_T, jobs, chunksize=1))
        r0 = fut.get()
    refs[(1e3, 0.0)] = r0
    S0 = Sys(1e3, 0.0)
    ev = {(f, C): mnorm(S0, 1.0, r0[(f, C, "L")] - r0["ref"]["L"]) for f in ("LOC2m", "MAG2", "MID") for C in (0.25, 1.0 / 16)}
    rec = {("LOC2m", 0.25): 5.741e-03, ("LOC2m", 1.0 / 16): 1.095e-03, ("MAG2", 0.25): 1.974e-04, ("MAG2", 1.0 / 16): 4.915e-06}
    ok["V2"] = all(abs(ev[k] / v - 1.0) <= 0.01 for k, v in rec.items())
    print("(V2) 新しい求積での LOC2m（時間の中点）：C = 1/4 %.3e（順 182 の記録 5.741e-03）、1/16 %.3e（記録 1.095e-03）。MAG2：%.3e・%.3e（記録 1.974e-04・4.915e-06）  %s" % (
        ev[("LOC2m", 0.25)], ev[("LOC2m", 1.0 / 16)], ev[("MAG2", 0.25)], ev[("MAG2", 1.0 / 16)], "当たり" if ok["V2"] else "外れ"), flush=True)
    dr, outs = 0.0, []
    for (ratio, a, w, ic), u in rad.items():
        d = mnorm(Sys(ratio, a), 1.0, u - refs[(ratio, a)]["ref"][ic])
        dr = max(dr, d)
        outs.append("%g・%.2f・w%d・%s %.1e" % (ratio, a, w, ic, d))
    ok["V3 参照"] = dr <= DREF
    print("(V3 参照) 窓の座標の Radau − 順 181 の参照：%s（最大 %.1e。線 1e-8）  %s" % ("｜".join(sorted(outs)), dr, "当たり" if ok["V3 参照"] else "外れ"), flush=True)
    S6 = Sys(1e6, 3.0 / 7.0)
    C6 = curl_basis(S6.B)
    wc = wm = wo = 0.0
    for k in range(4):
        for ta, tb in S6.pieces(k * 0.25, (k + 1) * 0.25):
            rt = S6.rates(ta, tb)
            te0, te1 = event_cell(S6, ta, tb)
            for w in WS:
                Wn = Win(S6, C6, ta, tb, w, rt=rt)
                t_of, W, Wt = clock(Wn.AII, ta, tb, te0, te1)
                ts = [t_of(x) for x in (0.1, SZ, 0.5, 1.0 - SZ, 0.9)]
                wc = max(wc, max(abs(W(t) - x * Wt) for t, x in zip(ts, (0.1, SZ, 0.5, 1.0 - SZ, 0.9))) / Wt)
                wm = max(wm, max(0.0, max(-(b - a) for a, b in zip([ta] + ts, ts + [tb])) / (tb - ta)))
                for kd in ("h", "s"):
                    U = loc_piece(Wn, ta, tb, kd)[1]
                    wo = max(wo, float(np.abs(U.T @ U - np.eye(Wn.nz)).max()))
    ssum = abs(sum(b - a for a, b in zip(SUZ[:-1], SUZ[1:])) - 1.0)
    inside = all(-1e-15 <= x <= 1.0 + 1e-15 for x in SUZ)
    ok["V4"] = wc <= 1e-9 and wm == 0.0 and wo <= 1e-10 and ssum <= 1e-14 and inside
    print("(V4) 重みの時計：`W(t(w)) − w W`（÷ W）%.1e、`t(w)` が戻る量 %.1e。合成の割合の和 − 1 %.1e・端は [0, 1] の中：%s（%s）。1 区間の写像の `UᵀU − I` %.1e  %s" % (
        wc, wm, ssum, "はい" if inside else "いいえ", "・".join("%.4f" % x for x in SUZ), wo, "当たり" if ok["V4"] else "外れ"), flush=True)
    ok["S1 感度"] = ev[("MID", 1.0 / 16)] >= 3.0 * ev[("MAG2", 1.0 / 16)]
    print("(S1 感度) MID の誤差 %.3e、MAG2 の誤差 %.3e（比 %.1f）  %s" % (ev[("MID", 1.0 / 16)], ev[("MAG2", 1.0 / 16)], ev[("MID", 1.0 / 16)] / ev[("MAG2", 1.0 / 16)], "当たり" if ok["S1 感度"] else "外れ"), flush=True)
    return ok


def main():
    keys = list(PRED)
    many([(1e3, 0.0), (1e6, 0.0)])
    e1 = cell(1e3, "L", "LOC2h", "0")
    e2 = cell(1e6, "S", "LOC2h", "0")
    out = []
    for e, nm, test in ((e1, "P1：LOC2h（密度比 1e3・擾乱 L・位置 0）", lambda p: p >= 1.42), (e2, "P2：LOC2h（密度比 1e6・擾乱 S・位置 0）", lambda p: p < 0.8)):
        if min(e[0], e[2], e[4]) < 3.0 * DREF:
            h, wd = False, "読めない（参照）"
        else:
            p1, p2 = orders(e)
            h = bool(test(p2))
            wd = "p₁ %.2f・p₂ %.2f" % (p1, p2)
        out.append(h)
        print("%s の誤差（C = 1/4〜1/64）%s：%s（線：%s）  %s" % (nm, "・".join("%.3e" % x for x in e), wd, "p₂ ≥ 1.42" if nm.startswith("P1") else "p₂ < 0.8", "当たり" if h else "外れ"))
    return {keys[0]: out[0], keys[1]: out[1]}


REC182 = {(1e3, "L", "0"): ((1.17, 1.27), (1.19, 1.27)), (1e3, "L", "ph"): ((0.91, 1.09), (0.91, 1.09)), (1e3, "S", "0"): ((0.73, 0.97), (0.73, 0.96)), (1e3, "S", "ph"): ((0.61, 0.97), (0.64, 0.97)),
          (1e6, "L", "0"): ((0.87, 0.73), (0.94, 0.90)), (1e6, "L", "ph"): ((0.58, 0.57), (0.59, 0.57)), (1e6, "S", "0"): ((0.49, 0.51), (0.48, 0.50)), (1e6, "S", "ph"): ((0.37, 0.48), (0.39, 0.49))}
# 記録：順 182 の `tab`（時間の中点の LOC1・LOC2 の p₁・p₂。`design/482_182_local_exponent.md` の 182.3 節）


def measure_tab():
    """測るだけ（182.9 節）：形 6 つ × 8 升目の誤差・次数、順 182 の記録（時間の中点）との並べ、保つ量、できあがりの語（B の (い)(ろ)(は)）、数える物。"""
    many([(r, a) for r in (1e3, 1e6) for a in (0.0,) + APH])
    cells = [(ratio, ic, cls) for ratio in (1e3, 1e6) for ic in ("L", "S") for cls in ("0", "ph")]
    res = {}
    for c in cells:
        ratio, ic, cls = c
        print("密度比 %g・擾乱 %s・%s（順 182 の記録〔時間の中点〕：LOC1 %.2f・%.2f、LOC2 %.2f・%.2f）" % ((ratio, ic, "位置 0" if cls == "0" else "位置 k/7 の平均") + REC182[c][0] + REC182[c][1]))
        em = cell(ratio, ic, "MAG2", cls)
        row = {}
        for form in FORMS:
            e = cell(ratio, ic, form, cls)
            row[form + "e"] = e
            if min(e[0], e[2], e[4]) < 3.0 * DREF:
                row[form] = None
                wd = "読めない（参照）"
            else:
                row[form] = orders(e)
                wd = "p₁ %.2f・p₂ %.2f" % row[form]
            print("    %-5s｜誤差 %s｜%s｜MAG2 との比 %s" % (form, "・".join("%.3e%s" % (x, "*" if x < 3.0 * DREF else "") for x in e), wd, "・".join("%.1f" % (x / y) for x, y in zip(e, em))), flush=True)
        res[c] = row
    print("保つ量（全ての密度比・位置・擾乱・C の最大）：")
    for form in FORMS:
        de = dd = 0.0
        for (ratio, a), r in _RUN.items():
            Sy = Sys(ratio, a)
            for C in CS:
                for ic in ("L", "S"):
                    u = r[(form, C, ic)]
                    de = max(de, abs(float(u @ (Sy.mass(1.0) * u)) - 1.0))
                    dd = max(dd, float(np.abs(Sy.B.D @ u).max()) / float(np.abs(Sy.B.D).max()) / float(np.abs(u).max()))
        print("    %-5s｜`Σ m u²` の変化（÷ 始めの値）%.1e｜拘束 `D u`（÷ 大きさ）%.1e" % (form, de, dd))
    nm = lambda c: "%g・%s・%s" % (c[0], c[1], "位置 0" if c[2] == "0" else "k/7")       # noqa: E731

    def beats(c, f):
        r = res[c]
        return r[f] is not None and r["CAY1"] is not None and min(r[f]) >= min(r["CAY1"]) and r[f + "e"][4] <= r["CAY1e"][4]

    def word(w):
        fh, fs = "LOC%dh" % w, "LOC%ds" % w
        read = [c for c in cells if res[c][fh] is not None and res[c][fs] is not None and res[c]["CAY1"] is not None]
        if len(read) < len(cells) / 2.0:
            return "読めない（読めた升目 %d ÷ %d）" % (len(read), len(cells))
        if all(beats(c, fh) and beats(c, fs) for c in cells) and any(res[c][fs] is not None and min(res[c][fs]) >= 2.0 for c in cells):
            return "(い) 分ける時刻の事（直る）：2 つとも、8 升目の全てで CAY1 を超え、4 次の合成が 2.0 以上の升目 ＝ %s" % "・".join(nm(c) for c in cells if min(res[c][fs]) >= 2.0)
        if all(res[c][f] is not None and min(res[c][f]) < 1.4 for c in cells for f in (fh, fs)):
            return "(ろ) 変わらない（2 つとも、8 升目の全てで 1.4 未満）：この族の局所化を閉じる"
        parts = []
        for c in cells:
            tg = []
            for f, lab in ((fh, "半分"), (fs, "4 次")):
                if res[c][f] is None:
                    tg.append("%s：読めない" % lab)
                else:
                    tg.append("%s：%s%s%s" % (lab, "CAY1 を超える" if beats(c, f) else "超えない", "・1.4 以上" if min(res[c][f]) >= 1.4 else "・1.4 未満", "・2.0 以上" if min(res[c][f]) >= 2.0 else ""))
            parts.append("%s〔%s〕" % (nm(c), "／".join(tg)))
        return "(は) 升目で分かれる：%s" % "｜".join(parts)
    print("できあがりの語（LOC2 で読む）：%s" % word(2))
    print("並べ（LOC1 で同じ読み）：%s" % word(1))
    Sy = Sys(1e3, 3.0 / 7.0)
    print("数える物：1 区間あたり、LOCwh ＝ 局所の指数 2 回・全体の解き 1 回（順 182 と同じ）＋ 重みの時計（窓の中の量の積分と、根を 1 つ）。LOCws ＝ 局所の指数 10 回・全体の解き 5 回 ＋ 時計（根を 9 つ）。"
          "1 ステップの区間の数（C = 1/4〜1/64。位置 3/7）：%s。局所の系の大きさ：16（w = 1）・24（w = 2）" % "・".join(
              "%.2f" % (sum(len(Sy.pieces(k * C, (k + 1) * C)) for k in range(int(round(1.0 / C)))) * C) for C in CS))


if __name__ == "__main__":
    entry12(tools, main, {"tab": measure_tab}, PRED, TOOLS, __file__)
