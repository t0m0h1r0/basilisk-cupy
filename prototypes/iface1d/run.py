"""#145 F 7450042672 (G6, G5; a diagnosis): the 1-D still-interface solve stage with the three forms of
prototypes/iface1d/forms.py, read against D's prediction (#145 D 7450139148 = #518 55.3, head 34969ba), copied below
BEFORE the run. Not an adoption of a method.

Problem (P): (beta u')' = f on the periodic [0, 1), interfaces X1 = (4 + a)/16, X2 = (11 + a)/16 (fixed in space), beta =
r on (X1, X2), 1 elsewhere. Manufactured: beta u' = w = sin(2 pi K x) + c0 (K = 6: the error of the 6th-order plain CCD
stays above the floor), c0 so that u is periodic; f = w'. Grids n = 16 q, q = 1, 5, 9, 13, 17, 21 ((q - 1) a an integer
for a = 1/4, 1/2, 3/4: the interface sits at the same phase a in its cell on every grid). Ratios r = 1, 10, 1e3, 0.1,
1e-3.

Tool rows (first; a failed one: nothing of that form is read)
  T1 the gate (prototypes/opclass): the operator each form called is (a) CCD, (b) 基準, (c) CD.
  T2 the phase: on every grid, X n - floor(X n) = a for both interfaces, and X the same.
  T3 the least-squares residual <= 1e-10 (relative) on every solve.
  T4 the plain controls (ratio 1, the interface rows left as interior rows): (a) order 6 +- 0.35, (c) order 4 +- 0.35
     (D's note 1: "ふつうの CCD の次数に戻る" is these runs, not the closures').
  T5 the floor: on the finest grid, every read error >= 10 x (cond(A) x 2.2e-16 x max|u|); else that group 読めない.
Readings (D's 55.3, the same words): R1 exact reproduction (a periodic piecewise polynomial meeting the conditions is the
solution: the error; (b)'s p <= 1 needs a jump g1 != 0, not run: 確かめられない), R2 the jumps of the interpolants after the solve, R3 the orders of u at
際 (the 4 nodes next to each interface) / 内部 (distance >= 0.1 from both) / 全 (all nodes), the last two pairs
(n = 208 -> 272 -> 336), per phase and ratio, R4 (a)'s u' orders, R5 内部 vs 際, R6 the same over the ratios, R7 the
column sums of the eliminated operator beta D2 (weights h) over the sums of |entries|, R8 (V) rho u_t = (beta u')'
(rho = 1, s = 0) by backward Euler, dt = h, 100 steps: the drift of sum u h over sum |u| h, R9 the largest real part
of the eigenvalues of beta D2 and the largest mass-norm norm of the backward-Euler step's powers (k <= 200, dt = 0.1 h;
rho = 1 so the mass norm is h I), R10 cond(A) against the ratio. R11 (the time order) is NOT run here (stated).
Usage: python -m prototypes.iface1d.run <out.json>
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np

from prototypes import opclass as OC
from prototypes.iface1d import forms as F

K = 6
PHASES = (0.25, 0.5, 0.75)
QS = (1, 5, 9, 13, 17, 21)
RATIOS = (1.0, 10.0, 1e3, 0.1, 1e-3)
FORMS = ("a", "b", "c")
NEED = {"a": "CCD", "b": "基準", "c": "CD"}
EPS = 2.220446049250313e-16

# D's prediction (#518 55.3, head 34969ba; #145 D 7450139148), copied as given: (i) firm, (ii) firm / reading, (iii)
# reading, (iv) not placed.
PRED = {
    "R1": {"a": 4, "b": 1, "c": 3},                       # p <= this: rounding (<= 1e-9); p + 1: >= 1e-6
    "R2": {"a": "丸め", "c": "丸め"},                       # <= 1e-9 relative
    "R3": {"a": (4, 4, 4), "b": (2, 2, 2), "c": (3, 3, 3)},   # 際・内部・全, +- 0.35, every phase and ratio
    "R4": {"a": (4, 4)},                                    # u' 際・内部
    "R5": {"a": "内部 = 際", "c": "内部 = 際"},              # (a) interior not 6, (c) not 4
    "R6": "同じ",
    "R7": {"a": ">= 1e-3", "b": "<= 1e-12", "c": ">= 1e-3"},
    "R8": {"a": ">= 1e3 x 丸め", "b": "丸め", "c": ">= 1e3 x 丸め"},
    "R9": {"a": "置けない", "b": "固有値は実数・0 以下、冪のノルムの最大 1", "c": "置けない"},
    "R10": {"a": "置けない", "b": "比に比例", "c": "置けない"},
}
TOL_ORDER = 0.35

# F (#422, after C's report): each copied row with D's text (where it is) and A's reading (the numbers the code uses)
# in separate fields. D's rows: #518 design/482_26_integration_skeleton.md at head 34969ba, section 55.3 (#145 D
# 7450139148).
PRED_SOURCE = {
    "R1": {"D": "55.3 の 2378 行：(a) p ≤ 4（5 では丸めにならない）・(b) p ≤ 1・(c) p ≤ 3（4 では丸めにならない）。"
                "線：誤差 ÷ 解の大きさ ≤ 1e-9（連立の条件数 × 丸め）。「ならない」は ≥ 1e-6。(b) の p ≤ 1 は既知の跳び "
                "g₁ ≠ 0 の本で読む",
           "A": "p ≤ 見込みの全てで誤差 ≤ 1e-9、かつ p + 1 で ≥ 1e-6 なら当たり。(b) は跳びの本が無いので p ≤ 1 は"
                "確かめられない、p = 2 の ≥ 1e-6 だけを読む"},
    "R2": {"D": "55.3 の R2 の行：丸め（≤ 1e-9 相対）", "A": "補間の値・流束の跳びの最大 ÷ 解の最大 ≤ 1e-9"},
    "R3": {"D": "55.3 の R3 の行：(a) 4・4・4、(b) 2・2・2、(c) 3・3・3（際・内部・全）。± 0.35、全ての位相・比",
           "A": "最後の 2 組（n = 208 → 272 → 336）の傾き、各領域の最大ノルム、全ての位相・比で ± 0.35 の内"},
    "R4": {"D": "55.3 の R4 の行：(a) の u′ の際・内部 4・4", "A": "u′ の誤差の傾きが ± 0.35 の内（R3 と同じ取り方）"},
    "R7": {"D": "55.3 の R7 の行：(a)(c) 界面の近くの列で 1e-3 以上、(b) 丸め（≤ 1e-12）",
           "A": "Σ h (βD₂) の列 ÷ Σ h |列|。(a)(c) は界面の近くの 6 節点の列の最大、比 1 は読まない"},
    "R8": {"D": "55.3 の R8 の行：(a)(c) 丸めより 3 桁以上大きい、(b) 丸め",
           "A": "後ろ向き Euler・dt = h・100 回の総量の変化。(a)(c) ≥ 1e-10、(b) ≤ 1e-12（D の「丸め」に A が付けた数）"},
    "R9": {"D": "55.3 の R9 の行：(a)(c) 置けない、(b) 固有値は実数・0 以下、冪のノルムの最大 1（丸め）",
           "A": "固有値の実部・虚部の最大 ≤ 1e-10 × 固有値の大きさ、冪のノルム ≤ 1 + 1e-10"},
    "R10": {"D": "55.3 の R10 の行：(b) 比に比例", "A": "比 10 → 1e3 の対数の傾きが 1 ± 0.2"},
}


def exact(r, a):
    X1, X2 = (4 + a) / 16, (11 + a) / 16
    k = 2 * math.pi * K
    beta = lambda x: np.where((x > X1) & (x < X2), r, 1.0)            # noqa: E731
    G0 = lambda s: -np.cos(k * s) / k                                 # noqa: E731  (int of sin)
    segs = [(0.0, X1, 1.0), (X1, X2, r), (X2, 1.0, 1.0)]
    c0 = -sum((G0(b) - G0(a_)) / bb for a_, b, bb in segs) / sum((b - a_) / bb for a_, b, bb in segs)

    def u(x):
        x = np.asarray(x, float)
        out = np.zeros_like(x)
        for a_, b, bb in segs:
            lo, hi = a_, np.clip(x, a_, b)
            out += ((G0(hi) + c0 * hi) - (G0(lo) + c0 * lo)) / bb
        return out

    def du(x):
        return (np.sin(k * np.asarray(x)) + c0) / beta(np.asarray(x))

    def w(x):
        return np.sin(k * np.asarray(x)) + c0

    def f(x):
        return k * np.cos(k * x)

    return {"X": (X1, X2), "u": u, "du": du, "w": w, "f": f}


def solve(form, n, r, a, plain=False):
    ex = exact(r, a)
    g = F.Geometry(n, *ex["X"], r, 1.0)
    u0 = float(ex["u"](0.0))
    if form == "a":
        (x, res), A, s = F.solve_a(g, ex["f"], u0, plain)
    elif form == "c":
        (x, res), A, s = F.solve_c(g, ex["f"], u0, plain)
    else:
        (x, res), A, s = F.solve_b(g, lambda i: (ex["w"](g.x[i] + g.h / 2) - ex["w"](g.x[i] - g.h / 2)) / g.h, u0)
    lam = float(x[-1])
    uh = x[:-1][0::s]
    ue = ex["u"](g.x)
    out = {"u_err": np.abs(uh - ue), "scale": float(np.abs(ue).max()), "res": res, "cond": float(np.linalg.cond(A)),
           "g": g, "lambda": lam, "x": x, "A": A}
    if form == "a":
        out["du_err"] = np.abs(x[:-1][1::3] - ex["du"](g.x))
    return out


def regions(g):
    n = g.n
    near = set()
    for j in g.J:
        near |= {(j + d) % n for d in (-1, 0, 1, 2)}
    dist = np.min([np.minimum(np.abs(g.x - X), 1 - np.abs(g.x - X)) for X in g.X], axis=0)
    m_near = np.zeros(n, bool)
    m_near[list(near)] = True
    return {"際": m_near, "内部": dist >= 0.1, "全": np.ones(n, bool)}


def floor(s, seed=0):
    """The rounding floor of a solve, measured: the largest change of u (over max|u|) when the right side is perturbed
    by 1e-15 of its size at random (3 draws)."""
    A, x = s["A"], s["x"]
    b = A @ x
    rng = np.random.default_rng(seed)
    step = 3 if s.get("du_err") is not None else (2 if A.shape[0] == 2 * s["g"].n + 1 else 1)
    d = 0.0
    for _ in range(3):
        y = np.linalg.solve(A, b + 1e-15 * np.abs(b).max() * rng.standard_normal(b.shape))
        d = max(d, float(np.abs((y - x)[:-1][0::step]).max()))
    return d / s["scale"]


def t3_ok(res):
    """T3: every solve's relative residual <= 1e-10."""
    return max(res) <= 1e-10


def t5_ok(errs, fl):
    """T5: every read error on the finest grid >= 10 x the measured floor."""
    return all(errs[k][-1] >= 10 * fl for k in errs)


def is_degenerate(errs):
    """An error under 1e-11 of the solution on the finest grid: not read (D's degenerate case)."""
    return any(v[-1] < 1e-11 for v in errs.values())


def t4_word(T4):
    """T4: the plain controls' orders over the whole line, (a) 6 and (c) 4, within +-0.35."""
    return {f: all(v is not None and abs(v - w) <= TOL_ORDER for v in T4[f]["order"]["全"]) for f, w in (("a", 6), ("c", 4))}


def orders(errs, ns):
    """The last two pairs' slopes log(e1/e2)/log(n2/n1) of the errors over ns."""
    out = []
    for (e1, n1), (e2, n2) in zip(list(zip(errs, ns))[-3:-1], list(zip(errs, ns))[-2:]):
        out.append(math.log(e1 / e2) / math.log(n2 / n1) if e1 > 0 and e2 > 0 else None)
    return out


def tool_rows(record):
    """T1 (the gate) and T2 (the phase)."""
    t = {}
    for form in FORMS:
        with OC.trace() as tr:
            solve(form, 80, 10.0, 0.5)
        rec = OC.space_record(tr)
        t["T1_" + form] = {"status": OC.gate_space(rec, NEED[form])[0], "class": rec["space_operator_class"],
                           "ops": [o["op"] for o in rec["space_ops"]]}
        record["space_" + form] = rec
    ph = []
    for a in PHASES:
        for q in QS:
            n = 16 * q
            for X in exact(1.0, a)["X"]:
                ph.append(abs((X * n - math.floor(X * n)) - a) <= 1e-9)
    t["T2"] = all(ph)
    return t


def read_orders(form, r, a, record, plain=False):
    errs = {k: [] for k in ("際", "内部", "全")}
    derrs = {k: [] for k in ("際", "内部")}
    ns, res, floor_ok = [], [], True
    for q in QS:
        n = 16 * q
        s = solve(form, n, r, a, plain)
        R = regions(s["g"])
        for k in errs:
            errs[k].append(float(s["u_err"][R[k]].max() / s["scale"]))
        if "du_err" in s:
            for k in derrs:
                derrs[k].append(float(s["du_err"][R[k]].max() / s["scale"]))
        ns.append(n)
        res.append(s["res"])
        if q == QS[-1]:
            fl = floor(s)
            floor_ok = t5_ok(errs, fl)
            cond = s["cond"]
    out = {"n": ns, "err": errs, "order": {k: orders(v, ns) for k, v in errs.items()}, "res_max": max(res),
           "T3": t3_ok(res), "T5": floor_ok, "floor_finest": fl, "cond_finest": cond,
           "degenerate": is_degenerate(errs)}
    if form == "a" and not plain:
        out["du_order"] = {k: orders(v, ns) for k, v in derrs.items()}
    return out


# ---- R1, R2, R7-R10 --------------------------------------------------------------------------------------------------
def r1_solve(form, p, r=10.0, a=0.5, n=80, seed=1):
    """D's R1: a periodic piecewise polynomial of degree p (one piece inside (X1, X2), one outside, wrapping through
    x = 0) meeting [u] = 0 and [beta u'] = 0 at both interfaces is the exact solution; the solve's max error over
    max|u|. The pieces: random coefficients of degree 2..p, the four lowest (Q0, Q1, P0, P1) from the four conditions
    (minimum norm: a constant is free). For p <= 1 the pieces are constants only (the conditions force it): trivial."""
    ex = exact(r, a)
    X1, X2 = ex["X"]
    Lin, Lout = X2 - X1, 1.0 - (X2 - X1)
    rng = np.random.default_rng(seed)
    Q = np.r_[0.0, 0.0, rng.standard_normal(max(p - 1, 0))][: p + 1] if p >= 0 else np.zeros(1)
    P = np.r_[0.0, 0.0, rng.standard_normal(max(p - 1, 0))][: p + 1]
    Q, P = np.pad(Q, (0, max(0, 2 - len(Q)))), np.pad(P, (0, max(0, 2 - len(P))))

    def val(c, y, d=0):
        return sum(c[k] * math.factorial(k) / math.factorial(k - d) * y ** (k - d) for k in range(d, len(c)))
    # the conditions are linear in the coefficients; unknowns: Q0, Q1, P0, P1 and (p >= 2) P2 -- the two flux
    # conditions share Q1, P1, so a 5th unknown is needed for the net-flux balance (the integral of f is 0)
    def conds(Qc, Pc):
        return np.array([val(Qc, 0.0) - val(Pc, Lout), r * val(Qc, 0.0, 1) - val(Pc, Lout, 1),
                         val(Qc, Lin) - val(Pc, 0.0), r * val(Qc, Lin, 1) - val(Pc, 0.0, 1)])
    unk = [("Q", 0), ("Q", 1), ("P", 0), ("P", 1)] + ([("P", 2)] if p >= 2 else [])
    base_Q, base_P = Q.copy(), P.copy()
    for who, k in unk:
        (base_Q if who == "Q" else base_P)[k] = 0.0
    c0 = conds(base_Q, base_P)
    M = np.zeros((4, len(unk)))
    for m, (who, k) in enumerate(unk):
        Qe, Pe = np.zeros_like(Q), np.zeros_like(P)
        (Qe if who == "Q" else Pe)[k] = 1.0
        M[:, m] = conds(Qe, Pe)
    z, *_ = np.linalg.lstsq(M, -c0, rcond=None)
    Q, P = base_Q, base_P
    for m, (who, k) in enumerate(unk):
        (Q if who == "Q" else P)[k] += z[m]
    cond_res = float(np.abs(conds(Q, P)).max())
    if p <= 1:                                     # the conditions force constants (D: trivial)
        Q[:] = P[:] = 0.0
        Q[0] = P[0] = 1.0

    def u(x, d=0):
        x = np.asarray(x, float)
        inside = (x > X1) & (x < X2)
        yq = x - X1
        yp = np.mod(x - X2, 1.0)
        return np.where(inside, val(Q, yq, d), val(P, yp, d))
    beta = lambda x: np.where((np.asarray(x) > X1) & (np.asarray(x) < X2), r, 1.0)   # noqa: E731
    g = F.Geometry(n, X1, X2, r, 1.0)
    fn = lambda x: beta(x) * u(x, 2)                                                   # noqa: E731
    u0 = float(u(0.0))
    if form == "a":
        (x, res), A, s = F.solve_a(g, fn, u0)
    elif form == "c":
        (x, res), A, s = F.solve_c(g, fn, u0)
    else:
        h = g.h
        flux = lambda y: beta(np.mod(y, 1.0)) * u(np.mod(y, 1.0), 1)                    # noqa: E731
        (x, res), A, s = F.solve_b(g, lambda i: float(flux(g.x[i] + h / 2) - flux(g.x[i] - h / 2)) / h, u0)
    ue = u(g.x)
    return float(np.abs(x[:-1][0::s] - ue).max() / np.abs(ue).max()), cond_res, float(np.abs(u(g.x, 0)).max())


def r2_jumps(form, r, a, n):
    ex = exact(r, a)
    s = solve(form, n, r, a)
    J = F.interface_jumps(form, s["g"], s["x"][:-1])
    return max(max(abs(v), abs(fl)) for v, fl in J) / s["scale"]


def r7_to_r10(form, r=10.0, a=0.5, n=144):
    s = solve(form, n, r, a)
    g = s["g"]
    Op = F.eliminated(form, g, s["A"])
    h = g.h
    cs = np.abs(h * Op.sum(axis=0)) / np.maximum(h * np.abs(Op).sum(axis=0), 1e-300)
    near = regions(g)["際"]
    near3 = np.zeros(g.n, bool)
    for j in g.J:
        near3[[(j + d) % g.n for d in range(-2, 4)]] = True
    u = np.cos(2 * np.pi * g.x) + 0.3 * np.sin(4 * np.pi * g.x)
    tot0 = float(u.sum() * h)
    S = np.linalg.inv(np.eye(g.n) - h * Op)
    for _ in range(100):
        u = S @ u
    drift = abs(float(u.sum() * h) - tot0) / float(np.abs(np.cos(2 * np.pi * g.x) + 0.3 * np.sin(4 * np.pi * g.x)).sum() * h)
    ev = np.linalg.eigvals(Op)
    S2 = np.linalg.inv(np.eye(g.n) - 0.1 * h * Op)
    P_, pmax = np.eye(g.n), 0.0
    for _ in range(200):
        P_ = S2 @ P_
        pmax = max(pmax, float(np.linalg.norm(P_, 2)))
    return {"colsum_near_max": float(cs[near3].max()), "colsum_max": float(cs.max()), "drift": drift,
            "eig_real_max": float(ev.real.max()), "eig_imag_max": float(np.abs(ev.imag).max()),
            "eig_scale": float(np.abs(ev).max()), "power_norm_max": pmax, "cond": s["cond"], "near_nodes": int(near.sum())}


# ---- the words (fixed before the run) --------------------------------------------------------------------------------
def hit_orders(rec, form):
    """R3 / R5 / R6: every phase and ratio, both last pairs, each region within +-0.35 of D's order."""
    want = dict(zip(("際", "内部", "全"), PRED["R3"][form]))
    bad, unread = [], []
    for key, o in rec.items():
        if not (o["T3"] and o["T5"]) or o["degenerate"]:
            unread.append(key)
            continue
        for reg, w in want.items():
            for v in o["order"][reg]:
                if v is None or abs(v - w) > TOL_ORDER:
                    bad.append((key, reg, v))
    return ("確かめられない" if unread and not bad else ("当たり" if not bad else "外れ")), bad, unread


def make_words(record):
    """The words of D's lines from the record (fixed before the run)."""
    words = {}
    tools_ok = {f: record["tools"]["T1_" + f]["status"] == "OK" and record["tools"]["T2"] for f in FORMS}
    for f in FORMS:
        if not tools_ok[f]:
            words[f] = {"all": "読まない（道具の行 T1・T2）"}
            continue
        w = {}
        p = PRED["R1"][f]
        r1 = record["R1"][f]
        if f == "b":                               # D: (b)'s p <= 1 is read with a known jump g1 != 0 (periodic, g = 0:
            w["R1"] = "確かめられない（跳び g₁ ≠ 0 の本が無い。周期・跳び 0 では p ≤ 1 は定数だけ）"   # constants only)
            w["R1_p2"] = "当たり" if r1[2][0] >= 1e-6 else "外れ"
        else:
            w["R1"] = "当たり" if all(r1[q][0] <= 1e-9 for q in range(p + 1)) and r1[p + 1][0] >= 1e-6 else "外れ"
        if f in ("a", "c"):
            w["R2"] = "当たり" if record["R2"][f] <= 1e-9 else "外れ"
        w["R3_R5_R6"], w["R3_bad"], w["R3_unread"] = hit_orders(record["orders"][f], f)
        if f == "a":
            ok = all(abs(v - 4) <= TOL_ORDER for o in record["orders"]["a"].values() if o["T3"] and o["T5"]
                     for reg in ("際", "内部") for v in o["du_order"][reg] if v is not None)
            w["R4"] = "当たり" if ok else "外れ"
        R7 = record["R7_10"][f]
        if f == "b":
            w["R7"] = "当たり" if all(v["colsum_max"] <= 1e-12 for v in R7.values()) else "外れ"
            w["R8"] = "当たり" if all(v["drift"] <= 1e-12 for v in R7.values()) else "外れ"
            w["R9"] = "当たり" if all(v["eig_real_max"] <= 1e-10 * v["eig_scale"] and v["eig_imag_max"] <= 1e-10 * v["eig_scale"]
                                       and v["power_norm_max"] <= 1 + 1e-10 for v in R7.values()) else "外れ"
            c = [R7["%g" % r]["cond"] for r in (1.0, 10.0, 1e3)]
            slope = math.log(c[2] / c[1]) / math.log(100.0)
            w["R10"] = "当たり" if abs(slope - 1) <= 0.2 else "外れ"
            w["R10_slope"] = slope
        else:
            w["R7"] = "当たり" if all(v["colsum_near_max"] >= 1e-3 for k, v in R7.items() if k != "1") else "外れ"
            w["R8"] = "当たり" if all(v["drift"] >= 1e-10 for k, v in R7.items() if k != "1") else "外れ"
            w["R9"] = "記録だけ（置けない）"
            w["R10"] = "記録だけ（置けない）"
        words[f] = w
    return words


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    record = {"pred": PRED, "K": K, "phases": PHASES, "qs": QS, "ratios": RATIOS}
    record["tools"] = tool_rows(record)
    record["T4"] = {f: read_orders(f, 1.0, 0.5, record, plain=True) for f in ("a", "c")}
    record["orders"] = {f: {"%g_%g" % (r, a): read_orders(f, r, a, record) for r in RATIOS for a in PHASES}
                        for f in FORMS}
    record["T4_word"] = t4_word(record["T4"])
    record["R1"] = {f: {p: r1_solve(f, p) for p in range(0, PRED["R1"][f] + 2)} for f in FORMS}
    record["R2"] = {f: max(r2_jumps(f, r, a, 16 * QS[-1]) for r in RATIOS for a in PHASES) for f in ("a", "c")}
    record["R7_10"] = {f: {"%g" % r: r7_to_r10(f, r) for r in RATIOS} for f in FORMS}
    record["words"] = make_words(record)
    with open(argv[0], "w") as fh:
        json.dump(record, fh, ensure_ascii=False, default=float, indent=1, sort_keys=True)
    print("stage=done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
