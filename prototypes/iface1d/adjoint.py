"""#145 (B's road to order 100, (2); F): the solve model (d) -- the adjoint-built form with the library's one-sided
closures -- on the 1-D still interface, read against D's prediction #518 62 (head f364d77; #145 D 7450921517), copied
below BEFORE the run (D's text and A's reading apart). The same tables and the same gate as #547 / #550.

Form (d) (D's design/checks/482_101_adjoint_library.py at f364d77, rebuilt here, not imported):
  nodes x_i = i h (periodic, n nodes), interval g between nodes g and g + 1; beta = 1 (phase -) and r (phase +);
  (Gd u)_g = u_{g+1} - u_g, (Dm F)_i = F_i - F_{i-1}, Gd = -Dm^T; R_g = int over g of dx / beta (a cut interval:
  a h / beta_left + (1 - a) h / beta_right); T: per phase block (that phase's whole intervals), I - (h^2/24) D2 with D2
  = the f'' rows of the library's ccd_matrices(m, h, extrapolate, extrapolate) (called through prototypes.opclass.call);
  the cut intervals 1; b = 1 / (T^T R); L = (1/h) Dm T diag(b) T^T Gd; the equation L u = f(x_i) (bordered: one
  constant lambda on every node equation and u_0 pinned).
  The reference (b) (T = I): the 2-point flux in the resistance form -- the tool row T1 (order 2 +- 0.35).
Geometry: X1 = (5 + p1)/16, X2 = (11 + p2)/16, phases (p1, p2) = (0.2, 0.6), (0.4, 0.8), (0.8, 0.4) (three, not mirror
images); grids n = 16 q, q = 6, 11, 16, 21 (n = 96 .. 336; (q - 1) p an integer: the interfaces sit at the same phase
on every grid); ratios r = 1, 10, 1e3. Manufactured: beta u' = sin(6 pi x) + c0 (D's), f = its derivative.
Readings: D1 ||L - L*|| / ||L|| (mass inner product: the node volume h, rho = 1), D2 the eigenvalues (max real part
and max |imag| over max |lambda|), D3 the column sums, D4 b h / beta on the whole intervals, D5 the mass-norm norm
of one step and of its powers (k <= 200; backward Euler and the trapezoid, tau = h), D6 the solution's error orders
(際: the 4 nodes next to each interface, 内部: distance >= 0.1, 全: all; the last two pairs n = 176 -> 256 -> 336),
D7 the error of (d) over the error of (b) on the same grid (n = 176, phase (0.4, 0.8), r = 10 and every case), D8
cond(L) against r: recorded.
The gate (tool row T0): the operator (d) calls is the library's CCD with extrapolate closures. prototypes.opclass
probes periodic, uniform operators only (its stated limit M11): a closure call is "未知（一様でない）" -- the run is
then NOT read unless F / C / E decide how the gate reads it (recorded, never bypassed).
READING (E's spec v1 / 1.1 / 1.2 / 1.2.1, #145 7450998076 / 7451002268 / 7451169323 / 7451224043; replaces the D6 /
D7 readings above for the words): grids q = 9 .. 49 (q - 1 a multiple of 8), phases a = 1/8, 1/4, 3/8, 1/2 for both
interfaces, the viscosity ratios 1, 10, 1e3 and inverses; regions [際セル] / [近傍] (delta = 1/16) / [内部] / [全];
norms L-inf (over max|exact|) and the normalised local L2; slopes of the last two pairs (33 -> 41 -> 49).
  M2 (Q1 u): [際セル], [近傍], [全] x both norms, phases 1/8, 1/4, 3/8 all >= 1.8 and the theory order >= 2 (D: 2);
     the 1/2 row must pass too (its own row). M1: [内部] both norms >= 3.8 on every phase. M3 / M4: the structure
     (symmetry, conservation, stability) -> "採らない（条件 5）" if any fails.
  R1 (u') / R2 (sigma = mu u'), per side (the side's own nodes / whole intervals only), [際セル] and [近傍], both
     norms, all four phases, >= 1.8: [流束型] (the flux b T^T Gd u of (d)) and [後微分型] (the library CCD D1, extrapolate
     closures, on the side's nodes) apart. R3: 離散 (each side's cubic extrapolation of u and of the flux to Gamma: the
     jumps) and 真値 (each side's flux at Gamma against the exact flux), banded (>= 1.8 2 次以上, 0.8-1.8 1 次).
  Floor: the measured floor (1e-15 x max|b| at random, 3 draws) per row; an error under 10 x the floor: 読めない.
  The steady (P) only: the time gate and the uniform translation (v1.2.1 (vii), 2-D) do not apply.
READING v1.3 (E #145 7451484139; B 7451468456): the local L2 = rms(err; region) / S_q, S_q the exact value's rms over
  the quantity's whole domain (u: all nodes; a side's u' / sigma: that side's nodes or whole intervals) -- the row
  "L2v13" beside v1.2.1's "L2"; M4 from the eigenvalues when symmetric (floor 10 eps ||L||), else the power product
  over its measured floor (x 10); the tool rows (i) the reference reads 2 in [1.9, 2.1], (ii) a made-up 1st order
  error at Gamma reads [0.9, 1.1], (iii) amplifying operators read 1 を超える and sub-floor ones do not; all three or
  no v1.3 words. Both versions' words are recorded, named. The lines (1.8, 3.8, 1 + 1e-10) are the same.
Usage: python -m prototypes.iface1d.adjoint <out.json> [--tools]
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np

from prototypes import opclass as OC

W = 6 * math.pi
PHASES = ((0.2, 0.6), (0.4, 0.8), (0.8, 0.4))     # D's minimal set (T1, the structure's known answers)
QS = (6, 11, 16, 21)
RATIOS = (1.0, 10.0, 1e3)
# E's reading spec, version 1 / 1.1 / 1.2 / 1.2.1 (#145 7450998076, 7451002268, 7451169323, 7451224043)
SPEC_QS = (9, 17, 25, 33, 41, 49)                  # q - 1 a multiple of 8; the last two pairs (33 -> 41 -> 49)
SPEC_PHASES = (1 / 8, 1 / 4, 3 / 8, 1 / 2)        # both interfaces at the same phase a; 1/2 its own row
SPEC_RATIOS = (1.0, 10.0, 1e3, 0.1, 1e-3)          # the viscosity family (the steady (P): the density does not enter)
DELTA = 1.0 / 16                                   # [近傍]: within delta of an interface
LINE_NEAR, LINE_INT = 1.8, 3.8
THEORY_ORDER = 2                                   # D's #518 62 D6 (2, 2, 2) for (d)
TOL_ORDER = 0.35

PRED = {
    "D1": {"D": "62 D1：対称性（質量の内積）丸め（≤ 1e-9）。堅い", "A": "‖L − L*‖₂ / ‖L‖₂ ≤ 1e-9、全ての位相・比・格子"},
    "D2": {"D": "62 D2：固有値は実数・0 以下。堅い", "A": "実部の最大・虚部の最大 ≤ 1e-9 × 固有値の大きさの最大"},
    "D3": {"D": "62 D3：保存（列の和）丸め（≤ 1e-10）。堅い", "A": "|1ᵀL| / 列の絶対値の和 ≤ 1e-10"},
    "D4": {"D": "62 D4：重み b h/β（切られた区間を除く）0.754〜1.457（全て正）。堅い",
           "A": "全ての組で b h/β の最小 > 0（範囲は記録。D の最小の組は n = 96 の 9 組）"},
    "D5": {"D": "62 D5：質量のノルムでの 1 ステップ・冪の最大（後ろ向き Euler・台形）1 以下。堅い（D1・D2 からの帰結）",
           "A": "τ = h、冪は 200 回まで、全て ≤ 1 + 1e-9"},
    "D6": {"D": "62 D6：解の誤差の次数（際・内部・全領域、位相 3 つ以上、格子 4 つ以上、比 1・10・1e3）2・2・2（± 0.35）。読み",
           "A": "最後の 2 組（176 → 256 → 336）の傾き、各領域の最大ノルム、全ての位相・比で 2 ± 0.35"},
    "D7": {"D": "62 D7：同じ組での (d) の誤差 ÷ 基準 (b) の誤差 1.5〜4（(d) の方が大きい）。読み",
           "A": "全ての位相・比・格子で、全領域の最大の誤差の比が [1.5, 4]（D の最小の組は n = 96・176、位相 (0.4, 0.8)、比 10）"},
    "D8": {"D": "62 D8：条件数の、比への依り方：置けない", "A": "記録だけ"},
}


def geometry(n, ph):
    x1, x2 = (5 + ph[0]) / 16.0, (11 + ph[1]) / 16.0
    g1, g2 = int(math.floor(x1 * n + 1e-9)), int(math.floor(x2 * n + 1e-9))
    return g1, g2, x1 * n - g1, x2 * n - g2, x1, x2


def build(n, ph, r, mode="adjoint"):
    """(L, b, T, info). mode: "adjoint" (d) or "identity" (b, T = I)."""
    from basilisk_cupy.discretization import ccd
    h = 1.0 / n
    g1, g2, a1, a2, x1, x2 = geometry(n, ph)
    beta = np.ones(n)
    beta[g1 + 1:g2] = r
    R = h / beta
    R[g1] = a1 * h + (1 - a1) * h / r
    R[g2] = a2 * h / r + (1 - a2) * h
    T = np.eye(n)
    if mode == "adjoint":
        for idx in (list(range(g1 + 1, g2)), list(range(g2 + 1, n)) + list(range(0, g1))):
            m = len(idx)
            D2 = OC.call(ccd.ccd_matrices, m, h, "extrapolate", "extrapolate")[1]
            T[np.ix_(idx, idx)] = np.eye(m) - (h * h / 24.0) * D2
    Dm = np.eye(n) - np.roll(np.eye(n), 1, axis=0)        # (Dm F)_i = F_i - F_{i-1}
    Gd = -Dm.T
    b = 1.0 / (T.T @ R)
    L = (Dm @ T @ np.diag(b) @ T.T @ Gd) / h
    return L, b, T, {"g": (g1, g2), "a": (a1, a2), "X": (x1, x2), "beta": beta, "R": R}


def exact(n, ph, r):
    g1, g2, a1, a2, x1, x2 = geometry(n, ph)
    Lp, Lm = x2 - x1, 1.0 - (x2 - x1)
    ip = (-math.cos(W * x2) + math.cos(W * x1)) / W
    c0 = -(ip / r - ip) / (Lp / r + Lm)
    x = np.arange(n) / n

    def prim(xx):
        return (1.0 - np.cos(W * xx)) / W + c0 * xx
    u = np.empty(n)
    for i, xx in enumerate(x):
        if xx <= x1:
            u[i] = prim(xx)
        elif xx <= x2:
            u[i] = prim(x1) + (prim(xx) - prim(x1)) / r
        else:
            u[i] = prim(x1) + (prim(x2) - prim(x1)) / r + (prim(xx) - prim(x2))
    return x, u, W * np.cos(W * x)


def solve(n, ph, r, mode):
    """The bordered solve (lambda on every node equation, u_0 pinned): (error per node over max|u - mean|, x, L)."""
    L, b, T, info = build(n, ph, r, mode)
    x, u, f = exact(n, ph, r)
    A = np.zeros((n + 1, n + 1))
    A[:n, :n] = L
    A[:n, n] = 1.0
    A[n, 0] = 1.0
    sol = np.linalg.solve(A, np.r_[f, u[0]])
    res = float(np.abs(A @ sol - np.r_[f, u[0]]).max() / np.abs(f).max())
    e = sol[:n] - u
    e = e - e.mean()
    scale = float(np.abs(u - u.mean()).max())
    return np.abs(e) / scale, res, L, b, info


def regions(n, info):
    g1, g2 = info["g"]
    near = np.zeros(n, bool)
    for g in (g1, g2):
        near[[(g + d) % n for d in (-1, 0, 1, 2)]] = True
    x = np.arange(n) / n
    dist = np.min([np.minimum(np.abs(x - X), 1 - np.abs(x - X)) for X in info["X"]], axis=0)
    return {"際": near, "内部": dist >= 0.1, "全": np.ones(n, bool)}


def orders(errs, ns):
    pts = list(zip(errs, ns))
    return [math.log(e1 / e2) / math.log(n2 / n1) for (e1, n1), (e2, n2) in zip(pts[-3:-1], pts[-2:])]


def structure(n, ph, r):
    L, b, T, info = build(n, ph, r, "adjoint")
    h = 1.0 / n
    nL = float(np.linalg.norm(L, 2))
    ev = np.linalg.eigvals(L)
    sc = float(np.abs(ev).max())
    whole = np.ones(n, bool)
    whole[list(info["g"])] = False
    I = np.eye(n)
    out = {"D1": float(np.linalg.norm(L - L.T, 2) / nL),           # rho = 1: the mass inner product is h I
           "D2_re": float(ev.real.max() / sc), "D2_im": float(np.abs(ev.imag).max() / sc),
           "D3": float(np.abs(L.sum(axis=0)).max() / np.abs(L).sum(axis=0).max()),
           "D4_min": float((b * h / info["beta"])[whole].min()), "D4_max": float((b * h / info["beta"])[whole].max())}
    for name, Rm in (("BE", np.linalg.solve(I - h * L, I)), ("TR", np.linalg.solve(I - 0.5 * h * L, I + 0.5 * h * L))):
        P, pm = I.copy(), 0.0
        for _ in range(200):
            P = Rm @ P
            pm = max(pm, float(np.linalg.norm(P, 2)))
        out["D5_" + name] = float(np.linalg.norm(Rm, 2))
        out["D5_" + name + "_pow"] = pm
    sv = np.linalg.svd(L, compute_uv=False)
    out["cond"] = float(sv[0] / sv[-2])
    out["v13"] = m4_v13(L, h)
    return out


# ---- E's spec v1.3 (#145 7451484139): M4 from the eigenvalues when symmetric, else the power product over its floor
EPS = float(np.finfo(float).eps)
POW_K = 200
LINE_STAB = 1e-10


def _pow_max(L, tau, k=POW_K):
    """max over 1..k of ||R^j||_2 for backward Euler and the trapezoid (tau)."""
    n = L.shape[0]
    I = np.eye(n)
    out = {}
    for name, Rm in (("BE", np.linalg.solve(I - tau * L, I)),
                     ("TR", np.linalg.solve(I - 0.5 * tau * L, I + 0.5 * tau * L))):
        P, pm = I.copy(), 0.0
        for _ in range(k):
            P = Rm @ P
            pm = max(pm, float(np.linalg.norm(P, 2)))
        out[name] = pm
    return out


def m4_v13(L, tau, seed=0, force=None):
    """v1.3 2: symmetric (||L - L^T|| / ||L|| <= 1e-9): the eigenvalues of (L + L^T)/2, those <= 10 eps ||L|| read as 0
    (the constant's rounding), the step factors |r_i| (BE 1/(1 - tau l), TR (1 + tau l/2)/(1 - tau l/2)), the powers
    max|r|^k exactly. Otherwise: the power product and its floor (3 random perturbations of relative 1e-15).
    ``force="pow"``: the power path whatever the symmetry (a tool row)."""
    nL = float(np.linalg.norm(L, 2))
    d1 = float(np.linalg.norm(L - L.T, 2) / nL)
    row = {"D1": d1, "nL": nL, "tau": tau, "k": POW_K}
    if d1 <= 1e-9 and force != "pow":
        lam = np.linalg.eigvalsh(0.5 * (L + L.T))
        fl = 10 * EPS * nL
        lc = np.where(lam <= fl, np.minimum(lam, 0.0), lam)
        r_be = np.abs(1.0 / (1.0 - tau * lc))
        r_tr = np.abs((1.0 + 0.5 * tau * lc) / (1.0 - 0.5 * tau * lc))
        rm = float(max(r_be.max(), r_tr.max()))
        row.update({"path": "eig", "lam_max": float(lam.max()), "lam_floor": fl, "r_BE": float(r_be.max()),
                    "r_TR": float(r_tr.max()), "pow": max(rm, rm ** POW_K)})
        return row
    base = _pow_max(L, tau)
    rng = np.random.default_rng(seed)
    fl_pow = 0.0
    for _ in range(3):
        G = rng.standard_normal(L.shape)
        pert = _pow_max(L + 1e-15 * nL * G / np.linalg.norm(G, 2), tau)
        fl_pow = max(fl_pow, max(abs(pert[k] - base[k]) for k in base))
    row.update({"path": "pow", "pow_BE": base["BE"], "pow_TR": base["TR"], "fl_pow": fl_pow})
    return row


def m4_word_v13(row):
    """One structure row's v1.3 M4 word: 安定 / 1 を超える / 読めない（丸めの床）."""
    if row["path"] == "eig":
        return "安定" if row["pow"] <= 1 + LINE_STAB else "1 を超える"
    exc = max(row["pow_BE"], row["pow_TR"]) - 1
    if exc <= LINE_STAB:
        return "安定"
    return "1 を超える" if exc > 10 * row["fl_pow"] else "読めない（丸めの床）"


def m34_v13(structure_rows):
    """v1.3: M3 as v1.2.1; M4 symmetric (D1 <= 1e-9) and every row 安定; 条件 5 from both."""
    S = structure_rows
    cons = m34(S)["M3"] == "保存"
    sym = all(v["v13"]["D1"] <= 1e-9 for v in S)
    ws = [m4_word_v13(v["v13"]) for v in S]
    if "1 を超える" in ws:
        m4 = "対称・安定でない（1 を超える）"
    elif "読めない（丸めの床）" in ws:
        m4 = "読めない（丸めの床）"
    else:
        m4 = "対称・安定" if sym else "対称でない"
    c5 = ("読めない" if m4.startswith("読めない") else
          ("前提を満たす" if (cons and m4 == "対称・安定") else "採らない（条件 5）"))
    return {"M3": "保存" if cons else "保存でない", "M4": m4, "条件5": c5}


PHI_WIDTH, PHI_C = 0.05, 1.0       # tool row (ii): u_h = u + c h phi, phi = sum over Gamma of exp(-(d / 0.05)^2)


def _slopes(vals, ns):
    return orders(vals, ns)


def t13_i(r=10.0):
    """(i) the reference (T = I, the 2-point flux) at the spec grids and phases (ratio 10): v1.3's local L2 of Q1 on
    [際セル] and [近傍], both last slopes in [1.9, 2.1]."""
    ns = [16 * q for q in SPEC_QS]
    out = {}
    for a in SPEC_PHASES:
        per = [errors_one_grid(n, a, r, mode="identity") for n in ns]
        for reg in ("際セル", "近傍"):
            out["%g|%s" % (a, reg)] = _slopes([p[("Q1", reg)][2] for p in per], ns)
    return {"slopes": out, "ok": all(1.9 <= v <= 2.1 for o in out.values() for v in o)}


def t13_ii(r=10.0):
    """(ii) a made-up 1st-order error localised at Gamma: u_h - u = c h phi; v1.3's local L2 on [際セル] and [近傍],
    both last slopes in [0.9, 1.1]."""
    ns = [16 * q for q in SPEC_QS]
    out = {}
    for a in SPEC_PHASES:
        vals = {reg: [] for reg in ("際セル", "近傍")}
        for n in ns:
            x, u, f = exact(n, _phase_pair(a), r)
            X = Q_X(n, a)
            err = PHI_C * (1.0 / n) * np.sum([np.exp(-(_dist(x, (Xi,)) / PHI_WIDTH) ** 2) for Xi in X], axis=0)
            regs = u_regions(n, x, X)
            for reg in vals:
                vals[reg].append(_norms(err, u, regs[reg])[2])
        for reg, v in vals.items():
            out["%g|%s" % (a, reg)] = _slopes(v, ns)
    return {"slopes": out, "ok": all(0.9 <= v <= 1.1 for o in out.values() for v in o)}


def _sym_op(n, lam, seed=1):
    Q = np.linalg.qr(np.random.default_rng(seed).standard_normal((n, n)))[0]
    L = Q @ np.diag(lam) @ Q.T
    return 0.5 * (L + L.T)


def t13_iii():
    """(iii) M4's known answers (tau = 1/64, n = 32): (a) symmetric, one eigenvalue +1e-3 ||L|| -> 1 を超える;
    (b) a Jordan block [[0, 1/tau], [0, 0]] beside a negative definite block -> the power path reads 1 を超える;
    (c) only a sub-floor change (one eigenvalue 0 -> +1e-15 ||L||, and relative 1e-15 random) -> not 1 を超える, on
    the eigenvalue path and on the forced power path."""
    n, tau = 32, 1.0 / 64
    lam = -np.linspace(0.0, 1e4, n)
    L0 = _sym_op(n, lam)
    nL = float(np.linalg.norm(L0, 2))
    la = lam.copy()
    la[0] = 1e-3 * nL
    w_a = m4_word_v13(m4_v13(_sym_op(n, la), tau))
    Lb = np.zeros((n, n))
    Lb[:n - 2, :n - 2] = _sym_op(n - 2, lam[1:n - 1])
    Lb[n - 2, n - 1] = 1.0 / tau
    w_b = m4_word_v13(m4_v13(Lb, tau))
    lc = lam.copy()
    lc[0] = 1e-15 * nL
    Lc = _sym_op(n, lc)
    G = np.random.default_rng(2).standard_normal((n, n))
    Lc2 = L0 + 1e-15 * nL * G / np.linalg.norm(G, 2)
    w_c = [m4_word_v13(m4_v13(Lc, tau)), m4_word_v13(m4_v13(Lc2, tau)), m4_word_v13(m4_v13(Lc2, tau, force="pow"))]
    words = {"a": w_a, "b": w_b, "c": w_c}
    return {"words": words, "ok": w_a == "1 を超える" and w_b == "1 を超える" and all(w != "1 を超える" for w in w_c)}


def tools_v13():
    t = {"i": t13_i(), "ii": t13_ii(), "iii": t13_iii()}
    t["ok"] = all(v["ok"] for v in t.values())
    return t


def gate_row():
    with OC.trace() as tr:
        build(96, PHASES[1], 10.0, "adjoint")
    rec = OC.space_record(tr)
    return {"status": OC.gate_space(rec, "CCD")[0], "class": rec["space_operator_class"], "record": rec}


def t1_row():
    """T1: the reference (T = I) is 2nd order (n = 96 -> 176, phase (0.4, 0.8), r = 10): 2 +- 0.35."""
    e = [float(solve(n, PHASES[1], 10.0, "identity")[0].max()) for n in (96, 176)]
    s = math.log(e[0] / e[1]) / math.log(176 / 96)
    return {"slope": s, "ok": abs(s - 2) <= 0.35}


def _phase_pair(a):
    return (a, a)


def _side_masks(n, info):
    """Intervals g (between nodes g, g + 1) and nodes per side ("+": beta = r, "-": beta = 1), the cut intervals out."""
    g1, g2 = info["g"]
    iv_p = np.zeros(n, bool)
    iv_p[g1 + 1:g2] = True
    iv_m = np.ones(n, bool)
    iv_m[g1:g2 + 1] = False
    nd_p = np.zeros(n, bool)
    nd_p[g1 + 1:g2 + 1] = True
    nd_m = ~nd_p
    return {"+": (iv_p, nd_p), "-": (iv_m, nd_m)}


def _dist(x, X):
    return np.min([np.minimum(np.abs(x - Xi), 1 - np.abs(x - Xi)) for Xi in X], axis=0)


def _edge(mask, x, X, k=2):
    """The k members of ``mask`` nearest to each interface (by distance)."""
    out = np.zeros(mask.size, bool)
    for Xi in X:
        d = np.minimum(np.abs(x - Xi), 1 - np.abs(x - Xi))
        d = np.where(mask, d, np.inf)
        out[np.argsort(d)[:k]] = True
    return out


def _norms(err, ref, m, dom=None):
    """(L-inf over max|ref| on the whole line, v1.2.1's local L2 over the region's exact L2, v1.3's local L2:
    rms(err; region) / S_q with S_q the exact value's rms over the quantity's whole domain ``dom``, E #145 7451484139 1)."""
    if not m.any():
        return None, None, None
    dom = np.ones(m.size, bool) if dom is None else dom
    return (float(np.abs(err[m]).max() / np.abs(ref).max()),
            float(np.sqrt(np.sum(err[m] ** 2)) / max(np.sqrt(np.sum(ref[m] ** 2)), 1e-300)),
            float(np.sqrt(np.mean(err[m] ** 2)) / max(np.sqrt(np.mean(ref[dom] ** 2)), 1e-300)))


def u_regions(n, x, X):
    """The regions of Q1 (u on the nodes): [際セル] the 2 nodes nearest each interface, [近傍], [内部], [全]."""
    return {"際セル": _edge(np.ones(n, bool), x, X), "近傍": _dist(x, X) <= DELTA, "内部": _dist(x, X) > DELTA,
            "全": np.ones(n, bool)}


def b2(a):
    return a * a - a + 1.0 / 6.0


def b3(a):
    return a * (a - 0.5) * (a - 1.0)


def jumps(n, ph, r, order):
    """D's #518 70.1 (head 9150f17): J_Gamma = (h^2/2) B2(a) [1/beta] f(x_Gamma) - (h^3/3) B3(a) [1/beta] f'(x_Gamma),
    [1/beta] = 1/beta_right - 1/beta_left (Gamma_1: 1 -> r, Gamma_2: r -> 1), f = W cos(W x). order 2: the h^2 term only."""
    g1, g2, a1, a2, x1, x2 = geometry(n, ph)
    h = 1.0 / n
    out = []
    for a, x, jb in ((a1, x1, 1.0 / r - 1.0), (a2, x2, 1.0 - 1.0 / r)):
        J = 0.5 * h * h * b2(a) * jb * W * math.cos(W * x)
        if order >= 3:
            J -= (h ** 3 / 3.0) * b3(a) * jb * (-W * W * math.sin(W * x))
        out.append(J)
    return out


def correction(n, ph, r, order):
    """D's #518 70.2: gamma_Gamma = -J_Gamma added to the cut interval's gradient (the matrix unchanged): the flux
    b T^T (Gd u - gamma), the right side f + (1/h) Dm T diag(b) T^T gamma. order 0: none."""
    gam = np.zeros(n)
    if order:
        g1, g2 = geometry(n, ph)[:2]
        J1, J2 = jumps(n, ph, r, order)
        gam[g1], gam[g2] = -J1, -J2
    return gam


def c_error(d, n, g):
    """The flux constant's error as D's 482_107 run(): the mean flux error over the intervals more than 10 intervals
    (index distance) from both cut intervals."""
    idx = np.arange(n)
    df = np.min([np.minimum(np.abs(idx - gi), n - np.abs(idx - gi)) for gi in g], axis=0)
    return float(np.mean(d[df > 10]))


REFINE_STEPS = 8                                  # E #557 7455886896 2
REFINE_CONV = 1e-16                               # E's spec 3: the last update <= 1e-16 x max|x|
LD_EPS_MAX = 2e-19                                # E's spec 2 3: np.longdouble must be the x86 80-bit type


def refine_flux(M, T, b, gam, f, u0, h, steps=REFINE_STEPS):
    """E #557 7455886896 (written from D's #518 70.5, not imported): the bordered system's residual taken in the flux
    form v -> Dm (T (b o (T^T (Gd v)))) / h (+ the constant column, the v[0] row) and the right side f +
    Dm T diag(b) T^T gamma / h, all in np.longdouble with the double T, b of build; the double bordered matrix M
    preconditions ``steps`` updates. Returns (x0 (double, plain), x (double, refined), info): info has
    "converged" (the last update <= REFINE_CONV max|x|), "last_update", "res_plain", "res_refined" (the flux-form
    residuals / max|right side|). np.longdouble not extended: (x0, None, {"skipped": ...})."""
    eps = float(np.finfo(np.longdouble).eps)
    n = T.shape[0]
    x0 = None
    LD = np.longdouble
    Tl, bl, hl = T.astype(LD), b.astype(LD), LD(1) / LD(round(1.0 / h))

    def flux(g):
        return Tl @ (bl * (Tl.T @ g))

    def dm(v):
        return v - np.roll(v, 1)
    rhs = np.empty(n + 1, dtype=LD)
    rhs[:n] = f.astype(LD) + dm(flux(gam.astype(LD))) / hl
    rhs[n] = LD(u0)

    def app(v):
        uu = v[:n]
        o = np.empty(n + 1, dtype=LD)
        o[:n] = dm(flux(np.roll(uu, -1) - uu)) / hl + v[n]
        o[n] = v[0]
        return o
    x0 = np.linalg.solve(M, rhs.astype(np.float64))
    scale = float(np.abs(rhs).max())
    if eps > LD_EPS_MAX:
        return x0, None, {"skipped": "拡張精度が無い（eps %.3g）" % eps}
    xl = x0.astype(LD)
    res0 = float(np.abs(rhs - app(xl)).max()) / scale
    last = None
    for _ in range(steps):
        d = np.linalg.solve(M, (rhs - app(xl)).astype(np.float64))
        xl = xl + d.astype(LD)
        last = float(np.abs(d).max())
    xm = float(np.abs(xl).max())
    info = {"converged": bool(last <= REFINE_CONV * xm), "last_update": last / xm, "res_plain": res0,
            "res_refined": float(np.abs(rhs - app(xl)).max()) / scale, "ld_eps": eps}
    return x0, xl.astype(np.float64), info


def mat_add_row(L, rng, eps):
    """E #557 7455772253 1 (A2): to each non-zero element, eps x (the largest |element| of its row) x a standard normal
    (absolute, not relative: L is dense with elements from 2e9 down to 1e-160)."""
    return eps * np.abs(L).max(axis=1, keepdims=True) * rng.standard_normal(L.shape) * (L != 0)


def balance_scale(A):
    """F #557 7456503742: S = diag(1 / sqrt|a_ii|); a zero diagonal uses the row's largest |element|."""
    d = np.abs(np.diag(A)).copy()
    z = d == 0
    d[z] = np.abs(A[z]).max(axis=1)
    return 1.0 / np.sqrt(d)


def solve_balanced(A, rhs):
    """Solve S A S y = S rhs and return x = S y (the same solution; only the solve's scaling changes)."""
    s = balance_scale(A)
    return s * np.linalg.solve(s[:, None] * A * s[None, :], s * rhs)


def quantities(n, a, r, perturb=None, mode="adjoint", corr=0, mat_rng=None, refine=0, mat_eps=None, balance=False):
    """The quantities of E's spec for one grid (form (d)): Q1 u, the flux-type and post-derivative u' and sigma per side,
    R3 (the discrete jumps and the errors against the true stress at the interfaces). ``perturb``: the right side's
    random perturbation (the measured floor). ``mat_rng``: L gets mat_add_row(L, mat_rng, mat_eps) (the matrix's own
    rounding, E #557 7455772253 (A2)). ``refine``: steps of iterative refinement (F #557 7455733487 (b))."""
    from basilisk_cupy.discretization import ccd
    ph = _phase_pair(a)
    L, b, T, info = build(n, ph, r, mode)
    if mat_rng is not None:
        L = L + mat_add_row(L, mat_rng, MAT_EPS if mat_eps is None else mat_eps)
    x, u, f = exact(n, ph, r)
    h = 1.0 / n
    A = np.zeros((n + 1, n + 1))
    A[:n, :n] = L
    A[:n, n] = 1.0
    A[n, 0] = 1.0
    gam = correction(n, ph, r, corr)
    Dm_ = np.eye(n) - np.roll(np.eye(n), 1, axis=0)
    rhs = np.r_[f + (Dm_ @ T @ (b * (T.T @ gam))) / h, u[0]]
    if perturb is not None:
        rhs = rhs + perturb
    sol = solve_balanced(A, rhs) if balance else np.linalg.solve(A, rhs)
    res = float(np.abs(A @ sol - rhs).max() / np.abs(rhs).max())
    rinfo = None
    if refine:                                          # E #557 7455886896: the flux form, extended precision
        _, xr, rinfo = refine_flux(A, T, b, gam, f, u[0], h)
        if xr is not None and rinfo["converged"]:
            sol = xr
        else:
            return {"refine": rinfo, "refine_failed": True}
    uh = sol[:n]
    X = info["X"]
    beta = info["beta"]
    xm = x + h / 2                                                # interval midpoints
    W_ = lambda y: np.sin(W * y) + (exact_c0(ph, r))             # noqa: E731  the exact flux beta u'
    Gd = np.roll(uh, -1) - uh
    F = b * (T.T @ (Gd - gam))                                    # the flux of (d) on the intervals (gamma: 70.2)
    sides = _side_masks(n, info)
    beta_iv = {"+": r, "-": 1.0}
    inner = _dist(x, X) > DELTA
    out = {"res": res, "refine": rinfo, "Q1": {"err": uh - u, "ref": u, "x": x},
           "Q1c": {"err": uh - u - (uh - u)[inner].mean(), "ref": u, "x": x},   # the constant: the interior mean (v1.4)
           "Q1a": {"err": uh - u - (uh - u).mean(), "ref": u, "x": x},          # the constant: every node's mean
           "c": c_error(F - W_(xm), n, info["g"])}                             # the flux constant's error
    for sd, (iv, nd) in sides.items():
        mu = beta_iv[sd]
        # flux type on the side's whole intervals
        out["flux_" + sd] = {"sigma_err": F - W_(xm), "sigma_ref": W_(xm), "du_err": (F - W_(xm)) / mu,
                             "du_ref": W_(xm) / mu, "mask": iv, "x": xm}
        # post derivative: the library CCD D1 (extrapolate closures) on the side's nodes (a periodic wrap for "-")
        idx = np.flatnonzero(nd)
        if sd == "-":
            idx = np.r_[idx[idx > info["g"][1]], idx[idx <= info["g"][0]]]
        m = idx.size
        D1 = OC.call(ccd.ccd_matrices, m, h, "extrapolate", "extrapolate")[0]
        du_h = np.zeros(n)
        du_h[idx] = D1 @ uh[idx]
        du_ex = W_(x) / mu
        out["post_" + sd] = {"du_err": np.where(nd, du_h - du_ex, 0.0), "du_ref": np.where(nd, du_ex, 0.0),
                             "sigma_err": np.where(nd, mu * (du_h - du_ex), 0.0), "sigma_ref": np.where(nd, mu * du_ex, 0.0),
                             "mask": nd, "x": x}
    # R3: each side's values extrapolated to each interface (cubic through the side's 4 nearest points)
    def extrap(vals, pts, mask, Xi):
        d = np.minimum(np.abs(pts - Xi), 1 - np.abs(pts - Xi))
        sel = np.argsort(np.where(mask, d, np.inf))[:4]
        p_ = pts[sel] - Xi
        p_ = np.where(p_ > 0.5, p_ - 1, np.where(p_ < -0.5, p_ + 1, p_))
        return float(np.polyval(np.polyfit(p_, vals[sel], 3), 0.0))
    r3 = []
    for Xi in X:
        up = extrap(uh, x, sides["+"][1], Xi)
        um = extrap(uh, x, sides["-"][1], Xi)
        sp = extrap(F, xm, sides["+"][0], Xi)
        sm = extrap(F, xm, sides["-"][0], Xi)
        sx = float(W_(np.array(Xi)))
        scale_s = float(np.abs(W_(xm)).max())
        r3.append({"jump_u": abs(up - um) / np.abs(u).max(), "jump_sigma": abs(sp - sm) / scale_s,
                   "sigma_err_plus": abs(sp - sx) / scale_s, "sigma_err_minus": abs(sm - sx) / scale_s})
    out["R3"] = {k: max(v[k] for v in r3) for k in r3[0]}
    out["regions_u"] = u_regions(n, x, X)
    return out


def exact_c0(ph, r):
    x1, x2 = (5 + ph[0]) / 16.0, (11 + ph[1]) / 16.0
    Lp, Lm = x2 - x1, 1.0 - (x2 - x1)
    ip = (-math.cos(W * x2) + math.cos(W * x1)) / W
    return -(ip / r - ip) / (Lp / r + Lm)


def errors_one_grid(n, a, r, perturb=None, mode="adjoint", corr=0, consts=None, mat_rng=None, refine=0, mat_eps=None,
                    balance=False):
    """Every (quantity, side, kind, region, norm) error of one grid as a flat dict. ``consts`` (default: when
    corrected): also the rows Q1c (the interior mean, E v1.4) and Q1a (every node's mean)."""
    consts = bool(corr) if consts is None else consts
    Q = quantities(n, a, r, perturb, mode, corr, mat_rng, refine, mat_eps, balance)
    if Q.get("refine_failed"):
        return {"refine": Q["refine"], "refine_failed": True}
    e = {"res": Q["res"]}
    if refine:
        e["refine"] = Q["refine"]
    for reg, m in Q["regions_u"].items():
        e[("Q1", reg)] = _norms(Q["Q1"]["err"], Q["Q1"]["ref"], m)
        if consts:
            for q in ("Q1c", "Q1a"):
                e[(q, reg)] = _norms(Q[q]["err"], Q[q]["ref"], m)
    if corr:
        e[("c",)] = (abs(Q["c"]), None, None)
    for kind in ("flux", "post"):
        for sd in ("+", "-"):
            q = Q["%s_%s" % (kind, sd)]
            near = _dist(q["x"], Q_X(n, a)) <= DELTA
            for reg, m in (("際セル", _edge(q["mask"], q["x"], Q_X(n, a))), ("近傍", q["mask"] & near)):
                for name in ("du", "sigma"):
                    e[("%s_%s" % (name, kind), sd, reg)] = _norms(q[name + "_err"], q[name + "_ref"], m, q["mask"])
    for k, v in Q["R3"].items():
        e[("R3", k)] = (v, None, None)
    return e


def Q_X(n, a):
    return ((5 + a) / 16.0, (11 + a) / 16.0)


MAT_EPS = 1e-16                                   # E #557 7455772253 1: x the row's largest |element|
ROUND_DRAWS = 3                                   # E 2: three draws + the plain value
ROUND_SEED = 557                                  # fixed before the run
ROUND_LINE = 0.2                                  # E 2: the slopes' spread over the 4 (3.8 vs 4.0)


def floor(n, a, r, seed=0, corr=0):
    """The measured floor (#547's T5): the largest change of every quantity when the right side is perturbed by
    1e-15 x max|b| at random (3 draws)."""
    base = errors_one_grid(n, a, r, corr=corr)
    rng = np.random.default_rng(seed)
    fl = {}
    ph = _phase_pair(a)
    x, u, f = exact(n, ph, r)
    scale = max(np.abs(f).max(), abs(u[0]))
    for _ in range(3):
        e = errors_one_grid(n, a, r, 1e-15 * scale * rng.standard_normal(n + 1), corr=corr)
        for k, v in base.items():
            if k == "res" or v[0] is None:
                continue
            d = abs(e[k][0] - v[0])
            fl[k] = max(fl.get(k, 0.0), d)
    return fl


def round_rep(a, r, corr=0, ns=None, plain=None, eps=None, seed=ROUND_SEED, draws=ROUND_DRAWS):
    """E #557 7455772253 2 (A1): the last two slopes (ns[-3] -> ns[-2] -> ns[-1]) of every quantity and norm, for the
    plain solve and ``draws`` solves with L + mat_add_row (each grid its own draw, from one seed's sequence). Returns
    {key|norm: {"slopes": [[s1, s2] x (1 + draws)], "spread": [d1, d2], "unread": spread > ROUND_LINE}}.
    plain: the plain errors of the three grids (errors_one_grid dicts), if already computed."""
    ns = ns or [16 * q for q in SPEC_QS][-3:]
    plain = plain or [errors_one_grid(n, a, r, corr=corr) for n in ns]
    rng = np.random.default_rng(seed)
    runs = [plain] + [[errors_one_grid(n, a, r, corr=corr, mat_rng=rng, mat_eps=eps) for n in ns] for _ in range(draws)]
    out = {}
    for k in plain[0]:
        if k == "refine":
            continue
        if k in ("res", "refine"):
            continue
        for ni, norm in ((0, "Linf"), (1, "L2"), (2, "L2v13")):
            vs = [[g[k][ni] for g in run] for run in runs]
            if any(v is None or v <= 0 for row in vs for v in row):
                continue
            sl = [[math.log(v[i] / v[i + 1]) / math.log(ns[i + 1] / ns[i]) for i in range(len(ns) - 1)] for v in vs]
            sp = [max(s[i] for s in sl) - min(s[i] for s in sl) for i in range(len(ns) - 1)]
            out["|".join(map(str, k)) + "|" + norm] = {"slopes": sl, "spread": sp, "unread": bool(max(sp) > ROUND_LINE)}
    return out


def under_floor(err, fl):
    """E v1: an error under 10 x the measured floor is not read."""
    return err < 10 * fl


def read_case_spec(a, r, corr=0, rounding=False, refine_ratios=()):
    """rounding (E #557 7455772253): every row also gets ``round`` (round_rep) and its ``unread``; refine_ratios: for
    these ratios, the errors of the flux-form refinement (refine_flux) are recorded beside: per row ``refined`` (err,
    order, dev = |plain - refined|), and ``refine_info`` per grid; a grid not converged: no refined values for the case
    (E #557 7455886896 2, 4: not read, not compared)."""
    ns = [16 * q for q in SPEC_QS]
    per = [errors_one_grid(n, a, r, corr=corr) for n in ns]
    fl = floor(ns[-1], a, r, corr=corr)
    rr = round_rep(a, r, corr, ns[-3:], per[-3:]) if rounding else {}
    ref = [errors_one_grid(n, a, r, corr=corr, refine=1) for n in ns] if r in refine_ratios else None
    ref_info = [p.get("refine") for p in ref] if ref is not None else None
    if ref is not None and any(p.get("refine_failed") for p in ref):
        ref = None
    keys = [k for k in per[0] if k != "res"]
    out = {"n": ns, "res_max": max(p["res"] for p in per), "rows": {}}
    for k in keys:
        for ni, norm in ((0, "Linf"), (1, "L2"), (2, "L2v13")):
            vals = [p[k][ni] for p in per]
            if any(v is None for v in vals):
                continue
            o = orders(vals, ns)
            under = under_floor(vals[-1], fl.get(k, 0.0)) if ni == 0 else None
            out["rows"]["|".join(map(str, k)) + "|" + norm] = {"err": vals, "slopes_all": [
                math.log(vals[i] / vals[i + 1]) / math.log(ns[i + 1] / ns[i]) if vals[i] > 0 and vals[i + 1] > 0 else None
                for i in range(len(ns) - 1)], "order": o, "under_floor": under}
            key = "|".join(map(str, k)) + "|" + norm
            if rounding:
                out["rows"][key]["round"] = rr.get(key)
                out["rows"][key]["round_unread"] = bool(rr.get(key) is None or rr[key]["unread"])
            if ref is not None:
                rv = [p[k][ni] for p in ref]
                out["rows"][key]["refined"] = {"err": rv, "order": orders(rv, ns),
                                               "dev": [abs(x - y) for x, y in zip(vals, rv)]}
    if ref_info is not None:
        out["refine_info"] = {"grids": ref_info, "used": ref is not None}
    return out


def _row(rec, key):
    """The rows of every phase / ratio for one row key."""
    return [(a, r, c["rows"].get(key)) for (a, r), c in rec.items()]


def word_line(rows, line, phases=SPEC_PHASES):
    """All phases (and every ratio), both last slopes >= line, the floor not under: 'ok' / 'no' / 'unread'."""
    sel = [x for x in rows if x[0] in phases]
    if not sel or any(x[2] is None for x in sel):
        return "unread"
    if any(x[2]["under_floor"] for x in sel):
        return "unread"
    if any(x[2].get("round_unread") for x in sel):                # E #557 7455772253 2 (A1)
        return "unread_round"
    return "ok" if all(v is not None and v >= line for x in sel for v in x[2]["order"]) else "no"


def band(rows, phases=SPEC_PHASES):
    """Q4's bands (E v1 2): the worst last slope: >= 1.8 2 次以上, 0.8-1.8 1 次, else the value."""
    vals = [v for x in rows if x[0] in phases and x[2] for v in x[2]["order"] if v is not None]
    if not vals:
        return "読めない"
    w = min(vals)
    return "2 次以上" if w >= 1.8 else ("1 次" if w >= 0.8 else "%.2f" % w)


def res_line(r, scaled=False):
    """The residual gate: 1e-10 (v1.1); ``scaled`` (E v1.4, #145 7454087004): 1e-10 max(1, r), r the viscosity ratio."""
    return 1e-10 * max(1.0, r) if scaled else 1e-10


def make_words_spec(rec, tools, l2="L2", q1="Q1", res_scaled=False):
    """The words of E's spec (M1-M4, R1-R3) from the per-case records ``rec[(a, r)]``; ``l2``: the local L2 row
    ("L2" v1.2.1, "L2v13" v1.3); ``q1``: the u row ("Q1" u_0 pinned, "Q1c" the constant by the interior mean);
    ``res_scaled``: the residual gate 1e-10 max(1, r) (v1.4) instead of 1e-10."""
    W_ = {}
    if tools["T0"]["status"] != "OK" or tools["T0"]["class"] != "CCD" or not tools["T1"]["ok"] or not tools["phase"]:
        return {"all": "読まない（道具の行）"}
    if any(c["res_max"] > res_line(k[1], res_scaled) for k, c in rec.items()):
        W_["残差"] = "読めない（残差）"
    rec = {k: c for k, c in rec.items() if c["res_max"] <= res_line(k[1], res_scaled)}   # off the gate: not read
    worst3 = SPEC_PHASES[:3]
    m2 = [word_line(_row(rec, "%s|%s|%s" % (q1, reg, nm)), LINE_NEAR, worst3) for reg in ("際セル", "近傍", "全")
          for nm in ("Linf", l2)]
    m2_half = [word_line(_row(rec, "%s|%s|%s" % (q1, reg, nm)), LINE_NEAR, (1 / 2,)) for reg in ("際セル", "近傍", "全")
               for nm in ("Linf", l2)]
    if "unread" in m2:
        W_["M2"] = "読めない（床・欠け）"
    elif "unread_round" in m2 + m2_half:
        W_["M2"] = "確かめられない（丸め）"
    elif all(x == "ok" for x in m2) and THEORY_ORDER >= 2:
        W_["M2"] = "界面の近く 2 次以上" if all(x == "ok" for x in m2_half) else "1/2 の位相で届かない（成立としない）"
    else:
        W_["M2"] = "界面の近く 2 次以上ではない"
    m1 = [word_line(_row(rec, "%s|内部|%s" % (q1, nm)), LINE_INT) for nm in ("Linf", l2)]
    W_["M1"] = ("読めない（床・欠け）" if "unread" in m1 else "確かめられない（丸め）" if "unread_round" in m1 else
                ("内部 3.8 以上" if all(x == "ok" for x in m1) else "内部 3.8 に届かない"))
    for kind in ("flux", "post"):
        for name, tag in (("du", "R1"), ("sigma", "R2")):
            ws = [word_line(_row(rec, "%s_%s|%s|%s|%s" % (name, kind, sd, reg, nm)), LINE_NEAR)
                  for sd in ("+", "-") for reg in ("際セル", "近傍") for nm in ("Linf", l2)]
            W_["%s_%s" % (tag, kind)] = ("読めない（床・欠け）" if "unread" in ws else "確かめられない（丸め）"
                                         if "unread_round" in ws else
                                         ("研究の目標：届いた" if all(x == "ok" for x in ws) else "研究の目標：届かない"))
    W_["R3_離散"] = {k: band(_row(rec, "R3|%s|Linf" % k)) for k in ("jump_u", "jump_sigma")}
    W_["R3_真値"] = {k: band(_row(rec, "R3|%s|Linf" % k)) for k in ("sigma_err_plus", "sigma_err_minus")}
    return W_


NOTE_V13 = ("v1.3 の読み直し（B #145 7451468456 の 5）：M2 の局所 L2 の見かけの 1 次は分母の尺度による。同じ節点の L∞ は"
            " 版 1.2.1 の記録で既に 2 次（記録の Q1|際セル|Linf の傾き）")


def m34(structure_rows):
    """M3 (conservation) and M4 (symmetry, stability): E v1 6."""
    S = structure_rows
    sym = all(v["D1"] <= 1e-9 for v in S)
    cons = all(v["D3"] <= 1e-10 for v in S)
    stab = all(v["D2_re"] <= 1e-10 and v[k] <= 1 + 1e-10 for v in S for k in ("D5_BE", "D5_TR", "D5_BE_pow", "D5_TR_pow"))
    return {"M3": "保存" if cons else "保存でない", "M4": "対称・安定" if (sym and stab) else "対称・安定でない",
            "条件5": "前提を満たす" if (sym and cons and stab) else "採らない（条件 5）"}


def summary(words, nrec):
    flat = []
    for k, v in words.items():
        flat += [(k + ":" + kk, vv) for kk, vv in v.items()] if isinstance(v, dict) else [(k, v)]
    return "SUMMARY cases=%d words=%d %s" % (nrec, len(flat), " ".join("%s=%s" % kv for kv in flat))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    rec = {"pred": PRED}
    tools = {"T0": gate_row(), "T1": t1_row()}
    tools["phase"] = all(abs(geometry(16 * q, _phase_pair(a))[2] - a) <= 1e-9 and abs(geometry(16 * q, _phase_pair(a))[3] - a) <= 1e-9
                         for q in SPEC_QS for a in SPEC_PHASES)
    rec["tools"] = {k: ({x: v[x] for x in ("status", "class")} if k == "T0" else v) for k, v in tools.items()}
    rec["tool_record"] = tools["T0"]["record"]
    t13 = tools_v13()
    rec["tools_v13"] = t13
    print("TOOLS T0=%s/%s T1=%s phase=%s v13: i=%s ii=%s iii=%s %s" % (
        tools["T0"]["status"], tools["T0"]["class"], tools["T1"]["ok"], tools["phase"], t13["i"]["ok"],
        t13["ii"]["ok"], t13["iii"]["ok"], t13["iii"]["words"]), flush=True)
    if argv[1:] == ["--tools"]:
        json.dump(rec, open(argv[0], "w"), ensure_ascii=False, default=float, indent=1, sort_keys=True)
        print("stage=tools", flush=True)
        return 0
    if tools["T0"]["status"] != "OK" or tools["T0"]["class"] != "CCD":
        rec["words"] = {"all": "読まない（門：%s）" % tools["T0"]["class"]}
        json.dump(rec, open(argv[0], "w"), ensure_ascii=False, default=str, indent=1, sort_keys=True)
        print("stage=stopped (gate)", flush=True)
        return 1
    cases = {(a, r): read_case_spec(a, r) for a in SPEC_PHASES for r in SPEC_RATIOS}
    st = [structure(16 * q, _phase_pair(a), r) for a in SPEC_PHASES for r in SPEC_RATIOS for q in SPEC_QS[:2]]
    words = make_words_spec(cases, tools)
    words.update(m34(st))
    if t13["ok"]:
        w13 = make_words_spec(cases, tools, "L2v13")
        w13.update(m34_v13(st))
    else:
        w13 = {"all": "読めない（道具の行）"}
    rec["cases"] = {"%g_%g" % k: v for k, v in cases.items()}
    rec["structure"] = st
    rec["words"] = {"v1.2.1": words, "v1.3": w13}
    rec["note_v13"] = NOTE_V13
    rec["summary"] = {"v1.2.1": summary(words, len(cases)), "v1.3": summary(w13, len(cases))}
    json.dump(rec, open(argv[0], "w"), ensure_ascii=False, default=float, indent=1, sort_keys=True)
    print(rec["summary"]["v1.2.1"].replace("SUMMARY", "SUMMARY v1.2.1"), flush=True)
    print(rec["summary"]["v1.3"].replace("SUMMARY", "SUMMARY v1.3"), flush=True)
    print("stage=done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
