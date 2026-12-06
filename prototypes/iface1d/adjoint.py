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
Usage: python -m prototypes.iface1d.adjoint <out.json>
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np

from prototypes import opclass as OC

W = 6 * math.pi
PHASES = ((0.2, 0.6), (0.4, 0.8), (0.8, 0.4))
QS = (6, 11, 16, 21)
RATIOS = (1.0, 10.0, 1e3)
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
    return out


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


def read_case(ph, r):
    ns = [16 * q for q in QS]
    out = {"err": {k: [] for k in ("際", "内部", "全")}, "ref_err": [], "res": []}
    for n in ns:
        e, res, L, b, info = solve(n, ph, r, "adjoint")
        Rg = regions(n, info)
        for k in out["err"]:
            out["err"][k].append(float(e[Rg[k]].max()))
        out["res"].append(res)
        out["ref_err"].append(float(solve(n, ph, r, "identity")[0].max()))
    out["order"] = {k: orders(v, ns) for k, v in out["err"].items()}
    out["ratio_d_over_b"] = [a / b for a, b in zip(out["err"]["全"], out["ref_err"])]
    out["degenerate"] = any(v[-1] < 1e-11 for v in out["err"].values())
    out["res_ok"] = max(out["res"]) <= 1e-10
    return out


def make_words(rec):
    w = {}
    if rec["T0"]["status"] != "OK" or rec["T0"]["class"] != "CCD":
        return {"all": "読まない（門：%s）" % rec["T0"]["class"]}
    if not rec["T1"]["ok"]:
        return {"all": "読まない（道具の行 T1：基準が 2 次でない）"}
    S = rec["structure"].values()
    w["D1"] = "当たり" if all(v["D1"] <= 1e-9 for v in S) else "外れ"
    w["D2"] = "当たり" if all(v["D2_re"] <= 1e-9 and v["D2_im"] <= 1e-9 for v in S) else "外れ"
    w["D3"] = "当たり" if all(v["D3"] <= 1e-10 for v in S) else "外れ"
    w["D4"] = "当たり" if all(v["D4_min"] > 0 for v in S) else "外れ"
    w["D5"] = "当たり" if all(v[k] <= 1 + 1e-9 for v in S for k in ("D5_BE", "D5_TR", "D5_BE_pow", "D5_TR_pow")) else "外れ"
    O = rec["orders"].values()
    if any(not o["res_ok"] or o["degenerate"] for o in O):
        w["D6"] = "確かめられない（残差・退化）"
    else:
        w["D6"] = "当たり" if all(abs(v - 2) <= TOL_ORDER for o in O for reg in o["order"].values() for v in reg) else "外れ"
    w["D7"] = "当たり" if all(1.5 <= x <= 4 for o in O for x in o["ratio_d_over_b"]) else "外れ"
    w["D8"] = "記録だけ"
    return w


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    rec = {"pred": PRED, "phases": PHASES, "qs": QS, "ratios": RATIOS}
    rec["T0"] = gate_row()
    rec["T1"] = t1_row()
    if rec["T0"]["status"] != "OK" or rec["T0"]["class"] != "CCD":
        rec["words"] = make_words(rec)
        json.dump(rec, open(argv[0], "w"), ensure_ascii=False, default=str, indent=1, sort_keys=True)
        print("stage=stopped (gate)", flush=True)
        return 1
    rec["structure"] = {"%g_%g_%g_%d" % (ph[0], ph[1], r, 16 * q): structure(16 * q, ph, r)
                        for ph in PHASES for r in RATIOS for q in QS[:2]}
    rec["orders"] = {"%g_%g_%g" % (ph[0], ph[1], r): read_case(ph, r) for ph in PHASES for r in RATIOS}
    rec["words"] = make_words(rec)
    json.dump(rec, open(argv[0], "w"), ensure_ascii=False, default=float, indent=1, sort_keys=True)
    print("stage=done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
