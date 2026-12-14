"""#145 G6, plan A' stage 1b (F; D's #518 74.6, #145 7454364963; E's reading spec v2D-1b-1.0 #145 7457860507 and
7458601419 / 7458604044; F: the solve plan (A) #145, A' 7458983190): the line-wise T (CCD-derived) in the cut-cell form.

THE PROBLEM RUN (record line 1): stage 1b is the question whether the line-wise T DERIVED FROM CCD (blocks m >= 6)
can be joined to a static 2-D scalar diffusion of a form unrelated to CCD. NOT the CCD two-phase solver, NOT the
pressure projection. gamma = 1/(2 beta) as in stage 1 (not changed). Words say "seen", not "proved".
Forms (the same problem, grids, phases, ratios):
  (M)  line-wise T + the stage-1b right side (uncut cells: the source's point value at the centroid x |cell|; the cut
       sub-cells: stage 1's integral);
  (C1) T = I + the stage-1b right side;
  (C0) T = I + stage 1's right side: read from stage 1's record (docs/figures/cutcell2d_stage1.json, commit 3550a5d;
       model.py / stage1.py's solve unchanged since -- not run again).
Solve (M): the blocks' aux unknowns eliminated by banded sparse LU, GMRES on [F_b | phi | lambda] preconditioned by the
same system with T = I on the blocks (tline._solve_reduced); stop at the relative residual tline.GMRES_RTOL = 1e-11;
the iterations and the residual are recorded for every grid; (C1): stage 1's direct solve.
Grids, phases, ratios, regions: stage 1's (q = 9, 17, 25, 33; the last two pairs), + [遠] = distance > 1/4. The floor:
stage 1's (3 right-side draws of 1e-15 max|f|, 10 x). Readings (i)-(v) below; the lines as named constants (PRED's A
text names them; a test checks the numbers).
Usage: OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 python -m prototypes.cutcell2d.stage1b <out.json> [--tools | --smoke]
"""

from __future__ import annotations

import json
import math
import os
import resource
import sys
import time

import numpy as np

from prototypes.cutcell2d import model as Mo
from prototypes.cutcell2d import stage1 as S1
from prototypes.cutcell2d import tline as TL

SPEC_QS = S1.SPEC_QS
FAR = 0.25                                    # E (iii): [遠] = distance > 1/4
LINE_INT = 3.8                                # E (i): the interior's last two slopes, (iii) the far region's
RK_LINE = 1e-12                               # E (ii): |sum rhs| / sum|rhs| on every case and grid
RES_FRAC = 0.1                                # F / E T6: the stopping residual <= 1/10 of every row's error
ALT_RTOL = 1e-10                              # E v2D-1b-1.1 3: the looser stop at q = 25, 33 ...
ALT_SLOPE_TOL = 0.2                           # ... the [内部] / [遠] last two slopes within 0.2 of the 1e-12 ones
T1_LINES = (3.8, (1.8, 2.2), 1e-12)           # E T1: (M) both >= 3.8, (C1) both in [1.8, 2.2], the sum ratio
T2_BAND = (0.9e-3, 1.1e-3)                    # E T2: a uniform 1e-3 max|rhs| addition read as 1e-3 (relative)
T3_LINES = (1e-12, -1e-10, 1e-12, 1 + 1e-10)  # E T3: sym, min eig, colsum, step norm
T4_TOL = 1e-12                                # E T4: sparse = dense, S M^-1 R = the library's D2
T6_FRAC = 0.1                                 # E v2D-1b-1.2: iterative - direct <= 1/10 of every read row's error
MAX_FAIL_FRACTION = 0.25                      # E: more than 1/4 of the cases at the iteration cap: (A) not built
FORMS = ("M", "C1")

PRED_SOURCE = "E：読みの仕様 v2D-1b-1.0（#145 7457860507・7458601419・7458604044）。D：#518 74.6 節・#145 7454364963（右辺の和の傾き 2）"
PRED = {
    "i": {"D": "（E の仕様。D の見込みの数は無い）",
          "A": "(M) の [内部] の L∞ と L2v13 の最後の 2 対の傾きが、全ての組で LINE_INT = 3.8 以上で「戻る」、1 つでも下なら「戻らない」。"
               "(ii) が外れの組には「右辺が整合しない状態の次数」と付記。(C1)・(C0) の同じ行を並べる"},
    "ii": {"D": "右辺の和 ÷ Σ|右辺| の h に対する傾き 2",
           "A": "全ての組・格子で r_k = |Σ 右辺| / Σ|右辺| ≤ RK_LINE = 1e-12 なら当たり。外れの組は引いた量（Σ 右辺 / 部分セルの数）を記録"},
    "iii": {"D": "（E の仕様）",
            "A": "[遠]（距離 > FAR = 0.25）の L∞ の最後の 2 対の傾きが LINE_INT = 3.8 以上で「低次は [遠] に伝わらない」、下なら「全体に伝わる」。"
                 "誤差の最大の場所の界面からの距離を記録"},
    "iv": {"D": "（E の仕様）",
           "A": "N = 32 の全ての組で、K の非対称 ≤ 1e-12・最小固有値 ≥ -1e-10・零空間 1・列の和 ≤ 1e-12・1 段の写像 ≤ 1 + 1e-10 なら「保たれる」"},
    "v": {"D": "（E の仕様）", "A": "時間・メモリ・nnz・反復の数を記録。語なし"},
}


def rk_ratio(f):
    """E (ii): |sum rhs| / sum |rhs|."""
    return float(abs(f.sum()) / np.abs(f).sum())


def subtracted(f, nP):
    """What the border absorbs (the rows' sum / the number of sub-cells)."""
    return float(f.sum() / nP)


def far_mask(dist):
    return dist > FAR


def source(g, ex, x, y, beta):
    """div(beta grad u) of Exact (psi = p x + q y, w = -q x + p y): (p^2 + q^2) cos(2 pi w) (2 pi cos(2 pi s) - 4 pi^2
    beta V(s))."""
    s, w = g.psi(x, y), -g.q * x + g.p * y
    return (g.p ** 2 + g.q ** 2) * np.cos(2 * np.pi * w) * (2 * np.pi * np.cos(2 * np.pi * s)
                                                           - 4 * np.pi ** 2 * beta * ex.V(s))


def rhs_1b(m, g, ex, f):
    """D #145 7454364963: uncut cells the point value x |cell|, the cut sub-cells stage 1's integral."""
    out = f.copy()
    for P, c in enumerate(m.cells):
        if not c["cut"]:
            out[P] = float(source(g, ex, c["xc"][0], c["xc"][1], c["beta"])) * c["area"]
    return out


def _solve(m, f, ex, form, perturbs=(), rtol=None):
    if form == "M":
        saved = TL.GMRES_RTOL
        try:
            if rtol is not None:
                TL.GMRES_RTOL = rtol
            r = TL.solve_T(m, f, ex, perturbs=perturbs, method="reduced")
        finally:
            TL.GMRES_RTOL = saved
        return r
    if perturbs:
        base, pert = Mo.solve(m, f, ex, perturbs=perturbs)
        return base, pert, {}
    return Mo.solve(m, f, ex), {}


def _errs(m, g, ex, F, phi, Fh, res):
    out = S1._errs(m, g, ex, F, phi, Fh, res)
    xc = m.centroids()
    u = ex.u(xc[:, 0], xc[:, 1])
    dist = g.dist(xc[:, 0], xc[:, 1])
    e = phi - u
    e = e - e[dist > S1.DELTA].mean()
    far = far_mask(dist)
    out[("Q1", "遠")] = (float(np.abs(e[far]).max() / np.abs(u).max()), S1.local_l2(e, u, m.volumes(), far)) \
        if far.any() else (None, None)
    out["argmax_dist"] = float(dist[int(np.argmax(np.abs(e)))])
    return out


def one_grid(n, cfg, a, r, form, draws=0, seed=0, rtol=None):
    g = S1.geo(cfg, a, r)
    t0 = time.time()
    m = Mo.Mesh(n, g)
    ex = Mo.Exact(g)
    F, f0 = Mo.exact_fluxes(m, ex)
    f = rhs_1b(m, g, ex, f0)
    rk = rk_ratio(f)
    t1 = time.time()
    rng = np.random.default_rng(seed)
    perts = [np.r_[np.zeros(m.nF), 1e-15 * np.abs(f).max() * rng.standard_normal(m.nP), 0.0] for _ in range(draws)]
    if form == "M":
        perts = [q[m.nF:m.nF + m.nP] for q in perts]
    if draws:
        base, pert, info = _solve(m, f, ex, form, perts, rtol)
    else:
        base, info = _solve(m, f, ex, form, (), rtol)
        pert = []
    t2 = time.time()
    e = _errs(m, g, ex, F, *base)
    e["rk"] = rk
    e["subtracted"] = subtracted(f, m.nP)
    e["gmres"] = info.get("gmres") if isinstance(info, dict) else None
    e["seconds"] = {"build": t1 - t0, "solve": t2 - t1}
    e["maxrss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return (e, [_errs(m, g, ex, F, *x) for x in pert]) if draws else e


def read_case(cfg, a, r, form, qs=SPEC_QS):
    ns = [16 * q for q in qs]
    per = [one_grid(n, cfg, a, r, form) for n in ns[:-1]]
    last, pert = one_grid(ns[-1], cfg, a, r, form, draws=3)
    per.append(last)
    fl = S1.floor_of({k: v for k, v in last.items() if isinstance(k, tuple)}, pert)
    rows = {}
    for k in per[0]:
        if not isinstance(k, tuple):
            continue
        for ni, nm in ((0, "Linf"), (1, "L2v13")):
            vals = [p[k][ni] for p in per]
            if any(v is None for v in vals):
                continue
            rows["%s|%s|%s" % (k[0], k[1], nm)] = {"err": vals, "order": S1.slopes(vals, ns),
                                                   "under_floor": S1.under_floor(vals[-1], fl.get(k, 0.0)) if ni == 0 else None}
    out = {"n": ns, "res_max": max(p["res"] for p in per), "rows": rows, "rk": [p["rk"] for p in per],
           "subtracted": [p["subtracted"] for p in per], "argmax_dist": [p["argmax_dist"] for p in per],
           "gmres": [p["gmres"] for p in per], "seconds": [p["seconds"] for p in per],
           "maxrss_mb": max(p["maxrss_mb"] for p in per)}
    rk = [x for x in out["rk"] if x > 0]
    out["rk_slope"] = (math.log(rk[-2] / rk[-1]) / math.log(ns[-1] / ns[-2])) if len(rk) == len(ns) else None
    capped = form == "M" and any(p["gmres"] and p["gmres"].get("flag", 0) != 0 for p in per)
    alt = [one_grid(n, cfg, a, r, form, rtol=ALT_RTOL) for n in ns[-2:]] if form == "M" else None
    for key, v in rows.items():
        k0, reg, nm = key.split("|")
        ni = 0 if nm == "Linf" else 1
        v["res_unread"] = bool(any(not (per[i]["res"] <= RES_FRAC * v["err"][i]) for i in range(len(ns) - 3, len(ns))))   # NaN: not read (C #145 7492583608)
        v["iter_unread"] = bool(capped)
        if alt is not None and k0 == "Q1" and reg in ("内部", "遠"):
            av = [v["err"][-3], alt[0][(k0, reg)][ni], alt[1][(k0, reg)][ni]]
            sa = [math.log(av[i] / av[i + 1]) / math.log(ns[len(ns) - 2 + i] / ns[len(ns) - 3 + i]) for i in (0, 1)]
            v["alt_slopes"] = sa
            v["solver_unread"] = bool(any(abs(x - y) > ALT_SLOPE_TOL for x, y in zip(sa, v["order"])))
    out["capped"] = bool(capped)
    return out


# ---------------------------------------------------------------- tool rows
def t1():
    """E T1: no interface (a single level outside the domain), ratio 1, periodic: every line a periodic CCD block."""
    g = Mo.Geo(1, 2, 0.25, 0.75, 1.0, levels=-10.0)
    ex = Mo.Exact(g)
    out = {}
    for form in FORMS:
        e, rks = [], []
        for n in (16, 24, 32, 48):
            m = Mo.Mesh(n, g)
            F, f0 = Mo.exact_fluxes(m, ex)
            f = rhs_1b(m, g, ex, f0)
            rks.append(float(abs(f.sum()) / np.abs(f).sum()))
            base = _solve(m, f, ex, form)[0]
            e.append(_errs(m, g, ex, F, *base)[("Q1", "全")][0])
        sl = [math.log(e[i] / e[i + 1]) / math.log([16, 24, 32, 48][i + 1] / [16, 24, 32, 48][i]) for i in (1, 2)]
        out[form] = {"errors": e, "slopes": sl, "rk": max(rks)}
    out["ok"] = bool(all(s >= T1_LINES[0] for s in out["M"]["slopes"])
                     and all(T1_LINES[1][0] <= s <= T1_LINES[1][1] for s in out["C1"]["slopes"])
                     and max(out["M"]["rk"], out["C1"]["rk"]) <= T1_LINES[2])
    return out


def t2():
    """E T2: the measure reads a uniform addition of 1e-3 max|rhs| as 1e-3 (the subtracted amount per sub-cell over
    max|rhs|, relative band T2_BAND); 0 added: the sum ratio <= 1e-12."""
    g = Mo.Geo(1, 2, 0.25, 0.75, 1.0, levels=-10.0)
    ex = Mo.Exact(g)
    m = Mo.Mesh(32, g)
    F, f0 = Mo.exact_fluxes(m, ex)
    f = rhs_1b(m, g, ex, f0)
    add = 1e-3 * np.abs(f).max()
    r0 = float(abs(f.sum()) / np.abs(f).sum())
    read = float((f + add).sum() / f.size / np.abs(f).max())
    return {"r0": r0, "read": read, "ok": bool(r0 <= T1_LINES[2] and T2_BAND[0] <= read <= T2_BAND[1])}


def structure(cfg, a, r, form, n=S1.N_STRUCT):
    """E T3 / (iv): K's symmetry, eigenvalues, null space, column sums, the one-step map in the V norm."""
    g = S1.geo(cfg, a, r)
    m = Mo.Mesh(n, g)
    if form == "M":
        K, D = TL.K_T_dense(m)
    else:
        K, D, _ = Mo.K_dense(m)
        D = D.toarray() if hasattr(D, "toarray") else np.asarray(D)
    nK = float(np.abs(np.linalg.eigvalsh(0.5 * (K + K.T))).max())
    w = np.linalg.eigvalsh(0.5 * (K + K.T))
    V = m.volumes()
    S = K / np.sqrt(np.outer(V, V))
    lam = np.clip(np.linalg.eigvalsh(0.5 * (S + S.T)), 0.0, None)
    step = float((1.0 / (1.0 + lam / n)).max())
    return {"sym": float(np.abs(K - K.T).max() / nK), "min_eig": float(w[0] / nK), "null": S1.null_dim(K),
            "colsum": S1.conservation(D), "step": step}


def structure_ok(s):
    return bool(s["sym"] <= T3_LINES[0] and s["min_eig"] >= T3_LINES[1] and s["null"] == 1
                and s["colsum"] <= T3_LINES[2] and s["step"] <= T3_LINES[3])


def t3():
    out = {f: structure((1, 2), 0.25, 10.0, f) for f in FORMS}
    out["ok"] = all(structure_ok(out[f]) for f in FORMS)
    return out


def t4():
    """E T4: the sparse solve = a dense build of the same K (small grid); S M_c^-1 R_c = the library's D2."""
    g = S1.geo((1, 2), 0.25, 10.0)
    m = Mo.Mesh(32, g)
    ex = Mo.Exact(g)
    F, f0 = Mo.exact_fluxes(m, ex)
    f = rhs_1b(m, g, ex, f0)
    (phi, Fh, res), _ = TL.solve_T(m, f, ex, method="reduced")
    K, _ = TL.K_T_dense(m)
    V = m.volumes()
    xc = m.centroids()
    A = np.block([[K, np.ones((m.nP, 1))], [V.reshape(1, -1), np.zeros((1, 1))]])
    x = np.linalg.solve(A, np.r_[-f, float(V @ ex.u(xc[:, 0], xc[:, 1]))])
    d = float(np.abs(x[:m.nP] - phi).max() / np.abs(phi).max())
    errs = [v[3] for v in TL._CHECKED.values()]
    return {"sparse_dense": d, "ccd_d2": max(errs) if errs else None,
            "ok": bool(d <= 1e-9 and errs and max(errs) <= T4_TOL)}


def t5():
    """E T5 (A's reading, said on #145): the blocks' material through the gate: the library's ccd_matrices calls
    read as CCD (closed: extrapolate / periodic); T = I - (h^2/24) D2 from it checked in T4."""
    from prototypes import opclass as OC
    TL._CHECKED.clear()
    g = S1.geo((1, 2), 0.25, 10.0)
    m = Mo.Mesh(48, g)
    ex = Mo.Exact(g)
    F, f0 = Mo.exact_fluxes(m, ex)
    with OC.trace() as tr:
        TL.solve_T(m, rhs_1b(m, g, ex, f0), ex, method="reduced")
    rec = OC.space_record(tr)
    st = OC.gate_space(rec, "CCD")
    return {"status": st[0], "class": rec["space_operator_class"], "record": rec, "ok": st[0] == "OK"}


def t6_rows(m, g, ex, phi1, phi2):
    """Per read row: the iterative - direct difference (as the error is normalised) and the row's error."""
    xc = m.centroids()
    u = ex.u(xc[:, 0], xc[:, 1])
    dist = g.dist(xc[:, 0], xc[:, 1])
    regs = S1.regions(m, dist)
    regs["遠"] = far_mask(dist)
    V = m.volumes()
    e = phi2 - u
    e = e - e[dist > S1.DELTA].mean()
    d = phi1 - phi2
    out = {}
    for k, msk in regs.items():
        if not msk.any():
            continue
        out["Q1|%s|Linf" % k] = (float(np.abs(d[msk]).max() / np.abs(u).max()), float(np.abs(e[msk]).max() / np.abs(u).max()))
        out["Q1|%s|L2v13" % k] = (S1.local_l2(d, u, V, msk), S1.local_l2(e, u, V, msk))
    return out


def t6_ok(rows):
    return bool(all(dd <= T6_FRAC * ee for dd, ee in rows.values()))


def t6():
    """E v2D-1b-1.2 (F's condition 1): at N = 48, 64, 96, 144 the iterative (M) solve and the direct one differ by at
    most 1/10 of every read row's error."""
    out = {}
    for n in (48, 64, 96, 144):
        g = S1.geo((1, 2), 0.25, 1e3)
        m = Mo.Mesh(n, g)
        ex = Mo.Exact(g)
        F, f0 = Mo.exact_fluxes(m, ex)
        f = rhs_1b(m, g, ex, f0)
        (p1, F1, r1), info = TL.solve_T(m, f, ex, method="reduced")
        (p2, F2, r2), _ = TL.solve_T(m, f, ex, border="pin")
        rows = t6_rows(m, g, ex, p1, p2)
        out[str(n)] = {"rows": rows, "ok": t6_ok(rows), "iterations": info["gmres"]["iterations"], "residual": r1}
    out["ok"] = bool(all(v["ok"] for v in out.values() if isinstance(v, dict)))
    return out


T7_TOL = 1e-8                                 # A: stage 1's record reproduced by this branch's model (C0 read from it)


def t7():
    """(C0) is read from stage 1's record (commit 3550a5d); this branch's model.py stores uncut squares' M_P as the
    exact diagonal (the general formula gave it to ~1e-13). Known answer: one case's q = 9 errors re-computed here
    against the record (relative T7_TOL)."""
    p0 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs", "figures", "cutcell2d_stage1.json")
    rec = json.load(open(p0, encoding="utf-8"))["cases"]["12_0.25_10"]["rows"]
    e = S1.errors_one_grid(144, (1, 2), 0.25, 10.0)
    d = {k: abs(e[("Q1", k.split("|")[1])][0] / rec[k]["err"][0] - 1) for k in ("Q1|内部|Linf", "Q1|際セル|Linf", "Q1|全|Linf")}
    return {"rel": d, "ok": bool(max(d.values()) <= T7_TOL)}


TOOL_ROWS = ("T1", "T2", "T3", "T4", "T5", "T6", "T7")


def tools():
    out = {"T1": t1(), "T2": t2(), "T3": t3(), "T4": t4(), "T5": t5(), "T6": t6(), "T7": t7()}
    out["ok"] = all(out[k]["ok"] for k in TOOL_ROWS)
    return out


# ---------------------------------------------------------------- words
def unread(x):
    """A row not read: missing, the floor, the solver's tolerance (1e-10 vs 1e-12), the residual over 1/10 of the
    error, the iteration cap (E v2D-1b-1.0 / 1.1 / 1.2)."""
    if x is None:
        return "欠け"
    for k, why in (("under_floor", "床"), ("solver_unread", "解き手"), ("res_unread", "残差"), ("iter_unread", "反復")):
        if x.get(k):
            return why
    return None


def word_i(cases, c1, c0):
    rows = [c["rows"].get("Q1|内部|%s" % nm) for c in cases.values() for nm in ("Linf", "L2v13")]
    why = sorted({unread(x) for x in rows} - {None})
    if why:
        return {"word": "確かめられない（%s）" % "・".join(why)}
    w = "戻る" if all(v >= LINE_INT for x in rows for v in x["order"]) else "戻らない"
    return {"word": w, "slopes": {k: [c["rows"]["Q1|内部|%s" % nm]["order"] for nm in ("Linf", "L2v13")]
                                  for k, c in cases.items()},
            "C1": {k: [c["rows"]["Q1|内部|Linf"]["order"]] for k, c in c1.items() if "Q1|内部|Linf" in c["rows"]},
            "C0": c0}


def word_ii(cases):
    bad = {k: {"rk": c["rk"], "subtracted": c["subtracted"]} for k, c in cases.items() if max(c["rk"]) > RK_LINE}
    return {"word": "当たり" if not bad else "外れ", "bad": bad,
            "rk_slopes": {k: c["rk_slope"] for k, c in cases.items()}}


def word_iii(cases):
    rows = [c["rows"].get("Q1|遠|Linf") for c in cases.values()]
    why = sorted({unread(x) for x in rows} - {None})
    if why:
        return {"word": "確かめられない（%s）" % "・".join(why)}
    ok = all(v >= LINE_INT for x in rows for v in x["order"])
    return {"word": "低次は [遠] に伝わらない" if ok else "低次は全体に伝わる",
            "argmax_dist": {k: c["argmax_dist"] for k, c in cases.items()}}


def keys():
    return [(cfg, a, r) for cfg in S1.CONFIGS for a in S1.SPEC_PHASES for r in S1.SPEC_RATIOS]


def _job(args):
    (cfg, a, r), form, qs = args
    return ((cfg, a, r), form), read_case(cfg, a, r, form, qs)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    out = argv[0]
    smoke = argv[1:2] == ["--smoke"]
    t0 = time.time()
    tl = tools()
    print("TOOLS " + " ".join("%s=%s" % (k, v["ok"]) for k, v in tl.items() if isinstance(v, dict)), flush=True)
    rec = {"pred": PRED, "pred_source": PRED_SOURCE, "tools": tl, "tool_seconds": time.time() - t0,
           "versions": {"numpy": np.__version__}, "read_back": 0}
    if argv[1:2] == ["--tools"] or not tl["ok"]:
        if not tl["ok"]:
            rec["words"] = {"all": "読まない（道具の行）"}
        json.dump(rec, open(out, "w"), ensure_ascii=False, default=float, indent=1, sort_keys=True)
        print("stage=tools" if tl["ok"] else "stage=stopped (tools)", flush=True)
        return 0 if tl["ok"] else 1
    ks = keys()[:2] if smoke else keys()
    qs = (3, 5, 7) if smoke else SPEC_QS
    cases = {f: {} for f in FORMS}
    for k in ks:
        for f in FORMS:
            _, c = _job((k, f, qs))
            cases[f]["%d%d_%g_%g" % (k[0] + (k[1], k[2]))] = c
            print("case=%s %s done" % (k, f), flush=True)
    c0 = None
    p0 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs", "figures", "cutcell2d_stage1.json")
    if os.path.exists(p0):
        st1 = json.load(open(p0, encoding="utf-8"))
        c0 = {k: v["rows"].get("Q1|内部|Linf", {}).get("order") for k, v in st1["cases"].items()}
    struct = {"%d%d_%g_%g" % (k[0] + (k[1], k[2])): {f: structure(*k, f) for f in FORMS} for k in ks}
    words = {"i": word_i(cases["M"], cases["C1"], c0), "ii": word_ii(cases["M"]), "iii": word_iii(cases["M"]),
             "iv": {"word": "保たれる" if all(structure_ok(v[f]) for v in struct.values() for f in FORMS) else "保たれない"}}
    if words["ii"]["word"] == "外れ" and "word" in words["i"]:
        words["i"]["note"] = "右辺が整合しない状態の次数"
    caps = [g for c in cases["M"].values() for g in c["gmres"] if g and g.get("flag", 0) != 0]
    capped = sum(1 for c in cases["M"].values() if any(g and g.get("flag", 0) != 0 for g in c["gmres"]))
    words["solve"] = {"capped_cases": capped, "word": "作れなかった（反復の上限）" if capped > MAX_FAIL_FRACTION * len(ks)
                      else "作れた"}
    rec.update({"cases": cases, "structure": struct, "words": words, "smoke": smoke})
    json.dump(rec, open(out, "w"), ensure_ascii=False, default=float, indent=1, sort_keys=True)
    print("WORDS " + " ".join("%s=%s" % (k, v.get("word")) for k, v in words.items()), flush=True)
    print("stage=done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
