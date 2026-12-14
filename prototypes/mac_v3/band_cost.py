"""G2: the same-error cost comparison's run (T-a; B #482 7688041676, E's lines #482 7687969699, A's plan 7687946256).

Three time forms of the prototype's flat band (fixed MAC, VOF, donor transport; NOT CCD, not an operator derived from
CCD) on the 12 cells (density ratio 10, 100, 1e3 x perturbation L, S x a = 0, 2/3) and C = 1/4 .. 1/32:
  A1  case A1's Ploc (band_a1.march_a1, #617 / #626),
  Q8  the equal 8 sub-interval Ploc (band_c2.march_ploc, #591),
  P   form P (band_c1.march(..., "P"), #589).
For every (form, cell, C) the run writes the END STATE x_C (g = sqrt(m) u' over the initial norm; E's T-a: the errors
against any later reference need no rerun) and what the prototype actually paid: the wall clock of the march (one
thread), the number of sparse LU factorisations and the sum of their unknowns (the main cost, E #482 7688071090 (ア))
and of their L + U non-zeros, the job's peak RSS,
next to D's counting model (G = whole-grid solves 2 / C, L = band systems: A1 2 x mean sub-intervals / C, Q8 2 x 8 / C,
P 0). No reading here: the words come from E's fixed lines in a separate reading step. Not an adoption of case A1."""

from __future__ import annotations

import json
import math
import os
import resource
import sys
import time

import numpy as np
import scipy.sparse.linalg as spla

from prototypes.mac_v3 import band_a1 as A
from prototypes.mac_v3 import band_c1 as BC
from prototypes.mac_v3 import band_c2 as B2

FORMS = ("A1", "Q8", "P")
REC_A1, REC_Q8, REC_P = "docs/figures/mac_v3_band_a1.json", "docs/figures/c2_band_ploc.json", "docs/figures/c1_band_forms.json"
TOOL_LINES = {"Ta": 1e-12, "Tb": 1e-3, "Tc": 0.0, "G8": 0.1}


# ---------------------------------------------------------------- the prototype's LU, counted
class _LU:
    """The SuperLU object with its solves timed (the factorisation is timed by _Count)."""

    def __init__(self, lu, cnt):
        self._lu, self._cnt = lu, cnt             # no lu.L / lu.U: those build copies (memory)

    def solve(self, *a, **kw):
        t0 = time.perf_counter()
        x = self._lu.solve(*a, **kw)
        self._cnt.solve_s += time.perf_counter() - t0
        return x


class _Count:
    """Wraps scipy.sparse.linalg.splu while a march runs: the factorisations, the assembled systems' rows (unknowns)
    and non-zeros, the L + U non-zeros, and the time in factorisations and solves (E #482 7688071090 2 (i)-(iii))."""

    def __init__(self):
        self.n, self.unknowns, self.k_nnz, self.nnz, self.sizes, self.k_nnzs = 0, 0, 0, 0, [], []
        self.factor_s, self.solve_s = 0.0, 0.0
        self._real = None

    def __enter__(self):
        self._real = spla.splu

        def splu(K, *a, **kw):
            t0 = time.perf_counter()
            lu = self._real(K, *a, **kw)
            self.factor_s += time.perf_counter() - t0
            self.n += 1
            self.unknowns += int(K.shape[0])
            self.k_nnz += int(K.nnz)
            self.nnz += int(lu.nnz)                       # SuperLU.nnz = L + U non-zeros, no copies
            self.sizes.append(int(K.shape[0]))
            self.k_nnzs.append(int(K.nnz))
            return _LU(lu, self)
        spla.splu = splu
        return self

    def __exit__(self, *exc):
        spla.splu = self._real
        return False


def march(form, ratio, C, a, ic):
    """(x_C, extra) for one form: the end state and the form's own numbers (sub-intervals, the worst solve residual)."""
    if form == "A1":
        x, res, cnt = A.march_a1(ratio, C, a, ic, "A1")
        return x, {"solve_res": res, "subintervals": cnt}
    if form == "Q8":
        x, res = B2.march_ploc(ratio, C, a, ic)
        return x, {"solve_res": res, "subintervals": float(B2.QL)}
    return BC.march(ratio, C, a, ic, "P"), {"solve_res": None, "subintervals": 0.0}


def model_cost(form, C, sub):
    """D's counting model per period (one cell of travel = 1 / C steps)."""
    return {"G": 2.0 / C, "L": (2.0 * sub / C) if form in ("A1", "Q8") else 0.0}


def one(args):
    """One (form, cell, C): x_C and the costs."""
    form, ratio, ic, a, C = args
    with _Count() as cnt:
        t0 = time.perf_counter()
        x, extra = march(form, ratio, C, a, ic)
        wall = time.perf_counter() - t0
    return {"form": form, "cell": key(ratio, ic, a), "C": C, "x": np.asarray(x, float),
            "wall_s": wall, "lu_count": cnt.n, "lu_unknowns": cnt.unknowns, "k_nnz": cnt.k_nnz, "lu_nnz": cnt.nnz,
            "factor_s": cnt.factor_s, "solve_s": cnt.solve_s,
            "lu_size_max": max(cnt.sizes) if cnt.sizes else 0,
            "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
            **extra, **model_cost(form, C, extra["subintervals"])}


def key(ratio, ic, a):
    return "%g_%s_%s" % (ratio, ic, "0" if a == 0 else "2/3")


def jobs(forms=FORMS):
    return [(f, ratio, ic, a, C) for f in forms for ratio in BC.RATIOS for ic, a in BC.CELLS for C in BC.CS]


def run(forms=FORMS, workers=None):
    """All (form, cell, C), in a pool of spawned workers (env A1_WORKERS; threads stay as the caller set them)."""
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    js = jobs(forms)
    workers = int(os.environ.get("A1_WORKERS", "2")) if workers is None else workers
    if workers <= 1:
        return list(map(one, js))
    # one process per job: max_rss_mb is that job's own peak (E #482 7688071090: RSS next to the costs)
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1) as ex:
        return list(ex.map(one, js))


def dseq(rows, form, cell):
    """The successive differences d_j = |x_{C_j} - x_{C_{j+1}}| from the end states (as the records' d)."""
    xs = [r["x"] for C in BC.CS for r in rows if r["form"] == form and r["cell"] == cell and r["C"] == C]
    return [float(np.linalg.norm(xs[j] - xs[j + 1])) for j in range(len(xs) - 1)]


# ---------------------------------------------------------------- the tool rows (known answers; E's T-a .. T-c, G8)
def rec_d(form):
    """The records' d per cell: #626 (A1), #591 (Q8), #589 (P)."""
    if form == "A1":
        return {k: v["d"] for k, v in json.load(open(REC_A1))["cells"].items()}
    if form == "Q8":
        return {k: v["d"] for k, v in json.load(open(REC_Q8))["cells"].items()}
    return {k[:-2]: v["d"] for k, v in json.load(open(REC_P))["cells"].items() if k.endswith("_P")}


def tool_ta(rows):
    """T-a: d from the written end states = the records' d (relative difference)."""
    worst, n = 0.0, 0
    for form in FORMS:
        want = rec_d(form)
        for cell in want:
            got = dseq(rows, form, cell)
            if not got:
                continue
            n += 1
            worst = max(worst, max(abs(g - w) / abs(w) for g, w in zip(got, want[cell])))
    return worst, n


def richardson(xa, xb, p, ratio=2.0):
    """The extrapolated limit from x(C) and x(C / ratio) with order p."""
    return xb + (xb - xa) / (ratio ** p - 1.0)


def slope(e1, e2, ratio=2.0):
    return math.log(e1 / e2) / math.log(ratio)


def tool_tb():
    """T-b: an artificial sequence x(C) = x* + a C^2 + b C^3: the extrapolation from (1/16, 1/32) with p = 2 gives x*
    to 3 digits or better (relative to |x*|, E #482 7687969699 T-b), and the slope of |x(C) - x*| between 1/16 and
    1/32 reads ~2. Also reported: the extrapolation's error over the error at 1/32 (the C^3 term left, ~ C b / a)."""
    rng = np.random.default_rng(0)
    xs_, a_, b_ = rng.standard_normal(64), rng.standard_normal(64), rng.standard_normal(64)
    x = lambda C: xs_ + a_ * C ** 2 + b_ * C ** 3                      # noqa: E731
    ext = richardson(x(1 / 16), x(1 / 32), 2.0)
    e32 = np.linalg.norm(x(1 / 32) - xs_)
    rel = float(np.linalg.norm(ext - xs_) / np.linalg.norm(xs_))
    s = slope(np.linalg.norm(x(1 / 16) - xs_), e32)
    return rel, s, float(np.linalg.norm(ext - xs_) / e32)


def tool_tc(rows):
    """T-c: the counting model against the records (#626 A1's L at C = 1/32: 76 .. 232; Q8 512) and the prototype's
    factorisation count = 2 / C per period for every form (one step system + one projection; form P: saddle + project)."""
    a1 = {r["cell"]: r["L"] for r in rows if r["form"] == "A1" and r["C"] == 0.03125}
    rec = json.load(open(REC_A1))["cost"]
    d_a1 = max(abs(a1[c] - rec[c]["0.03125"]["local_band_systems"]) for c in a1) if a1 else None
    q8 = {r["L"] for r in rows if r["form"] == "Q8" and r["C"] == 0.03125}
    lu = max(abs(r["lu_count"] - 2.0 / r["C"]) for r in rows) if rows else None
    return {"A1_L_diff": d_a1, "Q8_L": sorted(q8), "lu_count_minus_2_over_C": lu}


def tool_g8():
    """G8 (E #617 7685400993 1): the unequal weights. One step (ratio 10, a = 2/3, k = 1) with the cut [0, .1, .35, 1]
    against 32 equal sub-intervals; the same with the weights forced to 1 / q (the mutant E ran: 3.9e-2 vs 1.5e-3).
    Passes when the right weights are closer than 1 / 10 of the mutant's distance."""
    B = BC.Band(BC.N, 10.0, BC.A23, 0.25)
    u = BC.init_pert(B, "L")
    ref = A.step_ploc_w(B, 1, u, np.linspace(0.0, 1.0, 33))[0]
    cut = np.array([0.0, 0.1, 0.35, 1.0])
    good = A.step_ploc_w(B, 1, u, cut)[0]
    real = A.flux_w
    try:
        A.flux_w = lambda B_, ma, mb, w: real(B_, ma, mb, 1.0 / 3.0)    # the mutant: w_j -> 1 / q
        bad = A.step_ploc_w(B, 1, u, cut)[0]
    finally:
        A.flux_w = real
    n = np.linalg.norm(ref)
    return float(np.linalg.norm(good - ref) / n), float(np.linalg.norm(bad - ref) / n)


def tool_te():
    """T-e (E #482 7688071090 2): the counted rows / non-zeros of one step against hand counts (N = 32, n2 = N^2).
    Form P, one step: the saddle and the projection, each 3 n2 + 1 rows; the projection's assembled matrix
    [[diag m1, G, 0], [D, 0, 1^T], [0, 1, 0]] has 2 n2 + 4 n2 + 4 n2 + n2 + n2 = 12 n2 non-zeros (D: 4 per cell, G its
    transpose). Ploc, one step with q sub-intervals: n_z + n_o + q (2 n_z + 2 n_b) rows (n_z = 2 n2 velocities, n_b the
    band rows of D, n_o = n2 - n_b - 1 the other rows less one), then the projection (3 n2 + 1)."""
    n2 = BC.N * BC.N
    B = BC.Band(BC.N, 1e3, BC.A23, 0.25)
    u = BC.init_pert(B, "L")
    with _Count() as cp:
        BC.step_P(B, 1, u)
    p_ok = cp.sizes == [3 * n2 + 1, 3 * n2 + 1] and cp.k_nnzs[1] == 12 * n2
    ths = A.step_points_a1(B, 1)
    q = len(ths) - 1
    nb = int(B2.Sub(B, 1, A.W_BAND).band_cells(1).sum())
    with _Count() as ca:
        A.step_ploc_w(B, 1, u, ths)
    want = 2 * n2 + (n2 - nb - 1) + q * (2 * 2 * n2 + 2 * nb)
    a_ok = ca.sizes[0] == want
    return p_ok and a_ok, {"P_sizes": cp.sizes, "P_project_nnz": cp.k_nnzs[1], "P_project_nnz_hand": 12 * n2,
                           "A1_size": ca.sizes[0], "A1_size_hand": want, "q": q, "nb": nb}


def tools(rows=None):
    ok, info = {}, {}
    rel, s, over_e = tool_tb()
    ok["Tb"], info["Tb"] = rel <= TOOL_LINES["Tb"] and abs(s - 2.0) < 0.05, {"rel": rel, "slope": s, "over_e32": over_e}
    te_ok, te = tool_te()
    ok["Te"], info["Te"] = te_ok, te
    g, b = tool_g8()
    ok["G8"], info["G8"] = g <= TOOL_LINES["G8"] * b, {"right": g, "mutant": b}
    if rows is not None:
        w, n = tool_ta(rows)
        ok["Ta"], info["Ta"] = n == 36 and w <= TOOL_LINES["Ta"], {"max_rel_diff": w, "cells": n}
        tc = tool_tc(rows)
        ok["Tc"] = tc["A1_L_diff"] == 0.0 and tc["Q8_L"] == [512.0] and tc["lu_count_minus_2_over_C"] == 0.0
        info["Tc"] = tc
    return ok, info


# ---------------------------------------------------------------- main
def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--tools"]:
        ok, info = tools()
        print("TOOLS " + " ".join("%s=%s" % kv for kv in ok.items()), flush=True)
        print("TOOLS-INFO " + json.dumps(info), flush=True)
        return 0 if all(ok.values()) else 1
    out = argv[0]
    if os.path.exists(out) or os.path.exists(out + ".npz"):
        print("stage=stopped (output exists)", flush=True)
        return 2
    t0 = time.time()
    ok, info = tools()
    print("TOOLS " + " ".join("%s=%s" % kv for kv in ok.items()), flush=True)
    if not all(ok.values()):
        print("stage=stopped (tool rows)", flush=True)
        return 1
    rows = run()
    print("stage=cells %.0fs" % (time.time() - t0), flush=True)
    ok2, info2 = tools(rows)
    ok.update(ok2)
    info.update(info2)
    print("TOOLS-AFTER Ta=%s Tc=%s" % (ok["Ta"], ok["Tc"]), flush=True)
    np.savez_compressed(out + ".npz", **{"%s|%s|%g" % (r["form"], r["cell"], r["C"]): r["x"] for r in rows})
    rec = {"spec": "B #482 7688041676 (T-a), E #482 7687969699; A 7687946256",
           "note": "試作の MAC・VOF・提供側の輸送の平らな帯の、時間の形 3 つ。CCD ではなく、CCD から導いた作用素でもない。"
                   "読み（語）は別の段。案 A1 の採用・G2 の成立ではない",
           "forms": list(FORMS), "Cs": list(BC.CS), "tools": ok, "tools_info": info,
           "rows": [{k: v for k, v in r.items() if k != "x"} for r in rows],
           "states": os.path.basename(out) + ".npz", "seconds": time.time() - t0}
    with open(out, "w") as fh:
        json.dump(rec, fh, ensure_ascii=False, indent=1, default=float)
    print("stage=done %.0fs" % (time.time() - t0), flush=True)
    return 0 if all(ok.values()) else 3


if __name__ == "__main__":
    sys.exit(main())
