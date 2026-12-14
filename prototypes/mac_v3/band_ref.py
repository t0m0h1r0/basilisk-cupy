"""G2 (#482 B 7692721039 3): the common reference of another family (R1; D #482 7687980414) for the 12 cells, compared
with the end states of #633's record (docs/figures/g2_cost_states.json: A1, Q8, P x C = 1/4 .. 1/32). No new run of
the three forms. The prototype's flat band (fixed MAC, VOF, donor transport); NOT CCD, not an operator derived from CCD.

Reference x* = the constrained midpoint rule (A1m: band_c1.march(..., "A1m"), the donor value with D's theta = 1, no
sub-intervals, the projection at the end) at C = 1/8192 -- D's `ref_sol` (482_177) in the prototype, the same
normalisation g = sqrt(m) u' / |g_0| as the record. d_ref = |x*(1/8192) - x*(1/4096)| (D's condition 1: errors below
3 d_ref are not read). Density ratio <= 1e3 (D's condition 2: C x ratio = 0.12 at C = 1/8192).
Reading: band_cost_read.read with the common reference in place of each form's own limit (E's R1 line, #482
7687969699 (1)): u = d_ref for every form; an error is used only if d_ref <= 0.1 e (the reference's sufficiency) and
e >= 3 d_ref (D's rule); R-a is 0 by construction (one reference). The words' name: 共通の参照（R1）への誤差での費用.
Not an adoption of case A1, not G2."""

from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np

from prototypes.mac_v3 import band_c1 as BC
from prototypes.mac_v3 import band_cost_read as R

REF_C, REF_C2 = 1.0 / 8192, 1.0 / 4096
STATES = "docs/figures/g2_cost_states.json"
COST = "docs/figures/g2_cost.json"
REC_589 = "docs/figures/c1_band_forms.json"
NAME = "共通の参照（R1）への誤差での費用"


def key(ratio, ic, a):
    return "%g_%s_%s" % (ratio, ic, "0" if a == 0 else "2/3")


def ref_cell(args):
    """(cell, x*, d_ref, seconds) for one cell."""
    ratio, ic, a = args
    t0 = time.perf_counter()
    x = BC.march(ratio, REF_C, a, ic, "A1m")
    x2 = BC.march(ratio, REF_C2, a, ic, "A1m")
    return key(ratio, ic, a), x, float(np.linalg.norm(x - x2)), time.perf_counter() - t0


def refs(workers=None):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    jobs = [(ratio, ic, a) for ratio in BC.RATIOS for ic, a in BC.CELLS]
    workers = int(os.environ.get("A1_WORKERS", "1")) if workers is None else workers
    if workers <= 1:
        return list(map(ref_cell, jobs))
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1) as ex:
        return list(ex.map(ref_cell, jobs))


def load_record():
    """(rec, states, rows) of #633's record, the states from the JSON copy (bit for bit the run's .npz)."""
    rec = json.load(open(COST))
    st = json.load(open(STATES))["states"]
    states = {(f, c, C): np.array(st["%s|%s|%g" % (f, c, C)]) for f in R.FORMS for c in R.cells_of(rec) for C in R.CS}
    rows = {(r["form"], r["cell"], r["C"]): r for r in rec["rows"]}
    return rec, states, rows


def limits_r1(ref):
    """The limits with the common reference: ref = {cell: (x*, d_ref)}."""
    def fn(states, cell):
        xs, dref = ref[cell]
        out = {}
        for f in R.FORMS:
            e = {C: float(np.linalg.norm(states[(f, cell, C)] - xs)) for C in R.CS}
            out[f] = {"xhat": xs, "u": dref, "e": e,
                      "used": {C: dref <= R.SUFF * e[C] and e[C] >= 3.0 * dref for C in R.CS}}
        return out
    return fn


def error_table(states, ref):
    """cell x form x C: the error against x*, the ratio of successive errors, and 読まない below 3 d_ref."""
    out = {}
    for cell, (xs, dref) in ref.items():
        for f in R.FORMS:
            e = [float(np.linalg.norm(states[(f, cell, C)] - xs)) for C in R.CS]
            out["%s|%s" % (f, cell)] = {"e": e, "ratio": [e[j] / e[j + 1] for j in range(len(e) - 1)],
                                        "read": [x >= 3.0 * dref for x in e], "d_ref": dref}
    return out


# ---------------------------------------------------------------- tool rows
def tools():
    ok, info = {}, {}
    # T-r1: the prototype's A1m (the reference's step) reproduces #589's record of the A1m cells (successive d)
    rec = json.load(open(REC_589))["cells"]
    worst = 0.0
    for ratio, ic, a in ((1e3, "L", BC.A23), (10.0, "S", 0.0)):
        xs = [BC.march(ratio, C, a, ic, "A1m") for C in BC.CS]
        d = [float(np.linalg.norm(xs[j] - xs[j + 1])) for j in range(3)]
        want = rec[key(ratio, ic, a) + "_A1m"]["d"]
        worst = max(worst, max(abs(x - y) / abs(y) for x, y in zip(d, want)))
    ok["T-r1"], info["T-r1"] = worst <= 1e-12, {"max_rel_diff": worst}
    # T-r3 (D's condition: the same semi-discrete system): one step of A1m and of form P differ by o(the step's change):
    # r(C) = |A1m(u) - P(u)| / |P(u) - u| falls with C (r(1/1024) / r(1/512) <= 0.625, i.e. order >= ~0.7)
    r = {}
    for C in (1.0 / 512, 1.0 / 1024):
        B = BC.Band(BC.N, 1e3, BC.A23, C)
        u = BC.init_pert(B, "L")
        for k in range(B.nc):
            if np.abs(B.m[k + 1] - B.m[k]).max() > 0:
                break
        up, ua = BC.step_P(B, k, u), BC.step_A1m(B, k, u)
        r[C] = float(np.linalg.norm(ua - up) / np.linalg.norm(up - u))
    q = r[1.0 / 1024] / r[1.0 / 512]
    ok["T-r3"], info["T-r3"] = q <= 0.625, {"r": {"%g" % k: v for k, v in r.items()}, "r_1024_over_r_512": q}
    return ok, info


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--tools"]:
        ok, info = tools()
        print("TOOLS " + " ".join("%s=%s" % kv for kv in ok.items()), flush=True)
        print("TOOLS-INFO " + json.dumps(info), flush=True)
        return 0 if all(ok.values()) else 1
    out = argv[0]
    if os.path.exists(out):
        print("stage=stopped (output exists)", flush=True)
        return 2
    t0 = time.time()
    ok, info = tools()
    print("TOOLS " + " ".join("%s=%s" % kv for kv in ok.items()), flush=True)
    if not all(ok.values()):
        print("stage=stopped (tool rows)", flush=True)
        return 1
    rs = refs()
    ref = {c: (x, d) for c, x, d, _s in rs}
    print("stage=refs %.0fs" % (time.time() - t0), flush=True)
    rec, states, rows = load_record()
    table, summ = R.read(rec, states, rows, limits_fn=limits_r1(ref), name=NAME)
    res = {"spec": "#482 B 7692721039 3; D 7687980414 (ref_sol, d_ref, ratio <= 1e3); E 7687969699 (R1)",
           "note": "試作の MAC・VOF・提供側の輸送の平らな帯。CCD ではなく、CCD から導いた作用素でもない。案 A1 の採用・G2 の成立ではない",
           "tools": ok, "tools_info": info, "ref_C": [REF_C, REF_C2],
           "refs": {c: {"d_ref": d, "seconds": s, "x": [float(v) for v in x]} for c, x, d, s in rs},
           "errors": error_table(states, ref), "summary": summ, "table": table, "seconds": time.time() - t0}
    with open(out, "w") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1, default=float)
    print("SUMMARY " + json.dumps(summ, ensure_ascii=False), flush=True)
    print("stage=done %.0fs" % (time.time() - t0), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
