"""#557 / #145 G6 (F #557 7456503742, その 69): a diagnostic, no pass line -- one diagonal balancing of the bordered
system (S = diag(1/sqrt|a_ii|), a zero diagonal by its row's largest |element|; solve S A S y = S b, x = S y), on the
ratio 1e3, phases 1/2 and 1/4, n = 528, 656, 784 (no scan). Per case, before and after the balancing:
  - E's floor (#557 7455772253): L + mat_add_row (1e-16 x each row's largest |element|), 3 draws (seed ROUND_SEED,
    each grid its own draw): the floor / the error at n = 784 (the largest |draw - plain|), and the last two slopes'
    spread over the plain solve and the 3 draws;
  - the difference to the flux-form refined solution (refine_flux, the discretisation's order diagnostic) at n = 784.
The reading: how many digits the floor moved (log10 of before / after). The scheme (form (d): T = I - (h^2/24) D2 from
the CCD coupled system's 2nd-derivative operator, NOT CCD itself; + the right-side correction) is unchanged: the
balancing changes only the solve's scaling, not the operator or its solution.
Usage: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m prototypes.iface1d.balance <out.json>
"""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

from prototypes.iface1d import adjoint as A
from prototypes.iface1d import adjoint_rhs as R

CASES = ((0.5, 1e3), (0.25, 1e3))
NS = (528, 656, 784)
K = ("Q1c", "内部")


def _slopes(v):
    return [math.log(v[i] / v[i + 1]) / math.log(NS[i + 1] / NS[i]) for i in range(len(NS) - 1)]


def measure(a, r, balance):
    """Plain (balanced or not) errors, the 3 perturbed solves (same seed sequence as round_rep), floor and spread."""
    plain = [A.errors_one_grid(n, a, r, corr=R.CORR, balance=balance)[K][0] for n in NS]
    rng = np.random.default_rng(A.ROUND_SEED)
    draws = [[A.errors_one_grid(n, a, r, corr=R.CORR, mat_rng=rng, balance=balance)[K][0] for n in NS]
             for _ in range(A.ROUND_DRAWS)]
    sl = [_slopes(plain)] + [_slopes(d) for d in draws]
    spread = [max(s[i] for s in sl) - min(s[i] for s in sl) for i in range(len(NS) - 1)]
    floor = max(abs(d[-1] - plain[-1]) for d in draws)
    return {"err": plain, "slopes": sl[0], "draw_slopes": sl[1:], "spread": spread, "floor784": floor,
            "floor_over_err": floor / plain[-1]}


def diagnose(a, r):
    ref = A.errors_one_grid(NS[-1], a, r, corr=R.CORR, refine=1)
    eref = None if ref.get("refine_failed") else ref[K][0]
    out = {"refined784": eref, "refine": ref.get("refine")}
    for tag, bal in (("before", False), ("after", True)):
        m = measure(a, r, bal)
        m["minus_refined784"] = None if eref is None else abs(m["err"][-1] - eref) / eref
        out[tag] = m
    b, f = out["before"]["floor_over_err"], out["after"]["floor_over_err"]
    out["digits"] = math.log10(b / f) if b > 0 and f > 0 else None
    return out


def known_answer():
    """Tool rows: the balanced solve is the same solution (a small grid, ratio 10: the error within relative 1e-6) and S is the
    diagonal rule (a zero diagonal -> the row maximum)."""
    M = np.array([[4.0, 1.0, 0.0], [1.0, 9.0, 2.0], [0.0, 3.0, 0.0]])
    s = A.balance_scale(M)
    ok_s = bool(np.allclose(s, [0.5, 1 / 3, 1 / math.sqrt(3.0)]))
    e0 = A.errors_one_grid(144, 0.5, 10.0, corr=R.CORR)[K][0]
    e1 = A.errors_one_grid(144, 0.5, 10.0, corr=R.CORR, balance=True)[K][0]
    return {"scale_rule": ok_s, "same_solution": abs(e1 - e0) / e0, "ok": ok_s and abs(e1 - e0) <= 1e-6 * e0}


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    rec = {"decision": "F #557 7456503742", "env": {"numpy": np.__version__, "threads": {
        k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")}}, "tools": known_answer()}
    print("TOOLS scale_rule=%s same_solution=%.2e ok=%s" % (rec["tools"]["scale_rule"], rec["tools"]["same_solution"],
                                                          rec["tools"]["ok"]), flush=True)
    if not rec["tools"]["ok"]:
        json.dump(rec, open(argv[0], "w"), ensure_ascii=False, indent=1, sort_keys=True)
        print("stage=stopped (tools)", flush=True)
        return 1
    rec["cases"] = {"%g_%g" % (a, r): diagnose(a, r) for a, r in CASES}
    json.dump(rec, open(argv[0], "w"), ensure_ascii=False, indent=1, sort_keys=True, default=float)
    for k, v in rec["cases"].items():
        print("CASE %s floor/err %.3g -> %.3g (digits %.2f) spread %s -> %s" % (
            k, v["before"]["floor_over_err"], v["after"]["floor_over_err"], v["digits"] or float("nan"),
            [round(x, 3) for x in v["before"]["spread"]], [round(x, 3) for x in v["after"]["spread"]]), flush=True)
    print("stage=done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
