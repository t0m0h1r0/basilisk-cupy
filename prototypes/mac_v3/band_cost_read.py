"""G2: the reading of band_cost's record by E's lines fixed before the run (#482 E 7687969699 and its changes 7688071090;
B 7688041676). Three time forms of the prototype's flat band (fixed MAC, VOF, donor transport; NOT CCD, not an operator
derived from CCD). Diagnosis only: not an adoption of case A1, not G2.

Per cell (12) and form (A1, Q8, P), from the end states x_C (C = 1/4 .. 1/32):
  self limit  x^_f = Richardson(x_1/16, x_1/32, p = 2); its uncertainty u_f = |x^_f - Richardson(x_1/8, x_1/16, 2)|
              (p = 2: the forms' design order in time; E's T1 type check below catches a mismatch)
  errors      e_f(C) = |x_C - x^_f|; an error is USED only if u_f <= 0.1 e_f(C) (the reference's sufficiency)
  R-a         max |x^_f - x^_g| over the form pairs <= 0.1 x the smallest used error of the cell, otherwise the cell is
              "読めない（共通の極限が無い）". The words name "各方式の自己の極限への誤差での費用" (no common reference).
  e*          e_P(C) for C = 1/8, 1/16, 1/32 (each must be used).
  bracket     per form: the coarsest C of the ladder with a used e_f(C) <= e* (cost: upper end) and the next coarser C
              (lower end; none when the coarsest C already reaches: "梯子の外" below); none reaching: "届かない".
              The local order between the two C of a bracket < 1.5: "読めない（次数）".
  costs       the prototype's implementation (main: the period's LU unknowns; next to it the assembled and the LU
              non-zeros, the wall clock and the RSS) and D's model (G, L).
  words       implementation, per (cell, e*) and opponent: the ratio interval A1 / opponent
              [A1 lower / opp upper, A1 upper / opp lower] all below 1: 優位, all above 1: 劣位, across 1: 決まらない.
              Model: over the intervals, A1's upper end <= the opponent's lower end in G and L: 優位, A1's lower end
              >= the opponent's upper end in both: 劣位, else 比べられない with r* (no gain / loss words: r is not
              measured in the prototype, E 7688071090 2).
  summary     per opponent: 優位 only if all 12 x 3 are 優位, 劣位 only if all are 劣位, otherwise 混在 (the table).
              Against P also: "全体の解きを減らす" iff G_A1 upper / G_P lower <= 1/2 in all 12 x 3 (a P lower end
              below the ladder has no finite ratio: not reduced). Minor 1 of E #630 7688983787: both over the
              intervals as written here (the first version compared the reaching C only)."""

from __future__ import annotations

import json
import math
import sys

import numpy as np

FORMS = ("A1", "Q8", "P")
CS = (0.25, 0.125, 0.0625, 0.03125)
ESTAR_CS = (0.125, 0.0625, 0.03125)
SUFF, RA, ORDER_MIN = 0.1, 0.1, 1.5
IMPL = ("lu_unknowns", "k_nnz", "lu_nnz", "wall_s", "max_rss_mb")


def richardson(xa, xb, p=2.0, ratio=2.0):
    return xb + (xb - xa) / (ratio ** p - 1.0)


def load(path):
    rec = json.load(open(path))
    z = np.load(path + ".npz")
    states = {(f, c, C): z["%s|%s|%g" % (f, c, C)] for f in FORMS for c in cells_of(rec) for C in CS}
    rows = {(r["form"], r["cell"], r["C"]): r for r in rec["rows"]}
    return rec, states, rows


def cells_of(rec):
    return sorted({r["cell"] for r in rec["rows"]})


def limits(states, cell):
    out = {}
    for f in FORMS:
        x = {C: states[(f, cell, C)] for C in CS}
        xh = richardson(x[0.0625], x[0.03125])
        u = float(np.linalg.norm(xh - richardson(x[0.125], x[0.0625])))
        e = {C: float(np.linalg.norm(x[C] - xh)) for C in CS}
        out[f] = {"xhat": xh, "u": u, "e": e, "used": {C: u <= SUFF * e[C] for C in CS}}
    return out


def bracket(lim_f, estar, cost_of):
    """(state, lower, upper, C_reach): the cost interval to reach e* on the ladder."""
    e, used = lim_f["e"], lim_f["used"]
    for i, C in enumerate(CS):
        if used[C] and e[C] <= estar:
            if i == 0:
                return "梯子の外", None, cost_of(C), C
            Cp = CS[i - 1]
            if not used[Cp]:
                return "読めない（参照）", None, cost_of(C), C
            order = math.log(e[Cp] / e[C]) / math.log(Cp / C)
            if order < ORDER_MIN:
                return "読めない（次数）", cost_of(Cp), cost_of(C), C
            return "届く", cost_of(Cp), cost_of(C), C
    return "届かない", None, None, None


def ratio_word(a, b):
    """a, b: (state, lower, upper, C). The interval of a / b and its word."""
    if a[0] not in ("届く", "梯子の外") or b[0] not in ("届く", "梯子の外"):
        return "読めない" if "読めない" in a[0] + b[0] else "届かない", None
    lo = (a[1] if a[1] is not None else 0.0) / b[2]
    hi = a[2] / b[1] if b[1] is not None else math.inf
    if hi < 1.0:
        return "優位", (lo, hi)
    if lo > 1.0:
        return "劣位", (lo, hi)
    return "決まらない", (lo, hi)


def _prev(C):
    """The next coarser C of the ladder (the bracket's lower end), None at the coarsest."""
    i = CS.index(C)
    return CS[i - 1] if i > 0 else None


def _iv(rows, f, cell, C, k):
    """The interval [cost at the next coarser C (0 below the ladder), cost at the reaching C] of quantity k."""
    Cp = _prev(C)
    return (rows[(f, cell, Cp)][k] if Cp is not None else 0.0), rows[(f, cell, C)][k]


def model_word(rows, cell, ca, cb, fa, fb):
    """Pareto on (G, L) over the ladder's intervals (E #630 7688983787 Minor 1): A1 superior when A1's upper end is
    <= the opponent's lower end in both G and L; inferior when A1's lower end is >= the opponent's upper end in both;
    otherwise 比べられない, with r* at the reaching C as a reference (no gain / loss words: r is not measured)."""
    (ga0, ga1), (la0, la1) = _iv(rows, fa, cell, ca, "G"), _iv(rows, fa, cell, ca, "L")
    (gb0, gb1), (lb0, lb1) = _iv(rows, fb, cell, cb, "G"), _iv(rows, fb, cell, cb, "L")
    if ga1 <= gb0 and la1 <= lb0:
        return "優位", None
    if ga0 >= gb1 and la0 >= lb1:
        return "劣位", None
    rstar = (gb1 - ga1) / (la1 - lb1) if la1 != lb1 else None
    return "比べられない", rstar


def g_ratio_upper(rows, cell, ca, cp):
    """G_A1's upper end over G_P's lower end (the interval's worst side for A1); None when P reaches at the coarsest C
    (its lower end is below the ladder: the ratio has no finite upper bound)."""
    Cp = _prev(cp)
    if Cp is None:
        return None
    return rows[("A1", cell, ca)]["G"] / rows[("P", cell, Cp)]["G"]


def read(rec, states, rows, limits_fn=None, name=None):
    """limits_fn(states, cell) -> the per-form limits (default: each form's own Richardson limit); name: the summary's
    name of the words (band_ref passes the common reference R1 and its own name)."""
    table, cells = [], cells_of(rec)
    for cell in cells:
        lim = (limits_fn or limits)(states, cell)
        used_min = min([lim[f]["e"][C] for f in FORMS for C in CS if lim[f]["used"][C]] or [math.inf])
        ra = max(float(np.linalg.norm(lim[f]["xhat"] - lim[g]["xhat"])) for f in FORMS for g in FORMS if f < g)
        ra_ok = ra <= RA * used_min
        for Cs in ESTAR_CS:
            row = {"cell": cell, "estar_C": Cs, "R-a": ra, "R-a_line": RA * used_min, "u": {f: lim[f]["u"] for f in FORMS}}
            if not ra_ok:
                row["word"] = {"Q8": "読めない（共通の極限が無い）", "P": "読めない（共通の極限が無い）"}
                table.append(row)
                continue
            if not lim["P"]["used"][Cs]:
                row["word"] = {"Q8": "読めない（参照）", "P": "読めない（参照）"}
                table.append(row)
                continue
            estar = lim["P"]["e"][Cs]
            row["estar"] = estar
            br = {f: bracket(lim[f], estar, lambda C, f=f: rows[(f, cell, C)]["lu_unknowns"]) for f in FORMS}
            row["bracket"] = {f: list(br[f]) for f in FORMS}
            row["word"], row["interval"], row["model"] = {}, {}, {}
            for opp in ("Q8", "P"):
                w, iv = ratio_word(br["A1"], br[opp])
                row["word"][opp], row["interval"][opp] = w, iv
                if br["A1"][3] is not None and br[opp][3] is not None:
                    row["model"][opp] = model_word(rows, cell, br["A1"][3], br[opp][3], "A1", opp)
                if opp == "P" and br["A1"][3] is not None and br["P"][3] is not None:
                    row["G_A1_over_G_P"] = g_ratio_upper(rows, cell, br["A1"][3], br["P"][3])
            row["impl"] = {f: {k: rows[(f, cell, br[f][3])][k] for k in IMPL} if br[f][3] else None for f in FORMS}
            table.append(row)
    summ = {}
    for opp in ("Q8", "P"):
        ws = [r["word"][opp] for r in table]
        summ[opp] = "優位" if all(w == "優位" for w in ws) else ("劣位" if all(w == "劣位" for w in ws) else "混在")
        summ[opp + "_counts"] = {w: ws.count(w) for w in sorted(set(ws))}
    gs = [r.get("G_A1_over_G_P") for r in table]
    summ["P_全体の解きを減らす"] = bool(gs) and all(g is not None and g <= 0.5 for g in gs)
    summ["name"] = name or "各方式の自己の極限への誤差での費用（共通の参照は無い）"
    return table, summ


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    rec, states, rows = load(argv[0])
    table, summ = read(rec, states, rows)
    out = {"source": argv[0], "summary": summ, "table": table}
    with open(argv[1], "w") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1, default=float)
    print("SUMMARY " + json.dumps(summ, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
