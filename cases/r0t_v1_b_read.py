"""#240 V1-1b / V1-2b / V1-4b: the readings of design/240 section 16.4 (2nd edition, fixed before the measurement)
from the saved fields of cases.r0t_v1_b (no new run).

  d_N(dt)  max |u(dt) - u(dt/2)| (and L2) on grid N at the same physical time (the CFL pairs c, c/2 of one grid)
  r_N      d_N(dt) / d_N(dt/2) (the largest dt of the grid's pairs over the next one)
  q_N      d_N(dt) / d_2N(dt) with the SAME dt (N's CFL c over 2N's CFL 2c); the finest grid's q is the next
           coarser grid's (d_{N/2} / d_N)
  class    q <= 1.3: T2 (r >= 3.3), T1 (r <= 2.5), T12 (between); q >= 1.8: P; else M
  R1 (b)   (V1-1b) a1 = d / (dt - dt/2) at t = 0.5 per CFL pair, its order in h between 64-128 and 128-256 >= 0.8
  V1-4b    d split by the distance to the wall: within 2 cells / below 0.125 / 0.125 and above

    python -m cases.r0t_v1_b_read V1-1b | V1-2b | V1-4b     # docs/figures/r0t_v1_b_<which>_read.json
"""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

from cases.r0t_v1_b import FIELDS, _key


def classify(q, r):
    if q is None or not math.isfinite(q):
        return None
    if q >= 1.8:
        return "P"
    if q > 1.3:
        return "M"
    if r is None or not math.isfinite(r):
        return None
    return "T2" if r >= 3.3 else "T1" if r <= 2.5 else "T12"


def _fields(case, nu, n, cfl):
    path = os.path.join(FIELDS, _key(dict(case=case, nu=nu, n=n, cfl=cfl)).replace("|", "_").replace("=", "-")
                        + ".npz")
    return dict(np.load(path)) if os.path.exists(path) else None


def _regions(n):
    """V1-4b: masks of the cells by the distance of the centre to the nearest wall (unit box)."""
    c = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(c, c, indexing="ij")
    dist = np.minimum(np.minimum(X, 1 - X), np.minimum(Y, 1 - Y))
    return {"wall2": dist < 2.0 / n, "near": dist < 0.125, "interior": dist >= 0.125, "all": dist >= 0}


def diffs(case, nu, n, cfls, t, regions=False):
    """{cfl: {region: (max, L2)}} of the pairs (cfl, cfl/2) at the sample time t."""
    out = {}
    for c in cfls:
        a, b = _fields(case, nu, n, c), _fields(case, nu, n, c / 2)
        if a is None or b is None:
            continue
        D = np.hypot(*(a["t%g" % t] - b["t%g" % t]))
        masks = _regions(n) if regions else {"all": np.ones_like(D, dtype=bool)}
        out[c] = {k: (float(D[m].max()), float(np.sqrt((D[m] ** 2).mean()))) for k, m in masks.items()}
    return out


def read(case, nu, grids, cfls_of, t, regions=False):
    """Per grid (the main reading): r_N = d_N(largest dt) / d_N(next), q_N = d_N / d_2N at the largest shared dt
    (the finest grid: d_{N/2} / d_N), the class. Per pair (a record): every pair's r (when its dt/2 pair exists) and q
    (when the neighbouring grid has a pair at the same dt), and the class when both exist."""
    d = {n: diffs(case, nu, n, cfls_of(n), t, regions) for n in grids}
    rows, pairs = [], []
    for i, n in enumerate(grids):
        cs = sorted(d[n], reverse=True)
        for reg in (d[n][cs[0]] if cs else {}):
            for j, qty in enumerate(("max", "L2")):
                r = d[n][cs[0]][reg][j] / d[n][cs[1]][reg][j] if len(cs) > 1 and d[n][cs[1]][reg][j] > 0 else None
                a, b = (n, grids[i + 1]) if i + 1 < len(grids) else (grids[i - 1], n)
                q, via = _q(d, a, b, reg, j)
                rows.append({"case": case, "nu": nu, "n": n, "t": t, "region": reg, "quantity": qty,
                             "d": {str(c): d[n][c][reg][j] for c in cs}, "r": r, "q": q, "q_via": via,
                             "class": classify(q, r)})
                for c in cs:
                    rr = (d[n][c][reg][j] / d[n][c / 2][reg][j]) if c / 2 in d[n] and d[n][c / 2][reg][j] > 0 \
                        else None
                    qq = None
                    for m in grids:                             # the neighbouring grid with the same dt
                        cm = c * m / n
                        if m != n and abs(math.log2(m / n)) == 1 and cm in d[m] and d[m][cm][reg][j] > 0:
                            qq = (d[n][c][reg][j] / d[m][cm][reg][j]) if m > n else (d[m][cm][reg][j] / d[n][c][reg][j])
                            break
                    pairs.append({"case": case, "nu": nu, "n": n, "cfl": c, "t": t, "region": reg, "quantity": qty,
                                  "d": d[n][c][reg][j], "r": rr, "q": qq, "class": classify(qq, rr)})
    return rows, pairs


def _q(d, a, b, reg, j):
    """d_a(dt) / d_b(dt) with grids a < b and the same dt (a's CFL c, b's CFL c b / a): the largest such dt."""
    for c in sorted(d.get(a, {}), reverse=True):
        cb = c * b / a
        if cb in d.get(b, {}) and d[b][cb][reg][j] > 0:
            return d[a][c][reg][j] / d[b][cb][reg][j], {"coarse": [a, c], "fine": [b, cb]}
    return None, None


def fit_ab(pairs, n, dt_of, p):
    """design/240 16.4 (the record, not the classes): d(dt) = A (1 - 2^-p) dt^p + (3/4) B dt^2 fitted by least
    squares to the grid's pairs (dt of the pair's larger step); only for grids with at least 3 pairs (p = 1 periodic,
    0.6 walls)."""
    import numpy as np

    pts = sorted((dt_of(n, x["cfl"]), x["d"]) for x in pairs)
    if len(pts) < 3:
        return None
    M = np.array([[(1 - 2 ** -p) * t ** p, 0.75 * t * t] for t, _ in pts])
    A, B = np.linalg.lstsq(M, np.array([d for _, d in pts]), rcond=None)[0]
    return {"A": float(A), "B": float(B), "p": p, "points": len(pts)}


def r1b(case, nu, t=0.5):
    """design/168 R1 (b): a1 = d / (dt - dt/2), dt = CFL / (2 N); the orders in h of both pairs."""
    out = {}
    for c in (0.5, 0.25):
        a1 = {}
        for n in (64, 128, 256):
            dd = diffs(case, nu, n, (c,), t)
            if c in dd:
                dt = c / (2.0 * n)
                a1[n] = dd[c]["all"][0] / (dt / 2)
        if len(a1) == 3:
            orders = [math.log(a1[a] / a1[b]) / math.log(b / a) for a, b in ((64, 128), (128, 256))]
            out["CFL %g/%g" % (c, c / 2)] = {"a1": a1, "orders": orders, "pass": min(orders) >= 0.8}
    return out


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "V1-1b"
    res = {"which": which, "rows": [], "pairs": [], "r1b": {}}
    if which == "V1-1b":
        for case, nu in (("mix", 0.01), ("mix", 0.05), ("tg", 0.0)):
            for t in (0.125, 0.25, 0.5):
                rows, pairs = read(case, nu, (64, 128, 256), lambda n: (0.5, 0.25), t)
                res["rows"] += rows
                res["pairs"] += pairs
            res["r1b"]["%s nu=%g" % (case, nu)] = r1b(case, nu)
    elif which == "V1-2b":
        from cases.r0t_v1_2 import KAPPAS, nu_of

        for k in KAPPAS:
            nu = nu_of(k)
            for t in (0.125, 0.25, 0.5):
                rows, pairs = read("mix", nu, (64, 128), lambda n: (0.5, 0.25, 0.125) if n == 128 else
                                   (0.25, 0.125, 0.0625), t)
                for x in rows + pairs:
                    x["kappa"] = k
                res["rows"] += rows
                res["pairs"] += pairs
    else:
        for nu in (0.05, 0.18):
            for t in (0.5, 1.0):
                rows, pairs = read("box", nu, (64, 128), lambda n: (0.5, 0.25, 0.125) if n == 64 else (0.5, 0.25),
                                   t, regions=True)
                res["rows"] += rows
                res["pairs"] += pairs
    res["fits"] = []                               # 16.4's record: A, B per grid (3 or more pairs)
    p_of = 0.6 if which == "V1-4b" else 1.0
    dt_of = (lambda n, c: c / (4.0 * n)) if which == "V1-4b" else (lambda n, c: c / (2.0 * n))
    groups = {}
    for x in res["pairs"]:
        groups.setdefault((x.get("kappa"), x["nu"], x["n"], x["t"], x["region"], x["quantity"]), []).append(x)
    for (k, nu, n, t, reg, q), xs in sorted(groups.items(), key=lambda kv: [str(v) for v in kv[0]]):
        f = fit_ab(xs, n, dt_of, p_of)
        if f:
            res["fits"].append(dict(f, kappa=k, nu=nu, n=n, t=t, region=reg, quantity=q))
    path = os.path.join("docs", "figures", "r0t_v1_b_%s_read.json" % which)
    with open(path, "w") as fh:
        json.dump(res, fh, indent=1)
    for x in res["rows"]:
        if x["quantity"] == "max" and x["region"] in ("all", "interior"):
            print(x["case"], x.get("kappa", ""), x["nu"], x["n"], x["t"], x["region"], "r %s q %s %s" % (
                "%.2f" % x["r"] if x["r"] else None, "%.2f" % x["q"] if x["q"] else None, x["class"]))
    for k, v in res["r1b"].items():
        print("R1(b)", k, {p: ("%.2f %.2f" % tuple(w["orders"]), w["pass"]) for p, w in v.items()})


if __name__ == "__main__":
    main()
