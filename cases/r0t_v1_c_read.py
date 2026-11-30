"""#240 design/240 section 17 (7th edition; fixed before the measurement): the discrimination tests V1-2c and V1-4c,
read from the saved fields of cases.r0t_v1_b (V1-2b, V1-4b, V1-2c, V1-4c). No new run.

  D_N(dt)   the field of the difference u_N(dt) - u_N(dt/2) at the sample time (both components)
  R         2 x 2 cell average of a 2N field onto N
  T(dt)     (4 R D_2N - D_N) / 3 on the N grid (the h^2 part removed), G(dt) = D_N - R D_2N (the grid's part)
  s         |T| / |G|; r_T = |T(dt)| / |T(dt/2)| (max of |vector| and L2), "readable" when s >= 0.2 at both
  class     r_T >= 3.3 T2*, <= 2.5 T1*, else T12*
  rho       |T' - R T| / |R T|, T' = (4 R D_N - D_{N/2}) / 3 on the N/2 grid (the h^2 check)
  c3        r' = d'(dt) / d'(dt/2) of the runs with the tolerances / 100, n = max |u_strict - u| (same dt)
Tables (A) for the two N = 64 T1 pairs (kappa = 6, t = 0.125; kappa = 60, t = 0.5) and (B) for the walled box's
interior, applied per group; a result in no row: "not in the table" (values back to D).

Inputs (PR #314 E's Major 2): a field is read only when its run's record (docs/figures/r0t_v1_b_*.json) exists and is
`usable` (every solve converged); a missing / unusable field, or a non-finite norm, makes the quantity absent and the
row "incomplete" (never a row that confirms). c3 uses the 1/100 runs only when all six are usable, else the 1/10 runs
(V1-2c-retry) when all six are usable, else c3 "could not be done" (17.2).

    python -m cases.r0t_v1_c_read V1-2c | V1-4c      # docs/figures/r0t_v1_c_<which>_read.json
"""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

from cases.r0t_v1_b import FIELDS, _key


_USABLE = None


def usable_map():
    """key -> usable of every run record of cases.r0t_v1_b (an errored record counts as not usable)."""
    global _USABLE
    if _USABLE is None:
        import glob

        _USABLE = {}
        for p in sorted(glob.glob(os.path.join("docs", "figures", "r0t_v1_b_V1-*.json"))):
            if p.endswith("_read.json"):
                continue
            for r in json.load(open(p)):
                if "key" in r:
                    _USABLE[r["key"]] = bool(r.get("usable")) and "error" not in r
    return _USABLE


def field(kw, t):
    k = _key(kw)
    if not usable_map().get(k, False):              # no record, or an unconverged / non-finite solve: not read
        return None
    path = os.path.join(FIELDS, k.replace("|", "_").replace("=", "-") + ".npz")
    if not os.path.exists(path):
        return None
    return np.load(path)["t%g" % t]


def _fin(*xs):
    return all(isinstance(x, (int, float)) and math.isfinite(x) for x in xs)


def kw_of(case, nu, n, cfl, **extra):
    k = dict(case=case, nu=nu, n=n, cfl=cfl)
    k.update({a: b for a, b in extra.items() if b is not None})
    return k


def D(case, nu, n, cfl, t, **extra):
    a, b = field(kw_of(case, nu, n, cfl, **extra), t), field(kw_of(case, nu, n, cfl / 2, **extra), t)
    return None if a is None or b is None else a - b


def restrict(f):
    c, n2 = f.shape[0], f.shape[1]
    n = n2 // 2
    return f.reshape(c, n, 2, n, 2).mean(axis=(2, 4))


def norms(f, mask=None):
    sp = np.sqrt((f ** 2).sum(axis=0))
    if mask is not None:
        sp = sp[mask]
    return float(sp.max()), float(np.sqrt((sp ** 2).mean()))


def interior_mask(n, region):
    c = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(c, c, indexing="ij")
    dist = np.minimum(np.minimum(X, 1 - X), np.minimum(Y, 1 - Y))
    return {"interior": dist >= 0.125, "near": dist < 0.125, "all": dist >= 0}[region]


def extrap(case, nu, n, c_n, t, dt_factor, region="all", **extra):
    """T and G on grid n at the dt of grid n's CFL c_n (grid 2n's CFL 2 c_n)."""
    Dn, D2n = D(case, nu, n, c_n, t, **extra), D(case, nu, 2 * n, 2 * c_n, t, **extra)
    if Dn is None or D2n is None:
        return None
    RD = restrict(D2n)
    T, G = (4 * RD - Dn) / 3, Dn - RD
    m = interior_mask(n, region) if region != "all" else None
    nt, ng = norms(T, m), norms(G, m)
    if not _fin(*nt, *ng):                          # a non-finite field: absent (E's Major 2)
        return None
    return {"T": T, "max_T": nt[0], "L2_T": nt[1], "s_max": nt[0] / ng[0] if ng[0] > 0 else math.inf,
            "s_L2": nt[1] / ng[1] if ng[1] > 0 else math.inf, "n": n, "cfl_n": c_n}


def classify_rT(r):
    if r is None or not math.isfinite(r):
        return None
    return "T2*" if r >= 3.3 else "T1*" if r <= 2.5 else "T12*"


def group_c1(case, nu, n, c_num, t, region="all", **extra):
    """r_T of the group whose numerator is grid n's CFL c_num (denominator c_num / 2), per norm."""
    a, b = extrap(case, nu, n, c_num, t, 1, region, **extra), extrap(case, nu, n, c_num / 2, t, 1, region, **extra)
    if a is None or b is None:
        return None
    out = {}
    for q in ("max", "L2"):
        readable = a["s_" + q] >= 0.2 and b["s_" + q] >= 0.2
        rT = a[q + "_T"] / b[q + "_T"] if b[q + "_T"] > 0 else math.inf
        readable = readable and _fin(rT)
        out[q] = {"s_num": a["s_" + q], "s_den": b["s_" + q], "r_T": rT, "readable": readable,
                  "class": classify_rT(rT) if readable else "unreadable", "T_num": a[q + "_T"], "T_den": b[q + "_T"]}
    return out, a, b


def rho(case, nu, n, c_num, t, region="all", **extra):
    """rho at the group's numerator and denominator dt: T' on grid n/2 against R T (T on grid n)."""
    out = {}
    for tag, c in (("num", c_num), ("den", c_num / 2)):
        big = extrap(case, nu, n, c, t, 1, region, **extra)
        small = extrap(case, nu, n // 2, c / 2, t, 1, region, **extra)       # grid n/2's CFL c/2: the same dt
        if big is None or small is None:
            out[tag] = None
            continue
        RT = restrict(big["T"])
        m = interior_mask(n // 2, region) if region != "all" else None
        d, base = norms(small["T"] - RT, m), norms(RT, m)
        v = {"max": d[0] / base[0] if base[0] > 0 else math.inf, "L2": d[1] / base[1] if base[1] > 0 else math.inf}
        out[tag] = v if _fin(*d, *base) and not any(math.isnan(x) for x in v.values()) else None
    return out


# --- V1-2c ----------------------------------------------------------------------------------------------------------------
GROUPS_A = {"kappa=6,t=0.125": (6.0, 0.125, 0.125), "kappa=60,t=0.5": (60.0, 0.5, 0.25)}   # (kappa, t, N=64 numerator)
ORIG_R = {"kappa=6,t=0.125": 2.385, "kappa=60,t=0.5": 2.214}


def c3_runs(scale):
    from cases.r0t_v1_2 import nu_of

    out = []
    for name, (k, t, c) in GROUPS_A.items():
        out += [kw_of("mix", nu_of(k), 64, x, tol_scale=scale) for x in (c, c / 2, c / 4)]
    return out


def c3_scale():
    """17.2: the 1/100 runs if all six are usable, else the 1/10 rerun if all six are usable, else None (not done)."""
    for scale in (0.01, 0.1):
        if all(usable_map().get(_key(kw), False) for kw in c3_runs(scale)):
            return scale
    return None


def c3(nu, c_num, t):
    """r' of the strict runs (tolerances / 100; or / 10 when that was rerun) and n per dt; None: not done."""
    scale = c3_scale()
    if scale is None:
        return None
    ds = [D("mix", nu, 64, c, t, tol_scale=scale) for c in (c_num, c_num / 2)]
    d0 = D("mix", nu, 64, c_num / 2, t)
    if any(x is None for x in ds) or d0 is None:
        return None
    dn = [norms(x)[0] for x in ds]
    ns = []
    for c in (c_num, c_num / 2, c_num / 4):
        a, b = field(kw_of("mix", nu, 64, c, tol_scale=scale), t), field(kw_of("mix", nu, 64, c), t)
        if a is None or b is None:
            return None
        ns.append(float(np.sqrt(((a - b) ** 2).sum(axis=0)).max()))
    d_den = norms(d0)[0]
    if not _fin(*dn, *ns, d_den) or dn[1] <= 0 or d_den <= 0:
        return None
    return {"tol_scale": scale, "r_prime": dn[0] / dn[1], "n": ns, "d_den_original": d_den,
            "n_over_d_den": max(ns) / d_den}


ROW_A = {"A-1": "(A-1) H-P: the T1 is the approximate projection's term; the time integration error is second order",
         "A-2": "(A-2) H-N: the solvers' truncation noise",
         "A-3": "(A-3) H-T: a grid-independent first-order time term; second order does not hold",
         "D": "back to D (unreadable / T12* / rho > 0.2)"}


def table_a(c1, rh, c3r, orig_r):
    """design/240 17.2's table for one group (max norm, as the T1 pairs were read in the max).

    Each row's shape is tested on its own; exactly one row must hold (PR #314 E's Major 1). c1 and c2 of the (A-1)
    shape with c3 not of it (e.g. c3 of the (A-2) shape) is the design's example of "no row"; (A-2) is applied only
    when c1 / c2 are not of the (A-1) shape; several rows at once (e.g. (A-2) with an unreadable c1): no row."""
    if c1 is None or rh is None or None in rh.values():
        return "incomplete"
    if c3r is None:
        return "incomplete: c3 could not be done (no usable strict runs)"
    g = c1["max"]
    rhos = (rh["num"]["max"], rh["den"]["max"])
    if not _fin(*rhos, c3r["r_prime"], c3r["n_over_d_den"]):
        return "incomplete"
    rho_ok = max(rhos) <= 0.2
    r_same = abs(c3r["r_prime"] - orig_r) <= 0.15
    a1_c12 = g["class"] == "T2*" and rho_ok                     # c1 and c2 of the (A-1) shape
    rows = []
    if a1_c12 and r_same:
        rows.append("A-1")
    if not a1_c12 and c3r["r_prime"] >= 3.0 and c3r["n_over_d_den"] >= 0.2:
        rows.append("A-2")
    if g["class"] == "T1*" and r_same:
        rows.append("A-3")
    if g["class"] in ("unreadable", "T12*") or not rho_ok:
        rows.append("D")
    if len(rows) == 1:
        return ROW_A[rows[0]]
    if not rows:
        return "not in the table: values back to D"
    return "not in the table (rows %s at once): values back to D" % "+".join(rows)


def read_v12c():
    from cases.r0t_v1_2 import KAPPAS, nu_of

    res = {"c1_all": [], "groups": {}}
    for k in KAPPAS:
        for t in (0.125, 0.25, 0.5):
            for c in (0.25, 0.125):                 # N = 64's numerator CFL (denominator c / 2)
                g = group_c1("mix", nu_of(k), 64, c, t)
                if g:
                    res["c1_all"].append({"kappa": k, "t": t, "cfl64_num": c, **{q: g[0][q] for q in ("max", "L2")}})
    for name, (k, t, c) in GROUPS_A.items():
        nu = nu_of(k)
        g = group_c1("mix", nu, 64, c, t)
        rh = rho("mix", nu, 64, c, t)
        c3r = c3(nu, c, t)
        res["groups"][name] = {"c1": g[0] if g else None, "rho": rh, "c3": c3r, "original_r": ORIG_R[name],
                               "row": table_a(g[0] if g else None, rh, c3r, ORIG_R[name])}
    return res


# --- V1-4c ----------------------------------------------------------------------------------------------------------------
def h_exponent(nu, t, c64, omega, region="near"):
    """|D_32 - R D_64| / |D_64 - R D_128| at one dt (grid 64's CFL c64), on the 32 grid: the h exponent (record)."""
    ex = dict(omega=omega if omega != 3.0 else None)
    d32, d64, d128 = (D("box", nu, n, c64 * n / 64, t, **ex) for n in (32, 64, 128))
    if d32 is None or d64 is None or d128 is None:
        return None
    a = d32 - restrict(d64)
    b = restrict(d64 - restrict(d128))
    m = interior_mask(32, region)
    na, nb = norms(a, m), norms(b, m)
    return {"max": math.log2(na[0] / nb[0]) if nb[0] > 0 else None, "L2": math.log2(na[1] / nb[1]) if nb[1] > 0 else None}


def table_b(g, rh, omega):
    if g is None or rh is None or None in rh.values():          # E's Minor 1: no N = 32 (no rho) is incomplete
        return "incomplete"
    x = g["max"]
    if not _fin(rh["num"]["max"], rh["den"]["max"]):
        return "incomplete"
    rho_ok = max(rh["num"]["max"], rh["den"]["max"]) <= 0.2
    readable = x["readable"] and rho_ok
    if omega == 48.0 and readable and x["r_T"] >= 3.3:
        return "(B-1) the interior's time integration error is second order"
    if readable and x["r_T"] <= 2.5:
        return "(B-2) a grid-independent first-order time term in the interior"
    if omega == 48.0 and not x["readable"]:
        return "(B-3) not separable by this method"
    return "back to D (2.5 < r_T < 3.3, rho > 0.2, or not the omega of a row)"


def read_v14c():
    res = {"d1": {}, "d2": {}}
    for nu in (0.05, 0.18):
        for t in (0.5, 1.0):
            for region in ("interior", "near"):
                g = group_c1("box", nu, 64, 0.25, t, region)
                res["d1"]["nu=%g,t=%g,%s" % (nu, t, region)] = g[0] if g else None
    for omega in (12.0, 48.0, 3.0):
        ex = dict(omega=omega if omega != 3.0 else None)
        for nu in (0.05, 0.18):
            for t in (0.5, 1.0):
                g = group_c1("box", nu, 64, 0.25, t, "interior", **ex)
                rh = rho("box", nu, 64, 0.25, t, "interior", **ex)
                key = "omega=%g,nu=%g,t=%g" % (omega, nu, t)
                res["d2"][key] = {"interior": g[0] if g else None, "rho": rh,
                                  "row": table_b(g[0] if g else None, rh, omega),
                                  "near_h_exponent": h_exponent(nu, t, 0.25, omega),
                                  "near_c1": (group_c1("box", nu, 64, 0.25, t, "near", **ex) or [None])[0]}
    return res


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "V1-2c"
    res = read_v12c() if which == "V1-2c" else read_v14c()
    path = os.path.join("docs", "figures", "r0t_v1_c_%s_read.json" % which)
    with open(path, "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    print(json.dumps(res, indent=1, default=lambda x: round(x, 4) if isinstance(x, float) else str(x))[:6000])


if __name__ == "__main__":
    main()
