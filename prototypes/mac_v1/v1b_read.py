"""#319 V-1b's reading (design/319 15.4-15.6, fixed before the values; PR #397 C's minor 3 / E's minor 1: committed
and checked before any value is read). Records: docs/figures/mac_v1b.json (prototype, fields MAC_V1_FIELDS) and
docs/figures/r0t_v1_b_V1b-C1.json (current, fields R0T_V1_B_FIELDS). Output docs/figures/mac_v1b_read.json.

Rows
  W0    the gate (mac_v1b_w0.json): 15.2's table within 5 %.
  K2'   backward Euler: the field-difference ratios r of every (N, t, region, norm) in 1.7..2.5 -> the region passes
        (15.5); a region where K2' does not pass makes the main rows of that region "確かめられない" (10.3).
  D1b   interior, D2b wall band: P1's r and q, phi3, with the floor (10.6 / 11.2 / 11.11 as controls._one): the floor
        = max(tolerance floor (P1 vs F13), rounding floor (P1 vs Fr1, P1 vs Fr2, the larger)) at dt = 1/16384 --
        the floor runs exist at the smallest dt only (15.4), and that floor is used for every dt of the group (A's
        reading: noted for C / E).
  D4b   the prototype's wall band max at dt = 1/16384, grid ratios 32 -> 64 (P2 / P1) and 64 -> 128 (P1), against the
        exact point values (face centres) and the exact face averages: 4 values per (nu, t); any <= 2.5 -> stop; all
        in 3.3..4.7 -> in; else not confirmed (15.6's table). Premise (15.4): the norm of the field difference
        dt = 1/8192 vs 1/16384 <= 1 % of the error norm, per grid (N = 32: P2's two dts). Magnitude band max /
        (h^2 A(t)) recorded (15.5: 15..30 point, 20..40 average).
  D5b   the interior's grid ratios (same runs): recorded.
  F     prototype / current max errors (interior, band wall-parallel, band wall-normal, the 8 distance bands) in the
        4 ways (force point / face average x reference point / own state average); a direction only if all 4 > 1.1
        (or < 0.9) (15.3, 2). The prototype: P1 / P2 (force point) and P3 (face average) at dt = 1/16384 (with the
        1 % premise); the current: its field extrapolated in dt from 1/2048, 1/4096, 1/8192 (u_ext = u(D/4) - d2),
        with premises 0 (|p0 - p1| <= 0.2 from the 4 dts), 1 (||d1|| / ||d2|| in 1.7..2.3), 2 (||d1 - 2 d2|| / 3 <=
        1 % of the extrapolated field's error), per region and norm; a pair failing a premise is not compared ("時間の
        誤差が残る"). The current's records with usable = False or an error are recorded and not read.
  C-b   the current's grid ratios of the extrapolated field: recorded.
Conclusion (15.6): 成り立つ (W0, K2' pass; every D1b / D2b row and D4b in; the current's 48 runs present) / 成り立たない
(a D1b / D2b r <= 2.5, a read D4b value <= 2.5, phi3 "止める", a diverged / failed run, the prototype's or the
current's) / 確かめられない (otherwise, among them the current's list incomplete).

Notes (PR #400 C): (1) as V-1's section 11, a row's "r <= 2.5 -> stop" stands even where K2' does not pass (K2' only
makes the other rows of its region "確かめられない"). (2) The floor is taken at dt = 1/16384 only (the floor runs of
15.4) and used for every dt; V-1 took the max over all dts -- not the same construction (a limit of the result).
(3) D4b: a value whose two grids do not meet the 1 % premise (for its reference) is not read; the stop rule applies
to the read values only. P3 (the face-average force) uses the same grid's P1 / P2 premise (15.4).
"""

from __future__ import annotations

import json
import math
import os

import numpy as np

from cases import r0_box_e7 as E
from prototypes.mac_v1 import controls as K
from prototypes.mac_v1 import v1b

ROOT = K.ROOT
OUT = str(ROOT / "docs" / "figures" / "mac_v1b_read.json")
CUR_RECORDS = str(ROOT / "docs" / "figures" / "r0t_v1_b_V1b-C1.json")
CUR_FIELDS = os.environ.get("R0T_V1_B_FIELDS", str(ROOT / "docs" / "figures" / "r0t_v1_b_fields"))
W0 = str(ROOT / "docs" / "figures" / "mac_v1b_w0.json")
NU, TIMES, DTS = v1b.NU, v1b.TIMES, v1b.DTS
K.CONF["E7"] = dict(flow="box7", grids=(64, 128), dts=DTS, times=TIMES)


def norm(x, q):
    return float(np.abs(x).max()) if q == "max" else float(np.sqrt(np.mean(x * x))) if x.size else 0.0


# --- regions on the prototype's faces and the current's cells ---------------------------------------------------------
def face_regions(n):
    """Masks on (u faces (n+1, n), v faces (n, n+1)), the wall faces excluded: band (<= 2 cells), interior
    (>= 0.125), band_parallel / band_normal (within 2 cells of exactly one wall: u near y walls is parallel, u near
    x walls normal; the corners within 2 cells of two walls only in band), and the 8 distance bands."""
    h = 1.0 / n
    xu, yu = np.meshgrid(np.arange(n + 1) * h, (np.arange(n) + 0.5) * h, indexing="ij")
    xv, yv = np.meshgrid((np.arange(n) + 0.5) * h, np.arange(n + 1) * h, indexing="ij")
    return _regions((xu, yu), (xv, yv), h, faces=True)


def cell_regions(n):
    h = 1.0 / n
    xc = (np.arange(n) + 0.5) * h
    X, Y = np.meshgrid(xc, xc, indexing="ij")
    return _regions((X, Y), (X, Y), h, faces=False)


def _regions(pu, pv, h, faces=True):
    out = {}
    lim = 2 * h + 1e-12

    def one(x, y, comp):
        dx, dy = np.minimum(x, 1 - x), np.minimum(y, 1 - y)
        d = np.minimum(dx, dy)
        wall = np.zeros_like(d, bool)
        if faces:
            if comp == 0:
                wall = (x < 1e-12) | (x > 1 - 1e-12)
            else:
                wall = (y < 1e-12) | (y > 1 - 1e-12)
        near_x, near_y = dx <= lim, dy <= lim
        par_wall = near_y if comp == 0 else near_x            # u is parallel to the y walls, v to the x walls
        nor_wall = near_x if comp == 0 else near_y
        r = {"band": (d <= lim) & ~wall, "interior": (d >= 0.125 - 1e-12) & ~wall,
             "band_parallel": par_wall & ~nor_wall & ~wall, "band_normal": nor_wall & ~par_wall & ~wall}
        edges = np.linspace(0.0, 0.5, 9)
        for k in range(8):
            hi = edges[k + 1] + (1e-12 if k == 7 else 0.0)
            r["dist%d" % k] = (d >= edges[k]) & (d < hi) & ~wall
        return r
    a, b = one(*pu, 0), one(*pv, 1)
    for k in a:
        out[k] = (a[k], b[k])
    return out


def vals(f, m):
    return np.concatenate([np.asarray(f[0])[m[0]], np.asarray(f[1])[m[1]]])


# --- exact references ----------------------------------------------------------------------------------------------
def exact_faces(n, t, ref):
    h = 1.0 / n
    if ref == "point":
        xu, yu = np.meshgrid(np.arange(n + 1) * h, (np.arange(n) + 0.5) * h, indexing="ij")
        xv, yv = np.meshgrid((np.arange(n) + 0.5) * h, np.arange(n + 1) * h, indexing="ij")
        return E.velocity(xu, yu, t)[0], E.velocity(xv, yv, t)[1]
    nodes = np.arange(n + 1) * h
    X, Y = np.meshgrid(nodes, nodes, indexing="ij")
    P = E.psi(X, Y, t)
    u, v = (P[:, 1:] - P[:, :-1]) / h, -(P[1:, :] - P[:-1, :]) / h
    u[0, :] = u[-1, :] = 0.0
    v[:, 0] = v[:, -1] = 0.0
    return u, v


def exact_cells(n, t, ref):
    if ref == "point":
        xc = (np.arange(n) + 0.5) / n
        X, Y = np.meshgrid(xc, xc, indexing="ij")
        return E.velocity(X, Y, t)
    return E.cell_averages(n, t)


# --- the prototype's time rows (K2', D1b, D2b) -------------------------------------------------------------------------
def time_rows(control, nu, R):
    """controls.verdicts' rows for one control, the floor from the dt = 1/16384 floor runs (see the docstring)."""
    out = []
    for n in (64, 128):
        masks = {k: v for k, v in face_regions(n).items() if k in ("band", "interior")}
        for t in TIMES:
            fs = [K.load(K.key(control, "E7", nu, n, dt), t) for dt in DTS]
            sts = [K.status_of(K.key(control, "E7", nu, n, dt)) for dt in DTS]
            base = K.load(K.key("P1", "E7", nu, n, DTS[-1]), t)
            fl = {p: K.load(K.key(p, "E7", nu, n, DTS[-1]), t) for p in ("F13", "Fr1", "Fr2")}
            for reg, m in masks.items():
                if any(f is None for f in fs):
                    st = "diverged" if "diverged" in sts else "missing"
                    out.append(dict(control=control, nu=nu, n=n, t=t, region=reg, status=st, verdict=st))
                    continue
                d = [vals(fs[k], m) - vals(fs[k + 1], m) for k in range(4)]
                floor, floor_tol, parts = {}, {}, {}
                if base is not None and all(v is not None for v in fl.values()):
                    for p, f in fl.items():
                        parts[p] = {q: norm(vals(base, m) - vals(f, m), q) for q in ("max", "rms")}
                    for q in ("max", "rms"):
                        floor[q] = max(v[q] for v in parts.values())
                        floor_tol[q] = parts["F13"][q]
                no_floor = not floor
                phi_c = R.fit_fields3(d[0:3], DTS[2])
                phi_f = R.fit_fields3(d[1:4], DTS[3])
                g = {"d": {q: [norm(x, q) for x in d] for q in ("max", "rms")}, "phi_rule": R.phi_rule(phi_c, phi_f)}
                for q in ("max", "rms"):
                    dd = g["d"][q]
                    rs = [dd[k] / dd[k + 1] if dd[k + 1] > 0 else math.inf for k in range(3)]
                    row = dict(control=control, nu=nu, n=n, t=t, region=reg, norm=q, r=rs, d=dd, floor=floor.get(q),
                               phi3_coarse=phi_c, phi3_fine=phi_f, phi_rule=g["phi_rule"], floor_parts=parts)
                    if control == "K2p":
                        row["verdict"] = "通る" if all(1.7 <= r <= 2.5 for r in rs) else "通らない"
                    else:
                        row["q_pending"] = True
                        row["_rs"], row["_g"], row["_fl"] = rs, g, (floor.get(q), floor.get("max"), no_floor,
                                                                    floor_tol.get(q), floor_tol.get("max"))
                    out.append(row)
    if control == "P1":                                     # q (needs both grids), then the verdict as controls._one
        for row in out:
            if not row.get("q_pending"):
                continue
            other = [r for r in out if r.get("q_pending") and r["t"] == row["t"] and r["region"] == row["region"]
                     and r["norm"] == row["norm"]]
            a = [r for r in other if r["n"] == 64]
            b = [r for r in other if r["n"] == 128]
            if not (a and b):
                row["verdict"] = "missing"
                continue
            qs = [x / y if y > 0 else math.inf for x, y in zip(a[0]["d"], b[0]["d"])]
            row["q"] = qs
            fl, flmax, no_floor, flt, fltm = row["_fl"]
            base_v = R.verdict(row["_rs"], qs)
            row["rq_verdict"] = base_v
            row["verdict"] = K._one(row["_rs"], base_v, row["d"], row["_g"], fl, flmax, no_floor)
            row["verdict_tolerance_floor"] = K._one(row["_rs"], base_v, row["d"], row["_g"], flt, fltm, no_floor)
        for row in out:
            for k in ("_rs", "_g", "_fl", "q_pending"):
                row.pop(k, None)
            if "region" in row:
                row["row"] = {"interior": "D1b", "band": "D2b"}[row["region"]]
    return out


def row_reading(rows, k2_pass):
    """10.6 for one row name (D1b / D2b): as v1.conclusion, with the K2' gate per region."""
    from collections import Counter

    cnt = Counter(r["verdict"] for r in rows)
    if not rows:
        return {"counts": {}, "reading": "確かめられない（本の欠け）"}
    if any(r["verdict"] == "diverged" for r in rows):
        return {"counts": dict(cnt), "reading": "成り立たない（止める）：本が発散した"}
    if any(r["verdict"] == "止める" for r in rows):
        return {"counts": dict(cnt), "reading": "成り立たない（止める）"}
    if any(r["verdict"] == "missing" for r in rows):
        return {"counts": dict(cnt), "reading": "確かめられない（本の欠け）"}
    if not k2_pass:
        return {"counts": dict(cnt), "reading": "確かめられない（K2′ が通らない）"}
    bad = [r for r in rows if str(r["verdict"]).startswith("読めない")]
    floorless = [r for r in bad if r["verdict"] == "読めない（床が測れない）"]
    kept = [r for r in bad if not str(r.get("verdict_tolerance_floor", "")).startswith("読めない")
            and r.get("verdict_tolerance_floor") != "予測の内"]
    if floorless or kept or len(bad) > len(rows) / 4:
        return {"counts": dict(cnt), "reading": "確かめられない（床）"}
    others = [r for r in rows if r not in bad and r["verdict"] != "予測の内"]
    return {"counts": dict(cnt), "reading": "予測の内" if not others else "確かめられない", "unreadable_left_out": len(bad)}


# --- the prototype's spatial rows (D4b, D5b) and its compared errors ---------------------------------------------------
def proto_field(control, nu, n, dt, t, flow="E7"):
    return K.load(K.key(control, flow, nu, n, dt), t)


def proto_errors(nu, t, force):
    """{n: {ref: {region: (max, rms)}}} of the prototype at dt = 1/16384, with the 1 % premise per grid."""
    out = {}
    for n in (32, 64, 128):
        if force == "point":
            ctl = "P2" if n == 32 else "P1"
            f, f2 = proto_field(ctl, nu, n, DTS[-1], t), proto_field(ctl, nu, n, DTS[-2], t)
        else:
            f, f2 = proto_field("P3", nu, n, DTS[-1], t, "E7f"), None
        if f is None:
            out[n] = None
            continue
        regs = face_regions(n)
        res = {}
        for ref in ("point", "average"):
            ex = exact_faces(n, t, ref)
            e = (f[0] - ex[0], f[1] - ex[1])
            res[ref] = {k: {q: norm(vals(e, m), q) for q in ("max", "rms")} for k, m in regs.items()}
        if f2 is not None:                                    # 15.4: the dt premise (same grid, dt vs dt / 2), per
            dd = (f2[0] - f[0], f2[1] - f[1])                 # reference (PR #400 C's important 1)
            res["time_premise"] = {ref: {k: {q: (norm(vals(dd, m), q) <= 0.01 * res[ref][k][q])
                                             for q in ("max", "rms")} for k, m in regs.items()}
                                   for ref in ("point", "average")}
        else:                                                 # P3: the same grid's P1 / P2 check (15.4)
            pt = proto_errors_premise(nu, t, n)
            res["time_premise"] = pt
        res["A"] = float(E._A(t)[0])
        out[n] = res
    return out


def proto_errors_premise(nu, t, n):
    """15.4: P3 uses the same grid's P1 / P2 check (the force-point runs' dt premise), per reference."""
    ctl = "P2" if n == 32 else "P1"
    f, f2 = proto_field(ctl, nu, n, DTS[-1], t), proto_field(ctl, nu, n, DTS[-2], t)
    if f is None or f2 is None:
        return None
    regs = face_regions(n)
    dd = (f2[0] - f[0], f2[1] - f[1])
    out = {}
    for ref in ("point", "average"):
        ex = exact_faces(n, t, ref)
        e = (f[0] - ex[0], f[1] - ex[1])
        out[ref] = {k: {q: norm(vals(dd, m), q) <= 0.01 * norm(vals(e, m), q) for q in ("max", "rms")}
                    for k, m in regs.items()}
    return out


def _prem(p, ref, k, q="max"):
    tp = p.get("time_premise") if p else None
    if not tp:
        return False
    return bool(tp[ref][k][q])


def d4b(nu, t):
    errs = proto_errors(nu, t, "point")
    out = {"values": {}, "magnitude": {}}
    if any(errs.get(n) is None for n in (32, 64, 128)):
        return dict(out, reading="確かめられない（本の欠け）")
    # PR #400 C's important 1: the premise first -- a value whose grids fail the 1 % premise (for its reference) is
    # not read ("時間の誤差が残る"); the stop / in rules apply to the read values only
    read_v, unread = [], []
    for ref in ("point", "average"):
        for a, b in ((32, 64), (64, 128)):
            x, y = errs[a][ref]["band"]["max"], errs[b][ref]["band"]["max"]
            k = "%s|%d-%d" % (ref, a, b)
            ok = _prem(errs[a], ref, "band") and _prem(errs[b], ref, "band")
            out["values"][k] = {"ratio": x / y if y > 0 else math.inf, "time_premise_met": ok}
            (read_v if ok else unread).append(x / y if y > 0 else math.inf)
        for n in (32, 64, 128):
            out["magnitude"]["%s|%d" % (ref, n)] = errs[n][ref]["band"]["max"] / ((1.0 / n) ** 2 * errs[n]["A"])
    out["values_not_read"] = len(unread)
    if any(x <= 2.5 for x in read_v):
        out["reading"] = "成り立たない（止める）"
    elif unread:
        out["reading"] = "確かめられない（時間の誤差が残る）"
    elif all(3.3 <= x <= 4.7 for x in read_v):
        out["reading"] = "予測の内"
    else:
        out["reading"] = "確かめられない"
    out["interior_D5b"] = {"%s|%d-%d" % (ref, a, b): errs[a][ref]["interior"]["max"] / errs[b][ref]["interior"]["max"]
                           for ref in ("point", "average") for a, b in ((32, 64), (64, 128))}
    return out


# --- the current -----------------------------------------------------------------------------------------------------
def _cur_records():
    if not os.path.exists(CUR_RECORDS):
        return {}
    return {r["key"]: r for r in json.load(open(CUR_RECORDS)) if "key" in r}


def _cur_key(case, nu, n, dt):
    return "case=%s|cfl=%s|n=%d|nu=%s" % (case, 4.0 * n * dt, n, nu)


UREF = 2.0 * math.pi / math.sqrt(3.0)      # E-7's largest speed at t = 0 (A(0) = 1; the prototype's speed_ref)


def _nonfinite(r):
    """A diverged current run (PR #400 E's important 1, C / E's minor 1): its errors are not finite (the runner does
    not raise), or, as the prototype's controls.run_job, the error max or the largest speed (advective_cfl_max h / dt)
    exceeds 1e3 x U_ref."""
    errs = r.get("errors", [])
    if any(not (math.isfinite(e.get("max", 0.0)) and math.isfinite(e.get("L2", 0.0))) for e in errs):
        return True
    if any(e.get("max", 0.0) > 1e3 * UREF for e in errs):
        return True
    if r.get("advective_cfl_max") is not None and r.get("dt") and r.get("n"):
        umax = float(r["advective_cfl_max"]) * (1.0 / r["n"]) / r["dt"]
        if not math.isfinite(umax) or umax > 1e3 * UREF:
            return True
    return False


def cur_field(recs, case, nu, n, dt, t):
    r = recs.get(_cur_key(case, nu, n, dt))
    if r is None or r.get("error") or _nonfinite(r) or not r.get("usable", False):
        return None, ("missing" if r is None else ("error" if r.get("error") else
                                                   ("non-finite" if _nonfinite(r) else "not usable")))
    path = os.path.join(CUR_FIELDS, r["key"].replace("|", "_").replace("=", "-") + ".npz")
    if not os.path.exists(path):
        return None, "no field"
    f = np.load(path)["t%g" % t]
    if not np.isfinite(f).all():
        return None, "non-finite"
    return f, "ok"


def cur_extrapolated(recs, case, nu, n, t):
    """15.4: u_ext = u(D/4) - d2 (D = 1/2048), premises 0-2 per region / norm. Returns (field, premises, status)."""
    dts = (1 / 1024, 1 / 2048, 1 / 4096, 1 / 8192)
    fs = []
    for dt in dts:
        f, st = cur_field(recs, case, nu, n, dt, t)
        if f is None:
            return None, None, st
        fs.append(f)
    d0, d1, d2 = fs[0] - fs[1], fs[1] - fs[2], fs[2] - fs[3]
    ext = fs[3] - d2
    regs = cell_regions(n)
    prem = {}
    for ref in ("point", "average"):
        ex = exact_cells(n, t, ref)
        err = (ext[0] - ex[0], ext[1] - ex[1])
        for k, m in regs.items():
            for q in ("max", "rms"):
                a0, a1, a2 = (norm(vals(d, m), q) for d in (d0, d1, d2))
                p0 = math.log2(a0 / a1) if a0 > 0 and a1 > 0 else math.nan
                p1 = math.log2(a1 / a2) if a1 > 0 and a2 > 0 else math.nan
                rem = norm(vals(d1 - 2 * d2, m), q) / 3
                e = norm(vals(err, m), q)
                prem["%s|%s|%s" % (ref, k, q)] = {
                    "p0": p0, "p1": p1, "premise0": bool(abs(p0 - p1) <= 0.2),
                    "premise1": bool(1.7 <= (a1 / a2 if a2 > 0 else math.inf) <= 2.3),
                    "premise2": bool(rem <= 0.01 * e), "error": e}
    return ext, prem, "ok"


def compare(nu, t, recs, w0_line=True):
    """15.3 (2): prototype / current, the 4 ways, per region (max), per grid. ``w0_line``: W0's premise line (15.5:
    if not met, F2b / F3b are not confirmed)."""
    out = {}
    pe = {f: proto_errors(nu, t, f) for f in ("point", "average")}
    for n in (32, 64, 128):
        res = {}
        for force, case in (("point", "box7"), ("average", "box7f")):
            ext, prem, st = cur_extrapolated(recs, case, nu, n, t)
            for ref in ("point", "average"):
                w = "force=%s|ref=%s" % (force, ref)
                p = pe[force].get(n)
                if ext is None or p is None:
                    res[w] = {"status": st if ext is None else "prototype missing"}
                    continue
                ex = exact_cells(n, t, ref)
                err = (ext[0] - ex[0], ext[1] - ex[1])
                regs = cell_regions(n)
                res[w] = {}
                for k, m in regs.items():
                    c = norm(vals(err, m), "max")
                    pr = prem["%s|%s|max" % (ref, k)]
                    ok = pr["premise0"] and pr["premise1"] and pr["premise2"]
                    pp = p[ref][k]["max"]
                    prem_p = _prem(p, ref, k)                 # PR #400 C: never a default True
                    res[w][k] = {"prototype": pp, "current": c, "ratio": pp / c if (ok and prem_p and c > 0) else None,
                                 "current_premises": pr, "prototype_time_premise": prem_p}
        dirs = {}
        regions = sorted(cell_regions(n))                     # PR #400 E's minor 1: every region gets a row
        for k in regions:
            rs = [res[w][k]["ratio"] for w in res if "status" not in res[w] and k in res[w]]
            if not w0_line:
                dirs[k] = "確かめられない（W0 の前提の線）"
            elif len(rs) < 4 or any(r is None for r in rs):
                dirs[k] = "確かめられない（時間の誤差が残る・欠け）"
            elif all(r > 1.1 for r in rs):
                dirs[k] = "この解では、試作の方が大きい"
            elif all(r < 0.9 for r in rs):
                dirs[k] = "この解では、試作の方が小さい"
            else:
                dirs[k] = "表し方に依る（優劣は言えない）"
        out[n] = {"ways": res, "direction": dirs}
    return out


def current_spatial(nu, t, recs):
    out = {}
    for case in ("box7", "box7f"):
        e = {}
        for n in (32, 64, 128):
            ext, prem, st = cur_extrapolated(recs, case, nu, n, t)
            if ext is None:
                e[n] = None
                continue
            regs = cell_regions(n)
            e[n] = {ref: {k: (norm(vals((ext[0] - exact_cells(n, t, ref)[0], ext[1] - exact_cells(n, t, ref)[1]), m),
                                   "max"),
                              all(prem["%s|%s|max" % (ref, k)][x] for x in ("premise0", "premise1", "premise2")))
                          for k, m in regs.items() if k in ("band", "interior")}
                    for ref in ("point", "average")}
        out[case] = {"%s|%s|%d-%d" % (ref, k, a, b): (
            {"ratio": e[a][ref][k][0] / e[b][ref][k][0],
             "time_premises_met": e[a][ref][k][1] and e[b][ref][k][1]}            # PR #400 C's minor 1
            if e[a] and e[b] else None)
            for ref in ("point", "average") for k in ("band", "interior") for a, b in ((32, 64), (64, 128))}
    return out


def read():
    R = K._reading_module()
    recs = json.load(open(v1b.RECORDS)) if os.path.exists(v1b.RECORDS) else {"runs": {}}
    K.RUNS.clear()
    K.RUNS.update(recs["runs"])
    out = {"meta": recs.get("meta"), "errors": {k: r["error"] for k, r in recs["runs"].items() if r.get("error")},
           "prototype_versions": sorted({str(r.get("commit")) for r in recs["runs"].values()})}   # E's minor 2
    w0 = json.load(open(W0)) if os.path.exists(W0) else {}
    out["W0"] = {"table_reproduced": w0.get("table_reproduced"), "premise_line_met": w0.get("premise_line_met")}
    k2 = []
    for nu in NU:
        k2 += time_rows("K2p", nu, R)
    k2_pass = {reg: all(r.get("verdict") == "通る" for r in k2 if r["region"] == reg) for reg in ("band", "interior")}
    out["K2p"] = {"pass": k2_pass, "rows": k2}
    p1 = []
    for nu in NU:
        p1 += time_rows("P1", nu, R)
    out["D1b"] = row_reading([r for r in p1 if r.get("row") == "D1b"], k2_pass["interior"])
    out["D2b"] = row_reading([r for r in p1 if r.get("row") == "D2b"], k2_pass["band"])
    out["P1_rows"] = p1
    out["D4b"] = {"%g|%g" % (nu, t): d4b(nu, t) for nu in NU for t in TIMES}
    crecs = _cur_records()
    out["current_records"] = {"count": len(crecs), "errors": [k for k, r in crecs.items() if r.get("error")],
                              "non_finite": [k for k, r in crecs.items() if not r.get("error") and _nonfinite(r)],
                              "not_usable": [k for k, r in crecs.items() if not r.get("error") and not r.get("usable")],
                              "versions": sorted({str(r.get("commit")) for r in crecs.values()}),
                              "advective_cfl_max": max((r.get("advective_cfl_max", 0) for r in crecs.values()),
                                                       default=None)}
    line = bool(w0.get("premise_line_met"))
    out["F"] = {"%g|%g" % (nu, t): compare(nu, t, crecs, line) for nu in NU for t in TIMES}
    out["C_b"] = {"%g|%g" % (nu, t): current_spatial(nu, t, crecs) for nu in NU for t in TIMES}
    out["conclusion"] = conclusion(out)
    out["conclusion_notes"] = {"current_not_usable": len(out["current_records"]["not_usable"]),
                               "current_versions": out["current_records"]["versions"],
                               "prototype_versions": out["prototype_versions"]}
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    return out


def conclusion(out):
    if not out["W0"].get("table_reproduced"):
        return "確かめられない（W0）"
    if out["errors"]:
        return "成り立たない（止める）：本が発散した・止まった"
    cr = out["current_records"]
    if cr["errors"] or cr.get("non_finite"):              # PR #400 C's important 2 / E's important 1: 15.6's stop (1)
        return "成り立たない（止める）：現行の本が失敗・発散した（%d 本）" % (len(cr["errors"]) + len(cr.get("non_finite", [])))
    d4 = [v["reading"] for v in out["D4b"].values()]
    rows = (out["D1b"]["reading"], out["D2b"]["reading"])
    if any(str(x).startswith("成り立たない") for x in rows + tuple(d4)):
        return "成り立たない（止める）"
    if not all(out["K2p"]["pass"].values()):
        return "確かめられない（K2′）"
    if cr["count"] < 48:                                  # the current's list incomplete: not "成り立つ"
        return "確かめられない（現行の本の欠け：%d / 48）" % cr["count"]
    if all(x == "予測の内" for x in rows) and all(x == "予測の内" for x in d4):
        return "成り立つ"
    return "確かめられない"


if __name__ == "__main__":
    o = read()
    print(json.dumps({k: o[k] for k in ("W0", "D1b", "D2b", "conclusion")}, ensure_ascii=False, indent=1))
