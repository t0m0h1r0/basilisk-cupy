"""#319 V-1 (design/319 section 10, with the floors of 11.11; predictions, readings and stop conditions fixed before the
measurement): the fixed-MAC single-phase prototype against its predictions. Nothing here changes a threshold.

    python -m prototypes.mac_v1.v1 run [--np 14]      # records docs/figures/mac_v1_main.json, fields MAC_V1_FIELDS
    python -m prototypes.mac_v1.v1 read               # docs/figures/mac_v1_main_read.json (+ the conclusion of 10.6)

Runs (design/319 10.3a; the S1 scheme of 10.2: predictor -> one transport -> coupled SDIRK2):
  C1/C2  mix (periodic), nu 0.01, 0.05, N 64, 128, dt 1/512 ... 1/8192, t 0.125, 0.25, 0.5
  D1/D2  E-6 box, nu 0.05, 0.18, N 64, 128, dt 1/1024 ... 1/16384, t 0.5, 1 (D1 interior, D2 band)
         each time-order setting also at the tolerance 1e-13 and with the rounding factors 1 +- 2^-50 (11.11: the floor
         = max(tolerance floor, rounding floor))
  D3     the same box with each stage by one pass carrying the pressure force (record only)
  B1/B2  the lid-driven box of #233 (lid 16 x^2 (1 - x)^2), N 32, 64, nu 0.1, 4.0, dt = c h / U (U = 1),
         c = 0.5, 0.25, 0.125, 0.0625, 1/64; coupled (B1) and one pass carrying the pressure (B2); to the steady state
         (max|u^{n+1} - u^n| / dt <= 1e-9 U) or t = 2 / nu ("not reached")
  C4     spatial order at the smallest dt: mix (from C1) and Taylor-Green nu = 0 (N 64, 128, dt 1/8192, t 0.5)
  D4     the band's spatial order at the smallest dt (from D)
  A1/A2  every run: the projected divergence, the periodic total momentum
  E1     the coupled stage's preconditioned iterations to a 1e-8 relative residual (stiffness 0.1 ... 100, N 32 ... 128)
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import math
import sys
import time

import numpy as np

from prototypes.mac_v1 import controls as K

RECORDS = str(K.ROOT / "docs" / "figures" / "mac_v1_main.json")
READ_OUT = str(K.ROOT / "docs" / "figures" / "mac_v1_main_read.json")
S1 = dict(scheme="sdirk2", advect=True)
FLOOR_V1 = {"tol": [("V1", "V1t13"), ("K1a", "K5a")],            # design/319 10.13: the main runs' own floor and the
            "round": [("V1", "V1_r1"), ("V1", "V1_r2"),               # same setting's K1a floor, the larger
                      ("K1a", "K1a_r1"), ("K1a", "K1a_r2")]}
LID_C = (0.5, 0.25, 0.125, 0.0625, 1.0 / 64)
LID_NU = (0.1, 4.0)
LID_N = (32, 64)


def groups():
    out = []
    for c in ("C", "D"):
        for nu in K.NU[("a", c)]:
            out.append(("V1", c, nu, dict(S1), 1e-12))
            out.append(("V1t13", c, nu, dict(S1), 1e-13))
            out.append(("V1_r1", c, nu, dict(S1, scale=1 + K.ETA), 1e-12))
            out.append(("V1_r2", c, nu, dict(S1, scale=1 - K.ETA), 1e-12))
            if c == "D":
                out.append(("D3", c, nu, dict(S1, split="carry"), 1e-12))
    return out


def jobs():
    J = []
    for control, c, nu, kw, tol in groups():
        cf = K.CONF[c]
        for n in cf["grids"]:
            for dt in cf["dts"]:
                J.append(dict(key=K.key(control, c, nu, n, dt), conf=c, flow=cf["flow"], nu=nu, n=n, dt=dt,
                              times=cf["times"], tol=tol, kw=kw))
    for n in (64, 128):                                                   # C4: Taylor-Green, nu = 0
        J.append(dict(key=K.key("C4tg", "T", 0.0, n, 1 / 8192), conf="T", flow="tg", nu=0.0, n=n, dt=1 / 8192,
                      times=(0.125, 0.25, 0.5), tol=1e-12, kw=dict(S1)))
    for n in LID_N:
        for nu in LID_NU:
            for c in LID_C:
                for split in (False, "carry"):
                    J.append(dict(key="%s|lid|nu=%g|n=%d|c=%g" % ("B2" if split else "B1", nu, n, c), lid=True,
                                  flow="lid", nu=nu, n=n, dt=c / n, c=c, tol=1e-10, kw=dict(S1, split=split)))
    J.sort(key=lambda j: -(j["n"] ** 3) / j["dt"] * (20 if j.get("lid") else 1))
    return J


def run_lid(j):
    """B1/B2: the lid-driven box to the steady state (design/319 10.3a)."""
    from prototypes.mac_v1.flows import Flow, lid_profile
    from prototypes.mac_v1.mac import Grid, Integrator

    t0 = time.time()
    stale = K._path(j["key"])
    if os.path.exists(stale):
        os.remove(stale)
    g = Grid(j["n"], False, lid=lid_profile(j["n"]))
    fl = Flow("lid", g, j["nu"])
    kw = dict(j["kw"])
    I = Integrator(g, j["nu"], fl.force, tol=j["tol"] * 1.0, **kw)
    u, v = g.zeros()
    dt, t, t_max = j["dt"], 0.0, 2.0 / j["nu"]
    steps, change, divmax = 0, math.inf, 0.0
    try:
        while t < t_max - 1e-12:
            un, vn = I.step(u, v, t, dt)
            if not (np.isfinite(un).all() and np.isfinite(vn).all()) or max(np.abs(un).max(), np.abs(vn).max()) > 1e3:
                # PR #356 C's minor 3: a finite blow-up (1e3 x the lid speed 1) is a divergence too
                return dict(j, error="diverged at step %d" % (steps + 1), seconds=time.time() - t0)
            change = max(np.abs(un - u).max(), np.abs(vn - v).max()) / dt
            u, v = un, vn
            steps += 1
            t = steps * dt
            divmax = max(divmax, g.h * float(np.abs(g.div(u, v)).max()))
            if change <= 1e-9:
                break
    except RuntimeError as exc:
        return dict(j, error=repr(exc)[:200], seconds=time.time() - t0)
    np.savez_compressed(stale, key=np.array(j["key"]), tol=np.array(j["tol"]), u_steady=u, v_steady=v)
    it = I.stage.iterations
    return dict(j, steady=bool(change <= 1e-9), t=t, steps=steps, change=change, divergence_max=divmax,
                stage_iterations_max=max(it) if it else 0, stage_iterations_mean=float(np.mean(it)) if it else 0.0,
                seconds=time.time() - t0, commit=K.COMMIT)


def run_any(j):
    return run_lid(j) if j.get("lid") else K.run_job(j)


def run(np_=14):
    import multiprocessing as mp

    done = json.load(open(RECORDS)) if os.path.exists(RECORDS) else {"meta": K._meta(), "runs": {}}
    done["meta"]["design"] = "design/319 section 10 (+ 11.11 floors)"
    todo = [j for j in jobs() if j["key"] not in done["runs"]]
    print("jobs to run: %d (done %d)" % (len(todo), len(done["runs"])), flush=True)
    with mp.get_context("spawn").Pool(np_) as pool:
        for r in pool.imap_unordered(run_any, todo):
            done["runs"][r["key"]] = r
            with open(RECORDS + ".tmp", "w") as fh:
                json.dump(done, fh, indent=1, default=float)
            os.replace(RECORDS + ".tmp", RECORDS)
            print("done %s %s %.0fs" % (r["key"], r.get("error") or "ok", r["seconds"]), flush=True)


# ----------------------------------------------------------------------------------------------------------------------
# E1: the coupled stage's iterations (design/319 10.4 E1)
def e1(stiff=(0.1, 1.0, 10.0, 100.0), grids=(32, 64, 128), nu=1.0, seed=0):
    from prototypes.mac_v1.mac import Grid, StageSolver

    out = []
    rng = np.random.default_rng(seed)
    for n in grids:
        g = Grid(n, False)
        for k in stiff:
            tau = k * g.h ** 2 / nu
            S = StageSolver(g, nu, tol=0.0, maxit=200)
            ru, rv = g.zeros()
            ru[1:-1, :] = rng.standard_normal(ru[1:-1, :].shape)
            rv[:, 1:-1] = rng.standard_normal(rv[:, 1:-1].shape)
            fu, fv = g.zeros()
            # count the iterations until h max|D U| <= 1e-8 x its value at the start (the residual of -S p = -D u0)
            u0, v0 = S._Ainv(ru / tau, rv / tau, tau)
            r0 = g.h * float(np.abs(g.div(u0, v0)).max())
            S.tol = 1e-8 * r0
            try:
                S.solve(ru, rv, fu, fv, tau)
                it = S.iterations[-1]
            except RuntimeError:
                it = None                                 # not within 200 iterations
            out.append({"n": n, "stiffness": k, "iterations": it})
    return out


# ----------------------------------------------------------------------------------------------------------------------
def _exact(flow, n, nu, t):
    from prototypes.mac_v1.flows import Flow
    from prototypes.mac_v1.mac import Grid

    g = Grid(n, flow in ("mix", "tg"))
    return Flow(flow, g, nu).velocity(t)


def _err(f, e, masks):
    out = {}
    for reg, m in masks.items():
        x = K._vals(f, m) - K._vals(e, m)
        out[reg] = {"max": float(np.abs(x).max()), "L2": float(np.sqrt((x ** 2).mean()))}
    return out


def read():
    R = K._reading_module()
    recs = json.load(open(RECORDS))
    K.RUNS.clear()
    if os.path.exists(K.RECORDS):                          # the controls' records (the K1a floor of each setting)
        K.RUNS.update(json.load(open(K.RECORDS))["runs"])
    K.RUNS.update(recs["runs"])
    errors = {k: r["error"] for k, r in recs["runs"].items() if r.get("error")}
    rows = []
    for c in ("C", "D"):
        for nu in K.NU[("a", c)]:
            rows += K.verdicts("V1", c, nu, FLOOR_V1, R)
            rows += K.verdicts("D3", c, nu, FLOOR_V1, R) if c == "D" else []
    for r in rows:                                                        # the design's row names
        r["row"] = {"all": "C1", "interior": "D1", "band": "D2"}[r["region"]] if r["control"] == "V1" else "D3"
    out = {"meta": recs.get("meta"), "errors": errors, "rows": rows}
    out["conclusion"] = conclusion([r for r in rows if r["control"] == "V1"], recs["runs"])
    out["A"] = a_rows(recs["runs"])
    out["B"] = b_rows(recs["runs"])
    out["B1_row"] = b1_row(out["B"])
    out["V-1"] = overall(out["conclusion"], out["A"], out["B1_row"])
    out["C4_D4"] = spatial(recs["runs"])
    out["E1"] = e1_reading(e1())
    out["F"] = f_rows(recs["runs"])
    out["F_same_points"] = f_rows_same(recs["runs"])
    out["absolute_errors"] = absolute(recs["runs"])
    with open(READ_OUT, "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    return out


def conclusion(rows, runs):
    """design/319 10.6 for the stop rows C1, D1, D2 (C2 is the phi3 rule inside each row's reading)."""
    from collections import Counter

    res = {}
    for row in ("C1", "D1", "D2"):
        rs = [r for r in rows if r["row"] == row]
        cnt = Counter(r["verdict"] for r in rs)
        if not rs:                                        # PR #356 E: no rows is never "予測の内"
            res[row] = {"counts": {}, "reading": "確かめられない（本の欠け）"}
            continue
        if any(r["verdict"] == "diverged" for r in rs):
            res[row] = {"counts": dict(cnt), "reading": "不成立（止める）：本が発散した"}
            continue
        if any(r["verdict"] == "止める" for r in rs):
            res[row] = {"counts": dict(cnt), "reading": "悪い側の外れ（止める）"}
            continue
        if any(r["verdict"] == "missing" for r in rs):
            res[row] = {"counts": dict(cnt), "reading": "確かめられない（本の欠け）"}
            continue
        bad = [r for r in rs if r["verdict"].startswith("読めない")]
        floorless = [r for r in bad if r["verdict"] == "読めない（床が測れない）"]
        kept = [r for r in bad if not str(r.get("verdict_tolerance_floor", "")).startswith("読めない")
                and r.get("verdict_tolerance_floor") != "予測の内"]
        if floorless or kept or len(bad) > len(rs) / 4:
            res[row] = {"counts": dict(cnt), "reading": "確かめられない（床：読めない組が 1/4 を超える、床が測れない、"
                                                         "または (4c)）"}
            continue
        others = [r for r in rs if r not in bad and r["verdict"] != "予測の内"]
        res[row] = {"counts": dict(cnt), "reading": "予測の内" if not others else "確かめられない",
                    "unreadable_left_out": len(bad)}
    return res


def _status(r):
    if r is None:
        return "missing"
    return "diverged" if r.get("error") else "ok"


def a_rows(runs, planned=None, a2i=None):
    """A1 (every run: the projected divergence / U_ref <= 1e-9) and A2 (every periodic run: the total momentum change
    / the initial total momentum <= 1e-12, every step), against the planned list (PR #356: an absent run -> not
    confirmed, a diverged run -> fails)."""
    planned = [j["key"] for j in jobs()] if planned is None else planned
    st = {k: _status(runs.get(k)) for k in planned}
    # design/319 10.13 (D on PR #356): the values of every finished run are read; the divergence / absence of the
    # record-only runs (B2, D3: one pass carrying the pressure) are recorded and back to D, not counted in V-1
    record_only = lambda k: k.split("|")[0] in ("B2", "D3")          # noqa: E731
    out = {"planned": len(planned),
           "missing": sorted(k for k, v in st.items() if v == "missing" and not record_only(k)),
           "diverged": sorted(k for k, v in st.items() if v == "diverged" and not record_only(k)),
           "record_only_missing_or_diverged": sorted(k for k, v in st.items() if v != "ok" and record_only(k))}
    st_main = {k: v for k, v in st.items() if not record_only(k)}
    ok = [runs[k] for k, v in st.items() if v == "ok"]
    div = max(((r.get("divergence_max") or 0.0) for r in ok), default=None)
    out["A1_divergence_max_over_uref"] = div
    if out["diverged"]:
        out["A1"] = "不成立（止める）：本が発散した"
    elif div is not None and div > 1e-9:
        out["A1"] = "悪い側の外れ（止める）"
    elif out["missing"] or div is None:
        out["A1"] = "確かめられない（本の欠け）"
    else:
        out["A1"] = "予測の内"
    # A2 (design/319 10.13): A2-i operators, A2-ii every step against 1e-12 + n_H N eps, A2-iii dt independence
    periodic = [k for k in planned if k.split("|")[1] in ("C", "T")]
    pst = {k: st_main[k] for k in periodic if k in st_main}
    a2ii = {k: runs[k].get("a2_ii_ratio_max") for k, v in pst.items() if v == "ok"}
    out["A2_ii_ratio_max"] = max((x for x in a2ii.values() if x is not None), default=None)
    out["A2_ii_missing_record"] = sorted(k for k, x in a2ii.items() if x is None)
    out["A2_iii"] = a2_iii(runs)
    out["A2_i"] = a2_i_reading(a2i if a2i is not None else a2_i())
    if any(v == "diverged" for v in pst.values()):
        out["A2"] = "不成立（止める）：本が発散した"
    elif out["A2_i"]["over"] or (out["A2_ii_ratio_max"] is not None and out["A2_ii_ratio_max"] > 1.0):
        out["A2"] = "悪い側の外れ（止める）"
    elif any(v == "missing" for v in pst.values()) or out["A2_ii_missing_record"] or not a2ii:
        out["A2"] = "確かめられない（本の欠け）"
    elif not out["A2_i"]["rows"]:
        out["A2"] = "確かめられない（A2-i を流していない）"
    elif out["A2_iii"]["ratio_max"] is not None and out["A2_iii"]["ratio_max"] > 3.0:
        out["A2"] = "確かめられない（A2-iii）"
    else:
        out["A2"] = "予測の内"
    return out


def a2_iii(runs):
    """10.13 A2-iii: per (nu, grid) of C1, the per-solve change delta(last) / n_H(last) over the 5 dt: max / min <= 3."""
    out = {}
    for nu in K.NU[("a", "C")]:
        for n in K.CONF["C"]["grids"]:
            v = []
            for dt in K.CONF["C"]["dts"]:
                r = runs.get(K.key("V1", "C", nu, n, dt)) or {}
                if r.get("helmholtz_solves") and r.get("a2_delta_final") is not None:
                    v.append(r["a2_delta_final"] / r["helmholtz_solves"])
            dl = [(runs.get(K.key("V1", "C", nu, n, dt)) or {}).get("a2_delta_final") for dt in K.CONF["C"]["dts"]]
            if len(v) == 5 and all(x is not None and x > 1e-12 for x in dl):
                out["nu=%g|n=%d" % (nu, n)] = max(v) / min(v)
            else:                                         # 10.13: not applied (dt incomplete or delta at rounding)
                out["nu=%g|n=%d" % (nu, n)] = "not applied"
    vals = [x for x in out.values() if x != "not applied"]
    return {"per_setting": out, "ratio_max": max(vals) if vals else None}


def a2_i(grids=(64, 128), samples=10, seed=1):
    """design/319 10.13 A2-i (second edition, the table): one application of each operator to random fields of size 1
    on the periodic grid; the change of the mean (per component) against N eps x the max |.| of the field it is
    divided by: (a) G p / output, (b) L u / output, (c) the transport of a random field carried by a projected random
    field / output, (d) the exact projection / the input velocity, (e) the Helmholtz solve with a = 1/(gamma dt),
    dt = 1/512, 1/8192, c = nu = 0.01, 0.05 / the right-hand side."""
    from prototypes.mac_v1.mac import GAMMA, Grid

    rng = np.random.default_rng(seed)
    out = []

    def rand(g):
        u, v = g.zeros()
        u[...] = rng.uniform(-1, 1, u.shape)
        v[...] = rng.uniform(-1, 1, v.shape)
        return u, v

    def mean2(a, b):
        return max(abs(float(a.mean())), abs(float(b.mean())))

    def max2(a, b):
        return max(float(np.abs(a).max()), float(np.abs(b).max()))

    for n in grids:
        g = Grid(n, True)
        for _ in range(samples):
            items = {}
            p = rng.uniform(-1, 1, (n, n))
            gu, gv = g.grad(p)
            items["a_grad"] = (mean2(gu, gv), max2(gu, gv))
            u, v = rand(g)
            lu, lv = g.lap(u, v)
            items["b_lap"] = (mean2(lu, lv), max2(lu, lv))
            cu, cv, _ = g.project(*rand(g))
            u, v = rand(g)
            au, av = g.advect(u, v, cu, cv)
            items["c_advect"] = (mean2(au, av), max2(au, av))
            u, v = rand(g)
            pu, pv, _ = g.project(u, v)
            items["d_project"] = (max(abs(float(pu.mean() - u.mean())), abs(float(pv.mean() - v.mean()))), max2(u, v))
            for dt in (1 / 512, 1 / 8192):
                for nu in (0.01, 0.05):
                    a = 1.0 / (GAMMA * dt)
                    bu, bv = rand(g)
                    xu, xv = g.helmholtz(bu, bv, a, nu)
                    items["e_helmholtz|dt=1/%d|nu=%g" % (round(1 / dt), nu)] = (
                        max(abs(a * float(xu.mean()) - float(bu.mean())), abs(a * float(xv.mean()) - float(bv.mean()))),
                        max2(bu, bv))
            for k, (d, m) in items.items():
                out.append({"n": n, "item": k, "mean_change": float(d), "field_max": float(m),
                            "bound": n * K.EPS_M * float(m)})
    return out


def a2_i_reading(rows):
    over = [r for r in rows if r["mean_change"] > r["bound"]]
    return {"rows": rows, "over": over,
            "worst_ratio": max((r["mean_change"] / r["bound"] for r in rows if r["bound"] > 0), default=None)}


def b_rows(runs):
    """B1/B2: the steady field of each c against the c = 1/64 field (mean and max of the face differences / U)."""
    out = {}
    for b in ("B1", "B2"):
        for n in LID_N:
            for nu in LID_NU:
                ref_k = "%s|lid|nu=%g|n=%d|c=%g" % (b, nu, n, 1.0 / 64)
                ref = runs.get(ref_k)
                for c in LID_C[:-1]:
                    k = "%s|lid|nu=%g|n=%d|c=%g" % (b, nu, n, c)
                    r = runs.get(k)
                    key = "%s|nu=%g|n=%d|c=%g" % (b, nu, n, c)
                    if (r or {}).get("error") or (ref or {}).get("error"):
                        out[key] = {"reading": "不成立（発散）"}
                        continue
                    if r is None or ref is None:
                        out[key] = {"reading": "確かめられない（本の欠け）"}
                        continue
                    if not (r.get("steady") and ref.get("steady")):
                        out[key] = {"reading": "確かめられない（定常に未到達）", "t": r.get("t")}
                        continue
                    a, z = np.load(K._path(k)), np.load(K._path(ref_k))
                    du = np.concatenate([(a["u_steady"] - z["u_steady"])[1:-1].ravel(),
                                         (a["v_steady"] - z["v_steady"])[:, 1:-1].ravel()])
                    m, x = float(np.abs(du).mean()), float(np.abs(du).max())
                    out[key] = {"mean": m, "max": x, "steady_t": r["t"],
                                "reading": ("予測の内" if max(m, x) <= 1e-7 else "悪い側の外れ") if b == "B1" else
                                ("予測の内" if max(m, x) <= 1e-7 else "外れ（記録して D に戻す）")}
    return out


def b1_row(b):
    """The B1 stop row from the per-(nu, n, c) readings (10.6): diverged -> fails, any outside -> worse side,
    any not confirmed -> not confirmed, else within."""
    vals = [v["reading"] for k, v in b.items() if k.startswith("B1|")]
    if not vals:
        return "確かめられない（本の欠け）"
    if any(x.startswith("不成立") for x in vals):
        return "不成立（止める）：本が発散した"
    if any(x.startswith("悪い側") for x in vals):
        return "悪い側の外れ（止める）"
    if any(x.startswith("確かめられない") for x in vals):
        return "確かめられない"
    return "予測の内"


def overall(concl, a, b1):
    """design/319 10.6: the conclusion of V-1 from the stop rows A1, A2, B1, C1 (C2 inside), D1, D2."""
    readings = {"A1": a["A1"], "A2": a["A2"], "B1": b1, **{k: v["reading"] for k, v in concl.items()}}
    if any(v.startswith(("不成立", "悪い側")) for v in readings.values()):
        verdict = "不成立（止める）"
    elif all(v == "予測の内" for v in readings.values()):
        verdict = "成立"
    else:
        verdict = "確かめられない"
    return {"rows": readings, "V-1": verdict}


def spatial(runs):
    """C4 (mix, tg: L2 and max over the periodic grid) and D4 (the band max) at the smallest dt: e(N) / e(2N)."""
    out = {}
    from prototypes.mac_v1.mac import Grid

    def errs(control, c, flow, nu, n, dt, t):
        k = K.key(control, c, nu, n, dt)
        f = K.load(k, t)
        if f is None:
            return None
        return _err(f, _exact(flow, n, nu, t), K.region_masks("mix" if flow in ("mix", "tg") else "box", n))

    for nu in K.NU[("a", "C")]:
        for t in K.CONF["C"]["times"]:
            e = [errs("V1", "C", "mix", nu, n, 1 / 8192, t) for n in (64, 128)]
            out["C4|mix|nu=%g|t=%g" % (nu, t)] = _c4(e)
    for t in (0.125, 0.25, 0.5):
        e = [errs("C4tg", "T", "tg", 0.0, n, 1 / 8192, t) for n in (64, 128)]
        out["C4|tg|nu=0|t=%g" % t] = _c4(e)
    for nu in K.NU[("a", "D")]:
        for t in K.CONF["D"]["times"]:
            e = [errs("V1", "D", "box", nu, n, 1 / 16384, t) for n in (64, 128)]
            if None in e:
                out["D4|nu=%g|t=%g" % (nu, t)] = {"reading": "確かめられない（本の欠け）"}
                continue
            bm = e[0]["band"]["max"] / e[1]["band"]["max"]
            out["D4|nu=%g|t=%g" % (nu, t)] = {"band_max": bm,
                                                "interior_max": e[0]["interior"]["max"] / e[1]["interior"]["max"],
                                                "reading": "予測の内" if 3.3 <= bm <= 4.7 else
                                                "外れ（記録して D に戻す）"}
    _ = Grid
    return out


def _c4(e):
    """C4 (10.4): the error ratio N -> 2N at the smallest dt, L2 within 3.5-4.5 and max within 3.3-4.7."""
    if None in e:
        return {"reading": "確かめられない（本の欠け）"}
    r = {q: e[0]["all"][q] / e[1]["all"][q] for q in ("L2", "max")}
    ok = 3.5 <= r["L2"] <= 4.5 and 3.3 <= r["max"] <= 4.7
    return dict(r, reading="予測の内" if ok else "外れ（記録して D に戻す）")


E1_NOTE = ("E1 was run once before the review (PR #356: A's declaration) while checking the tool; the run in read() "
           "is the same computation")


def e1_reading(rows):
    """E1 (10.4): at most 25 iterations, and not varying by more than 1.5 times over the stiffness and the grids."""
    its = [r["iterations"] for r in rows]
    if any(x is None for x in its):
        return {"rows": rows, "reading": "外れ（200 回までに届かない組がある：記録して D に戻す）", "note": E1_NOTE}
    within = max(its) <= 25 and max(its) <= 1.5 * min(its)
    return {"rows": rows, "max": max(its), "min": min(its), "ratio": max(its) / min(its), "note": E1_NOTE,
            "reading": "予測の内" if within else "外れ（記録して D に戻す）"}


# F1 / F2 (10.5): the current discretisation + S1 records of note 141 (cases.r0t_v1_b: V1-1b mix, V1-4b box) at the
# same flow, nu, grid, dt and time; fixed before the main measurement (PR #356 C's note). Errors per component on both
# sides (the current: cell values against the exact cell averages; the prototype: face values against the exact face
# values): max and RMS. F1: the periodic whole-domain L2; F2: the box interior (>= 0.125 from the walls) max.
F_PAIRS = ([("mix", nu, 64, dt, t) for nu in (0.01, 0.05) for dt in (1 / 512, 1 / 1024) for t in (0.125, 0.25, 0.5)]
           + [("mix", nu, 128, dt, t) for nu in (0.01, 0.05) for dt in (1 / 512, 1 / 1024, 1 / 2048)
              for t in (0.125, 0.25, 0.5)]
           + [("box", nu, n, dt, t) for nu in (0.05, 0.18) for n in (64, 128) for dt in (1 / 1024, 1 / 2048, 1 / 4096)
              for t in (0.5, 1.0)])
CURRENT_FIELDS = os.environ.get("R0T_V1_B_FIELDS", "")


def current_error(flow, nu, n, dt, t):
    """The current discretisation's error per component (max, RMS) from the saved fields of cases.r0t_v1_b."""
    cfl = dt * (4 if flow == "box" else 2) * n
    name = "case-%s_cfl-%s_n-%d_nu-%s.npz" % (flow, repr(cfl) if cfl != int(cfl) else cfl, n, nu)
    path = os.path.join(CURRENT_FIELDS, name)
    if not os.path.exists(path):
        return None
    f = np.load(path)["t%g" % t]
    if flow == "box":
        from cases.r0_box_exact import cell_averages
        ue, ve = cell_averages(n, t)
        c = (np.arange(n) + 0.5) / n
        X, Y = np.meshgrid(c, c, indexing="ij")
        m = np.minimum(np.minimum(X, 1 - X), np.minimum(Y, 1 - Y)) >= 0.125
    else:
        from cases.r0p1_unsteady_viscous import BOOST, exact_cells
        ue, ve = exact_cells("mix", n, t, nu, BOOST)
        m = np.ones((n, n), bool)
    x = np.concatenate([(f[0] - ue)[m], (f[1] - ve)[m]])
    import hashlib
    with open(path, "rb") as fh:                          # PR #356 C's note: the version of the current field
        sha = hashlib.sha256(fh.read()).hexdigest()
    return {"max": float(np.abs(x).max()), "L2": float(np.sqrt((x ** 2).mean())), "file": name, "sha256": sha}


def f_rows(runs):
    out = {}
    for flow, nu, n, dt, t in F_PAIRS:
        c = "C" if flow == "mix" else "D"
        k = K.key("V1", c, nu, n, dt)
        key = "%s|nu=%g|n=%d|dt=1/%d|t=%g" % (flow, nu, n, round(1 / dt), t)
        f = K.load(k, t)
        cur = current_error(flow, nu, n, dt, t)
        if f is None or cur is None:
            out[key] = {"reading": "確かめられない（本か現行の場の欠け）"}
            continue
        mine = _err(f, _exact(flow, n, nu, t), K.region_masks(flow, n))["all" if flow == "mix" else "interior"]
        q = "L2" if flow == "mix" else "max"
        ratio = mine[q] / cur[q]
        out[key] = {"prototype": mine, "current": cur, "ratio": ratio, "row": "F1" if flow == "mix" else "F2",
                    "reading": "予測の内" if 0.7 <= ratio <= 1.1 else
                    ("悪い側の外れ（記録して D に戻す）" if ratio > 1.1 else "良い側の外れ（記録。利点に数えない）")}
    return out


def absolute(runs):
    """The absolute errors against the exact face values (10.5: F1, F2), every V1 run and sample time."""
    out = {}
    for c, flow in (("C", "mix"), ("D", "box")):
        cf = K.CONF[c]
        for nu in K.NU[("a", c)]:
            for n in cf["grids"]:
                for dt in cf["dts"]:
                    for t in cf["times"]:
                        k = K.key("V1", c, nu, n, dt)
                        f = K.load(k, t)
                        if f is None:
                            continue
                        out["%s|t=%g" % (k, t)] = _err(f, _exact(flow, n, nu, t), K.region_masks(flow, n))
    return out



# ----------------------------------------------------------------------------------------------------------------------
# F1 / F2 at the same points (#319, B's decision for V-2; F's assignment; PR #359 C's important 1): each method's ERROR
# FIELD is made first against the exact values of its own representation (the prototype: face values against the
# exact face values; the current: cell values against the exact cell averages), and the two error fields are mapped
# to one common set of points (an error-free method gives 0 there):
#   "cell": the prototype's face errors averaged to the cell centres (two faces per cell, per component); the
#           current's cell errors as they are.
#   "face": the current's cell errors averaged to the faces (two cells beside each face; the wall faces left out);
#           the prototype's face errors as they are.
# The regions as in F: periodic whole domain (F1, L2); box interior >= 0.125 from the walls (F2, max).
def _current_field(flow, nu, n, dt, t):
    cfl = dt * (4 if flow == "box" else 2) * n
    name = "case-%s_cfl-%s_n-%d_nu-%s.npz" % (flow, repr(cfl) if cfl != int(cfl) else cfl, n, nu)
    path = os.path.join(CURRENT_FIELDS, name)
    if not os.path.exists(path):
        return None, name
    return np.load(path)["t%g" % t], name


def _exact_cells(flow, nu, n, t):
    if flow == "box":
        from cases.r0_box_exact import cell_averages
        return cell_averages(n, t)
    from cases.r0p1_unsteady_viscous import BOOST, exact_cells
    return exact_cells("mix", n, t, nu, BOOST)


def same_point_errors(flow, nu, n, dt, t):
    """{"cell": {"prototype", "current", "ratio_L2", "ratio_max"}, "face": {...}} of the mapped error fields."""
    c = "C" if flow == "mix" else "D"
    f = K.load(K.key("V1", c, nu, n, dt), t)
    cur, name = _current_field(flow, nu, n, dt, t)
    if f is None or cur is None:
        return None
    h = 1.0 / n
    xc = (np.arange(n) + 0.5) * h
    X, Y = np.meshgrid(xc, xc, indexing="ij")
    interior = (np.minimum(np.minimum(X, 1 - X), np.minimum(Y, 1 - Y)) >= 0.125) if flow == "box" else \
        np.ones((n, n), bool)
    eu_f, ev_f = _exact(flow, n, nu, t)
    epu, epv = f[0] - eu_f, f[1] - ev_f                               # the prototype's error field (faces)
    ecu_c, ecv_c = _exact_cells(flow, nu, n, t)
    ecu, ecv = cur[0] - ecu_c, cur[1] - ecv_c                         # the current's error field (cells)

    def st(x):
        return {"max": float(np.abs(x).max()), "L2": float(np.sqrt((x ** 2).mean()))}
    out = {"current_file": name}
    if flow == "mix":
        pcu, pcv = 0.5 * (epu + np.roll(epu, -1, 0)), 0.5 * (epv + np.roll(epv, -1, 1))
    else:
        pcu, pcv = 0.5 * (epu[:-1, :] + epu[1:, :]), 0.5 * (epv[:, :-1] + epv[:, 1:])
    cp = st(np.concatenate([pcu[interior], pcv[interior]]))
    cc = st(np.concatenate([ecu[interior], ecv[interior]]))
    out["cell"] = {"prototype": cp, "current": cc, "ratio_L2": cp["L2"] / cc["L2"] if cc["L2"] else math.inf,
                   "ratio_max": cp["max"] / cc["max"] if cc["max"] else math.inf}
    if flow == "mix":
        cfu, cfv = 0.5 * (ecu + np.roll(ecu, 1, 0)), 0.5 * (ecv + np.roll(ecv, 1, 1))
    else:
        cfu, cfv = np.zeros((n + 1, n)), np.zeros((n, n + 1))
        cfu[1:-1, :] = 0.5 * (ecu[:-1, :] + ecu[1:, :])
        cfv[:, 1:-1] = 0.5 * (ecv[:, :-1] + ecv[:, 1:])
    m = K.region_masks(flow, n)["all" if flow == "mix" else "interior"]
    fp, fc = st(K._vals((epu, epv), m)), st(K._vals((cfu, cfv), m))
    out["face"] = {"prototype": fp, "current": fc, "ratio_L2": fp["L2"] / fc["L2"] if fc["L2"] else math.inf,
                   "ratio_max": fp["max"] / fc["max"] if fc["max"] else math.inf}
    return out


def f_rows_same(runs):
    out = {}
    for flow, nu, n, dt, t in F_PAIRS:
        key = "%s|nu=%g|n=%d|dt=1/%d|t=%g" % (flow, nu, n, round(1 / dt), t)
        r = same_point_errors(flow, nu, n, dt, t)
        if r is None:
            out[key] = {"reading": "確かめられない（本か現行の場の欠け）"}
            continue
        q = "ratio_L2" if flow == "mix" else "ratio_max"
        r["row"] = "F1" if flow == "mix" else "F2"
        for where in ("cell", "face"):
            x = r[where][q]
            r[where]["reading"] = ("予測の内" if 0.7 <= x <= 1.1 else
                                   ("悪い側の外れ" if x > 1.1 else "良い側の外れ"))
        out[key] = r
    return out


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "read"
    if what == "run":
        a = sys.argv
        run(int(a[a.index("--np") + 1]) if "--np" in a else 14)
    elif what == "e1":
        print(json.dumps(e1(), indent=1))
    else:
        o = read()
        print(json.dumps(o["conclusion"], ensure_ascii=False, indent=1))
        print(json.dumps(o["A"], indent=1))
