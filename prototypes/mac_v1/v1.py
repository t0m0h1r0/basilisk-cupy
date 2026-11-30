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
FLOOR_V1 = {"tol": ("V1", "V1t13"), "round": [("V1", "V1_r1"), ("V1", "V1_r2")]}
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
            if not (np.isfinite(un).all() and np.isfinite(vn).all()):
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
    out["C4_D4"] = spatial(recs["runs"])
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


def a_rows(runs):
    div = max((r.get("divergence_max") or 0.0) for r in runs.values() if not r.get("error"))
    p0 = math.hypot(1.0, 0.37)                            # the periodic flows' total momentum / area (the boost)
    mom = [(k, r["momentum_change"] / p0) for k, r in runs.items() if r.get("momentum_change") is not None]
    return {"A1_divergence_max_over_uref": div, "A1_within_1e-9": div <= 1e-9,
            "A2_momentum_change_max": max(m for _, m in mom) if mom else None,
            "A2_within_1e-12": (max(m for _, m in mom) <= 1e-12) if mom else None}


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
                    if r is None or ref is None or r.get("error") or ref.get("error"):
                        out[key] = {"reading": "確かめられない（本の欠け）" if not (r or {}).get("error") and not
                                    (ref or {}).get("error") else "不成立（発散）"}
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
            if None not in e:
                out["C4|mix|nu=%g|t=%g" % (nu, t)] = {q: e[0]["all"][q] / e[1]["all"][q] for q in ("L2", "max")}
    for t in (0.125, 0.25, 0.5):
        e = [errs("C4tg", "T", "tg", 0.0, n, 1 / 8192, t) for n in (64, 128)]
        if None not in e:
            out["C4|tg|nu=0|t=%g" % t] = {q: e[0]["all"][q] / e[1]["all"][q] for q in ("L2", "max")}
    for nu in K.NU[("a", "D")]:
        for t in K.CONF["D"]["times"]:
            e = [errs("V1", "D", "box", nu, n, 1 / 16384, t) for n in (64, 128)]
            if None not in e:
                out["D4|nu=%g|t=%g" % (nu, t)] = {"band_max": e[0]["band"]["max"] / e[1]["band"]["max"],
                                                    "interior_max": e[0]["interior"]["max"] / e[1]["interior"]["max"]}
    _ = Grid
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
