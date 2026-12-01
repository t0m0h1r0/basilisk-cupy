"""#319 V-2 (design/319 section 12, 12.13 / PR #362): the run list, the runner and the reading (12.5) of the two-phase
fixed-MAC prototype. Nothing here changes a requirement value, a prediction or a stop condition.

    python -m prototypes.mac_v2.v2main run [--np 16] [--only PREFIX]   # records docs/figures/mac_v2_main.json
    python -m prototypes.mac_v2.v2main read                             # docs/figures/mac_v2_main_read.json
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import math
import pathlib
import platform
import subprocess
import sys
import time
import warnings

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
RECORDS = os.environ.get("MAC_V2_RECORDS", str(ROOT / "docs" / "figures" / "mac_v2_main.json"))
READ_OUT = str(ROOT / "docs" / "figures" / "mac_v2_main_read.json")
EPS = 2.220446049250313e-16
W4_POS = (0.0, 0.001, 0.01)
W4_RATIO = (100.0, 300.0, 1000.0)
W4_VISC = (55.0, 1.0)
GRIDS = (32, 64)


def _k(*a):
    return "|".join(str(x) for x in a)


def jobs(rows=None):
    """(key, fn, kwargs). design/319 12.3 with the W4 counts of 12.3 / 12.13 (PR #362)."""
    J = []
    for n in GRIDS:
        for tol in (1e-10, 1e-12):
            J.append((_k("W1", n, tol), "w1", dict(n=n, tol=tol)))
    for layer in ("cell", "face"):
        for U in ((1.0, 0.0), (0.0, 1.0), (1.0, 0.37)):
            for visc in (False, True):
                for n in (32, 64, 128):
                    J.append((_k("W2", layer, U, visc, n), "w2", dict(n=n, layer=layer, U=U, viscous=visc)))
    for U in ((1.0, 0.0), (0.0, 1.0), (1.0, 0.37)):
        for visc in (False, True):
            for n in GRIDS:
                for cfl in (0.5, 0.4999):
                    dt = cfl / n / max(abs(U[0]), abs(U[1]))
                    J.append((_k("W2a", U, visc, n, cfl), "w2", dict(n=n, layer="face", U=U, viscous=visc,
                                                                     dt_rule="cfl", cfl=cfl,
                                                                     t_end=max(10.0, 600 * dt), row="W2a")))
    for kind in ("couette", "poiseuille"):
        for ratio in ((1.0, 1.0), (1.0, 55.0), (1000.0, 55.0), (1000.0, 1.0)):
            for pos in ("face", "centre", "0.3h"):
                for n in (16, 32, 64, 128):
                    for shear in ("harmonic_line", "arithmetic_cell"):
                        J.append((_k("W3", kind, ratio, pos, n, shear), "w3",
                                  dict(kind=kind, n=n, ratio=ratio, position=pos, shear=shear)))
    for n in GRIDS:
        for ratio in W4_RATIO:
            for visc in W4_VISC:
                for off in W4_POS:
                    cfg = dict(n=n, ratio=ratio, visc=visc, offset=off)
                    long = ratio == 1000.0 and off == 0.0
                    J.append((_k("W4", 0.098, n, ratio, visc, off), "seeded",
                              dict(cfg=dict(cfg, dtn=0.098), t_end=16.0 if long else 8.0)))
                    for dtn in (0.29, 0.5, 1.0):
                        J.append((_k("W4r", dtn, n, ratio, visc, off), "seeded",
                                  dict(cfg=dict(cfg, dtn=dtn), t_end=8.0, one_seed=True)))
                    if ratio == 1000.0 and off in (0.0, 0.01):
                        for dtn in (0.057, 0.031) + ((0.0098,) if n == 32 else ()):
                            J.append((_k("W4r", dtn, n, ratio, visc, off), "seeded",
                                      dict(cfg=dict(cfg, dtn=dtn), t_end=16.0 if (off == 0.0 and dtn != 0.0098) else 8.0)))
    for n in GRIDS:
        J.append((_k("W4p", 0.098, n), "seeded", dict(cfg=dict(n=n, ratio=1.0, visc=55.0, offset=0.0, dtn=0.098),
                                                         t_end=8.0)))
        for V in (0.1, 0.02):
            for seed in (0.0, 1e-9):
                J.append((_k("W4m", V, n, seed), "w4m", dict(n=n, V=V, seed=seed)))
        J.append((_k("Q2a", n), "seeded", dict(cfg=dict(n=n, ratio=1000.0, visc=55.0, offset=0.0, dtn=0.098,
                                                         kind="couette"), t_end=8.0)))
        J.append((_k("Q2b", n), "seeded", dict(cfg=dict(n=n, ratio=1.0, visc=1.0, offset=0.0, dtn=0.098,
                                                         seed_kind="velocity"), t_end=8.0)))   # PR #365
        for dtn in (0.5, 1.0):
            for form in ("a", "b"):
                J.append((_k("Q3" + form, dtn, n), "seeded",
                          dict(cfg=dict(n=n, ratio=1000.0, visc=55.0, offset=0.0, dtn=dtn,
                                        explicit_force=(form == "b")), t_end=8.0)))
    for n in GRIDS:                                           # 12.6 Q5: the noise level n0 of every W4 configuration
        for ratio in W4_RATIO:
            for visc in W4_VISC:
                for off in W4_POS:
                    J.append((_k("Q5", n, ratio, visc, off), "w4", dict(n=n, ratio=ratio, visc=visc, offset=off,
                                                                        dtn=0.098, t_end=8.0, seed=0.0)))
    if rows:
        J = [j for j in J if j[0].split("|")[0] in rows]
    return J


def run_one(job):
    key, fn, kw = job
    warnings.filterwarnings("ignore")
    t0 = time.time()
    try:
        if fn == "seeded":
            from prototypes.mac_v2.seeded import run_seeded
            r = run_seeded(kw["cfg"], t_end=kw["t_end"], read_t_end=8.0, one_seed=kw.get("one_seed", False))
        elif fn == "w4":
            from prototypes.mac_v2.runs import w4
            r = w4(**kw)
            t = np.array([x[0] for x in r["series"]])
            xu = np.array([x[1] for x in r["series"]])
            r["n0"] = float(xu[t <= kw["t_end"] / 8 + 1e-12].max()) if (t <= kw["t_end"] / 8 + 1e-12).any() else None
        else:
            from prototypes.mac_v2 import runs2
            r = getattr(runs2, fn)(**kw)
    except Exception as exc:  # noqa: BLE001
        import traceback
        r = {"error": repr(exc)[:300], "traceback": traceback.format_exc()[-1500:]}
    r.update(key=key, fn=fn, kw=kw, commit=_commit(), job_seconds=time.time() - t0)
    return r


def _commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        return None


def run(np_=16, only=None):
    import multiprocessing as mp

    done = json.load(open(RECORDS)) if os.path.exists(RECORDS) else {
        "meta": {"commit": _commit(), "python": platform.python_version(), "numpy": np.__version__,
                 "design": "design/319 section 12 (+ 12.13)"}, "runs": {}}
    todo = [j for j in jobs() if j[0] not in done["runs"] and (only is None or j[0].startswith(only))]
    todo.sort(key=lambda j: -_cost(j))
    if only is None:                                          # 12.4: W1 first; the gate decides whether to go on
        w1 = [j for j in todo if j[0].startswith("W1|")]
        rest = [j for j in todo if not j[0].startswith("W1|")]
        if w1:
            _pool(np_, w1, done)
        gate = w1_gate(done["runs"])
        print("W1 gate:", json.dumps(gate, default=_js), flush=True)
        if gate["triggered"] or not gate["complete"]:
            print("W1 gate triggered or incomplete: the remaining runs are NOT started (back to D)", flush=True)
            return
        todo = rest
    elif not only.startswith(("Q", "W1")):                    # W1 alone may run without the gate (C's note)                            # PR #364 E's minor 1: --only (not a control) needs the gate
        gate = w1_gate(done["runs"])
        if gate["triggered"] or not gate["complete"]:
            print("W1 gate triggered or W1 incomplete: --only %s is NOT started" % only, flush=True)
            return
    print("jobs to run: %d (done %d)" % (len(todo), len(done["runs"])), flush=True)
    _pool(np_, todo, done)


def _pool(np_, todo, done):
    import multiprocessing as mp

    with mp.get_context("spawn").Pool(np_) as pool:
        for r in pool.imap_unordered(run_one, todo):
            done["runs"][r["key"]] = r
            with open(RECORDS + ".tmp", "w") as fh:
                json.dump(done, fh, default=_js)
            os.replace(RECORDS + ".tmp", RECORDS)
            print("done %s %s %.0fs" % (r["key"], r.get("error") or r.get("reading") or r.get("blew") or "ok",
                                        r["job_seconds"]), flush=True)


def _js(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.bool_):
        return bool(x)
    return str(x)


def _cost(job):
    key, fn, kw = job
    if fn == "seeded":
        c = kw["cfg"]
        return c["n"] ** 3 / c["dtn"] * kw["t_end"] * (2 if kw.get("one_seed") else 3)
    n = kw.get("n", 32)
    return n ** 3 * 10


# ----------------------------------------------------------------------------------------------------------------------
# reading (design/319 12.4 / 12.5)
STOP = "悪い側の外れ（止める）"
FAIL = "不成立（止める）"
WITHIN = "要件の内"
UNCONF = "確かめられない"


def _status(r):
    if r is None:
        return "missing"
    if r.get("error"):
        return "error"
    return "ok"


def _steps_complete(r):
    """12.6 Q6 (PR #362): the number of recorded points equals the number of steps (no gap in a record). A record
    without the planned number is not complete (PR #364 E's minor 1)."""
    if "steps_planned" not in r or "steps" not in r:
        return False
    return r["steps"] == r["steps_planned"] or bool(r.get("blew"))


def row_w1(runs):
    rs = {k: runs.get(k) for k, fn, kw in jobs(("W1",))}
    out = {"runs": {}}
    for k, r in rs.items():
        if _status(r) != "ok":
            out["runs"][k] = {"status": _status(r)}
            continue
        if not _steps_complete(r):
            out["runs"][k] = {"status": "gap"}
            continue
        out["runs"][k] = {"dev_max": r["dev_max"], "blew": r["blew"], "prediction_10r_eps": r["dev_max"] <= 10 * 1000 * EPS}
    st = [v for v in out["runs"].values()]
    if any(v.get("blew") for v in st):
        out["reading"] = FAIL
    elif any(v.get("status") == "gap" for v in st):
        out["reading"] = UNCONF + "（記録の抜け）"
    elif any(v.get("status") in ("missing", "error") for v in st):
        out["reading"] = UNCONF + "（本の欠け・道具の失敗）"
    elif all(v["dev_max"] <= 1e-8 for v in st):
        out["reading"] = WITHIN
    else:
        out["reading"] = STOP
    return out


def w1_gate(runs):
    """design/319 12.4: W1 "the same behaviour as #247": the max over t in (0.72 T, T] >= 10 x the max over
    [0, 0.72 T], and >= 1e-10, and the tolerance 1e-12 run's value > 1/10 of the 1e-10 run's. Then stop before W2
    and back to D. Per grid; None when the runs are absent."""
    out = {}
    for n in GRIDS:
        a, b = runs.get(_k("W1", n, 1e-10)), runs.get(_k("W1", n, 1e-12))
        if _status(a) != "ok" or _status(b) != "ok" or a.get("blew") or b.get("blew"):
            out[n] = None
            continue

        def late_early(r):
            T = r["T"]
            t = np.array([s[0] for s in r["series"]])
            x = np.array([s[1] for s in r["series"]])
            late = x[t > 0.72 * T].max() if (t > 0.72 * T).any() else 0.0
            early = x[t <= 0.72 * T].max() if (t <= 0.72 * T).any() else 0.0
            return float(late), float(early)
        la, ea = late_early(a)
        lb, _ = late_early(b)
        out[n] = {"late": la, "early": ea, "late_tol12": lb,
                  "same_as_247": bool(la >= 10 * ea and la >= 1e-10 and lb > la / 10)}
    known = [v for v in out.values() if v is not None]
    out["triggered"] = any(v["same_as_247"] for v in known)
    out["complete"] = len(known) == len(GRIDS)
    return out


def _generic(rows_key, check, runs):
    out = {"runs": {}}
    readings = []
    for k, fn, kw in jobs((rows_key,)):
        r = runs.get(k)
        s = _status(r)
        if s != "ok":
            out["runs"][k] = {"status": s}
            readings.append(UNCONF + "（本の欠け・道具の失敗）")
            continue
        if r.get("blew"):
            out["runs"][k] = {"blew": r["blew"]}
            readings.append(FAIL)
            continue
        if not _steps_complete(r):                            # 12.6 Q6: a gap in the records (PR #364 C)
            out["runs"][k] = {"status": "gap"}
            readings.append(UNCONF + "（記録の抜け）")
            continue
        v, d = check(r)
        out["runs"][k] = dict(d, reading=v)
        readings.append(v)
    out["reading"] = _combine(readings)
    return out


def _combine(readings):
    if not readings:
        return UNCONF + "（本の欠け）"
    if any(x.startswith(FAIL) for x in readings):
        return FAIL
    if any(x.startswith(STOP) for x in readings):
        return STOP
    if all(x == WITHIN for x in readings):
        return WITHIN
    return UNCONF


def check_w2(r):
    d = {"dev_max": r["dev_max"], "mass_max": r["mass_max"], "momentum_max": r["momentum_max"], "div_max": r["div_max"]}
    return (WITHIN if r["dev_max"] <= 1e-8 else STOP), d


def grows(series_dev, t_end):
    """design/168 1: 8 intervals' maxima m_k (values below 1e-8 read as 1e-8), g = max_{2<=j<k<=8} m_k / m_j <= 1.5;
    the old reading: the second half's max <= 1.1 x the first half's (both floored the same way)."""
    t = np.array([s[0] for s in series_dev])
    x = np.maximum(np.array([s[1] for s in series_dev]), 1e-8)
    edges = np.linspace(0, t_end, 9)
    m = [float(x[(t > edges[k]) & (t <= edges[k + 1] + 1e-12)].max()) for k in range(8)]
    g = max(m[k] / m[j] for j in range(1, 8) for k in range(j + 1, 8))
    half = x[t > t_end / 2].max() / x[t <= t_end / 2].max()
    return {"m": m, "g": g, "old": float(half)}


def check_w2a(r):
    gr = grows(r["series"], r["t_end"])
    ok = r["dev_max"] <= 1e-8 and gr["g"] <= 1.5 and gr["old"] <= 1.1
    return (WITHIN if ok else STOP), dict(gr, dev_max=r["dev_max"], margin_min=r.get("margin_min"))


def row_w3(runs):
    """Convergence (design/168 1): the errors decrease monotonically N = 16 -> 128 for every time, position and pair
    (main shear form only); all at the rounding level (1e-11) -> converged (rounding)."""
    out = {"groups": {}}
    readings = []
    for kind in ("couette", "poiseuille"):
        for ratio in ((1.0, 1.0), (1.0, 55.0), (1000.0, 55.0), (1000.0, 1.0)):
            for pos in ("face", "centre", "0.3h"):
                rs = [runs.get(_k("W3", kind, ratio, pos, n, "harmonic_line")) for n in (16, 32, 64, 128)]
                key = _k(kind, ratio, pos)
                if any(_status(r) != "ok" for r in rs):
                    readings.append(UNCONF + "（本の欠け・道具の失敗）")
                    out["groups"][key] = {"reading": readings[-1]}
                    continue
                if any(r.get("blew") for r in rs):
                    readings.append(FAIL)
                    out["groups"][key] = {"reading": FAIL}
                    continue
                if not all(_steps_complete(r) for r in rs):
                    readings.append(UNCONF + "（記録の抜け）")
                    out["groups"][key] = {"reading": readings[-1]}
                    continue
                res = {}
                ok = True
                for i, fr in enumerate((0.25, 0.5, 1.0)):
                    for q in ("max", "L2"):
                        e = [r["errors"][i][q] for r in rs]
                        if max(e) <= 1e-11:
                            res["%s|%s" % (fr, q)] = "rounding"
                            continue
                        mono = all(e[k + 1] < e[k] for k in range(3))
                        res["%s|%s" % (fr, q)] = {"errors": e, "monotone": mono,
                                                  "slope": math.log2(e[2] / e[3]) if e[3] > 0 else None}
                        ok = ok and mono
                readings.append(WITHIN if ok else STOP)
                out["groups"][key] = {"reading": readings[-1], "detail": res}
    out["reading"] = _combine(readings)
    return out


def row_w4(runs):
    out = {"runs": {}}
    readings = []
    for k, fn, kw in jobs(("W4",)):
        r = runs.get(k)
        s = _status(r)
        if s != "ok":
            readings.append(UNCONF + "（本の欠け・道具の失敗）")
            out["runs"][k] = {"status": s}
            continue
        v = r.get("reading", "")
        if not r.get("records_complete", False):              # absent: not complete (PR #364 E's minor 1)
            v = UNCONF + "（記録の抜け）"
        mapped = {"伸びない": WITHIN, "伸びる": STOP, "絶対の条件を超える": STOP, "不成立（発散）": FAIL}.get(v, UNCONF)
        readings.append(mapped)
        out["runs"][k] = {"reading_vii": v, "reading": mapped, "n0": r.get("n0")}
    out["reading"] = _combine(readings)
    return out


def row_a(runs):
    """A: the divergence (1e-8) on the stop-row runs; the phase mass (1e-10) on W1, W2, W2a; the total momentum
    (1e-9) on W2, W2a (tolerance 1e-10). Runs of the record rows are not counted (12.3)."""
    div, mass, mom, readings = [], [], [], []
    for row in ("W1", "W2", "W2a", "W3"):
        for k, fn, kw in jobs((row,)):
            r = runs.get(k)
            if row == "W3" and kw.get("shear") != "harmonic_line":
                continue
            if _status(r) != "ok":
                readings.append(UNCONF + "（本の欠け・道具の失敗）")
                continue
            if r.get("div_max") is not None:
                div.append(r["div_max"])
            elif not r.get("blew"):
                readings.append(UNCONF + "（発散の記録が無い）")         # PR #364 E's minor 1
            if row != "W3" and r.get("mass_max") is not None:
                mass.append(r["mass_max"])
            if row in ("W1", "W2", "W2a") and kw.get("tol", 1e-10) == 1e-10:
                mom.append(r["momentum_max"])
    for k, fn, kw in jobs(("W4",)):                           # 12.3: W4's dt N = 0.098, t <= 8 (PR #364 C's important 1)
        r = runs.get(k)
        if _status(r) != "ok":
            continue                                          # read by the W4 row
        parts = [r.get("S0")] + ([r["attempts"][-1].get("S1"), r["attempts"][-1].get("S2")] if r.get("attempts") else [])
        for p in parts:
            if p is None or p.get("blew"):
                continue
            if p.get("div_max_t8") is None:
                readings.append(UNCONF + "（発散の記録が無い）")
            else:
                div.append(p["div_max_t8"])
    out = {"divergence_max": max(div, default=None), "mass_max": max(mass, default=None),
           "momentum_max": max(mom, default=None)}
    for name, val, lim in (("divergence", out["divergence_max"], 1e-8), ("mass", out["mass_max"], 1e-10),
                           ("momentum", out["momentum_max"], 1e-9)):
        if val is not None and val > lim:
            readings.append(STOP)
        out[name] = (STOP if val is not None and val > lim else (WITHIN if val is not None else UNCONF))
    out["reading"] = _combine(readings + [out["divergence"], out["mass"], out["momentum"]])
    return out


def abs_compare(err_proto, err_current):
    """12.6 Q4 / 12.7: the absolute errors of the two methods, each against the exact value of its own
    representation (the prototype's face values, the current's cell values), as error fields first; returns the
    norms and the ratios (prototype / current). Error-free methods give 0."""
    a, b = np.asarray(err_proto, float).ravel(), np.asarray(err_current, float).ravel()
    na = {"max": float(np.abs(a).max()), "L2": float(np.sqrt((a ** 2).mean()))}
    nb = {"max": float(np.abs(b).max()), "L2": float(np.sqrt((b ** 2).mean()))}
    return {"prototype": na, "current": nb,
            "ratio": {q: (na[q] / nb[q] if nb[q] > 0 else (0.0 if na[q] == 0 else math.inf)) for q in na}}


def q_rows(runs):
    """12.6: Q2 ("伸びない"), Q3 ((b) grows or breaks; (a) recorded), Q5 (n0 per W4 configuration)."""
    out = {}
    for k, fn, kw in jobs(("Q2a", "Q2b", "Q3a", "Q3b", "Q5")):
        r = runs.get(k)
        if _status(r) != "ok":
            out[k] = {"status": _status(r)}
            continue
        if k.startswith("Q5"):
            out[k] = {"n0": r.get("n0"), "blew": r.get("blew"), "steps": r.get("steps"),
                      "steps_planned": r.get("steps_planned")}
            continue
        v = r.get("reading")
        if not r.get("records_complete", True):
            v = "確かめられない（記録の抜け）"
        out[k] = {"reading_vii": v, "n0": r.get("n0")}
        if k.startswith("Q2"):
            out[k]["condition_met"] = v == "伸びない"
        elif k.startswith("Q3b"):
            out[k]["condition_met"] = v in ("伸びる", "絶対の条件を超える", "不成立（発散）")
    q2 = [v.get("condition_met") for k, v in out.items() if k.startswith("Q2")]
    q3 = [v.get("condition_met") for k, v in out.items() if k.startswith("Q3b")]
    out["Q2_met"] = bool(q2) and all(q2)
    out["Q3b_met"] = bool(q3) and all(q3)
    return out


def approval(q):
    """12.6: Q1, Q2, Q4, Q6 met and Q3 (b) grows or breaks. Q1 and Q4 are checked here (the reference reading on the
    fixed synthetic series; the comparison tool on zero and d / 2d); Q6 is the test suite (recorded with the run)."""
    from prototypes.mac_v2.seeded import reading_module
    R = reading_module()
    n0 = 1e-11
    s1 = max(1e-12, 100 * n0)
    q1 = all(R.verdict(R.synthetic(sg, s1, 1), R.synthetic(sg, 10 * s1, 2), n0)[0] == w
             for sg, w in ((0.0, "伸びない"), (0.02, "伸びない"), (0.1, "伸びる"), (0.5, "伸びる"), (2.0, "絶対の条件を超える")))
    z = np.zeros(4)
    q4 = abs_compare(z, z)["prototype"]["max"] == 0 and abs(abs_compare(2 * (z + 1e-3), z + 1e-3)["ratio"]["max"] - 2) < 1e-12
    q6 = os.environ.get("MAC_V2_Q6_OK") == "1" or bool(q.get("Q6_tests_passed"))
    met = bool(q1 and q.get("Q2_met") and q.get("Q3b_met") and q4 and q6)
    return {"Q1": q1, "Q2": q.get("Q2_met"), "Q3b": q.get("Q3b_met"), "Q4": q4, "Q6": q6, "met": met}


def read():
    recs = json.load(open(RECORDS))
    runs = recs["runs"]
    out = {"meta": recs.get("meta")}
    out["W1"] = row_w1(runs)
    out["W1_gate"] = w1_gate(runs)
    out["W2"] = _generic("W2", check_w2, runs)
    out["W2a"] = _generic("W2a", check_w2a, runs)
    out["W3"] = row_w3(runs)
    out["W4"] = row_w4(runs)
    out["A"] = row_a(runs)
    stops = {k: out[k]["reading"] for k in ("W1", "W2", "W2a", "W3", "W4", "A")}
    out["Q"] = q_rows(runs)
    approved = approval(out["Q"])                             # 12.5: "成立" needs the method's approval (PR #364 C's 3)
    gate = out["W1_gate"]["triggered"]
    if any(v.startswith((FAIL, STOP)) for v in stops.values()):  # 12.5 first (PR #364 C): the gate never overrides
        verdict = "不成立" + ("（W1 の関門も出た：D に戻す）" if gate else "")
    elif gate:                                                # 12.4: stopped before W2, back to D
        verdict = "確かめられない（W1 の関門：#247 と同じ振る舞い。W2 以降の前に止めて D に戻す）"
    elif all(v == WITHIN for v in stops.values()) and approved["met"]:
        verdict = "成立"
    else:
        verdict = "確かめられない"
    out["V-2"] = {"rows": stops, "verdict": verdict, "approval": approved}
    out["records"] = {k: {kk: vv for kk, vv in r.items() if kk not in ("series", "S0", "attempts", "jumps")}
                      for k, r in runs.items() if k.split("|")[0] in ("W4r", "W4p", "W4m", "Q2a", "Q2b", "Q3a", "Q3b")}
    with open(READ_OUT, "w") as fh:
        json.dump(out, fh, indent=1, default=_js)
    return out


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "read"
    if what == "run":
        a = sys.argv
        run(int(a[a.index("--np") + 1]) if "--np" in a else 16, a[a.index("--only") + 1] if "--only" in a else None)
    elif what == "count":
        from collections import Counter
        J = jobs()
        print(len(J), Counter(j[0].split("|")[0] for j in J))
    else:
        print(json.dumps(read()["V-2"], ensure_ascii=False, indent=1))
