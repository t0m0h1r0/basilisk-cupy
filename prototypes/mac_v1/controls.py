"""#319 V-1: the controls K1-K5 of design/319 section 11.6 (fixed before the measurement; main 31e4d22) on the fixed-MAC
prototype. A's implementation choices (D confirmed them on #319): K2 / K4 on the linear problem of K1a; K2 also for
K1b (explicit Euler with advection); the noise floor = the max and the region RMS of the difference between the same
run at the tolerances 1e-12 and 1e-13 (x the reference speed); initial values / exact faces from the stream function;
the force at the face centres (K1a uses the same force with the advection off: its absolute error is not read).

    python -m prototypes.mac_v1.controls run [--np 8] [--only PREFIX]   # fields -> FIELDS, records -> RECORDS
    python -m prototypes.mac_v1.controls read                            # -> docs/figures/mac_v1_controls_read.json

Run lists (design/319 10.3a, 11.6):
  C  (mix, periodic):  N = 64, 128; dt = 1/512 ... 1/8192 (5); t = 0.125, 0.25, 0.5
  D  (box, E-6):       N = 64, 128; dt = 1/1024 ... 1/16384 (5); t = 0.5, 1     (D' : N = 32, 64; 1/512 ... 1/8192)
  K1a sdirk2 no advection (C: nu 0.01, 0.05; D: 0.05, 0.18); K2a backward Euler (same); K3a eps 0.001, 0.003, 0.01,
  0.03; K4 split (D only); K1b Heun with advection (C: nu 0, 0.005; D: 0.01); K2b explicit Euler; K3b eps;
  K5: K1a and K1b again at the tolerance 1e-13.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import importlib.util
import json
import math
import pathlib
import platform
import subprocess
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
FIELDS = os.environ.get("MAC_V1_FIELDS", str(ROOT / "docs" / "figures" / "mac_v1_fields"))
RECORDS = str(ROOT / "docs" / "figures" / "mac_v1_controls.json")
READ_OUT = str(ROOT / "docs" / "figures" / "mac_v1_controls_read.json")
EPS = (0.001, 0.003, 0.01, 0.03)
CONF = {
    "C": dict(flow="mix", grids=(64, 128), dts=tuple(1.0 / 2 ** k for k in range(9, 14)), times=(0.125, 0.25, 0.5)),
    "D": dict(flow="box", grids=(64, 128), dts=tuple(1.0 / 2 ** k for k in range(10, 15)), times=(0.5, 1.0)),
    "Dp": dict(flow="box", grids=(32, 64), dts=tuple(1.0 / 2 ** k for k in range(9, 14)), times=(0.5, 1.0)),
}
NU = {("a", "C"): (0.01, 0.05), ("a", "D"): (0.05, 0.18), ("b", "C"): (0.0, 0.005), ("b", "D"): (0.01,)}


def groups(confs=("C", "D")):
    """(control, conf, nu, scheme kwargs, tol) of every group (a group = the 5 dt x 2 grids of one setting)."""
    out = []
    for c in confs:
        cc = "D" if c == "Dp" else c
        for nu in NU[("a", cc)]:
            out.append(("K1a", c, nu, dict(scheme="sdirk2", advect=False), 1e-12))
            out.append(("K5a", c, nu, dict(scheme="sdirk2", advect=False), 1e-13))
            out.append(("K2a", c, nu, dict(scheme="be", advect=False), 1e-12))
            for e in EPS:
                out.append(("K3a|%g" % e, c, nu, dict(scheme="sdirk2", advect=False, eps=e), 1e-12))
            if cc == "D":
                out.append(("K4", c, nu, dict(scheme="sdirk2", advect=False, split=True), 1e-12))
        for nu in NU[("b", cc)]:
            out.append(("K1b", c, nu, dict(scheme="heun", advect=True), 1e-12))
            out.append(("K5b", c, nu, dict(scheme="heun", advect=True), 1e-13))
            out.append(("K2b", c, nu, dict(scheme="euler", advect=True), 1e-12))
            for e in EPS:
                out.append(("K3b|%g" % e, c, nu, dict(scheme="heun", advect=True, eps=e), 1e-12))
    return out


def key(control, conf, nu, n, dt):
    return "%s|%s|nu=%g|n=%d|dt=1/%d" % (control, conf, nu, n, round(1 / dt))


def jobs(confs=("C", "D")):
    J = []
    for control, c, nu, kw, tol in groups(confs):
        cf = CONF[c]
        for n in cf["grids"]:
            for dt in cf["dts"]:
                J.append(dict(key=key(control, c, nu, n, dt), conf=c, flow=cf["flow"], nu=nu, n=n, dt=dt,
                              times=cf["times"], tol=tol, kw=kw))
    J.sort(key=lambda j: -(j["n"] ** 3) / j["dt"])                    # the long ones first
    return J


def run_job(j):
    from prototypes.mac_v1.flows import Flow
    from prototypes.mac_v1.mac import Grid, Integrator

    t0 = time.time()
    stale = _path(j["key"])
    if os.path.exists(stale):                         # PR #352 E's critical 2: a failed rerun never leaves old fields
        os.remove(stale)
    g = Grid(j["n"], j["flow"] == "mix")
    fl = Flow(j["flow"], g, j["nu"])
    uref = fl.speed_ref()
    I = Integrator(g, j["nu"], fl.force, tol=j["tol"] * uref, **j["kw"])
    u, v = fl.velocity(0.0)
    dt = j["dt"]
    fields, divmax, mom = {}, 0.0, []
    P0 = (float(u.sum()), float(v.sum()))
    tmax = max(j["times"])
    steps = int(round(tmax / dt))
    stops = {int(round(t / dt)): t for t in j["times"]}
    try:
        for s in range(steps):
            u, v = I.step(u, v, s * dt, dt)
            if not (np.isfinite(u).all() and np.isfinite(v).all()) or max(np.abs(u).max(), np.abs(v).max()) > 1e3 * uref:
                return dict(j, kw=j["kw"], error="diverged at step %d" % (s + 1), seconds=time.time() - t0)
            divmax = max(divmax, g.h * float(np.abs(g.div(u, v)).max()))
            if s + 1 in stops:
                fields["u_t%g" % stops[s + 1]], fields["v_t%g" % stops[s + 1]] = u.copy(), v.copy()
                if g.periodic:
                    mom.append(max(abs(float(u.sum()) - P0[0]), abs(float(v.sum()) - P0[1])) * g.h ** 2)
    except RuntimeError as exc:
        return dict(j, error=repr(exc)[:200], seconds=time.time() - t0)
    os.makedirs(FIELDS, exist_ok=True)
    np.savez_compressed(_path(j["key"]), key=np.array(j["key"]), tol=np.array(j["tol"]), **fields)
    it = I.stage.iterations
    return dict(j, uref=uref, divergence_max=divmax / uref, momentum_change=max(mom) if mom else None,
                stage_iterations_max=max(it) if it else 0, stage_iterations_mean=float(np.mean(it)) if it else 0.0,
                stage_solves=len(it), seconds=time.time() - t0, steps=steps)


def _meta():
    def git(*a):
        try:
            return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        except OSError:
            return None
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--", "prototypes")),
            "python": platform.python_version(), "numpy": np.__version__,
            "design": "design/319 sections 10.3a, 11.6 (main 31e4d22)"}


def run(np_=8, only=None, confs=("C", "D")):
    import multiprocessing as mp

    done = json.load(open(RECORDS)) if os.path.exists(RECORDS) else {"meta": _meta(), "runs": {}}
    todo = [j for j in jobs(confs) if j["key"] not in done["runs"] and (only is None or j["key"].startswith(only))]
    print("jobs to run: %d (done %d)" % (len(todo), len(done["runs"])), flush=True)
    with mp.get_context("spawn").Pool(np_) as pool:
        for r in pool.imap_unordered(run_job, todo):
            done["runs"][r["key"]] = r
            with open(RECORDS + ".tmp", "w") as fh:
                json.dump(done, fh, indent=1, default=float)
            os.replace(RECORDS + ".tmp", RECORDS)
            print("done %s %s %.0fs" % (r["key"], r.get("error") or "div %.1e it %s" % (
                r["divergence_max"], r["stage_iterations_max"]), r["seconds"]), flush=True)


# ----------------------------------------------------------------------------------------------------------------------
# reading (design/319 10.6, 11.2, 11.2a, 11.6), with the reference functions of design/checks/319_v1_reading.py
def _reading_module():
    spec = importlib.util.spec_from_file_location("v1_reading", ROOT / "design" / "checks" / "319_v1_reading.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _path(k):
    return os.path.join(FIELDS, k.replace("|", "_").replace("/", "-") + ".npz")


RUNS = {}                                             # the records (set by read): a field is read only for a finished run


def status_of(k):
    """'ok' (a finished run in the records), 'diverged' (its record has an error), or 'missing' (no record)."""
    r = RUNS.get(k)
    if r is None:
        return "missing"
    return "diverged" if r.get("error") else "ok"


def load(k, t):
    """The fields of a finished run (PR #352 E's critical 2: never a file without a finished record, never a file
    written for another key)."""
    if status_of(k) != "ok":
        return None
    path = _path(k)
    if not os.path.exists(path):
        return None
    z = np.load(path)
    if "key" in z.files and str(z["key"]) != k:
        return None
    return z["u_t%g" % t], z["v_t%g" % t]


def region_masks(flow, n):
    """Boolean masks on the unknown faces: 'all' (periodic), or 'band' (within 2 cells of a wall) and 'interior'
    (at least 0.125 from the walls) for the box (design/319 10.3a). The wall faces are excluded."""
    h = 1.0 / n
    if flow == "mix":
        return {"all": (np.ones((n, n), bool), np.ones((n, n), bool))}
    xu, yu = np.meshgrid(np.arange(n + 1) * h, (np.arange(n) + 0.5) * h, indexing="ij")
    xv, yv = np.meshgrid((np.arange(n) + 0.5) * h, np.arange(n + 1) * h, indexing="ij")
    du = np.minimum(np.minimum(xu, 1 - xu), np.minimum(yu, 1 - yu))
    dv = np.minimum(np.minimum(xv, 1 - xv), np.minimum(yv, 1 - yv))
    wu = np.zeros_like(du, bool)
    wu[0, :] = wu[-1, :] = True
    wv = np.zeros_like(dv, bool)
    wv[:, 0] = wv[:, -1] = True
    return {"band": ((du <= 2 * h + 1e-12) & ~wu, (dv <= 2 * h + 1e-12) & ~wv),
            "interior": ((du >= 0.125 - 1e-12) & ~wu, (dv >= 0.125 - 1e-12) & ~wv)}


def _vals(f, m):
    return np.concatenate([f[0][m[0]], f[1][m[1]]])


def norm(x, kind):
    return float(np.abs(x).max()) if kind == "max" else float(np.sqrt((x ** 2).mean()))


def read_group(control, c, nu, floor_control, R):
    """The verdict of one group per (grid, time, region, norm), with the noise floor from the tolerance pair.
    ``floor_control``: (the 1e-12 control, its 1e-13 rerun), e.g. ("K1a", "K5a"): the floor of the same setting
    (configuration, nu, grid, dt), used for every control of that setting (design/319 11.6 K5)."""
    cf = CONF[c]
    flow, dts = cf["flow"], cf["dts"]
    out = {}
    for n in cf["grids"]:
        masks = region_masks(flow, n)
        for t in cf["times"]:
            sts = [status_of(key(control, c, nu, n, dt)) for dt in dts]
            fs = [load(key(control, c, nu, n, dt), t) for dt in dts]
            f12 = [load(key(floor_control[0], c, nu, n, dt), t) for dt in dts] if floor_control else [None] * len(dts)
            fl = [load(key(floor_control[1], c, nu, n, dt), t) for dt in dts] if floor_control else [None] * len(dts)
            for reg, m in masks.items():
                if any(f is None for f in fs):           # 10.6: diverged -> fails (stops); absent -> not confirmed
                    out[(n, t, reg)] = {"missing": "diverged" if "diverged" in sts else "missing"}
                    continue
                d = [_vals(fs[k], m) - _vals(fs[k + 1], m) for k in range(4)]
                fl_ok = all(f is not None for f in fl) and all(f is not None for f in f12)
                floor = {}
                if fl_ok:
                    diffs = [_vals(f12[k], m) - _vals(fl[k], m) for k in range(5)]
                    floor = {q: max(norm(x, q) for x in diffs) for q in ("max", "rms")}
                phi_c = R.fit_fields3(d[0:3], dts[2])        # C's minor: dt3 = the smallest dt of the triple
                phi_f = R.fit_fields3(d[1:4], dts[3])
                out[(n, t, reg)] = {"d": {q: [norm(x, q) for x in d] for q in ("max", "rms")}, "floor": floor,
                                    "phi3_coarse": phi_c, "phi3_fine": phi_f, "phi_rule": R.phi_rule(phi_c, phi_f)}
    return out


def verdicts(control, c, nu, floor_control, R):
    """design/319 10.6 + 11.2 per (grid, time, region, norm). Returns a list of rows."""
    cf = CONF[c]
    raw = read_group(control, c, nu, floor_control, R)
    rows = []
    n1, n2 = cf["grids"]
    for t in cf["times"]:
        for reg in region_masks(cf["flow"], n1):
            a, b = raw[(n1, t, reg)], raw[(n2, t, reg)]
            if a.get("missing") or b.get("missing"):
                st = "diverged" if "diverged" in (a.get("missing"), b.get("missing")) else "missing"
                rows.append(dict(control=control, conf=c, nu=nu, t=t, region=reg, status=st, verdict=st))
                continue
            for q in ("max", "rms"):
                qs = [x / y if y > 0 else math.inf for x, y in zip(a["d"][q], b["d"][q])]
                for n, g in ((n1, a), (n2, b)):
                    dd = g["d"][q]
                    rs = [dd[k] / dd[k + 1] if dd[k + 1] > 0 else math.inf for k in range(3)]
                    fl = g["floor"].get(q)
                    flmax = g["floor"].get("max")
                    no_floor = floor_control is not None and fl is None   # PR #352 E's critical 1
                    rq_readable = not no_floor and (fl is None or min(dd) >= 30 * fl)
                    phi_readable = not no_floor and (flmax is None or g["d"]["max"][3] >= 300 * flmax)
                    base = R.verdict(rs, qs)
                    if no_floor:
                        v = "読めない（床が測れない）"
                    elif not rq_readable:                  # 10.6: r <= 2.5 stops only when the floor x 30 holds
                        v = "読めない（r・q：床の 30 倍未満）"
                    elif min(rs) <= 2.5:
                        v = "止める"
                    elif phi_readable and g["phi_rule"] == "止める":
                        v = "止める"
                    elif base == "予測の内" and phi_readable and g["phi_rule"] == "通す":
                        v = "予測の内"
                    elif base == "予測の内" and not phi_readable:
                        v = "読めない（φ3：床の 300 倍未満）"
                    else:
                        v = "確かめられない"
                    rows.append(dict(control=control, conf=c, nu=nu, n=n, t=t, region=reg, norm=q, r=rs, q=qs,
                                     phi3_coarse=g["phi3_coarse"], phi3_fine=g["phi3_fine"], phi_rule=g["phi_rule"],
                                     rq_verdict=base, floor=fl, floor_max=flmax, d=dd, verdict=v))
    return rows


def read():
    R = _reading_module()
    recs = json.load(open(RECORDS)) if os.path.exists(RECORDS) else {"runs": {}}
    RUNS.clear()
    RUNS.update(recs["runs"])
    errors = {k: r["error"] for k, r in recs["runs"].items() if r.get("error")}
    confs = [c for c in CONF if any(k.split("|")[1] == c for k in recs["runs"])]
    allrows = []
    for control, c, nu, kw, tol in groups(confs):
        if control.startswith("K5"):
            continue
        fc = ("K1a", "K5a") if control.startswith(("K1a", "K2a", "K3a", "K4")) else ("K1b", "K5b")
        allrows += verdicts(control, c, nu, fc, R)
    summary = judge(allrows, confs)
    summary.update(k5(allrows))
    out = {"meta": recs.get("meta"), "errors": errors, "summary": summary, "rows": allrows,
           "costs": {k: {x: r.get(x) for x in ("stage_iterations_max", "stage_iterations_mean", "seconds", "steps",
                                                 "divergence_max", "momentum_change")} for k, r in recs["runs"].items()}}
    with open(READ_OUT, "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    return out


def judge(rows, confs):
    """design/319 11.6: the approval conditions, per control and configuration."""
    from collections import Counter, defaultdict

    by = defaultdict(list)
    for r in rows:
        by[(r["control"], r["conf"])].append(r)
    res = {}
    for (control, c), rs0 in sorted(by.items()):
        cnt = Counter(r.get("verdict", r.get("status")) for r in rs0)
        base = control.split("|")[0]
        sts = {r.get("status") for r in rs0}
        if "diverged" in sts or "missing" in sts:                          # 10.6: a diverged / absent run: not met
            res["%s|%s" % (control, c)] = {"counts": dict(cnt), "condition_met": False,
                                           "note": "rows %s (a run diverged or is absent)" % sorted(
                                               x for x in sts if x in ("diverged", "missing"))}
            continue
        # 10.6: the unreadable rows (floor) are left out when they are at most 1/4 of a region's rows
        if any(r.get("verdict") == "読めない（床が測れない）" for r in rs0):  # E's re-review minor 1: an absent floor
            res["%s|%s" % (control, c)] = {"counts": dict(cnt), "condition_met": False,  # run is not left out by 1/4
                                           "note": "the floor could not be measured for some rows"}
            continue
        rs, too_many = [], []
        for reg in sorted({r["region"] for r in rs0}):
            rr = [r for r in rs0 if r["region"] == reg]
            bad = [r for r in rr if str(r.get("verdict", "")).startswith("読めない")]
            if len(bad) > len(rr) / 4:
                too_many.append(reg)
            rs += [r for r in rr if r not in bad]
        if too_many:
            res["%s|%s" % (control, c)] = {"counts": dict(cnt), "condition_met": False,
                                           "note": "unreadable rows above 1/4 in %s" % too_many}
            continue
        if base in ("K1a", "K1b"):
            ok = all(r.get("verdict") == "予測の内" for r in rs)
        elif base in ("K2a", "K2b", "K4"):
            ok = all(r.get("verdict") == "止める" for r in rs)
        else:
            e = float(control.split("|")[1])
            if e >= 0.01:
                ok = all(r.get("verdict") == "止める" for r in rs)
            elif e >= 0.003:
                ok = not any(r.get("verdict") == "予測の内" for r in rs)
            else:
                ok = None                                                     # eps = 0.001: recorded only
        res["%s|%s" % (control, c)] = {"counts": dict(cnt), "condition_met": ok}
    return res


def k5(rows):
    """design/319 11.6 K5 for the controls that have a floor run (K1a, K1b): per (configuration, nu, grid, time,
    region), the max-norm row's 4th difference against 300 x the floor (max); met when at most 1/4 fall short.
    A setting whose floor could not be measured (a run absent / diverged) is reported, never counted as met."""
    from collections import defaultdict

    by = defaultdict(list)
    for r in rows:
        if r["control"] in ("K1a", "K1b") and r.get("norm", "max") == "max":
            by[(r["control"], r["conf"])].append(r)
    out = {}
    for (control, c), rs in sorted(by.items()):
        if any(r.get("status") in ("diverged", "missing") or r.get("floor_max") is None for r in rs):
            out["K5|%s|%s" % (control, c)] = {"condition_met": False, "note": "floor not measured for every group"}
            continue
        short = [(r["nu"], r["n"], r["t"], r["region"], r["d"][3] / r["floor_max"] if r["floor_max"] else math.inf)
                 for r in rs if r["d"][3] < 300 * r["floor_max"]]
        # 11.2a: the floor is read per row and region (D1 interior, D2 band): the 1/4 per region (E's minor 2)
        per = {reg: (sum(1 for x in short if x[3] == reg), sum(1 for r in rs if r["region"] == reg))
               for reg in sorted({r["region"] for r in rs})}
        out["K5|%s|%s" % (control, c)] = {"groups": len(rs), "below_300x": short, "per_region": per,
                                          "condition_met": all(a <= b / 4 for a, b in per.values())}
    return out


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "read"
    if what == "run":
        a = sys.argv
        npr = int(a[a.index("--np") + 1]) if "--np" in a else 8
        only = a[a.index("--only") + 1] if "--only" in a else None
        confs = tuple(a[a.index("--confs") + 1].split(",")) if "--confs" in a else ("C", "D")
        run(npr, only, confs)
    else:
        o = read()
        for k, v in o["summary"].items():
            print(k, v)
        print("errors:", len(o["errors"]))
