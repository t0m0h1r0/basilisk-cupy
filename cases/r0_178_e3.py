"""#178 E-3 (design/178_hydrostatic_heights.md, sections 5.2 and 9.4): the fixed form A-1 + B-1 (cases.r0_178_e2.
fixed_form) must not break the existing results (condition 3). The face density is smooth (F, 2026-11-29).

  E3-0  the first single check (A-1 + B-1 together with surface tension is unverified): the audit's static flat
        interface (audit/d238: x periodic, slip walls, y_i = 1/2 + 0.3 h, sigma = 1, reduced gravity 10, density
        ratio 1000, N = 32, one sliver f = 1e-20 one cell above the interface), the library's TwoPhase as conserving
        and as the r0 configuration (D1 + D2 limited). Prediction (fixed before the run): with A-1 + B-1, max |u| <=
        1e-8 over every step to t = 1; without the sliver, the run is bit-identical to the library's.

  E3-1  R6, R7 (5 centres, with the spread runs) and R9 of the evaluation entry (cases.r0_eval) with the configuration
        r0+a1b1, judged "not worse" than r0 before the fix (the v3 baseline's r0 runs, not run again). No prediction
        (design/178 section 9.4): a row that is worse is recorded as B-1 failing condition 3 and goes back to B.

  E3-2  the free stream (A1: notes 117 / 118 shapes, the phase mass) and the theta = 0 hydrostatic (R5: walls at 90
        degrees) with r0+a1b1, against the v3 r0 runs: no potential (A1) -> bit-identical; R5 recorded (design/178
        section 4: "unverified, seen in E-3"). E3-drops: a drop cut by a wall at 120 degrees and a drop of R = 1.2 h,
        library against A-1 + B-1: recorded with the number of slivers (no prediction: surface tension rows).

    python -m cases.r0_178_e3 E3-0      # docs/figures/r0_178_e3_0.json
    python -m cases.r0_178_e3 E3-1      # docs/figures/r0_178_e3_rows.json (resumable)
    python -m cases.r0_178_e3 E3-1-judge docs/figures/r0_178_e3_rows.json <v3 r0 JSON>
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np


def flat_static(fixed, sliver, conf="conserving", n=32, t_end=1.0, gravity=True, tension=True):
    import warnings

    warnings.filterwarnings("ignore")
    from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
    from basilisk_cupy.backend import to_numpy
    from basilisk_cupy.boundary import Neumann, Periodic
    from basilisk_cupy.interface.two_phase import TwoPhase
    from basilisk_cupy.time.basilisk_centered import CenteredNS
    from cases.r0_178_e2 import fixed_form

    h = 1.0 / n
    t0 = time.time()
    with fixed_form(a1=fixed, b1=fixed):
        grid = CartesianGrid((n, n))
        ns = CenteredNS(grid, periodic=(0,), uf_normal={"bottom": 0.0, "top": 0.0}, tolerance=1e-12)
        bc = BoundaryConditions()
        for side in (0, 1):
            bc.set((0, side), Periodic())
            bc.set((1, side), Neumann(0.0))
        yi = 0.5 + 0.3 * h
        f0 = np.tile(np.clip((yi - np.arange(n) * h) / h, 0.0, 1.0), (n, 1))
        if sliver:
            f0[n // 2, int(yi / h) + 1] = 1e-20
        kw = dict(conserving_consistent=True, conserving_slope_limit=3.0) if conf == "r0" else {}
        tp = TwoPhase(ns, CellField.from_interior(grid, f0.copy(), bc), rho1=1.0, rho2=1e-3, conserving=True, **kw)
        if tension:
            tp.add_surface_tension(1.0)
        if gravity:
            tp.add_reduced_gravity(G=(0.0, -10.0), Z=(0.0, 0.0))
        ns.DT = 0.5 * h
        ns.start(events=[t_end])
        series = []
        while ns.clock.t < t_end - 1e-12:
            ns.step()
            series.append(float(max(np.abs(to_numpy(c.interior)).max() for c in ns.u.components)))
    u = np.stack([to_numpy(c.interior) for c in ns.u.components])
    return {"fixed": fixed, "sliver": sliver, "conf": conf, "n": n, "gravity": gravity, "tension": tension,
            "steps": len(series), "umax": max(series), "u_step1": series[0], "u_end": series[-1],
            "series": series, "u": u.tolist(), "f_end": to_numpy(tp.f.interior).tolist(), "seconds": time.time() - t0}


def e30():
    out = []
    for conf in ("conserving", "r0"):
        for sliver in (True, False):
            for fixed in (False, True):
                r = flat_static(fixed, sliver, conf)
                out.append(r)
                print(conf, "sliver" if sliver else "clean", "A-1+B-1" if fixed else "library",
                      "max|u| %.2e (step 1 %.2e, end %.2e, %d steps)" % (r["umax"], r["u_step1"], r["u_end"],
                                                                       r["steps"]), flush=True)
    for conf in ("conserving", "r0"):
        a, b = [r for r in out if r["conf"] == conf and not r["sliver"]]
        same = np.array_equal(np.array(a["u"]), np.array(b["u"])) and np.array_equal(np.array(a["f_end"]),
                                                                                       np.array(b["f_end"]))
        print(conf, "no sliver: A-1+B-1 bit-identical to the library:", same, flush=True)
    return out


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "E3-0"
    if which == "E3-0":
        out = e30()
        with open(os.path.join("docs", "figures", "r0_178_e3_0.json"), "w") as fh:
            json.dump(out, fh, default=float)
    elif which == "E3-1":
        e3_run(procs=int(os.environ.get("NP", "8")))
    elif which == "E3-2":
        e3_small_run(procs=int(os.environ.get("NP", "8")))
    elif which == "E3-drops":
        e3_drops()
    elif which == "E3-2-compare":
        rows = e3_small_compare(sys.argv[2], sys.argv[3])
        with open(os.path.join("docs", "figures", "r0_178_e3_small_compared.json"), "w") as fh:
            json.dump(rows, fh, indent=1, default=float)
        for k, v in rows.items():
            print(k, v)
    elif which == "E3-1-judge":
        doc = e3_judge(sys.argv[2], sys.argv[3], out=os.path.join("docs", "figures", "r0_178_e3_rows_judged.json"))
        for r, v in doc["rows"].items():
            print(r, v.get("status"))



# --- E3-1: R6, R7 (with its spread runs) and R9 with A-1 + B-1, "not worse" than the r0 configuration before the fix ---
E3_ROWS = ("R6", "R7", "R9")


def e3_run(out=os.path.join("docs", "figures", "r0_178_e3_rows.json"), procs=8):
    """The rows' runs with the configuration r0+a1b1 (the evaluation entry, resumable)."""
    import cases.r0_eval as ev

    ev.CMP_OVERRIDE = []                                 # only this configuration's runs (r0's come from v3)
    try:
        return ev.evaluate(ev.config("r0+a1b1"), list(E3_ROWS), procs=procs, out=out)
    finally:
        ev.CMP_OVERRIDE = None


def e3_judge(fixed_json, before_json, out=None):
    """The rows judged with r0+a1b1 against r0 (the v3 baseline's runs, not run again): "not worse" as in
    design/168 (the worst of the positions, with the spreads)."""
    import cases.r0_eval as ev

    fx, bf = json.load(open(fixed_json)), json.load(open(before_json))
    res = dict(bf["runs"])
    res.update(fx["runs"])
    ev.CMP_OVERRIDE = [ev.config("r0")]
    try:
        rows = ev.judge_rows(ev.config("r0+a1b1"), list(E3_ROWS), res, False)
    finally:
        ev.CMP_OVERRIDE = None
    doc = {"fixed": fixed_json, "before": before_json, "rows": rows,
           "meta": {"fixed": fx.get("meta"), "before": bf.get("meta")}}
    if out:
        with open(out, "w") as fh:
            json.dump(doc, fh, indent=1, default=float)
    return doc


# --- E3-2: the other rows of condition 3 (small) ------------------------------------------------------------------------
E3_SMALL_ROWS = ("A1", "R5")    # free stream (notes 117 / 118 shapes, phase mass), theta = 0 hydrostatic (90 degrees)


def e3_small_run(out=os.path.join("docs", "figures", "r0_178_e3_small.json"), procs=8):
    import cases.r0_eval as ev

    ev.CMP_OVERRIDE = []
    try:
        return ev.evaluate(ev.config("r0+a1b1"), list(E3_SMALL_ROWS), procs=procs, out=out)
    finally:
        ev.CMP_OVERRIDE = None


def _slivers(f):
    return int(((f > 0.0) & (f <= 1e-10)).sum() + ((f >= 1.0 - 1e-10) & (f < 1.0)).sum())


def drop(fixed, kind="wall120", n=64, t_end=0.5):
    """kind "wall120": a drop (R = 0.25) on the bottom slip wall of a closed box, cut by the wall at 120 degrees
    (measured in the drop: centre 0.125 above the wall); "small": a drop of R = 1.2 h in the periodic square, off-centre
    (0.3 h, 0.2 h). sigma = 1, rho 1 / 1e-3, mu 1e-2 / (1e-2 / 55), the r0 configuration (D1 + D2 limited). max |u|
    and the number of slivers (0 < f <= 1e-10 or 1 - 1e-10 <= f < 1) in every step; the final fields."""
    import warnings

    warnings.filterwarnings("ignore")
    from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
    from basilisk_cupy.backend import to_numpy
    from basilisk_cupy.boundary import Neumann
    from basilisk_cupy.interface.fractions import fraction
    from basilisk_cupy.interface.two_phase import TwoPhase
    from basilisk_cupy.time.basilisk_centered import CenteredNS
    from cases.r0_178_e2 import fixed_form

    h = 1.0 / n
    t0 = time.time()
    with fixed_form(a1=fixed, b1=fixed):
        grid = CartesianGrid((n, n))
        if kind == "wall120":
            R, c = 0.25, (0.5, 0.125)
            ns = CenteredNS(grid, periodic=(), uf_normal={w: 0.0 for w in ("left", "right", "bottom", "top")},
                            tolerance=1e-10, mu=1e-2)
            bc = BoundaryConditions()
            for ax in (0, 1):
                for side in (0, 1):
                    bc.set((ax, side), Neumann(0.0))
        else:
            R, c = 1.2 * h, (0.5 + 0.3 * h, 0.5 + 0.2 * h)
            ns = CenteredNS(grid, periodic=(0, 1), tolerance=1e-10, mu=1e-2)
            bc = BoundaryConditions.periodic(2)
        f = fraction(grid, lambda x, y: R ** 2 - (x - c[0]) ** 2 - (y - c[1]) ** 2, refine=8)
        tp = TwoPhase(ns, CellField.from_interior(grid, f, bc), rho1=1.0, rho2=1e-3, mu1=1e-2, mu2=1e-2 / 55,
                      conserving=True, conserving_consistent=True, conserving_slope_limit=3.0)
        tp.add_surface_tension(1.0)
        ns.project_start = True
        ns.start(events=[t_end])
        series = []
        while ns.clock.t < t_end - 1e-12:
            ns.step()
            ff = to_numpy(tp.f.interior)
            series.append((float(ns.clock.t), float(max(np.abs(to_numpy(q.interior)).max() for q in ns.u.components)),
                           _slivers(ff)))
            if not np.isfinite(series[-1][1]) or series[-1][1] > 1e3:
                break
    return {"kind": kind, "fixed": fixed, "n": n, "steps": len(series), "umax": max(s[1] for s in series),
            "u_end": series[-1][1], "sliver_steps": sum(1 for s in series if s[2]), "series": series,
            "u": np.stack([to_numpy(q.interior) for q in ns.u.components]).tolist(), "f": ff.tolist(),
            "seconds": time.time() - t0}


def _drop_job(a):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    return drop(**a)


def e3_drops(procs=4):
    import multiprocessing as mp

    J = [dict(fixed=fx, kind=k) for k in ("wall120", "small") for fx in (False, True)]
    with mp.get_context("spawn").Pool(procs) as pool:
        res = pool.map(_drop_job, J)
    for r in res:
        print(r["kind"], "A-1+B-1" if r["fixed"] else "library", "max|u| %.3e end %.3e, %d steps, %d with slivers"
              % (r["umax"], r["u_end"], r["steps"], r["sliver_steps"]), flush=True)
    with open(os.path.join("docs", "figures", "r0_178_e3_drops.json"), "w") as fh:
        json.dump(res, fh, default=float)
    return res


def _numbers(x, path=""):
    """Every number of a run record (the monitor's series and the timing excluded), by its path."""
    out = {}
    if isinstance(x, dict):
        for k, v in x.items():
            if k in ("seconds", "series", "args", "tolerance", "fn", "meta") or (k == "monitor" and path == ""):
                continue
            out.update(_numbers(v, path + "/" + str(k)))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            out.update(_numbers(v, path + "[%d]" % i))
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        out[path] = float(x)
    return out


def e3_small_compare(small_json, before_json):
    """E3-2: each r0+a1b1 run against the r0 run of the same key (the configuration's name in the key replaced):
    the largest difference over all the recorded numbers."""
    fx = json.load(open(small_json))["runs"]
    bf = json.load(open(before_json))["runs"]
    rows = {}
    for k, r in sorted(fx.items()):
        kb = k.replace("r0+a1b1", "r0")
        if kb not in bf:
            rows[k] = {"status": "no r0 run"}
            continue
        a, b = _numbers(r), _numbers(bf[kb])
        common = sorted(set(a) & set(b))
        d = {p: abs(a[p] - b[p]) for p in common}
        worst = max(d, key=d.get) if d else None
        rows[k] = {"n_numbers": len(common), "identical": all(v == 0.0 for v in d.values()),
                   "max_diff": d[worst] if worst else None, "at": worst,
                   "values": (a.get(worst), b.get(worst)) if worst else None}
    return rows


if __name__ == "__main__":
    main()
