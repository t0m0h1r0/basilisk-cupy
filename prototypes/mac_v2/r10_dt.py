"""#319 design/319 16.6 (B's audit 2, the current's side with the time error separated): the current method (the
library's two-phase CenteredNS, configuration r0, the harmonic viscosity mean: the R10 records of v3_r0.json.gz)
on V-2's W3 configuration with viscosity ratio 55 and density ratio 1 -- Couette and Poiseuille (the force drive)
x the interface on a face / at a cell centre / 0.3 h off a face -- N = 16, 32, 64, 128, with the time step scaled by
1, 1/2, 1/4, 1/8 (both the step bound DT = h / 2 and the CFL number scaled, so that the CFL-limited and the
DT-limited steps halve alike; the CFL number is set after TwoPhase, which caps it at 0.5). 6 x 4 x 4 = 96 runs (the factor-1 runs repeat the R10 records' settings, rerun to keep
their fields). The fields (u_x at the three fractions 0.25, 0.5, 1 of the slowest decay time) are saved for the
reading.

Reading (16.6 as fixed by PR #402, before the values), per group and time, on N = 64 and 128:
  field   the field extrapolated in dt, u_ext = u_3 - d_2 (d_k = u(f_k) - u(f_{k+1}), the four levels); the finest
          field's error is recorded too.
  premise 0: |p0 - p1| <= 0.2 (p = log2 of the two ratios; 15.4's premise 0, PR #401 C);
          A-1: ||d1|| / ||d2|| in 1.7..2.3 (||d0|| / ||d1|| acts through premise 0); B: ||d1 - 2 d2|| / 3 <= 1 % of the extrapolated
          field's error (max norms). A group / time that fails is "確かめられない" (not read).
  slope   "細": log2(e(64) / e(128)) of the extrapolated field's max error against the exact cell averages.
  size    e(128) / (theta^2 / 2 x kink x h), theta = 0.5 (centre), 0.3 (0.3 h), 0 (face: no prediction -- the face
          groups are controls with two readings only, PR #402), kink = the
          jump of du/dy across the interface of the exact solution at that time.
  in      every time: slope in 0.9..1.1 and size in 0.7..1.3 -> "予測の内"
  no      every time: slope >= 1.8 -> "現行は、この低次を持たない"
  else    "確かめられない" (with what failed)

    python -m prototypes.mac_v2.r10_dt run [--np 8]     # docs/figures/r10_dt.json, fields R10_DT_FIELDS
    python -m prototypes.mac_v2.r10_dt read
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

OUT = "docs/figures/r10_dt.json"
READ_OUT = "docs/figures/r10_dt_read.json"
FIELDS = os.environ.get("R10_DT_FIELDS", "docs/figures/r10_dt_fields")
KINDS = (("couette", "accel"), ("poiseuille", "force"))
POS = ("face", "centre", "0.3h")
GRIDS = (16, 32, 64, 128)
FACTORS = (1.0, 0.5, 0.25, 0.125)
FRACTIONS = (0.25, 0.5, 1.0)
RATIO = (1.0, 55.0)
THETA = {"face": 0.0, "centre": 0.5, "0.3h": 0.3}


def key(kind, pos, n, f):
    return "R10dt|%s|%s|%d|%g" % (kind, pos, n, f)


def jobs():
    return [(key(k, p, n, f), dict(kind=k, drive=d, position=p, n=n, factor=f))
            for k, d in KINDS for p in POS for n in GRIDS for f in FACTORS]


def run_one(kind, drive, position, n, factor, tolerance=1e-10, mu1=1.0):
    """cases.r0_eval.layers with the step scaled; returns the record and the fields."""
    import warnings

    warnings.filterwarnings("ignore")
    from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
    from basilisk_cupy.backend import to_numpy
    from basilisk_cupy.boundary import Dirichlet, Neumann, Periodic
    from basilisk_cupy.interface.two_phase import TwoPhase
    from basilisk_cupy.time.basilisk_centered import CenteredNS
    from cases import r0_eval as E
    from cases.r0_layers_exact import Layers

    h = 1.0 / n
    yi = 0.5 + {"face": 0.0, "centre": 0.5, "0.3h": 0.3}[position] * h
    rho, mu = (1.0, 1.0 / RATIO[0]), (mu1, mu1 / RATIO[1])
    ex = Layers(kind, yi, rho=rho, mu=mu, drive=drive)
    times = [fr * ex.slowest_time() for fr in FRACTIONS]
    conf = dict(E.config("r0"), viscosity_mean="harmonic")
    fields, rows, dts, failed = {}, [], [], None
    t0 = time.time()
    with E.configured(conf):
        grid = CartesianGrid((n, n))
        ub, ut = (-0.5, 0.5) if kind == "couette" else (0.0, 0.0)
        ns = CenteredNS(grid, periodic=(0,), uf_normal={"bottom": 0.0, "top": 0.0},
                        tangential={"bottom": Dirichlet(ub), "top": Dirichlet(ut)}, tolerance=tolerance, mu=mu[0])
        ns.DT = 0.5 * h * factor
        bc = BoundaryConditions()
        for side in (0, 1):
            bc.set((0, side), Periodic())
            bc.set((1, side), Neumann(0.0))
        f0 = np.tile(np.clip((yi - np.arange(n) * h) / h, 0.0, 1.0), (n, 1))
        TwoPhase(ns, CellField.from_interior(grid, grid.xp.asarray(f0), bc), rho1=rho[0], rho2=rho[1], mu1=mu[0],
                 mu2=mu[1], conserving=True)
        ns.cfl = ns.cfl * factor          # after TwoPhase (it sets cfl = min(cfl, 0.5)): PR #401 C's minor 1
        if kind == "poiseuille":
            ns.a_is_constant = False

            def force(s):
                s.a[0] = s.a[0] + (1.0 if drive == "accel" else s.alpha[0])
            ns.on("acceleration", force)
        ns.start(events=times)
        try:
            for fr, t in zip(FRACTIONS, times):
                while ns.clock.t < t - 1e-12:
                    ns.step()
                    dts.append(float(ns.clock.dt))
                u = to_numpy(ns.u[0].interior).copy()
                if not np.isfinite(u).all():
                    raise FloatingPointError("non-finite velocity")
                fields["t%g" % fr] = u
                ue = np.tile(ex.cell_averages(n, t), (n, 1))
                rows.append({"fraction": fr, "t": t, "max": float(np.abs(u - ue).max())})
        except Exception as exc:  # noqa: BLE001  (a failure is a result: recorded)
            failed = repr(exc)[:200]
    rec = {"kind": kind, "drive": drive, "position": position, "n": n, "factor": factor, "yi": yi,
           "tau": ex.slowest_time(), "rows": rows, "steps": len(dts), "dt_min": min(dts) if dts else None,
           "dt_max": max(dts) if dts else None, "cfl": float(ns.cfl), "failed": failed, "seconds": time.time() - t0,
           "commit": os.environ.get("R10_DT_COMMIT")}                              # PR #401 E's minor 1
    return rec, fields


def _one(job):
    k, kw = job
    try:
        rec, fields = run_one(**kw)
    except Exception as exc:  # noqa: BLE001
        import traceback
        return k, {"key": k, "failed": repr(exc)[:300], "traceback": traceback.format_exc()[-1500:]}
    os.makedirs(FIELDS, exist_ok=True)
    if fields:
        np.savez_compressed(os.path.join(FIELDS, k.replace("|", "_") + ".npz"), **fields)
    rec["key"] = k
    return k, rec


def run(np_=8):
    import subprocess
    from multiprocessing import get_context

    os.environ["R10_DT_COMMIT"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                                 text=True).stdout.strip()
    done = json.load(open(OUT))["runs"] if os.path.exists(OUT) else {}
    todo = [j for j in jobs() if j[0] not in done]
    todo.sort(key=lambda j: -j[1]["n"] ** 3 / j[1]["factor"])
    with get_context("spawn").Pool(np_) as pool:
        for k, r in pool.imap_unordered(_one, todo):
            done[k] = r
            with open(OUT + ".tmp", "w") as fh:
                json.dump({"runs": done}, fh, indent=1)
            os.replace(OUT + ".tmp", OUT)
            print("done", k, r.get("failed") or "steps %d" % r["steps"], flush=True)


def premises(nd, rem, err):
    """PR #402's premises from the max norms of d0, d1, d2, the remainder ||d1 - 2 d2|| / 3 and the extrapolated
    field's error: (A-0 |p0 - p1| <= 0.2, A-1 ||d1|| / ||d2|| in 1.7..2.3, B rem <= 1 % err)."""
    ra = [nd[0] / nd[1] if nd[1] > 0 else math.inf, nd[1] / nd[2] if nd[2] > 0 else math.inf]
    p0 = math.log2(ra[0]) if 0 < ra[0] < math.inf else math.nan
    p1 = math.log2(ra[1]) if 0 < ra[1] < math.inf else math.nan
    return bool(abs(p0 - p1) <= 0.2), bool(1.7 <= ra[1] <= 2.3), bool(rem <= 0.01 * err)


def _kink(kind, position, n, t):
    """The jump of du/dy across the interface of the exact solution at t."""
    from cases.r0_layers_exact import Layers

    yi = 0.5 + {"face": 0.0, "centre": 0.5, "0.3h": 0.3}[position] / n
    ex = Layers(kind, yi, rho=(1.0, 1.0 / RATIO[0]), mu=(1.0, 1.0 / RATIO[1]), drive=dict(KINDS)[kind])
    e = 1e-6
    up = (ex.u(np.array([yi + 2 * e]), t)[0] - ex.u(np.array([yi + e]), t)[0]) / e
    dn = (ex.u(np.array([yi - e]), t)[0] - ex.u(np.array([yi - 2 * e]), t)[0]) / e
    return float(up - dn)


def read():
    runs = json.load(open(OUT))["runs"]
    out = {}
    for kind, _ in KINDS:
        for pos in POS:
            g = "%s|%s" % (kind, pos)
            res = {"times": {}}
            missing = [key(kind, pos, n, f) for n in GRIDS for f in FACTORS
                       if key(kind, pos, n, f) not in runs or runs[key(kind, pos, n, f)].get("failed")]
            if missing:
                res["reading"] = "確かめられない（本の欠け・失敗：%d 本）" % len(missing)
                out[g] = res
                continue
            per_t = []
            from cases.r0_layers_exact import Layers
            for fr in FRACTIONS:
                e, prem = {}, True
                for n in (64, 128):
                    fs = [np.load(os.path.join(FIELDS, key(kind, pos, n, f).replace("|", "_") + ".npz"))["t%g" % fr]
                          for f in FACTORS]
                    t_n = [r["t"] for r in runs[key(kind, pos, n, FACTORS[-1])]["rows"] if r["fraction"] == fr][0]
                    yi = 0.5 + {"face": 0.0, "centre": 0.5, "0.3h": 0.3}[pos] / n
                    ex = Layers(kind, yi, rho=(1.0, 1.0 / RATIO[0]), mu=(1.0, 1.0 / RATIO[1]), drive=dict(KINDS)[kind])
                    ue = np.tile(ex.cell_averages(n, t_n), (n, 1))
                    d = [fs[k] - fs[k + 1] for k in range(3)]
                    nd = [float(np.abs(x).max()) for x in d]
                    ext = fs[3] - d[2]                                # design/319 16.6 (PR #402): u_ext = u_3 - d_2
                    err = float(np.abs(ext - ue).max())
                    ra = [nd[0] / nd[1] if nd[1] > 0 else math.inf, nd[1] / nd[2] if nd[2] > 0 else math.inf]
                    rem = float(np.abs(d[1] - 2 * d[2]).max()) / 3
                    ok0, okA, okB = premises(nd, rem, err)          # PR #402's A-0, A-1, B (one code path)
                    p0 = math.log2(ra[0]) if 0 < ra[0] < math.inf else math.nan
                    p1 = math.log2(ra[1]) if 0 < ra[1] < math.inf else math.nan
                    prem = prem and ok0 and okA and okB
                    e[n] = {"error_max": err, "error_max_finest": float(np.abs(fs[3] - ue).max()), "ratios": ra,
                            "p0": p0, "p1": p1, "premise_0": ok0, "premise_A": okA, "remainder": rem,
                            "premise_B": okB}
                t = [r["t"] for r in runs[key(kind, pos, 128, FACTORS[-1])]["rows"] if r["fraction"] == fr][0]
                slope = math.log2(e[64]["error_max"] / e[128]["error_max"])
                kink = _kink(kind, pos, 128, t)
                pred = THETA[pos] ** 2 / 2 * abs(kink) / 128
                size = e[128]["error_max"] / pred if pred > 0 else None
                res["times"]["%g" % fr] = {"grids": e, "premise": prem, "slope_fine": slope, "kink": kink,
                                           "size_ratio": size}
                per_t.append((prem, slope, size))
            if not all(p for p, _, _ in per_t):
                res["reading"] = "確かめられない（時間の誤差の前提）"
            elif all(0.9 <= s <= 1.1 and z is not None and 0.7 <= z <= 1.3 for _, s, z in per_t):
                res["reading"] = "予測の内"
            elif all(s >= 1.8 for _, s, _ in per_t):
                res["reading"] = ("面の上では、この低次は無い（対照のとおり）" if pos == "face"   # PR #402's words
                                  else "現行は、この低次を持たない")
            else:
                res["reading"] = "確かめられない"
            out[g] = res
    f1 = factor1_check(runs)                                  # PR #401 C's minor 2
    out["_factor1_vs_R10"] = f1
    no_records = f1.get("status") == "no R10 records"           # PR #405 C / E: no check -> not confirmed either
    bad = {k for k, v in f1.items() if v in ("differs", "missing")}
    for g, res in out.items():                                # E's minor 2: a mismatch with R10 -> not confirmed
        if g.startswith("_"):
            continue
        kind, pos = g.split("|")
        if no_records:
            res["reading_before_R10_check"] = res.get("reading")
            res["reading"] = "確かめられない（R10 の記録が無く、倍率 1 の本を照合できない）"
        elif any(k.startswith("%s|%s|" % (kind, pos)) for k in bad):
            res["reading_before_R10_check"] = res.get("reading")
            res["reading"] = "確かめられない（倍率 1 の本が R10 の記録と合わない・欠け）"
    with open(READ_OUT, "w") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    return out


def factor1_check(runs):
    """The factor-1 runs against the R10 records of v3_r0.json.gz (the same settings): the max errors and steps."""
    import gzip

    path = "docs/figures/v3_r0.json.gz"
    if not os.path.exists(path):
        return {"status": "no R10 records"}
    C = json.load(gzip.open(path))["runs"]
    out = {}
    for kind, drive in KINDS:
        for pos in POS:
            for n in GRIDS:
                r = runs.get(key(kind, pos, n, 1.0))
                c = C.get("R10|harmonic|%s/%s|%s|%s|%d" % (kind, drive, RATIO, pos, n))
                if r is None or c is None or r.get("failed") or c.get("failed"):
                    out["%s|%s|%d" % (kind, pos, n)] = "missing"
                    continue
                same = (r["steps"] == c["steps"] and all(
                    abs(a["max"] - b["error"]["all"]["Linf"]) <= 1e-12 * max(1.0, abs(b["error"]["all"]["Linf"]))
                    for a, b in zip(r["rows"], c["rows"])))
                out["%s|%s|%d" % (kind, pos, n)] = "same" if same else "differs"
    return out


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        run(int(sys.argv[sys.argv.index("--np") + 1]) if "--np" in sys.argv else 8)
    elif len(sys.argv) > 1 and sys.argv[1] == "read":
        print(json.dumps({k: v["reading"] for k, v in read().items() if not k.startswith("_")}, ensure_ascii=False,
                         indent=1))                           # PR #401 E's minor 1
