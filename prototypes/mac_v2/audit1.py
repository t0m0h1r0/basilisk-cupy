"""#319 B's audit 1 (F's decision (i)): is the absence of #198's amplification in the V-2 prototype due to the fixed MAC
discretisation, or to the force being inside the coupled stage? The CURRENT discretisation (the library's two-phase
CenteredNS, configuration r0) on V-2's W4 configuration, in two modes:

  coupled   CenteredNS(coupled_iterations > 0): viscosity, acceleration (the force) and projection solved together
            by outer iterations -- the force inside the coupled stage. NOT S1: one backward-Euler stage, the transport
            split, first order in time.
  default   the library's default split step (the force outside the viscous solve) -- the control: #198's
            amplification should appear here at these dt (design/198); if it does not, the comparison does not stand.

The configuration (W4, design/319 12.3; cases/r0_198.poiseuille's set-up): x periodic, no-slip walls, rho (1, 1/ratio),
mu (1, 1/visc), the common pressure gradient F = 1 as the face acceleration F alpha, the interface on y = 1/2 + offset
h, at rest, the seed s (1 + cos 2 pi 8 x) in the interface's row of the fraction. dt = dtn / N FIXED: the library's
start ramp (dt = (previous + 0.1 dt) / 1.1) and its CFL bound (the step's and the conserving TwoPhase's) are bypassed
so that every step has the given dt (as V-2's W4; the light phase's speed makes the CFL bound smaller than dt N =
0.5 / 1 otherwise -- a first try at N = 16 took dt 0.0055..0.017 for the given 0.0625). The
reading: V-2's seeded procedure and (vii) reading (design/checks/319_v2_reading.py, prototypes/mac_v2/seeded.py's
rules: n0 from the seed-0 run's first interval, s1 = max(1e-12, 100 n0), s2 = 10 s1, x 10 once if m1 < 30 n0).

Runs and reading: design/319 16.7 (fixed before the runs): N = 32, ratio 1000, the interface on a face, dt N = 0.5
and 1, viscosity ratio 1 and 55, t = 8; per cell the seed-0 run and the s1 run (16.2's seed rule: n0' = max(n0,
64 eps), the probe s_p = 1e-8 to t_end / 8, s1 = max(100 n0', 90 n0' / c)); a run "breaks" if it diverges / stops or
exceeds 1e-6; a cell breaks if either run breaks. A record (not a requirement). The prediction is "unknown" (written
before the runs, in the PR).

    python -m prototypes.mac_v2.audit1 run [--np 4]     # docs/figures/mac_v2_audit1.json
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import contextlib
import json
import math
import sys
import time

import numpy as np

M_MODE = 8
OUT = "docs/figures/mac_v2_audit1.json"
COUPLED = dict(coupled_iterations=200, coupled_tolerance=1e-10, coupled_criterion="residual", coupled_anderson=5,
               coupled_on_failure="ignore")


def jobs():
    """design/319 16.7: 2 forms x dt N 2 x viscosity ratio 2 (x seeds 0 and s1 inside one job), N = 32, ratio 1000,
    the interface on a face, t = 8."""
    J = []
    for mode in ("coupled", "default"):
        for visc in (1.0, 55.0):
            for dtn in (0.5, 1.0):
                J.append(("A1|%s|%g|%g" % (mode, visc, dtn),
                          dict(mode=mode, ratio=1000.0, visc=visc, dtn=dtn, n=32, offset=0.0)))
    return J


@contextlib.contextmanager
def _fixed_dt():
    """Every step takes dtmax (= DT): the library's start ramp bypassed (V-2's W4 has a fixed dt)."""
    from basilisk_cupy.time import basilisk_centered as B
    from basilisk_cupy.time import stepping as S

    orig_b, orig_s = B.timestep, S.timestep

    def fixed(uf, dtmax, cfl, clock):          # also the conserving TwoPhase's own CFL hook (stepping.timestep)
        clock.previous = dtmax
        return dtmax
    B.timestep = S.timestep = fixed
    try:
        yield
    finally:
        B.timestep, S.timestep = orig_b, orig_s


def w4_current(mode="coupled", ratio=1000.0, visc=55.0, dtn=0.5, offset=0.0, seed=0.0, t_end=8.0, n=32, tol=1e-10):
    """One run; the series (t, x-uniformity, fraction change, mode-8 amplitude of v at the interface row)."""
    import warnings

    warnings.filterwarnings("ignore")
    from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
    from basilisk_cupy.boundary import Dirichlet, Neumann, Periodic
    from basilisk_cupy.time.basilisk_centered import CenteredNS
    from cases import r0_eval as E
    from cases import r0_parts as P

    h = 1.0 / n
    rho, mu = (1.0, 1.0 / ratio), (1.0, 1.0 / visc)
    grid = CartesianGrid((n, n))
    extra = COUPLED if mode == "coupled" else {}
    dt = dtn / n
    steps = int(round(t_end / dt)) if abs(t_end / dt - round(t_end / dt)) <= 1e-9 * t_end / dt else \
        int(math.ceil(t_end / dt))
    series, blew = [], None
    conf = E.config("r0")
    with E.configured(conf), _fixed_dt():
        ns = CenteredNS(grid, periodic=(0,), uf_normal={"bottom": 0.0, "top": 0.0},
                        tangential={"bottom": Dirichlet(0.0), "top": Dirichlet(0.0)}, tolerance=tol, mu=1.0, **extra)
        ns.DT = dt
        bc = BoundaryConditions()
        for side in (0, 1):
            bc.set((0, side), Periodic())
            bc.set((1, side), Neumann(0.0))
        yi = 0.5 + offset * h
        f0 = np.tile(np.clip((yi - np.arange(n) * h) / h, 0.0, 1.0), (n, 1))
        xc = (np.arange(n) + 0.5) * h
        j0 = min(int(yi / h), n - 1)
        f = f0.copy()
        f[:, j0] += seed * (1.0 + np.cos(2 * math.pi * M_MODE * xc))
        tp = P.two_phase(ns, CellField.from_interior(grid, f, bc), rho, mu, {"tolerance": tol, "conserving": True,
                                                                              "fixes": True})
        ns.a_is_constant = False

        def force(s):
            s.a[0] = s.a[0] + 1.0 * s.alpha[0]
        ns.on("acceleration", force)
        t0 = time.time()
        ns.start()
        jf = min(j0 + 1, n - 1)
        dts = []
        try:
            for _ in range(steps):
                ns.step()
                dts.append(ns.clock.dt)
                u = np.asarray(ns.u[0].interior)
                v = np.asarray(ns.u[1].interior)
                xu = max(float(np.abs(u - u.mean(0)).max()), float(np.abs(v).max()))
                fch = float(np.abs(np.asarray(tp.f.interior) - f0).max())
                amp = float(abs(np.fft.rfft(v[:, jf])[M_MODE])) * 2 / n
                series.append((float(ns.clock.t), xu, fch, amp))
                if not (np.isfinite(xu) and np.isfinite(fch)) or xu > 1.0:
                    blew = "stopped at t = %.4f, x-uniformity %.3e" % (ns.clock.t, xu)
                    break
        except Exception as exc:  # noqa: BLE001  (a solver failure is a result: recorded)
            blew = "solver: " + repr(exc)[:150]
    return {"mode": mode, "ratio": ratio, "visc": visc, "dtn": dtn, "dt": dt, "n": n, "offset": offset, "seed": seed,
            "t_end": t_end, "steps_planned": steps, "steps": len(series), "blew": blew, "series": series,
            "dt_min": min(dts) if dts else None, "dt_max": max(dts) if dts else None,
            "coupled_failures": getattr(ns, "coupled_failures", None), "seconds": time.time() - t0}


EPS, S_PROBE, ABS = 2.220446049250313e-16, 1e-8, 1e-6


def broke(r):
    """design/319 16.7: a run "breaks" if it diverged / stopped, or exceeds the absolute condition 1e-6 (x-uniformity
    or fraction change)."""
    if r["blew"]:
        return True
    return any(x[1] > ABS or x[2] > ABS for x in r["series"])


def cell(mode, ratio, visc, dtn, n, offset, t_end=8.0):
    """One cell of 16.7's table: the seed-0 run, the probe (16.2's rule 2: s_p = 1e-8 to t_end / 8), s1 (16.2's rule
    3-4), the s1 run; each run read broken / not; the cell breaks if either of the two runs breaks."""
    kw = dict(mode=mode, ratio=ratio, visc=visc, dtn=dtn, n=n, offset=offset)
    out = {"cfg": dict(kw, t_end=t_end)}
    r0 = w4_current(seed=0.0, t_end=t_end, **kw)
    out["S0"] = r0
    t = np.array([x[0] for x in r0["series"]])
    xu = np.array([x[1] for x in r0["series"]])
    n0 = float(xu[t <= t_end / 8 + 1e-12].max()) if (t <= t_end / 8 + 1e-12).any() else None
    out["n0"] = n0
    s1 = None
    if n0 is not None and not r0["blew"]:
        n0p = max(n0, 64 * EPS)                                      # 16.2's rule 1 (U_ref = 1)
        rp = w4_current(seed=S_PROBE, t_end=t_end / 8, **kw)         # 16.2's rule 2: the probe
        out["probe"] = rp
        tp = np.array([x[0] for x in rp["series"]])
        if rp["series"] and not rp["blew"]:
            c = float(np.array([x[1] for x in rp["series"]])[tp <= t_end / 8 + 1e-12].max()) / S_PROBE
            out["c"] = c
            s1 = max(100 * n0p, 90 * n0p / c) if c > 0 else None
            if s1 is not None and (10 * s1 > 1e-7 or c * 10 * s1 > 1e-7):    # 16.2's rule 4 (s2 = 10 s1)
                out["seed_note"] = "16.2 rule 4 not met (c too small): s1 run at the bound s2 = 1e-7"
                s1 = 1e-8
    out["s1"] = s1
    if s1 is not None:
        out["S1"] = w4_current(seed=s1, t_end=t_end, **kw)
    out["broke_seed0"] = broke(r0)
    out["broke_s1"] = broke(out["S1"]) if "S1" in out else None
    out["cell"] = ("崩れる" if (out["broke_seed0"] or out["broke_s1"]) else
                   ("崩れない" if out["broke_s1"] is not None else "流せない（種が決まらない）"))
    return out


def reading(cells):
    """16.7's table, per viscosity ratio and dt N: (分) the control (default), (連) the coupled form."""
    out = {}
    for visc in (1.0, 55.0):
        for dtn in (0.5, 1.0):
            k = "%g|%g" % (visc, dtn)
            c = cells.get("A1|default|" + k, {}).get("cell")
            q = cells.get("A1|coupled|" + k, {}).get("cell")
            if c is None or q is None or "流せない" in str(c) or "流せない" in str(q):
                v = "帰属は未確認（流せない・欠け）"
            elif c == "崩れない":
                v = "この配置では、帰属を読めない（陽性の対照で不安定が励起されていない）"
            elif q == "崩れない":
                v = "#198 が出ない利点は、この配置では時間積分の形に帰属する（固定 MAC への移行の理由に数えない）"
            else:
                v = "離散の側（固定 MAC）にも理由がある、という材料（この配置に限る）"
            out[k] = {"control_default": c, "coupled": q, "reading": v}
    return out


def _one(job):
    key, kw = job
    t0 = time.time()
    try:
        r = cell(**kw)
    except Exception as exc:  # noqa: BLE001
        import traceback
        r = {"error": repr(exc)[:300], "traceback": traceback.format_exc()[-1500:]}
    r.update(key=key, job_seconds=time.time() - t0)
    return key, r


def run(np_=4):
    from multiprocessing import get_context

    done = json.load(open(OUT))["runs"] if os.path.exists(OUT) else {}
    todo = [j for j in jobs() if j[0] not in done or done[j[0]].get("error")]
    with get_context("spawn").Pool(np_) as pool:
        for key, r in pool.imap_unordered(_one, todo):
            done[key] = r
            with open(OUT + ".tmp", "w") as fh:
                json.dump({"runs": done}, fh)
            os.replace(OUT + ".tmp", OUT)
            print("done", key, r.get("cell", r.get("error")), "%.0fs" % r["job_seconds"], flush=True)
    json.dump({"runs": done, "reading": reading(done)}, open(OUT, "w"))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        run(int(sys.argv[sys.argv.index("--np") + 1]) if "--np" in sys.argv else 4)
