"""#319 V-2 (design/319 12.7 "費用", 12.13 answer 6; the user's directive 14): the cost of one step split into its
parts, for the prototype and for the current method, on the same machine, grid and fixed dt, one thread, the runs one
after the other (not in parallel). A record (no prediction); the split keeps the solvers' speed apart from the
discretisation:

  prototype  transport (the advection rate of P + the VOF / momentum sweeps T), the coupled stages (P, C1, C2) split
             into the pressure (the multigrid Poisson of the Cahouet-Chabard preconditioner), the inner viscous solves
             (diagonal-PCG: not the current's kind, recorded only), ``stage_other`` (the rest of the stage solves:
             the outer Schur iterations' own work and the stage's set-up -- masses, viscosities, the diagonal, the
             divergence checks; the two are not separable by a timer, the outer iteration count is recorded), and
             the rest of the step; the iteration counts of each.
  current    cases.r0_eval's configuration "r0" (the library's two-phase CenteredNS): transport (the VOF hook, the
             prediction and the momentum advection), the pressure (both projections: their multigrid cycles; a
             projection whose residual is already below its tolerance makes no multigrid solve, hence the count of
             the projections too), the viscous solve (multigrid cycles), and the rest. No outer iteration (the split
             step).

Configurations (12.7): W2 (the band, ratio 1000, U = (1, 0), inviscid and viscous) at N = 64, 128 with dt = 0.25 h;
W3 (1000, 55), Couette and Poiseuille, the interface on a face, N = 64, 128 with dt = 0.069 / N. Each run takes
STEPS steps; the first WARM steps are recorded but left out of the means (the start). The current method's
library ramps dt up from t = 0 (dt = (previous + 0.1 dt) / 1.1): its run is measured only from the step after dt
reached 0.999 of the given dt (the ramp's steps not measured; the measured steps' dt min / given recorded, PR #369
C's important 1). Each run is measured REPEATS times, one after the other; a run whose 1-minute load at its start is
over LOAD_MAX is run again (at most RETRIES times; the load kept in the record) (PR #369 E's minor 1).

What these configurations do not measure (PR #369 E's important 1, C's minor 1): in W2 (a uniform flow) and W3 (the
layers uniform in x) the pressure problem is close to trivial -- the prototype's outer Schur iterations are 0 and
its Poisson calls are the preconditioner's one per stage (one multigrid cycle), the current's one projection takes
one cycle. Their pressure / outer times are the calls' and the set-up's, not the solvers' speed: not read as a
ratio. In W2 the viscous and the inviscid runs do the same work up to the viscous solve of a zero right-hand side
(a uniform flow). The two "pressure" parts also differ in role and tolerance (the current: the whole ``project``,
one call, 1e-10; the prototype: the multigrid Poisson of the preconditioner, relative 1e-6, the divergence and the
gradient in ``stage_other``): the counts are recorded beside the times.

    python -m prototypes.mac_v2.cost [--steps 60] [--warm 5] [--only W3] [--out docs/figures/mac_v2_cost.json]
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import contextlib
import json
import platform
import time

import numpy as np

STEPS, WARM = 60, 5
CASES = (("W2", "inviscid", 64), ("W2", "inviscid", 128), ("W2", "viscous", 64), ("W2", "viscous", 128),
         ("W3", "couette", 64), ("W3", "couette", 128), ("W3", "poiseuille", 64), ("W3", "poiseuille", 128))
DT_FULL, RAMP_MAX = 0.999, 400
REPEATS, LOAD_MAX, RETRIES = 3, 2.0, 2
PARTS_PROTO = ("transport", "pressure", "inner_viscous", "stage_other", "rest")
PARTS_CURRENT = ("transport", "pressure", "viscous", "rest")


@contextlib.contextmanager
def _patched(obj, name, wrap):
    orig = getattr(obj, name)
    setattr(obj, name, wrap(orig))
    try:
        yield orig
    finally:
        setattr(obj, name, orig)


def _timed(acc, key):
    def wrap(orig):
        def f(*a, **k):
            t0 = time.perf_counter()
            try:
                return orig(*a, **k)
            finally:
                acc[key] = acc.get(key, 0.0) + time.perf_counter() - t0
        return f
    return wrap


def _counted(acc, key):
    def wrap(orig):
        def f(*a, **k):
            acc[key] = acc.get(key, 0) + 1
            return orig(*a, **k)
        return f
    return wrap


def _summary(per_step, warm, parts, counts):
    rows = per_step[warm:]
    out = {"steps_measured": len(rows), "steps_warm": min(warm, len(per_step))}
    for p in ("step",) + parts:
        x = np.array([r.get(p, 0.0) for r in rows])
        out[p] = {"mean": float(x.mean()) if len(x) else None, "median": float(np.median(x)) if len(x) else None}
    for c in counts:
        x = np.array([r.get(c, 0) for r in rows], float)
        out[c] = {"mean": float(x.mean()) if len(x) else None, "max": float(x.max()) if len(x) else None}
    return out


# --- the prototype ---------------------------------------------------------------------------------------------------
def prototype(row, kind, n, steps=STEPS, warm=WARM):
    """The prototype's run of runs2.w2 / w3 for ``steps`` steps, every step's parts timed."""
    from prototypes.mac_v2 import runs2, s1
    from prototypes.mac_v2.tp import StageSolver, TwoPhaseGrid
    from prototypes.mac_v2.transport import Transport

    acc, per_step, grids = {}, [], []
    stack = contextlib.ExitStack()
    stack.enter_context(_patched(s1, "advect_rate", _timed(acc, "transport")))
    stack.enter_context(_patched(Transport, "step", _timed(acc, "transport")))
    stack.enter_context(_patched(StageSolver, "solve", _timed(acc, "stage")))

    def grid_init(orig):
        def f(self, *a, **k):
            orig(self, *a, **k)
            grids.append(self)
        return f
    stack.enter_context(_patched(TwoPhaseGrid, "__init__", grid_init))

    def step_wrap(orig):
        def f(self, *a, **k):
            g = self.g
            st0 = (g.stats["poisson_seconds"], g.stats["inner_seconds"], g.stats["poisson_iterations"],
                   g.stats["poisson_calls"], len(g.stats["stage_outer"]))
            acc.clear()
            t0 = time.perf_counter()
            r = orig(self, *a, **k)
            dt_step = time.perf_counter() - t0
            st = g.stats
            pres, inner = st["poisson_seconds"] - st0[0], st["inner_seconds"] - st0[1]
            stage, tr = acc.get("stage", 0.0), acc.get("transport", 0.0)
            per_step.append({"step": dt_step, "transport": tr, "pressure": pres, "inner_viscous": inner,
                             "stage_other": stage - pres - inner, "rest": dt_step - tr - stage,
                             "pressure_iterations": st["poisson_iterations"] - st0[2],
                             "pressure_calls": st["poisson_calls"] - st0[3],
                             "outer_iterations": sum(st["stage_outer"][st0[4]:]),
                             "inner_iterations": sum(st["stage_inner"][st0[4]:]),
                             "stages": len(st["stage_outer"]) - st0[4]})
            return r
        return f
    stack.enter_context(_patched(s1.S1TwoPhase, "step", step_wrap))
    t0 = time.time()
    with stack:
        if row == "W2":
            h = 1.0 / n
            rec = runs2.w2(n=n, viscous=(kind == "viscous"), t_end=steps * 0.25 * h)
        else:
            from cases.r0_layers_exact import Layers

            ex = Layers(kind, 0.5, rho=(1.0, 1e-3), mu=(1.0, 1.0 / 55.0), drive="force")
            rec = runs2.w3(kind=kind, n=n, fractions=(steps * (0.069 / n) / ex.slowest_time(),))
    return {"method": "prototype", "row": row, "kind": kind, "n": n, "dt": rec["dt"], "steps": len(per_step),
            "blew": rec.get("blew"), "seconds": time.time() - t0,
            "split": _summary(per_step, warm, PARTS_PROTO, ("pressure_iterations", "pressure_calls",
                                                           "outer_iterations", "inner_iterations", "stages")),
            "per_step": per_step}


# --- the current method ----------------------------------------------------------------------------------------------
def _current_ns(row, kind, n):
    from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
    from basilisk_cupy.boundary import Dirichlet, Neumann, Periodic
    from basilisk_cupy.interface.two_phase import TwoPhase
    from basilisk_cupy.time.basilisk_centered import CenteredNS
    from prototypes.mac_v2.runs2 import _band

    h = 1.0 / n
    grid = CartesianGrid((n, n))
    bc = BoundaryConditions()
    if row == "W2":
        mu = (1e-2, 1e-2 / 55.0) if kind == "viscous" else (0.0, 0.0)
        ns = CenteredNS(grid, periodic=(0, 1), tolerance=1e-10, mu=mu[0] if kind == "viscous" else None)
        for ax in (0, 1):
            for side in (0, 1):
                bc.set((ax, side), Periodic())
        f0 = _band(n, 0.3 + 0.3 * h, 0.7 + 0.3 * h)
        dt, rho = 0.25 * h, (1.0, 1e-3)
    else:
        mu, rho = (1.0, 1.0 / 55.0), (1.0, 1e-3)
        ub, ut = (-0.5, 0.5) if kind == "couette" else (0.0, 0.0)
        ns = CenteredNS(grid, periodic=(0,), uf_normal={"bottom": 0.0, "top": 0.0},
                        tangential={"bottom": Dirichlet(ub), "top": Dirichlet(ut)}, tolerance=1e-10, mu=mu[0])
        for side in (0, 1):
            bc.set((0, side), Periodic())
            bc.set((1, side), Neumann(0.0))
        f0 = np.tile(np.clip((0.5 - np.arange(n) * h) / h, 0.0, 1.0), (n, 1))
        dt = 0.069 / n
    ns.DT = dt
    tp = TwoPhase(ns, CellField.from_interior(grid, grid.xp.asarray(f0), bc), rho1=rho[0], rho2=rho[1], mu1=mu[0],
                  mu2=mu[1], conserving=True)
    if row == "W2":
        ns.u[0].interior[...] = 1.0
    elif kind == "poiseuille":
        ns.a_is_constant = False

        def force(s):
            s.a[0] = s.a[0] + s.alpha[0]          # F / rho_f with F = 1 (cases.r0_eval.layers, drive "force")
        ns.on("acceleration", force)
    return ns, tp, dt


def current(row, kind, n, steps=STEPS, warm=WARM):
    from basilisk_cupy.interface import two_phase
    from basilisk_cupy.time import basilisk_centered as bc_mod
    from cases import r0_eval as E

    acc, per_step, solves = {}, [], {}
    conf = E.config("r0")
    stack = contextlib.ExitStack()
    stack.enter_context(E.configured(conf))
    for name, key in (("prediction", "transport"), ("advection", "transport"), ("project", "pressure"),
                      ("viscosity", "viscous")):
        stack.enter_context(_patched(bc_mod, name, _timed(acc, key)))
    stack.enter_context(_patched(bc_mod, "project", _counted(acc, "projections")))
    stack.enter_context(_patched(two_phase.TwoPhase, "_vof", _timed(acc, "transport")))
    stack.enter_context(E.solves_recorded(solves))
    t0 = time.time()
    with stack:
        ns, tp, dt = _current_ns(row, kind, n)
        if ns.viscous is not None:                                     # a configuration's own viscous solver
            ns.viscous.solve = _timed(acc, "viscous")(ns.viscous.solve)
        ns.start()
        ramp = 0                       # PR #369 C's important 1: the library's dt ramp (dt = (previous + 0.1 dt)/1.1)
        while True:                    # measured only from the step after dt reached 0.999 of the given dt
            ns.step()
            ramp += 1
            if ns.clock.dt >= DT_FULL * dt:
                break
            if ramp > RAMP_MAX:
                raise RuntimeError("the current's dt did not reach %.3f of the given dt" % DT_FULL)
        dts = []
        for _ in range(steps):
            c0 = {k: (v["solves"], v["cycles_total"]) for k, v in solves.items()}
            acc.clear()
            s0 = time.perf_counter()
            ns.step()
            d = time.perf_counter() - s0
            dts.append(ns.clock.dt)
            r = {"step": d, "transport": acc.get("transport", 0.0), "pressure": acc.get("pressure", 0.0),
                 "viscous": acc.get("viscous", 0.0), "projections": acc.get("projections", 0)}
            r["rest"] = d - r["transport"] - r["pressure"] - r["viscous"]
            for k, v in solves.items():
                a, b = c0.get(k, (0, 0))
                r[k + "_solves"], r[k + "_cycles"] = v["solves"] - a, v["cycles_total"] - b
            per_step.append(r)
    counts = ("projections", "pressure_solves", "pressure_cycles", "viscous_solves", "viscous_cycles")
    return {"method": "current", "config": "r0", "row": row, "kind": kind, "n": n, "dt": dt,
            "dt_taken_min": min(dts), "dt_taken_max": max(dts), "dt_min_ratio": min(dts) / dt,
            "dt_full": min(dts) >= DT_FULL * dt * (1 - 1e-12), "ramp_steps": ramp, "steps": len(per_step),
            "seconds": time.time() - t0, "split": _summary(per_step, warm, PARTS_CURRENT, counts),
            "solve_records": {k: {q: v[q] for q in ("solves", "unconverged", "max_cycles")} for k, v in solves.items()},
            "per_step": per_step}


def main(argv=None):
    import warnings

    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--warm", type=int, default=WARM)
    ap.add_argument("--only", default="")
    ap.add_argument("--repeats", type=int, default=REPEATS)
    ap.add_argument("--n", default="")
    ap.add_argument("--out", default="docs/figures/mac_v2_cost.json")
    a = ap.parse_args(argv)
    from prototypes.mac_v1 import controls as K

    rows = []
    for row, kind, n in CASES:
        if (a.only and row != a.only) or (a.n and str(n) not in a.n.split(",")):
            continue
        for fn in (current, prototype):
            for rep in range(a.repeats):          # PR #369 E's minor 1: repeats; a high load at the start: again
                for attempt in range(RETRIES + 1):
                    load0 = os.getloadavg()[0]
                    r = fn(row, kind, n, a.steps, a.warm)
                    r.update(load_avg_1min_at_start=load0, repeat=rep, attempt=attempt,
                             load_high=load0 > LOAD_MAX)
                    if load0 <= LOAD_MAX:
                        break
                rows.append(r)
                print("done", r["method"], row, kind, n, rep, "%.4f s/step" % r["split"]["step"]["mean"],
                      "load %.1f" % load0, flush=True)
    meta = dict(K._meta(), machine=platform.machine(), steps=a.steps, warm=a.warm,
                note="one thread, sequential; the means leave out the first `warm` steps; the prototype's inner "
                     "viscous solver (diagonal-PCG) is not the current's kind (multigrid): its time is recorded, "
                     "not read as a cost ratio (design/319 12.7, 12.13)")
    with open(a.out, "w") as fh:
        json.dump({"meta": meta, "rows": rows}, fh, indent=1)


if __name__ == "__main__":
    main()
