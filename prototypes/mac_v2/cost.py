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

Configurations (12.7; PR #369 D's decision): W2 (the band, ratio 1000, U = (1, 0), inviscid and viscous) at N = 64,
128 with dt = 0.25 h; W3 (1000, 55), Couette and Poiseuille, the interface on a face, N = 64, 128 with dt = 0.069 / N
(read: the transport time; W3's viscous iteration counts side by side, not as a ratio; W2's viscous solve has a zero
right-hand side); W1 (design/168 3, n = (0, 1), the translation, dt =
0.25 h) at N = 32, 64 with the tolerance 1e-10 and N = 64 with 1e-12 -- of the production's runs only W1 N = 64 at
1e-12 has outer Schur iterations (read: the pressure time as a ratio only where the prototype's pressure solves were
used, i.e. in practice that one run; the outer iteration count recorded; the viscous iteration counts side by side,
never as a ratio); W2 with U = (1, 0.37), viscous, N = 64,
128 (a record: every pressure call's right-hand side over the stage tolerance, its iterations and whether it was used,
i.e. whether the stage made an outer iteration -- a solve not used is the cost of the stage's construction, the
preconditioner called once before the loop, not of the solver's speed). Each run takes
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
         ("W3", "couette", 64), ("W3", "couette", 128), ("W3", "poiseuille", 64), ("W3", "poiseuille", 128),
         ("W1", "shear", 32), ("W1", "shear", 64),                    # PR #369 D's decision 2
         ("W1", "shear_tol1e-12", 64),        # the production's W1 run with outer iterations (tolerance 1e-12)
         ("W2", "oblique", 64), ("W2", "oblique", 128))               # D's decision 3: U = (1, 0.37), a record
# PR #369 D's decision 1-3: the parts read (as a ratio) per configuration; the others are recorded only
READ = {("W2", "inviscid"): ("transport",), ("W2", "viscous"): ("transport",),     # PR #371: W2's viscous solve: 0
        ("W3", "couette"): ("transport", "viscous_iterations"), ("W3", "poiseuille"): ("transport", "viscous_iterations"),
        ("W1", "shear"): ("pressure", "outer"), ("W1", "shear_tol1e-12"): ("pressure", "outer"),
        ("W2", "oblique"): ()}
W1_TOL = {"shear": 1e-10, "shear_tol1e-12": 1e-12}
W2_U = {"inviscid": (1.0, 0.0), "viscous": (1.0, 0.0), "oblique": (1.0, 0.37)}
W2_VISCOUS = {"inviscid": False, "viscous": True, "oblique": True}
DT_FULL, RAMP_MAX = 0.999, 400
STAGE_TOL = 1e-10            # the stage's tolerance (h max|D U| <= tol uref, uref = 1); W1_TOL for W1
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
def prototype(row, kind, n, steps=STEPS, warm=WARM, skip=0):
    """The prototype's run of runs2.w2 / w3 / W1 for ``skip + steps`` steps, every step's parts timed; the first
    ``skip`` steps (to reach the current's measured start time, PR #369 C / E minor) are not measured."""
    from prototypes.mac_v2 import runs2, s1
    from prototypes.mac_v2.tp import StageSolver, TwoPhaseGrid
    from prototypes.mac_v2.transport import Transport

    acc, per_step, grids, calls, stage_no = {}, [], [], [], [0]
    stage_tol = [W1_TOL.get(kind, STAGE_TOL)]
    stack = contextlib.ExitStack()

    def poisson_wrap(orig):                   # D's decision 3: every pressure call's right-hand side and iterations
        def f(self, cu, cv, rhs, tol):
            it0 = self.stats["poisson_iterations"]
            z = orig(self, cu, cv, rhs, tol)
            rm = float(np.abs(rhs).max())        # rhs = -r (the divergence residual); the stage stops at h max|r| <= tol
            calls.append({"stage": stage_no[0], "step": len(per_step) + 1, "rhs_max": rm, "rhs_over_stage_tol": self.h * rm / stage_tol[0],
                          "iterations": self.stats["poisson_iterations"] - it0})
            return z
        return f
    stack.enter_context(_patched(TwoPhaseGrid, "poisson", poisson_wrap))

    def solve_mark(orig):
        def f(self, *a, **k):
            stage_no[0] += 1
            n0 = len(self.g.stats["stage_outer"])
            try:
                return orig(self, *a, **k)
            finally:
                out = self.g.stats["stage_outer"][n0:]
                used = bool(out and out[0] >= 1)          # the preconditioner's solves are used only if outer >= 1
                for c in calls:
                    if c["stage"] == stage_no[0]:
                        c["outer"], c["used"] = (out[0] if out else None), used
        return f
    stack.enter_context(_patched(s1, "advect_rate", _timed(acc, "transport")))
    stack.enter_context(_patched(Transport, "step", _timed(acc, "transport")))
    stack.enter_context(_patched(StageSolver, "solve", _timed(acc, "stage")))
    stack.enter_context(_patched(StageSolver, "solve", solve_mark))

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
            rec = runs2.w2(n=n, U=W2_U[kind], viscous=W2_VISCOUS[kind], t_end=(skip + steps) * 0.25 * h)
        elif row == "W1":
            rec = _w1_prototype(n, skip + steps, tol=W1_TOL[kind])
        else:
            from cases.r0_layers_exact import Layers

            ex = Layers(kind, 0.5, rho=(1.0, 1e-3), mu=(1.0, 1.0 / 55.0), drive="force")
            rec = runs2.w3(kind=kind, n=n, fractions=((skip + steps) * (0.069 / n) / ex.slowest_time(),))
    dt = rec["dt"]
    meas = per_step[skip:]
    t_window = [(skip + warm) * dt, (skip + len(meas)) * dt]     # the measured steps' [start, end] times
    return {"method": "prototype", "row": row, "kind": kind, "n": n, "dt": dt, "steps": len(meas),
            "skip_steps": skip, "steps_planned": steps, "t_window": t_window, "blew": rec.get("blew"), "seconds": time.time() - t0,
            "split": _summary(meas, warm, PARTS_PROTO, ("pressure_iterations", "pressure_calls",
                                                           "outer_iterations", "inner_iterations", "stages")),
            "pressure_calls": _calls_summary([c for c in calls if c["step"] > skip + warm]), "per_step": meas}


def _calls_summary(calls):
    """D's decision 3: the pressure calls' right-hand side over the tolerance, iterations, and whether used."""
    if not calls:
        return {"calls": 0}
    used = [c for c in calls if c.get("used")]
    ratio = np.array([c["rhs_over_stage_tol"] for c in calls])
    return {"calls": len(calls), "calls_used": len(used), "calls_unused": len(calls) - len(used),
            "iterations_total": int(sum(c["iterations"] for c in calls)),
            "iterations_used": int(sum(c["iterations"] for c in used)),
            "rhs_over_stage_tol_median": float(np.median(ratio)), "rhs_over_stage_tol_max": float(ratio.max()),
            "iterations_max": int(max(c["iterations"] for c in calls))}


def _w1_prototype(n, steps, tol=1e-10):
    """runs2.w1's set-up (design/168 3: n = (0, 1), the translation (1, 0.37), dt = 0.25 h) for ``steps`` steps."""
    from cases.r0_shear import MU, RHO, Shear
    from prototypes.mac_v2.s1 import S1TwoPhase
    from prototypes.mac_v2.tp import TwoPhaseGrid

    ex = Shear(n=(0, 1), U=(1.0, 0.37))
    g = TwoPhaseGrid(n, "periodic", rho=RHO, mu=MU)
    f = ex.fraction_cells(n, 0.0)
    u0, v0 = ex.velocity_cells(n, 0.0)
    u, v = np.array(u0, float), np.array(v0, float)
    dt = 0.25 / n
    I = S1TwoPhase(g, tol=tol, uref=1.0)
    blew = None
    try:
        for s in range(steps):
            f, u, v = I.step(f, u, v, s * dt, dt)
    except RuntimeError as exc:
        blew = repr(exc)[:150]
    return {"dt": dt, "blew": blew}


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
    if row == "W1":
        from basilisk_cupy import BoundaryConditions as B
        from cases.r0_shear import MU, RHO, Shear

        ex = Shear(n=(0, 1), U=(1.0, 0.37))
        ns = CenteredNS(grid, periodic=(0, 1), tolerance=W1_TOL[kind], mu=MU[0])
        ns.DT = dt = 0.25 * h
        tp = TwoPhase(ns, CellField.from_interior(grid, grid.xp.asarray(ex.fraction_cells(n, 0.0)), B.periodic(2)),
                      rho1=RHO[0], rho2=RHO[1], mu1=MU[0], mu2=MU[1], conserving=True)
        u0, v0 = ex.velocity_cells(n, 0.0)
        ns.u[0].interior = grid.xp.asarray(u0)
        ns.u[1].interior = grid.xp.asarray(v0)
        return ns, tp, dt
    if row == "W2":
        viscous = W2_VISCOUS[kind]
        mu = (1e-2, 1e-2 / 55.0) if viscous else (0.0, 0.0)
        ns = CenteredNS(grid, periodic=(0, 1), tolerance=1e-10, mu=mu[0] if viscous else None)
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
        ns.u[0].interior[...] = W2_U[kind][0]
        ns.u[1].interior[...] = W2_U[kind][1]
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
        dts, ts = [], []
        for _ in range(steps):
            c0 = {k: (v["solves"], v["cycles_total"]) for k, v in solves.items()}
            acc.clear()
            s0 = time.perf_counter()
            ns.step()
            d = time.perf_counter() - s0
            dts.append(ns.clock.dt)
            ts.append(ns.clock.t)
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
            "dt_full": min(dts) >= DT_FULL * dt * (1 - 1e-12), "ramp_steps": ramp, "steps": len(per_step), "steps_planned": steps,
            "t_start": ts[0] - dts[0], "t_window": [ts[warm] - dts[warm] if warm < len(ts) else None, ts[-1]],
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
        skip = 0
        for fn in (current, prototype):
            for rep in range(a.repeats):          # PR #369 E's minor 1: repeats; a high load at the start: again
                discarded = []
                for attempt in range(RETRIES + 1):
                    load0 = os.getloadavg()[0]
                    r = (fn(row, kind, n, a.steps, a.warm) if fn is current
                         else fn(row, kind, n, a.steps, a.warm, skip))
                    r.update(load_avg_1min_at_start=load0, repeat=rep, attempt=attempt,
                             load_high=load0 > LOAD_MAX)
                    if load0 <= LOAD_MAX:
                        break
                    if attempt < RETRIES:         # E's re-check minor 2: the discarded attempts kept (time, load)
                        discarded.append({"attempt": attempt, "load_avg_1min_at_start": load0,
                                          "step_mean": r["split"]["step"]["mean"], "seconds": r["seconds"]})
                r["discarded_attempts"] = discarded
                rows.append(r)
                if fn is current and rep == 0:    # the prototype starts its measured steps at the current's t
                    skip = int(round(r["t_start"] / r["dt"]))
                print("done", r["method"], row, kind, n, rep, "%.4f s/step" % r["split"]["step"]["mean"],
                      "load %.1f" % load0, flush=True)
    meta = dict(K._meta(), machine=platform.machine(), steps=a.steps, warm=a.warm, load_max=LOAD_MAX,
                note=NOTE)
    with open(a.out, "w") as fh:
        json.dump({"meta": meta, "rows": rows, "reading": read(rows)}, fh, indent=1)


NOTE = ("one thread, sequential; the means leave out the first `warm` steps. Read as a ratio (prototype / current) "
        "only: W2 U = (1, 0) and W3 -- the transport time; W1 -- the pressure time, only in a run whose stages made "
        "outer iterations (the prototype's pressure solves used; in practice N = 64 at 1e-12), with the outer "
        "iteration count recorded (the current has none) (PR #369 D's decision, E's re-check). The viscous "
        "iteration counts of W3 are put side by side, not as a ratio (diagonal-PCG iterations vs multigrid cycles). "
        "W2's viscous solve has a zero right-hand side (PR #371). NOT read: the pressure and the outer iteration in "
        "W2 U = (1, 0) / W3 (close to trivial there: outer 0, one cycle), anything in W2 U = (1, 0.37) (a record; "
        "the pressure calls' right-hand side / tolerance, iterations and use recorded), the whole step's time, and "
        "the viscous time (the prototype's diagonal-PCG is not the current's multigrid kind; design/319 12.7, "
        "12.13). The two 'pressure' parts differ in role and tolerance (the current: the whole project, 1e-10; the "
        "prototype: the preconditioner's multigrid Poisson, relative 1e-6). The current is measured after its dt ramp; "
        "the prototype is advanced unmeasured to the current's start time (skip_steps = round(t_start / dt) of the "
        "current's first repeat) and then measured over the same number of steps; both records carry t_window "
        "(the measured steps' start and end times; PR #369 C / E minor). "
        "Rows with load_high (the 1-minute load over load_max at the start after the retries) are left out of the "
        "reading (PR #369 E's re-check minor 2). V-2's flows have little pressure work: these records do not stand "
        "for the pressure / outer cost of a general two-phase flow (V-3).")


def read(rows):
    """The reading (PR #369 D, E): per configuration and method, the median over the repeats (load_high left out)
    of the parts' means; the ratio prototype / current only for the parts READ names."""
    out = []
    for row, kind, n in CASES:
        sel = {m: [r for r in rows if (r["row"], r["kind"], r["n"], r["method"]) == (row, kind, n, m)]
               for m in ("prototype", "current")}
        if not any(sel.values()):
            continue
        ent = {"row": row, "kind": kind, "n": n, "read": list(READ[(row, kind)])}
        for m, rs in sel.items():
            ok = [r for r in rs if not r.get("load_high") and (m == "prototype" or r.get("dt_full"))
                  and not r.get("blew") and r.get("steps") == r.get("steps_planned", r.get("steps"))]
            ent[m] = {"repeats": len(rs), "used": len(ok),       # PR #369 C's minor 1: broken / short runs left out
                      "left_out_broken_or_short": sum(1 for r in rs if r.get("blew")
                                                      or r.get("steps") != r.get("steps_planned", r.get("steps")))}
            if not ok:
                continue
            for key in ok[0]["split"]:
                v = ok[0]["split"][key]
                if isinstance(v, dict) and v.get("mean") is not None:
                    ent[m][key] = float(np.median([r["split"][key]["mean"] for r in ok]))
            if m == "prototype":
                ent[m]["pressure_calls_used"] = int(np.median([r["pressure_calls"].get("calls_used", 0) for r in ok]))
        P, C = ent["prototype"], ent["current"]
        ratios = {}
        for part in READ[(row, kind)]:
            if part == "viscous_iterations":
                a_, b_ = P.get("inner_iterations"), C.get("viscous_cycles")
            elif part == "outer":
                a_, b_ = P.get("outer_iterations"), None                  # the current has no outer iteration
            else:
                a_, b_ = P.get(part), C.get(part)
            ent_r = {"prototype": a_, "current": b_, "ratio": (a_ / b_ if (a_ is not None and b_) else None)}
            if part == "viscous_iterations":     # PR #369 E's re-check important 2: different solvers' iterations
                ent_r.update(ratio=None, note="side by side only: diagonal-PCG iterations vs multigrid cycles")
            if part == "pressure":                # C's minor 3: the two parts differ in role and tolerance
                ent_r["note"] = ("the current: the whole project (one call, its tolerance); the prototype: the "
                                 "preconditioner's multigrid Poisson (relative 1e-6), divergence / gradient in "
                                 "stage_other")
                if not P.get("pressure_calls_used"):     # E's re-check important 1, C's important 1 (b)
                    ent_r.update(ratio=None, note="not measurable here: no outer iteration, no pressure solve used")
            ratios[part] = ent_r
        ent["ratios"] = ratios
        out.append(ent)
    return out


if __name__ == "__main__":
    main()
