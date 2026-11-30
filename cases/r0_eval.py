"""#168 (design/168_r0_tests.md, approved by B on 2026-11-28): the entry point of R0's pass/fail tests. The definitions
(set-ups, grids, times, quantities, thresholds) are design/168's, fixed before any measurement; this module only runs
them for a configuration and writes the numbers and the verdicts to JSON.

    python -m cases.r0_eval --config r0 [--rows R2,R6 | all] [--quick] [--stress] [--np 24] --out <json>

Configurations (design/168 section 1; ``--config`` also takes a JSON object of these keys):
  basilisk         the existing scheme (i): Basilisk-compatible defaults, non-conserving (two-phase.h's properties)
  conserving-base  the existing scheme (ii): the conserving transport before the R0 changes (filtered=False)
  r0               the conserving transport with the library's R0 options (conserving_consistent,
                   conserving_slope_limit = 3, project_start)
  keys: conserving, fixes, project_start, face_density ("smooth" | "mean", only where an asset takes it),
        viscosity_mean ("arithmetic" | "harmonic"), time ("c": the library's time integration; #179's are not in
        the library)

Every TwoPhase built inside a run gets the configuration through a patch of TwoPhase.__init__ (the assets build
their solvers themselves). A row that cannot run yet is written as "missing" with the reason (design/168 section 7).
``--quick``: the coarsest grid / shortest run of every row (the regression test, no verdict).

#264 (design/264 section 7, design/168 R5 / R6 / R7; the user's decision (b)): R5 and R6 add, per placement, one
compound job (keys ``R5z|...``, ``R6z|...``; R6's extended record ``R6zx|...``) with the unperturbed run, the
seeded pair (eps, 10 eps) and its retries (cases/r0_eval_seeded.py); the placement is PASS only if the fixed
reading (F1) and the seeded test (F2) both are, and every placement that is not PASS gets its breakdown (I / A /
X). R7 adds the three runs with the 1e-12 spread perturbation (seeds 1, 2, 3) at the four other positions
(``R7m|...``; the centre's are the spread runs ``R7s|...``) and reads the same comparison on their median. Not in
``--quick``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

CONFIGS = {
    "basilisk": {"conserving": False, "fixes": False, "project_start": False},
    "conserving-base": {"conserving": True, "fixes": False, "project_start": False},
    "r0": {"conserving": True, "fixes": True, "project_start": True},
    # #168 / #252: r0 with the viscous multigrid's coarse density the minimum (PR #274; the discrete equations unchanged)
    "r0-min": {"conserving": True, "fixes": True, "project_start": True, "viscous_rho_coarsening": "min"},
}
DEFAULTS = {"face_density": "smooth", "viscosity_mean": "arithmetic", "time": "c", "tolerance": 1e-10}
MU = (1e-2, 1e-2 / 55.0)                     # design/168 section 1: water / air ratio of the viscosities
TOL_LEVEL = 1e-8                             # "the tolerance's level" (velocities, divergence)
ROUND_LEVEL = 1e-11
SPREAD_TOL = (1e-8, 1e-12)                   # with the default 1e-10: the three tolerances of "equivalent"
SPREAD_SEEDS = (1, 2, 3)                     # three 1e-12 random perturbations of the initial velocity
DROP_OFFSETS = ((0.0, 0.0), (0.5, 0.0), (0.3, 0.2), (0.25, 0.25), (0.1, 0.4))     # R7 (cells)


def config(spec):
    c = dict(DEFAULTS)
    if isinstance(spec, dict):
        c.update(spec)
        c.setdefault("name", "custom")
    elif spec in CONFIGS:
        c.update(CONFIGS[spec])
        c["name"] = spec
    else:
        c.update(json.loads(spec))
        c.setdefault("name", "custom")
    return c


@contextlib.contextmanager
def configured(conf, tolerance=None):
    """Every TwoPhase (and subclass) built inside gets ``conf`` (and the solver the run's tolerance: E3)."""
    from basilisk_cupy.interface import two_phase

    init = two_phase.TwoPhase.__init__

    def patched(self, ns, f, **k):
        k = dict(k)
        if not conf["conserving"]:
            k = {a: b for a, b in k.items() if not a.startswith("conserving_")}
        k["conserving"] = bool(conf["conserving"])
        k.pop("conserving_stale_ghosts", None)                     # never: the library's ghosts (#154)
        if conf["conserving"] and conf.get("fixes"):
            k.update(conserving_consistent=True, conserving_slope_limit=3.0)
        k["filtered"] = bool(conf.get("filtered", False))
        init(self, ns, f, **k)
        _REG[id(ns)] = self
        if tolerance is not None:
            ns.tolerance = tolerance
        ns.project_start = bool(conf.get("project_start", False))
        if conf.get("viscous_rho_coarsening"):     # #252: the solver's built-in viscous path (PR #274's docstring)
            ns.viscous_rho_coarsening = conf["viscous_rho_coarsening"]
        if not conf["conserving"]:                # B (#168, #142): the walls' normal face velocity fixed to 0
            from basilisk_cupy.boundary import SIDE_NAMES

            for side_name, (ax, _) in SIDE_NAMES.items():
                if ax < ns.grid.ndim and ax not in ns.periodic and side_name not in ns.uf_normal:
                    ns.uf_normal[side_name] = 0.0
        if conf.get("viscosity_mean") == "harmonic" and (k.get("mu1") or k.get("mu2")):
            from cases.r0_shear import harmonic_viscosity

            harmonic_viscosity(ns, self)

    two_phase.TwoPhase.__init__ = patched
    try:
        yield
    finally:
        two_phase.TwoPhase.__init__ = init


# --- the configurations' check (E3) -----------------------------------------------------------------------------------
CONF_KEYS = {"name", "conserving", "fixes", "project_start", "face_density", "viscosity_mean", "time", "tolerance",
             "filtered", "viscous_rho_coarsening"}
CONF_VALUES = {"face_density": ("smooth", "mean"), "viscosity_mean": ("arithmetic", "harmonic"), "time": ("c",),
               "conserving": (True, False), "fixes": (True, False), "project_start": (True, False),
               "filtered": (True, False), "viscous_rho_coarsening": ("mean", "harmonic", "min")}
# the cases that build the configuration's face density themselves (r0_parts.two_phase; hydrostatic's ``kind``)
FACE_DENSITY_MEAN = {"drop_translation", "static_drop", "shear_layer", "bubble", "hydrostatic"}


class NotApplicable(Exception):
    """The configuration can not be applied to this case: the run is NOT RUN (never a silent default)."""


def check_config(conf):
    unknown = set(conf) - CONF_KEYS
    if unknown:
        raise ValueError("unknown configuration keys: %s" % sorted(unknown))
    for k, allowed in CONF_VALUES.items():
        if k in conf and conf[k] not in allowed:
            raise ValueError("configuration %s = %r is not implemented (allowed: %s)" % (k, conf[k], allowed))
    t = conf.get("tolerance")
    if not (isinstance(t, float) and t > 0):
        raise ValueError("configuration tolerance must be a positive float, got %r" % (t,))
    return conf


# --- the per-step monitor (E2, E7, E8): every case, every step ---------------------------------------------------------
_REG = {}            # id(ns) -> the TwoPhase built on it (set by ``configured``)
SPEED_CAP = 1e6      # #252: max|u| > SPEED_CAP max(u_ref, 1) stops the run as diverged


class Diverged(Exception):
    """A run stopped by the monitor (#252: the viscous multigrid diverged, the time step shrinks and the run would not
    end): non-finite values, max|u| above the cap, or a multigrid solve at its iteration limit with its residual grown.
    Recorded as ``diverged`` and judged FAIL (never PASS, never an endless wait)."""


def _divergence(ns, mon, umax, finite_values):
    from basilisk_cupy.linear.multigrid import NITERMAX

    if not finite_values:
        return "non-finite"
    if umax > SPEED_CAP * max(mon.get("uref", 1.0), 1.0):
        return "speed %.3g > %.0e max(u_ref, 1)" % (umax, SPEED_CAP)
    for name in ("mgu", "mgp", "mgpf"):
        st = getattr(ns, name, None)
        if st is not None and st.i >= NITERMAX and st.resa > st.resb:
            return "%s: %d cycles, residual %.3g -> %.3g" % (name, st.i, st.resb, st.resa)
    return None


# --- every multigrid solve of a run (#168 C1, #252): counted, its residual against its tolerance ---------------------
SOLVE_SITES = (("basilisk_cupy.linear.viscosity", "viscous"), ("basilisk_cupy.terms.viscous", "viscous"),
               ("basilisk_cupy.linear.poisson", "pressure"), ("basilisk_cupy.linear.defect_correction", "pressure"))


def _new_solve_record():
    return {"solves": 0, "unconverged": 0, "at_limit": 0, "nonfinite": 0, "max_cycles": 0, "cycles_total": 0,
            "max_residual": 0.0,
            "max_residual_over_tolerance": 0.0, "first_unconverged_step": None, "unconverged_steps": 0}


@contextlib.contextmanager
def solves_recorded(rec, clock_of=None):
    """``mg_solve`` wrapped at every module that calls it (the viscous solves, the projections, the first
    projection; a configuration's own ``ns.viscous`` goes through the same function): each solve counted by kind;
    unconverged = the final residual above its tolerance or non-finite. ``rec`` gets {"viscous": ..., "pressure":
    ...}. ``clock_of()`` gives the current step (for the first unconverged step)."""
    import importlib

    from basilisk_cupy.linear.multigrid import NITERMAX

    saved = []
    for modname, kind in SOLVE_SITES:
        mod = importlib.import_module(modname)
        orig = mod.mg_solve
        r = rec.setdefault(kind, _new_solve_record())

        def solve(*a, _orig=orig, _r=r, **k):
            st = _orig(*a, **k)
            _r["solves"] += 1
            _r["max_cycles"] = max(_r["max_cycles"], st.i)
            _r["cycles_total"] = _r.get("cycles_total", 0) + st.i     # design/264 9.9.2: the iterations per stage
            _r["at_limit"] += st.i >= k.get("nitermax", NITERMAX)
            fin = math.isfinite(st.resa)
            _r["nonfinite"] += not fin
            if fin:
                _r["max_residual"] = max(_r["max_residual"], st.resa)
                if st.tolerance > 0:
                    _r["max_residual_over_tolerance"] = max(_r["max_residual_over_tolerance"],
                                                            st.resa / st.tolerance)
            if not (fin and st.resa <= st.tolerance):
                _r["unconverged"] += 1
                step = clock_of() if clock_of else None
                if _r["first_unconverged_step"] is None:
                    _r["first_unconverged_step"] = step
                if _r.get("_last") != step:
                    _r["unconverged_steps"] += 1
                _r["_last"] = step
            return st

        saved.append((mod, orig))
        mod.mg_solve = solve
    try:
        yield rec
    finally:
        for mod, orig in saved:
            mod.mg_solve = orig
        for r in rec.values():
            r.pop("_last", None)


_CURRENT = {"step": None}
_PROBE = {"p": None}      # #264: cases.r0_eval_seeded.Probe of the current run (the perturbation after start())
_UREF = {"v": None}       # #264 (design/264 8.1): the placement's U_ref for a run with a perturbed initial velocity


def placement_uref(fn, kw):
    """design/264 8.1: a run whose initial velocity carries the 1e-12 spread perturbation (``perturb``) uses the
    U_ref of the same placement without it: the uniform flow's speed |U| (static_drop), else 1 (at rest)."""
    if not kw.get("perturb"):
        return None
    sp = math.hypot(*kw.get("U", (0.0, 0.0)))
    return sp if sp > 0 else 1.0


def _monitor_step(ns, mon):
    from basilisk_cupy.backend import to_numpy

    u = [to_numpy(c.interior) for c in ns.u.components]
    tp = _REG.get(id(ns))
    h2 = float(np.prod(ns.grid.h))
    if tp is not None:
        f = to_numpy(tp.f.interior)
        lin = bool(getattr(tp, "conserving", False) and getattr(tp, "conserving_consistent", False))
        c = f if lin else np.clip(f, 0.0, 1.0)
        rho = c * (tp.rho1 - tp.rho2) + tp.rho2
        rc = np.clip(f, 0.0, 1.0) * (tp.rho1 - tp.rho2) + tp.rho2
        mass = float(f.sum())
        if lin and hasattr(tp, "rho_floor_hits"):         # #174: the D1 floor count in every record
            mon["rho_floor_hits"] = int(tp.rho_floor_hits)
    else:
        rho = rc = np.ones_like(u[0])
        mass = None
    P = np.array([float((rho * x).sum()) for x in u]) * h2
    M = float(rho.sum()) * h2
    ke = 0.5 * float((rc * sum(x * x for x in u)).sum()) * h2
    umax = float(np.sqrt(sum(x * x for x in u)).max())   # the largest speed (#168 minor 3: not a component)
    fx, fy = (to_numpy(cc) for cc in ns.uf.components)
    nx, ny = ns.grid.n
    dx = fx[1:nx + 1, :] - fx[:nx, :]
    dy = fy[:, 1:ny + 1] - fy[:, :ny]
    div = float(np.abs(dx + dy).max())                    # h div u_f (the face-velocity differences of a cell)
    vals = (umax, ke, div, *P) + ((mass,) if mass is not None else ())
    ok = all(math.isfinite(v) for v in vals)
    if not ok:
        mon["nan"] = True
        mon.setdefault("nan_at", (float(ns.clock.t), ns.clock.i))
    if "P0" not in mon:
        ov = mon.get("uref_placement")                   # #264 (design/264 8.1): a perturbed run's U_ref
        mon.update(P0=P.tolist(), M=M, mass0=mass, ke0=ke,
                   uref=ov if ov is not None else (umax if umax > 0 else 1.0),
                   uref_source="placement (design/264 8.1)" if ov is not None else "initial speed")
        d0 = div / mon["uref"]                           # design/168 1: the divergence includes t = 0 (after start;
        mon["divergence_t0"] = d0                        # #247 E's Major 1, judge version 2026-11-30i)
        mon["divergence_max"] = d0 if not math.isfinite(d0) else max(mon.get("divergence_max", -math.inf), d0)
        return
    why = _divergence(ns, mon, umax, ok)
    if why is not None:
        mon["diverged"] = {"reason": why, "t": float(ns.clock.t), "step": ns.clock.i, "umax": umax}
        mon["t"], mon["steps"] = float(ns.clock.t), ns.clock.i
        raise Diverged(why)
    uref = mon["uref"]
    dP = float(np.hypot(*(P - np.array(mon["P0"])))) / (mon["M"] * uref)
    dm = abs(mass - mon["mass0"]) / mon["mass0"] if mass is not None and mon["mass0"] else None
    ker = ke / mon["ke0"] - 1.0 if mon["ke0"] > 0 else None
    for k, v in (("momentum", dP), ("mass", dm), ("ke_increase", ker), ("umax", umax), ("divergence", div / uref)):
        if v is None:
            continue
        mon[k + "_max"] = v if not math.isfinite(v) else max(mon.get(k + "_max", -math.inf), v)
    mon["t"], mon["steps"], mon["dt_last"] = float(ns.clock.t), ns.clock.i, float(ns.clock.dt)
    mon["dt_min"] = min(mon.get("dt_min", math.inf), float(ns.clock.dt))
    mon["series"].append((float(ns.clock.t), umax, dP, div / uref, ker, dm))


@contextlib.contextmanager
def monitored(mons):
    from basilisk_cupy.time import basilisk_centered as bcm

    orig_start, orig_step = bcm.CenteredNS.start, bcm.CenteredNS.step

    def start(self, *a, **k):
        r = orig_start(self, *a, **k)
        p = _PROBE["p"]
        if p is not None:                                 # #264: after start(), before the first step
            p.start(self)
        ov = _UREF["v"]
        if p is not None and p.eps > 0 and getattr(p, "uref_placement", None) is not None:
            ov = p.uref_placement                         # the unperturbed field's (design/264 8.1)
        self._mon = {"series": [], "tolerance": self.tolerance, "uref_placement": ov,
                     "two_phase": type(_REG[id(self)]).__name__ if id(self) in _REG else None}
        mons.append(self._mon)
        _monitor_step(self, self._mon)                    # the initial state
        return r

    def step(self, *a, **k):
        _CURRENT["step"] = self.clock.i + 1
        r = orig_step(self, *a, **k)
        if _PROBE["p"] is not None:
            _PROBE["p"].step(self)
        if getattr(self, "_mon", None) is not None:
            _monitor_step(self, self._mon)
        return r

    bcm.CenteredNS.start, bcm.CenteredNS.step = start, step
    try:
        yield
    finally:
        bcm.CenteredNS.start, bcm.CenteredNS.step = orig_start, orig_step


def _target(fn, kw, out):
    """(t_target, steps_target) of a case (E2: every case reports where it had to arrive)."""
    if fn in ("r1", "r1b"):
        return 0.5, None
    if fn in ("hydrostatic", "vortex", "capwave", "shear_layer"):
        return kw.get("t_end", {"hydrostatic": 1.0, "vortex": 0.25, "capwave": 4.03, "shear_layer": 2.0}[fn]), None
    if fn == "free_stream":
        return None, kw.get("steps", 600)
    if fn == "oblique_shear":
        return (out["T"] * max(kw.get("samples", (0.25, 0.5, 1.0)))) if out.get("T") else None, None
    if fn == "layers":
        return (out["tau"] * max(kw.get("fractions", (0.25, 0.5, 1.0)))) if out.get("tau") else None, None
    if fn == "events":
        return 0.25, None
    if fn == "static_drop":
        return (None, kw["steps"]) if kw.get("steps") else (kw.get("t_end", 1.0), None)
    if fn == "drop_translation":
        return kw.get("periods", 10) / abs(kw.get("U", (1.0, 0.0))[0]), None
    if fn == "bubble":
        return kw.get("T", 3.0), None
    return None, None


def _complete(fn, kw, out, mons):
    """completion: reached the target, no NaN in any monitored run, no program error."""
    t_target, s_target = _target(fn, kw, out)
    last = mons[-1] if mons else {}
    nan = any(m.get("nan") for m in mons)
    reached = None
    if mons and t_target is not None and "t" in last:
        reached = all(m.get("t", 0.0) >= t_target * (1 - 1e-9) - 1e-12 for m in mons)
    elif mons and s_target is not None and "steps" in last:
        reached = all(m.get("steps", 0) >= s_target for m in mons)
    return {"t_target": t_target, "steps_target": s_target, "t": last.get("t"), "steps": last.get("steps"),
            "reached": reached, "nan": nan, "runs": len(mons)}


def _summary(mons):
    keys = ("momentum_max", "mass_max", "ke_increase_max", "umax_max", "divergence_max", "divergence_t0", "dt_min",
            "dt_last", "rho_floor_hits")
    out = {}
    for k in keys:
        vals = [m.get(k) for m in mons if m.get(k) is not None]
        if not vals:
            continue
        out[k] = (math.nan if any(not math.isfinite(v) for v in vals) else
                  (min(vals) if k == "dt_min" else max(vals)))
    out["tolerance"] = [m.get("tolerance") for m in mons]
    out["uref"] = [m.get("uref") for m in mons]          # #264 (E's M1): the divergence's normalisation, per run
    out["uref_source"] = [m.get("uref_source") for m in mons]
    absd = [m["divergence_max"] * m["uref"] for m in mons if m.get("divergence_max") is not None and m.get("uref")]
    if absd:                                             # h max|div u_f| without the normalisation
        out["divergence_abs_max"] = math.nan if any(not math.isfinite(v) for v in absd) else max(absd)
    out["two_phase"] = [m.get("two_phase") for m in mons]
    out["series"] = [m["series"][:: max(1, len(m["series"]) // 400)] for m in mons]
    return out


# --- the runs (each one job; the worker enters ``configured`` and ``monitored``) ----------------------------------------
def run_one(conf, fn, kw):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if fn == "seeded":                                   # #264: U, then the seeded pair (and its retries), one job
        from cases.r0_eval_seeded import run_seeded

        try:
            return run_seeded(conf, **kw)
        except Exception as exc:  # noqa: BLE001  (a program error of the compound job: INVALID, run again on resume)
            import traceback

            return {"seeded": True, "fn": "seeded", "args": dict(kw), "error": repr(exc)[:300],
                    "traceback": traceback.format_exc()[-1500:]}
    import warnings

    warnings.filterwarnings("ignore")
    t0 = time.time()
    args = {k: (list(v) if isinstance(v, tuple) else v) for k, v in kw.items()}
    tol = kw.get("tolerance") or conf.get("tolerance")
    mons = []
    out = {}
    solves = {}
    _CURRENT["step"] = 0
    _UREF["v"] = placement_uref(fn, kw)
    try:
        check_config(conf)
        if conf["face_density"] == "mean" and fn not in FACE_DENSITY_MEAN:
            raise NotApplicable("face_density = mean is not built by the case %s" % fn)
        with configured(conf, tolerance=tol), monitored(mons), solves_recorded(solves,
                                                                                 lambda: _CURRENT["step"]):
            out = _dispatch(conf, fn, dict(kw))
    except NotApplicable as exc:
        out = {"not_run": str(exc)}
    except Diverged as exc:                              # #252: stopped by the monitor, judged FAIL
        out = {"failed": "diverged: %s" % exc}
    except Exception as exc:  # noqa: BLE001  (a program error: INVALID, never "diverged")
        import traceback

        out = {"error": repr(exc)[:300], "traceback": traceback.format_exc()[-1500:]}
    if fn == "hydrostatic" and "history" in out:         # R5's values kept with the run (judged again later)
        h = {round(x["t"], 6): x for x in out["history"]}
        out["u_t1"] = h.get(1.0, {}).get("cells")
        out["u_t20"] = h.get(20.0, {}).get("cells")
    if fn == "capwave" and out.get("amplitude"):
        out["wave_errors"] = _wave_errors(out)            # against the reference of its height (R9)
    if solves:                                           # #168 C1: every solve's convergence kept with the run
        out["solves"] = solves
        if any(v.get("unconverged") or v.get("nonfinite") for v in solves.values()) and \
                any(m.get("diverged") for m in mons):
            out["diverged_with_unconverged_solves"] = True   # E's minor 3: FAIL, but a solve failed too
    div = [m["diverged"] for m in mons if m.get("diverged") and m["diverged"]["reason"] != "non-finite"]
    if div:                                              # also when the case caught the exception as "failed"
        out["diverged"] = div
    if "not_run" not in out and "error" not in out:
        out["completion"] = _complete(fn, kw, out, mons)
        out["monitor"] = _summary(mons)
    out["seconds"] = time.time() - t0
    out["fn"], out["args"], out["tolerance"] = fn, args, tol
    return out


def _parts(name):
    from cases import r0_parts

    return getattr(r0_parts, name)


def _dispatch(conf, fn, kw):
    if fn == "r1":
        return _r1(conf, **kw)
    if fn == "r1b":
        return _r1b(conf, **kw)
    if fn == "hydrostatic":
        from cases.r0p2_pressure_momentum import hydrostatic

        kw.pop("tolerance", None)
        return hydrostatic(conserving=conf["conserving"], **kw)
    if fn == "vortex":
        from cases.r0_d2_forms import vortex_budget

        kw.pop("tolerance", None)
        return vortex_budget.__wrapped__("base", **kw)
    if fn == "free_stream":
        from cases.r0_aligned_free_stream import free_stream

        return free_stream.__wrapped__(sch="base", **kw)
    if fn == "oblique_shear":
        from cases.r0_shear import run

        return run(**kw)
    if fn == "capwave":
        return capillary_wave(**kw)
    if fn == "layers":
        return layers(**kw)
    if fn == "events":
        from cases.r0_trials import events

        kw.pop("tolerance", None)
        return events("base-lib", **kw)
    pc = {"conserving": conf["conserving"], "fixes": conf.get("fixes"),
          "project_start": conf.get("project_start", False), "face_density": conf["face_density"],
          "viscosity_mean": "arithmetic",        # the patch adds the harmonic mean
          "tolerance": kw.pop("tolerance", None) or conf.get("tolerance")}
    return _parts(fn)(conf=pc, **kw)


def _r1b(conf, n, nu, flow="mix"):
    """design/168 R1 (b): the same grid at CFL 0.5, 0.25, 0.125 in one job; the field differences (max and RMS of
    |u(dt) - u(dt/2)|) and the coefficient a1 = |D| / (dt - dt/2) of both pairs are part of the output (no file)."""
    import tempfile

    fields, steps = [], []
    with tempfile.TemporaryDirectory() as d:
        for cfl in (0.5, 0.25, 0.125):
            path = os.path.join(d, "u.npy")
            o = _r1(conf, n, cfl, flow, nu, save=path)
            if o.get("failed"):
                return {"failed": o["failed"]}
            fields.append(np.load(path))
            steps.append(o["errors"][-1]["steps"])
    dts = [0.5 / s for s in steps]
    pairs = []
    for k in range(2):
        D = np.hypot(*(fields[k] - fields[k + 1]))
        pairs.append({"cfl": (0.5, 0.25, 0.125)[k], "dt": dts[k], "dt_half": dts[k + 1], "max": float(D.max()),
                      "rms": float(np.sqrt((D * D).mean())), "a1_max": float(D.max() / (dts[k] - dts[k + 1])),
                      "a1_rms": float(np.sqrt((D * D).mean()) / (dts[k] - dts[k + 1]))})
    return {"n": n, "nu": nu, "flow": flow, "steps": steps, "pairs": pairs}


def _r1(conf, n, cfl, flow, nu, boost=True, save=None):
    from cases.r0p1_unsteady_viscous import run

    variant = "conserving" if conf["conserving"] else "plain"
    kw = dict(level="n", source="none", visc="be") if variant == "conserving" else dict(visc="be")
    return run(n, cfl, flow=flow, nu=nu, boost=boost, variant=variant, ghost_fix=False, save=save,
               tolerance=conf["tolerance"], **kw)


# --- the capillary wave (R9): offsets of phase and height, 10 periods ---------------------------------------------------
def capillary_wave(n=32, dx=0.0, dy=0.0, t_end=4.03, a0=0.01, tolerance=1e-10, perturb=0.0, seed=0, every=0.004):
    """design/168 R9: y = dy h + a0 cos 2 pi (x - dx h) between slip walls y = +-0.5 (periodic in x), heavy below,
    sigma = 1, rho 1 / 1e-3, mu 1e-2 / (1e-2 / 55). The amplitude: the first Fourier mode of the columns' heights along
    cos 2 pi (x - dx h). (a) period from the zero crossings and damping from the extrema (log), t <= 1.2 (note 122's
    reading); (b) the amplitude in time, to compare with the exact linear solution."""
    from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
    from basilisk_cupy.backend import to_numpy
    from basilisk_cupy.boundary import Neumann, Periodic
    from basilisk_cupy.interface.fractions import fraction
    from basilisk_cupy.interface.heights import NODATA, position
    from basilisk_cupy.interface.two_phase import TwoPhase
    from basilisk_cupy.time.basilisk_centered import CenteredNS

    h = 1.0 / n
    x0, y0 = dx * h, dy * h
    grid = CartesianGrid((n, n), origin=(0.0, -0.5))
    ns = CenteredNS(grid, periodic=(0,), tolerance=tolerance, mu=MU[0], uf_normal={"bottom": 0.0, "top": 0.0})
    bc = BoundaryConditions()
    for side in (0, 1):
        bc.set((0, side), Periodic())
        bc.set((1, side), Neumann(0.0))
    f0 = to_numpy(fraction(grid, lambda x, y: y0 + a0 * np.cos(2 * math.pi * (x - x0)) - y, refine=8))
    tp = TwoPhase(ns, CellField.from_interior(grid, f0, bc), rho1=1.0, rho2=1e-3, mu1=MU[0], mu2=MU[1],
                  conserving=True)
    tp.add_surface_tension(1.0)
    if perturb:
        rng = np.random.default_rng(seed)
        for k in range(2):
            ns.u[k].interior = grid.xp.asarray(perturb * (2 * rng.random((n, n)) - 1))
    mode = np.cos(2 * math.pi * ((np.arange(n) + 0.5) * h - x0))

    def amplitude():
        p = to_numpy(position(tp.f.interior, tp.f.bc, grid, (0.0, 1.0), (0.0, 0.0)))
        ok = p < NODATA / 2
        col = np.array([p[i, ok[i]].mean() if ok[i].any() else np.nan for i in range(n)])
        return float(2.0 / n * np.sum((col - y0) * mode))

    samples = list(np.arange(1, int(round(t_end / every)) + 1) * every)
    ns.start(events=samples)
    amp, failed, div = [], None, 0.0
    from cases.r0_parts import divergence

    for te in samples:
        while ns.clock.t < te - 1e-12:
            ns.step()
            div = max(div, divergence(ns))
        amp.append((te, amplitude()))
        if not (math.isfinite(amp[-1][1]) and abs(amp[-1][1]) < 0.5):
            failed = "lost at t = %.3f" % te
            break
    out = {"n": n, "dx": dx, "dy": dy, "tolerance": tolerance, "perturb": perturb, "seed": seed, "failed": failed,
           "steps": ns.clock.i, "divergence": div, "amplitude": amp}
    out.update(read_wave(amp))
    return out


def read_wave(amp, t_max=1.2):
    t = np.array([a[0] for a in amp if a[0] <= t_max + 1e-9])
    a = np.array([a[1] for a in amp if a[0] <= t_max + 1e-9])
    out = {"period": None, "damping": None}
    if len(a) > 20:
        zc = [t[j] - a[j] * (t[j + 1] - t[j]) / (a[j + 1] - a[j]) for j in range(len(a) - 1) if a[j] * a[j + 1] < 0]
        out["period"] = float(2 * np.mean(np.diff(zc))) if len(zc) > 2 else None
        ext = [j for j in range(1, len(a) - 1) if abs(a[j]) >= abs(a[j - 1]) and abs(a[j]) >= abs(a[j + 1])]
        if len(ext) > 2:
            out["damping"] = float(-np.polyfit(t[ext], np.log(np.abs(a[ext])), 1)[0])
    return out


_REF = {}


def capwave_reference(n, dy=0.0):
    """The exact linear amplitude a(t) for the height dy (cells) at N = n: docs/figures/capwave_exact_10periods.json
    (dy = 0, depths 1/2) or docs/figures/capwave_exact_depths.json (depths 1/2 +- dy h; cases.capwave_exact_depths).
    Returns {t: a} and its period / damping read as the runs (t <= 1.2)."""
    key = (n, dy) if dy else (0, 0.0)
    if key not in _REF:
        if dy:
            d = json.load(open(os.path.join("docs", "figures", "capwave_exact_depths.json")))
            a = [c["a"] for c in d["cases"] if c["n"] == n and abs(c["dy_cells"] - dy) < 1e-12][0]
        else:
            d = json.load(open(os.path.join("docs", "figures", "capwave_exact_10periods.json")))
            a = d["a"]
        series = [(round(t, 6), x) for t, x in zip(d["t"], a)]
        _REF[key] = (dict(series), read_wave(series))
    return _REF[key]


# --- two layers between walls (R10) -----------------------------------------------------------------------------------
def layers(kind="couette", n=16, ratio=(1000.0, 55.0), position="face", fractions=(0.25, 0.5, 1.0), tolerance=1e-10,
           mu1=1e-2, drive="accel"):
    """design/168 R10: x periodic, no-slip walls at y = 0 and 1 (moving at -1/2 / +1/2 for Couette), phase 1 (rho 1,
    mu 1e-2) below y_i, phase 2 (rho 1 / ratio[0], mu 1e-2 / ratio[1]); Poiseuille: the acceleration (1, 0). The
    interface on a face (y_i = 1/2), at a cell centre (1/2 + h/2) or 0.3 h off a face. At rest at t = 0; the error of
    u_x against the exact cell averages (cases.r0_layers_exact) at the given fractions of the slowest decay time.
    ``mu1``: phase 1's viscosity (design/168 section 1: 1e-2; the time scale and the Poiseuille speed scale with
    1 / mu1, see #168)."""
    from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
    from basilisk_cupy.backend import to_numpy
    from basilisk_cupy.boundary import Dirichlet, Neumann, Periodic
    from basilisk_cupy.interface.two_phase import TwoPhase
    from basilisk_cupy.time.basilisk_centered import CenteredNS
    from cases.r0_layers_exact import Layers
    from cases.r0_parts import band_from_distance, divergence, split

    h = 1.0 / n
    yi = 0.5 + {"face": 0.0, "centre": 0.5, "0.3h": 0.3}[position] * h
    rho, mu = (1.0, 1.0 / ratio[0]), (mu1, mu1 / ratio[1])
    ex = Layers(kind, yi, rho=rho, mu=mu, drive=drive)
    times = [f * ex.slowest_time() for f in fractions]
    grid = CartesianGrid((n, n))
    ub, ut = (-0.5, 0.5) if kind == "couette" else (0.0, 0.0)
    ns = CenteredNS(grid, periodic=(0,), uf_normal={"bottom": 0.0, "top": 0.0},
                    tangential={"bottom": Dirichlet(ub), "top": Dirichlet(ut)}, tolerance=tolerance, mu=mu[0])
    ns.DT = 0.5 * h
    bc = BoundaryConditions()
    for side in (0, 1):
        bc.set((0, side), Periodic())
        bc.set((1, side), Neumann(0.0))
    f0 = np.tile(np.clip((yi - np.arange(n) * h) / h, 0.0, 1.0), (n, 1))
    tp = TwoPhase(ns, CellField.from_interior(grid, grid.xp.asarray(f0), bc), rho1=rho[0], rho2=rho[1], mu1=mu[0],
                  mu2=mu[1], conserving=True)
    if kind == "poiseuille":
        ns.a_is_constant = False

        def force(s):
            s.a[0] = s.a[0] + (1.0 if drive == "accel" else s.alpha[0])     # "force": F / rho_f (F = 1)

        ns.on("acceleration", force)
    yc = (np.arange(n) + 0.5) * h
    band = band_from_distance(np.tile(yc - yi, (n, 1)), h)
    ns.start(events=times)
    rows, div, failed = [], divergence(ns), None
    try:
        for t in times:
            while ns.clock.t < t - 1e-12:
                ns.step()
                div = max(div, divergence(ns))
            ue = np.tile(ex.cell_averages(n, t), (n, 1))
            rows.append({"t": t, "error": split(to_numpy(ns.u[0].interior) - ue, band),
                         "uy_max": float(np.abs(to_numpy(ns.u[1].interior)).max()),
                         "f_change": float(np.abs(to_numpy(tp.f.interior) - f0).max())})
    except Exception as exc:  # noqa: BLE001
        failed = repr(exc)[:200]
    return {"kind": kind, "n": n, "ratio": list(ratio), "position": position, "yi": yi, "tau": ex.slowest_time(),
            "mu1": mu1, "drive": drive,
            "rows": rows, "divergence": div, "steps": ns.clock.i, "failed": failed}


# --- the rows --------------------------------------------------------------------------------------------------------
# each row: jobs(conf, quick) -> [(key, conf, fn, kw)], judge(conf, results, quick) -> dict
def _K(*a):
    return "|".join(str(x) for x in a)


def _cmp_confs(conf):
    """The configurations of "not worse": this one, (i) and (ii)."""
    out = [conf]
    for name in ("basilisk", "conserving-base"):
        if conf.get("name") != name:
            out.append(config(name))
    return out


def _spread_jobs(prefix, conf, fn, kw, tol_key="tolerance"):
    J = []
    for tol in SPREAD_TOL:
        J.append((_K(prefix, conf["name"], "tol", tol), conf, fn, dict(kw, **{tol_key: tol})))
    for s in SPREAD_SEEDS:
        J.append((_K(prefix, conf["name"], "seed", s), conf, fn, dict(kw, perturb=1e-12, seed=s)))
    return J




# R1 ---------------------------------------------------------------------------------------------------------------
R1_GRIDS = (32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256)
R1_FLOWS = (("tg", 0.0), ("asym", 0.0), ("mix", 0.0), ("tg", 0.01), ("asym", 0.01), ("mix", 0.01), ("mix", 0.05))


def r1_jobs(conf, quick):
    J = []
    for flow, nu in R1_FLOWS:
        for n in ((32,) if quick else R1_GRIDS):
            J.append((_K("R1a", flow, nu, n), conf, "r1", dict(n=n, cfl=0.5, flow=flow, nu=nu)))
    if not quick:                 # (b): CFL 0.5 / 0.25 / 0.125 on the same grid in one job (the differences kept)
        for nu in (0.01, 0.05):
            for n in (64, 128, 256):
                J.append((_K("R1b", nu, n), conf, "r1b", dict(n=n, nu=nu)))
    return J


def _slope(ns_, es):
    return float(np.polyfit(np.log(ns_), np.log(es), 1)[0]) * -1.0




# R2 / R3 ----------------------------------------------------------------------------------------------------------
R2_U = ((1.0, 0.0), (1.0, 1.0), (1.0, 0.37))


def r2_jobs(conf, quick):
    J = []
    for U in ((R2_U[2],) if quick else R2_U):
        for mu in ((0.0, 0.0), MU):
            for n in ((32,) if quick else (32, 64, 128)):
                J.append((_K("R2", U, mu[0], n), conf, "drop_translation",
                          dict(n=n, U=U, mu=mu, periods=1 if quick else 10)))
    return J




def r3_jobs(conf, quick):
    if not conf["conserving"]:
        return []                                                    # vortex_budget is the conserving transport's
    return [(_K("R3v", n), conf, "vortex", dict(n=n, t_end=1.0)) for n in ((32,) if quick else (32, 64, 128))]




# R4 ---------------------------------------------------------------------------------------------------------------


# R5 ---------------------------------------------------------------------------------------------------------------
from cases.r0_eval_seeded import RULE_E_ENABLED  # noqa: E402  (rule E: prepared, off until B decides)


def r5_jobs(conf, quick):
    J = []
    for n in ((32,) if quick else (32, 64)):
        for name, off in (("face", 0.0), ("centre", 0.5 / n), ("0.3h", 0.3 / n)):
            J.append((_K("R5", n, name), conf, "hydrostatic",
                      dict(kind=conf["face_density"], theta_deg=0.0, gravity="reduced", n=n, offset=off,
                           t_end=1.0 if quick else 20.0, samples=(0.5, 1.0) if quick else (0.5, 1.0, 10.0, 20.0))))
    if not quick:                 # #264 (F2): every placement, the window t in [0, 20], max |u|
        J += [(_K("R5z", *k.split("|")[1:]), c, "seeded", dict(row="R5", fn=fn, kw=kw, window=(0.0, 20.0),
                                                               quantities=("speed",), abs_quantities=("component",), probe_s0=True, rule_e=RULE_E_ENABLED))
              for k, c, fn, kw in list(J)]
    return J




# R6 / R7 / A7 ----------------------------------------------------------------------------------------------------
def r6_jobs(conf, quick):
    J = [(_K("R6", c["name"], n, off), c, "static_drop", dict(n=n, curvature="exact", offset=off))
         for c in ([conf] if quick else _cmp_confs(conf))
         for n in ((32,) if quick else (32, 64)) for off in ((0.0, 0.0), (0.3, 0.2))]
    if not quick:                 # the extended record (not a verdict): N = 32, centre, t = 8.8, this and (i), (ii)
        J += [(_K("R6x", c["name"], 32), c, "static_drop", dict(n=32, curvature="exact", t_end=8.8))
              for c in _cmp_confs(conf)]
        # #264 (F2): this configuration's placements, the window t in [0.5, 1], the parasitic flow and the drift
        J += [(_K("R6z", conf["name"], n, off), conf, "seeded",
               dict(row="R6", fn="static_drop", kw=dict(n=n, curvature="exact", offset=off), window=(0.5, 1.0),
                    quantities=("parasitic", "drift"), probe_s0=True, rule_e=RULE_E_ENABLED)) for n in (32, 64)
              for off in ((0.0, 0.0), (0.3, 0.2))]
        # the extended record with the seeded pair (a record, not a verdict): the window the whole run
        J += [(_K("R6zx", c["name"], 32), c, "seeded",
               dict(row="R6x", fn="static_drop", kw=dict(n=32, curvature="exact", t_end=8.8), window=(0.0, 8.8),
                    quantities=("parasitic", "drift"), record_only=True, probe_s0=True, rule_e=RULE_E_ENABLED))
              for c in _cmp_confs(conf)]
    return J




def r7_seed_key(name, n, off, s):
    """#264: the R7 run with the 1e-12 spread perturbation of seed s at the position off (the centre: R7s)."""
    if tuple(off) == tuple(DROP_OFFSETS[0]):
        return _K(_K("R7s", n), name, "seed", s)
    return _K("R7m", n, name, tuple(off), "seed", s)


def r7_jobs(conf, quick):
    J = []
    for c in _cmp_confs(conf):
        for n in ((32,) if quick else (32, 64, 128)):
            for off in ((DROP_OFFSETS[0],) if quick else DROP_OFFSETS):
                J.append((_K("R7", c["name"], n, off), c, "static_drop", dict(n=n, curvature="numerical", offset=off)))
            if not quick:
                J += _spread_jobs(_K("R7s", n), c, "static_drop", dict(n=n, curvature="numerical"))
                # #264: the same three perturbed runs at the other four positions (the centre's are R7s)
                J += [(r7_seed_key(c["name"], n, off, s), c, "static_drop",
                       dict(n=n, curvature="numerical", offset=off, perturb=1e-12, seed=s))
                      for off in DROP_OFFSETS[1:] for s in SPREAD_SEEDS]
        if not quick:             # the extended record (not a verdict): centre, N = 32 to t = 8.8, N = 64 to t = 3.1
            J += [(_K("R7x", c["name"], n), c, "static_drop", dict(n=n, curvature="numerical", t_end=te))
                  for n, te in ((32, 8.8), (64, 3.1))]
    return J






def a7_jobs(conf, quick):
    J = [(_K("A7", c["name"], n), c, "static_drop", dict(n=n, curvature="numerical", U=(1.0, 0.37),
                                                         steps=200 if quick else 2000))
         for c in _cmp_confs(conf) for n in ((32,) if quick else (32, 64))]
    if not quick:                 # the extended record: N = 32, 8000 steps
        J += [(_K("A7x", c["name"], 32), c, "static_drop", dict(n=32, curvature="numerical", U=(1.0, 0.37),
                                                                 steps=8000)) for c in _cmp_confs(conf)]
    return J




# R8 ---------------------------------------------------------------------------------------------------------------
def r8_jobs(conf, quick):
    return [(_K("R8", n, cfl), conf, "shear_layer", dict(n=n, cfl=cfl, t_end=0.2 if quick else 2.0,
                                                          tolerance=conf["tolerance"]))
            for n in ((64,) if quick else (64, 128)) for cfl in ((0.5,) if quick else (0.5, 0.25, 0.125))]




# R9 ---------------------------------------------------------------------------------------------------------------
WAVE_OFFSETS = ((0.0, 0.0), (0.25, 0.0), (0.5, 0.0), (0.0, 0.3), (0.5, 0.5))
EXACT_PERIOD, EXACT_DAMPING = 0.4025716727004185, 0.7146625675736967      # t <= 1.2, the same reading


def r9_jobs(conf, quick):
    J = []
    for c in _cmp_confs(conf):
        for n in ((32,) if quick else (32, 64, 128)):
            for off in ((WAVE_OFFSETS[0],) if quick else WAVE_OFFSETS):
                J.append((_K("R9", c["name"], n, off), c, "capwave",
                          dict(n=n, dx=off[0], dy=off[1], t_end=0.4 if quick else 4.03)))
            if not quick and n in (32, 64):                  # B (#168): plan b, the spread at N = 32, 64 only
                J += _spread_jobs(_K("R9s", n), c, "capwave", dict(n=n, t_end=4.03))
    return J


def _wave_errors(r):
    """Relative errors of the period and the damping (t <= 1.2) against the reference of the same height read the
    same way, and max |a - a_ref| / a0 over the run (10 periods). Every sample time must have a reference value,
    else the run is marked ``invalid_reference`` (E6)."""
    if not r or r.get("failed") or not r.get("amplitude"):
        return None
    ref, read = capwave_reference(r["n"], r.get("dy") or 0.0)
    times = [round(t, 6) for t, _ in r["amplitude"]]
    missing = [t for t in times if t not in ref]
    if missing:
        r["invalid_reference"] = "%d of %d samples have no reference value" % (len(missing), len(times))
        return None
    e = {"period": abs(r["period"] / read["period"] - 1) if r.get("period") else None,
         "damping": abs(r["damping"] / read["damping"] - 1) if r.get("damping") else None,
         "amplitude": max(abs(a - ref[round(t, 6)]) for t, a in r["amplitude"]) / 0.01}
    return e




# R11 --------------------------------------------------------------------------------------------------------------
def r11_jobs(conf, quick):
    J = []
    for case in (1, 2):
        for c in (_cmp_confs(conf) if case == 2 else [conf]):
            for n in ((32,) if quick else (32, 64, 128)):
                J.append((_K("R11", c["name"], case, n), c, "bubble", dict(case=case, n=n, T=0.3 if quick else 3.0,
                                                                          tolerance=1e-6)))
    if not quick:                 # design/168 R4 (#251): R11's N = 32 at the common tolerance, for R4 only
        J.append((_K("R11t", conf["name"], 2, 32), conf, "bubble", dict(case=2, n=32, T=3.0, tolerance=1e-10)))
    return J




# section 3: the oblique two-layer shear flow + boost ----------------------------------------------------------------
SHEAR_N = ((0, 1), (1, 1), (1, 2))


def s3_jobs(conf, quick):
    J = []
    for nv in SHEAR_N:
        for boost in (False, True):
            for N in ((32,) if quick else (32, 64, 128, 256)):
                J.append((_K("S3", nv, boost, N), conf, "oblique_shear",
                          dict(n=nv, boost=boost, N=N, samples=(0.25, 0.5, 1.0), tolerance=conf["tolerance"])))
            if not quick:
                for N in (64, 128):
                    J.append((_K("S3long", nv, boost, N), conf, "oblique_shear",
                              dict(n=nv, boost=boost, N=N, samples=(0.5, 1.0, 2.0, 3.0, 4.0),
                                   tolerance=conf["tolerance"])))
    return J




# A1 ---------------------------------------------------------------------------------------------------------------
def a1_jobs(conf, quick):
    J = []
    for name in ("column", "square"):
        for U in ((1.0, 0.0), (0.0, 1.0), (1.0, 0.37)):
            for cfl in ((0.5,) if quick else (0.5, 0.4999)):
                for mu in ((0.0, 0.0),) if quick else ((0.0, 0.0), MU):
                    J.append((_K("A1", name, U, cfl, mu[0]), conf, "free_stream",
                              dict(name=name, ratio=1e3, U=U, n=32, cfl=cfl, steps=60 if quick else 600, mu=mu)))
    return J




R10_RATIOS = ((1.0, 1.0), (1.0, 55.0), (1000.0, 55.0), (1000.0, 1.0))
R10_POS = ("face", "centre", "0.3h")


R10_MU1 = 1.0          # design/168 R10 (revised, #229): mu1 = 1; the Poiseuille driven by a common pressure gradient
R10_KINDS = (("couette", "accel"), ("poiseuille", "accel"), ("poiseuille", "force"))


def r10_jobs(conf, quick):
    J = []
    for mean in ("arithmetic", "harmonic"):
        c = dict(conf, viscosity_mean=mean, name=conf["name"] + ("" if mean == "arithmetic" else "+harmonic"))
        for kind, drive in R10_KINDS:
            for ratio in (((1000.0, 55.0),) if quick else R10_RATIOS):
                for pos in (("face",) if quick else R10_POS):
                    for n in ((16,) if quick else (16, 32, 64, 128)):
                        J.append((_K("R10", mean, kind + "/" + drive, ratio, pos, n), c, "layers",
                                  dict(kind=kind, n=n, ratio=ratio, position=pos, tolerance=conf["tolerance"],
                                       mu1=R10_MU1, drive=drive)))
    if False:                    # the design's properties (mu1 = 1e-2): not needed (design/168 R10 revised, #229)
        for kind, drive in R10_KINDS:
            for pos in R10_POS:
                for n in (32, 64):
                    J.append((_K("R10d", kind + "/" + drive, pos, n), conf, "layers",
                              dict(kind=kind, n=n, ratio=(1000.0, 55.0), position=pos, tolerance=conf["tolerance"],
                                   mu1=1e-2, drive=drive)))
    return J




def a8_jobs(conf, quick):
    """design/168 A8: surface tension holds: R6, R7, R9 (their runs) and the static drop at density ratios 100 and
    1000 (numerical curvature, N = 32, t = 1) do not diverge."""
    return [(_K("A8", ratio), conf, "static_drop", dict(n=32, curvature="numerical", rho=(1.0, 1.0 / ratio)))
            for ratio in ((1000.0,) if quick else (100.0, 1000.0))]


def a5_jobs(conf, quick):
    return [(_K("A5", gap), conf, "events", dict(case="tg", gap=gap, n=32 if quick else 64)) for gap in (None, 1e-7)]





# ===================================================================================================================
# The verdicts (cases/r0_eval_judge: PASS / FAIL / MISSING / INVALID / NOT RUN). Each judge gets the run keys its row
# expects (``keys``), so an absent run is MISSING.
# ===================================================================================================================
from cases.r0_eval_judge import (FAIL, INVALID, MISSING, NOT_RUN, PASS, finite, growth, measure,  # noqa: E402
                                 not_worse, row, run_state, threshold, value_of, worst)


def _sel(keys, prefix):
    return [k for k in keys if k.startswith(prefix + "|")]


def j_r1(conf, res, quick, keys):
    ms = {}
    for flow, nu in R1_FLOWS:
        big = [n for n in R1_GRIDS if n >= 96]
        runs = {n: run_state(res, _K("R1a", flow, nu, n)) for n in big}
        bad = [st for st, _ in runs.values() if st is not None]
        for i, t in enumerate((0.125, 0.25, 0.5)):
            for q in ("max", "rms"):
                name = "a|%s|%s|%s|t%s" % (flow, nu, q, t)
                if bad:
                    ms[name] = measure(None, status=worst(bad))
                    continue
                es = [get_err(r, i, q) for _, r in runs.values()]
                if any(e is None for e in es):
                    ms[name] = measure(None, status=MISSING)
                elif not all(finite(e) and e > 0 for e in es):
                    ms[name] = measure(None, status=INVALID)
                else:
                    s = _slope(big, es)
                    ms[name] = measure(s, status=PASS if s >= 1.8 else FAIL, limit_low=1.8)
    for nu in (0.01, 0.05):
        for ip, pair in enumerate(("0.5/0.25", "0.25/0.125")):   # design/168 R1 (b), #251: BOTH pairs, 4 orders
            coef, sts = {}, []
            for n in (64, 128, 256):
                st, r = run_state(res, _K("R1b", nu, n))
                a1 = get(r, "pairs", ip, "a1_max") if not st else None
                if st or a1 is None:
                    sts.append(st or MISSING)
                elif not finite(a1) or a1 <= 0:
                    sts.append(INVALID)
                else:
                    coef[n] = a1
            name = "b|%s|CFL %s" % (nu, pair)
            if sts:
                ms[name] = measure(None, status=worst(sts))
                continue
            orders = [math.log(coef[a] / coef[b]) / math.log(b / a) for a, b in ((64, 128), (128, 256))]
            ms[name] = measure(min(orders), status=PASS if min(orders) >= 0.8 else FAIL, limit_low=0.8,
                               coefficient=coef, orders=orders)
    return row(ms, quick)


def get_err(r, i, q):
    e = r.get("errors") if r else None
    if not e or len(e) <= i:
        return None
    return e[i].get(q)


def j_r2(conf, res, quick, keys):
    """design/168 R2: max|u - U| of every step (the case's own record) <= 1e-8; the phase mass (<= 1e-10), the total
    momentum (<= 1e-9, R3) and the divergence (<= 1e-8, R4) of every step from the monitor."""
    ms = {}
    for k in _sel(keys, "R2"):
        ms[k + "|velocity_error"] = threshold(res, k, ("velocity_error",), TOL_LEVEL)
        for q, lim in (("mass", 1e-10), ("momentum", 1e-9), ("divergence", TOL_LEVEL)):
            m = threshold(res, k, ("monitor", q + "_max"), lim)
            ms[k + "|" + q] = _t0_missing(m, res.get(k)) if q == "divergence" else m
    return row(ms, quick)


def j_r3(conf, res, quick, keys):
    """design/168 R3: the total momentum (every step, the configuration's density, / (M U_ref): the per-step
    monitor) of every run of R2, R8 and the drop in the vortex <= 1e-9. The vortex case is the conserving
    transport's: for a non-conserving configuration it is NOT RUN, so the row can not PASS (#168 M1, E4)."""
    ms = {}
    if not any(k.startswith("R3v|") for k in keys):
        ms["vortex"] = measure(None, status=NOT_RUN, note="the drop in the vortex is not built for this "
                               "configuration (the conserving transport's budget)")
    for k in keys:
        if k.startswith(("R2|", "R3v|", "R8|")):
            ms[k] = threshold(res, k, ("monitor", "momentum_max"), 1e-9, divergence_is_fail=k.startswith("R8|"))
    return row(ms, quick)


def j_r4(conf, res, quick, keys):
    """design/168 R4 (#251): h max|div u_f| / U_ref of every step of every run of every row at the common tolerance
    (the per-step monitor). Left out: the spread runs at other tolerances and R11's runs at 1e-6; R11 enters by its
    N = 32 run at 1e-10 (R11t, run for R4)."""
    ms = {}
    for k in keys:
        if (k.startswith("R11|") or "|tol|" in k) and not k.startswith("R11t|"):
            continue
        if k.split("|")[0] in SEEDED_PREFIXES:            # #264 (E's M1): a compound record: its runs, one by one
            from cases.r0_eval_seeded import sub_runs

            rec = res.get(k)
            if isinstance(rec, dict) and rec.get("error"):    # E's minor 3 on PR #288: a program error: INVALID
                ms[k] = measure(None, status=INVALID, key=k, note="the compound job failed")
                continue
            subs = sub_runs(rec, discarded=R4_DISCARDED_ATTEMPTS)
            if subs is None:
                ms[k] = measure(None, status=MISSING, key=k, note="no compound record")
                continue
            for name, sub in subs:
                if sub is None:                           # E's minor 2: an expected run absent: never skipped
                    ms[k + "|" + name] = measure(None, status=MISSING, record=k, run=name, note="absent")
                    continue
                m = threshold({"r": sub}, "r", ("monitor", "divergence_max"), TOL_LEVEL, record=k,
                              run=name, normalisation="the placement's U_ref (design/264 8.1)")
                ms[k + "|" + name] = _t0_missing(m, sub, record=k, run=name)
            continue
        m = threshold(res, k, ("monitor", "divergence_max"), TOL_LEVEL,
                      divergence_is_fail=k.startswith(("R8|", "A1|", "A7|", "A7x|", "R10|")))
        ms[k] = _t0_missing(m, res.get(k), key=k)
    return row(ms, quick)


def _t0_missing(m, rec, **ids):
    """An older record without the t = 0 value: only a PASS is unknown (t = 0 can only raise divergence_max), so a
    PASS becomes MISSING; a FAIL / INVALID / MISSING stays (PR #325 C's important point)."""
    if m.get("status") == PASS and _no_t0(rec):
        return measure(m.get("value"), status=MISSING, note=R4_NO_T0, **ids)
    return m


R4_NO_T0 = ("the record has no t = 0 divergence (written before judge version 2026-11-30i): design/168 1 includes "
            "t = 0 (#247 E's Major 1)")


def _no_t0(rec):
    """A finished run's record without the t = 0 divergence (older records). A run that stopped before its monitor
    started, or a program error, is left to ``threshold`` (its own statuses)."""
    if not isinstance(rec, dict) or rec.get("error"):
        return False
    mon = rec.get("monitor")
    return isinstance(mon, dict) and mon.get("divergence_max") is not None and "divergence_t0" not in mon


SEEDED_PREFIXES = ("R5z", "R6z", "R6zx")
R4_DISCARDED_ATTEMPTS = True     # design/264 8.2: every run run (the discarded attempts too) enters R4


def j_r5(conf, res, quick, keys):
    ms = {}
    for k in _sel(keys, "R5"):
        st, r = run_state(res, k)
        if st:
            ms[k] = measure(None, status=st)
            continue
        u1, u20 = r.get("u_t1"), r.get("u_t20")
        if u1 is None or (not quick and u20 is None):
            ms[k] = measure(None, status=MISSING)
            continue
        if not finite(u1) or (u20 is not None and not finite(u20)):
            ms[k] = measure(None, status=INVALID)
            continue
        ok = u1 <= TOL_LEVEL and (u20 is None or u20 <= 1.1 * u1)
        ms[k] = measure(u1, status=PASS if ok else FAIL, u_t20=u20)
    if not quick:                 # #264: the placement's verdict, (F1) and (F2) (design/264 section 7.1)
        from cases.r0_eval_seeded import placement

        for k in _sel(keys, "R5"):
            z = _K("R5z", *k.split("|")[1:])
            ms["placement|" + k] = placement(res.get(z), ms[k]["status"], ms[k]["value"])
    ms["(b) oblique"] = measure(None, status=NOT_RUN, note="on hold (#178): the row can not PASS (B, E4)")
    return row(ms, quick)


def j_r6(conf, res, quick, keys):
    """design/168 R6: t in [0.5, 1]: parasitic max|u - U| <= 1e-8 and drift |U| <= 1e-8 for this configuration;
    (i) and (ii) and the old max|u| recorded."""
    ms, rec = {}, {}
    me = conf["name"]
    for k in _sel(keys, "R6"):
        if k.split("|")[1] != me:
            rec[k] = {q: get(res.get(k), q, "late_max") for q in ("parasitic", "drift", "old")}
            continue
        ms[k + "|parasitic"] = threshold(res, k, ("parasitic", "late_max"), TOL_LEVEL)
        ms[k + "|drift"] = threshold(res, k, ("drift", "late_max"), TOL_LEVEL)
    ext = {k: {q: get(res.get(k), q, "intervals") for q in ("drift", "parasitic")} for k in _sel(keys, "R6x")}
    seeded_ext = {}
    if not quick:                 # #264: the placement's verdict, (F1) and (F2) (design/264 sections 7.1, 7.3)
        from cases.r0_eval_seeded import placement, seeded_state

        for k in _sel(keys, "R6"):
            if k.split("|")[1] != me:
                continue
            f1 = worst([ms[k + "|parasitic"]["status"], ms[k + "|drift"]["status"]])
            ms["placement|" + k] = placement(res.get(_K("R6z", *k.split("|")[1:])), f1,
                                             {q: ms[k + "|" + q]["value"] for q in ("parasitic", "drift")})
        seeded_ext = {k: seeded_state(res.get(k)) for k in _sel(keys, "R6zx")}
    return row(ms, quick, existing_recorded=rec, extended_record=ext, extended_record_seeded=seeded_ext)


def get(r, *path):
    from cases.r0_eval_judge import get as _g

    return _g(r, *path)


def _worst_over(res, prefix, name, n, positions, path, divergence_is_fail=False):
    """(status or None, worst value) over the positions for one configuration."""
    vals, sts = [], []
    for p in positions:
        st, v = value_of(res, _K(prefix, name, n, p), *path, divergence_is_fail=divergence_is_fail)
        if st:
            sts.append(st)
        else:
            vals.append(v)
    if sts:
        return worst(sts), None
    return None, max(vals)


def _spread_of(res, spread_prefix, n, name, base, path):
    vals = [base]
    for k, r in res.items():
        if k.startswith(_K(spread_prefix, n, name, "")):
            st, v = value_of(res, k, *path)
            if st:
                return None
            vals.append(v)
    return (max(vals) - min(vals)) if len(vals) > 1 else None


def compare_rows(conf, res, prefix, grids, positions, path, spread_prefix=None, label="", keys=()):
    """"Not worse" against (i) and (ii) for every N; MISSING when any value of any configuration is absent."""
    ms = {}
    names = [c["name"] for c in _cmp_confs(conf)]
    worsts = {}
    for n in grids:
        vals, sts = {}, {}
        for nm in names:
            st, v = _worst_over(res, prefix, nm, n, positions, path)
            vals[nm], sts[nm] = v, st
        worsts[n] = vals
        me = conf["name"]
        others = {nm: vals[nm] for nm in names if nm != me}
        bad = [s for s in sts.values() if s]
        if bad:
            ms["%s|N%d" % (label, n)] = measure(None, status=worst(bad), worst=vals)
            continue
        spreads, sp_bad = {}, []
        if spread_prefix:
            for nm in names:
                want = [k for k in keys if k.startswith(_K(spread_prefix, n, nm, ""))]
                for k in want:                              # the expected spread runs must all be there (C's minor 1)
                    st, _ = value_of(res, k, *path)
                    if st:
                        sp_bad.append(st)
                base = value_of(res, _K(prefix, nm, n, positions[0]), *path)[1]
                spreads["_mine" if nm == me else nm] = _spread_of(res, spread_prefix, n, nm, base, path)
        if sp_bad:
            ms["%s|N%d" % (label, n)] = measure(vals[me], status=worst(sp_bad), worst=vals, note="spread runs")
            continue
        ms["%s|N%d" % (label, n)] = measure(vals[me], status=not_worse(vals[me], others, spreads), worst=vals,
                                            spread=spreads)
    return ms, worsts


def j_r7(conf, res, quick, keys):
    """design/168 R7: the parasitic flow and the drift, each "not worse" than (i) and (ii) (worst of the 5 centres),
    and the parasitic worst decreasing with N; the old max|u| recorded."""
    if quick:
        return row({}, quick)
    grids = (32, 64, 128)
    ms, w = compare_rows(conf, res, "R7", grids, DROP_OFFSETS, ("parasitic", "max"), "R7s", "parasitic", keys)
    m2, _ = compare_rows(conf, res, "R7", grids, DROP_OFFSETS, ("drift", "max"), "R7s", "drift", keys)
    ms.update(m2)
    me = [w[n].get(conf["name"]) for n in grids]
    if any(v is None for v in me):                       # FAIL when every missing N is a FAIL (a diverged run: #252)
        held = [ms["parasitic|N%d" % n]["status"] for n, v in zip(grids, me) if v is None]
        ms["parasitic|decreasing"] = measure(None, status=FAIL if all(x == FAIL for x in held) else MISSING)
    else:
        ms["parasitic|decreasing"] = measure(me[-1], status=PASS if all(b < a for a, b in zip(me[:-1], me[1:]))
                                             else FAIL, series=me)
    old, _ = compare_rows(conf, res, "R7", grids, DROP_OFFSETS, ("old", "max"), "R7s", "old", keys)
    rec = {k: {q: get(res.get(k), q, "intervals") for q in ("drift", "parasitic")} for k in _sel(keys, "R7x")}
    med, pairs = r7_median(conf, res, grids)
    ms.update(med)
    return row(ms, quick, old_reading={k: v["status"] for k, v in old.items()}, extended_record=rec,
               seeded_differences=pairs)


def r7_median(conf, res, grids):
    """#264 (design/264 section 7.3, design/168 R7): the same reading on the median of the three runs with the 1e-12
    perturbation (seeds 1, 2, 3) at every position: per position the median (after the runs' states), then the worst
    of the five positions. Its spread: the larger of the worst position's max - min of the three and the centre's
    tolerance runs' max - min (the unperturbed base, 1e-8, 1e-12); the larger of the two configurations'."""
    from cases.r0_eval_seeded import median_worst, pair_record

    names = [c["name"] for c in _cmp_confs(conf)]
    me = conf["name"]
    keys_of = lambda nm, n, p: [r7_seed_key(nm, n, p, s) for s in SPREAD_SEEDS]       # noqa: E731
    ms, pairs = {}, {}
    for q in ("parasitic", "drift"):
        series = []
        for n in grids:
            vals, sts, spreads, detail = {}, {}, {}, {}
            for nm in names:
                st, v, sp, per = median_worst(res, keys_of, nm, n, DROP_OFFSETS, (q, "max"))
                tol_keys = [_K("R7", nm, n, DROP_OFFSETS[0])] + [_K(_K("R7s", n), nm, "tol", t) for t in SPREAD_TOL]
                tv = [value_of(res, k, q, "max") for k in tol_keys]
                if st is None and any(s for s, _ in tv):
                    st = worst(s for s, _ in tv if s)
                vals[nm], sts[nm] = v, st
                if st is None:
                    tvv = [x for _, x in tv]
                    spreads["_mine" if nm == me else nm] = max(sp, max(tvv) - min(tvv))
                detail[nm] = [{"position": list(p), "status": s, "median": m, "spread": w} for p, s, m, w, _ in per]
            key = "median|%s|N%d" % (q, n)
            bad = [s for s in sts.values() if s]
            if sts[me]:                                   # this configuration's positions: FAIL first (section 7.3)
                ms[key] = measure(None, status=sts[me], worst=vals, positions=detail)
            elif bad:                                     # (i) / (ii) not usable: no comparison
                ms[key] = measure(None, status=MISSING if all(x == MISSING for x in bad) else INVALID, worst=vals,
                                  positions=detail, note="a compared configuration's runs are not usable")
            else:
                others = {nm: vals[nm] for nm in names if nm != me}
                ms[key] = measure(vals[me], status=not_worse(vals[me], others, spreads), worst=vals, spread=spreads,
                                  positions=detail)
            series.append(vals.get(me))
            for nm in names:
                for p in DROP_OFFSETS:
                    pairs[_K(q, nm, n, p)] = pair_record(res, keys_of(nm, n, p), q)
        if q == "parasitic":
            if any(v is None for v in series):
                held = [ms["median|parasitic|N%d" % n]["status"] for n, v in zip(grids, series) if v is None]
                ms["median|parasitic|decreasing"] = measure(None, status=FAIL if all(x == FAIL for x in held)
                                                            else MISSING)
            else:
                ms["median|parasitic|decreasing"] = measure(series[-1], status=PASS if all(
                    b < a for a, b in zip(series[:-1], series[1:])) else FAIL, series=series)
    return ms, pairs


def j_a7(conf, res, quick, keys):
    """design/168 A7: for the parasitic flow and the drift each, "does not grow" (g <= 1.5 and the old reading <= 1.1,
    absolute) and the size max(m_2..m_8) not above (i)'s and (ii)'s."""
    ms = {}
    names = [c["name"] for c in _cmp_confs(conf)]
    for n in ((32,) if quick else (32, 64)):
        for q in ("parasitic", "drift"):
            sizes, gs = {}, {}
            for nm in names:
                k = _K("A7", nm, n)
                st, r = run_state(res, k, divergence_is_fail=True)
                if st:
                    gs[nm] = (st, None, None)
                    continue
                gst, g, old, size = growth(get(r, q, "intervals"), get(r, q, "halves"))
                gs[nm] = (gst, g, old)
                sizes[nm] = size
            st, g, old = gs[conf["name"]]
            ms["N%d|%s|grows" % (n, q)] = measure(g, status=st, old=old,
                                                   existing={nm: gs[nm][0] for nm in names if nm != conf["name"]})
            others = {nm: sizes.get(nm) for nm in names if nm != conf["name"]}
            size_st = FAIL if st == FAIL and sizes.get(conf["name"]) is None else not_worse(sizes.get(conf["name"]),
                                                                                              others)
            ms["N%d|%s|size" % (n, q)] = measure(sizes.get(conf["name"]), status=size_st, others=others)
    rec = {k: {q: get(res.get(k), q, "intervals") for q in ("drift", "parasitic")} for k in _sel(keys, "A7x")}
    st = row(ms, quick, extended_record=rec)
    if not quick and all(ms["N%d|%s|grows" % (n, q)].get("existing") and
                         all(v == FAIL for v in ms["N%d|%s|grows" % (n, q)]["existing"].values())
                         for n in (32, 64) for q in ("parasitic", "drift")
                         if ms["N%d|%s|grows" % (n, q)]["status"] == FAIL):
        st["note"] = "where the candidate grows, the existing schemes grow too: recorded, back to B (design/168 A7)"
    return st


def j_r8(conf, res, quick, keys):
    """design/168 R8: does not diverge (t = 2 reached, max|u| <= 10 U_ref, dt >= 1e-3 dt0, every step), max E(t) <=
    1.01 E(0) at CFL 0.5; the phase mass (<= 1e-10) and the total momentum (R3) of every step."""
    ms = {}
    for k in _sel(keys, "R8"):
        st, r = run_state(res, k, divergence_is_fail=True)
        if st:
            ms[k] = measure(None, status=st)
            continue
        cfl = float(k.split("|")[2])
        mon = r.get("monitor") or {}
        vals = [mon.get(q) for q in ("umax_max", "dt_min", "ke_increase_max", "mass_max")] + [r.get("dt_first")]
        if any(v is None for v in vals):
            ms[k] = measure(None, status=MISSING)
            continue
        if not all(finite(v) for v in vals):
            ms[k] = measure(None, status=FAIL)
            continue
        umax, dtmin, ke, mass, dt0 = vals
        alive = umax <= 10.0 and dtmin >= 1e-3 * dt0
        ok = alive and (cfl != 0.5 or ke <= 0.01) and mass <= 1e-10
        ms[k] = measure(ke, status=PASS if ok else FAIL, alive=alive, umax=umax, mass=mass)
    return row(ms, quick)


def j_r9(conf, res, quick, keys):
    """Each run's errors are computed at run time against the reference of its height (``wave_errors``)."""
    if quick:
        return row({}, quick)
    ms = {}
    for q in ("period", "damping", "amplitude"):
        m, _ = compare_rows(conf, res, "R9", (32, 64, 128), WAVE_OFFSETS, ("wave_errors", q), "R9s", q, keys)
        ms.update(m)
    return row(ms, quick)


def j_r10(conf, res, quick, keys):
    """design/168 R10 (#229): "converges" for the common pressure gradient and the Couette, both face viscosities;
    the uniform acceleration recorded; the interface on a face held (#198)."""
    if quick:
        return row({}, quick)
    grids = (16, 32, 64, 128)
    ms, rec = {}, {}
    for mean in ("arithmetic", "harmonic"):
        for kind, drive in R10_KINDS:
            kd = kind + "/" + drive
            for ratio in R10_RATIOS:
                for pos in R10_POS:
                    name = _K(mean, kd, ratio, pos)
                    sts, e = [], []
                    for n in grids:
                        st, r = run_state(res, _K("R10", mean, kd, ratio, pos, n), divergence_is_fail=True)
                        if st:
                            sts.append(st)
                            continue
                        rows_ = r.get("rows") or []
                        if len(rows_) != 3:
                            sts.append(MISSING)
                            continue
                        v = [get(x, "error", "all", "L2") for x in rows_]
                        if any(x is None or not finite(x) for x in v):
                            sts.append(INVALID)
                            continue
                        e.append(v)
                    if sts:
                        m = measure(None, status=worst(sts))
                    else:
                        conv = all(all(e[i + 1][k] < e[i][k] for i in range(3)) for k in range(3))
                        m = measure(e[-1][-1], status=PASS if conv else FAIL, L2=e,
                                    order=[_slope(grids, [x[k] for x in e]) for k in range(3)])
                    if kd == "poiseuille/accel" or (kd.startswith("poiseuille") and pos == "face"):
                        rec[name] = m                     # recorded only
                    else:
                        ms[name] = m
    ms["face position (Poiseuille)"] = measure(None, status=NOT_RUN,
                                               note="held until the user's decision on #198: the row can not PASS")
    return row(ms, quick, recorded=rec, definition="mu1 = 1; the common pressure gradient (design/168 R10, #229)")


def _diverged_confirmed(r):
    """A run whose divergence is confirmed: stopped by the monitor (``diverged``), NaN met in a step, a non-finite
    monitor value, or a recorded blow-up. Stopping before the target alone is not (#168 M2)."""
    if not r:
        return False
    if r.get("diverged") or r.get("blew") or (r.get("completion") or {}).get("nan"):
        return True
    return any(isinstance(v, float) and not math.isfinite(v) for v in (r.get("monitor") or {}).values())


def j_r11(conf, res, quick, keys):
    from cases.r0_parts import HYSING

    if quick:
        return row({}, quick)
    ms, me = {}, conf["name"]
    d = {}
    for n in (32, 64, 128):
        k = _K("R11", me, 1, n)
        ms["case1|%d|mass" % n] = threshold(res, k, ("monitor", "mass_max"), 1e-10)   # unclamped f (design 1)
        st, r = run_state(res, k)
        if st or any(not finite(r.get(q)) for q in ("v_max", "yc_end")):
            ms["case1|%d|values" % n] = measure(None, status=st or INVALID)
            continue
        dv, dy = abs(r["v_max"] / HYSING[1]["v_max"] - 1), abs(r["yc_end"] / 1.081 - 1)
        d[n] = (dv, dy)
        ok = n < 64 or (dv <= 0.01 and dy <= 0.01)
        ms["case1|%d|values" % n] = measure(max(dv, dy), status=PASS if ok else FAIL, dev=(dv, dy))
    if 32 in d and 128 in d:
        ms["case1|not_increasing"] = measure(None, status=PASS if d[128][0] <= d[32][0] and d[128][1] <= d[32][1]
                                             else FAIL)
    else:
        ms["case1|not_increasing"] = measure(None, status=MISSING)
    for n in (32, 64, 128):
        st, mine = run_state(res, _K("R11", me, 2, n), divergence_is_fail=True)
        if st:
            ms["case2|%d" % n] = measure(None, status=st)
            continue
        um = get(mine, "monitor", "umax_max")
        ms["case2|%d|umax" % n] = measure(um, 10.0 * math.sqrt(0.98 * 0.5))   # max|u| <= 10 sqrt(g D), every step
        if mine.get("t", 0) < 3.0 - 1e-9:
            ms["case2|%d" % n] = measure(mine.get("t"), status=FAIL, note="did not reach t = 3")
            continue
        others = {}
        for c in _cmp_confs(conf)[1:]:
            st2, o = run_state(res, _K("R11", c["name"], 2, n), divergence_is_fail=True)
            if st2 in (MISSING, INVALID, NOT_RUN):          # absent or unusable: the comparison can not be made
                others[c["name"]] = MISSING
            elif st2 is None:                               # completed
                others[c["name"]] = o
            elif not _diverged_confirmed(o):                # #168 M2 (E): stopped half-way without a divergence
                others[c["name"]] = MISSING                 # seen: not left out silently
            # else: a confirmed divergence (the monitor's stop, NaN): left out (design/168 R11)
        if any(isinstance(v, str) for v in others.values()):
            ms["case2|%d" % n] = measure(None, status=MISSING)
            continue
        agree = [abs(mine["v_max"] / o["v_max"] - 1) <= 0.01 and abs(mine["yc_end"] / o["yc_end"] - 1) <= 0.01
                 for o in others.values()]
        ms["case2|%d" % n] = measure(mine.get("v_max"), status=PASS if all(agree) else FAIL,
                                     yc=mine.get("yc_end"), agrees=agree, reference=HYSING[2])
    ms["shape"] = measure(None, status=NOT_RUN, note="the circularity is not implemented")
    out = row({k: v for k, v in ms.items() if v["status"] != NOT_RUN}, quick)
    out["missing"] = "the circularity (shape): not implemented, so this row can not PASS yet"
    if out["status"] == PASS:
        out["status"] = MISSING
    return out


def j_s3(conf, res, quick, keys):
    grids = (32,) if quick else (32, 64, 128, 256)
    ms = {}
    for nv in SHEAR_N:
        for boost in (False, True):
            tag = _K(nv, boost)
            runs, sts = {}, []
            for N in grids:
                st, r = run_state(res, _K("S3", nv, boost, N))
                if st or len(r.get("rows") or []) != 3:
                    sts.append(st or MISSING)
                else:
                    runs[N] = r
            if sts:
                for part in ("i", "ii", "iii"):
                    ms[tag + "|" + part] = measure(None, status=worst(sts))
                continue
            # (i) every step (the per-step monitor, design/168 section 1 normalisation: E8, E's minor)
            vals = {q: [get(r, "monitor", q + "_max") for r in runs.values()] for q in ("mass", "momentum",
                                                                                        "divergence")}
            if any(v is None for vs in vals.values() for v in vs):
                ms[tag + "|i"] = measure(None, status=MISSING)
            elif not all(finite(v) for vs in vals.values() for v in vs):
                ms[tag + "|i"] = measure(None, status=INVALID)
            else:
                ok = max(vals["mass"]) <= 1e-10 and max(vals["momentum"]) <= 1e-9 and max(vals["divergence"]) <= TOL_LEVEL
                m = measure(max(vals["momentum"]), status=PASS if ok else FAIL)
                if ok and any(_no_t0(r) for r in runs.values()):     # PR #325 E's Major 1: divergence without t = 0
                    m = measure(m.get("value"), status=MISSING, note=R4_NO_T0)
                ms[tag + "|i"] = m
            l2 = {N: [get(x, "all", "L2") for x in r["rows"]] for N, r in runs.items()}
            if any(not finite(v) for vs in l2.values() for v in vs):
                ms[tag + "|ii"] = measure(None, status=INVALID)
            else:
                ok = all(all(l2[b][k] < l2[a][k] for a, b in zip(grids[:-1], grids[1:])) for k in range(3))
                ms[tag + "|ii"] = measure(None, status=PASS if ok else FAIL, L2=l2)
            if quick:
                continue
            gapT = {N: runs[N]["rows"][-1].get("gap") for N in grids}
            long = {}
            lsts = []
            for N in (64, 128):
                st, r = run_state(res, _K("S3long", nv, boost, N))
                rr = (r or {}).get("rows") or []
                if st or len(rr) != 5 or any(x.get("gap_max_since_last") is None for x in rr):
                    lsts.append(st or MISSING)
                else:
                    long[N] = (max(x["gap_max_since_last"] for x in rr[:3]), max(x["gap_max_since_last"] for x in rr[3:]))
            if lsts or any(v is None for v in gapT.values()):
                ms[tag + "|iii"] = measure(None, status=worst(lsts) if lsts else MISSING)
            else:
                ok = all(gapT[b] < gapT[a] for a, b in zip(grids[:-1], grids[1:])) and \
                    all(b <= 1.1 * a for a, b in long.values())
                ms[tag + "|iii"] = measure(None, status=PASS if ok else FAIL, gap_T=gapT, long=long)
    return row(ms, quick)


def j_a1(conf, res, quick, keys):
    return row({k: threshold(res, k, ("max_err",), TOL_LEVEL, divergence_is_fail=True) for k in _sel(keys, "A1")},
               quick)


def j_a5(conf, res, quick, keys):
    a = value_of(res, _K("A5", None), "err_max")
    b = value_of(res, _K("A5", 1e-7), "err_max")
    if a[0] or b[0]:
        m = measure(None, status=worst([s for s in (a[0], b[0]) if s]))
    elif a[1] <= 0:
        m = measure(None, status=INVALID)
    else:
        m = measure(abs(b[1] / a[1] - 1), 0.01, without=a[1], with_=b[1])
    out = row({"tg": m}, quick)
    out["missing"] = "the second set-up (section 3, n = (0, 1) with the boost) is not implemented"
    if out["status"] == PASS:
        out["status"] = MISSING
    return out


def j_a8(conf, res, quick, keys):
    ms = {}
    for k in keys:
        if k.startswith(("A8|", "R6|", "R7|", "R9|")) and (k.startswith("A8|") or k.split("|")[1] == conf["name"]):
            st, _ = run_state(res, k, divergence_is_fail=True)
            ms[k] = measure(None, status=st or PASS)
    return row(ms, quick)


JUDGES = {"A8": j_a8, "R1": j_r1, "R2": j_r2, "R3": j_r3, "R4": j_r4, "R5": j_r5, "R6": j_r6, "R7": j_r7, "R8": j_r8,
          "R9": j_r9, "R10": j_r10, "R11": j_r11, "S3": j_s3, "A1": j_a1, "A5": j_a5, "A7": j_a7}


ROWS = {"R1": r1_jobs, "R2": r2_jobs, "R3": r3_jobs, "R4": None, "R5": r5_jobs, "R6": r6_jobs, "R7": r7_jobs,
        "R8": r8_jobs, "R9": r9_jobs, "R10": r10_jobs, "R11": r11_jobs, "S3": s3_jobs, "A1": a1_jobs, "A5": a5_jobs,
        "A7": a7_jobs, "A8": a8_jobs}
NOT_IMPLEMENTED = {
    "A2": "the c = 1/2 test with a non-uniform carrying velocity is in tests/ (#160), not wired to the entry yet",
    "A3": "the wall / mirrored-periodic transport test (note 112) is not wired to the entry yet",
    "A4": "the local budget (cases.r0_local_budget) is not wired to the entry yet",
    "A6": "not applicable: the library's time integration carries with the projected face velocity (no prediction)",
}


def _git(*a):
    try:
        return subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def _sha256(path):
    import hashlib

    try:
        return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]
    except OSError:
        return None


#: the inputs a run's numbers depend on besides the code: the design and the reference solutions (#168, E's M1)
INPUT_FILES = ("design/168_r0_tests.md", "design/264_seeded_perturbation_readings.md", "docs/figures/capwave_exact_10periods.json",
               "docs/figures/capwave_exact_depths.json")


def inputs_sha256():
    return {f: _sha256(f) for f in INPUT_FILES}


def _command():
    """The command line with the script as a path relative to the working tree (no internal absolute path in a
    public record: E's minor 3)."""
    argv = list(sys.argv)
    if argv and os.path.isabs(argv[0]):
        try:
            argv[0] = os.path.relpath(argv[0])
        except ValueError:
            argv[0] = os.path.basename(argv[0])
    def rel(x):
        if x.startswith("--") and "=" in x:
            k, v = x.split("=", 1)
            return k + "=" + rel(v)
        if not os.path.isabs(x):
            return x
        r = os.path.relpath(x)
        return os.path.basename(x) if r.startswith("..") else r     # outside the tree: the file name only

    argv = [rel(x) for x in argv]
    return "python -m cases.r0_eval " + " ".join(argv[1:]) if argv and argv[0].endswith("r0_eval.py") else " ".join(argv)


def metadata(conf):
    from cases.r0_eval_judge import JUDGE_VERSION

    return {"design": {"file": "design/168_r0_tests.md",
                       "commit": _git("log", "-1", "--format=%H", "--", "design/168_r0_tests.md")},
            "implementation": {"commit": _git("rev-parse", "HEAD"),
                               "dirty": bool(_git("status", "--porcelain", "--", "cases", "basilisk_cupy",
                                                  *INPUT_FILES))},
            "inputs_sha256": inputs_sha256(),
            "judge_version": JUDGE_VERSION, "config": conf,
            "properties": {"rho": [1.0, 1e-3], "mu": list(MU), "tolerance": conf.get("tolerance"),
                           "note": "per row: see each run's args (rows R2, R10, R11 set their own)"},
            "references": {
                "R9": {"depth 1/2": ["docs/figures/capwave_exact_10periods.json",
                                     _sha256("docs/figures/capwave_exact_10periods.json")],
                       "shifted heights": ["docs/figures/capwave_exact_depths.json (cases.capwave_exact_depths)",
                                           _sha256("docs/figures/capwave_exact_depths.json")]},
                "R10": ["cases.r0_layers_exact", _git("log", "-1", "--format=%H", "--", "cases/r0_layers_exact.py")],
                "R11": "cases.r0_parts.HYSING (TP2D, MOX Report 23/2008)"},
            "time_steps": "each run's monitor records its steps, dt_min and dt_last",
            "command": _command(),
            "environment": {"python": sys.version.split()[0], "numpy": np.__version__,
                            "platform": __import__("platform").platform(), "device": "cpu"}}


def judge_rows(conf, rows, res, quick):
    """Each row's judge gets the run keys it needs from the job lists of ALL rows (not only those run now): R3 reads
    R2's, R3's and R8's runs, R4 every row's. A row whose runs were not run is then MISSING (C's finding 2, E1)."""
    keys = {r: [k for k, *_ in jobs(conf, quick)] for r, jobs in ROWS.items() if jobs}
    needs = {"R3": ("R2", "R3", "R8"), "R4": tuple(k for k in ROWS if ROWS[k]), "A8": ("A8", "R6", "R7", "R9")}
    out = {}
    for r in rows:
        if r in JUDGES:
            ks = [k for rr in needs.get(r, (r,)) for k in keys.get(rr, [])]
            try:
                out[r] = JUDGES[r](conf, res, quick, ks)
            except Exception as exc:  # noqa: BLE001
                out[r] = {"status": "INVALID", "error": repr(exc)[:300]}
                continue
            if not quick:             # every run of the row that is not a record must be usable
                others = [c["name"] for c in _cmp_confs(conf)[1:]]
                for k in keys.get(r, []):
                    pre = k.split("|")[0]
                    if pre.endswith(("x", "z")) or pre == "R11t" or (r == "R6" and any("|%s|" % o in k for o in others)):
                        continue              # the extended records and R6's (i), (ii): recorded, not judged
                    st, _ = run_state(res, k, divergence_is_fail=r in ("R8", "R10", "R11", "A1", "A7", "A8"))
                    if st is not None:
                        note = ("diverged, and a solve did not converge: the failure may be the solver's"
                                if (res.get(k) or {}).get("diverged_with_unconverged_solves") else None)
                        out[r]["measures"]["run|" + k] = measure(None, status=st, **({"note": note} if note else {}))
                out[r]["status"] = worst(m["status"] for m in out[r]["measures"].values()) \
                    if out[r].get("measures") else out[r]["status"]
                if r in ("R11", "A5") and out[r]["status"] == "PASS":
                    out[r]["status"] = "MISSING"      # a part not implemented
        elif r in NOT_IMPLEMENTED:
            out[r] = {"status": "NOT RUN", "missing": NOT_IMPLEMENTED[r]}
    # #168 C2 (E): the overall verdict over EVERY mandatory row (design/168), a row not judged now is MISSING
    every = [r for r in list(ROWS) + list(NOT_IMPLEMENTED) if r in JUDGES or r in NOT_IMPLEMENTED]
    statuses = [out[r].get("status") if r in out else "MISSING" for r in dict.fromkeys(every)]
    absent = [r for r in dict.fromkeys(every) if r not in out]
    for r, v in out.items():                             # #168 minor 1: a held row's FAIL measures are shown
        if isinstance(v, dict) and v.get("measures"):
            v["fail_measures"] = sorted(k for k, m in v["measures"].items() if m.get("status") == FAIL)
    from cases.r0_eval_judge import PASS_L3

    out["_overall"] = {"status": "PASS" if statuses and all(x == "PASS" for x in statuses) else
                       next((x for x in ("INVALID", "MISSING", "NOT RUN", "FAIL", PASS_L3) if x in statuses), "INVALID"),
                       "pass_limit3_rows": sorted(r for r in dict.fromkeys(every) if r in out
                                                  and out[r].get("status") == PASS_L3),
                       "not_judged_now": absent,
                       "note": "PASS only if every mandatory row is PASS (B, #168); rows not judged now are MISSING. "
                               "A row with a PASS (limit 3) placement is not a PASS (#264: the user decides). "
                               "The rows not implemented (%s) are NOT RUN, so the overall verdict can not be PASS "
                               "until they are (#168 minor 4; D / F)" % ", ".join(sorted(NOT_IMPLEMENTED))}
    return out


def resumable(old, conf, quick, meta):
    """A partial file is resumed only if it has the same configuration, the same clean implementation commit and the
    same design / reference files (sha256 of ``INPUT_FILES``; the tree not dirty in any of them: E's M1)."""
    return (old.get("config") == json.loads(json.dumps(conf)) and old.get("quick") == quick
            and get(old, "meta", "implementation") == meta["implementation"]
            and get(old, "meta", "inputs_sha256") == meta["inputs_sha256"]
            and get(old, "meta", "environment") == meta["environment"]       # E's minor 2: Python / NumPy / platform
            and not meta["implementation"]["dirty"])


def _errored(v):
    """A run to run again on resume: a program error, also inside a compound record (#264, E's minor 2)."""
    if v.get("error"):
        return True
    if v.get("seeded"):
        from cases.r0_eval_seeded import sub_runs

        return any(sub is not None and sub.get("error") for _, sub in (sub_runs(v, discarded=True) or []))
    return False


class ResumeRefused(SystemExit):
    """A partial file exists that can not be resumed (another configuration, commit, design / reference, environment,
    or a dirty tree): the run is not started and the partial file is left as it is (E's M1). ``refused="aside"``
    (``--fresh``) moves it to ``<partial>.refused-<time>`` and starts afresh."""


def evaluate(conf, rows, quick=False, procs=24, out=None, refused="stop", stop_after=None):
    """``stop_after`` (tests only): raise KeyboardInterrupt after that many runs have finished and been written to the
    partial file (an interruption)."""
    import multiprocessing as mp

    meta = metadata(conf)                                # at the start (C's minor 3)
    J = []
    for r in rows:
        if ROWS.get(r):
            J += ROWS[r](conf, quick)
    seen, uniq = set(), []
    for key, c, fn, kw in J:
        if key not in seen:
            seen.add(key)
            uniq.append((key, c, fn, kw))
    res = {}
    history = None                 # E's minor 3: a rejudged file's history carried on
    other = {}                     # E's M1: saved runs of OTHER rows, kept in the files (not judged now)
    t0 = time.time()
    partial = out + ".partial" if out else None          # every finished run, written at once (resumable)
    if out and os.path.exists(out):                      # a finished evaluation: never overwritten by a partial one
        prev = load_json(out)
        if resumable(prev, conf, quick, meta):
            other.update({k: v for k, v in prev.get("runs", {}).items() if k not in seen})
            res.update({k: v for k, v in prev.get("runs", {}).items() if k in seen and not _errored(v)})
            meta["previous_rows"] = {"rows": prev.get("rows"), "meta": prev.get("meta")}   # the old verdicts kept
            history = list(prev.get("history") or []) + [{"rows": prev.get("rows"),
                                                          "judge_version": get(prev, "meta", "judge_version"),
                                                          "implementation": get(prev, "meta", "implementation")}]
            meta["resumed"] = {"runs": len(res), "from": os.path.basename(out)}
        elif refused == "aside":
            aside = "%s.refused-%s" % (out, time.strftime("%Y%m%dT%H%M%S"))
            os.replace(out, aside)
            meta["refused_output_moved_to"] = os.path.basename(aside)
        else:
            raise ResumeRefused("%s exists and can not be extended (another configuration, commit, design / reference, "
                                "environment or a dirty tree); left untouched. Use --fresh to move it aside." % out)
    if partial and os.path.exists(partial):
        old = load_json(partial)
        if resumable(old, conf, quick, meta):          # only from the same clean commit with the same design and references (E's M1)
            other.update({k: v for k, v in old["runs"].items() if k not in seen})
            res.update({k: v for k, v in old["runs"].items() if k in seen and not _errored(v)})   # errors run again
            meta["resumed"] = {"runs": len(res), "from": os.path.basename(partial)}
            print("resumed %d runs from %s" % (len(res), partial), flush=True)
        elif refused == "aside":                         # E's M1: never overwrite it
            aside = "%s.refused-%s" % (partial, time.strftime("%Y%m%dT%H%M%S"))
            os.replace(partial, aside)
            meta["refused_partial_moved_to"] = os.path.basename(aside)
            print("%s: not resumable; moved to %s, starting afresh" % (partial, aside), flush=True)
        else:
            raise ResumeRefused("%s exists and can not be resumed (another configuration, commit, design / reference, "
                                "environment or a dirty tree); left untouched. Use --fresh to move it aside." % partial)
    todo = [(key, c, fn, kw) for key, c, fn, kw in uniq if key not in res]

    def dump(path, runs):                                 # the partial file (``<out>.partial``: plain JSON)
        dump_json({"meta": meta, "config": conf, "quick": quick, "runs": runs}, path)

    with mp.get_context("spawn").Pool(procs) as pool:
        futs = {key: pool.apply_async(run_one, (c, fn, kw)) for key, c, fn, kw in todo}
        while futs:
            for key in [k for k, f in futs.items() if f.ready()]:
                res[key] = futs.pop(key).get()
                print("done %s (%d left, %.0f s)" % (key, len(futs), time.time() - t0), flush=True)
                if partial:
                    dump(partial, {**other, **res})
                if stop_after is not None and len(res) >= stop_after:
                    pool.terminate()
                    raise KeyboardInterrupt("stop_after %d (test)" % stop_after)
            time.sleep(0.5)
    res = {key: res[key] for key, *_ in uniq}             # the jobs' order
    allruns = {**other, **res}                            # the other rows' runs kept (E's M1)
    doc = {"meta": meta, "config": conf, "quick": quick, "seconds": time.time() - t0, "device": "cpu",
           "runs": allruns}                               # the raw series kept (E9)
    judged = list(dict.fromkeys(list(rows) + [r for r in (meta.get("previous_rows") or {}).get("rows") or {}
                                              if not r.startswith("_")]))
    doc["rows"] = judge_rows(conf, judged, allruns, quick)
    if history is not None:
        doc["history"] = history
    if out:                                               # a temporary file, then replaced; gzipped for .gz (C, PR #318)
        dump_json(doc, out, indent=1)
    return doc


def load_json(path):
    """A record of the entry, ``.json`` or ``.json.gz`` (F's decision on #168: the large records are kept gzipped)."""
    import gzip

    if str(path).endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    with open(path) as fh:
        return json.load(fh)


def dump_json(doc, path, **kw):
    """Write ``doc`` to ``path`` (gzipped when it ends with ``.gz``), through a temporary file."""
    import gzip

    tmp = str(path) + ".tmp"
    opener = (lambda: gzip.open(tmp, "wt", encoding="utf-8")) if str(path).endswith(".gz") else (lambda: open(tmp, "w"))
    with opener() as fh:
        json.dump(doc, fh, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x), **kw)
    os.replace(tmp, path)


def rejudge(path, out=None):
    """The verdicts again from a written JSON's runs (no new run). The previous verdicts are kept in ``history``
    (with the judge version and the implementation commit they came from)."""
    from cases.r0_eval_judge import JUDGE_VERSION

    doc = load_json(path)
    if out is None and get(doc, "meta", "judge_version") != JUDGE_VERSION:   # E's minor 2 on PR #297
        raise SystemExit("%s was judged with %s, not %s: give --out (a record of another judge version is never "
                         "overwritten)" % (path, get(doc, "meta", "judge_version"), JUDGE_VERSION))
    conf, res = doc["config"], doc["runs"]
    doc.setdefault("history", []).append({"rows": doc.get("rows"), "judge_version": get(doc, "meta", "judge_version"),
                                          "implementation": get(doc, "meta", "implementation")})
    doc["rows"] = judge_rows(conf, list(doc.get("rows") or ROWS), res, doc.get("quick", False))
    doc.setdefault("meta", {})["judge_version"] = JUDGE_VERSION
    doc["meta"]["rejudged_with"] = _git("rev-parse", "HEAD")
    dump_json(doc, out or path, indent=1)
    return doc


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="r0")
    ap.add_argument("--rows", default="all")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--stress", action="store_true")
    ap.add_argument("--np", type=int, default=int(os.environ.get("NP", "24")))
    ap.add_argument("--out", default=None)
    ap.add_argument("--rejudge", default=None, help="a written JSON: recompute the verdicts from its runs")
    ap.add_argument("--fresh", action="store_true",
                    help="a partial file that can not be resumed is moved aside (otherwise the run stops)")
    a = ap.parse_args(argv)
    if a.rejudge:
        doc = rejudge(a.rejudge, a.out)
        for r, v in doc["rows"].items():
            print(r, v.get("status"), v.get("missing", "") or v.get("error", ""))
        return
    conf = check_config(config(a.config))
    rows = list(ROWS) + list(NOT_IMPLEMENTED) if a.rows == "all" else a.rows.split(",")
    out = a.out or os.path.join("docs", "figures", "r0_eval_%s%s.json" % (conf["name"], "_quick" if a.quick else ""))
    doc = evaluate(conf, rows, quick=a.quick, procs=a.np, out=out, refused="aside" if a.fresh else "stop")
    for r, v in doc["rows"].items():
        print(r, v.get("status"), v.get("missing", "") or v.get("error", ""))
    if a.stress:
        print("--stress: not implemented yet (design/168 section 6)")


if __name__ == "__main__":
    sys.exit(main())
