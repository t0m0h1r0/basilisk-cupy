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
def configured(conf):
    """Every TwoPhase (and subclass) built inside gets ``conf``."""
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
        ns.project_start = bool(conf.get("project_start", False))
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


# --- the runs (each one job; the worker enters ``configured``) ---------------------------------------------------------
def _parts(name):
    from cases import r0_parts

    return getattr(r0_parts, name)


def run_one(conf, fn, kw):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import warnings

    warnings.filterwarnings("ignore")
    t0 = time.time()
    try:
        with configured(conf):
            if fn == "r1":
                out = _r1(conf, **kw)
            elif fn == "hydrostatic":
                from cases.r0p2_pressure_momentum import hydrostatic

                out = hydrostatic(conserving=conf["conserving"], **kw)
            elif fn == "vortex":
                from cases.r0_d2_forms import vortex_budget

                out = vortex_budget.__wrapped__("base", **kw)
            elif fn == "free_stream":
                from cases.r0_aligned_free_stream import free_stream

                out = free_stream.__wrapped__(sch="base", **kw)
            elif fn == "oblique_shear":
                from cases.r0_shear import run

                out = run(**kw)
            elif fn == "capwave":
                out = capillary_wave(**kw)
            elif fn == "layers":
                out = layers(**kw)
            elif fn == "events":
                from cases.r0_trials import events

                out = events("base-lib", **kw)
            else:
                kw = dict(kw)
                pc = {"conserving": conf["conserving"], "fixes": conf.get("fixes"),
                      "project_start": conf.get("project_start", False), "face_density": conf["face_density"],
                      "viscosity_mean": "arithmetic",        # the patch adds the harmonic mean
                      "tolerance": kw.pop("tolerance", None) or conf.get("tolerance")}
                out = _parts(fn)(conf=pc, **kw)
    except Exception as exc:  # noqa: BLE001  (a failed run is a result)
        out = {"failed": repr(exc)[:300]}
    if fn == "hydrostatic" and "history" in out:         # R5's values kept with the run (judged again later)
        h = {round(x["t"], 6): x for x in out["history"]}
        out["u_t1"] = h.get(1.0, {}).get("cells")
        out["u_t20"] = h.get(20.0, {}).get("cells")
    if fn == "capwave" and not out.get("failed") and out.get("amplitude"):
        out["wave_errors"] = _wave_errors(out)            # against the reference of its height (R9)
    out["seconds"] = time.time() - t0
    out["fn"], out["args"] = fn, {k: (list(v) if isinstance(v, tuple) else v) for k, v in kw.items()}
    return out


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
R1_FLOWS = (("tg", 0.0), ("asym", 0.0), ("tg", 0.01), ("asym", 0.01), ("mix", 0.01), ("mix", 0.05))


def r1_jobs(conf, quick):
    J = []
    for flow, nu in R1_FLOWS:
        for n in ((32,) if quick else R1_GRIDS):
            J.append((_K("R1a", flow, nu, n), conf, "r1", dict(n=n, cfl=0.5, flow=flow, nu=nu)))
    if not quick:
        for nu in (0.01, 0.05):
            for n in (64, 128, 256):
                for cfl in (0.5, 0.25, 0.125):
                    J.append((_K("R1b", nu, n, cfl), conf, "r1", dict(n=n, cfl=cfl, flow="mix", nu=nu,
                                                                     save="/tmp/r0eval_%s_r1b_%s_%d_%s.npy"
                                                                          % (conf["name"], nu, n, cfl))))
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
def r5_jobs(conf, quick):
    J = []
    for n in ((32,) if quick else (32, 64)):
        for name, off in (("face", 0.0), ("centre", 0.5 / n), ("0.3h", 0.3 / n)):
            J.append((_K("R5", n, name), conf, "hydrostatic",
                      dict(kind=conf["face_density"], theta_deg=0.0, gravity="reduced", n=n, offset=off,
                           t_end=1.0 if quick else 20.0, samples=(0.5, 1.0) if quick else (0.5, 1.0, 10.0, 20.0))))
    return J




# R6 / R7 / A7 ----------------------------------------------------------------------------------------------------
def r6_jobs(conf, quick):
    J = [(_K("R6", n, off), conf, "static_drop", dict(n=n, curvature="exact", offset=off))
         for n in ((32,) if quick else (32, 64)) for off in ((0.0, 0.0), (0.3, 0.2))]
    if not quick:                 # the extended record (not a verdict): N = 32, centre, t = 8.8, this and (i), (ii)
        J += [(_K("R6x", c["name"], 32), c, "static_drop", dict(n=32, curvature="exact", t_end=8.8))
              for c in _cmp_confs(conf)]
    return J




def r7_jobs(conf, quick):
    J = []
    for c in _cmp_confs(conf):
        for n in ((32,) if quick else (32, 64, 128)):
            for off in ((DROP_OFFSETS[0],) if quick else DROP_OFFSETS):
                J.append((_K("R7", c["name"], n, off), c, "static_drop", dict(n=n, curvature="numerical", offset=off)))
            if not quick:
                J += _spread_jobs(_K("R7s", n), c, "static_drop", dict(n=n, curvature="numerical"))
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
    same way, and max |a - a_ref| / a0 over the run (10 periods)."""
    if not r or r.get("failed") or r.get("amplitude") is None:
        return None
    ref, read = capwave_reference(r["n"], r.get("dy") or 0.0)
    e = {"period": abs(r["period"] / read["period"] - 1) if r.get("period") else None,
         "damping": abs(r["damping"] / read["damping"] - 1) if r.get("damping") else None}
    d = [abs(a - ref[round(t, 6)]) for t, a in r["amplitude"] if round(t, 6) in ref]
    e["amplitude"] = max(d) / 0.01 if d else None
    return e




# R11 --------------------------------------------------------------------------------------------------------------
def r11_jobs(conf, quick):
    J = []
    for case in (1, 2):
        for c in (_cmp_confs(conf) if case == 2 else [conf]):
            for n in ((32,) if quick else (32, 64, 128)):
                J.append((_K("R11", c["name"], case, n), c, "bubble", dict(case=case, n=n, T=0.3 if quick else 3.0,
                                                                          tolerance=1e-6)))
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
        coef, sts = {}, []
        for n in (64, 128, 256):
            paths = ["/tmp/r0eval_%s_r1b_%s_%d_%s.npy" % (conf["name"], nu, n, c) for c in (0.5, 0.25)]
            st, r = run_state(res, _K("R1b", nu, n, 0.5))
            st2, _ = run_state(res, _K("R1b", nu, n, 0.25))
            if st or st2:
                sts.append(st or st2)
                continue
            if not all(os.path.exists(p) for p in paths):
                sts.append(MISSING)
                continue
            d = float(np.abs(np.load(paths[0]) - np.load(paths[1])).max())
            dt = 0.5 / r["errors"][-1]["steps"]
            coef[n] = d / (dt / 2)
        if sts:
            ms["b|%s" % nu] = measure(None, status=worst(sts))
            continue
        if not all(finite(c) and c > 0 for c in coef.values()):
            ms["b|%s" % nu] = measure(None, status=INVALID, coefficient=coef)
            continue
        orders = [math.log(coef[a] / coef[b]) / math.log(b / a) for a, b in ((64, 128), (128, 256))]
        ms["b|%s" % nu] = measure(min(orders), status=PASS if min(orders) >= 0.8 else FAIL, limit_low=0.8,
                                  coefficient=coef, orders=orders)
    return row(ms, quick)


def get_err(r, i, q):
    e = r.get("errors") if r else None
    if not e or len(e) <= i:
        return None
    return e[i].get(q)


def j_r2(conf, res, quick, keys):
    ms = {}
    for k in _sel(keys, "R2"):
        for q, lim in (("velocity_error", TOL_LEVEL), ("mass", 1e-10), ("momentum", 1e-9),
                       ("divergence", TOL_LEVEL)):
            ms[k + "|" + q] = threshold(res, k, (q,), lim)
    return row(ms, quick)


def j_r3(conf, res, quick, keys):
    ms = {}
    for k in _sel(keys, "R2"):
        ms[k] = threshold(res, k, ("momentum",), 1e-9)
    for k in _sel(keys, "R3v"):
        ms[k] = threshold(res, k, ("momentum_change",), 1e-9)
    for k in _sel(keys, "R8"):
        ms[k] = threshold(res, k, ("momentum_max",), 1e-9)
    if not conf["conserving"]:
        ms["vortex"] = measure(None, status=NOT_RUN, note="vortex_budget is the conserving transport's only")
    return row({k: v for k, v in ms.items() if v["status"] != NOT_RUN}, quick,
               note=None if conf["conserving"] else "the drop in the vortex is not run for the non-conserving scheme")


def j_r4(conf, res, quick, keys):
    """design/168 R4: the discrete divergence of every run of every row (R11 at the tolerance 1e-6 and the spread runs
    at other tolerances left out). A run whose case does not output the divergence is MISSING: R4 can not PASS until
    every row's runs output it."""
    ms = {}
    for k in keys:
        if k.startswith("R11|") or "|tol|" in k:
            continue
        st, r = run_state(res, k, divergence_is_fail=k.startswith(("R8|", "A1|", "A7|")))
        if st:
            ms[k] = measure(None, status=st)
            continue
        if k.startswith("S3"):
            vals = [x.get("divergence") for x in r.get("rows", [])] or [None]
            v = None if any(x is None for x in vals) else max(vals)
        else:
            v = r.get("divergence")
        ms[k] = measure(v, TOL_LEVEL) if v is not None else measure(None, status=MISSING,
                                                                     note="the case does not output it")
    return row(ms, quick)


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
    return row(ms, quick, pending="(b) oblique: on hold (#178)")


def j_r6(conf, res, quick, keys):
    """design/168 R6: t in [0.5, 1]: parasitic max|u - U| <= 1e-8 and drift |U| <= 1e-8 (the old max|u| recorded)."""
    ms = {}
    for k in _sel(keys, "R6"):
        ms[k + "|parasitic"] = threshold(res, k, ("parasitic", "late_max"), TOL_LEVEL)
        ms[k + "|drift"] = threshold(res, k, ("drift", "late_max"), TOL_LEVEL)
    rec = {k: {q: get(res.get(k), q, "intervals") for q in ("drift", "parasitic")} for k in _sel(keys, "R6x")}
    return row(ms, quick, extended_record=rec)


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


def compare_rows(conf, res, prefix, grids, positions, path, spread_prefix=None, label=""):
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
        spreads = {}
        if spread_prefix:
            for nm in names:
                base = value_of(res, _K(prefix, nm, n, positions[0]), *path)[1]
                spreads["_mine" if nm == me else nm] = _spread_of(res, spread_prefix, n, nm, base, path)
        ms["%s|N%d" % (label, n)] = measure(vals[me], status=not_worse(vals[me], others, spreads), worst=vals,
                                            spread=spreads)
    return ms, worsts


def j_r7(conf, res, quick, keys):
    """design/168 R7: the parasitic flow and the drift, each "not worse" than (i) and (ii) (worst of the 5 centres),
    and the parasitic worst decreasing with N; the old max|u| recorded."""
    if quick:
        return row({}, quick)
    grids = (32, 64, 128)
    ms, w = compare_rows(conf, res, "R7", grids, DROP_OFFSETS, ("parasitic", "max"), "R7s", "parasitic")
    m2, _ = compare_rows(conf, res, "R7", grids, DROP_OFFSETS, ("drift", "max"), "R7s", "drift")
    ms.update(m2)
    me = [w[n].get(conf["name"]) for n in grids]
    if any(v is None for v in me):
        ms["parasitic|decreasing"] = measure(None, status=MISSING)
    else:
        ms["parasitic|decreasing"] = measure(me[-1], status=PASS if all(b < a for a, b in zip(me[:-1], me[1:]))
                                             else FAIL, series=me)
    old, _ = compare_rows(conf, res, "R7", grids, DROP_OFFSETS, ("old", "max"), "R7s", "old")
    rec = {k: {q: get(res.get(k), q, "intervals") for q in ("drift", "parasitic")} for k in _sel(keys, "R7x")}
    return row(ms, quick, old_reading={k: v["status"] for k, v in old.items()}, extended_record=rec)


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
            ms["N%d|%s|size" % (n, q)] = measure(sizes.get(conf["name"]),
                                                  status=not_worse(sizes.get(conf["name"]), others), others=others)
    rec = {k: {q: get(res.get(k), q, "intervals") for q in ("drift", "parasitic")} for k in _sel(keys, "A7x")}
    st = row(ms, quick, extended_record=rec)
    if not quick and all(ms["N%d|%s|grows" % (n, q)].get("existing") and
                         all(v == FAIL for v in ms["N%d|%s|grows" % (n, q)]["existing"].values())
                         for n in (32, 64) for q in ("parasitic", "drift")
                         if ms["N%d|%s|grows" % (n, q)]["status"] == FAIL):
        st["note"] = "where the candidate grows, the existing schemes grow too: recorded, back to B (design/168 A7)"
    return st


def j_r8(conf, res, quick, keys):
    ms = {}
    for k in _sel(keys, "R8"):
        st, r = run_state(res, k, divergence_is_fail=True)
        if st:
            ms[k] = measure(None, status=st)
            continue
        cfl = float(k.split("|")[2])
        vals = [r.get(q) for q in ("t", "umax", "dt_min", "dt_first", "ke_increase_max")]
        if any(v is None for v in vals):
            ms[k] = measure(None, status=MISSING)
            continue
        if not all(finite(v) for v in vals):
            ms[k] = measure(None, status=INVALID)
            continue
        t, umax, dtmin, dt0, ke = vals
        alive = t >= (0.2 if quick else 2.0) - 1e-9 and umax <= 10.0 and dtmin >= 1e-3 * dt0
        ok = alive and (cfl != 0.5 or ke <= 0.01)
        ms[k] = measure(ke, status=PASS if ok else FAIL, alive=alive, umax=umax)
    return row(ms, quick)


def j_r9(conf, res, quick, keys):
    """Each run's errors are computed at run time against the reference of its height (``wave_errors``)."""
    if quick:
        return row({}, quick)
    ms = {}
    for q in ("period", "damping", "amplitude"):
        m, _ = compare_rows(conf, res, "R9", (32, 64, 128), WAVE_OFFSETS, ("wave_errors", q), "R9s", q)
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
    return row(ms, quick, recorded=rec, definition="mu1 = 1; the common pressure gradient (design/168 R10, #229)")


def j_r11(conf, res, quick, keys):
    from cases.r0_parts import HYSING

    if quick:
        return row({}, quick)
    ms, me = {}, conf["name"]
    d = {}
    for n in (32, 64, 128):
        k = _K("R11", me, 1, n)
        ms["case1|%d|mass" % n] = threshold(res, k, ("mass",), 1e-10)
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
        if mine.get("t", 0) < 3.0 - 1e-9:
            ms["case2|%d" % n] = measure(mine.get("t"), status=FAIL, note="did not reach t = 3")
            continue
        others = {}
        for c in _cmp_confs(conf)[1:]:
            st2, o = run_state(res, _K("R11", c["name"], 2, n), divergence_is_fail=True)
            if st2 == MISSING:
                others[c["name"]] = MISSING
            elif st2 is None and o.get("t", 0) >= 3.0 - 1e-9:
                others[c["name"]] = o
        if any(v == MISSING for v in others.values()):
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
            rows_ = [x for r in runs.values() for x in r["rows"]]
            vals = {q: [x.get(q) for x in rows_] for q in ("mass", "momentum", "divergence")}
            if any(v is None for vs in vals.values() for v in vs):
                ms[tag + "|i"] = measure(None, status=MISSING)
            elif not all(finite(v) for vs in vals.values() for v in vs):
                ms[tag + "|i"] = measure(None, status=INVALID)
            else:
                ok = max(vals["mass"]) <= 1e-10 and max(vals["momentum"]) <= 1e-9 and max(vals["divergence"]) <= TOL_LEVEL
                ms[tag + "|i"] = measure(max(vals["momentum"]), status=PASS if ok else FAIL)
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


JUDGES = {"R1": j_r1, "R2": j_r2, "R3": j_r3, "R4": j_r4, "R5": j_r5, "R6": j_r6, "R7": j_r7, "R8": j_r8,
          "R9": j_r9, "R10": j_r10, "R11": j_r11, "S3": j_s3, "A1": j_a1, "A5": j_a5, "A7": j_a7}


ROWS = {"R1": r1_jobs, "R2": r2_jobs, "R3": r3_jobs, "R4": None, "R5": r5_jobs, "R6": r6_jobs, "R7": r7_jobs,
        "R8": r8_jobs, "R9": r9_jobs, "R10": r10_jobs, "R11": r11_jobs, "S3": s3_jobs, "A1": a1_jobs, "A5": a5_jobs,
        "A7": a7_jobs}
MISSING = {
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


def metadata(conf):
    from cases.r0_eval_judge import JUDGE_VERSION

    return {"design": {"file": "design/168_r0_tests.md",
                       "commit": _git("log", "-1", "--format=%H", "--", "design/168_r0_tests.md")},
            "implementation": {"commit": _git("rev-parse", "HEAD"),
                               "dirty": bool(_git("status", "--porcelain", "--", "cases", "basilisk_cupy"))},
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
            "time_steps": "each run records its steps (and dt_last where the case returns it)"}


def judge_rows(conf, rows, res, quick):
    keys_all = []
    keys = {}
    for r in rows:
        if ROWS.get(r):
            keys[r] = [k for k, *_ in ROWS[r](conf, quick)]
            keys_all += keys[r]
    out = {}
    for r in rows:
        if r in JUDGES:
            try:
                out[r] = JUDGES[r](conf, res, quick, keys_all if r == "R4" else keys.get(r, []))
            except Exception as exc:  # noqa: BLE001
                out[r] = {"status": "INVALID", "error": repr(exc)[:300]}
        elif r in MISSING:
            out[r] = {"status": "NOT RUN", "missing": MISSING[r]}
    return out


def evaluate(conf, rows, quick=False, procs=24, out=None):
    import multiprocessing as mp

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
    t0 = time.time()
    with mp.get_context("spawn").Pool(procs) as pool:
        futs = [(key, pool.apply_async(run_one, (c, fn, kw))) for key, c, fn, kw in uniq]
        for key, f in futs:
            res[key] = f.get()
    doc = {"meta": metadata(conf), "config": conf, "quick": quick, "seconds": time.time() - t0, "device": "cpu",
           "runs": {k: {a: b for a, b in v.items() if a not in ("amplitude", "history", "gap_history")}
                    for k, v in res.items()}}
    doc["rows"] = judge_rows(conf, rows, doc["runs"], quick)
    if out:
        with open(out, "w") as fh:
            json.dump(doc, fh, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
    return doc


def rejudge(path, out=None):
    """The verdicts again from a written JSON's runs (no new run). The previous verdicts are kept in ``history``
    (with the judge version and the implementation commit they came from)."""
    from cases.r0_eval_judge import JUDGE_VERSION

    doc = json.load(open(path))
    conf, res = doc["config"], doc["runs"]
    doc.setdefault("history", []).append({"rows": doc.get("rows"), "judge_version": get(doc, "meta", "judge_version"),
                                          "implementation": get(doc, "meta", "implementation")})
    doc["rows"] = judge_rows(conf, list(doc.get("rows") or ROWS), res, doc.get("quick", False))
    doc.setdefault("meta", {})["judge_version"] = JUDGE_VERSION
    doc["meta"]["rejudged_with"] = _git("rev-parse", "HEAD")
    with open(out or path, "w") as fh:
        json.dump(doc, fh, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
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
    a = ap.parse_args(argv)
    if a.rejudge:
        doc = rejudge(a.rejudge, a.out)
        for r, v in doc["rows"].items():
            print(r, v.get("status"), v.get("missing", "") or v.get("error", ""))
        return
    conf = config(a.config)
    rows = list(ROWS) + list(MISSING) if a.rows == "all" else a.rows.split(",")
    out = a.out or os.path.join("docs", "figures", "r0_eval_%s%s.json" % (conf["name"], "_quick" if a.quick else ""))
    doc = evaluate(conf, rows, quick=a.quick, procs=a.np, out=out)
    for r, v in doc["rows"].items():
        print(r, v.get("status"), v.get("missing", "") or v.get("error", ""))
    if a.stress:
        print("--stress: not implemented yet (design/168 section 6)")


if __name__ == "__main__":
    sys.exit(main())
