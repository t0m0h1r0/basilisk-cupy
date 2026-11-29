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
    out["seconds"] = time.time() - t0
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


def _spread(res, prefix, name, base, key):
    vals = [base] + [r.get(key) for k, r in res.items() if k.startswith(_K(prefix, name, "")) and
                     ("|tol|" in k or "|seed|" in k)]
    vals = [v for v in vals if v is not None]
    return (max(vals) - min(vals)) if len(vals) > 1 else None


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


def r1_judge(conf, res, quick):
    out = {"kind": "必", "pass": None, "values": {}}
    if quick:
        return out
    ok = True
    for flow, nu in R1_FLOWS:
        rows = [(n, res.get(_K("R1a", flow, nu, n))) for n in R1_GRIDS]
        rows = [(n, r) for n, r in rows if r and not r.get("failed")]
        big = [(n, r) for n, r in rows if n >= 96]
        v = {}
        for i, t in enumerate((0.125, 0.25, 0.5)):
            for q in ("max", "rms"):
                if len(big) >= 2:
                    v["%s_t%s" % (q, t)] = _slope([n for n, _ in big], [r["errors"][i][q] for _, r in big])
        out["values"]["a|%s|%s" % (flow, nu)] = v
        ok = ok and bool(v) and min(v.values()) >= 1.8
    for nu in (0.01, 0.05):
        coef = {}
        for n in (64, 128, 256):
            f = ["/tmp/r0eval_%s_r1b_%s_%d_%s.npy" % (conf["name"], nu, n, c) for c in (0.5, 0.25)]
            r = res.get(_K("R1b", nu, n, 0.5))
            if all(os.path.exists(x) for x in f) and r and not r.get("failed"):
                d = float(np.abs(np.load(f[0]) - np.load(f[1])).max())
                dt = 0.5 / r["errors"][-1]["steps"]                       # t = 0.5 over the steps (fixed CFL)
                coef[n] = d / (dt - dt / 2)
        orders = [math.log(coef[a] / coef[b]) / math.log(b / a) for a, b in ((64, 128), (128, 256))
                  if a in coef and b in coef]
        out["values"]["b|%s" % nu] = {"coefficient": coef, "orders": orders}
        ok = ok and len(orders) == 2 and min(orders) >= 0.8
    out["pass"] = ok
    return out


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


def r2_judge(conf, res, quick):
    rows = {k: r for k, r in res.items() if k.startswith("R2|")}
    worst = {q: max((r.get(q) or 0.0) for r in rows.values()) if rows else None
             for q in ("velocity_error", "mass", "momentum", "divergence")}
    failed = [k for k, r in rows.items() if r.get("failed")]
    ok = (not failed and worst["velocity_error"] <= TOL_LEVEL and worst["mass"] <= 1e-10
          and worst["momentum"] <= 1e-9)
    return {"kind": "必", "pass": None if quick else bool(ok), "values": worst, "failed": failed}


def r3_jobs(conf, quick):
    if not conf["conserving"]:
        return []                                                    # vortex_budget is the conserving transport's
    return [(_K("R3v", n), conf, "vortex", dict(n=n, t_end=1.0)) for n in ((32,) if quick else (32, 64, 128))]


def r3_judge(conf, res, quick):
    vals = {k: r.get("momentum") for k, r in res.items() if k.startswith("R2|")}
    vals.update({k: r.get("momentum_change") for k, r in res.items() if k.startswith("R3v|")})
    vals.update({k: r.get("momentum_max") for k, r in res.items() if k.startswith("R8|")})
    w = max((v for v in vals.values() if v is not None), default=None)
    out = {"kind": "必", "values": {"worst": w, "runs": len(vals)},
           "pass": None if quick or w is None else bool(w <= 1e-9)}
    if not conf["conserving"]:
        out["note"] = "the drop in the vortex (cases.r0_d2_forms.vortex_budget) is the conserving transport's only"
    return out


# R4 ---------------------------------------------------------------------------------------------------------------
def r4_judge(conf, res, quick):
    vals = {k: r.get("divergence") for k, r in res.items() if r.get("divergence") is not None
            and not k.startswith(("R11|",)) and "|tol|" not in k}
    w = max(vals.values(), default=None)
    worst = max(vals, key=vals.get) if vals else None
    return {"kind": "必", "values": {"worst": w, "where": worst, "runs": len(vals),
                                     "note": "R11 (tolerance 1e-6), the spread runs at other tolerances and the rows without the output are "
                                             "left out"},
            "pass": None if quick or w is None else bool(w <= TOL_LEVEL)}


# R5 ---------------------------------------------------------------------------------------------------------------
def r5_jobs(conf, quick):
    J = []
    for n in ((32,) if quick else (32, 64)):
        for name, off in (("face", 0.0), ("centre", 0.5 / n), ("0.3h", 0.3 / n)):
            J.append((_K("R5", n, name), conf, "hydrostatic",
                      dict(kind=conf["face_density"], theta_deg=0.0, gravity="reduced", n=n, offset=off,
                           t_end=1.0 if quick else 20.0, samples=(0.5, 1.0) if quick else (0.5, 1.0, 10.0, 20.0))))
    return J


def r5_judge(conf, res, quick):
    rows = {k: r for k, r in res.items() if k.startswith("R5|")}
    v, ok = {}, True
    for k, r in rows.items():
        h = {round(x["t"], 6): x for x in r.get("history", [])}
        u1 = h.get(1.0, {}).get("cells")
        u20 = h.get(20.0, {}).get("cells")
        v[k] = {"u_t1": u1, "u_t20": u20, "failed": r.get("failed")}
        ok = ok and not r.get("failed") and u1 is not None and u1 <= TOL_LEVEL and (quick or (u20 is not None and
                                                                                            u20 <= 1.1 * u1 + 1e-300))
    return {"kind": "必", "pass": None if quick else bool(ok), "values": v,
            "pending": "(b) oblique: on hold (#178)"}


# R6 / R7 / A7 ----------------------------------------------------------------------------------------------------
def r6_jobs(conf, quick):
    return [(_K("R6", n, off), conf, "static_drop", dict(n=n, curvature="exact", offset=off))
            for n in ((32,) if quick else (32, 64)) for off in ((0.0, 0.0), (0.3, 0.2))]


def r6_judge(conf, res, quick):
    rows = {k: r for k, r in res.items() if k.startswith("R6|")}
    v = {k: {"umax_late": r.get("umax_late"), "umax": r.get("umax"), "failed": r.get("failed")} for k, r in rows.items()}
    ok = all(not r.get("failed") and r.get("umax_late") is not None and r["umax_late"] <= TOL_LEVEL
             for r in rows.values())
    return {"kind": "必", "pass": None if quick else bool(ok), "values": v}


def r7_jobs(conf, quick):
    J = []
    for c in _cmp_confs(conf):
        for n in ((32,) if quick else (32, 64, 128)):
            for off in ((DROP_OFFSETS[0],) if quick else DROP_OFFSETS):
                J.append((_K("R7", c["name"], n, off), c, "static_drop", dict(n=n, curvature="numerical", offset=off)))
            if not quick:
                J += _spread_jobs(_K("R7s", n), c, "static_drop", dict(n=n, curvature="numerical"))
    return J


def _not_worse(conf, res, prefix, grids, positions, key, spread_prefix=None, lower_is_better=True, value=None):
    """design/168 section 1 "not worse": the worst over the positions against (i) and (ii)'s worst; equal within the
    larger spread of the two."""
    value = value or (lambda r: r.get(key))
    out = {}
    for n in grids:
        worst = {}
        for c in _cmp_confs(conf):
            vals = [value(res.get(_K(prefix, c["name"], n, p)) or {}) for p in positions]
            worst[c["name"]] = None if any(v is None for v in vals) else max(vals)
        sp = {}
        if spread_prefix:
            for c in _cmp_confs(conf):
                b = value(res.get(_K(prefix, c["name"], n, positions[0])) or {})
                vals = [b] + [value(r) for k, r in res.items() if k.startswith(_K(spread_prefix, n, c["name"], ""))]
                vals = [x for x in vals if x is not None]
                sp[c["name"]] = (max(vals) - min(vals)) if len(vals) > 1 else None
        verdict = {}
        for other in worst:
            if other == conf["name"] or worst[other] is None or worst[conf["name"]] is None:
                continue
            width = max([x for x in (sp.get(other), sp.get(conf["name"])) if x is not None], default=0.0)
            verdict[other] = bool(worst[conf["name"]] <= worst[other] + width)
        out[n] = {"worst": worst, "spread": sp, "not_worse": verdict}
    return out


def r7_judge(conf, res, quick):
    if quick:
        return {"kind": "必", "pass": None, "values": {}}
    grids = (32, 64, 128)
    v = _not_worse(conf, res, "R7", grids, DROP_OFFSETS, "umax", spread_prefix="R7s")
    ws = [v[n]["worst"][conf["name"]] for n in grids]
    decreasing = all(a is not None and b is not None and b < a for a, b in zip(ws[:-1], ws[1:]))
    ok = all(all(x.values()) for x in (v[n]["not_worse"] for n in grids)) and decreasing
    return {"kind": "必", "pass": bool(ok), "values": v, "decreasing": decreasing}


def a7_jobs(conf, quick):
    return [(_K("A7", n), conf, "static_drop", dict(n=n, curvature="numerical", U=(1.0, 0.37),
                                                    steps=200 if quick else 2000))
            for n in ((32,) if quick else (32, 64))]


def a7_judge(conf, res, quick):
    rows = {k: r for k, r in res.items() if k.startswith("A7|")}
    v = {k: {"growth": r.get("growth"), "slivers": r.get("slivers"), "failed": r.get("failed")} for k, r in rows.items()}
    ok = all(r.get("growth") is not None and r["growth"] <= 1.1 and not r.get("failed") for r in rows.values())
    return {"kind": "必", "pass": None if quick else bool(ok), "values": v}


# R8 ---------------------------------------------------------------------------------------------------------------
def r8_jobs(conf, quick):
    return [(_K("R8", n, cfl), conf, "shear_layer", dict(n=n, cfl=cfl, t_end=0.2 if quick else 2.0,
                                                          tolerance=conf["tolerance"]))
            for n in ((64,) if quick else (64, 128)) for cfl in ((0.5,) if quick else (0.5, 0.25, 0.125))]


def r8_judge(conf, res, quick):
    rows = {k: r for k, r in res.items() if k.startswith("R8|")}
    v, ok = {}, True
    for k, r in rows.items():
        cfl = float(k.split("|")[2])
        alive = (not r.get("failed") and r.get("t", 0) >= 2.0 - 1e-9 and (r.get("umax") or 0) <= 10.0
                 and r.get("dt_min", 0) >= 1e-3 * (r.get("dt_first") or 1.0))
        v[k] = {"alive": alive, "ke_increase_max": r.get("ke_increase_max"), "momentum": r.get("momentum_max"),
                "umax": r.get("umax"), "dt_min_over_first": (r.get("dt_min") or 0) / (r.get("dt_first") or 1)}
        ok = ok and alive and (cfl != 0.5 or (r.get("ke_increase_max") is not None and r["ke_increase_max"] <= 0.01))
    return {"kind": "必", "pass": None if quick else bool(ok), "values": v}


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


def r9_judge(conf, res, quick):
    if quick:
        return {"kind": "必", "pass": None, "values": {}}
    out, ok = {}, True
    for q in ("period", "damping", "amplitude"):
        def value(r, q=q):
            e = _wave_errors(r)
            return None if e is None else e.get(q)
        v = _not_worse(conf, res, "R9", (32, 64, 128), WAVE_OFFSETS, None, spread_prefix="R9s", value=value)
        out[q] = v
        ok = ok and all(all(x["not_worse"].values()) and x["not_worse"] for x in v.values())
    return {"kind": "必", "pass": bool(ok), "values": out}


# R11 --------------------------------------------------------------------------------------------------------------
def r11_jobs(conf, quick):
    J = []
    for case in (1, 2):
        for c in (_cmp_confs(conf) if case == 2 else [conf]):
            for n in ((32,) if quick else (32, 64, 128)):
                J.append((_K("R11", c["name"], case, n), c, "bubble", dict(case=case, n=n, T=0.3 if quick else 3.0,
                                                                          tolerance=1e-6)))
    return J


def r11_judge(conf, res, quick):
    from cases.r0_parts import HYSING

    if quick:
        return {"kind": "必", "pass": None, "values": {}}
    me = conf["name"]
    v, ok = {}, True
    ref = HYSING[1]
    d = {}
    for n in (32, 64, 128):
        r = res.get(_K("R11", me, 1, n)) or {}
        if r.get("failed") or r.get("v_max") is None:
            ok = False
            continue
        d[n] = (abs(r["v_max"] / ref["v_max"] - 1), abs(r["yc_end"] / 1.081 - 1))
        v["case1|%d" % n] = {"v_max": r["v_max"], "t_v_max": r["t_v_max"], "yc_3": r["yc_end"], "mass": r["mass"],
                             "dev": d[n]}
        ok = ok and r["mass"] <= 1e-10
        if n >= 64:
            ok = ok and d[n][0] <= 0.01 and d[n][1] <= 0.01
    if 32 in d and 128 in d:
        ok = ok and d[128][0] <= d[32][0] and d[128][1] <= d[32][1]
    for n in (32, 64, 128):
        mine = res.get(_K("R11", me, 2, n)) or {}
        alive = not mine.get("failed") and mine.get("t", 0) >= 3.0 - 1e-9
        others = [res.get(_K("R11", c["name"], 2, n)) or {} for c in _cmp_confs(conf)[1:]]
        others = [o for o in others if not o.get("failed") and o.get("t", 0) >= 3.0 - 1e-9]
        agree = [abs(mine["v_max"] / o["v_max"] - 1) <= 0.01 and abs(mine["yc_end"] / o["yc_end"] - 1) <= 0.01
                 for o in others] if alive else []
        v["case2|%d" % n] = {"alive": alive, "v_max": mine.get("v_max"), "yc_3": mine.get("yc_end"),
                             "mass": mine.get("mass"), "agrees_with_existing": agree,
                             "reference": HYSING[2]}
        ok = ok and alive and (not others or all(agree))
    return {"kind": "必", "pass": bool(ok), "values": v,
            "missing": "the circularity (shape): not computed yet"}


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


def s3_judge(conf, res, quick):
    """design/168 section 3: (i) mass <= 1e-10, total momentum <= 1e-9, divergence <= 1e-8 in every sample; (ii) the
    tangential velocity's L2 error decreases with N at T/4, T/2, T; (iii) max |u_f - I_f u| at T decreases with N and
    its maximum over [2T, 4T] is at most 1.1 x that over [0, 2T] (N = 64, 128). The normal velocity's error is
    recorded. The momentum is cases.r0_shear.run's (the clamped density)."""
    grids = (32,) if quick else (32, 64, 128, 256)
    out, ok = {}, True
    for nv in SHEAR_N:
        for boost in (False, True):
            runs = {N: res.get(_K("S3", nv, boost, N)) or {} for N in grids}
            failed = [N for N, r in runs.items() if r.get("failed") or not r.get("rows")]
            v = {"failed": failed}
            rows = [x for r in runs.values() for x in r.get("rows", [])]
            v["i"] = {q: max((x[q] for x in rows), default=None) for q in ("mass", "momentum", "divergence")}
            ok_i = not failed and v["i"]["mass"] <= 1e-10 and v["i"]["momentum"] <= 1e-9 and \
                v["i"]["divergence"] <= TOL_LEVEL
            l2 = {N: [x["all"]["L2"] for x in r.get("rows", [])] for N, r in runs.items()}
            v["ii"] = l2
            ok_ii = all(all(l2[b][k] < l2[a][k] for a, b in zip(grids[:-1], grids[1:])) for k in range(3)) \
                if not failed else False
            v["normal"] = {N: [x.get("normal") for x in r.get("rows", [])] for N, r in runs.items()}
            gapT = {N: r["rows"][-1]["gap"] for N, r in runs.items() if r.get("rows")}
            long = {}
            for N in (64, 128):
                rr = (res.get(_K("S3long", nv, boost, N)) or {}).get("rows", [])
                if len(rr) == 5:
                    long[N] = (max(x["gap_max_since_last"] for x in rr[:3]), max(x["gap_max_since_last"] for x in rr[3:]))
            v["iii"] = {"gap_T": gapT, "long": long}
            ok_iii = (len(gapT) == len(grids) and all(gapT[b] < gapT[a] for a, b in zip(grids[:-1], grids[1:]))
                      and len(long) == 2 and all(b <= 1.1 * a for a, b in long.values()))
            v["pass"] = {"i": bool(ok_i), "ii": bool(ok_ii), "iii": bool(ok_iii)}
            ok = ok and ok_i and ok_ii and ok_iii
            out[_K(nv, boost)] = v
    return {"kind": "必", "pass": None if quick else bool(ok), "values": out}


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


def a1_judge(conf, res, quick):
    rows = {k: r for k, r in res.items() if k.startswith("A1|")}
    v = {k: (r.get("max_err"), r.get("failed")) for k, r in rows.items()}
    vals = [x[0] for x in v.values() if x[0] is not None]
    ok = len(vals) == len(rows) and max(vals, default=1.0) <= TOL_LEVEL
    return {"kind": "必", "pass": None if quick else bool(ok), "values": v}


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


def r10_judge(conf, res, quick):
    """"Converges" (the L2 error decreases with N at the three times) for both face viscosities; the Poiseuille with
    the interface on a face is recorded only (#198). The order (least squares) is recorded."""
    if quick:
        return {"kind": "必", "pass": None, "values": {}}
    grids = (16, 32, 64, 128)
    v, ok = {}, True
    for mean in ("arithmetic", "harmonic"):
        for kind, drive in R10_KINDS:
            kind = kind + "/" + drive
            for ratio in R10_RATIOS:
                for pos in R10_POS:
                    runs = [res.get(_K("R10", mean, kind, ratio, pos, n)) or {} for n in grids]
                    if any(r.get("failed") or len(r.get("rows", [])) != 3 for r in runs):
                        good, e = False, None
                    else:
                        e = [[r["rows"][k]["error"]["all"]["L2"] for r in runs] for k in range(3)]
                        good = all(all(b < a for a, b in zip(x[:-1], x[1:])) for x in e)
                    order = [_slope(grids, x) for x in e] if e and all(min(x) > 0 for x in e) else None
                    # design/168 R10 (#229): the verdict on the common pressure gradient ("force"); the uniform
                    # acceleration is a record; the interface on a face may show #198's instability: recorded,
                    # its verdict held until the user's decision on #198
                    record_only = kind == "poiseuille/accel" or (kind.startswith("poiseuille") and pos == "face")
                    v[_K(mean, kind, ratio, pos)] = {"L2": e, "order": order, "converges": good,
                                                     "record_only": record_only}
                    if not record_only:
                        ok = ok and good
    design = {}
    for kind, drive in R10_KINDS:
        for pos in R10_POS:
            r = [res.get(_K("R10d", kind + "/" + drive, pos, n)) or {} for n in (32, 64)]
            design[_K(kind + "/" + drive, pos)] = [[x["error"]["all"]["L2"] for x in q.get("rows", [])] for q in r]
    return {"kind": "必", "pass": bool(ok), "values": v,
            "definition": "mu1 = 1, the Poiseuille driven by a common pressure gradient (design/168 R10, #229); the "
                          "uniform acceleration recorded; the face position held (#198)",
            "design_properties_mu1_1e-2": design,
            "not_runnable": "the design's properties (mu1 = 1e-2) for the Poiseuille at (1, 55): over 5e5 steps at N = 16"}


def a5_jobs(conf, quick):
    return [(_K("A5", gap), conf, "events", dict(case="tg", gap=gap, n=32 if quick else 64)) for gap in (None, 1e-7)]


def a5_judge(conf, res, quick):
    a, b = res.get(_K("A5", None)) or {}, res.get(_K("A5", 1e-7)) or {}
    if not a.get("err_max") or b.get("err_max") is None:
        return {"kind": "必", "pass": None, "values": {"without": a, "with": b}}
    jump = abs(b["err_max"] / a["err_max"] - 1)
    return {"kind": "必", "pass": None if quick else bool(jump <= 0.01),
            "values": {"err_max_without": a["err_max"], "err_max_with": b["err_max"], "relative_change": jump},
            "missing": "the second set-up (section 3, n = (0, 1) with the boost, events at 0.1, 0.1 + 1e-7, 0.25): "
                       "cases.r0_shear.run takes no events yet"}


ROWS = {
    "R1": (r1_jobs, r1_judge), "R2": (r2_jobs, r2_judge), "R3": (r3_jobs, r3_judge), "R4": (None, r4_judge),
    "R5": (r5_jobs, r5_judge), "R6": (r6_jobs, r6_judge), "R7": (r7_jobs, r7_judge), "R8": (r8_jobs, r8_judge),
    "R9": (r9_jobs, r9_judge), "R11": (r11_jobs, r11_judge), "S3": (s3_jobs, s3_judge), "A1": (a1_jobs, a1_judge),
    "A7": (a7_jobs, a7_judge), "R10": (r10_jobs, r10_judge), "A5": (a5_jobs, a5_judge),
}
MISSING = {
    "A2": "the c = 1/2 test with a non-uniform carrying velocity is in tests/ (#160), not wired to the entry yet",
    "A3": "the wall / mirrored-periodic transport test (note 112) is not wired to the entry yet",
    "A4": "the local budget (cases.r0_local_budget) is not wired to the entry yet",
    "A6": "not applicable: the library's time integration carries with the projected face velocity (no prediction)",
}


def evaluate(conf, rows, quick=False, procs=24, out=None):
    import multiprocessing as mp

    J = []
    for r in rows:
        jobs = ROWS[r][0] if r in ROWS else None
        if jobs is not None:
            J += jobs(conf, quick)
    seen, uniq = set(), []
    for key, c, fn, kw in J:
        if (key, c["name"]) not in seen:
            seen.add((key, c["name"]))
            uniq.append((key, c, fn, kw))
    res = {}
    t0 = time.time()
    with mp.get_context("spawn").Pool(procs) as pool:
        futs = [(key, pool.apply_async(run_one, (c, fn, kw))) for key, c, fn, kw in uniq]
        for key, f in futs:
            res[key] = f.get()
    verdict = {}
    for r in rows:
        if r in ROWS:
            try:
                verdict[r] = ROWS[r][1](conf, res, quick)
            except Exception as exc:  # noqa: BLE001
                verdict[r] = {"error": repr(exc)[:300]}
        elif r in MISSING:
            verdict[r] = {"missing": MISSING[r]}
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:  # noqa: BLE001
        commit = None
    doc = {"config": conf, "rows": verdict, "quick": quick, "commit": commit, "seconds": time.time() - t0,
           "device": "cpu", "runs": {k: {a: b for a, b in v.items() if a not in ("amplitude", "history", "series",
                                                                              "gap_history")}
                                     for k, v in res.items()}}
    if out:
        with open(out, "w") as fh:
            json.dump(doc, fh, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))
    return doc


def rejudge(path, out=None):
    """The verdicts again from a written JSON's runs (no new run; rows whose judge needs data that the JSON does not
    keep, e.g. R9's amplitudes, are left as they were)."""
    doc = json.load(open(path))
    conf, res = doc["config"], doc["runs"]
    for r in list(doc["rows"]):
        if r in ROWS and r not in ("R5", "R9"):        # their judges need the histories the JSON drops
            try:
                doc["rows"][r] = ROWS[r][1](conf, res, doc.get("quick", False))
            except Exception as exc:  # noqa: BLE001
                doc["rows"][r] = {"error": repr(exc)[:300]}
    doc["rejudged"] = True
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
            print(r, {k: v.get(k) for k in ("kind", "pass", "missing", "error") if k in v})
        return
    conf = config(a.config)
    rows = list(ROWS) + list(MISSING) if a.rows == "all" else a.rows.split(",")
    out = a.out or os.path.join("docs", "figures", "r0_eval_%s%s.json" % (conf["name"], "_quick" if a.quick else ""))
    doc = evaluate(conf, rows, quick=a.quick, procs=a.np, out=out)
    for r, v in doc["rows"].items():
        print(r, {k: v.get(k) for k in ("kind", "pass", "missing", "error") if k in v})
    if a.stress:
        print("--stress: not implemented yet (design/168 section 6)")


if __name__ == "__main__":
    sys.exit(main())
