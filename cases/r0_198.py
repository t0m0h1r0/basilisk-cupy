"""#198 (design/198_poiseuille_aligned.md, sections 7.2 and 7.5): candidate (a), the projection's input face velocity
interpolated with the two cells' densities as weights, uf*_f = (rho_a u_a + rho_b u_b) / (rho_a + rho_b) + dt a_f, on
every face whose two cells' densities differ (elsewhere the library's arithmetic mean, bit-identical), from a hook on the
"projection" stage (the library is unchanged). F1: the two-layer Poiseuille of the audit's reproduction (audit/d198/exp.py:
rho 1 / 1/ratio, mu 1 / (1/55), F = 1 as the face acceleration F alpha, interface on the face y = 1/2 or 0.001 cell
above, N = 32, at rest, the seed 1e-12 (1 + cos 2 pi 8 x) in the first light row).

    python -m cases.r0_198 F1      # docs/figures/r0_198_f1.json
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np

J0, M = 16, 8


def candidate_a(ns, tp):
    """Register (a) on ``ns`` ("projection" stage, after the library has formed uf = I_f(u) + dt a)."""
    xp = ns.grid.xp

    def massw(s):
        rho = s.rho if not np.isscalar(s.rho) else None
        if rho is None:
            return
        dt = s.clock.dt
        s.u.fill_ghosts()
        for ax in range(2):
            u = s.u[ax].interior
            per = ax in s.periodic
            if per:
                ua, ub = xp.roll(u, 1, axis=ax), u
                ra, rb = xp.roll(rho, 1, axis=ax), rho
                lo = [slice(None)] * 2
                lo[ax] = slice(0, -1)           # faces 0..n-1 (face 0 = between cell n-1 and 0)
                uf = xp.array(s.uf[ax], copy=True)
                w = (ra * ua + rb * ub) / (ra + rb)
                cur = uf[tuple(lo)]
                diff = ra != rb
                cur[diff] = w[diff] + dt * s.a[ax][tuple(lo)][diff]
                hi = [slice(None)] * 2
                hi[ax] = slice(-1, None)
                first = [slice(None)] * 2
                first[ax] = slice(0, 1)
                uf[tuple(hi)] = uf[tuple(first)]   # the periodic face n is face 0
                s.uf[ax] = uf
            else:
                sl_a = [slice(None)] * 2
                sl_b = [slice(None)] * 2
                sl_a[ax], sl_b[ax] = slice(0, -1), slice(1, None)
                ua, ub = u[tuple(sl_a)], u[tuple(sl_b)]
                ra, rb = rho[tuple(sl_a)], rho[tuple(sl_b)]
                w = (ra * ua + rb * ub) / (ra + rb)
                uf = xp.array(s.uf[ax], copy=True)
                inner = [slice(None)] * 2
                inner[ax] = slice(1, -1)
                cur = uf[tuple(inner)]
                diff = ra != rb
                cur[diff] = w[diff] + dt * s.a[ax][tuple(inner)][diff]
                s.uf[ax] = uf
        s._apply_uf_bc(s.uf)

    ns.on("projection", massw, after=True)


def poiseuille(mod="base", ratio=1000.0, dtn=0.1, offset=0.0, seed=0.0, t_end=8.0, n=32, tol=1e-10):
    import warnings

    warnings.filterwarnings("ignore")
    from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
    from basilisk_cupy.boundary import Dirichlet, Neumann, Periodic
    from basilisk_cupy.time.basilisk_centered import CenteredNS
    from cases import r0_parts as P

    h = 1.0 / n
    rho, mu = (1.0, 1.0 / ratio), (1.0, 1.0 / 55.0)
    grid = CartesianGrid((n, n))
    ns = CenteredNS(grid, periodic=(0,), uf_normal={"bottom": 0.0, "top": 0.0},
                    tangential={"bottom": Dirichlet(0.0), "top": Dirichlet(0.0)}, tolerance=tol, mu=1.0)
    ns.DT = dtn / n
    bc = BoundaryConditions()
    for side in (0, 1):
        bc.set((0, side), Periodic())
        bc.set((1, side), Neumann(0.0))
    yi = 0.5 + offset * h
    f1 = np.clip((yi - np.arange(n) * h) / h, 0.0, 1.0)
    f0 = np.tile(f1, (n, 1))
    xc = (np.arange(n) + 0.5) * h
    j0 = int(yi / h)
    f0[:, j0] += seed * (1.0 + np.cos(2 * math.pi * M * xc))
    tp = P.two_phase(ns, CellField.from_interior(grid, f0.copy(), bc), rho, mu, {"tolerance": tol})
    ns.a_is_constant = False

    def force(s):
        s.a[0] = s.a[0] + 1.0 * s.alpha[0]

    ns.on("acceleration", force)
    if mod == "a":
        candidate_a(ns, tp)
    t0 = time.time()
    ns.start(events=[t_end / 2, t_end])
    dev_first, dev_second, blew, uy = 0.0, 0.0, None, 0.0
    while ns.clock.t < t_end - 1e-12:
        try:
            ns.step()
        except Exception as exc:  # noqa: BLE001
            blew = repr(exc)[:80]
            break
        u = np.asarray(ns.u[0].interior)
        v = np.asarray(ns.u[1].interior)
        dev = max(float(np.abs(u - u.mean(0)).max()), float(np.abs(v).max()))
        uy = max(uy, float(np.abs(v).max()))
        if ns.clock.t <= t_end / 2 + 1e-12:
            dev_first = max(dev_first, dev)
        else:
            dev_second = max(dev_second, dev)
        if not np.isfinite(dev) or dev > 1.0:
            blew = "stopped at t = %.3f, dev %.2e" % (ns.clock.t, dev)
            break
    exact = P._layers_exact("poiseuille", yi, mu, 1.0, 1.0)
    ue = np.tile(P._cell_averages_1d(exact, n, yi), (n, 1))
    e = np.abs(np.asarray(ns.u[0].interior) - ue)
    return {"mod": mod, "ratio": ratio, "dtn": dtn, "offset": offset, "seed": seed, "n": n, "t": float(ns.clock.t),
            "steps": ns.clock.i, "blew": blew, "xdev_first": dev_first, "xdev_second": dev_second,
            "grows": (dev_second > 3 * dev_first) if dev_first > 0 else (dev_second > 1e-8), "uy_max": uy,
            "f_change": float(np.abs(np.asarray(tp.f.interior) - f0).max()),
            "error_L2": float(np.sqrt((e * e).mean())), "error_max": float(e.max()), "seconds": time.time() - t0}


def _job(kw):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    return poiseuille(**kw)


def f1_jobs():
    J = [dict(mod="a", ratio=r, dtn=d, offset=o, seed=s) for r in (1000.0, 300.0, 100.0) for d in (0.29, 0.1)
         for o in (0.0, 0.001) for s in (0.0, 1e-12)]
    J += [dict(mod="base", ratio=1000.0, dtn=d, offset=0.0, seed=s) for d in (0.29, 0.1) for s in (0.0, 1e-12)]
    J += [dict(mod=m, ratio=1000.0, dtn=0.1, offset=0.3, n=n) for m in ("a", "base") for n in (16, 32, 64)]
    return J


def main():
    import multiprocessing as mp

    which = sys.argv[1] if len(sys.argv) > 1 else "F1"
    if which == "F3":
        return f3_main()
    if which == "F24":
        return f24_main()
    if which == "extra":
        return extra_main()
    if which != "F1":
        raise SystemExit("F1 | F3")
    with mp.get_context("spawn").Pool(int(os.environ.get("NP", "10"))) as pool:
        res = pool.map(_job, f1_jobs())
    with open(os.path.join("docs", "figures", "r0_198_f1.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    for r in res:
        print(r["mod"], r["ratio"], r["dtn"], r["offset"], r["seed"], r["n"], "blew", r["blew"],
              "xdev %.2e -> %.2e grows %s" % (r["xdev_first"], r["xdev_second"], r["grows"]),
              "uy %.1e f %.1e err L2 %.2e" % (r["uy_max"], r["f_change"], r["error_L2"]), round(r["seconds"]))


# --- F3: the properties (a) should keep (design/198 7.5) --------------------------------------------------------------
import contextlib  # noqa: E402


STORE = []


@contextlib.contextmanager
def configured(mod):
    """Every TwoPhase(conserving=True) built inside: the library's R0 options (D1, D2 limited, project_start) and,
    with mod "a", candidate (a)."""
    from basilisk_cupy.interface import two_phase

    init = two_phase.TwoPhase.__init__

    def patched(self, ns, f, **k):
        k.pop("conserving_stale_ghosts", None)
        if k.get("conserving"):
            k.update(conserving_consistent=True, conserving_slope_limit=3.0)
        init(self, ns, f, **k)
        ns.project_start = True
        STORE[:] = [(ns, self)]
        if mod == "a":
            candidate_a(ns, self)

    two_phase.TwoPhase.__init__ = patched
    try:
        yield
    finally:
        two_phase.TwoPhase.__init__ = init


def f3_one(a):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import warnings

    warnings.filterwarnings("ignore")
    row, mod, kw = a
    t0 = time.time()
    with configured(mod):
        if row == "free":
            from cases.r0_aligned_free_stream import free_stream

            out = free_stream.__wrapped__(sch="base", **kw)
            out = {"value": out["max_err"]}
        elif row == "static":
            from cases.r0_parts import static_drop

            out = static_drop(curvature="exact", **kw)
            out = {"value": out["umax"], "u_end": out["speed_end"]["all"]["Linf"]}
        elif row == "momentum":
            from cases.r0_d2_forms import vortex_budget

            out = vortex_budget.__wrapped__("base", **kw)
            out = {"value": out["momentum_change"], "mass": out["mass_change"]}
        elif row == "shear":
            from cases.r0_shear import run

            out = run(**kw)
            rows = out.get("rows", [])
            out = {"value": [r["all"]["L2"] for r in rows], "band": [r["band"]["L2"] for r in rows],
                   "mass": max((r["mass"] for r in rows), default=None),
                   "momentum": max((r["momentum"] for r in rows), default=None),
                   "divergence": max((r["divergence"] for r in rows), default=None), "failed": out.get("failed")}
    out.update({"row": row, "mod": mod, "args": {k: (list(v) if isinstance(v, tuple) else v) for k, v in kw.items()},
                "seconds": time.time() - t0})
    return out


def f3_jobs():
    J = []
    for mod in ("base", "a"):
        for shp in ("column", "column+0.3", "square", "band2"):
            for U in ((1.0, 0.0), (0.0, 1.0), (1.0, 0.37)):
                J.append(("free", mod, dict(name=shp, ratio=1e3, U=U, n=32, cfl=0.5, steps=600)))
        for n in (32, 64):
            for off in ((0.0, 0.0), (0.3, 0.2)):
                J.append(("static", mod, dict(n=n, offset=off)))
            J.append(("momentum", mod, dict(n=n, t_end=0.5)))
        for nv in ((0, 1), (1, 1), (1, 2)):
            for N in (32, 64, 128):
                J.append(("shear", mod, dict(n=nv, boost=True, N=N)))
    return J


def f3_main():
    import multiprocessing as mp

    with mp.get_context("spawn").Pool(int(os.environ.get("NP", "12"))) as pool:
        res = pool.map(f3_one, f3_jobs())
    with open(os.path.join("docs", "figures", "r0_198_f3.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    for r in res:
        print(r["row"], r["mod"], r["args"], r.get("value"), r.get("band", ""), round(r["seconds"]))


# --- F2 (capillary wave, design/168 R9's five positions, t <= 1.2) and F4 (Hysing's case 2, N = 32) -----------------
WAVE_OFFSETS = ((0.0, 0.0), (0.25, 0.0), (0.5, 0.0), (0.0, 0.3), (0.5, 0.5))


def f24_one(a):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import warnings

    warnings.filterwarnings("ignore")
    row, mod, kw = a
    t0 = time.time()
    with configured(mod):
        if row == "wave":
            from cases.r0_time179 import capillary_wave

            r = capillary_wave("c", **kw)
            out = {"damping": r.get("damping"), "period": r.get("period"), "damping_column": r.get("damping_column"),
                   "failed": r.get("failed")}
        else:
            from cases.r0_parts import bubble

            r = bubble(case=2, n=32, conf={"tolerance": 1e-6, "fixes": True, "project_start": True})
            out = {k: r[k] for k in ("v_max", "t_v_max", "yc_end", "mass", "failed", "steps")}
    out.update({"row": row, "mod": mod, "args": {k: (list(v) if isinstance(v, tuple) else v) for k, v in kw.items()},
                "seconds": time.time() - t0})
    return out


def f24_main():
    import multiprocessing as mp

    J = [("wave", m, dict(n=n, dx=o[0], dy=o[1])) for m in ("base", "a") for n in (64, 32) for o in WAVE_OFFSETS]
    J += [("bubble", m, {}) for m in ("base", "a")]
    with mp.get_context("spawn").Pool(int(os.environ.get("NP", "12"))) as pool:
        res = pool.map(f24_one, J)
    with open(os.path.join("docs", "figures", "r0_198_f24.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    for r in res:
        print(r["row"], r["mod"], r["args"], {k: r.get(k) for k in ("damping", "period", "v_max", "yc_end", "mass")},
              round(r["seconds"]))


# --- the audit's requests on PR #234: band / interior split of (a) - base, hydrostatic (reduced), local budget ---------
def _fields(row, mod, kw):
    from basilisk_cupy.backend import to_numpy

    with configured(mod):
        if row == "wave":
            from cases.r0_time179 import capillary_wave

            capillary_wave("c", **kw)
        else:
            from cases.r0_parts import bubble

            bubble(case=2, n=32, conf={"tolerance": 1e-6, "fixes": True, "project_start": True})
    ns, tp = STORE[0]
    return (np.stack([to_numpy(c.interior) for c in ns.u.components]), to_numpy(tp.f.interior), tp)


def split_one(a):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import warnings

    warnings.filterwarnings("ignore")
    from cases.r0_combined import _band_cells

    row, kw = a
    ub, fb, tp = _fields(row, "base", kw)
    ua, fa, _ = _fields(row, "a", kw)
    band = np.asarray(_band_cells(fb, tp, 3)) > 0          # within 3 cells of the base run's interfacial cells
    d = np.hypot(*(ua - ub))
    umax = float(np.hypot(*ub).max())
    out = {"row": row, "args": kw, "umax": umax}
    for key, sel in (("band", band), ("interior", ~band)):
        x = d[sel]
        out[key] = {"L2": float(np.sqrt((x * x).mean())), "max": float(x.max()), "cells": int(x.size)}
    out["f_diff_max"] = float(np.abs(fa - fb).max())
    return out


def hydro_one(a):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import warnings

    warnings.filterwarnings("ignore")
    mod, th, off = a
    from cases.r0p2_pressure_momentum import hydrostatic

    with configured(mod):
        r = hydrostatic("smooth", th, "reduced", 32, t_end=1.0, offset=off, samples=(0.5, 1.0))
    h = r["history"][-1] if r["history"] else {}
    return {"mod": mod, "theta": th, "offset": off, "u_t1": h.get("cells"), "uf_t1": h.get("faces"),
            "failed": r["failed"]}


def budget_one(mod):
    """cases/r0_local_budget's drop in a vortex with (a) added (TwoPhase's own options as in that check)."""
    import warnings

    warnings.filterwarnings("ignore")
    from basilisk_cupy.interface import two_phase
    from cases import r0_local_budget as B
    from cases.r0_aligned_free_stream import shape

    init = two_phase.TwoPhase.__init__

    def patched(self, ns, f, **k):
        init(self, ns, f, **k)
        if mod == "a":
            candidate_a(ns, self)

    two_phase.TwoPhase.__init__ = patched
    try:
        cap = B._flow(lambda g: shape("drop", g), "base")
        r = B.summarise(cap, scale_q=2.5)
    finally:
        two_phase.TwoPhase.__init__ = init
    return {"mod": mod, "worst": r["worst"], "zero_momentum_flux_faces": r["zero_momentum_flux_faces"],
            "sweeps": len(cap)}


def extra_main():
    import multiprocessing as mp

    J = [("wave", dict(n=n, dx=0.0, dy=dy)) for n in (32, 64) for dy in (0.0, 0.3)] + [("bubble", {})]
    H = [(m, th, off) for m in ("base", "a") for th in (0.0, 26.565, 45.0) for off in (0.0, 0.0137)]
    with mp.get_context("spawn").Pool(int(os.environ.get("NP", "10"))) as pool:
        split = pool.map(split_one, J)
        hydro = pool.map(hydro_one, H)
        budget = pool.map(budget_one, ["base", "a"])
    res = {"split": split, "hydrostatic": hydro, "budget": budget}
    with open(os.path.join("docs", "figures", "r0_198_extra.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    for r in split:
        print("split", r["row"], r["args"], "umax %.3g" % r["umax"], "band L2 %.2e max %.2e" % (r["band"]["L2"], r["band"]["max"]),
              "interior L2 %.2e max %.2e" % (r["interior"]["L2"], r["interior"]["max"]))
    for r in hydro:
        print("hydro", r)
    for r in budget:
        print("budget", r["mod"], {k: "%.1e" % v for k, v in r["worst"].items()}, r["zero_momentum_flux_faces"])


if __name__ == "__main__":
    main()
