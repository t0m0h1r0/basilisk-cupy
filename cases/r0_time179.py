"""#179 (design/179_time_integration.md, PR #186 at 59d8817; B's approval of 2026-11-28): the time-integration
candidates built from hooks on the library (unchanged), and the tests T1 / T2 of the design's section 6.

Configurations (``scheme(name)``; every TwoPhase(conserving=True) built inside gets them):
  c-lib  the library's defaults
  c      the current scheme of the design's 4.1: D1 (conserving_consistent), D2 limited (theta = 3), project_start
  d0     c + conserving_predict's carrying velocity (BCG prediction with the saved g, projection over dt/2, force
         from f^{n+1}), with the walls' normal face velocity of the interpolation (``d0-lib``: the library's option
         as it is, which leaves O(dt) normal velocity on the walls)
  d1     c + the velocity-Verlet form of the design's 4.2: the carrying face velocity
           uf^{n+1/2} = Pi_{dt/2}[alpha^n](B(u^n; 0) + dt/2 a^n),  a^n = a_f[phi^n, f^n; alpha^n]
         (no saved g), g_P = C(a^n - alpha^n grad pf); the face value's source g_P outside the interface band
         (1 cell, note 117) and 0 inside; the viscous step's dt g in / out with g_P (V-BE); the interfacial force
         from (phi^n + phi^{n+1}) / 2 (phi^n the one stored at the previous step's force); the effective CFL number
         of uf^{n+1/2} checked (> 0.5: dt x 0.9 x 0.5 / CFL and the prediction redone, at most twice)
  b2     c + the half-step stage of the design's 4.3 on copies: (f~, u~) = T_{dt/2}[uf^n](f^n, u^n; 0), P(f~),
         V_{dt/2} (with the saved g, the current step's form), a~ = a_f[phi(f~), f~; alpha~],
         uf^{n+1/2} = Pi_{dt/2}[alpha~](I_f u~ + dt/2 a~), g~ = C(a~ - alpha~ grad pi~); then as d1 with g~

T1 (capillary wave, note 122's condition 9, N = 32 / 64, t <= 1.2) and T2 (mu / 100, 2000 steps; static drop with
the numerical curvature, N = 32, 2000 steps). The interface positions of B's reading beta (fixed before the runs):
OFFSETS, fractions of a cell (x phase, mean height). Spread of the solver tolerance and of a small perturbation:
SPREAD.

    python -m cases.r0_time179 t1      # docs/figures/r0_time179_t1.json
    python -m cases.r0_time179 t2      # docs/figures/r0_time179_t2.json
    python -m cases.r0_time179 checks  # the checks after the results (docs/figures/r0_time179_checks.json)
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import sys
import time

import numpy as np

RHO = (1.0, 1e-3)
MU = (1e-2, 1e-2 / 55.0)
EXACT_PERIOD, EXACT_DAMPING = 0.4025716727004185, 0.7146625675736967   # audit C-2 (docs/figures/capwave_exact_audit.json)
SCHEMES = ("c-lib", "c", "d0", "d0-lib", "d1", "d1-nosrc", "b2", "v2i", "d1-p0", "c-p0")
GAMMA = 1.0 - 1.0 / math.sqrt(2.0)          # SDIRK2 (#214)
# B's reading beta (#179): interface positions fixed before the measurement, (x phase, mean height) in cells
OFFSETS = ((0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.25, 0.25), (0.5, 0.5), (0.37, 0.13))
# the spread of the base position: the solver tolerance and a small perturbation of the phase (1e-3 cell)
SPREAD = (dict(tolerance=1e-9), dict(tolerance=1e-11), dict(dx=1e-3), dict(dx=-1e-3))
BAND = 1
CFL_REDO = 2


# --- the configurations -----------------------------------------------------------------------------------------------
def _combine(pots, tp):
    """The potentials summed as TwoPhase._interfacial_force does (NODATA outside the interface)."""
    from basilisk_cupy.interface.heights import NODATA

    xp = tp.f.grid.xp
    phi = None
    for pot in pots:
        p = pot(tp)
        phi = p if phi is None else xp.where((phi == NODATA) | (p == NODATA), xp.where(phi == NODATA, p, phi), phi + p)
    return phi


def _force(tp, phi, alpha, f):
    """a_f[phi, f; alpha] as TwoPhase._interfacial_force (f clamped), face arrays."""
    from basilisk_cupy.interface.heights import NODATA, pad_bc

    xp = tp.f.grid.xp
    fc = xp.minimum(xp.maximum(f, 0.0), 1.0)
    fp = pad_bc(fc, tp.f.bc, 1)
    php = pad_bc(phi, tp.f.bc, 1)
    n = phi.shape
    h = float(tp.f.grid.h[0])
    out = []
    for ax in range(2):
        lo = [slice(1, 1 + n[0]), slice(1, 1 + n[1])]
        lo[ax] = slice(0, n[ax] + 1)
        hi = list(lo)
        hi[ax] = slice(1, n[ax] + 2)
        fl, fr = fp[tuple(lo)], fp[tuple(hi)]
        pl, pr = php[tuple(lo)], php[tuple(hi)]
        okl, okr = pl < NODATA, pr < NODATA
        phif = xp.where(okl & okr, (pr + pl) / 2.0, xp.where(okr, pr, xp.where(okl, pl, 0.0)))
        out.append(xp.where(fr != fl, alpha[ax] * phif * (fr - fl) / h, 0.0))
    return out


def _cell_accel(ns, a_faces, p):
    """C(a - alpha grad p) through the library's centered_gradient (the walls' rule included), without touching
    ns.g / ns.a / ns.p."""
    from basilisk_cupy.fields import FaceField

    g_save = [c.interior.copy() for c in ns.g.components]
    a_save, p_save, const = ns.a, ns.p, ns.a_is_constant
    ns.a = FaceField(ns.grid, [x for x in a_faces], "a_pred")
    ns.p = p
    try:
        ns.centered_gradient()
        out = [c.interior.copy() for c in ns.g.components]
    finally:
        ns.a, ns.p, ns.a_is_constant = a_save, p_save, const
        for c, g0 in zip(ns.g.components, g_save):
            c.interior = g0
        ns.g.fill_ghosts()
    return out


def _band_mask(tp):
    """1 away from the interface band (cells with 0 < f < 1 and their neighbours within BAND), 0 in it."""
    from cases.r0_combined import _band_cells

    return 1.0 - _band_cells(tp.f.interior, tp, BAND)


def _setup(ns, tp, name, record, external=None):
    from basilisk_cupy.fields import FaceField
    from basilisk_cupy.interface.heights import NODATA
    from basilisk_cupy.linear.viscosity import viscosity
    from basilisk_cupy.projection.approximate import project
    from basilisk_cupy.terms.convection.bcg import prediction

    grid = tp.f.grid
    xp = grid.xp
    h = float(grid.h[0])
    st = {"phi_n": None, "phi_next": None, "orig": None}
    zero_g = ns.g.copy()
    for c in zero_g.components:
        c.interior = 0.0 * c.interior
    zero_g.fill_ghosts()

    def mid(t):                                                   # d-4: the force from (phi^n + phi^{n+1}) / 2
        cur = _combine(st["orig"], t)
        st["phi_next"] = cur
        prev = st["phi_n"]
        if prev is None:
            return cur
        okc, okp = cur < NODATA / 2, prev < NODATA / 2
        return xp.where(okc & okp, 0.5 * (prev + cur), xp.where(okc, cur, xp.where(okp, prev, NODATA)))

    def capture():
        if name == "d0":
            st["orig"] = list(tp.potentials)
            return
        if not (len(tp.potentials) == 1 and tp.potentials[0] is mid):
            st["orig"] = list(tp.potentials)
            tp.potentials[:] = [mid] if st["orig"] else []

    def a_now():
        """a^n = a_f[phi^n, f^n; alpha^n] + the external force at t^n (``external(ns, t)``: face arrays)."""
        if not st["orig"]:
            out = [xp.zeros_like(ns.alpha[ax]) for ax in range(2)]
        else:
            if st["phi_n"] is None:
                st["phi_n"] = _combine(st["orig"], tp)
            out = _force(tp, st["phi_n"], ns.alpha, tp.f.interior)
        if external is not None:
            ext = external(ns, ns.clock.t)
            out = [o + e for o, e in zip(out, ext)]
        return out

    def walls(uf):
        """The normal face velocity on the walls from u's boundary conditions (the interpolation's value: 0 on a
        slip or no-slip wall). BCG's prediction leaves O(dt) there, which the Neumann projection cannot remove
        (the library's conserving_predict does the same: the multigrid then runs to its iteration limit)."""
        ns._apply_uf_bc(uf)
        fv = None
        for ax in range(2):
            if ax in ns.periodic:
                continue
            fv = fv or ns.face_velocity()
            idx = [slice(None)] * 2
            for k in (0, -1):
                idx[ax] = k
                uf[ax][tuple(idx)] = fv[ax][tuple(idx)]
        return uf

    def predict_d1(dt):
        an = a_now()
        uf = walls(prediction(ns.u, zero_g, dt))
        for ax in range(2):
            uf[ax] = uf[ax] + 0.5 * dt * an[ax]
        walls(uf)
        ns.mgpf = project(uf, ns.pf, ns.alpha, dt / 2.0, ops=ns.ops, nrelax=ns.mgpf.nrelax or 4,
                          tolerance=ns.tolerance, basilisk_tolerance=True)
        walls(uf)
        record["mgpf_max"] = max(record.get("mgpf_max", 0), int(getattr(ns.mgpf, "i", 0) or 0))
        return uf, _cell_accel(ns, an, ns.pf)

    def predict_v2i(dt):
        """design/214 V2-I steps 1-2: (rho - dt/2 L) W = rho u^n with (rho^n, mu^n), a_V = (W - u^n) / (dt / 2); a_V
        is the BCG prediction's source (as BCG's g) and enters the half-step projection; g_P includes its response."""
        st["un"] = [c.interior.copy() for c in ns.u.components]
        aV = ns.g.copy()
        if ns.mu is not None:
            W = ns.u.copy()
            W.fill_ghosts()
            mg = viscosity(W, ns.mu, ns.rho, 0.5 * dt, tolerance=ns.tolerance)
            record["visc_iters"] = record.get("visc_iters", 0) + int(getattr(mg, "i", 0) or 0)
            for c, w, u0 in zip(aV.components, W.components, st["un"]):
                c.interior = (w.interior - u0) / (0.5 * dt)
        else:
            for c in aV.components:
                c.interior = 0.0 * c.interior
        aV.fill_ghosts()
        st["aV"] = [c.interior.copy() for c in aV.components]
        an = a_now()
        uf = walls(prediction(ns.u, aV, dt))
        for ax in range(2):
            uf[ax] = uf[ax] + 0.5 * dt * an[ax]
        walls(uf)
        ns.mgpf = project(uf, ns.pf, ns.alpha, dt / 2.0, ops=ns.ops, nrelax=ns.mgpf.nrelax or 4,
                          tolerance=ns.tolerance, basilisk_tolerance=True)
        walls(uf)
        record["mgpf_max"] = max(record.get("mgpf_max", 0), int(getattr(ns.mgpf, "i", 0) or 0))
        # g_P = C(a^n - alpha grad pf): the pressure answers the prediction including a_V
        return uf, _cell_accel(ns, an, ns.pf)

    class SDIRK2:
        """design/214 V2-I step 4 with (rho^{n+1}, mu^{n+1}): the library calls solve on u = u* + dt g_P; with
        a = (u - u^n) / dt: (rho - g dt L) U1 = rho (u^n + g dt a), k1 = (U1 - u^n) / (g dt),
        (rho - g dt L) U2 = rho (u^n + (1 - g) dt k1 + g dt a); u = U2 (the library then subtracts dt g_P)."""

        def solve(self, u, mu, rho, dt, tolerance=1e-3):
            g = GAMMA
            un = st["un"]
            a = [(c.interior - u0) / dt for c, u0 in zip(u.components, un)]
            for c, u0, aa in zip(u.components, un, a):
                c.interior = u0 + g * dt * aa
            u.fill_ghosts()
            m1 = viscosity(u, mu, rho, g * dt, tolerance=tolerance)
            k1 = [(c.interior - u0) / (g * dt) for c, u0 in zip(u.components, un)]
            for c, u0, kk, aa in zip(u.components, un, k1, a):
                c.interior = u0 + (1 - g) * dt * kk + g * dt * aa
            u.fill_ghosts()
            m2 = viscosity(u, mu, rho, g * dt, tolerance=tolerance)
            record["visc_iters"] = record.get("visc_iters", 0) + int(getattr(m1, "i", 0) or 0) + \
                int(getattr(m2, "i", 0) or 0)
            return m2

    if name == "v2i":
        ns.viscous = SDIRK2()

    def predict_d0(dt):
        """conserving_predict's prediction (the saved g, the projection over dt / 2), with the walls' normal face
        velocity as above."""
        uf = walls(prediction(ns.u, ns.g, dt))
        ns.mgpf = project(uf, ns.pf, ns.alpha, dt / 2.0, ops=ns.ops, nrelax=ns.mgpf.nrelax or 4,
                          tolerance=ns.tolerance, basilisk_tolerance=True)
        walls(uf)
        return uf, None

    def predict_b2(dt):
        tau = 0.5 * dt
        f0 = tp.f.interior.copy()
        u0 = [c.interior.copy() for c in ns.u.components]
        al0 = [ns.alpha[ax].copy() for ax in range(2)]
        mu0 = [ns.mu[ax].copy() for ax in range(2)] if ns.mu is not None else None
        rho0 = ns.rho.copy() if hasattr(ns.rho, "copy") else ns.rho
        dt0, src0 = ns.clock.dt, tp.conserving_source
        ptil = ns.p.copy()
        try:
            ns.clock.dt = tau
            tp.conserving_source = False
            tp._vof(ns)                                           # T_{dt/2}[uf^n](f^n, u^n; 0)
            tp._properties(ns)                                    # P(f~)
            if ns.mu is not None:                                 # V_{dt/2}, the current step's form (saved g)
                ns.correction(tau)
                viscosity(ns.u, ns.mu, ns.rho, tau, tolerance=ns.tolerance)
                ns.correction(-tau)
            if st["orig"]:
                at = _force(tp, _combine(st["orig"], tp), ns.alpha, tp.f.interior)
            else:
                at = [xp.zeros_like(ns.alpha[ax]) for ax in range(2)]
            ns.u.fill_ghosts()
            uf = FaceField(grid, [ns.ops.interp_f(ns.u[ax], ax) + tau * at[ax] for ax in range(2)], "uf_half")
            ns._apply_uf_bc(uf)
            project(uf, ptil, ns.alpha, tau, ops=ns.ops, nrelax=4, tolerance=ns.tolerance, basilisk_tolerance=True)
            ns._apply_uf_bc(uf)
            gt = _cell_accel(ns, at, ptil)
        finally:
            ns.clock.dt, tp.conserving_source = dt0, src0
            tp.f.interior = f0
            tp.f.fill_ghosts()
            for c, v in zip(ns.u.components, u0):
                c.interior = v
            ns.u.fill_ghosts()
            for ax in range(2):
                ns.alpha[ax] = al0[ax]
                if mu0 is not None:
                    ns.mu[ax] = mu0[ax]
            ns.rho = rho0
        return uf, gt

    orig_stability = ns._stability

    def stability():
        capture()
        prev = ns.clock.previous
        dtmax = ns.dtmax
        redo = 0
        while True:
            orig_stability()
            dt = ns.clock.dt
            uf, g = {"d1": predict_d1, "d1-nosrc": predict_d1, "b2": predict_b2, "d0": predict_d0,
                     "v2i": predict_v2i}[name](dt)
            cfl = max(float(xp.abs(uf[ax]).max()) for ax in range(2)) * dt / h
            record["cfl_max"] = max(record.get("cfl_max", 0.0), cfl)
            if name == "d0" or cfl <= ns.cfl * (1 + 1e-12) or redo >= CFL_REDO:
                break
            redo += 1
            record["redo"] = record.get("redo", 0) + 1
            ns.dtmax = min(dtmax, 0.9 * ns.cfl / cfl * dt)
            ns.clock.previous = prev
        if cfl > ns.cfl * (1 + 1e-12) and name != "d0":
            record["cfl_over"] = record.get("cfl_over", 0) + 1
        st["uf_half"], st["g"] = uf, g

    ns._stability = stability

    def before(solver):                                           # "vof", before TwoPhase's transport
        solver.uf = st["uf_half"]
        if name == "d0":
            return
        if name == "d1-nosrc":                                   # #179 (B): no face-value source anywhere
            tp.conserving_source = False
            return
        tp.conserving_source = True
        w = _band_mask(tp)
        extra = st["aV"] if name == "v2i" else [0.0, 0.0]          # V2-I: the face value's source g_P + a_V
        for c, g, e in zip(solver.g.components, st["g"], extra):
            c.interior = (g + e) * w
        solver.g.fill_ghosts()

    def after(solver):                                            # "viscous_term" (last): V-BE's dt g is g_P (g~)
        if name == "d0":
            return
        for c, g in zip(solver.g.components, st["g"]):
            c.interior = g
        solver.g.fill_ghosts()

    def end(solver):
        if st["orig"] and name != "d0":
            st["phi_n"] = st["phi_next"]

    ns.on("vof", before)
    ns.on("viscous_term", after, after=True)
    ns.on("end_timestep", end, after=True)


@contextlib.contextmanager
def scheme(name, record=None, external=None, f_init=None, gradient=None):
    from basilisk_cupy.interface import two_phase

    if name not in SCHEMES:
        raise ValueError(name)
    zero_p = name.endswith("-p0")                                   # design/179 15.1 K3: no pressure carried over
    name = name[:-3] if zero_p else name
    rec = {} if record is None else record
    init = two_phase.TwoPhase.__init__

    def patched(self, ns, f, **k):
        k.pop("conserving_stale_ghosts", None)                     # the library's ghosts (#154), always
        if gradient is not None:                                   # #215: the face value's gradient
            k["conserving_gradient"] = gradient
        if f_init is not None:                                     # T5: a passive interface in a single-phase run
            f.interior = f.grid.xp.asarray(f_init(f.grid))
        if k.get("conserving") and name != "c-lib":
            k.update(conserving_consistent=True, conserving_slope_limit=3.0)
            if name == "d0-lib":
                k["conserving_predict"] = True
        init(self, ns, f, **k)
        rec["_tp"] = self
        if zero_p:
            def zero(sv):
                sv.p.interior = 0.0 * sv.p.interior
                sv.pf.interior = 0.0 * sv.pf.interior
                sv.p.fill_ghosts()
                sv.pf.fill_ghosts()

            ns.on("set_dtmax", zero)

        def count(sv):                                             # the solvers' iterations per step (cost record)
            it = rec.setdefault("iters", {"steps": 0, "mgp": 0, "mgpf": 0, "mgu": 0})
            it["steps"] += 1
            it["mgp"] += int(getattr(sv.mgp, "i", 0) or 0)
            it["mgpf"] += int(getattr(sv.mgpf, "i", 0) or 0)
            it["mgu"] += int(getattr(sv.mgu, "i", 0) or 0)

        ns.on("end_timestep", count, after=True)
        if k.get("conserving") and name != "c-lib":
            ns.project_start = True
            if name in ("d0", "d1", "b2", "d1-nosrc", "v2i"):
                _setup(ns, self, name, rec, external)

    two_phase.TwoPhase.__init__ = patched
    try:
        yield rec
    finally:
        two_phase.TwoPhase.__init__ = init


# --- G: the gain of the face -> cell -> face average of the net face acceleration (T1's record) ------------------------
def _gain(ns, tp, acc):
    """<I_f C G_f, G_f> / <G_f, G_f> per component on the faces within 2 cells of the interface,
    G_f = a - alpha grad p of the last projection (ns.g = C(G_f))."""
    from cases.r0_combined import _band_cells

    xp = ns.grid.xp
    cells = _band_cells(tp.f.interior, tp, 2)
    per = tp.f.bc.periodic_axes(2)
    ns.p.fill_ghosts()
    for ax in range(2):
        gf = ns.a[ax] - ns.alpha[ax] * ns.ops.grad_f(ns.p, ax)
        igf = ns.ops.interp_f(ns.g[ax], ax)
        pad = [(0, 0), (0, 0)]
        pad[ax] = (1, 1)
        cp = xp.pad(cells, pad, mode="wrap" if per[ax] else "edge")
        lo, hi = [slice(None)] * 2, [slice(None)] * 2
        lo[ax], hi[ax] = slice(0, -1), slice(1, None)
        m = xp.maximum(cp[tuple(lo)], cp[tuple(hi)])
        if not per[ax]:                                           # leave out the wall faces (zero by the wall rule)
            m = m.copy()
            idx = [slice(None)] * 2
            idx[ax] = 0
            m[tuple(idx)] = 0.0
            idx[ax] = -1
            m[tuple(idx)] = 0.0
        acc[ax][0] += float((m * igf * gf).sum())
        acc[ax][1] += float((m * gf * gf).sum())


# --- T1 / T2: the capillary wave ---------------------------------------------------------------------------------------
def capillary_wave(name, n=32, t_end=1.2, a0=0.01, dx=0.0, dy=0.0, tolerance=1e-10, mu_scale=1.0, steps=None,
                   gain_until=EXACT_PERIOD):
    """y = dy h + a0 cos 2 pi (x - dx h) between slip walls at y = +-0.5 (periodic in x), heavy below, sigma = 1,
    rho 1 / 1e-3, mu (1e-2, 1e-2 / 55) x mu_scale. The amplitude: the first Fourier mode of the column heights
    (Basilisk's heights) along cos 2 pi (x - dx h); and (dx = dy = 0) the column x = h/2 as note 122.
    ``steps``: run that many steps instead (T2: max |u| of every step)."""
    import warnings

    warnings.filterwarnings("ignore")
    from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
    from basilisk_cupy.backend import to_numpy
    from basilisk_cupy.boundary import Neumann, Periodic
    from basilisk_cupy.interface.fractions import fraction
    from basilisk_cupy.interface.heights import NODATA, position
    from basilisk_cupy.interface.two_phase import TwoPhase
    from basilisk_cupy.time.basilisk_centered import CenteredNS

    h = 1.0 / n
    x0, y0 = dx * h, dy * h
    rec = {}
    t0 = time.time()
    with scheme(name, rec):
        grid = CartesianGrid((n, n), origin=(0.0, -0.5))
        ns = CenteredNS(grid, periodic=(0,), tolerance=tolerance, mu=MU[0] * mu_scale)
        bc = BoundaryConditions()
        for side in (0, 1):
            bc.set((0, side), Periodic())
            bc.set((1, side), Neumann(0.0))
        f0 = to_numpy(fraction(grid, lambda x, y: y0 + a0 * np.cos(2 * math.pi * (x - x0)) - y, refine=8))
        tp = TwoPhase(ns, CellField.from_interior(grid, f0, bc), rho1=RHO[0], rho2=RHO[1], mu1=MU[0] * mu_scale,
                      mu2=MU[1] * mu_scale, conserving=True)
        tp.add_surface_tension(1.0)
        xc = (np.arange(n) + 0.5) * h
        mode = np.cos(2 * math.pi * (xc - x0))

        def amplitude():
            p = to_numpy(position(tp.f.interior, tp.f.bc, grid, (0.0, 1.0), (0.0, 0.0)))
            ok = p < NODATA / 2
            col = np.array([p[i, ok[i]].mean() if ok[i].any() else np.nan for i in range(n)])
            return float(2.0 / n * np.sum((col - y0) * mode)), float(col[0] - y0)

        gacc = [[0.0, 0.0], [0.0, 0.0]]
        amp, umax, failed = [], [], None
        if steps is None:
            samples = list(np.arange(1, int(round(t_end / 0.004)) + 1) * 0.004)
            ns.start(events=samples)
        else:
            samples = None
            ns.start()
        try:
            if samples is not None:
                for te in samples:
                    while ns.clock.t < te - 1e-12:
                        ns.step()
                        if ns.clock.t <= gain_until + 1e-12:
                            _gain(ns, tp, gacc)
                    a_f, a_c = amplitude()
                    amp.append((te, a_f, a_c))
                    if not (math.isfinite(a_f) and abs(a_f) < 0.5):
                        failed = "lost at t = %.3f" % te
                        break
            else:
                for _ in range(steps):
                    ns.step()
                    u = float(max(np.abs(to_numpy(c.interior)).max() for c in ns.u.components))
                    umax.append(u)
                    if not math.isfinite(u) or u > 1e2:
                        failed = "blow-up at step %d" % ns.clock.i
                        break
        except Exception as exc:  # noqa: BLE001
            failed = repr(exc)[:200]
    out = {"case": "capillary_wave", "scheme": name, "n": n, "dx": dx, "dy": dy, "tolerance": tolerance,
           "mu_scale": mu_scale, "failed": failed, "steps": ns.clock.i, "t": float(ns.clock.t),
           "seconds": time.time() - t0, "record": rec, "rho_floor_hits": tp.rho_floor_hits}
    if samples is not None:
        out["gain"] = [gacc[ax][0] / gacc[ax][1] if gacc[ax][1] else None for ax in range(2)]
        for key, k in (("", 1), ("_column", 2)):
            if key and (dx or dy):
                continue
            t = np.array([a[0] for a in amp])
            a = np.array([a[k] for a in amp])
            if len(a) > 20 and failed is None:
                zc = [t[j] - a[j] * (t[j + 1] - t[j]) / (a[j + 1] - a[j]) for j in range(len(a) - 1)
                      if a[j] * a[j + 1] < 0]
                out["period" + key] = float(2 * np.mean(np.diff(zc))) if len(zc) > 2 else None
                ext = [j for j in range(1, len(a) - 1) if abs(a[j]) >= abs(a[j - 1]) and abs(a[j]) >= abs(a[j + 1])]
                if len(ext) > 2:
                    out["damping" + key] = float(-np.polyfit(t[ext], np.log(np.abs(a[ext])), 1)[0])
        out["amplitude"] = amp
    else:
        out.update(_growth(umax))
    return out


def _growth(umax):
    """T2's reading (B, #179): the largest max|u| of the last 1000 steps over that of the first 1000."""
    u = np.array(umax)
    if len(u) < 2000:
        return {"umax_first": float(u.max()) if len(u) else None, "umax_last": None, "growth": None,
                "umax_trace": u[:: 20].tolist()}
    first, last = float(u[:1000].max()), float(u[-1000:].max())
    return {"umax_first": first, "umax_last": last, "growth": last / first, "umax_trace": u[:: 20].tolist()}


def static_drop(name, n=32, steps=2000, mu_scale=0.01, R=0.2, tolerance=1e-10, dt_factor=1.0):
    """T2: R = 0.2 at the centre of the periodic unit square, numerical curvature, the capillary wave's properties
    with mu x mu_scale; max |u| of every step."""
    import warnings

    warnings.filterwarnings("ignore")
    from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
    from basilisk_cupy.backend import to_numpy
    from basilisk_cupy.interface.fractions import fraction
    from basilisk_cupy.interface.two_phase import TwoPhase
    from basilisk_cupy.time.basilisk_centered import CenteredNS

    rec = {}
    t0 = time.time()
    umax, failed = [], None
    with scheme(name, rec):
        grid = CartesianGrid((n, n))
        ns = CenteredNS(grid, periodic=(0, 1), tolerance=tolerance, mu=MU[0] * mu_scale)
        f0 = to_numpy(fraction(grid, lambda x, y: R * R - (x - 0.5) ** 2 - (y - 0.5) ** 2, refine=8))
        tp = TwoPhase(ns, CellField.from_interior(grid, f0, BoundaryConditions.periodic(2)), rho1=RHO[0], rho2=RHO[1],
                      mu1=MU[0] * mu_scale, mu2=MU[1] * mu_scale, conserving=True)
        tp.add_surface_tension(1.0)
        tp._curvature_dt_factor = dt_factor                       # the capillary step x dt_factor (a check)
        ns.start()
        try:
            for _ in range(steps):
                ns.step()
                u = float(max(np.abs(to_numpy(c.interior)).max() for c in ns.u.components))
                umax.append(u)
                if not math.isfinite(u) or u > 1e2:
                    failed = "blow-up at step %d" % ns.clock.i
                    break
        except Exception as exc:  # noqa: BLE001
            failed = repr(exc)[:200]
    out = {"case": "static_drop", "scheme": name, "n": n, "mu_scale": mu_scale, "dt_factor": dt_factor, "failed": failed, "steps": ns.clock.i,
           "t": float(ns.clock.t), "seconds": time.time() - t0, "record": rec}
    out.update(_growth(umax))
    return out


# --- drivers ------------------------------------------------------------------------------------------------------------
def _job(a):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    kind, kw = a
    return {"capillary_wave": capillary_wave, "static_drop": static_drop}[kind](**kw)


def t1_jobs(schemes=("c", "d0", "d1", "b2", "c-lib")):
    J = []
    for n in (64, 32):
        for name in schemes:
            for dx, dy in OFFSETS:
                J.append(("capillary_wave", dict(name=name, n=n, dx=dx, dy=dy)))
            if name in ("c", "d1", "b2"):
                for s in SPREAD:
                    J.append(("capillary_wave", dict(name=name, n=n, **s)))
        J.append(("capillary_wave", dict(name="d0-lib", n=n)))
    return J


def t2_jobs(schemes=("c", "d1", "b2")):
    J = []
    for name in schemes:
        for n in (64, 32):
            J.append(("capillary_wave", dict(name=name, n=n, mu_scale=0.01, steps=2000)))
        J.append(("static_drop", dict(name=name, n=32)))
    return J


def run(J, path):
    import multiprocessing as mp

    with mp.get_context("spawn").Pool(int(os.environ.get("NP", "26"))) as pool:
        res = []
        for r in pool.imap_unordered(_job, J):
            res.append(r)
            print({k: v for k, v in r.items() if k not in ("amplitude", "umax_trace")}, flush=True)
            with open(path, "w") as fh:
                json.dump(res, fh, indent=1, default=float)
    return res


def main() -> None:
    which = sys.argv[1] if len(sys.argv) > 1 else "t1"
    if which == "t1":
        run(t1_jobs(), os.path.join("docs", "figures", "r0_time179_t1.json"))
    elif which == "t2":
        run(t2_jobs(), os.path.join("docs", "figures", "r0_time179_t2.json"))
    elif which == "t3":
        t3_main()
    elif which == "t5":
        t5_main()
    elif which == "t5-nosrc":
        t5_main(nosrc=True)
    elif which == "g215":
        g215_main()
    elif which == "cost":
        cost_main()
    elif which == "w215":
        w215_main()
    elif which == "w215-3":
        w215_main(stage=3)
    elif which == "E-6":
        e6_main()
    elif which == "E-3":
        e3_main()
    elif which in ("E-1", "E-2"):
        e214_main(which)
    elif which == "t4":
        t4_main(tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 else
                ("free", "budget", "events", "kappa", "gravity", "bubble"))
    elif which == "checks":                                       # after the results: note 125's checks
        J = [("static_drop", dict(name=nm, n=32, steps=4000, dt_factor=0.5)) for nm in ("c", "d1")]
        J += [("static_drop", dict(name="c", n=32, steps=2000, mu_scale=1.0))]
        J += [("capillary_wave", dict(name="d0", n=64, dx=0.5, dy=0.0)), ("capillary_wave", dict(name="d0", n=64)),
              ("capillary_wave", dict(name="d0-lib", n=32))]
        run(J, os.path.join("docs", "figures", "r0_time179_checks_rerun.json"))
    else:
        raise SystemExit("t1 | t2 | checks")



# --- reading (fixed before the results: design/179 section 6 and B's reading beta) ------------------------------------
D0_PRED = {32: 0.875, 64: 0.777}                     # design/179 T1: d0's damping, +- 0.02
D_PRED = {32: 0.005, 64: 0.001}                      # design/179 T1: |d1 - c|, |b2 - c| at most this


def summary_t1(path=os.path.join("docs", "figures", "r0_time179_t1.json")):
    res = json.load(open(path))
    base = {(r["scheme"], r["n"], r["dx"], r["dy"]): r for r in res
            if r["tolerance"] == 1e-10 and (r["dx"], r["dy"]) in [tuple(o) for o in OFFSETS]}
    out = {}
    for n in (32, 64):
        for name in ("c", "c-lib", "d0", "d1", "b2"):
            rows = [base.get((name, n) + tuple(o)) for o in OFFSETS]
            if any(r is None or r.get("damping") is None for r in rows):
                out[(name, n)] = None
                continue
            dmp = [r["damping"] for r in rows]
            per = [r["period"] for r in rows]
            out[(name, n)] = {
                "damping": dmp, "period": per,
                "worst_damping_error": max(abs(d - EXACT_DAMPING) / EXACT_DAMPING for d in dmp),
                "worst_period_error": max(abs(p - EXACT_PERIOD) / EXACT_PERIOD for p in per),
                "gain": [r["gain"] for r in rows], "record": [r["record"] for r in rows],
                "seconds": [r["seconds"] for r in rows], "steps": [r["steps"] for r in rows]}
        # the spread of c, d1, b2 at the base position (tolerance 1e-9 / 1e-11, phase +-1e-3 cell)
        for name in ("c", "d1", "b2"):
            b = base.get((name, n, 0.0, 0.0))
            sp = [r for r in res if r["scheme"] == name and r["n"] == n and r not in base.values()]
            if b and b.get("damping") and sp and all(r.get("damping") for r in sp):
                out[(name, n, "spread")] = {
                    "damping": max(abs(r["damping"] - b["damping"]) for r in sp),
                    "period": max(abs(r["period"] - b["period"]) for r in sp)}
    return out


def summary_t2(path=os.path.join("docs", "figures", "r0_time179_t2.json")):
    res = json.load(open(path))
    return [{k: r[k] for k in ("case", "scheme", "n", "failed", "steps", "t", "umax_first", "umax_last", "growth",
                               "record", "seconds")} for r in res]


# --- T3: single-phase time accuracy, d1 with backward Euler (V-BE) against c ------------------------------------------
def _mix_external(n, nu):
    """The mix flow's body force on the faces at time t (cases.r0p1_unsteady_viscous.mix, as its own hook)."""
    from cases.r0p1_unsteady_viscous import BOOST, mix

    _, _, _, fax, fay = mix(nu, BOOST)
    hh = 1.0 / n
    Xx, Yx = np.meshgrid(np.arange(n + 1) * hh, (np.arange(n) + 0.5) * hh, indexing="ij")
    Xy, Yy = np.meshgrid((np.arange(n) + 0.5) * hh, np.arange(n + 1) * hh, indexing="ij")
    return lambda ns, t: [ns.grid.xp.asarray(fax(Xx, Yx, t)), ns.grid.xp.asarray(fay(Xy, Yy, t))]


def t3_run(name, n, cfl, flow, nu, save=None):
    """design/179 T3 with V-BE (the V-CN part is on hold, #179): cases.r0p1_unsteady_viscous.run's conserving
    variant (the library's transport, no source, backward Euler) inside ``scheme(name)``."""
    import warnings

    warnings.filterwarnings("ignore")
    from cases.r0p1_unsteady_viscous import run

    rec = {}
    t0 = time.time()
    ext = _mix_external(n, nu) if (flow == "mix" and name in ("d1", "d1-nosrc", "v2i")) else None
    with scheme(name, rec, external=ext):
        out = run(n, cfl, flow=flow, nu=nu, boost=True, variant="conserving", level="n", source="none", visc="be",
                  ghost_fix=False, save=save)
    rec.pop("_tp", None)
    out.update({"scheme": name, "record": rec, "seconds": time.time() - t0})
    return out


T3_FLOWS = (("tg", 0.0), ("asym", 0.0), ("mix", 0.0), ("tg", 0.01), ("asym", 0.01), ("mix", 0.01), ("tg", 0.05),
            ("asym", 0.05), ("mix", 0.05))
T3_DIR = os.path.join("docs", "figures", "r0_time179_t3_fields")


def _t3_job(a):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    name, n, cfl, flow, nu = a
    save = os.path.join(T3_DIR, "%s_%s_%g_%d_%g.npy" % (name, flow, nu, n, cfl)) if flow == "mix" else None
    out = t3_run(name, n, cfl, flow, nu, save=save)
    out["args"] = list(a)
    return out


def t3_jobs():
    J = [(nm, n, 0.5, f, nu) for nm in ("c", "d1") for f, nu in T3_FLOWS for n in (64, 128, 256)]
    J += [(nm, n, cfl, "mix", nu) for nm in ("c", "d1") for nu in (0.0, 0.01, 0.05) for n in (64, 128, 256)
          for cfl in (0.25, 0.125)]
    return sorted(J, key=lambda a: -a[1] ** 3 / a[2])


def t3_main(path=os.path.join("docs", "figures", "r0_time179_t3.json")):
    import multiprocessing as mp

    os.makedirs(T3_DIR, exist_ok=True)
    res = []
    with mp.get_context("spawn").Pool(int(os.environ.get("NP", "10"))) as pool:
        for r in pool.imap_unordered(_t3_job, t3_jobs()):
            res.append(r)
            print(r["args"], r.get("failed"), ["%.3e" % e["max"] for e in r["errors"]], flush=True)
            with open(path, "w") as fh:
                json.dump(res, fh, indent=1, default=float)


def summary_t3(path=os.path.join("docs", "figures", "r0_time179_t3.json")):
    """(a) the max / RMS errors and the 128 -> 256 ratios at CFL 0.5; (b) a1 = max |u(dt) - u(dt/2)| / (dt / 2)
    (note 113's time_coefficient) for the pairs (0.5, 0.25) and (0.25, 0.125), N = 64, 128, 256."""
    res = json.load(open(path))
    by = {tuple(r["args"]): r for r in res}
    out = {"a": {}, "b": {}}
    for nm in ("c", "d1"):
        for f, nu in T3_FLOWS:
            rows = [by.get((nm, n, 0.5, f, nu)) for n in (64, 128, 256)]
            if all(r and not r.get("failed") for r in rows):
                out["a"][(nm, f, nu)] = {
                    "max": [[e["max"] for e in r["errors"]] for r in rows],
                    "ratio_128_256_max": [a["max"] / b["max"] for a, b in zip(rows[1]["errors"], rows[2]["errors"])],
                    "ratio_128_256_rms": [a["rms"] / b["rms"] for a, b in zip(rows[1]["errors"], rows[2]["errors"])]}
        for nu in (0.0, 0.01, 0.05):
            co = {}
            for n in (64, 128, 256):
                f = [os.path.join(T3_DIR, "%s_mix_%g_%d_%g.npy" % (nm, nu, n, c)) for c in (0.5, 0.25, 0.125)]
                r = [by.get((nm, n, c, "mix", nu)) for c in (0.5, 0.25, 0.125)]
                if all(os.path.exists(x) for x in f) and all(r):
                    u = [np.load(x) for x in f]
                    dt = [0.5 / x["errors"][-1]["steps"] for x in r]
                    d = [np.hypot(*(u[k] - u[k + 1])) for k in range(2)]
                    co[n] = {"max": [float(d[k].max() / (dt[k] - dt[k + 1])) for k in range(2)],
                             "rms": [float(np.sqrt((d[k] ** 2).mean()) / (dt[k] - dt[k + 1])) for k in range(2)]}
            out["b"][(nm, nu)] = co
    return out


# --- T5: a passive interface (rho and mu ratios 1, no tension) in the manufactured flows -------------------------------
def t5_run(name, n, flow, nu, R=0.2, cfl=0.5):
    """design/179 T5: the single-phase manufactured flow (exact solution unchanged) with a passive circle (R = 0.2 at
    the centre) in f. The velocity error at t = 0.5, split into the band (cells within 2.5 h of an interfacial cell of
    the final f) and the interior: L2 and max; the L1 of the whole field."""
    import warnings

    warnings.filterwarnings("ignore")
    from basilisk_cupy.backend import to_numpy
    from basilisk_cupy.interface.fractions import fraction
    from cases.r0_combined import _band_cells
    from cases.r0p1_unsteady_viscous import BOOST, exact_cells, run

    rec = {}
    t0 = time.time()
    ext = _mix_external(n, nu) if (flow == "mix" and name in ("d1", "d1-nosrc", "v2i")) else None
    circle = lambda grid: to_numpy(fraction(grid, lambda x, y: R * R - (x - 0.5) ** 2 - (y - 0.5) ** 2, refine=8))  # noqa: E731
    path = "/tmp/t5_%s_%s_%g_%d.npy" % (name, flow, nu, n)
    with scheme(name, rec, external=ext, f_init=circle):
        out = run(n, cfl, flow=flow, nu=nu, boost=True, variant="conserving", level="n", source="none", visc="be",
                  ghost_fix=False, save=path, t_ends=(0.5,))
    tp = rec.pop("_tp")
    band = np.asarray(to_numpy(_band_cells(tp.f.interior, tp, 3))) > 0           # 2.5 h: the cells within 3 of one
    u = np.load(path)
    ue, ve = exact_cells(flow, n, 0.5, nu, BOOST)
    e = np.hypot(u[0] - ue, u[1] - ve)
    res = {}
    for key, sel in (("band", band), ("interior", ~band)):
        x = e[sel]
        res[key] = {"L2": float(np.sqrt((x * x).mean())), "max": float(x.max()), "cells": int(x.size)}
    res["L1"] = float(e.mean())
    os.remove(path)
    return {"scheme": name, "n": n, "flow": flow, "nu": nu, "failed": out.get("failed"), "errors": res,
            "record": rec, "seconds": time.time() - t0}


def _t5_job(a):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    out = t5_run(*a)
    out["args"] = list(a)
    return out


def t5_main(path=os.path.join("docs", "figures", "r0_time179_t5.json"), nosrc=False):
    import multiprocessing as mp

    J = sorted([(nm, n, f, nu) for nm in ("c", "d1") for f, nu in (("tg", 0.0), ("mix", 0.0), ("tg", 0.01),
                                                                      ("mix", 0.05)) for n in (64, 128, 256)],
               key=lambda a: -a[1])
    if nosrc:                                                    # #179 (B, 2026-11-28): the 6 runs without source
        J = [("d1-nosrc", n, f, 0.0) for f in ("tg", "mix") for n in (256, 128, 64)]
        J += [("d1-nosrc", n, "tg", 0.01) for n in (256, 128, 64)]      # #179 (audit): one viscous set
        path = os.path.join("docs", "figures", "r0_time179_t5_nosrc.json")
    res = []
    with mp.get_context("spawn").Pool(int(os.environ.get("NP", "10"))) as pool:
        for r in pool.imap_unordered(_t5_job, J):
            res.append(r)
            print(r["args"], r["failed"], {k: v for k, v in r["errors"].items()}, flush=True)
            with open(path, "w") as fh:
                json.dump(res, fh, indent=1, default=float)



# --- #215: the face value's gradient (None / "ccd" / "ccd2") with d1, single phase (a preliminary diagnosis) ----------
def g215_run(name, n, cfl, gradient):
    import warnings

    warnings.filterwarnings("ignore")
    from cases.r0p1_unsteady_viscous import BOOST, exact_cells, run

    rec = {}
    t0 = time.time()
    path = "/tmp/g215_%s_%d_%g_%s.npy" % (name, n, cfl, gradient)
    with scheme(name, rec, gradient=None if gradient == "centred" else gradient):
        out = run(n, cfl, flow="asym", nu=0.0, boost=True, variant="conserving", level="n", source="none",
                  visc="be", ghost_fix=False, save=path, t_ends=(0.5,))
    rec.pop("_tp", None)
    res = {"scheme": name, "n": n, "cfl": cfl, "gradient": gradient, "failed": out.get("failed"), "record": rec,
           "seconds": time.time() - t0, "steps": out["errors"][-1]["steps"] if out.get("errors") else None}
    if not out.get("failed"):
        u = np.load(path)
        ue, ve = exact_cells("asym", n, 0.5, 0.0, BOOST)
        e = np.hypot(u[0] - ue, u[1] - ve)
        res.update({"L1": float(e.mean()), "L2": float(np.sqrt((e * e).mean())), "max": float(e.max())})
        os.remove(path)
    return res


def _g215_job(a):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    return g215_run(*a)


def g215_main(path=os.path.join("docs", "figures", "r0_time179_g215.json")):
    import multiprocessing as mp

    G = ("centred", "ccd", "ccd2")
    J = [("d1", n, c, g) for n in (128, 64) for c in (0.5, 0.25) for g in G] + [("c", 64, 0.5, g) for g in G]
    with mp.get_context("spawn").Pool(int(os.environ.get("NP", "5"))) as pool:
        res = pool.map(_g215_job, J)
    with open(path, "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    for r in res:
        print(r["scheme"], r["n"], r["cfl"], r["gradient"], r["failed"], *("%.3e" % r.get(k, float("nan")) for k in ("L1", "L2", "max")), round(r["seconds"]))


# --- T4: two-phase robustness of d1 (+ the band-cut source + backward Euler), row by row --------------------------------
def _t4_one(a):
    """One run of a T4 row inside ``scheme(name)`` (the library's options of c plus d1's hooks)."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import warnings

    warnings.filterwarnings("ignore")
    row, name, kw = a
    rec = {}
    t0 = time.time()
    try:
        with scheme(name, rec):
            if row == "free":
                from cases.r0_aligned_free_stream import free_stream

                out = free_stream.__wrapped__(sch="base", **kw)
            elif row == "budget":
                from cases.r0_d2_forms import vortex_budget

                out = vortex_budget.__wrapped__("base", **kw)
            elif row == "events":
                from cases.r0_trials import events

                out = events("base-lib", **kw)
            elif row == "kappa":
                from cases.r0_trials import kappa_drop

                out = kappa_drop("base-lib", **kw)
            elif row == "gravity":
                from cases.r0_trials import gravity_wave

                out = gravity_wave("base-lib", **kw)
            elif row == "bubble":
                from cases.r0_parts import bubble

                out = bubble(conf={"tolerance": 1e-6}, **kw)
                out.pop("history", None)
            else:
                raise ValueError(row)
    except Exception as exc:  # noqa: BLE001
        out = {"failed": repr(exc)[:300]}
    rec.pop("_tp", None)
    out = {k: v for k, v in out.items() if k != "record"}
    out.update({"row": row, "scheme": name, "args": kw, "t4_record": rec, "seconds": time.time() - t0})
    return out


T4_SHAPES = ("column", "column+0.3", "square", "band2", "drop")


def t4_jobs(row, quick=False):
    J = []
    if row == "free":                       # notes 117 / 118 shapes, ratio 1e3, CFL bound, inviscid and viscous
        for nm in ("c", "d1"):
            for shp in T4_SHAPES:
                for U in ((1.0, 0.0), (0.0, 1.0), (1.0, 0.37)):
                    for mu in ((0.0, 0.0), (1e-2, 1e-2 / 55.0)):
                        J.append((row, nm, dict(name=shp, ratio=1e3, U=U, n=32, cfl=0.5, steps=600, mu=mu)))
    elif row == "budget":                   # the drop in a vortex, ratio 1000 (note 114): momentum, mass, bounds
        J = [(row, nm, dict(n=n, t_end=0.5)) for nm in ("c", "d1") for n in (32, 64)]
    elif row == "events":                   # nearly coincident events (audit C-5)
        J = [(row, nm, dict(case=c, gap=g, n=64)) for nm in ("c", "d1") for c in ("tg", "drop") for g in (None, 1e-7)]
    elif row == "kappa":                    # the light phase's viscous stiffness
        J = [(row, nm, dict(kappa=k)) for nm in ("c", "d1") for k in (0.3, 1, 3, 10, 20)]
    elif row == "gravity":
        J = [(row, nm, dict(n=32)) for nm in ("c", "d1")]
    elif row == "bubble":                   # Hysing's case 2; gravity switched on at t = 0 (the start)
        J = [(row, nm, dict(case=2, n=32)) for nm in ("c", "d1")]
    return J


def t4_main(rows=("free", "budget", "events", "kappa", "gravity", "bubble"),
            path=os.path.join("docs", "figures", "r0_time179_t4.json")):
    import multiprocessing as mp

    res = json.load(open(path)) if os.path.exists(path) else []
    done = {r["row"] for r in res}
    with mp.get_context("spawn").Pool(int(os.environ.get("NP", "12"))) as pool:
        for row in rows:
            if row in done:
                continue
            out = pool.map(_t4_one, t4_jobs(row))
            res += out
            with open(path, "w") as fh:
                json.dump(res, fh, indent=1, default=float)
            print(row, "done", flush=True)



# --- #214 (design/214 section 4): V2-I -------------------------------------------------------------------------------
E2_NU = (0.0176, 0.047, 1.0, 1.97, 3.97)     # kappa = nu dt / h^2 ~ 0.6, 1.6, 34, 67, 135 at N = 128, CFL 0.5 (audit's map)


def _e_job(a):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    tag, name, n, cfl, flow, nu = a
    save = os.path.join(T3_DIR, "e214_%s_%s_%g_%d_%g.npy" % (name, flow, nu, n, cfl)) if tag == "E-1" else None
    out = t3_run(name, n, cfl, flow, nu, save=save)
    out["args"] = list(a)
    if out.get("errors"):
        dt = 0.5 / out["errors"][-1]["steps"]
        out["kappa"] = nu * dt * n * n
    return out


def e214_main(stage, path=None):
    import multiprocessing as mp

    os.makedirs(T3_DIR, exist_ok=True)
    path = path or os.path.join("docs", "figures", "r0_v2i_%s.json" % stage.lower().replace("-", ""))
    if stage == "E-2":
        J = [("E-2", nm, 128, 0.5, "mix", nu) for nm in ("d1", "v2i") for nu in E2_NU]
    elif stage == "E-1":
        J = [("E-1", "v2i", n, c, f, nu) for f, nu in (("mix", 0.01), ("mix", 0.05), ("tg", 0.01))
             for n in (64, 128, 256) for c in (0.5, 0.25, 0.125)]
        J.sort(key=lambda a: -a[2] ** 3 / a[3])
    else:
        raise ValueError(stage)
    with mp.get_context("spawn").Pool(int(os.environ.get("NP", "10"))) as pool:
        res = pool.map(_e_job, J)
    with open(path, "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    for r in res:
        print(r["args"], r.get("failed"), "kappa %.2f" % r.get("kappa", -1),
              ["%.3e" % e["max"] for e in r.get("errors", [])], r["record"].get("visc_iters"), round(r["seconds"]))


def events_viscous(name, nu, gap=None, n=64):
    """design/214 E-3: audit C-5's single-phase Taylor-Green + (1, 0.37) with viscosity nu (the exact solution decays
    as exp(-8 pi^2 nu t)), events at 0.1, 0.1 + gap, 0.25; the largest error over the run."""
    import warnings

    warnings.filterwarnings("ignore")
    from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
    from basilisk_cupy.backend import to_numpy
    from basilisk_cupy.interface.two_phase import TwoPhase
    from basilisk_cupy.time.basilisk_centered import CenteredNS

    rec = {}
    U = (1.0, 0.37)
    t0 = time.time()
    with scheme(name, rec):
        grid = CartesianGrid((n, n))
        ns = CenteredNS(grid, periodic=(0, 1), tolerance=1e-10, mu=nu)
        x = (np.arange(n) + 0.5) / n
        X, Y = np.meshgrid(x, x, indexing="ij")
        TwoPhase(ns, CellField.from_interior(grid, np.zeros((n, n)), BoundaryConditions.periodic(2)), rho1=1.0,
                 rho2=1.0, mu1=nu, mu2=nu, conserving=True)
        s2 = (math.sin(math.pi / n) / (math.pi / n)) ** 2

        def exact(t):
            d = math.exp(-8 * math.pi ** 2 * nu * t) * s2
            return (U[0] + d * np.sin(2 * np.pi * (X - U[0] * t)) * np.cos(2 * np.pi * (Y - U[1] * t)),
                    U[1] - d * np.cos(2 * np.pi * (X - U[0] * t)) * np.sin(2 * np.pi * (Y - U[1] * t)))

        ns.u[0].interior, ns.u[1].interior = exact(0.0)
        ns.start(events=[0.1, 0.25] if gap is None else [0.1, 0.1 + gap, 0.25])
        worst = 0.0
        while ns.clock.t < 0.25 - 1e-12:
            ns.step()
            ue, ve = exact(ns.clock.t)
            worst = max(worst, float(np.hypot(to_numpy(ns.u[0].interior) - ue, to_numpy(ns.u[1].interior) - ve).max()))
    rec.pop("_tp", None)
    return {"scheme": name, "nu": nu, "gap": gap, "n": n, "err_max": worst, "steps": ns.clock.i, "record": rec,
            "seconds": time.time() - t0}


def _e3_job(a):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    return events_viscous(*a)


def e3_main(path=os.path.join("docs", "figures", "r0_v2i_e3.json")):
    import multiprocessing as mp

    J = [(nm, nu, g) for nm in ("v2i", "d1", "c") for nu in (0.01, 0.05) for g in (None, 1e-7)]
    with mp.get_context("spawn").Pool(int(os.environ.get("NP", "6"))) as pool:
        res = pool.map(_e3_job, J)
    with open(path, "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    for r in res:
        print(r["scheme"], r["nu"], r["gap"], "%.4e" % r["err_max"], r["steps"], round(r["seconds"]))


def box_run(name, n, nu, kind="box", times=(0.5, 1.0), cfl=0.5):
    """design/214 E-6 (record): single phase with no-slip walls at a fixed CFL. "box": cases.r0_box_exact's
    manufactured flow (the force on the faces at t + dt/2, and at t^n in d1's / V2-I's prediction); "poiseuille":
    x periodic, walls at y = 0, 1, the acceleration (1, 0), from rest to t = 5 (steady: u = y (1 - y) / (2 nu)).
    The velocity error (cell averages) at ``times``: max and L2."""
    import warnings

    warnings.filterwarnings("ignore")
    from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
    from basilisk_cupy.backend import to_numpy
    from basilisk_cupy.boundary import Dirichlet, Neumann, Periodic
    from basilisk_cupy.interface.two_phase import TwoPhase
    from basilisk_cupy.time.basilisk_centered import CenteredNS
    from cases.r0_box_exact import cell_averages, force

    h = 1.0 / n
    xf = np.arange(n + 1) * h
    xc = (np.arange(n) + 0.5) * h
    Xx, Yx = np.meshgrid(xf, xc, indexing="ij")
    Xy, Yy = np.meshgrid(xc, xf, indexing="ij")
    if kind == "box":
        def ext(ns, t):
            fx, _ = force(Xx, Yx, t, nu)
            _, fy = force(Xy, Yy, t, nu)
            return [ns.grid.xp.asarray(fx), ns.grid.xp.asarray(fy)]
    else:
        def ext(ns, t):
            return [ns.grid.xp.ones(Xx.shape), ns.grid.xp.zeros(Xy.shape)]
    rec = {}
    t0 = time.time()
    with scheme(name, rec, external=ext if name in ("d1", "v2i") else None):
        grid = CartesianGrid((n, n))
        if kind == "box":
            walls = {w: 0.0 for w in ("left", "right", "bottom", "top")}
            tang = {w: Dirichlet(0.0) for w in ("left", "right", "bottom", "top")}
            ns = CenteredNS(grid, periodic=(), uf_normal=walls, tangential=tang, tolerance=1e-10, mu=nu)
            bc = BoundaryConditions()
            for ax in (0, 1):
                for side in (0, 1):
                    bc.set((ax, side), Neumann(0.0))
        else:
            ns = CenteredNS(grid, periodic=(0,), uf_normal={"bottom": 0.0, "top": 0.0},
                            tangential={"bottom": Dirichlet(0.0), "top": Dirichlet(0.0)}, tolerance=1e-10, mu=nu)
            bc = BoundaryConditions()
            for side in (0, 1):
                bc.set((0, side), Periodic())
                bc.set((1, side), Neumann(0.0))
        TwoPhase(ns, CellField.from_interior(grid, np.zeros((n, n)), bc), rho1=1.0, rho2=1.0, mu1=nu, mu2=nu,
                 conserving=True)
        ns.cfl = cfl
        ns.a_is_constant = False

        def accel(sv):
            f = ext(sv, sv.clock.t + 0.5 * sv.clock.dt)
            sv.a[0] = sv.a[0] + f[0]
            sv.a[1] = sv.a[1] + f[1]

        ns.on("acceleration", accel)
        if kind == "box":
            u0, v0 = cell_averages(n, 0.0)
            ns.u[0].interior, ns.u[1].interior = grid.xp.asarray(u0), grid.xp.asarray(v0)
            if name not in ("d1", "v2i"):
                ns.DT = 0.5 * h                    # c's first steps: the CFL needs a non-zero face velocity
        else:
            times = (5.0,)
            ns.DT = 0.5 * h                        # from rest: the speed grows to 1 / (8 nu)
        ns.start(events=list(times))
        rows = []
        for te in times:
            while ns.clock.t < te - 1e-12:
                ns.step()
            if kind == "box":
                ue, ve = cell_averages(n, te)
            else:
                g, w = np.polynomial.legendre.leggauss(4)
                ycell = np.array([sum(0.5 * wk * (lambda yy: yy * (1 - yy) / (2 * nu))(j * h + 0.5 * h * (gk + 1))
                                      for gk, wk in zip(g, w)) for j in range(n)])
                ue, ve = np.tile(ycell, (n, 1)), np.zeros((n, n))
            e = np.hypot(to_numpy(ns.u[0].interior) - ue, to_numpy(ns.u[1].interior) - ve)
            rows.append({"t": te, "max": float(e.max()), "L2": float(np.sqrt((e * e).mean())), "steps": ns.clock.i})
    rec.pop("_tp", None)
    return {"scheme": name, "n": n, "nu": nu, "kind": kind, "rows": rows, "record": rec, "seconds": time.time() - t0}


def _e6_job(a):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    out = box_run(*a)
    out["args"] = list(a)
    return out


def e6_main(path=os.path.join("docs", "figures", "r0_v2i_e6.json")):
    import multiprocessing as mp

    J = [(nm, n, nu, "box") for nm in ("d1", "v2i") for nu in (0.05, 0.18) for n in (256, 128, 64, 32)]
    J += [(nm, n, 0.18, "poiseuille") for nm in ("d1", "v2i") for n in (256, 128, 64, 32)]
    res = []
    with mp.get_context("spawn").Pool(int(os.environ.get("NP", "8"))) as pool:
        for r in pool.imap_unordered(_e6_job, J):
            res.append(r)
            print(r["args"], [("%.3e" % x["max"], "%.3e" % x["L2"]) for x in r["rows"]], round(r["seconds"]),
                  flush=True)
            with open(path, "w") as fh:
                json.dump(res, fh, indent=1, default=float)


# --- #215 stage 2: shear waves (exact inviscid solutions), single phase, d1, the face value's gradient ----------------
W215_U = (1.0, 0.37)


def shear_wave_velocity(kind, x, y, t, a=1.0):
    """(I) "axis": u = (U, V + a sin 2 pi (x - U t)); (II) "oblique": U0 + a t sin 2 pi (k . x - (k . U0) t) with
    k = (2, 1), t = (-1, 2) / sqrt 5 (divergence free, (u . grad) u = (U0 . grad) u: exact for the Euler equations)."""
    U, V = W215_U
    if kind == "axis":
        return U + 0.0 * x, V + a * np.sin(2 * np.pi * (x - U * t))
    tx, ty = -1.0 / math.sqrt(5.0), 2.0 / math.sqrt(5.0)
    ph = np.sin(2 * np.pi * (2 * x + y - (2 * U + V) * t))
    return U + a * tx * ph, V + a * ty * ph


def _wave_cells(kind, n, t, q=4):
    g, w = np.polynomial.legendre.leggauss(q)
    g, w = 0.5 * (g + 1), 0.5 * w
    h = 1.0 / n
    c = np.arange(n) * h
    U = np.zeros((n, n))
    V = np.zeros((n, n))
    for a_, wa in zip(g, w):
        for b_, wb in zip(g, w):
            X, Y = np.meshgrid(c + a_ * h, c + b_ * h, indexing="ij")
            u, v = shear_wave_velocity(kind, X, Y, t)
            U += wa * wb * u
            V += wa * wb * v
    return U, V


def _wave_faces(kind, n, t, q=4):
    """Exact face averages of the normal velocity (x faces: u averaged over the face's y extent, y faces: v)."""
    g, w = np.polynomial.legendre.leggauss(q)
    g, w = 0.5 * (g + 1), 0.5 * w
    h = 1.0 / n
    xf = np.arange(n + 1) * h
    xc = np.arange(n) * h
    fx = np.zeros((n + 1, n))
    fy = np.zeros((n, n + 1))
    for b_, wb in zip(g, w):
        X, Y = np.meshgrid(xf, xc + b_ * h, indexing="ij")
        fx += wb * shear_wave_velocity(kind, X, Y, t)[0]
        X, Y = np.meshgrid(xc + b_ * h, xf, indexing="ij")
        fy += wb * shear_wave_velocity(kind, X, Y, t)[1]
    return fx, fy


def wave215_run(kind, n, cfl, gradient, name="d1", t_end=0.5, carry=None):
    import warnings

    warnings.filterwarnings("ignore")
    from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
    from basilisk_cupy.backend import to_numpy
    from basilisk_cupy.interface.two_phase import TwoPhase
    from basilisk_cupy.time.basilisk_centered import CenteredNS

    rec = {}
    t0 = time.time()
    with scheme(name, rec, gradient=None if gradient == "centred" else gradient):
        grid = CartesianGrid((n, n))
        ns = CenteredNS(grid, periodic=(0, 1), tolerance=1e-10)
        TwoPhase(ns, CellField.from_interior(grid, np.zeros((n, n)), BoundaryConditions.periodic(2)), rho1=1.0,
                 rho2=1.0, conserving=True)
        ns.cfl = cfl
        u0, v0 = _wave_cells(kind, n, 0.0)
        ns.u[0].interior, ns.u[1].interior = grid.xp.asarray(u0), grid.xp.asarray(v0)
        diag = {"div_carry": 0.0, "gmax": 0.0}
        if carry == "exact":
            # #215 stage 3: the carrying face velocity = the exact face averages at t + dt/2, no pressure correction
            # (the projection and the cell correction both removed: they do not separate)
            from basilisk_cupy.linear.multigrid import MGStats
            from basilisk_cupy.time import basilisk_centered as bcm

            bcm.project = lambda *a, **k: MGStats()

            def carry_hook(sv):
                fx, fy = _wave_faces(kind, n, sv.clock.t + 0.5 * sv.clock.dt)
                sv.uf.components[0][...] = grid.xp.asarray(fx)
                sv.uf.components[1][...] = grid.xp.asarray(fy)
                d = (fx[1:, :] - fx[:-1, :]) + (fy[:, 1:] - fy[:, :-1])
                diag["div_carry"] = max(diag["div_carry"], float(np.abs(d).max()))

            def g_hook(sv):
                diag["gmax"] = max(diag["gmax"], max(float(np.abs(to_numpy(c.interior)).max()) for c in sv.g.components))

            ns.on("vof", carry_hook)
            ns.on("end_timestep", g_hook, after=True)
        ns.start(events=[t_end])
        while ns.clock.t < t_end - 1e-12:
            ns.step()
        ue, ve = _wave_cells(kind, n, t_end)
        e = np.hypot(to_numpy(ns.u[0].interior) - ue, to_numpy(ns.u[1].interior) - ve)
    rec.pop("_tp", None)
    if carry == "exact":
        from basilisk_cupy.projection.approximate import project as _proj
        from basilisk_cupy.time import basilisk_centered as bcm

        bcm.project = _proj
    return {"kind": kind, "n": n, "cfl": cfl, "gradient": gradient, "scheme": name, "steps": ns.clock.i,
            "carry": carry, "div_carry": diag["div_carry"], "gmax": diag["gmax"],
            "L1": float(e.mean()), "L2": float(np.sqrt((e * e).mean())), "max": float(e.max()),
            "seconds": time.time() - t0}


def _w215_job(a):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    return wave215_run(*a)


def w215_main(path=os.path.join("docs", "figures", "r0_time179_g215_stage2.json"), stage=2):
    import multiprocessing as mp

    J = [(k, n, c, g) for k in ("axis", "oblique") for n in (128, 64) for c in (0.5, 0.25)
         for g in ("centred", "ccd", "ccd2")]
    if stage == 3:
        # the scheme "c": with the exact carrying velocity and no projection, d1's prediction and g_P (= 0) drop out
        J = [("oblique", n, c, g, "c", 0.5, "exact") for n in (128, 64) for c in (0.5, 0.25)
             for g in ("centred", "ccd", "ccd2")]
        path = os.path.join("docs", "figures", "r0_time179_g215_stage3.json")
    with mp.get_context("spawn").Pool(int(os.environ.get("NP", "6"))) as pool:
        res = pool.map(_w215_job, J)
    with open(path, "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    for r in res:
        print(r["kind"], r["n"], r["cfl"], r["gradient"], "%.3e %.3e %.3e" % (r["L1"], r["L2"], r["max"]),
              round(r["seconds"]))


# --- #214 cost record: CPU (N = 256, the three runs at once) and GPU (small grid, against the CPU) -------------------
def cost_run(name, n, backend="numpy", nu=0.05, cfl=0.5):
    import basilisk_cupy
    from basilisk_cupy.grid import cartesian

    orig = basilisk_cupy.CartesianGrid
    if backend != "numpy":
        class G(orig):
            def __init__(self, *a, **k):
                k.setdefault("backend", backend)
                super().__init__(*a, **k)
        basilisk_cupy.CartesianGrid = G
        cartesian.CartesianGrid = G
    from basilisk_cupy import fields as _fields
    fi = _fields.CellField.from_interior.__func__

    def from_interior(cls, grid, values, *a, **k):              # numpy arrays from the cases -> the grid's backend
        return fi(cls, grid, grid.xp.asarray(values), *a, **k)

    if backend != "numpy":
        _fields.CellField.from_interior = classmethod(from_interior)
    try:
        path = "/tmp/cost214_%s_%d_%s.npy" % (name, n, backend)
        t0 = time.time()
        out = t3_run(name, n, cfl, "mix", nu, save=path)
        out["wall"] = time.time() - t0
        out["field"] = path
    finally:
        basilisk_cupy.CartesianGrid = orig
        cartesian.CartesianGrid = orig
        _fields.CellField.from_interior = classmethod(fi)
    return {k: out[k] for k in ("scheme", "record", "wall", "field", "errors")} | {"n": n, "backend": backend}


def _cost_job(a):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    return cost_run(*a)


def cost_main(path=os.path.join("docs", "figures", "r0_v2i_cost.json")):
    import multiprocessing as mp

    with mp.get_context("spawn").Pool(3) as pool:
        cpu = pool.map(_cost_job, [(nm, 256) for nm in ("c", "d1", "v2i")])
    gpu = []
    for nm in ("c", "d1", "v2i"):
        a = cost_run(nm, 64, "numpy")
        b = cost_run(nm, 64, "cupy")
        b["max_diff_vs_cpu"] = float(np.abs(np.load(a["field"]) - np.load(b["field"])).max())
        b["cpu_iters"] = a["record"].get("iters")
        gpu.append(b)
    res = {"cpu_n256": cpu, "gpu_n64": gpu}
    with open(path, "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    for r in cpu:
        it = r["record"].get("iters", {})
        print("cpu", r["scheme"], "wall %.0f" % r["wall"], it, "visc(V2-I extra)", r["record"].get("visc_iters"))
    for r in gpu:
        print("gpu", r["scheme"], "wall %.1f" % r["wall"], r["record"].get("iters"), "cpu", r["cpu_iters"],
              "diff %.2e" % r["max_diff_vs_cpu"])


def gravity_wave_dt(name, dt_factor=1.0, n=32):
    """cases/r0_trials.gravity_wave inside ``scheme(name)`` with its fixed step DT = 0.5 / n times ``dt_factor``
    (design/179 T4: the step halved and quartered)."""
    from cases import r0_trials

    rec = {}
    from basilisk_cupy.time import basilisk_centered as bcm

    orig = bcm.CenteredNS.start

    def start(self, *a, **k):
        self.DT = self.DT * dt_factor
        return orig(self, *a, **k)

    bcm.CenteredNS.start = start
    try:
        with scheme(name, rec):
            out = r0_trials.gravity_wave("base-lib", n=n)
    finally:
        bcm.CenteredNS.start = orig
    out.update({"scheme": name, "dt_factor": dt_factor})
    return out


def _g_job(a):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    return gravity_wave_dt(*a)


if __name__ == "__main__":
    main()
