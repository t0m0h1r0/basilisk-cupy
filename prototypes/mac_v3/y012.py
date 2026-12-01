"""#319 V-3 Y0-12 (#445, F's decision (A): the stage-0 additions with the fix of the force timing, design/240 3.2).

(a) the static balance (Y3's form): the drop, exact curvature, N = 32, to t = 0.2: the parasitic and the drift (stage1's
    definitions) <= 1e-8 at every step; the t = 0 residual acceleration (gravity.residual_acceleration of the CSF force)
    <= 1e-11.
(b) the force timing
    (b1) the calls: one step of S1V3 (force_ff) and of S1Box (a 3-argument force) record the arguments: the predictor
         gets (f^n, None), C1 and C2 get (f^{n+1}, f^n) -- compared by identity with the step's input and output f.
    (b2) phi_bar's rule on a 4-cell example: both times defined -> the mean; only the new -> the new; only the old ->
         NaN; neither -> NaN.
    (b4)-(b6) (E's major 1, C's minor 1 on #447): the force values on moved fields against design/240 3.2 written apart;
    the forces the drivers actually pass to the corrections (drop_run, y2_run with a 1e-2 face perturbation so that
    f moves; per path); five mutants (the functions ignoring f_old, the drivers' forces without f_old, f^n only)
    must each be caught.
(b3) a wrong timing fails: Y4's U configuration (height functions, N = 32) to t = 0.2 -- the parasitic's max <= 0.1
         with the design's timing, and > 0.1 with the mutant that gives the corrections the OLD f (stage 1's form).
         Disclosure: the line 0.1 is set after A had seen stage 1's record (the old form crossed 0.1 at t = 0.070) and
         C's check on #445 (the design's form: 0.052 over t <= 1).
"""

from __future__ import annotations

import numpy as np


def static_balance():
    from prototypes.mac_v3 import stage1 as S
    from prototypes.mac_v3.gravity import residual_acceleration
    from prototypes.mac_v3.grid3 import Grid3
    from prototypes.mac_v3.surface import tension_force
    from prototypes.mac_v3.y0 import initial_fraction
    from cases.r0_shear import RHO
    r, _ = S.drop_run(n=32, curvature="exact", t_end=0.2)
    gf = Grid3(32, True, True, rho=RHO)
    f = initial_fraction(32, "drop")
    acc = residual_acceleration(gf, f, *tension_force(gf, f, 1.0, "exact", 1.0 / S.R_DROP))
    par = max(r["probe"]["run_max"]["parasitic"], 0.0)
    dri = r["probe"]["run_max"]["drift"]
    return {"status": r["status"], "parasitic_max": par, "drift_max": dri, "acc0": acc,
            "pass": bool(r["status"] == "DONE" and par <= 1e-8 and dri <= 1e-8 and acc <= 1e-11)}


def calls():
    from cases.r0_shear import MU, RHO
    from prototypes.mac_v3.grid3 import Grid3, S1Box
    from prototypes.mac_v3.s1v3 import S1V3
    from prototypes.mac_v3.viscosity3 import TwoPhaseGridV3
    from prototypes.mac_v3.y0 import initial_fraction
    n = 32
    f = initial_fraction(n, "drop")
    out = {}
    for name in ("S1V3", "S1Box"):
        rec = []

        def force(t, ff, f_old=None):
            rec.append((ff, f_old))
            return np.zeros((n, n)), np.zeros((n, n))
        if name == "S1V3":
            g = TwoPhaseGridV3(n, "periodic", rho=RHO, mu=MU, shear="area")
            I = S1V3(g, force_ff=force, tol=1e-10, uref=1.0)
        else:
            g = Grid3(n, True, True, rho=RHO)
            I = S1Box(g, force=force, tol=1e-10, uref=1.0)
        u, v = g.zeros()
        u = u + 0.1
        f_in = f.copy()
        f_out, _, _ = I.step(f_in, u, v, 0.0, 1e-3)
        ok = (len(rec) == 3 and rec[0][0] is f_in and rec[0][1] is None
              and all(r[0] is f_out and r[1] is f_in for r in rec[1:]))
        out[name] = {"calls": len(rec), "ok": bool(ok)}
    out["pass"] = all(v["ok"] for v in out.values())
    return out


def phibar_rule():
    from prototypes.mac_v3.gravity import phi_bar
    nan = np.nan
    new, old = np.array([1.0, 2.0, nan, nan]), np.array([3.0, nan, 4.0, nan])
    got = phi_bar(new, old)
    ok = got[0] == 2.0 and got[1] == 2.0 and np.isnan(got[2]) and np.isnan(got[3])
    return {"got": [None if np.isnan(x) else float(x) for x in got], "pass": bool(ok)}


def wrong_timing():
    import prototypes.mac_v3.s1v3 as M
    from prototypes.mac_v3 import stage1 as S
    good, _ = S.drop_run(n=32, curvature="hf", t_end=0.2)
    orig = M.S1V3._Fs

    def mutant(self, t, f, f_old):                          # the corrections get the OLD f (stage 1's form)
        return orig(self, t, f_old if f_old is not None else f, None)
    M.S1V3._Fs = mutant
    try:
        bad, _ = S.drop_run(n=32, curvature="hf", t_end=0.2)
    finally:
        M.S1V3._Fs = orig
    g_par, b_par = good["probe"]["run_max"]["parasitic"], bad["probe"]["run_max"]["parasitic"]
    return {"design": {"status": good["status"], "parasitic_max": g_par},
            "mutant_old_f": {"status": bad["status"], "parasitic_max": b_par},
            "pass": bool(good["status"] == "DONE" and g_par <= 0.1 and (b_par > 0.1 or bad["status"] != "DONE"))}


def y012():
    out = {"a_static": static_balance(), "b1_calls": calls(), "b2_phibar": phibar_rule(), "b3_timing": wrong_timing(),
           "b4_values": values(), "b5_drivers": drivers(), "b6_mutants": mutants()}
    out["pass"] = all(v["pass"] for v in out.values())
    return out


# --- (b4)-(b6): E's major 1 / C's minor 1 / F (#447): the force values on moved fields, the forces the drivers use, and
#     the mutants that must fail (f^n only, f^{n+1} only, f_old dropped by a force function or by a driver)
def _expected_tension(gf, f1, f0):
    """design/240 3.2 written apart (loops): phi_bar on f1's interfacial cells, then the face value (the mean of two
    defined sides, else the defined one, else 0) times the jump of f1 / h."""
    from prototypes.mac_v3.surface import cell_curvature
    kn, ko = cell_curvature(gf, f1, 1.0), cell_curvature(gf, f0, 1.0)
    n = f1.shape[0]
    pb = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            a, b = kn[i, j], ko[i, j]
            if np.isfinite(a):
                pb[i, j] = 0.5 * (a + b) if np.isfinite(b) else a
    Fu, Fv = np.zeros((n, n)), np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            for F, (il, jl) in ((Fu, ((i - 1) % n, j)), (Fv, (i, (j - 1) % n))):
                jump = f1[i, j] - f1[il, jl]
                if jump == 0.0:
                    continue
                l, r = pb[il, jl], pb[i, j]
                fv = 0.5 * (l + r) if (np.isfinite(l) and np.isfinite(r)) else (r if np.isfinite(r) else
                                                                                (l if np.isfinite(l) else 0.0))
                F[i, j] = fv * jump / gf.h
    return Fu, Fv


def _expected_gravity(g, f1, f0, G):
    """The jump form with phi_bar of the interface potentials (hf), written apart, on the slip-wall box."""
    from prototypes.mac_v3.gravity import cell_centres, interface_potential
    pn, po = interface_potential(g, f1, G, "hf"), interface_potential(g, f0, G, "hf")
    n = f1.shape[0]
    pb = np.where(np.isfinite(pn) & np.isfinite(po), 0.5 * (pn + po), np.where(np.isfinite(pn), pn, np.nan))
    X, Y = cell_centres(n)
    Phi = -(G[0] * X + G[1] * Y)
    rho = g.rho1 * f1 + g.rho2 * (1.0 - f1)
    Fu, Fv = np.zeros((n + 1, n)), np.zeros((n, n + 1))
    for i in range(1, n):
        for j in range(n):
            dr = rho[i, j] - rho[i - 1, j]
            l, r = pb[i - 1, j], pb[i, j]
            fv = 0.5 * (l + r) if (np.isfinite(l) and np.isfinite(r)) else (r if np.isfinite(r) else
                                                                            (l if np.isfinite(l) else 0.0))
            Fu[i, j] = -(rho[i, j] * Phi[i, j] - rho[i - 1, j] * Phi[i - 1, j]) / g.h + (fv * dr if dr != 0 else 0) / g.h
    for i in range(n):
        for j in range(1, n):
            dr = rho[i, j] - rho[i, j - 1]
            l, r = pb[i, j - 1], pb[i, j]
            fv = 0.5 * (l + r) if (np.isfinite(l) and np.isfinite(r)) else (r if np.isfinite(r) else
                                                                            (l if np.isfinite(l) else 0.0))
            Fv[i, j] = -(rho[i, j] * Phi[i, j] - rho[i, j - 1] * Phi[i, j - 1]) / g.h + (fv * dr if dr != 0 else 0) / g.h
    return Fu, Fv


def _moved_drop(n, dx):
    from basilisk_cupy import CartesianGrid
    from basilisk_cupy.backend import to_numpy
    from basilisk_cupy.interface.fractions import fraction
    grid = CartesianGrid((n, n))
    return np.asarray(to_numpy(fraction(grid, lambda x, y: 0.2 - ((x - 0.5 - dx) ** 2 + (y - 0.5 - 0.4 * dx) ** 2)
                                         ** 0.5, refine=8)), float)


def _rel(a, b):
    return max(float(np.abs(x - y).max()) / max(float(np.abs(y).max()), 1e-300) for x, y in zip(a, b))


def values(n=32):
    """(b4) the force functions on fields whose interfacial set changes (the drop moved by 0.7 h; the 45-degree plane
    moved by 0.6 h): tension_force(f1, f_old=f0) and gravity_force(..., "hf", f_old=f0) against the expectation."""
    from cases.r0_shear import RHO
    from prototypes.mac_v3 import stage1 as S
    from prototypes.mac_v3.gravity import gravity_force
    from prototypes.mac_v3.grid3 import Grid3
    from prototypes.mac_v3.surface import cell_curvature, tension_force
    gf = Grid3(n, True, True, rho=RHO)
    f0, f1 = _moved_drop(n, 0.0), _moved_drop(n, 0.7 / n)
    kn, ko = cell_curvature(gf, f1, 1.0), cell_curvature(gf, f0, 1.0)
    changed = int((np.isfinite(kn) != np.isfinite(ko)).sum())
    rt = _rel(tension_force(gf, f1, 1.0, "hf", 5.0, f_old=f0), _expected_tension(gf, f1, f0))
    gb = Grid3(n, False, False, rho=(1.0, 1e-3))
    th = np.radians(45.0)
    G = (-np.sin(th), -np.cos(th))
    p0, p1 = S.y2_fraction(n, 45.0, 3.25 / n), S.y2_fraction(n, 45.0, 3.85 / n)
    rg = _rel(gravity_force(gb, p1, G, "hf", None, f_old=p0), _expected_gravity(gb, p1, p0, G))
    return {"tension_rel": rt, "gravity_rel": rg, "cells_changing_set": changed,
            "pass": bool(rt <= 1e-12 and rg <= 1e-12 and changed > 0)}


def drivers():
    """(b5) the forces the stage-1 drivers actually pass to the corrections: drop_run (hf, Y4) and y2_run (hf, the
    Y2-45 placement), 2 steps; every correction-stage force recorded with its (f, f_old) and compared with the
    expectation; the predictor's force with the expectation of the plain f^n force."""
    import prototypes.mac_v3.grid3 as G3
    import prototypes.mac_v3.s1v3 as M
    from cases.r0_shear import RHO
    from prototypes.mac_v3 import stage1 as S
    from prototypes.mac_v3.grid3 import Grid3
    rec = []
    o_fs, o_f = M.S1V3._Fs, G3.S1Box._F

    def fs(self, t, f, f_old):
        out = o_fs(self, t, f, f_old)
        rec.append(("i", f.copy(), None if f_old is None else f_old.copy(), out))
        return out

    def f3(self, t, f, f_old=None):
        out = o_f(self, t, f, f_old)
        rec.append(("ii", f.copy(), None if f_old is None else f_old.copy(), out))
        return out
    M.S1V3._Fs, G3.S1Box._F = fs, f3
    try:
        S.drop_run(n=32, curvature="hf", t_end=2 * S.capillary_dt(32), probe=S.FaceProbe(1e-2, None))
        # a velocity (17.9's face perturbation of size 1e-2, then the projection) so that the plane moves in the steps
        S.y2_run(45.0, 3.25 / 32, n=32, form="hf", t_end=2 * 0.098 / 32, probe=S.FaceProbe(1e-2, None))
    finally:
        M.S1V3._Fs, G3.S1Box._F = o_fs, o_f
    gf, gb = Grid3(32, True, True, rho=RHO), Grid3(32, False, False, rho=(1.0, 1e-3))
    th = np.radians(45.0)
    G = (-np.sin(th), -np.cos(th))
    worst, n_corr, per = 0.0, {"i": 0, "ii": 0}, {"i": 0.0, "ii": 0.0}
    for path, f, fo, out in rec:
        if fo is None:
            continue
        n_corr[path] += 1
        exp = _expected_tension(gf, f, fo) if path == "i" else _expected_gravity(gb, f, fo, G)
        e = _rel(out, exp)
        worst = max(worst, e)
        per[path] = max(per[path], e)
    moved = {p: sum(1 for q, f, fo, _ in rec if q == p and fo is not None and float(np.abs(f - fo).max()) > 0)
             for p in ("i", "ii")}                       # the first step starts at rest: f^{n+1} = f^n there
    return {"corrections": n_corr, "worst_rel": worst, "worst_rel_by_path": per, "corrections_with_moved_f": moved,
            "pass": bool(worst <= 1e-12 and n_corr["i"] == 4 and n_corr["ii"] == 4 and min(moved.values()) >= 1)}


def mutants():
    """(b6) each mutant must be caught: the force functions ignoring f_old (tension_force; gravity_force) by (b4); the
    drivers giving the corrections a force without f_old (drop_run's and y2_run's forces: the functions they call
    replaced only while the drivers run) by (b5); the corrections given f^n only by (b5)."""
    import contextlib

    import prototypes.mac_v3.gravity as GR
    import prototypes.mac_v3.s1v3 as M
    import prototypes.mac_v3.surface as SU
    o_t, o_g, o_fs = SU.tension_force, GR.gravity_force, M.S1V3._Fs

    def t_drop(*a, f_old=None, **k):
        return o_t(*a, **k)

    def g_drop(*a, f_old=None, **k):
        return o_g(*a, **k)

    def fs_old_only(self, t, f, f_old):
        return o_fs(self, t, f_old if f_old is not None else f, None)

    @contextlib.contextmanager
    def patched(obj, attr, new):
        old = getattr(obj, attr)
        setattr(obj, attr, new)
        try:
            yield
        finally:
            setattr(obj, attr, old)
    out = {}
    with patched(SU, "tension_force", t_drop):
        out["tension_force ignores f_old (b4)"] = {"caught": not values()["pass"]}
    with patched(GR, "gravity_force", g_drop):
        out["gravity_force ignores f_old (b4)"] = {"caught": not values()["pass"]}
    with patched(SU, "tension_force", t_drop):
        out["drop_run's force without f_old (b5)"] = {"caught": not drivers()["pass"]}
    with patched(GR, "gravity_force", g_drop):
        out["y2_run's force without f_old (b5)"] = {"caught": not drivers()["pass"]}
    with patched(M.S1V3, "_Fs", fs_old_only):
        out["corrections with f^n only (b5)"] = {"caught": not drivers()["pass"]}
    out["pass"] = all(x["caught"] for x in out.values())
    return out
