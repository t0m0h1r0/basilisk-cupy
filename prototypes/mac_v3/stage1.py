"""#319 V-3 stage 1 (design/319 17.6a (2); A's choices posted on #319 before the runs, fixed by the pre-run commit):
the drivers of Y2, Y3, Y4, Y5 and Y7 (Y1: prototypes.mac_v3.y1). One job = one run, written to its own file.

Definitions (every row; fixed before the runs)
  status        DONE / STOPPED (max speed > 1, or the run's own stop) / NONFINITE / UNCONVERGED (the solver raised)
  divergence    h max|div u| over the faces (Grid3.div x h; the V-2 production's convention), every step, max
  speed         max(|u|, |v|) over all faces
  drift, parasitic (Y3, Y4; design/168 1): U = (sum m_u u / sum m_u, sum m_v v / sum m_v) with the dual (face) masses;
                drift |U|, parasitic max over the faces of |u - U_x|, |v - U_y|; every step
  Y5 mass       |sum f(t) - sum f(0)| / sum f(0) (unclamped), every step, max (design/168 1)
  Y5 momentum   |P(t) - P(0)| / (M U_ref) (design/168 1): P = (sum m_u u, sum m_v v) with the dual masses (the
                prototype's conserved momentum), |.| Euclidean, M = the total cell mass, U_ref = the initial max speed;
                every step, max
  Y5 divergence h max|div u| / U_ref after every step, t = 0 included (design/168 1); the other rows: U_ref = 1
  Y5 (ii)       the tangential error's L2 over the whole domain: the errors3 split (mapped to the cells, against the
                exact face averages of cases.r0_shear at the same time, the reference interface moved by U t),
                sqrt(sum over the band_phys / interior_heavy / interior_light regions of L2^2) (errors3's integral norm)
  CFL           max speed x dt / h, every step, max (Y5: must be <= 0.5)
  Y5 kinetic    1/2 sum m u^2 (dual masses); recorded: the largest increase over the running minimum / the initial value

Rows
  Y2  Grid3 closed box (slip walls), density ratio 1000, G = 1 along the normal toward the heavy side, no viscosity
      or tension; the jump-form gravity (gravity.gravity_force: "exact" with phi_gamma = the exact interface
      potential, "hf"); the placement cases.r0_178_e2.plane_fraction(theta, off) (heavy where n.(x - x0) < 0,
      n = (sin theta, cos theta), x0 = (0.5, 0.5 + off)); dt N = 0.098; t_end 20 (the probe: t <= 2.5).
      Quantity of the seed rule: the speed. vmax_t1: the speed at the first step with t >= 1.
  Y3  TwoPhaseGridV3 periodic, design/168 1 (rho 1 / 1e-3, mu 1e-2 / (1e-2 / 55)), drop R = 0.2 at (0.5, 0.5),
      sigma = 1, exact curvature (kappa = 1/R); dt = 1 / ceil(1 / dt_c), dt_c = sqrt(rhobar h^3 / (pi sigma)),
      rhobar = (rho1 + rho2) / 2; t_end 1. Stars: max of parasitic and of drift over t in [0.5, 1].
      Seed rule on the window [0.5, 1] (times shifted by 0.5, t_end = 0.5), for each of the two quantities.
  Y4  as Y3 with the height-function curvature; U (tol 1e-10), 3 random (1e-12, default_rng(1 / 2 / 3), face
      velocities eps U(-1, 1) in the shape (2, n, n), then one projection at tol 1e-13), tol 1e-8, tol 1e-12.
  Y5  TwoPhaseGridV3 + S1V3 (A_T), cases.r0_shear.Shear(n = (1, 2), U = 0 or (1, 0.37)); T = Shear.period();
      samples T/4, T/2, T; tol 1e-10.
  Y7  Grid3 periodic, N = 64, nu = 0, the heavy band x in [8h, 24h), density ratio 1e3 or 1e6, U = (1, 0),
      dt = 0.25 h, 1024 steps; the unperturbed and the perturbed (L or S) runs stepped together; E' every step.
Seeds (design/319 16.2, design/checks/319_v3_seed_rule.py): the fraction seed s (1 + cos 2 pi 8 xi) added to the
cells mixed at t = 0 (Y2: xi = the tangential coordinate x cos theta - y sin theta; Y3: xi = the polar angle / 2 pi
around the drop's centre); the velocity seed (step 5) only if the fraction seed is "この種では読めない".
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np

TOL = 1e-10
SEED_M = 8


SPEED_CAP = 10.0          # STOPPED: the max speed above SPEED_CAP x max(1, the initial max speed)


def _status_of(u, v, uref=1.0, f=None, rho=None):
    """The common words (C's minor 1): NONFINITE (a non-finite velocity or fraction), STOPPED (the speed cap, or a cell
    mass <= 0: rho1 f + rho2 (1 - f) <= 0), else None (go on)."""
    if not (np.isfinite(u).all() and np.isfinite(v).all()) or (f is not None and not np.isfinite(f).all()):
        return "NONFINITE"
    if max(np.abs(u).max(), np.abs(v).max()) > SPEED_CAP * max(1.0, uref):
        return "STOPPED"
    if f is not None and rho is not None and float((rho[0] * f + rho[1] * (1.0 - f)).min()) <= 0.0:
        return "STOPPED"
    return None


def _transport_min(I):
    recs = getattr(getattr(I, "T", None), "records", []) or []
    return (min((r["margin_min"] for r in recs), default=None),
            min((r.get("W_min", np.inf) for r in recs), default=None))


# --- Y2 ------------------------------------------------------------------------------------------------------------
class _G:
    def __init__(self, n):
        self.n, self.h = (n, n), (1.0 / n, 1.0 / n)


def y2_fraction(n, theta, off):
    from cases.r0_178_e2 import plane_fraction
    return np.asarray(plane_fraction(_G(n), theta, off), float)


def exact_phi_gamma(theta, off):
    """The potential Phi = -G.x at the interface, G = -(sin, cos): Phi = n.x on the plane n.(x - x0) = 0."""
    th = math.radians(theta)
    nx, ny = math.sin(th), math.cos(th)
    return nx * 0.5 + ny * (0.5 + off)


def fraction_seed(f0, s, xi):
    mixed = (f0 > 1e-12) & (f0 < 1 - 1e-12)
    return np.where(mixed, f0 + s * (1.0 + np.cos(2 * math.pi * SEED_M * xi)), f0)


def y2_run(theta, off, n=32, form="exact", seed=0.0, t_end=20.0, dtn=0.098, tol=TOL, seed_kind="fraction"):
    from prototypes.mac_v3.gravity import gravity_force, residual_acceleration
    from prototypes.mac_v3.grid3 import Grid3, S1Box

    t0 = time.time()
    g = Grid3(n, False, False, rho=(1.0, 1e-3))
    th = math.radians(theta)
    G = (-math.sin(th), -math.cos(th))
    f = y2_fraction(n, theta, off)
    h = 1.0 / n
    Xc, Yc = np.meshgrid((np.arange(n) + 0.5) * h, (np.arange(n) + 0.5) * h, indexing="ij")
    if seed and seed_kind == "fraction":
        f = fraction_seed(f, seed, Xc * math.cos(th) - Yc * math.sin(th))
    pg = exact_phi_gamma(theta, off) if form == "exact" else None

    def force(t, ff):
        return gravity_force(g, ff, G, form, pg)
    u, v = g.zeros()
    if seed and seed_kind == "velocity":                    # 16.2 step 5: the interface's faces, then projected
        mixed = (f > 1e-12) & (f < 1 - 1e-12)
        xi = Xc * math.cos(th) - Yc * math.sin(th)
        w = np.where(mixed, seed * np.cos(2 * math.pi * SEED_M * xi), 0.0)
        u[1:-1, :] += 0.5 * (w[1:] + w[:-1]) * math.sin(th)
        v[:, 1:-1] += 0.5 * (w[:, 1:] + w[:, :-1]) * math.cos(th)
        u, v, _ = g.project(u, v, f, 1e-13)
    Fu, Fv = force(0.0, f)
    acc0 = residual_acceleration(g, f, Fu, Fv)
    I = S1Box(g, force=force, tol=tol, uref=1.0)
    dt = dtn / n
    steps = int(math.ceil(t_end / dt - 1e-9))
    k1 = int(math.ceil(1.0 / dt - 1e-9))
    series, status, blew, vmax_t1, div = [], "DONE", None, None, 0.0
    try:
        for s_ in range(steps):
            f, u, v = I.step(f, u, v, s_ * dt, dt)
            sp = float(max(np.abs(u).max(), np.abs(v).max()))
            div = max(div, h * float(np.abs(g.div(u, v)).max()))
            series.append(((s_ + 1) * dt, sp))
            if s_ + 1 == k1:
                vmax_t1 = sp
            st = _status_of(u, v, 1.0, f, (1.0, 1e-3))
            if st:
                status, blew = st, "at step %d" % (s_ + 1)
                break
    except RuntimeError as exc:
        status, blew = "UNCONVERGED", repr(exc)[:150]
    mm, wm = _transport_min(I)
    return {"row": "Y2", "theta": theta, "off": off, "n": n, "form": form, "seed": seed, "seed_kind": seed_kind,
            "t_end": t_end, "dt": dt, "steps_planned": steps, "steps": len(series), "status": status, "blew": blew,
            "points_ok": len(series) == steps, "acc0": acc0, "vmax_t1": vmax_t1, "div_max": div,
            "speed_t20": series[-1][1] if series else None, "series": series, "margin_min": mm, "W_min": wm,
            "seconds": time.time() - t0}


# --- Y3 / Y4 -------------------------------------------------------------------------------------------------------
R_DROP = 0.2


def capillary_dt(n, rho=(1.0, 1e-3), sigma=1.0):
    h = 1.0 / n
    dtc = math.sqrt(0.5 * (rho[0] + rho[1]) * h ** 3 / (math.pi * sigma))
    return 1.0 / math.ceil(1.0 / dtc)


def drop_run(n=32, curvature="exact", seed=0.0, seed_kind="fraction", random_seed=None, eps=1e-12, t_end=1.0,
             tol=TOL):
    from cases.r0_shear import MU, RHO
    from prototypes.mac_v3.grid3 import Grid3
    from prototypes.mac_v3.s1v3 import S1V3
    from prototypes.mac_v3.surface import tension_force
    from prototypes.mac_v3.viscosity3 import TwoPhaseGridV3
    from prototypes.mac_v3.y0 import initial_fraction

    t0 = time.time()
    g = TwoPhaseGridV3(n, "periodic", rho=RHO, mu=MU, shear="area")
    gf = Grid3(n, True, True, rho=RHO)                     # the same periodic face layout, for the force only
    f = initial_fraction(n, "drop")
    h = 1.0 / n
    Xc, Yc = np.meshgrid((np.arange(n) + 0.5) * h, (np.arange(n) + 0.5) * h, indexing="ij")
    if seed and seed_kind == "fraction":
        f = fraction_seed(f, seed, np.arctan2(Yc - 0.5, Xc - 0.5) / (2 * math.pi))
    state = {"f": f}

    def force(t):
        return tension_force(gf, state["f"], 1.0, curvature, 1.0 / R_DROP)
    u, v = g.zeros()
    if random_seed is not None:                             # design/264 2.5's spread perturbation, then projected
        d = eps * (2.0 * np.random.default_rng(random_seed).random((2, n, n)) - 1.0)
        u, v, _ = gf.project(u + d[0], v + d[1], f, 1e-13)
    if seed and seed_kind == "velocity":
        mixed = (f > 1e-12) & (f < 1 - 1e-12)
        ang = np.arctan2(Yc - 0.5, Xc - 0.5)
        w = np.where(mixed, seed * np.cos(SEED_M * ang), 0.0)
        u = u + 0.5 * (w + np.roll(w, 1, 0)) * np.cos(ang)
        v = v + 0.5 * (w + np.roll(w, 1, 1)) * np.sin(ang)
        u, v, _ = gf.project(u, v, f, 1e-13)
    I = S1V3(g, force=force, tol=tol, uref=1.0)
    dt = capillary_dt(n)
    steps = int(round(t_end / dt))
    series, status, blew, div = [], "DONE", None, 0.0
    try:
        for s_ in range(steps):
            f, u, v = I.step(f, u, v, s_ * dt, dt)
            state["f"] = f
            mu_, mv = g.face_mass(f)
            Ux, Uy = float((mu_ * u).sum() / mu_.sum()), float((mv * v).sum() / mv.sum())
            par = float(max(np.abs(u - Ux).max(), np.abs(v - Uy).max()))
            dri = math.hypot(Ux, Uy)
            div = max(div, h * float(np.abs(gf.div(u, v)).max()))
            series.append(((s_ + 1) * dt, par, dri, float(max(np.abs(u).max(), np.abs(v).max()))))
            st = _status_of(u, v, 1.0, f, RHO)
            if st:
                status, blew = st, "at step %d" % (s_ + 1)
                break
    except RuntimeError as exc:
        status, blew = "UNCONVERGED", repr(exc)[:150]
    mm, wm = _transport_min(I)
    t = np.array([x[0] for x in series]) if series else np.zeros(0)
    win = t >= 0.5 - 1e-12
    out = {"row": "Y3" if curvature == "exact" else "Y4", "n": n, "curvature": curvature, "seed": seed,
           "seed_kind": seed_kind, "random_seed": random_seed, "tol": tol, "dt": dt, "steps_planned": steps,
           "steps": len(series), "status": status, "blew": blew, "points_ok": len(series) == steps, "div_max": div,
           "series": series, "margin_min": mm, "W_min": wm, "seconds": time.time() - t0}
    if series:
        par, dri, sp = (np.array([x[k] for x in series]) for k in (1, 2, 3))
        out.update(parasitic=float(par[win].max()) if win.any() else None,
                   drift=float(dri[win].max()) if win.any() else None,
                   parasitic_all=float(par.max()), parasitic_t1=float(par[-1]), drift_all=float(dri.max()),
                   speed_all=float(sp.max()))
    return out


# --- Y5 ------------------------------------------------------------------------------------------------------------
def y5_run(n=32, translate=False, dtn=0.125, tol=TOL, nvec=(1, 2)):
    from cases.r0_shear import MU, RHO, Shear
    from prototypes.mac_v2.runs2 import _nsteps
    from prototypes.mac_v3.errors3 import Band, split
    from prototypes.mac_v3.s1v3 import S1V3
    from prototypes.mac_v3.viscosity3 import TwoPhaseGridV3
    from prototypes.mac_v3.y5 import exact

    t0 = time.time()
    U = (1.0, 0.37) if translate else (0.0, 0.0)
    ex = Shear(n=nvec, U=U)
    g = TwoPhaseGridV3(n, "periodic", rho=RHO, mu=MU, shear="area")
    f = np.asarray(ex.fraction_cells(n, 0.0), float)
    u, v = exact(ex, n, 0.0)
    T = ex.period()
    dt = dtn / n
    h = 1.0 / n
    I = S1V3(g, tol=tol, uref=1.0)
    sf0 = float(f.sum())
    mu_, mv = g.face_mass(f)
    uref = float(max(np.abs(u).max(), np.abs(v).max()))           # design/168 1: the initial max speed
    M = float(g.cell_mass(f).sum()) if hasattr(g, "cell_mass") else float(mu_.sum())
    P0 = np.array([(mu_ * u).sum(), (mv * v).sum()])
    ke_init = ke_min = 0.5 * float((mu_ * u * u).sum() + (mv * v * v).sum())
    div0 = h * float(np.abs(g.div(u, v)).max()) / uref          # t = 0 included
    targets = {fr: _nsteps(fr * T, dt) for fr in (0.25, 0.5, 1.0)}
    steps = targets[1.0]
    mass = mom = cfl = 0.0
    div = div0
    ke_inc = -np.inf
    samples, status, blew = {}, "DONE", None
    a, b = ex.n
    try:
        for s_ in range(steps):
            f, u, v = I.step(f, u, v, s_ * dt, dt)
            mu_, mv = g.face_mass(f)
            mass = max(mass, abs(float(f.sum()) - sf0) / sf0)
            P = np.array([(mu_ * u).sum(), (mv * v).sum()])
            mom = max(mom, float(np.linalg.norm(P - P0)) / (M * uref))
            div = max(div, h * float(np.abs(g.div(u, v)).max()) / uref)
            sp = float(max(np.abs(u).max(), np.abs(v).max()))
            cfl = max(cfl, sp * dt / h)
            ke = 0.5 * float((mu_ * u * u).sum() + (mv * v * v).sum())
            ke_inc = max(ke_inc, (ke - ke_min) / ke_init)            # an increase over the running minimum
            ke_min = min(ke_min, ke)
            st = _status_of(u, v, uref, f, RHO)
            if st:
                status, blew = st, "at step %d" % (s_ + 1)
                break
            for fr, k in targets.items():
                if s_ + 1 == k:
                    t = k * dt
                    ue, ve = exact(ex, n, t)
                    iface = Band(nvec, ex.alpha + a * U[0] * t + b * U[1] * t, ex.LH)
                    sp_ = split(n, u, v, ue, ve, iface, True, True, 32)
                    m = sp_["mapped"]
                    regs = ("band_phys", "interior_heavy", "interior_light")
                    samples["t%g" % fr] = {
                        "t": t, "split": sp_,
                        "tangential_L2_all": math.sqrt(sum(m[r]["e_tau"]["L2"] ** 2 for r in regs)),
                        "normal_L2_all": math.sqrt(sum(m[r]["e_n"]["L2"] ** 2 for r in regs)),
                        "normal_max_all": max(m[r]["e_n"]["max"] for r in regs)}
    except RuntimeError as exc:
        status, blew = "UNCONVERGED", repr(exc)[:150]
    mm, wm = _transport_min(I)
    return {"row": "Y5", "n": n, "translate": translate, "U": list(U), "dtn": dtn, "dt": dt, "T": T, "tol": tol,
            "steps_planned": steps, "status": status, "blew": blew, "points_ok": status == "DONE",
            "mass": mass, "momentum": mom, "div": div, "cfl_max": cfl, "ke_increase_max": ke_inc,
            "samples": samples, "margin_min": mm, "W_min": wm, "seconds": time.time() - t0}


# --- Y7 ------------------------------------------------------------------------------------------------------------
def y7_run(ratio=1e3, ic="L", n=64, steps=1024, tol=TOL):
    from prototypes.mac_v3.eprime import band_fraction, eprime, y7_fields
    from prototypes.mac_v3.grid3 import Grid3, S1Box

    t0 = time.time()
    g = Grid3(n, True, True, rho=(1.0, 1.0 / ratio))
    fU = band_fraction(n)
    fS = fU.copy()
    uU, vU = np.ones((n, n)), np.zeros((n, n))
    uS, vS = y7_fields(n, ic)
    IU, IS = S1Box(g, tol=tol, uref=1.0), S1Box(g, tol=tol, uref=1.0)
    dt = 0.25 / n
    mu_, mv = g.face_mass(fU)
    e0 = eprime(uS - uU, vS - vU, mu_, mv)
    r, status, blew = [1.0], "DONE", None
    mx0 = float(max(np.abs(uS - uU).max(), np.abs(vS - vU).max()))
    rmax_inf, mom, dev = 1.0, 0.0, 0.0
    try:
        for s_ in range(steps):
            fU, uU, vU = IU.step(fU, uU, vU, s_ * dt, dt)
            fS, uS, vS = IS.step(fS, uS, vS, s_ * dt, dt)
            mu_, mv = g.face_mass(fU)
            r.append(eprime(uS - uU, vS - vU, mu_, mv) / e0)
            rmax_inf = max(rmax_inf, float(max(np.abs(uS - uU).max(), np.abs(vS - vU).max())) / mx0)
            mS, mvS = g.face_mass(fS)
            mom = max(mom, abs(float((mS * uS).sum() - (mu_ * uU).sum())), abs(float((mvS * vS).sum() - (mv * vU).sum())))
            dev = max(dev, float(max(np.abs(uU - 1.0).max(), np.abs(vU).max())))
            st = _status_of(uS, vS, 1.0, fS, (1.0, 1.0 / ratio)) or _status_of(uU, vU, 1.0, fU, (1.0, 1.0 / ratio))
            if st:
                status, blew = st, "at step %d" % (s_ + 1)
                break
    except RuntimeError as exc:
        status, blew = "UNCONVERGED", repr(exc)[:150]
    r = np.array(r)
    per = steps // 4
    P = [float(r[1 + k * per: 1 + (k + 1) * per].max()) if r.size > 1 + k * per else None for k in range(4)]
    mmU, wmU = _transport_min(IU)
    mmS, wmS = _transport_min(IS)
    return {"row": "Y7", "ratio": ratio, "ic": ic, "n": n, "dt": dt, "steps_planned": steps, "steps": int(r.size - 1),
            "status": status, "blew": blew, "E0": e0, "r": r.tolist(), "r_max": float(r.max()),
            "t_r_max": float(int(np.argmax(r)) * dt), "r_step1": float(r[1]) if r.size > 1 else None, "P": P,
            "r_end": float(r[-1]), "inf_ratio_max": rmax_inf, "momentum_diff_max": mom, "unperturbed_dev_max": dev,
            "margin_min": min(x for x in (mmU, mmS) if x is not None) if (mmU is not None or mmS is not None) else None,
            "W_min": min(x for x in (wmU, wmS) if x is not None) if (wmU is not None or wmS is not None) else None,
            "seconds": time.time() - t0}


# --- the stage-1 run list and the entry (one job = one run = one file) ------------------------------------------------
def jobs(include_seeded=False):
    """The runs that do not wait for D's fix of the Y2 / Y3 perturbation rule (C's important 2); include_seeded adds
    nothing yet (the seeded runs are planned after the fix)."""
    h32 = 1.0 / 32
    out = []
    for name, off in (("face", 0.0), ("centre", 0.5 * h32), ("0.3h", 0.3 * h32)):
        out.append(("Y2", "0deg_%s_exact_U" % name, dict(theta=0.0, off=off, n=32, form="exact")))
    out.append(("Y2", "45deg_centre_exact_U", dict(theta=45.0, off=0.0, n=32, form="exact")))
    out.append(("Y2", "45deg_m3s0.25_hf_U", dict(theta=45.0, off=3.25 / 32, n=32, form="hf")))
    out.append(("Y3", "drop_exact_U", dict(n=32, curvature="exact")))
    out.append(("Y4", "drop_hf_U", dict(n=32, curvature="hf")))
    for k in (1, 2, 3):
        out.append(("Y4", "drop_hf_random%d" % k, dict(n=32, curvature="hf", random_seed=k)))
    out.append(("Y4", "drop_hf_tol1e-8", dict(n=32, curvature="hf", tol=1e-8)))
    out.append(("Y4", "drop_hf_tol1e-12", dict(n=32, curvature="hf", tol=1e-12)))
    for n in (32, 64):
        out.append(("Y5", "n12_still_n%d_dtn0.125" % n, dict(n=n, translate=False, dtn=0.125)))
        out.append(("Y5", "n12_moving_n%d_dtn0.125" % n, dict(n=n, translate=True, dtn=0.125)))
    for dtn in (0.0625, 0.03125, 0.015625):
        out.append(("Y5", "n12_still_n32_dtn%g" % dtn, dict(n=32, translate=False, dtn=dtn)))
    for ratio in (1e3, 1e6):
        for ic in ("L", "S"):
            out.append(("Y7", "ratio%g_%s" % (ratio, ic), dict(ratio=ratio, ic=ic)))
    return out


RUNNERS = {"Y2": "y2_run", "Y3": "drop_run", "Y4": "drop_run", "Y5": "y5_run", "Y7": "y7_run"}


def job(args):
    outdir, row, key, kw = args
    path = os.path.join(outdir, "%s_%s.json" % (row, key))
    if os.path.exists(path):
        return path
    try:
        rec = globals()[RUNNERS[row]](**kw)
    except Exception as exc:                      # noqa: BLE001 -- a run that raised is CRASHED (17.6a (3))
        rec = {"row": row, "status": "CRASHED", "blew": repr(exc)[:300]}
    rec.update(key=key, kwargs=kw)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(rec, fh, default=float)
    os.replace(tmp, path)
    print("run=%s %s status=%s %.0fs" % (row, key, rec.get("status"), rec.get("seconds", 0.0)), flush=True)
    return path


def main(argv):
    """python -m prototypes.mac_v3.stage1 run OUTDIR [WORKERS] [ROW,ROW..]"""
    from concurrent.futures import ProcessPoolExecutor
    outdir = argv[1]
    workers = int(argv[2]) if len(argv) > 2 else 8
    rows = set(argv[3].split(",")) if len(argv) > 3 else None
    os.makedirs(outdir, exist_ok=True)
    todo = [(outdir,) + j for j in jobs() if rows is None or j[0] in rows]
    print("stage=start runs=%d workers=%d" % (len(todo), workers), flush=True)
    with ProcessPoolExecutor(workers) as ex:
        for _ in ex.map(job, todo):
            pass
    print("stage=done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
