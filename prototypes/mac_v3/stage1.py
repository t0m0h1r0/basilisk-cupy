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
      velocities eps U(-1, 1) in the shape (2, n, n), then one projection at the run's tolerance, counted: PR #439), tol 1e-8, tol 1e-12.
  Y5  TwoPhaseGridV3 + S1V3 (A_T), cases.r0_shear.Shear(n = (1, 2), U = 0 or (1, 0.37)); T = Shear.period();
      samples T/4, T/2, T; tol 1e-10.
  Y7  Grid3 periodic, N = 64, nu = 0, the heavy band x in [8h, 24h), density ratio 1e3 or 1e6, U = (1, 0),
      dt = 0.25 h, 1024 steps; the unperturbed and the perturbed (L or S) runs stepped together; E' every step.
Seeded runs (design/319 17.9; F's record on PR #436): Y2's 45-degree centre placement (G-exact) and Y3: one compound
job ``seeded(row, kw)`` = cases.r0_eval_seeded.seeded_loop(probe_s0=True, rule_e=True) with ``one`` = this module's
run function through FaceProbe (17.9 (3)'s face perturbation, then the initial projection); the verdict is
cases.r0_eval_seeded.seeded_state, mapped by reading3.seeded_word (17.9 (4)). Y2's: a record row.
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


from cases.r0_eval import SPEED_CAP   # noqa: E402 -- F's record on PR #436: the evaluation entry's cap (1e6)


def _status_of(u, v, uref=1.0, f=None, rho=None):
    """The common words (C's minor 1; F's record on PR #436, condition 2): NONFINITE (a non-finite velocity or
    fraction), STOPPED (= ``diverged``: max|u| > SPEED_CAP x max(U_ref, 1) with the evaluation entry's SPEED_CAP = 1e6,
    or a cell mass <= 0: rho1 f + rho2 (1 - f) <= 0), else None (go on)."""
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


# --- the probe and the record of one run, in the evaluation entry's form (design/319 17.9 (3)) ------------------------
class FaceProbe:
    """cases.r0_eval_seeded.Probe's records for the prototype's face velocities: ``start(u, v, wall)`` adds the
    perturbation of 17.9 (3) (one default_rng(20261129); the u array, then the v array, each eps (2 U(0, 1) - 1) in
    its own shape; the wall faces back to 0); ``step(t, u, v, masses, f)`` after every step. The quantities (the same
    as the unperturbed reading's, 17.9 (3)): "speed" = "component" = max over the faces of |normal velocity| (Y2's
    vmax), "parasitic" = max over the faces of |u - U_x|, |v - U_y|, "drift" = |U| with U the dual-mass-weighted mean.
    The summary is the entry's own (Probe.summary)."""

    def __init__(self, eps=0.0, ref_first=None):
        from cases.r0_eval_seeded import Probe
        self.p = Probe(eps, ref_first)
        self.p.nsid = "prototype"

    def start(self, u, v, wall_u=None, wall_v=None):
        from cases.r0_eval_seeded import SEED
        p = self.p
        p.drawn_shape = [list(u.shape), list(v.shape)]
        sp = float(max(np.abs(u).max(), np.abs(v).max()))
        p.uref_placement = sp if sp > 0 else 1.0
        if p.eps > 0:
            rng = np.random.default_rng(SEED)
            u = u + p.eps * (2.0 * rng.random(u.shape) - 1.0)
            v = v + p.eps * (2.0 * rng.random(v.shape) - 1.0)
            if wall_u is not None:
                u[wall_u] = 0.0
            if wall_v is not None:
                v[wall_v] = 0.0
        return u, v

    def set_f0(self, f):
        self.p.f0 = np.array(f, float)

    def step(self, t, u, v, mu_, mv, f):
        p = self.p
        w = np.concatenate([u.ravel(), v.ravel()])
        p.last_u = w
        Um = np.array([float((mu_ * u).sum() / mu_.sum()), float((mv * v).sum() / mv.sum())])
        first = p.first is None
        if first:
            p.first, p.first_um = w.copy(), Um.copy()
            if p.ref_first is not None and p.ref_first.shape == w.shape:
                p.eps1 = float(np.abs(w - p.ref_first).max())
                if p.ref_um is not None:
                    du = np.concatenate([(u - Um[0]).ravel(), (v - Um[1]).ravel()]) - np.concatenate(
                        [(p.ref_first[:u.size] - p.ref_um[0]), (p.ref_first[u.size:] - p.ref_um[1])])
                    p.eps1_q["parasitic"] = float(np.abs(du).max())
                    p.eps1_q["drift"] = float(np.hypot(*(Um - p.ref_um)))
            elif p.ref_first is None:
                p.eps1 = float(np.abs(w).max())
            if p.eps1 is not None:
                p.eps1_q["speed"] = p.eps1
        p.t.append(float(t))
        sp = float(np.abs(w).max())
        vals = {"speed": sp, "component": sp, "drift": float(np.hypot(*Um)),
                "parasitic": float(max(np.abs(u - Um[0]).max(), np.abs(v - Um[1]).max()))}
        if p.f0 is not None:
            p.df = max(p.df, float(np.abs(f - p.f0).max()))
        for k, x in vals.items():
            p.q.setdefault(k, []).append(x)


def entry_record(rec, unconverged, nonfinite, solves, reached):
    """The fields that cases.r0_eval_judge.run_state reads, from a prototype run: completion, solves, diverged
    (STOPPED), failed (NONFINITE / UNCONVERGED), monitor."""
    if unconverged and rec["status"] == "DONE":           # C's important 1: one unconverged solve -> UNCONVERGED
        rec["status"] = "UNCONVERGED"
    st = rec["status"]
    rec["completion"] = {"reached": bool(reached), "nan": st == "NONFINITE"}
    rec["solves"] = {"pressure": {"solves": int(solves), "unconverged": int(unconverged), "nonfinite": int(nonfinite)}}
    rec["diverged"] = st == "STOPPED"
    rec["failed"] = st in ("NONFINITE", "UNCONVERGED", "CRASHED")
    rec["monitor"] = {}
    return rec


def _count_unconverged(ws):
    return sum(1 for w in ws if "convergence" in str(w.message) and "not reached" in str(w.message))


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


def y2_run(theta, off, n=32, form="exact", eps=0.0, ref_first=None, t_end=20.0, dtn=0.098, tol=TOL, probe=None):
    import warnings

    from prototypes.mac_v3.gravity import gravity_force, residual_acceleration
    from prototypes.mac_v3.grid3 import Grid3, S1Box

    t0 = time.time()
    g = Grid3(n, False, False, rho=(1.0, 1e-3))
    th = math.radians(theta)
    G = (-math.sin(th), -math.cos(th))
    f = y2_fraction(n, theta, off)
    pg = exact_phi_gamma(theta, off) if form == "exact" else None

    def force(t, ff, f_old=None):                          # #445: the corrections get (f^{n+1}, f^n)
        return gravity_force(g, ff, G, form, pg, f_old=f_old)
    pr = probe or FaceProbe(eps, ref_first)
    pr.set_f0(f)
    u, v = g.zeros()
    wu = np.zeros(u.shape, bool)
    wu[0], wu[-1] = True, True
    wv = np.zeros(v.shape, bool)
    wv[:, 0], wv[:, -1] = True, True
    h = 1.0 / n
    with warnings.catch_warnings(record=True) as wd:          # the t = 0 diagnostic: a projection OUTSIDE the run
        warnings.simplefilter("always")
        Fu, Fv = force(0.0, f, None)
        acc0 = residual_acceleration(g, f, Fu, Fv)
    with warnings.catch_warnings(record=True) as ws:          # every solve of the run (the initial projection too)
        warnings.simplefilter("always")
        u, v = pr.start(u, v, wu, wv)
        if pr.p.eps > 0:
            u, v, _ = g.project(u, v, f, tol * 1.0 / h)        # PR #439: the steps' criterion, tol x U_ref / h (U_ref 1)
        div0 = h * float(np.abs(g.div(u, v)).max())
        I = S1Box(g, force=force, tol=tol, uref=1.0)
        dt = dtn / n
        steps = int(math.ceil(t_end / dt - 1e-9))
        k1 = int(math.ceil(1.0 / dt - 1e-9))
        status, blew, vmax_t1, div, done = "DONE", None, None, div0, 0
        try:
            for s_ in range(steps):
                f, u, v = I.step(f, u, v, s_ * dt, dt)
                done = s_ + 1
                mu_, mv = g.face_mass(f)
                pr.step(done * dt, u, v, mu_, mv, f)
                div = max(div, h * float(np.abs(g.div(u, v)).max()))
                if done == k1:
                    vmax_t1 = float(max(np.abs(u).max(), np.abs(v).max()))
                st = _status_of(u, v, 1.0, f, (1.0, 1e-3))
                if st:
                    status, blew = st, "at step %d" % done
                    break
        except RuntimeError as exc:
            status, blew = "UNCONVERGED", repr(exc)[:150]
    mm, wm = _transport_min(I)
    sp = pr.p.q.get("speed", [])
    rec = {"row": "Y2", "theta": theta, "off": off, "n": n, "form": form, "eps": pr.p.eps, "t_end": t_end, "dt": dt,
           "tolerance": tol, "steps_planned": steps, "steps": done, "status": status, "blew": blew,
           "points_ok": done == steps, "acc0": acc0, "vmax_t1": vmax_t1, "div_max": div, "div0": div0,
           "speed_t1": vmax_t1, "speed_t20": sp[-1] if sp else None,
           "growth_old": (max(sp[-1:]) / vmax_t1) if (sp and vmax_t1) else None,
           "margin_min": mm, "W_min": wm, "seconds": time.time() - t0}
    rec["diagnostic_unconverged"] = _count_unconverged(wd)     # the t = 0 residual acceleration only (not a solve of
    entry_record(rec, _count_unconverged(ws), 0, g.stats["poisson_calls"], status == "DONE")   # the run)
    if probe is None:
        rec["probe"] = pr.p.summary((0.0, t_end), ["speed", "component"])
    return rec, pr


# --- Y3 / Y4 -------------------------------------------------------------------------------------------------------
R_DROP = 0.2


def capillary_dt(n, rho=(1.0, 1e-3), sigma=1.0):
    h = 1.0 / n
    dtc = math.sqrt(0.5 * (rho[0] + rho[1]) * h ** 3 / (math.pi * sigma))
    return 1.0 / math.ceil(1.0 / dtc)


def drop_run(n=32, curvature="exact", eps=0.0, ref_first=None, random_seed=None, spread=1e-12, t_end=1.0, tol=TOL,
             probe=None, rho=None, dt_scale=1.0, advect=True):
    """Y3 (exact curvature) / Y4 (height functions). eps: 17.9's perturbation (Y3's seeded runs); random_seed: Y4's
    spread runs (R7: 1e-12, default_rng(k), the same face form, then projected)."""
    import warnings

    from cases.r0_shear import MU, RHO
    from prototypes.mac_v3.grid3 import Grid3
    from prototypes.mac_v3.s1v3 import S1V3
    from prototypes.mac_v3.surface import tension_force
    from prototypes.mac_v3.viscosity3 import TwoPhaseGridV3
    from prototypes.mac_v3.y0 import initial_fraction

    t0 = time.time()
    rho = RHO if rho is None else tuple(rho)
    g = TwoPhaseGridV3(n, "periodic", rho=rho, mu=MU, shear="area")
    gf = Grid3(n, True, True, rho=rho)                     # the same periodic face layout, for the force only
    f = initial_fraction(n, "drop")
    state = {"f": f}
    if curvature == "frozen":                              # #444 (iii): the t = 0 height-function curvature, kept
        from prototypes.mac_v3.gravity import _face_value
        from prototypes.mac_v3.surface import cell_curvature
        sk0 = cell_curvature(gf, f, 1.0)

        def force(t):
            out = []
            ff_ = state["f"]
            nocurv = 0                                     # #444 C's important 1: jump > 1e-3, no curvature either side
            for ax in (0, 1):
                a_, k_ = (ff_, sk0) if ax == 0 else (ff_.T, sk0.T)
                jump = np.abs(a_ - np.roll(a_, 1, 0)) > 1e-3
                nocurv += int((jump & np.isnan(k_) & np.isnan(np.roll(k_, 1, 0))).sum())
            state["nocurv"] = max(state.get("nocurv", 0), nocurv)
            for ax in (0, 1):
                ff, kk = (state["f"], sk0) if ax == 0 else (state["f"].T, sk0.T)
                fl, kl = np.roll(ff, 1, 0), np.roll(kk, 1, 0)
                F = np.where(ff != fl, _face_value(kl, kk) * (ff - fl), 0.0) / gf.h
                out.append(F if ax == 0 else F.T)
            return out[0], out[1]
    else:
        force = None

    def force_ff(t, ff, f_old):                            # #445: P with (f^n, None), C1 / C2 with (f^{n+1}, f^n)
        return tension_force(gf, ff, 1.0, curvature, 1.0 / R_DROP, f_old=f_old)
    pr = probe or FaceProbe(eps, ref_first)
    pr.set_f0(f)
    u, v = g.zeros()
    h = 1.0 / n
    with warnings.catch_warnings(record=True) as ws:
        warnings.simplefilter("always")
        u, v = pr.start(u, v)
        if pr.p.eps > 0:
            u, v, _ = gf.project(u, v, f, tol * 1.0 / h)   # PR #439: tol x U_ref / h (U_ref 1), counted
        if random_seed is not None:
            rng = np.random.default_rng(random_seed)
            u = u + spread * (2.0 * rng.random(u.shape) - 1.0)
            v = v + spread * (2.0 * rng.random(v.shape) - 1.0)
            u, v, _ = gf.project(u, v, f, tol * 1.0 / h)   # PR #439: tol x U_ref / h (U_ref 1), counted
        div0 = h * float(np.abs(gf.div(u, v)).max())
        I = (S1V3(g, force=force, tol=tol, uref=1.0, advect=advect) if curvature == "frozen"   # #444's diagnostic
             else S1V3(g, force_ff=force_ff, tol=tol, uref=1.0, advect=advect))      # advect=False: f fixed (#319)
        dt = capillary_dt(n) * dt_scale
        steps = int(round(t_end / dt))
        status, blew, div, done = "DONE", None, div0, 0
        tr = []                                            # #444: margin_min, W_min, f_min, f_max (, faces w/o kappa)
        try:
            for s_ in range(steps):
                f, u, v = I.step(f, u, v, s_ * dt, dt)
                state["f"] = f
                done = s_ + 1
                last = (I.T.records or [{}])[-1]
                tr.append((done * dt, float(last.get("margin_min", np.nan)), float(last.get("W_min", np.nan)),
                           float(np.min(f)), float(np.max(f)), int(state.pop("nocurv", 0))))
                mu_, mv = g.face_mass(f)
                pr.step(done * dt, u, v, mu_, mv, f)
                div = max(div, h * float(np.abs(gf.div(u, v)).max()))
                st = _status_of(u, v, 1.0, f, rho)
                if st:
                    status, blew = st, "at step %d" % done
                    break
        except RuntimeError as exc:
            status, blew = "UNCONVERGED", repr(exc)[:150]
    mm, wm = _transport_min(I)
    q = pr.p.q
    t = np.array(pr.p.t)
    win = t >= 0.5 - 1e-12
    rec = {"row": "Y3" if curvature == "exact" else "Y4", "n": n, "curvature": curvature, "eps": pr.p.eps,
           "random_seed": random_seed, "tolerance": tol, "dt": dt, "steps_planned": steps, "steps": done,
           "status": status, "blew": blew, "points_ok": done == steps, "div_max": div, "div0": div0, "margin_min": mm,
           "W_min": wm, "rho": list(rho), "dt_scale": dt_scale, "transport_series": tr,
           "seconds": time.time() - t0}
    if done:
        par, dri, sp = (np.array(q[k]) for k in ("parasitic", "drift", "speed"))
        rec.update(parasitic=float(par[win].max()) if win.any() else None,
                   drift=float(dri[win].max()) if win.any() else None,
                   parasitic_all=float(par.max()), parasitic_t1=float(par[-1]), drift_all=float(dri.max()),
                   speed_all=float(sp.max()))
    entry_record(rec, _count_unconverged(ws), 0, g.stats["poisson_calls"] if hasattr(g, "stats") else 1,
                 status == "DONE")
    if probe is None:
        rec["probe"] = pr.p.summary((0.5, t_end), ["parasitic", "drift"])
    return rec, pr


def seeded(row, kw):
    """One compound job of 17.9: cases.r0_eval_seeded.seeded_loop with the prototype's ``one``; returns the record
    (read by seeded_state). Y2: window [0, 20], quantities speed, abs component; Y3: window [0.5, 1], parasitic and
    drift for both."""
    from cases.r0_eval_seeded import CRITERIA, seeded_loop

    if row == "Y2":
        window, qs, absq, fn = (0.0, kw.get("t_end", 20.0)), ["speed"], ["component"], y2_run
    else:
        window, qs, absq, fn = (0.5, kw.get("t_end", 1.0)), ["parasitic", "drift"], ["parasitic", "drift"], drop_run

    def one(eps, ref, tol_scale=1.0):
        k = dict(kw)
        k["tol"] = tol_scale * kw.get("tol", TOL)
        pr = FaceProbe(eps, ref)
        out, _ = fn(eps=eps, probe=pr, **{kk: vv for kk, vv in k.items() if kk not in ("eps", "probe")})
        out["probe"] = pr.p.summary(window, list(dict.fromkeys(qs + absq)))
        return out, (pr.p.first, pr.p.first_um, ("Ut" if tol_scale != 1.0 else "U") if eps == 0 else None)

    rec = {"seeded": True, "row": row, "case": fn.__name__, "case_args": dict(kw), "window": list(window),
           "quantities": qs, "abs_quantities": absq, "record_only": row == "Y2", "criteria": CRITERIA,
           "attempts": []}
    return seeded_loop(rec, one, qs, absq, probe_s0=True, rule_e=True)


# --- Y5 ------------------------------------------------------------------------------------------------------------
def y5_run(n=32, translate=False, dtn=0.125, tol=TOL, nvec=(1, 2), ratio=None, t_end_periods=1.0,
           uniform_mu=False, keep_fields=False, solver_mu=None, n_steps=None, extra_steps=(), band_shift_cells=0.0, keep_steps=()):
    """ratio (V-5's E4 (ii)): the density ratio (None: RHO's 1000, the exact solution of that ratio); t_end_periods:
    the run's end in periods T (the samples stay at T/4, T/2, T, those before the end). #180 V-5b (note 164's T2):
    uniform_mu -- both phases with the heavy phase's viscosity (the exact solution of that pair); keep_fields -- the
    final (f, u, v) in the record (key "fields"). Both default to the old behaviour."""
    from cases.r0_shear import ALPHA, BETA, MU, RHO, Shear
    if ratio is not None:
        RHO = (1.0, 1.0 / ratio)
    if uniform_mu:
        MU = (MU[0], MU[0])
    from prototypes.mac_v2.runs2 import _nsteps
    from prototypes.mac_v3.errors3 import Band, split
    from prototypes.mac_v3.s1v3 import S1V3
    from prototypes.mac_v3.viscosity3 import TwoPhaseGridV3
    from prototypes.mac_v3.y5 import exact

    t0 = time.time()
    U = (1.0, 0.37) if translate else (0.0, 0.0)
    # note 169 6 (#532, R-1): the band's start position shifted by band_shift_cells cells along x + 2y (c = x + 2y);
    # the default 0 is the shift-free band as before
    sh = float(band_shift_cells) / n
    ex = Shear(n=nvec, U=U, rho=RHO, mu=MU, alpha=ALPHA + sh, beta=BETA + sh)
    g = TwoPhaseGridV3(n, "periodic", rho=RHO, mu=MU if solver_mu is None else solver_mu, shear="area")  # #180 D2
    f = np.asarray(ex.fraction_cells(n, 0.0), float)
    u, v = exact(ex, n, 0.0)
    T = ex.period()
    dt = dtn / n
    if n_steps is not None:                      # #180 (F 7346945187, C on #496): the end time aligned to t_end exactly
        dt = t_end_periods * T / n_steps         # (dtn ignored); T/4, T/2 samples align only if n_steps is a multiple of 4
    h = 1.0 / n
    I = S1V3(g, tol=tol, uref=1.0)
    sf0 = float(f.sum())
    mu_, mv = g.face_mass(f)
    uref = float(max(np.abs(u).max(), np.abs(v).max()))           # design/168 1: the initial max speed
    M = float(g.cell_mass(f).sum()) if hasattr(g, "cell_mass") else float(mu_.sum())
    P0 = np.array([(mu_ * u).sum(), (mv * v).sum()])
    ke_init = ke_min = 0.5 * float((mu_ * u * u).sum() + (mv * v * v).sum())
    div0 = h * float(np.abs(g.div(u, v)).max()) / uref          # t = 0 included
    targets = {fr: _nsteps(fr * T, dt) for fr in (0.25, 0.5, 1.0) if fr <= t_end_periods + 1e-12}
    steps = _nsteps(t_end_periods * T, dt) if n_steps is None else int(n_steps)
    mass = mom = cfl = 0.0
    div = div0
    ke_inc = -np.inf
    samples, status, blew = {}, "DONE", None
    fields_at = {}
    a, b = ex.n
    import warnings
    wctx = warnings.catch_warnings(record=True)
    ws = wctx.__enter__()
    warnings.simplefilter("always")
    taken = 0                                    # #496 C's important 1: the steps actually taken (recorded)
    try:
        for s_ in range(steps):
            f, u, v = I.step(f, u, v, s_ * dt, dt)
            taken = s_ + 1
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
            # note 167 5 (#526): extra_steps -- more samples at those step numbers (keys "step<k>"), e.g. a time whose
            # band position is NOT the initial one relative to the grid; the default () changes nothing
            if s_ + 1 in keep_steps:             # note 169 (R-3): the fields at those steps (default (): none kept)
                fields_at[s_ + 1] = (f.copy(), u.copy(), v.copy())
            for fr, k in list(targets.items()) + [("step%d" % e, e) for e in extra_steps]:
                if s_ + 1 == k:
                    t = k * dt
                    ue, ve = exact(ex, n, t)
                    iface = Band(nvec, ex.alpha + a * U[0] * t + b * U[1] * t, ex.LH)
                    sp_ = split(n, u, v, ue, ve, iface, True, True, 32)
                    m = sp_["mapped"]
                    regs = ("band_phys", "interior_heavy", "interior_light")
                    samples[fr if isinstance(fr, str) else "t%g" % fr] = {
                        "t": t, "split": sp_,
                        "tangential_L2_all": math.sqrt(sum(m[r]["e_tau"]["L2"] ** 2 for r in regs)),
                        "normal_L2_all": math.sqrt(sum(m[r]["e_n"]["L2"] ** 2 for r in regs)),
                        "normal_max_all": max(m[r]["e_n"]["max"] for r in regs)}
    except RuntimeError as exc:
        status, blew = "UNCONVERGED", repr(exc)[:150]
    finally:
        wctx.__exit__(None, None, None)
    unconv = _count_unconverged(ws)
    if unconv and status == "DONE":
        status = "UNCONVERGED"
    mm, wm = _transport_min(I)
    from prototypes.time_alignment import time_dict
    td = time_dict(taken, dt, 0.0, [targets[fr] for fr in sorted(targets) if fr < t_end_periods - 1e-12])
    return {"row": "Y5", "unconverged": unconv, "n": n, "translate": translate, "U": list(U), "dtn": dtn, "dt": dt, "T": T, "tol": tol,
            "steps_planned": steps, "status": status, "blew": blew, "points_ok": status == "DONE",
            "mass": mass, "momentum": mom, "div": div, "cfl_max": cfl, "ke_increase_max": ke_inc,
            "samples": samples, "margin_min": mm, "W_min": wm, "seconds": time.time() - t0,
            "t_end_error": abs(steps * dt - t_end_periods * T),
            # #496 (C's important 1, E's minor 2): the time record for prototypes.time_alignment (the actual values)
            "dossier": _y5_dossier(I, td, n, RHO, MU if solver_mu is None else solver_mu,
                                   uniform_mu, translate, U, tol, nvec, ratio, t_end_periods, unconv, status, len(ws), u, v, f,
                                   band_shift_cells),
            "time_record": dict(td, t_end_target=t_end_periods * T,
                                t_measure_target=[fr * T for fr in sorted(targets) if fr < t_end_periods - 1e-12]),
            **({"fields": (f, u, v)} if keep_fields else {}), **({"fields_at": fields_at} if keep_steps else {})}


def _y5_dossier(I, td, n, RHO, MU, uniform_mu, translate, U, tol, nvec, ratio, t_end_periods, unconv,
                status, nwarn, u, v, f, band_shift_cells=0.0):
    """#180 stage 2 (E's dossier): written by the running code (the scheme from the integrator instance I); the time
    entry td is the same object the time_record is made from (time_alignment.time_dict, E on #519)."""
    from prototypes import dossier as DS
    return DS.make(dict(td),
                   {"case": "Y5", "N": n, "rho": list(RHO), "mu": list(MU), "uniform_mu": bool(uniform_mu),
                    "translate": bool(translate), "U": list(U), "tol": tol, "nvec": list(nvec), "ratio": ratio,
                    "t_end_periods": t_end_periods, "band_shift_cells": float(band_shift_cells),
                    "initial": "cases.r0_shear.Shear exact at t = 0 (y5.exact)"},
                   DS.scheme_of(I),
                   {"unconverged": unconv, "status": status, "finite": DS.finite(u, v, f), "warnings": nwarn})


# --- Y7 ------------------------------------------------------------------------------------------------------------
def y7_run(ratio=1e3, ic="L", n=64, steps=1024, tol=TOL, dt_h=0.25):
    from prototypes.mac_v3.eprime import band_fraction, eprime, y7_fields
    from prototypes.mac_v3.grid3 import Grid3, S1Box

    t0 = time.time()
    g = Grid3(n, True, True, rho=(1.0, 1.0 / ratio))
    fU = band_fraction(n)
    fS = fU.copy()
    uU, vU = np.ones((n, n)), np.zeros((n, n))
    uS, vS = y7_fields(n, ic)
    IU, IS = S1Box(g, tol=tol, uref=1.0), S1Box(g, tol=tol, uref=1.0)
    dt = dt_h / n                                               # dt_h = 0.25: as before (F 7366996949: 0.5)
    mu_, mv = g.face_mass(fU)
    e0 = eprime(uS - uU, vS - vU, mu_, mv)
    r, status, blew = [1.0], "DONE", None
    mx0 = float(max(np.abs(uS - uU).max(), np.abs(vS - vU).max()))
    rmax_inf, mom, dev = 1.0, 0.0, 0.0
    import warnings
    wctx = warnings.catch_warnings(record=True)
    ws = wctx.__enter__()
    warnings.simplefilter("always")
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
    finally:
        wctx.__exit__(None, None, None)
    unconv = _count_unconverged(ws)
    if unconv and status == "DONE":
        status = "UNCONVERGED"
    r = np.array(r)
    per = steps // 4
    P = [float(r[1 + k * per: 1 + (k + 1) * per].max()) if r.size > 1 + k * per else None for k in range(4)]
    mmU, wmU = _transport_min(IU)
    mmS, wmS = _transport_min(IS)
    return {"row": "Y7", "unconverged": unconv, "ratio": ratio, "ic": ic, "n": n, "dt": dt, "steps_planned": steps, "steps": int(r.size - 1),
            "status": status, "blew": blew, "E0": e0, "r": r.tolist(), "r_max": float(r.max()),
            "t_r_max": float(int(np.argmax(r)) * dt), "r_step1": float(r[1]) if r.size > 1 else None, "P": P,
            "r_end": float(r[-1]), "inf_ratio_max": rmax_inf, "momentum_diff_max": mom, "unperturbed_dev_max": dev,
            "margin_min": min(x for x in (mmU, mmS) if x is not None) if (mmU is not None or mmS is not None) else None,
            "W_min": min(x for x in (wmU, wmS) if x is not None) if (wmU is not None or wmS is not None) else None,
            "seconds": time.time() - t0}


# --- the stage-1 run list and the entry (one job = one run = one file) ------------------------------------------------
def jobs():
    """Stage 1's runs (17.6a (2) without Y5's two 13.4 runs: Y0-4's exception) plus Y7's prototype runs (a record);
    Y2s / Y3s are the seeded compound jobs (U, S0, S1, S2 and the retries / rule E runs inside)."""
    h32 = 1.0 / 32
    out = []
    for name, off in (("face", 0.0), ("centre", 0.5 * h32), ("0.3h", 0.3 * h32)):
        out.append(("Y2", "0deg_%s_exact_U" % name, dict(theta=0.0, off=off, n=32, form="exact")))
    out.append(("Y2s", "45deg_centre_exact_seeded", dict(theta=45.0, off=0.0, n=32, form="exact")))
    out.append(("Y2", "45deg_m3s0.25_hf_U", dict(theta=45.0, off=3.25 / 32, n=32, form="hf")))
    out.append(("Y3s", "drop_exact_seeded", dict(n=32, curvature="exact")))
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
SEEDED = {"Y2s": "Y2", "Y3s": "Y3"}


def job(args):
    outdir, row, key, kw = args
    path = os.path.join(outdir, "%s_%s.json" % (row, key))
    if os.path.exists(path):
        return path
    try:
        if row in SEEDED:
            rec = seeded(SEEDED[row], kw)
        else:
            rec = globals()[RUNNERS[row]](**kw)
            rec = rec[0] if isinstance(rec, tuple) else rec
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


# --- stage 1's reading (17.6a (1)(2)): the records -> reading3.read, the controls, the record rows ----------------------
def _load(outdir, row, key):
    p = os.path.join(outdir, "%s_%s.json" % (row, key))
    if not os.path.exists(p):
        return None
    with open(p) as fh:
        return json.load(fh)


def read_stage1(outdir, y1_path):
    """The stage-1 reading: (a) every run ended normally (DONE), (b) the ★ / ◆ lines of the stage-1 table, (c) the
    controls (Y1: M.5's table on the parallel placements; Y4: the tool returns MISSING on these 6 runs), the record
    rows. Y5's time-order rows and its control are NOT read (beta, F's record on PR #421)."""
    from cases.r0_eval_seeded import seeded_state
    from prototypes.mac_v3 import reading3 as R3
    from prototypes.mac_v3.y1 import control as y1_control

    with open(y1_path) as fh:
        y1 = json.load(fh)
    J = {(r, k): _load(outdir, r, k) for r, k, _ in jobs()}
    rec = {"Y1": [{"status": "DONE" if r["status"] == "DONE" else "UNCONVERGED", "div_max": r["div_after"]}
                  for r in y1["runs"].values()]}
    rec["Y2_0"] = [J[("Y2", "0deg_%s_exact_U" % p)] for p in ("face", "centre", "0.3h")]
    y2s, y3s = J[("Y2s", "45deg_centre_exact_seeded")], J[("Y3s", "drop_exact_seeded")]
    def u_of(c):                                         # C's important 2: a crashed compound passes its state
        if c is None:
            return None
        return c.get("U") if c.get("seeded") and isinstance(c.get("U"), dict) else c
    rec["Y2_obl"] = [u_of(y2s)]
    rec["Y3_U"] = [u_of(y3s)]
    rec["Y3_seed"] = [seeded_state(y3s)] if y3s else []
    rec["Y2_seed"] = [seeded_state(y2s)] if y2s else []
    y4 = {"U": J[("Y4", "drop_hf_U")], "perturbed": [J[("Y4", "drop_hf_random%d" % k)] for k in (1, 2, 3)],
          "tolerance": [J[("Y4", "drop_hf_tol1e-8")], J[("Y4", "drop_hf_tol1e-12")]]}
    rec["Y4"] = {"positions": {"(0, 0)": y4}}            # 1 of the 5 positions, no existing runs: MISSING expected
    y5 = [J[("Y5", k)] for r, k, _ in jobs() if r == "Y5"]
    rec["Y5_i"] = y5
    ii = {}
    for fr in ("t0.25", "t0.5", "t1"):
        vals = []
        for n in (32, 64):
            r = J[("Y5", "n12_still_n%d_dtn0.125" % n)]
            vals.append(r["samples"][fr]["tangential_L2_all"] if r and fr in r.get("samples", {}) else None)
        ii["still " + fr] = vals
        vals = []
        for n in (32, 64):
            r = J[("Y5", "n12_moving_n%d_dtn0.125" % n)]
            vals.append(r["samples"][fr]["tangential_L2_all"] if r and fr in r.get("samples", {}) else None)
        ii["moving " + fr] = vals
    rec["Y5_ii"] = ii
    rec["records"] = [J[("Y2", "45deg_m3s0.25_hf_U")]] + [J[("Y7", k)] for r, k, _ in jobs() if r == "Y7"]
    reading = R3.read(rec, planned_y1=8, y5_ii_need=2)
    y4_word, _ = R3.y4(rec["Y4"])
    controls = {"Y1": y1_control(y1["runs"]), "Y4_tool_returns_MISSING": y4_word == "MISSING",
                "Y5": "not read (beta: the time-order rows, F's record on PR #421)"}
    all_runs = rec["Y2_0"] + [y2s, y3s] + list(y4.values())[:1] + y4["perturbed"] + y4["tolerance"] + y5 + \
        rec["records"]
    def subs(r):
        if r is None:
            return [None]
        if not r.get("seeded"):
            return [r]
        out = [r.get(k) for k in ("U", "S0", "Ut", "S0t") if k in r]
        for a in r.get("attempts", []):
            out += [a.get(k) for k in ("S1", "S2") if k in a]
        return out
    normal = [x is not None and x.get("status") == "DONE" for r in all_runs for x in subs(r)]
    return {"reading": reading, "controls": controls, "runs_present": sum(r is not None for r in all_runs),
            "runs_normal": bool(all(normal)), "Y2_seed_state": rec["Y2_seed"], "Y3_seed_state": rec["Y3_seed"],
            "Y5_ii": ii, "Y5_i": [{k: r.get(k) for k in ("key", "status", "mass", "momentum", "div", "cfl_max")}
                                  if r else None for r in y5]}
