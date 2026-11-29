"""#252: the viscous multigrid's coarse density (``CenteredNS.viscous_rho_coarsening``, ``linear.viscosity``): the
pass conditions of the issue (fixed before the measurement; F, 2026-11-29).

  pre   restriction / prolongation / residual checked once before the fix: (i) one phase (rho = 1, mu = 1) at the
        step-2 dt of R10's diverging set-up: the cycle's error amplification (the iteration matrix's spectral radius,
        as audit/i252/iteration.py); (ii) the residual operator and the smoother solve the same equations (many
        finest-level sweeps drive the residual to round-off); (iii) restriction of a constant, prolongation of a
        linear field.
  C1    R10 (1000, 1), the interface on a face / in a cell's centre / 0.3 h off a face, N = 16, 32, 64, the three
        kinds (Couette, Poiseuille by acceleration, Poiseuille by force), to t = 0.07 (past R10's last sample at
        mu1 = 1): every viscous solve converges to the tolerance below the iteration limit.
  C2    at N = 16, 32, the multigrid solution of step 2 and of the last step equals the direct solution of the same
        coefficients and right-hand side: max |u_mg - u_direct| <= 1e-9 (the solve's tolerance is 1e-10 on the
        residual of u - dt / rho div(2 mu D u) = b; the operator's eigenvalues have real parts >= 1, audit #252).
  C3    with the option on: R10 (1000, 55) (3 positions), (1000, 1) on a face, a static drop, a capillary wave and the
        rising bubble (small grids): max |u - u_mean| <= 2 S tol (S steps, each solve within tol), and the viscous
        iterations summed over the run not above the mean's (worse: recorded, back to F).

  Predictions (written before C1 / C3 were run): the mean diverges in a cell's centre and 0.3 h off a face (C's
  N = 16, 32) and converges on a face; the harmonic mean and the minimum meet C1 and C2 everywhere (one cycle's
  amplification at N = 16, step 2: mean 41.6, harmonic 0.37, minimum 0.11, one phase 0.039, from ``pre``) and C3
  (the converged solution does not depend on the coarse levels).

    python -m cases.r0_252 pre | C1 | C3      # docs/figures/r0_252_<which>.json
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import sys
import time

import numpy as np

MODES = ("mean", "harmonic", "min")
LAST = {}            # the last step's velocity and tolerance (cases that do not return their solver)
T_END = 0.07
SPEED_CAP = 1e6


@contextlib.contextmanager
def recording(mode, rec, direct_steps=(), visc_scale=1.0):
    """``CenteredNS.viscous_rho_coarsening = mode``; per step the viscous solve's statistics (and at ``direct_steps``
    the direct solution of the same system) appended to ``rec``."""
    from basilisk_cupy.backend import to_numpy
    from basilisk_cupy.time import basilisk_centered as bcm

    orig_visc, orig_step = bcm.viscosity, bcm.CenteredNS.step
    old_mode = bcm.CenteredNS.viscous_rho_coarsening
    state = {"step": 0, "direct": None}

    def viscosity(u, mu, rho, dt, **kw):
        want = state["step"] + 1 in direct_steps
        if want:
            before = u.copy()
            b = [c.interior.copy() for c in u]
        if visc_scale != 1.0:                           # the spread check: only the viscous solve's tolerance
            kw = dict(kw, tolerance=kw["tolerance"] * visc_scale)
        st = orig_visc(u, mu, rho, dt, **kw)
        if want:
            x = direct_solution(before, b, mu, rho, dt)
            got = np.stack([to_numpy(c.interior) for c in u])
            state["direct"] = {"max_diff": float(np.abs(got - x).max()), "max_u": float(np.abs(x).max())}
        state["stats"] = (st.i, st.resb, st.resa, st.nrelax)
        return st

    def step(self, *a, **k):
        state["stats"], state["direct"] = None, None
        r = orig_step(self, *a, **k)
        state["step"] += 1
        i, resb, resa, nrelax = state["stats"] or (None, None, None, None)
        umax = max(float(np.abs(to_numpy(c.interior)).max()) for c in self.u.components)
        rec.append({"step": state["step"], "t": float(self.clock.t), "dt": float(self.clock.dt), "cycles": i,
                    "resb": resb, "resa": resa, "nrelax": nrelax, "umax": umax, "direct": state["direct"]})
        self._last_u = LAST["u"] = np.stack([to_numpy(c.interior).copy() for c in self.u.components])
        LAST["tolerance"] = self.tolerance
        return r

    bcm.viscosity, bcm.CenteredNS.step = viscosity, step
    bcm.CenteredNS.viscous_rho_coarsening = mode
    try:
        yield
    finally:
        bcm.viscosity, bcm.CenteredNS.step = orig_visc, orig_step
        bcm.CenteredNS.viscous_rho_coarsening = old_mode


def direct_solution(u, b, mu, rho, dt):
    """The solution of the residual's equations (``ViscosityProblem.residual`` = 0, with ``u``'s boundary conditions)
    by a dense direct solve: F(a) = residual(a) is affine; its matrix from unit vectors (audit/i252)."""
    from basilisk_cupy.linear.viscosity import ViscosityProblem

    v = u.copy()
    pr = ViscosityProblem(v, mu, rho, dt)
    n = v[0].interior.shape
    m = int(np.prod(n))
    d = len(v.components)

    def F(x):
        for i, c in enumerate(v.components):
            c.interior = x[i * m:(i + 1) * m].reshape(n)
        v.fill_ghosts()
        res = [np.zeros(n) for _ in range(d)]
        pr.residual(list(v), b, res)
        return np.concatenate([r.ravel() for r in res])

    f0 = F(np.zeros(d * m))
    A = np.zeros((d * m, d * m))
    for k in range(d * m):
        e = np.zeros(d * m)
        e[k] = 1.0
        A[:, k] = F(e) - f0
    x = np.linalg.solve(A, -f0)
    return x.reshape((d,) + n)


# --- R10's set-up (cases/r0_eval.layers of PR #235, without the exact solution) ---------------------------------------
def layers(kind="poiseuille", drive="force", ratio=(1000.0, 1.0), position="centre", n=16, mode="mean", mu1=1.0,
           t_end=T_END, tolerance=1e-10, direct_steps=(), backend="numpy", visc_scale=1.0):
    import warnings

    warnings.filterwarnings("ignore")
    from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
    from basilisk_cupy.boundary import Dirichlet, Neumann, Periodic
    from basilisk_cupy.interface.two_phase import TwoPhase
    from basilisk_cupy.time.basilisk_centered import CenteredNS

    h = 1.0 / n
    yi = 0.5 + {"face": 0.0, "centre": 0.5, "0.3h": 0.3}[position] * h
    rho, mu = (1.0, 1.0 / ratio[0]), (mu1, mu1 / ratio[1])
    rec = []
    t0 = time.time()
    with recording(mode, rec, direct_steps, visc_scale=visc_scale):
        grid = CartesianGrid((n, n), backend=backend)
        ub, ut = (-0.5, 0.5) if kind == "couette" else (0.0, 0.0)
        ns = CenteredNS(grid, periodic=(0,), uf_normal={"bottom": 0.0, "top": 0.0},
                        tangential={"bottom": Dirichlet(ub), "top": Dirichlet(ut)}, tolerance=tolerance, mu=mu[0])
        ns.DT = 0.5 * h
        bc = BoundaryConditions()
        for side in (0, 1):
            bc.set((0, side), Periodic())
            bc.set((1, side), Neumann(0.0))
        f0 = np.tile(np.clip((yi - np.arange(n) * h) / h, 0.0, 1.0), (n, 1))
        TwoPhase(ns, CellField.from_interior(grid, grid.xp.asarray(f0), bc), rho1=rho[0], rho2=rho[1], mu1=mu[0],
                 mu2=mu[1], conserving=True)
        if kind == "poiseuille":
            ns.a_is_constant = False

            def force(s):
                s.a[0] = s.a[0] + (1.0 if drive == "accel" else s.alpha[0])

            ns.on("acceleration", force)
        ns.start(events=[t_end])
        diverged = None
        while ns.clock.t < t_end - 1e-12:
            ns.step()
            u = rec[-1]["umax"]
            if not math.isfinite(u) or u > SPEED_CAP:
                diverged = rec[-1]["step"]
                break
    return {"case": "layers", "kind": kind, "drive": drive, "ratio": list(ratio), "position": position, "n": n,
            "mode": mode, "backend": backend, "tolerance": tolerance, "diverged_at": diverged,
            "seconds": time.time() - t0, **_summary(rec, tolerance), "u": ns._last_u.tolist()}


def _summary(rec, tol):
    from basilisk_cupy.linear.multigrid import NITERMAX

    cyc = [r["cycles"] for r in rec if r["cycles"] is not None]
    bad = [r["step"] for r in rec if r["cycles"] is not None and (r["cycles"] >= NITERMAX or r["resa"] > tol)]
    return {"steps": len(rec), "cycles_total": int(sum(cyc)), "cycles_max": max(cyc) if cyc else None,
            "not_converged_steps": bad, "resa_max": max((r["resa"] for r in rec if r["resa"] is not None),
                                                        default=None),
            "direct": [dict(step=r["step"], **r["direct"]) for r in rec if r["direct"]], "per_step": rec}


# --- C3's other cases (small grids), the final velocity kept ---------------------------------------------------------
def static_drop(mode, n=32, visc_scale=1.0, steps=60):
    """A static drop (periodic, R = 0.2, sigma 1, rho 1 / 1e-3, mu 1e-2 / (1e-2 / 55)), off-centre."""
    import warnings

    warnings.filterwarnings("ignore")
    from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
    from basilisk_cupy.interface.fractions import fraction
    from basilisk_cupy.interface.two_phase import TwoPhase
    from basilisk_cupy.time.basilisk_centered import CenteredNS

    rec = []
    with recording(mode, rec, visc_scale=visc_scale):
        g = CartesianGrid((n, n))
        ns = CenteredNS(g, periodic=(0, 1), tolerance=1e-10, mu=1e-2)
        c = (0.5 + 0.3 / n, 0.5 + 0.2 / n)
        f = fraction(g, lambda x, y: 0.2 ** 2 - (x - c[0]) ** 2 - (y - c[1]) ** 2, refine=4)
        tp = TwoPhase(ns, CellField.from_interior(g, f, BoundaryConditions.periodic(2)), rho1=1.0, rho2=1e-3,
                      mu1=1e-2, mu2=1e-2 / 55, conserving=True, conserving_consistent=True, conserving_slope_limit=3.0)
        tp.add_surface_tension(1.0)
        ns.start()
        for _ in range(steps):
            ns.step()
    return {"case": "static_drop", "mode": mode, "n": n, "tolerance": 1e-10, **_summary(rec, 1e-10),
            "u": ns._last_u.tolist()}


def capwave(mode, n=32, visc_scale=1.0, steps=150):
    """A small capillary wave: x periodic, slip walls, y = 1/2 + 0.01 cos(2 pi x), sigma 1, rho 1 / 1e-3,
    mu 1e-2 / (1e-2 / 55)."""
    import warnings

    warnings.filterwarnings("ignore")
    from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
    from basilisk_cupy.boundary import Neumann, Periodic
    from basilisk_cupy.interface.fractions import fraction
    from basilisk_cupy.interface.two_phase import TwoPhase
    from basilisk_cupy.time.basilisk_centered import CenteredNS

    rec = []
    with recording(mode, rec, visc_scale=visc_scale):
        g = CartesianGrid((n, n))
        ns = CenteredNS(g, periodic=(0,), uf_normal={"bottom": 0.0, "top": 0.0}, tolerance=1e-10, mu=1e-2)
        bc = BoundaryConditions()
        for side in (0, 1):
            bc.set((0, side), Periodic())
            bc.set((1, side), Neumann(0.0))
        f = fraction(g, lambda x, y: 0.5 + 0.01 * np.cos(2 * np.pi * x) - y, refine=4)
        tp = TwoPhase(ns, CellField.from_interior(g, f, bc), rho1=1.0, rho2=1e-3, mu1=1e-2, mu2=1e-2 / 55,
                      conserving=True, conserving_consistent=True, conserving_slope_limit=3.0)
        tp.add_surface_tension(1.0)
        ns.start()
        for _ in range(steps):
            ns.step()
    return {"case": "capwave", "mode": mode, "n": n, "tolerance": 1e-10, **_summary(rec, 1e-10),
            "u": ns._last_u.tolist()}


def bubble(mode, n=32, T=0.3, visc_scale=1.0):
    """Hysing's rising bubble, case 2 (cases.r0_parts.bubble), to t = 0.3."""
    from cases.r0_parts import bubble as run

    rec = []
    with recording(mode, rec, visc_scale=visc_scale):
        out = run(case=2, n=n, T=T)
    tol = LAST["tolerance"]                              # cases.r0_parts.bubble's own (1e-6)
    return {"case": "bubble", "mode": mode, "n": n, "tolerance": tol, "failed": out.get("failed"),
            **_summary(rec, tol), "u": LAST["u"].tolist()}


# --- pre: the transfer operators and the residual ----------------------------------------------------------------------
def pre():
    import warnings

    warnings.filterwarnings("ignore")
    from basilisk_cupy import CartesianGrid, CellField, BoundaryConditions, FaceField
    from basilisk_cupy.linear.multigrid import mg_cycle, prolong_bilinear, restrict_cell
    from basilisk_cupy.linear.viscosity import ViscosityProblem
    from basilisk_cupy.time import basilisk_centered as bcm

    out = {}
    # (iii) restriction of a constant, prolongation of a linear field (interior, periodic x)
    g = CartesianGrid((16, 16))
    out["restrict_constant"] = float(np.abs(restrict_cell(np.full((16, 16), 3.7)) - 3.7).max())
    gc = CartesianGrid((8, 8))
    xc, yc = gc.meshgrid()
    lin = CellField.from_interior(gc, 0.3 + 0.7 * np.asarray(yc), BoundaryConditions.periodic(2))
    lin.fill_ghosts()
    pf = np.asarray(prolong_bilinear(lin))
    xf, yf = g.meshgrid()
    exact = 0.3 + 0.7 * np.asarray(yf)
    out["prolong_linear_inner"] = float(np.abs(pf - exact)[:, 2:-2].max())
    # capture step 2's system of R10's diverging set-up (the mean)
    cap = []
    orig = bcm.viscosity

    def grab(u, mu, rho, dt, **kw):
        cap.append((u.copy(), FaceField(u.grid, [np.array(c, copy=True) for c in mu.components], "mu"),
                    np.array(rho, copy=True), dt, [c.interior.copy() for c in u]))
        return orig(u, mu, rho, dt, **kw)

    bcm.viscosity = grab
    try:
        layers(n=16, t_end=0.0063)
    finally:
        bcm.viscosity = orig
    u, mu, rho, dt, b = cap[1]
    # (i) one phase at the same dt: the cycle's amplification; (ii) the smoother converges the residual's equations
    out["one phase"] = {"cycle_radius": _cycle_radius(u, mu, np.ones_like(rho), dt)}
    for mode in MODES:
        out["two phases (%s)" % mode] = {"cycle_radius": _cycle_radius(u, mu, rho, dt, mode=mode)}
    pr = ViscosityProblem(u.copy(), mu, rho, dt)
    v = u.copy()
    da = [CellField(pr.levels[-1], bc=bc) for bc in pr.correction_bcs]
    res = [np.zeros(c.interior.shape) for c in v]
    r0 = pr.residual(list(v), b, res)
    for c in da:
        c.interior = 0.0 * c.interior
    hist = []
    for k in range(4000):
        for c in da:
            c.fill_ghosts()
        pr.relax(da, res, len(pr.levels) - 1)
        if k % 500 == 499:
            w = u.copy()
            for wc, uc, dc in zip(w.components, u.components, da):
                wc.interior = uc.interior + dc.interior
            w.fill_ghosts()
            tmp = [np.zeros(c.interior.shape) for c in w]
            hist.append(pr.residual(list(w), b, tmp))
    out["smoother_only"] = {"residual_start": r0, "residual_every_500": hist}
    return out


def _cycle_radius(u, mu, rho, dt, nrelax=4, mode="mean"):
    from basilisk_cupy import CellField
    from basilisk_cupy.backend import to_numpy
    from basilisk_cupy.linear.multigrid import mg_cycle
    from basilisk_cupy.linear.viscosity import ViscosityProblem

    v = u.copy()
    pr = ViscosityProblem(v, mu, rho, dt, rho_coarsening=mode)
    levels, bcs = pr.levels, pr.correction_bcs
    n = v[0].interior.shape
    m = int(np.prod(n))
    zero = [np.zeros(n) for _ in v]
    A = np.zeros((2 * m, 2 * m))
    for k in range(2 * m):
        e = np.zeros(2 * m)
        e[k] = 1.0
        for i, c in enumerate(v):
            c.interior = e[i * m:(i + 1) * m].reshape(n)
        v.fill_ghosts()
        res_levels = [None] * len(levels)
        res_levels[-1] = [np.zeros(n) for _ in v]
        da_levels = [[CellField(g, bc=bc) for bc in bcs] for g in levels]
        pr.residual(list(v), zero, res_levels[-1])
        mg_cycle(list(v), res_levels, da_levels, pr, nrelax)
        A[:, k] = np.concatenate([to_numpy(c.interior).ravel() for c in v])
    return float(np.abs(np.linalg.eigvals(A)).max())


# --- the jobs ---------------------------------------------------------------------------------------------------------
KINDS = (("couette", "accel"), ("poiseuille", "accel"), ("poiseuille", "force"))


def c1_jobs():
    J = []
    for mode in MODES:
        for kind, drive in KINDS:
            for pos in ("face", "centre", "0.3h"):
                for n in (64, 32, 16):
                    J.append(("layers", dict(kind=kind, drive=drive, ratio=(1000.0, 1.0), position=pos, n=n,
                                             mode=mode, direct_steps=(2, 9) if n == 16 else ((2,) if n == 32 else ()))))
    return J


def c3_jobs():
    J = []
    for mode in MODES:
        for kind, drive in KINDS:
            for pos in ("face", "centre", "0.3h"):
                J.append(("layers", dict(kind=kind, drive=drive, ratio=(1000.0, 55.0), position=pos, n=32, mode=mode)))
        J += [("static_drop", dict(mode=mode)), ("capwave", dict(mode=mode)), ("bubble", dict(mode=mode))]
    return J


def spread_jobs():
    """After C3 (added when C3 missed its bound, not a new criterion): each mode with only the viscous solve's
    tolerance divided by 10, the sensitivity of the run to the solve's tolerance."""
    J = []
    for mode in MODES:
        J += [("static_drop", dict(mode=mode, visc_scale=0.1)), ("capwave", dict(mode=mode, visc_scale=0.1)),
              ("bubble", dict(mode=mode, visc_scale=0.1))]
        J.append(("layers", dict(kind="poiseuille", drive="force", ratio=(1000.0, 55.0), position="face", n=32,
                                 mode=mode, visc_scale=0.1)))
    return J


def _job(a):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    fn, kw = a
    try:
        out = {"layers": layers, "static_drop": static_drop, "capwave": capwave, "bubble": bubble}[fn](**kw)
        out["visc_scale"] = kw.get("visc_scale", 1.0)
        return out
    except Exception as exc:  # noqa: BLE001
        return dict(kw, case=fn, error=repr(exc)[:300])


def main():
    import multiprocessing as mp

    which = sys.argv[1] if len(sys.argv) > 1 else "pre"
    path = os.path.join("docs", "figures", "r0_252_%s.json" % which.lower())
    if which == "pre":
        out = pre()
        print(json.dumps(out, indent=1, default=float))
        with open(path, "w") as fh:
            json.dump(out, fh, indent=1, default=float)
        return
    J = {"C1": c1_jobs, "C3": c3_jobs, "spread": spread_jobs}[which]()
    res = []
    with mp.get_context("spawn").Pool(int(os.environ.get("NP", "8"))) as pool:
        for r in pool.imap_unordered(_job, J):
            res.append(r)
            print({k: r.get(k) for k in ("case", "kind", "drive", "position", "n", "mode", "steps", "cycles_total",
                                          "cycles_max", "not_converged_steps", "diverged_at", "error")},
                  [d["max_diff"] for d in r.get("direct", [])], flush=True)
            with open(path, "w") as fh:
                json.dump(res, fh, default=float)


if __name__ == "__main__":
    main()
