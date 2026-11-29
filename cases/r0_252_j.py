"""#252, the 4th edition of the evaluation (approved by the user, #252's body; fixed before the measurement):
J1, J2, J3 and their premise on saved viscous-solve inputs.

  Inputs: the viscous solves' inputs (u = the right-hand side and the first guess, the face mu, the cell rho, dt, the
  boundary conditions) saved at a few steps of 6 set-ups: the 4 of condition 3 (static drop, capillary wave, rising
  bubble [32 x 64], R10 (1000, 55) Poiseuille by force with the interface on a face) and R10 (1000, 1) and (1000, 55)
  with the interface in a cell's centre (N = 16). The trajectories are run with the child average (the default),
  except the R10 cell-centre ones (the child average diverges there): with the minimum. Kept in the record.
  M: the dense matrix of the residual operator (``ViscosityProblem.residual`` of the finest level: its code is
  main's, unchanged by this branch; the residual is F(x) = b - M x - c, affine through the boundary values),
  assembled from unit vectors. x_direct = the direct solution; ||M^-1||_inf from the inverse.
  Each input solved by the multigrid with the child average ("mean") and the minimum ("min") at the tolerances 1e-8,
  1e-9, 1e-10: the internal residual (MGStats.resa), the independent residual ||F(x)||_inf, d = ||x - x_direct||_inf,
  the cycles and the limit.
  Premise: on the same x, the finest residual of the two problems ("mean", "min") is bit-identical, and so are the
  right-hand sides and the finest rho / mu.
  J1: min, every input, tol 1e-10: ||r||_inf <= 2 tol (d recorded with 2 ||M^-1|| tol).
  J2: min, every input and tolerance: stopped before the limit and ||r||_inf <= 2 tol.
  J3: where mean "reached" (independent ||r||_inf <= 2 tol): |x_mean - x_min|_inf <= ||M^-1|| (2 tol + 2 tol); the
      inputs where it did not reach are counted ("can not be compared").
  Rounding level: d <= 1e-13 ||x_direct||_inf.

    python -m cases.r0_252_j        # docs/figures/r0_252_j.json
"""

from __future__ import annotations

import json
import os
import time

import numpy as np

TOLS = (1e-8, 1e-9, 1e-10)


def capture(setup):
    """Run a set-up of cases.r0_252 with the viscous solves' inputs copied at the given steps."""
    import cases.r0_252 as R
    from basilisk_cupy import FaceField
    from basilisk_cupy.time import basilisk_centered as bcm

    name, fn, kw, steps, mode = setup
    saved = []
    orig = bcm.viscosity
    count = {"n": 0}

    def grab(u, mu, rho, dt, **k):
        count["n"] += 1
        if count["n"] in steps:
            saved.append({"call": count["n"], "u": u.copy(),
                          "mu": FaceField(u.grid, [np.array(c, copy=True) for c in mu.components], "mu"),
                          "rho": np.array(rho, copy=True), "dt": float(dt)})
        return orig(u, mu, rho, dt, **k)

    bcm.viscosity = grab
    try:
        getattr(R, fn)(mode=mode, **kw)
    finally:
        bcm.viscosity = orig
    return saved


def _flat(v):
    return np.concatenate([np.asarray(c.interior).ravel() for c in v.components])


def analyse(inp):
    from basilisk_cupy.linear.viscosity import ViscosityProblem, viscosity

    u0, mu, rho, dt = inp["u"], inp["mu"], inp["rho"], inp["dt"]
    b = [np.asarray(c.interior).copy() for c in u0.components]
    shape = b[0].shape
    m = int(np.prod(shape))
    d_ = len(b)
    pm = ViscosityProblem(u0.copy(), mu, rho, dt, rho_coarsening="mean")
    pn = ViscosityProblem(u0.copy(), mu, rho, dt, rho_coarsening="min")
    w = u0.copy()

    def F(x, prob=pm):
        for i, c in enumerate(w.components):
            c.interior = x[i * m:(i + 1) * m].reshape(shape)
        w.fill_ghosts()
        res = [np.zeros(shape) for _ in range(d_)]
        prob.residual(list(w), b, res)
        return np.concatenate([r.ravel() for r in res])

    # premise: the finest residual of both problems on the same x, the right-hand side, the finest rho / mu
    rng = np.random.default_rng(0)
    xr = rng.standard_normal(d_ * m)
    premise = {"residual_bit_identical": bool(np.array_equal(F(xr, pm), F(xr, pn))),
               "finest_rho_identical": bool(np.array_equal(np.asarray(pm.rho[-1]), np.asarray(pn.rho[-1]))),
               "finest_mu_identical": all(np.array_equal(a, c) for a, c in zip(pm.mu[-1], pn.mu[-1]))}
    t0 = time.time()
    f0 = F(np.zeros(d_ * m))
    M = np.empty((d_ * m, d_ * m))
    for k in range(d_ * m):
        e = np.zeros(d_ * m)
        e[k] = 1.0
        M[:, k] = f0 - F(e)                          # F(x) = f0 - M x
    xd = np.linalg.solve(M, f0)
    Minv_inf = float(np.abs(np.linalg.inv(M)).sum(axis=1).max())
    out = {"n_unknowns": d_ * m, "dt": dt, "Minv_inf": Minv_inf, "x_direct_inf": float(np.abs(xd).max()),
           "direct_residual": float(np.abs(f0 - M @ xd).max()), "assembly_seconds": time.time() - t0,
           "premise": premise, "solves": {}}
    xs = {}
    for mode in ("mean", "min"):
        for tol in TOLS:
            v = u0.copy()
            st = viscosity(v, mu, rho, dt, tolerance=tol, rho_coarsening=mode)
            x = _flat(v)
            r = float(np.abs(f0 - M @ x).max())
            out["solves"]["%s|%g" % (mode, tol)] = {
                "cycles": st.i, "at_limit": st.i >= 100, "internal_residual": float(st.resa), "independent_residual": r,
                "internal_minus_independent": float(st.resa) - r, "d": float(np.abs(x - xd).max()),
                "rounding": bool(np.abs(x - xd).max() <= 1e-13 * np.abs(xd).max()) if np.isfinite(x).all() else False}
            xs[(mode, tol)] = x
    J = {}
    J["J1"] = out["solves"]["min|1e-10"]["independent_residual"] <= 2e-10
    J["J2"] = all(not out["solves"]["min|%g" % t]["at_limit"] and out["solves"]["min|%g" % t]["independent_residual"]
                  <= 2 * t for t in TOLS)
    j3 = {}
    for t in TOLS:
        s = out["solves"]["mean|%g" % t]
        if not (np.isfinite(s["independent_residual"]) and s["independent_residual"] <= 2 * t):
            j3["%g" % t] = "can not be compared (mean did not reach)"
            continue
        diff = float(np.abs(xs[("mean", t)] - xs[("min", t)]).max())
        j3["%g" % t] = {"diff": diff, "bound": Minv_inf * 4 * t, "ok": diff <= Minv_inf * 4 * t}
    J["J3"] = j3
    out["J"] = J
    return out


SETUPS = (
    ("static_drop", "static_drop", {}, (2, 10, 30, 60), "mean"),
    ("capwave", "capwave", {}, (2, 50, 100, 150), "mean"),
    ("bubble", "bubble", {}, (2, 10, 20, 36), "mean"),
    ("R10 (1000,55) poiseuille force face N32", "layers",
     dict(kind="poiseuille", drive="force", ratio=(1000.0, 55.0), position="face", n=32), (2, 5, 10, 15), "mean"),
    ("R10 (1000,1) poiseuille force centre N16", "layers",
     dict(kind="poiseuille", drive="force", ratio=(1000.0, 1.0), position="centre", n=16), (1, 2, 3, 9), "min"),
    ("R10 (1000,55) poiseuille force centre N16", "layers",
     dict(kind="poiseuille", drive="force", ratio=(1000.0, 55.0), position="centre", n=16), (2, 3, 5, 9), "min"),
)


def job(setup):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import warnings

    warnings.filterwarnings("ignore")
    res = []
    for inp in capture(setup):
        a = analyse(inp)
        a.update({"setup": setup[0], "call": inp["call"], "trajectory": setup[4]})
        res.append(a)
        print(setup[0], inp["call"], "J1", a["J"]["J1"], "J2", a["J"]["J2"], "J3", a["J"]["J3"], "premise",
              a["premise"], "Minv %.3g" % a["Minv_inf"], flush=True)
    return res


def main():
    import multiprocessing as mp

    out = []
    with mp.get_context("spawn").Pool(6) as pool:
        for r in pool.imap_unordered(job, SETUPS):
            out += r
            with open(os.path.join("docs", "figures", "r0_252_j.json"), "w") as fh:
                json.dump(out, fh, indent=1, default=float)


if __name__ == "__main__":
    main()
