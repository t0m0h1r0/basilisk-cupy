"""#240 V1-1b / V1-2b / V1-4b (design/240 section 16.4, 2nd edition, PR #278; fixed before the measurement): the time
error separated from the space error by the same physical time's field differences on the same grid, with dt FIXED.

  dt     DT = CFL / (2 N) on every grid (the box of V1-4b: CFL / (4 N), its speeds reach ~3.4) (so N's CFL 0.25 / 0.125 and 2N's CFL 0.5 / 0.25 share their dt; the largest
         speed of the flows is <= 1.9, so the advective CFL stays <= 0.475: the CFL limit never acts; the sample times
         0.125, 0.25, 0.5 (V1-4b: 0.5, 1) are whole numbers of steps). The steps' dt is recorded.
  fields the velocity at every sample time saved (``docs/figures/r0t_v1_b_fields/<key>.npz``).
  S1     cases.r0t_s1 (P, T, C1, C2; PC-1 + Anderson 5, inner 1e-3), the body force at each stage's end time.
  V1-1b  mix, nu = 0.01, 0.05 and tg, nu = 0 (record), N = 64, 128, 256, CFL 0.5, 0.25, 0.125.
  V1-2b  mix, the six nu of V1-2, N = 128 at CFL 0.5, 0.25, 0.125, 0.0625 and N = 64 at CFL 0.25, 0.125, 0.0625, 0.03125.
  V1-4b  the wall-bounded box (cases.r0_box_exact), nu = 0.05, 0.18, N = 64 at CFL 0.5 .. 0.0625, N = 128 at 0.5 .. 0.125.
Every run recorded (cases.r0t_v0_record: separate solves, costs, R_p, unconverged solves).

    python -m cases.r0t_v1_b V1-1b | V1-2b | V1-4b      # docs/figures/r0t_v1_b_<which>.json (+ fields)
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # before numpy (the workers too)
    os.environ.setdefault(_v, "1")

import json
import math
import sys
import time

import numpy as np

FIELDS = os.path.join("docs", "figures", "r0t_v1_b_fields")


def _key(kw):
    return "|".join("%s=%s" % (k, kw[k]) for k in sorted(kw))


def run(case, nu, n, cfl, t_ends, omega=3.0, tol_scale=1.0):
    """``omega`` (box): the manufactured solution's time frequency (design/240 17.3, V1-4c). ``tol_scale``: the
    solvers' tolerances (pressure, viscous, the coupled iteration; 1e-10) times this (17.2, V1-2c c3)."""
    import warnings

    warnings.filterwarnings("ignore")
    from basilisk_cupy import CartesianGrid
    from basilisk_cupy.boundary import Dirichlet
    from basilisk_cupy.time.basilisk_centered import CenteredNS
    from basilisk_cupy.time.stepping import Clock
    from cases.r0t_s1 import GAMMA, S1
    from cases.r0t_v0_record import recorded, usable

    import cases.r0_box_exact as box_mod

    box_mod.OMEGA = float(omega)                             # this worker's run only
    h = 1.0 / n
    # box (E-6): speeds up to ~3.4 -> CFL / (4 N) keeps it <= 0.5; E-7's speed reaches ~5.4 (advective_cfl_max is
    # recorded: PR #397 C's minor 2)
    dt = cfl / ((4.0 if case.startswith("box") else 2.0) * n)
    t0 = time.time()
    with recorded(every_step=False) as rec:
        g = CartesianGrid((n, n), ghosts=2)
        tol = 1e-10 * tol_scale
        common = dict(tolerance=tol, coupled_iterations=3000, coupled_tolerance=tol, coupled_criterion="residual",
                      coupled_anderson=5, coupled_on_failure="ignore")
        stage_time = {"t": 0.0}
        if case.startswith("box"):
            # design/319 15 (V-1b): "box7" E-7 with the force at the face centres (point values), "box7f" with the
            # face averages of the force (15.3); "box" E-6 as before
            if case.startswith("box7"):
                from cases.r0_box_e7 import cell_averages, force, force_face_avg
            else:
                from cases.r0_box_exact import cell_averages, force

            walls = {w: 0.0 for w in ("left", "right", "bottom", "top")}
            ns = CenteredNS(g, periodic=(), uf_normal=walls, tangential={w: Dirichlet(0.0) for w in walls}, mu=nu,
                            **common)
            u0, v0 = cell_averages(n, 0.0)
            xf, xc = np.arange(n + 1) * h, (np.arange(n) + 0.5) * h
            Xx, Yx = np.meshgrid(xf, xc, indexing="ij")
            Xy, Yy = np.meshgrid(xc, xf, indexing="ij")

            def fx(tm):
                if case == "box7f":
                    return force_face_avg(n, tm, nu)
                return force(Xx, Yx, tm, nu)[0], force(Xy, Yy, tm, nu)[1]

            exact = lambda t: cell_averages(n, t)                   # noqa: E731
        else:
            from cases.r0p1_unsteady_viscous import BOOST, exact_cells, mix

            ns = CenteredNS(g, periodic=(0, 1), mu=(nu if nu > 0 else None), **common)
            u0, v0 = exact_cells(case, n, 0.0, nu, BOOST)
            fx = None
            if case == "mix":
                _, _, _, fax, fay = mix(nu, BOOST)
                Xx, Yx = np.meshgrid(np.arange(n + 1) * h, (np.arange(n) + 0.5) * h, indexing="ij")
                Xy, Yy = np.meshgrid((np.arange(n) + 0.5) * h, np.arange(n + 1) * h, indexing="ij")

                def fx(tm):
                    return fax(Xx, Yx, tm), fay(Xy, Yy, tm)

            exact = lambda t: exact_cells(case, n, t, nu, BOOST)    # noqa: E731
        if fx is not None:
            ns.a_is_constant = False

            def accel(sv):
                a0, a1 = fx(stage_time["t"])
                sv.a[0] = sv.a[0] + a0
                sv.a[1] = sv.a[1] + a1

            ns.on("acceleration", accel)
        ns.u[0].interior, ns.u[1].interior = u0, v0
        s = S1(ns, pc1=nu > 0, inner_rtol=1e-3, rec=rec)
        orig = s._stage
        k = {"i": 0}

        def stage(rhs, tau, _o=orig):
            stage_time["t"] = ns.clock.t + (0.5, GAMMA, 1.0)[k["i"]] * dt
            k["i"] += 1
            return _o(rhs, tau)

        s._stage = stage
        s.start()
        ns.clock = Clock()
        saved, errs, umax, steps = {}, [], 0.0, 0
        for te in t_ends:
            nsteps = int(round(te / dt))
            while steps < nsteps:
                k["i"] = 0
                s.step(dt)
                steps += 1
                umax = max(umax, max(float(np.abs(np.asarray(c.interior)).max()) for c in ns.u.components))
            ns.clock.t = steps * dt
            u = np.stack([np.asarray(c.interior).copy() for c in ns.u.components])
            saved["t%g" % te] = u
            ue, ve = exact(te)
            e = np.hypot(u[0] - ue, u[1] - ve)
            errs.append({"t": te, "max": float(e.max()), "L2": float(np.sqrt((e * e).mean())), "steps": steps})
        face, cell = ns.divergence_residuals()
    return {"case": case, "nu": nu, "n": n, "cfl": cfl, "dt": dt, "t_ends": list(t_ends), "errors": errs,
            "omega": omega, "tolerance": tol,
            "advective_cfl_max": umax * dt / h, "usable": usable(rec), "solves": rec["solves"], "R_p_end": cell,
            "pc1_inner_mean": float(np.mean(rec["pc1_inner"])) if rec["pc1_inner"] else None,
            "seconds": time.time() - t0, "fields": saved}


def jobs(which):
    if which == "V1-1b":
        J = [dict(case="mix", nu=nu, n=n, cfl=c) for nu in (0.01, 0.05) for n in (256, 128, 64) for c in (0.5, 0.25, 0.125)]
        J += [dict(case="tg", nu=0.0, n=n, cfl=c) for n in (256, 128, 64) for c in (0.5, 0.25, 0.125)]
        te = (0.125, 0.25, 0.5)
    elif which == "V1-2b":
        from cases.r0t_v1_2 import KAPPAS, nu_of

        J = [dict(case="mix", nu=nu_of(k), n=128, cfl=c) for k in KAPPAS for c in (0.5, 0.25, 0.125, 0.0625)]
        J += [dict(case="mix", nu=nu_of(k), n=64, cfl=c) for k in KAPPAS for c in (0.25, 0.125, 0.0625, 0.03125)]
        te = (0.125, 0.25, 0.5)
    elif which == "V1-2c":                    # design/240 17.2: c2 (N = 32) and c3 (the tolerances / 100)
        from cases.r0t_v1_2 import nu_of

        J = [dict(case="mix", nu=nu_of(k), n=32, cfl=c) for k in (6.0, 60.0) for c in (0.125, 0.0625, 0.03125, 0.015625)]
        J += [dict(case="mix", nu=nu_of(6.0), n=64, cfl=c, tol_scale=0.01) for c in (0.125, 0.0625, 0.03125)]
        J += [dict(case="mix", nu=nu_of(60.0), n=64, cfl=c, tol_scale=0.01) for c in (0.25, 0.125, 0.0625)]
        te = (0.125, 0.25, 0.5)
    elif which == "V1-2c-retry":              # 17.2: c3 again at 1/10 when 1/100 leaves unconverged solves
        from cases.r0t_v1_2 import nu_of

        J = [dict(case="mix", nu=nu_of(6.0), n=64, cfl=c, tol_scale=0.1) for c in (0.125, 0.0625, 0.03125)]
        J += [dict(case="mix", nu=nu_of(60.0), n=64, cfl=c, tol_scale=0.1) for c in (0.25, 0.125, 0.0625)]
        te = (0.125, 0.25, 0.5)
    elif which == "V1-4c":                    # design/240 17.3 d2: omega = 12, 48 (and 3 at N = 32)
        J = [dict(case="box", nu=nu, n=n, cfl=c, omega=w) for w in (12.0, 48.0) for nu in (0.05, 0.18)
             for n, cs in ((32, (0.25, 0.125, 0.0625, 0.03125)), (64, (0.5, 0.25, 0.125, 0.0625)),
                           (128, (0.5, 0.25, 0.125))) for c in cs]
        J += [dict(case="box", nu=nu, n=32, cfl=c) for nu in (0.05, 0.18) for c in (0.25, 0.125, 0.0625, 0.03125)]
        te = (0.5, 1.0)
    elif which == "V1b-C1":                   # design/319 15.4 C1: E-7, the force 2 ways, dt 1/1024 .. 1/8192
        J = [dict(case=case, nu=nu, n=n, cfl=4.0 * n * dt) for case in ("box7", "box7f") for nu in (0.05, 0.18)
             for n in (32, 64, 128) for dt in (1 / 1024, 1 / 2048, 1 / 4096, 1 / 8192)]
        te = (0.5, 1.0)
    else:
        J = [dict(case="box", nu=nu, n=64, cfl=c) for nu in (0.05, 0.18) for c in (0.5, 0.25, 0.125, 0.0625)]
        J += [dict(case="box", nu=nu, n=128, cfl=c) for nu in (0.05, 0.18) for c in (0.5, 0.25, 0.125)]
        te = (0.5, 1.0)
    return [dict(j, t_ends=te) for j in sorted(J, key=lambda j: -j["n"] ** 2 / j["cfl"])]


def _job(kw):
    try:
        r = run(**kw)
    except Exception as exc:  # noqa: BLE001
        import traceback

        # PR #397 E's important 1: a failed run keeps its key (recorded, not run again silently on a restart)
        return dict(kw, key=_key({k: v for k, v in kw.items() if k != "t_ends"}), error=repr(exc)[:300],
                    traceback=traceback.format_exc()[-1500:], commit=_commit())
    os.makedirs(FIELDS, exist_ok=True)
    key = _key({k: v for k, v in kw.items() if k != "t_ends"})
    r["commit"] = _commit()                                   # PR #397 E's minor 2: the version of every run
    np.savez_compressed(os.path.join(FIELDS, key.replace("|", "_").replace("=", "-") + ".npz"), **r.pop("fields"))
    r["key"] = key
    return r


def _commit():
    """The version the run started from (PR #397 E's minor: main fixes it once, before any run)."""
    import subprocess

    if os.environ.get("R0T_V1_B_COMMIT"):
        return os.environ["R0T_V1_B_COMMIT"]
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or None
    except OSError:
        return None


def main():
    import multiprocessing as mp

    which = sys.argv[1] if len(sys.argv) > 1 else "V1-1b"
    os.environ["R0T_V1_B_COMMIT"] = _commit() or ""            # the workers (spawned after this) inherit it
    path = os.path.join("docs", "figures", "r0t_v1_b_%s.json" % which)
    done = {r["key"]: r for r in json.load(open(path)) if "key" in r} if os.path.exists(path) else {}
    todo = [kw for kw in jobs(which) if _key({k: v for k, v in kw.items() if k != "t_ends"}) not in done]
    with mp.get_context("spawn").Pool(int(os.environ.get("NP", "8"))) as pool:
        for r in pool.imap_unordered(_job, todo):
            done[r["key"]] = r                         # PR #397 E's important 1: failures kept (with their key)
            with open(path + ".tmp", "w") as fh:
                json.dump(list(done.values()), fh, default=float)
            os.replace(path + ".tmp", path)
            print(r.get("key"), r.get("error") or ["%.3e" % e["max"] for e in r["errors"]], "cfl_adv %.3f" %
                  r.get("advective_cfl_max", 0), "usable", r.get("usable"), "%.0fs" % r.get("seconds", 0), flush=True)


if __name__ == "__main__":
    main()
