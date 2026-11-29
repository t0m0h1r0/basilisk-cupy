"""#198 (design/198_poiseuille_aligned.md section 8, 02f9720; fixed before the measurement): the candidate (a2) and the
G1 runs (the stopped interface's amplification), with the time-step limit of 8.8 (G1'), the readings of 8.8 (vii)
and the separate solves' record (cases.r0t_v0_record). The library is unchanged (hooks).

  (a2)  the projection's input face velocity on EVERY face: w = (rho_a - rho_b) / (rho_a + rho_b),
        E = (3 u_h - u_hh) / 2 (the heavy side's two cells' linear extrapolation to the face),
        u_f = (1 - |w|) (u_a + u_b) / 2 + |w| E   (+ dt a_f as the library's uf).  (a): cases.r0_198.candidate_a.
  limit (G1')  dt <= sqrt(Pi_c h / a_max), Pi_c = 0.3, a_max = max |F alpha_f| of the driving force (8.8 (iv)), given
        by the force hook to the stability stage.
  Set-up (cases.r0_198.poiseuille's): x periodic, no-slip walls, rho 1 / 1/ratio, mu = s (1, 1/visc), F = 1 as
  F alpha_f, the interface on the face y = 1/2 + offset h, at rest; the seed s (1 + cos 2 pi 8 x) added to the
  fraction of the row the interface is in (P3 of section 7); optional slivers (a fraction in the next light row).
  Records per step: x-uniformity max(|u - <u>_x|, |v|), the fraction change, the interface face's u_y Fourier
  amplitude (mode 8) and its one-step factor, dt; per run: the 8 intervals' maxima m_k, the solves.
  Readings (8.8 (vii)): absolute: x-uniformity <= 1e-6 and the fraction change <= 1e-6 at every time; the floored g
  (m_k below 1e-9 read as 1e-9; g = max_{2<=j<k<=8} m_k / m_j <= 1.5); sigma = the slope of ln m_k (k = 2..8, no
  floor) against the intervals' centres, per hour of the physical time. The seed-independence test and the table are
  made from two seeds by ``read_pair``.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # before numpy (the workers too)
    os.environ.setdefault(_v, "1")

import json
import math
import time

import numpy as np

M_MODE = 8
PI_C = 0.3


def candidate_a2(ns):
    """Register (a2) ("projection" stage, after the library formed uf = I_f(u) + dt a)."""
    xp = ns.grid.xp

    def a2(s):
        if np.isscalar(s.rho):
            return
        rho = s.rho
        dt = s.clock.dt
        s.u.fill_ghosts()
        n = s.grid.n
        g = s.grid.ghosts
        for ax in range(2):
            d = s.u[ax].data
            r = rho
            if ax in s.periodic:                    # wrap 2 cells each side for the interior faces 0..n
                idx = [slice(g, g + n[k]) for k in range(2)]
                ui = d[tuple(idx)]
                up = xp.concatenate([ui.take(range(n[ax] - 2, n[ax]), axis=ax), ui, ui.take(range(0, 2), axis=ax)],
                                    axis=ax)
                rp = xp.concatenate([r.take(range(n[ax] - 2, n[ax]), axis=ax), r, r.take(range(0, 2), axis=ax)],
                                    axis=ax)
                off = 2
            else:                                   # walls: the ghost cells (1 layer) for aa / bb at the walls' neighbours
                idx = [slice(g, g + n[k]) for k in range(2)]
                idx[ax] = slice(g - 1, g + n[ax] + 1)
                up = d[tuple(idx)]
                rp = xp.concatenate([r.take([0], axis=ax), r, r.take([n[ax] - 1], axis=ax)], axis=ax)
                off = 1

            def sl(k0, k1, arr):
                s_ = [slice(None)] * 2
                s_[ax] = slice(k0, k1)
                return arr[tuple(s_)]

            # faces 1..n-1 (the walls' faces are fixed), periodic: faces 0..n with face n = face 0
            f0, f1 = (0, n[ax] + 1) if ax in s.periodic else (1, n[ax])
            nf = f1 - f0
            ua = sl(off + f0 - 1, off + f0 - 1 + nf, up)
            ub = sl(off + f0, off + f0 + nf, up)
            ra = sl(off + f0 - 1, off + f0 - 1 + nf, rp)
            rb = sl(off + f0, off + f0 + nf, rp)
            uaa = sl(off + f0 - 2, off + f0 - 2 + nf, up)
            ubb = sl(off + f0 + 1, off + f0 + 1 + nf, up)
            w = (ra - rb) / (ra + rb)
            E = xp.where(w >= 0.0, 0.5 * (3.0 * ua - uaa), 0.5 * (3.0 * ub - ubb))
            val = (1.0 - xp.abs(w)) * (ua + ub) / 2.0 + xp.abs(w) * E
            uf = s.uf[ax].copy()
            s_ = [slice(None)] * 2
            s_[ax] = slice(f0, f1)
            uf[tuple(s_)] = val + dt * s.a[ax][tuple(s_)]
            s.uf[ax] = uf
        s._apply_uf_bc(s.uf)

    ns.on("projection", a2, after=True)


def run(mod="base", ratio=1000.0, dtn=0.098, offset=0.0, seed=0.0, sliver=0.0, t_end=8.0, n=32, visc=55.0, s_mu=1.0,
        limit=False, tol=1e-10):
    import warnings

    warnings.filterwarnings("ignore")
    from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
    from basilisk_cupy.boundary import Dirichlet, Neumann, Periodic
    from basilisk_cupy.time.basilisk_centered import CenteredNS
    from cases import r0_parts as P
    from cases.r0_198 import candidate_a
    from cases.r0t_v0_record import recorded, usable

    h = 1.0 / n
    rho, mu = (1.0, 1.0 / ratio), (s_mu, s_mu / visc)
    t0 = time.time()
    with recorded(every_step=False) as rec:
        grid = CartesianGrid((n, n))
        ns = CenteredNS(grid, periodic=(0,), uf_normal={"bottom": 0.0, "top": 0.0},
                        tangential={"bottom": Dirichlet(0.0), "top": Dirichlet(0.0)}, tolerance=tol, mu=s_mu)
        ns.DT = 1e30 if limit else dtn / n
        bc = BoundaryConditions()
        for side in (0, 1):
            bc.set((0, side), Periodic())
            bc.set((1, side), Neumann(0.0))
        yi = 0.5 + offset * h
        f0 = np.tile(np.clip((yi - np.arange(n) * h) / h, 0.0, 1.0), (n, 1))
        xc = (np.arange(n) + 0.5) * h
        j0 = int(yi / h)
        f0[:, j0] += seed * (1.0 + np.cos(2 * math.pi * M_MODE * xc))
        if sliver:
            f0[:, j0 + 1] += sliver
        tp = P.two_phase(ns, CellField.from_interior(grid, f0.copy(), bc), rho, mu, {"tolerance": tol})
        ns.a_is_constant = False
        state = {"amax": None}

        def force(s):
            fa = [1.0 * s.alpha[0], 0.0 * s.alpha[1]]
            s.a[0] = s.a[0] + fa[0]
            state["amax"] = float(np.abs(fa[0]).max())

        ns.on("acceleration", force)

        def limiter(s):                              # G1': dt <= sqrt(Pi_c h / a_max), a_max from the force hook
            am = state["amax"] if state["amax"] is not None else float(np.abs(1.0 * s.alpha[0]).max())
            s.dtmax = min(s.dtmax, math.sqrt(PI_C * h / am))

        if limit:
            ns.on("stability", limiter)
        if mod == "a":
            candidate_a(ns, tp)
        elif mod == "a2":
            candidate_a2(ns)
        ns.start(events=[t_end * k / 8 for k in range(1, 9)])
        series, blew = [], None
        jf = j0 + 1                                  # the face above the interface's row (u_y there)
        prev_amp = None
        while ns.clock.t < t_end - 1e-12:
            try:
                ns.step()
            except Exception as exc:  # noqa: BLE001
                blew = repr(exc)[:100]
                break
            u, v = np.asarray(ns.u[0].interior), np.asarray(ns.u[1].interior)
            dev = max(float(np.abs(u - u.mean(0)).max()), float(np.abs(v).max()))
            fch = float(np.abs(np.asarray(tp.f.interior) - f0).max())
            uy = np.asarray(ns.uf[1])[:, jf]
            amp = float(abs(np.fft.rfft(uy)[M_MODE])) * 2 / n
            series.append((float(ns.clock.t), float(ns.clock.dt), dev, fch, amp,
                           (amp / prev_amp) if prev_amp else None))
            prev_amp = amp if amp > 0 else None
            if not np.isfinite(dev) or dev > 1.0:
                blew = "stopped at t = %.3f, dev %.2e" % (ns.clock.t, dev)
                break
    t = np.array([s[0] for s in series])
    dev = np.array([s[2] for s in series])
    fch = np.array([s[3] for s in series])
    m = [float(dev[(t > t_end * (k - 1) / 8 + 1e-12) & (t <= t_end * k / 8 + 1e-12)].max())
         if ((t > t_end * (k - 1) / 8) & (t <= t_end * k / 8)).any() else None for k in range(1, 9)]
    out = {"mod": mod, "ratio": ratio, "dtn": dtn, "offset": offset, "seed": seed, "sliver": sliver, "t_end": t_end,
           "n": n, "visc": visc, "s_mu": s_mu, "limit": limit, "blew": blew, "steps": len(series),
           "t": float(t[-1]) if len(t) else 0.0, "dt_used": [float(min(s[1] for s in series)), float(max(s[1] for s in series))]
           if series else None, "Pi": (1.0 / rho[1]) * (dtn / n) ** 2 / h if not limit else None,
           "m": m, "xdev_max": float(dev.max()) if len(dev) else None, "fchange_max": float(fch.max()) if len(fch) else None,
           "uy_factor_max": max((s[5] for s in series if s[5] is not None), default=None), "usable": usable(rec),
           "solves": rec["solves"], "seconds": time.time() - t0,
           "series": [s for k, s in enumerate(series) if k % max(1, len(series) // 400) == 0]}
    out.update(read_one(out))
    return out


def read_one(r):
    """8.8 (vii) for one run: the absolute condition, the floored g, sigma (no floor, k = 2..8)."""
    m = r["m"]
    if r["blew"] or any(x is None for x in m):
        return {"absolute": False, "g_floor": None, "sigma": None}
    absolute = r["xdev_max"] <= 1e-6 and r["fchange_max"] <= 1e-6
    mf = [max(x, 1e-9) for x in m]
    g = max(mf[k] / mf[j] for j in range(1, 8) for k in range(j + 1, 8))
    tc = [r["t_end"] * (k - 0.5) / 8 for k in range(2, 9)]
    lm = [math.log(x) if x > 0 else math.log(1e-300) for x in m[1:]]
    sigma = float(np.polyfit(tc, lm, 1)[0])
    return {"absolute": bool(absolute), "g_floor": float(g), "sigma": sigma}


def read_pair(a, b):
    """8.8 (vii) 3 and the table, from the runs with the seeds s1 (a) and s2 = 10 s1 (b)."""
    if not (a["absolute"] and b["absolute"]):
        return {"verdict": "absolute condition failed", "absolute": (a["absolute"], b["absolute"])}
    sa, sb = a["sigma"], b["sigma"]
    prop = all(3.0 <= (mb / ma) <= 30.0 for ma, mb in zip(a["m"][1:], b["m"][1:]) if ma > 0)
    indep = sa > 0.05 and sb > 0.05 and abs(sa - sb) <= 0.2 * max(sa, sb) and prop
    g_ok = a["g_floor"] <= 1.5 and b["g_floor"] <= 1.5
    if g_ok and not indep:
        v = "does not extend"
    elif (not g_ok) and indep:
        v = "extends"
    else:
        v = "disagreement (to F)"
    return {"verdict": v, "g_floor": (a["g_floor"], b["g_floor"]), "sigma": (sa, sb), "proportional": prop,
            "seed_independent_growth": indep}


# --- the stages (resumable: one JSON of runs by key) ------------------------------------------------------------------
def _key(kw):
    return "|".join("%s=%s" % (k, kw[k]) for k in sorted(kw))


def stage_ii():
    """8.8 (ii): current / (a2) x (limit: Pi <= 0.3, G1') and (dt N = 0.29, 0.5, 1), density ratio 1000, the three
    positions, N = 32, 64, viscosity ratio 55 (+ viscosity ratio 1 on the face only: #252)."""
    base = []
    for mod in ("base", "a2"):
        for n in (32, 64):
            for visc, offs in ((55.0, (0.0, 0.001, 0.01)), (1.0, (0.0,))):
                for off in offs:
                    base.append(dict(mod=mod, n=n, visc=visc, offset=off, ratio=1000.0))
    limited = [dict(b, limit=True) for b in base]
    big = [dict(b, dtn=d, seed=1e-12) for b in base for d in (0.29, 0.5, 1.0)]
    return limited, big


def _job(kw):
    try:
        return run(**kw)
    except Exception as exc:  # noqa: BLE001
        import traceback

        return dict(kw, error=repr(exc)[:300], traceback=traceback.format_exc()[-1500:])


def _pool_run(jobs, done, path, procs):
    import multiprocessing as mp

    todo = [kw for kw in jobs if _key(kw) not in done]
    if not todo:
        return
    with mp.get_context("spawn").Pool(procs) as pool:
        for kw, r in zip(todo, pool.imap(_job, todo)):
            done[_key(kw)] = dict(r, key=_key(kw), kw=kw)
            with open(path + ".tmp", "w") as fh:
                json.dump(done, fh, default=float)
            os.replace(path + ".tmp", path)
            print(_key(kw), r.get("error") or "xdev %.2e fch %.2e blew %s abs %s g %s sigma %s" % (
                r["xdev_max"] or 0, r["fchange_max"] or 0, r["blew"], r.get("absolute"),
                r.get("g_floor"), r.get("sigma")), flush=True)


def seeded(limited, done, path, procs):
    """8.8 (vii): for every Pi <= 0.3 configuration, the seed-0 run (n_0 = the first interval's max), then the seeds
    s1 = max(1e-12, 100 n_0) and s2 = 10 s1; m_1 >= 30 n_0 required, else the seed x 10 once (s2 <= 1e-7);
    n_0 > 1e-9: no seeded runs (to F)."""
    _pool_run([dict(c, seed=0.0) for c in limited], done, path, procs)
    jobs, plan = [], {}
    for c in limited:
        r0 = done[_key(dict(c, seed=0.0))]
        n0 = (r0.get("m") or [None])[0]
        if n0 is None or n0 > 1e-9:
            plan[_key(c)] = {"n0": n0, "to_F": True}
            continue
        s1 = max(1e-12, 100 * n0)
        plan[_key(c)] = {"n0": n0, "s1": s1, "s2": 10 * s1}
        jobs += [dict(c, seed=s1), dict(c, seed=10 * s1)]
    _pool_run(jobs, done, path, procs)
    retry = []
    for c in limited:
        p = plan[_key(c)]
        if p.get("to_F"):
            continue
        for sk in ("s1", "s2"):
            r = done[_key(dict(c, seed=p[sk]))]
            m1 = (r.get("m") or [0])[0] or 0
            if not (m1 >= 30 * p["n0"] and m1 > 0) and 10 * p[sk] <= 1e-7:
                p.setdefault("retried", []).append(sk)
                retry.append(dict(c, seed=10 * p[sk]))
    _pool_run(retry, done, path, procs)
    return plan


def main():
    import sys

    which = sys.argv[1] if len(sys.argv) > 1 else "ii"
    path = os.path.join("docs", "figures", "r0_198_a2_%s.json" % which)
    done = json.load(open(path)) if os.path.exists(path) else {}
    procs = int(os.environ.get("NP", "8"))
    if which == "ii":
        limited, big = stage_ii()
        _pool_run(big, done, path, procs)
        plan = seeded(limited, done, path, procs)
        with open(path.replace(".json", "_plan.json"), "w") as fh:
            json.dump(plan, fh, indent=1, default=float)


if __name__ == "__main__":
    main()
