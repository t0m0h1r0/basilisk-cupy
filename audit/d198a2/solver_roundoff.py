"""監修：丸め程度の体積率の有無と界面の位置（seed、offset）を変える。t = 0.5。
aL：同じフックで再構成を (a) の値にする（フックの確認）。a2t：密度の差が相対 1e-6 以下の面は変えない。
候補 (a2)（design/198 の 8.1 節）を、平らな界面の配置に限ったフックで確かめる（界面は x に沿うので、密度の違う面は
y の面だけ。(a) と並べる）。クーラン数 max|u| dt / h と、崩れる前の Δt N を記録する。配置は solver_dtn.py と同じ。
usage: PYTHONPATH=<main のツリー> OMP_NUM_THREADS=1 python solver_a2.py"""
import json
import math
import multiprocessing as mp
import warnings

import numpy as np


LOG = []


def candidate_a2(ns, variant="a2"):
    def hook(s):
        rho, v, dt = s.rho, s.u[1].interior, s.clock.dt
        uf = np.array(s.uf[1], copy=True)
        n = v.shape[1]
        for j in range(2, n - 1):
            ra, rb = rho[:, j - 1], rho[:, j]
            lo = 1.5 * v[:, j - 1] - 0.5 * v[:, j - 2]
            hi = 1.5 * v[:, j] - 0.5 * v[:, j + 1]
            if variant == "aL":                      # the same hook, (a)'s values
                lo, hi = v[:, j - 1], v[:, j]
            d = np.abs(ra - rb) > 1e-6 * (ra + rb) if variant == "a2t" else ra != rb
            uf[d, j] = ((ra * lo + rb * hi) / (ra + rb))[d] + dt * s.a[1][d, j]
        s.uf[1] = uf
        s._apply_uf_bc(s.uf)
        r = np.abs(rho[:, 2:n - 1] - rho[:, 1:n - 2]) / (rho[:, 2:n - 1] + rho[:, 1:n - 2])
        used = (r > 1e-6) if variant == "a2t" else (r > 0)
        far = used & (r <= 1e-6)                            # faces switched by a round-off-level density difference
        LOG.append((float(s.clock.t), int(far.sum()), sorted(set((np.nonzero(far)[1] + 2).tolist()))))

    ns.on("projection", hook, after=True)


def run(a):
    mod, dtn, seed, off = a
    warnings.filterwarnings("ignore")
    from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
    from basilisk_cupy.boundary import Dirichlet, Neumann, Periodic
    from basilisk_cupy.time.basilisk_centered import CenteredNS
    from cases import r0_parts as P
    from cases.r0_198 import candidate_a

    n, h = 32, 1.0 / 32
    grid = CartesianGrid((n, n))
    ns = CenteredNS(grid, periodic=(0,), uf_normal={"bottom": 0.0, "top": 0.0},
                    tangential={"bottom": Dirichlet(0.0), "top": Dirichlet(0.0)}, tolerance=1e-10, mu=1.0)
    ns.DT = dtn / n
    bc = BoundaryConditions()
    for side in (0, 1):
        bc.set((0, side), Periodic())
        bc.set((1, side), Neumann(0.0))
    f0 = np.tile(np.clip((0.5 + off * h - np.arange(n) * h) / h, 0.0, 1.0), (n, 1))
    f0[:, 16] += seed * (1.0 + np.cos(2 * math.pi * 8 * (np.arange(n) + 0.5) * h))
    tp = P.two_phase(ns, CellField.from_interior(grid, f0.copy(), bc), (1.0, 1e-3), (1.0, 1.0), {"tolerance": 1e-10})
    ns.a_is_constant = False
    ns.on("acceleration", lambda s: s.a.__setitem__(0, s.a[0] + 1.0 * s.alpha[0]))
    if mod == "a":
        candidate_a(ns, tp)
    else:
        candidate_a2(ns, mod)
    ns.start(events=[0.5])
    rec, blew = [], None
    while ns.clock.t < 0.5 - 1e-12:
        try:
            ns.step()
        except Exception as exc:  # noqa: BLE001
            blew = repr(exc)[:80]
            break
        u, v = np.asarray(ns.u[0].interior), np.asarray(ns.u[1].interior)
        dev = max(float(np.abs(u - u.mean(0)).max()), float(np.abs(v).max()))
        courant = float(max(np.abs(np.asarray(ns.uf[0])).max(), np.abs(np.asarray(ns.uf[1])).max()) * ns.clock.dt * n)
        rec.append((float(ns.clock.t), dev, float(ns.clock.dt) * n, courant))
        if not np.isfinite(dev) or dev > 1.0:
            blew = "t = %.3f dev %.2e" % (ns.clock.t, dev)
            break
    before = [r for r in rec if r[1] <= 1e-3]                   # the growth phase from the seed
    first = next(((t, c, j) for t, c, j in LOG if c), None)
    return {"faces_switched_by_roundoff_first": first, "max_count": max((c for t, c, j in LOG if t <= 0.1), default=0), "mod": mod, "dtN_asked": dtn, "seed": seed, "offset_cells": off, "blew": blew,
            "while_dev_below_1e-3": {"t_end": before[-1][0], "dtN_last": before[-1][2],
                                     "courant_max": max(r[3] for r in before)},
            "xdev_max_to": {t: max([r[1] for r in rec if r[0] <= t + 1e-12], default=0.0) for t in (0.1, 0.2, 0.35, 0.5)},
            "f_change": float(np.abs(np.asarray(tp.f.interior) - f0).max())}


if __name__ == "__main__":
    jobs = [("a2", 0.29, 0.0, 0.0), ("a2t", 0.29, 0.0, 0.0)]
    with mp.get_context("spawn").Pool(6) as pool:
        for r in pool.imap_unordered(run, jobs):
            print(json.dumps(r), flush=True)
