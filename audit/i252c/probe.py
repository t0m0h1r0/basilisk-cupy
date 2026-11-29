"""#252 の切り分け（監修）。二層 Poiseuille（密度比 1000、N = 16、μ₁ = 1、共通の圧力勾配、静止から、界面はセルの中央）で、
各ステップの粘性の求解の入力と出力を記録し、同じ係数と右辺を密な直接法で解く。段ごとの速度の最大値も出す。

  PYTHONPATH=. OMP_NUM_THREADS=1 python audit/i252/probe.py
"""
import sys
import warnings

import numpy as np

import basilisk_cupy.time.basilisk_centered as BC
from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
from basilisk_cupy.boundary import Dirichlet, Neumann, Periodic
from basilisk_cupy.interface.two_phase import TwoPhase
from basilisk_cupy.linear.viscosity import ViscosityProblem

warnings.filterwarnings("ignore")
N = 16
ORIG = BC.viscosity
REC = []


def mx(v):
    return max(float(np.abs(np.asarray(c.interior)).max()) for c in v)


def matrix(u, mu, rho, dt):
    """M of M x = b (the multigrid's own residual operator on unit vectors, homogeneous boundary values)."""
    v = u.copy()
    pr = ViscosityProblem(v, mu, rho, dt)
    n = v[0].interior.size
    zero = [np.zeros_like(np.asarray(c.interior)) for c in v]
    res = [z.copy() for z in zero]
    M = np.zeros((2 * n, 2 * n))
    for k in range(2 * n):
        for i, c in enumerate(v):
            e = np.zeros(n)
            if i == k // n:
                e[k % n] = 1.0
            c.interior = e.reshape(N, N)
        v.fill_ghosts()
        pr.residual(list(v), zero, res)
        M[:, k] = -np.concatenate([r.ravel() for r in res])
    return M, pr, v


def wrapped(u, mu, rho, dt, **kw):
    b = [np.array(c.interior, copy=True) for c in u]
    M, pr, v = matrix(u, mu, rho, dt)
    rhs = np.concatenate([x.ravel() for x in b])
    x = np.linalg.solve(M, rhs)
    for i, c in enumerate(v):
        c.interior = x[i * N * N:(i + 1) * N * N].reshape(N, N)
    v.fill_ghosts()
    res = [np.zeros((N, N)) for _ in v]
    check = pr.residual(list(v), b, res)
    r = np.asarray(rho)
    R = np.concatenate([r.ravel(), r.ravel()])
    S = R[:, None] * M                              # rho M: symmetric if the discrete operator is self-adjoint
    ev = np.linalg.eigvals(M)
    off = np.abs(M).sum(1) - np.abs(np.diag(M))
    stats = ORIG(u, mu, rho, dt, **kw)
    REC.append(dict(dt=dt, b=float(np.abs(rhs).max()), rho=(float(r.min()), float(r.max())),
                    mu=(float(min(np.asarray(m).min() for m in mu.components)),
                        float(max(np.asarray(m).max() for m in mu.components))),
                    direct=float(np.abs(x).max()), direct_residual=check, mg=mx(u), it=stats.i, resa=stats.resa,
                    nu_dt_h2=float(dt * N * N * max(np.asarray(m).max() for m in mu.components) / r.min()),
                    asym=float(np.abs(S - S.T).max() / np.abs(S).max()), ev_min=float(ev.real.min()),
                    ev_max=float(ev.real.max()), dominance=float((off / np.abs(np.diag(M))).max())))
    return stats


BC.viscosity = wrapped


def run(vrat=1.0, dt_scale=1.0, off=0.5, steps=3, drat=1000.0):
    h = 1.0 / N
    grid = CartesianGrid((N, N))
    ns = BC.CenteredNS(grid, periodic=(0,), uf_normal={"bottom": 0.0, "top": 0.0},
                       tangential={"bottom": Dirichlet(0.0), "top": Dirichlet(0.0)}, tolerance=1e-10, mu=1.0)
    ns.DT = 0.5 * h * dt_scale
    bc = BoundaryConditions()
    for side in (0, 1):
        bc.set((0, side), Periodic())
        bc.set((1, side), Neumann(0.0))
    f0 = np.tile(np.clip((0.5 + off * h - np.arange(N) * h) / h, 0.0, 1.0), (N, 1))
    tp = TwoPhase(ns, CellField.from_interior(grid, f0, bc), rho1=1.0, rho2=1.0 / drat, mu1=1.0, mu2=1.0 / vrat,
                  conserving=True)
    ns.a_is_constant = False
    ns.on("acceleration", lambda s: s.a.__setitem__(0, s.a[0] + s.alpha[0]))
    for stage in ("vof", "advection_term", "viscous_term", "acceleration", "end_timestep"):
        ns.on(stage, lambda s, st=stage: STAGES.append((s.clock.i, st, mx(s.u), mx(s.g))))
    ns.start(events=[])
    for i in range(steps):
        REC.clear()
        STAGES.clear()
        ns.step()
        f = np.asarray(tp.f.interior)
        print("  step %d: f in [%.3g, %.3g]" % (i + 1, f.min(), f.max()))
        for _, st, um, gm in STAGES:
            print("     at %-15s max|u| %.3e  max|g| %.3e" % (st, um, gm))
        for r in REC:
            print("     viscous: dt %.3e  nu dt/h^2 %.1f  rho [%.2e, %.2e]  mu [%.2e, %.2e]" %
                  (r["dt"], r["nu_dt_h2"], *r["rho"], *r["mu"]))
            print("        rhs max %.3e  | direct: max %.3e (residual %.1e) | multigrid: max %.3e, %d it, resa %.1e" %
                  (r["b"], r["direct"], r["direct_residual"], r["mg"], r["it"], r["resa"]))
            print("        M: Re(eig) in [%.3g, %.3g]  asymmetry of rho M %.1e  max off-diagonal sum / diagonal %.3f" %
                  (r["ev_min"], r["ev_max"], r["asym"], r["dominance"]))
        print("     after the step max|u| %.3e" % mx(ns.u), flush=True)
        if mx(ns.u) > 1e6:
            break


STAGES = []
CASES = {"base: viscosity ratio 1, centre": {}, "dt / 10": dict(dt_scale=0.1), "dt / 100": dict(dt_scale=0.01),
         "viscosity ratio 55": dict(vrat=55.0), "interface on a face": dict(off=0.0)}
for name, kw in CASES.items():
    if len(sys.argv) > 1 and sys.argv[1] not in name:
        continue
    print("=== " + name, flush=True)
    run(**kw)
