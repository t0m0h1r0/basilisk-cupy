"""E: the rounding floor of design/319 11.11 (perturbed initial stream function) vs. a per-step ulp perturbation of
the state, on the prototype (box, N = 64).  Prints max norms per region."""
import os, sys, json
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
sys.path.insert(0, os.getcwd())
import multiprocessing as mp
import numpy as np
from prototypes.mac_v1 import controls as K
from prototypes.mac_v1.flows import Flow
from prototypes.mac_v1.mac import Grid, Integrator

def run(job):
    scheme, nu, k, mode, seed = job
    n = 64; dt = 1.0 / 2**k
    g = Grid(n, False); fl = Flow("box", g, nu); uref = fl.speed_ref()
    I = Integrator(g, nu, fl.force, tol=(1e-13 if mode == "tol13" else 1e-12) * uref, scheme=scheme,
                   advect=(scheme == "heun"))
    rng = np.random.default_rng(abs(seed))
    if mode == "init":                                              # design 11.11: psi0 (1 + 2^-50 xi) at the nodes
        P = fl.psi(fl.X, fl.Y, 0.0) + 0.0 * fl.X
        P = P * (1 + 2.0**-50 * rng.uniform(-1, 1, P.shape))
        u = (P[:, 1:] - P[:, :-1]) / g.h; v = -(P[1:, :] - P[:-1, :]) / g.h
        u[0, :] = u[-1, :] = 0.0; v[:, 0] = v[:, -1] = 0.0
    elif mode == "scale":                                          # design 11.11 3rd edition: (1 +- 2^-50) psi0
        P = (fl.psi(fl.X, fl.Y, 0.0) + 0.0 * fl.X) * (1 + seed * 2.0**-50)
        u = (P[:, 1:] - P[:, :-1]) / g.h; v = -(P[1:, :] - P[:-1, :]) / g.h
        u[0, :] = u[-1, :] = 0.0; v[:, 0] = v[:, -1] = 0.0
    else:
        u, v = fl.velocity(0.0)
    out = {}
    for s in range(2**k):
        u, v = I.step(u, v, s * dt, dt)
        if mode == "step":                                          # E: one ulp of random noise in the state each step
            u = u * (1 + 2.0**-53 * rng.choice((-2.0, 0.0, 2.0), u.shape))
            v = v * (1 + 2.0**-53 * rng.choice((-2.0, 0.0, 2.0), v.shape))
        if s + 1 in (2**k // 2, 2**k):
            out[(s + 1) / 2**k] = (u.copy(), v.copy())
    return job, out

if __name__ == "__main__":
    jobs = []
    for scheme, nus in (("sdirk2", (0.05, 0.18)), ("heun", (0.01,))):
        for nu in nus:
            for k in (12, 14):
                jobs += [(scheme, nu, k, "base", 0), (scheme, nu, k, "scale", 1), (scheme, nu, k, "scale", -1),
                         (scheme, nu, k, "step", 1), (scheme, nu, k, "step", 2)]
                if scheme == "sdirk2": jobs.append((scheme, nu, k, "tol13", 0))
    jobs.sort(key=lambda j: -j[2])
    with mp.get_context("spawn").Pool(16) as p:
        res = dict(p.map(run, jobs, chunksize=1))
    masks = K.region_masks("box", 64)
    for scheme, nu, k in sorted({j[:3] for j in jobs}):
        b = res[(scheme, nu, k, "base", 0)]
        for t in (0.5, 1.0):
            for reg, m in masks.items():
                row = []
                for mode, seeds in (("scale", (1, -1)), ("step", (1, 2)), ("tol13", (0,))):
                    vals = [max(np.abs(res[(scheme, nu, k, mode, s)][t][i] - b[t][i])[m[i]].max() for i in (0, 1))
                            for s in seeds if (scheme, nu, k, mode, s) in res]
                    row.append("%s %.2e" % (mode, max(vals)) if vals else "%s -" % mode)
                print(scheme, "nu", nu, "dt 1/%d" % 2**k, "t", t, reg, *row)
