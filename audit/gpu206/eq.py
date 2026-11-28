"""監修 #206 の 1：PR #192 の候補の構成と元の既定が、GPU（CuPy）で CPU（NumPy）と一致するか。
usage: PYTHONPATH=. python audit/gpu206/eq.py"""
import math, sys, time, warnings
import numpy as np
warnings.filterwarnings("ignore")

from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
from basilisk_cupy.backend import to_numpy
from basilisk_cupy.interface.fractions import fraction
from basilisk_cupy.interface.two_phase import TwoPhase
from basilisk_cupy.time.basilisk_centered import CenteredNS

CAND = dict(conserving_consistent=True, conserving_slope_limit=3.0)
SIGMA = float(__import__("os").environ.get("SIGMA", "0.01"))
XC, YC = float(__import__("os").environ.get("XC", "0.5")), float(__import__("os").environ.get("YC", "0.7"))


def build(case, N, backend, cand):
    grid = CartesianGrid((N, N), backend=backend)
    xp = grid.xp
    mu = 0.0 if case.startswith("band") else 1e-3
    ns = CenteredNS(grid, periodic=(0, 1), tolerance=1e-10, mu=mu or None)
    ns.project_start = cand
    x = (np.arange(N) + 0.5) / N
    X, Y = np.meshgrid(x, x, indexing="ij")
    if case == "band":            # interface on faces, uniform flow
        i = np.arange(N)[:, None] * np.ones((1, N))
        f0 = np.clip(np.minimum(i + 1, N // 2) - np.maximum(i, N // 4), 0, 1)
        U0, V0 = 1.0 + 0 * X, 0.37 + 0 * X
        dt, t_end = 0.4 / N, 1.0
    else:                         # droplet in a vortex, density ratio 1000, surface tension
        g0 = CartesianGrid((N, N))
        f0 = np.asarray(fraction(g0, lambda x, y: 0.04 - (x - XC) ** 2 - (y - YC) ** 2, refine=8))
        U0 = np.sin(2 * np.pi * X) * np.cos(2 * np.pi * Y)
        V0 = -np.cos(2 * np.pi * X) * np.sin(2 * np.pi * Y)
        dt, t_end = 0.25 / N, 0.5
    tp = TwoPhase(ns, CellField.from_interior(grid, xp.asarray(f0), BoundaryConditions.periodic(2)), rho1=1.0, rho2=1e-3,
                  mu1=mu, mu2=mu / 55, conserving=True, **(CAND if cand else {}))
    if case == "vortex":
        tp.add_surface_tension(SIGMA) if SIGMA else None
    ns.u[0].interior = xp.asarray(U0)
    ns.u[1].interior = xp.asarray(V0)
    ns.DT = dt
    ns.start(events=[t_end])
    return ns, tp, t_end, np.stack([U0, V0])


def go(case, N, backend, cand):
    ns, tp, t_end, U0 = build(case, N, backend, cand)
    free = 0.0
    err = None
    try:
        while ns.clock.t < t_end - 1e-12:
            ns.step()
            if case == "band":
                free = max(free, max(float(abs(ns.u[k].interior - float(U0[k, 0, 0])).max()) for k in range(2)))
                if not free < 10:
                    break
    except Exception as exc:  # noqa: BLE001
        err = repr(exc)[:120]
    a = np.stack([to_numpy(ns.u[0].interior), to_numpy(ns.u[1].interior), to_numpy(tp.f.interior), to_numpy(ns.p.interior)])
    a[3] -= a[3].mean()
    return a, ns.clock.i, free, tp.rho_floor_hits, err, type(ns.u[0].interior).__module__.split(".")[0]


def shear(N, backend, cand):
    import cases.r0_shear as S
    import basilisk_cupy.interface.two_phase as tpm
    orig = tpm.TwoPhase.__init__

    def init(self, *a, **k):
        if cand:
            k.update(CAND)
        orig(self, *a, **k)

    tpm.TwoPhase.__init__ = init
    CenteredNS.project_start = cand
    path = "/tmp_shear_%s_%d_%d.npy" % (backend, N, cand)
    path = sys.argv[1] + path
    keep = {}

    def setup(ns, tp):
        keep["tp"], keep["ns"] = tp, ns

    try:
        r = S.run(n=(1, 1), boost=True, N=N, samples=(1.0,), backend=backend, setup=setup, save=path)
    finally:
        tpm.TwoPhase.__init__ = orig
        CenteredNS.project_start = False
    assert keep["tp"].conserving_consistent == cand
    return np.load(path), r


if __name__ == "__main__":
    for cand in (False, True):
        name = "candidate" if cand else "default"
        for case, N in (("band", 32), ("band", 64), ("vortex", 64), ("vortex", 128)):
            res = {}
            for b in ("numpy", "cupy"):
                t0 = time.time()
                res[b] = go(case, N, b, cand) + (time.time() - t0,)
            c, g = res["numpy"], res["cupy"]
            d = np.abs(c[0] - g[0]).reshape(4, -1).max(1)
            s = "%-9s %-6s N=%-3d steps %d/%d  max|CPU-GPU| u %.1e v %.1e f %.1e p %.1e" % (name, case, N, c[1], g[1], *d)
            if case == "band":
                s += "  free-stream err CPU %.2e GPU %.2e" % (c[2], g[2])
            s += "  floor hits %d/%d  err %s/%s  (%s, %s; %.0f s / %.0f s)" % (c[3], g[3], c[4], g[4], c[5], g[5], c[6], g[6])
            print(s, flush=True)
        for N in (64, 128):
            res = {}
            for b in ("numpy", "cupy"):
                t0 = time.time()
                res[b] = shear(N, b, cand) + (time.time() - t0,)
            (a, r), (a2, r2) = res["numpy"][:2], res["cupy"][:2]
            d = np.abs(a - a2).reshape(3, -1).max(1)
            row, row2 = (r["rows"][-1] if r["rows"] else None), (r2["rows"][-1] if r2["rows"] else None)
            print("%-9s shear  N=%-3d  max|CPU-GPU| u %.1e v %.1e f %.1e  L2 %.8e / %.8e  momentum %.1e/%.1e  failed %s/%s  (%.0f s / %.0f s)"
                  % (name, N, *d, row and row["all"]["L2"], row2 and row2["all"]["L2"], row and row["momentum"],
                     row2 and row2["momentum"], r["failed"], r2["failed"], res["numpy"][2], res["cupy"][2]), flush=True)
