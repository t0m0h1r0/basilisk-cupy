"""E (QA) probe of PR #248. Run with PYTHONPATH=<tree>, cwd = tree:
    python probe.py run <out.npz>      static drops on the GPU (and NumPy): fields, to_numpy calls per step
    python probe.py floor              D1's floor reached on the GPU and nobody reads rho_floor_hits: any warning?"""
import sys, os, warnings, math
sys.path.insert(0, os.getcwd())
import numpy as np, cupy as cp
from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
from basilisk_cupy.backend import to_numpy
from basilisk_cupy.interface import curvature as curv
from basilisk_cupy.interface.fractions import fraction
from basilisk_cupy.interface.two_phase import TwoPhase
from basilisk_cupy.time.basilisk_centered import CenteredNS

calls = [0]
_tn = curv.to_numpy
def counted(a):
    calls[0] += 1
    return _tn(a)
curv.to_numpy = counted

def drop(n, R, steps, backend, U=(0.0, 0.0)):
    g = CartesianGrid((n, n), backend=backend)
    ns = CenteredNS(g, periodic=(0, 1), tolerance=1e-10, mu=1e-2)
    f0 = to_numpy(fraction(CartesianGrid((n, n)), lambda x, y: R * R - (x - 0.5) ** 2 - (y - 0.47) ** 2, refine=8))
    tp = TwoPhase(ns, CellField.from_interior(g, g.xp.asarray(f0), BoundaryConditions.periodic(2)), rho1=1.0,
                  rho2=1e-3, mu1=1e-2, mu2=1e-2 / 55, conserving=True, conserving_consistent=True,
                  conserving_slope_limit=3.0)
    tp.add_surface_tension(1.0)
    for k in range(2):
        ns.u[k].interior = U[k] + 0.0 * ns.u[k].interior
    ns.start()
    calls[0] = 0
    for _ in range(steps):
        ns.step()
    st = {}
    k = curv.curvature(tp.f.interior, tp.f.bc, g, 1.0, stats=st)
    return {"u": to_numpy(ns.u[0].interior), "v": to_numpy(ns.u[1].interior), "f": to_numpy(tp.f.interior),
            "p": to_numpy(ns.p.interior), "k": to_numpy(k), "t": np.array(ns.clock.t)}, st, calls[0]

if sys.argv[1] == "run":
    out = {}
    cases = {"resolved": (64, 0.2, 55, (0.0, 0.0)), "moving": (64, 0.2, 55, (1.0, 0.37)),
             "underresolved": (24, 0.07, 55, (1.0, 0.37)), "tiny": (16, 0.08, 20, (0.0, 0.0))}
    for name, (n, R, steps, U) in cases.items():
        for be in ("cupy", "numpy"):
            r, st, c = drop(n, R, steps, be, U)
            print("%-14s %-5s stats(last) = %s  to_numpy calls in curvature over %d steps = %d" % (name, be, st, steps, c))
            for q, v in r.items():
                out["%s|%s|%s" % (name, be, q)] = v
    np.savez(sys.argv[2], **out)
else:
    n = 16
    g = CartesianGrid((n, n), backend="cupy")
    ns = CenteredNS(g, periodic=(0, 1), tolerance=1e-10)
    f0 = np.zeros((n, n)); f0[4:8, :] = 1.0; f0[0, 0] = -0.01
    tp = TwoPhase(ns, CellField.from_interior(g, cp.asarray(f0), BoundaryConditions.periodic(2)), rho1=1.0,
                  rho2=1e-3, conserving=True, conserving_consistent=True, conserving_slope_limit=3.0)
    ns.u[0].interior = 1.0 + 0.0 * ns.u[0].interior
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        ns.start()
        for _ in range(3):
            ns.step()
        n_unread = sum("floor" in str(x.message) for x in w)
        del_hits = None
        print("floor warnings during 3 steps (never read):", n_unread)
        print("value when read afterwards:", tp.rho_floor_hits, "| warnings after read:",
              sum("floor" in str(x.message) for x in w))
