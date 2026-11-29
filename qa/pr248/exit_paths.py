"""D1 floor on the GPU: is there a way for a run to end with the anomaly silently unreported? (default warning filters)
Usage: python exit_paths.py <mode>   with PYTHONPATH=<tree>.  modes: exit | exception | oserror_exit | many"""
import sys, os, warnings
sys.path.insert(0, os.getcwd())
import numpy as np, cupy as cp
from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
from basilisk_cupy.interface.two_phase import TwoPhase
from basilisk_cupy.time.basilisk_centered import CenteredNS

def case(xp=cp, n=16):
    g = CartesianGrid((n, n), backend="cupy" if xp is cp else "numpy")
    ns = CenteredNS(g, periodic=(0, 1), tolerance=1e-10)
    f0 = np.zeros((n, n)); f0[4:8, :] = 1.0; f0[0, 0] = -0.01
    tp = TwoPhase(ns, CellField.from_interior(g, xp.asarray(f0), BoundaryConditions.periodic(2)), rho1=1.0, rho2=1e-3,
                  conserving=True, conserving_consistent=True, conserving_slope_limit=3.0)
    ns.u[0].interior = 1.0 + 0.0 * ns.u[0].interior
    ns.start()
    return ns, tp

mode = sys.argv[1]
ns, tp = case()
if mode == "many":                      # 250 steps, never read: totals of the warnings against NumPy's count
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        steps = []
        for i in range(250):
            n0 = len(rec); ns.step()
            if len(rec) > n0: steps.append(i + 1)
    tot = sum(int(str(w.message).split(" in ")[1].split()[0]) for w in rec if "floor" in str(w.message))
    a, b = case(np)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(250): a.step()
    print("GPU warnings at steps", steps, "sum", tot, "| NumPy rho_floor_hits", b.rho_floor_hits, "| GPU property", tp.rho_floor_hits)
else:
    ns.step()                           # reported at the alignment event
    print("-- after step 1", flush=True, file=sys.stderr)
    ns.step(); ns.step()                # two steps pending on the device
    print("-- ending with a pending count, never read", flush=True, file=sys.stderr)
    if mode == "exception":
        raise FloatingPointError("blow-up (injected)")
    if mode == "hard":
        os._exit(1)
