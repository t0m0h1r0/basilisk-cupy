"""E (QA), #261 (b): on branch fix-viscous-coarse-rho, does setting the library's switch reach the viscous solves of
the E3 band hook (cases.r0_combined)? Records the coarsening of every viscosity problem solved. cwd = tree."""
import importlib, os, sys, warnings
sys.path.insert(0, os.getcwd()); warnings.filterwarnings("ignore")
_v = importlib.import_module("basilisk_cupy.linear.viscosity")
from basilisk_cupy.time.basilisk_centered import CenteredNS
used = []
orig = _v.mg_solve
def solve(a, b, problem, **k):
    used.append(problem.rho_coarsening)
    return orig(a, b, problem, **k)
_v.mg_solve = solve
CenteredNS.viscous_rho_coarsening = "min"          # the branch's switch, set for every solver
from cases.r0_trials import _fs_inner, conf
import math
for name in ("E3band1", "base-lib"):
    used.clear()
    muL = 10.0 * 1e-3 / 32 * math.hypot(1.0, 0.37) / 0.5
    with conf(name, {}):
        if name == "base-lib":
            from cases.r0_aligned_free_stream import free_stream
            free_stream("drop", "base", 1e3, U=(1.0, 0.37), n=32, steps=3, mu=(55 * muL, muL))
        else:
            _fs_inner("drop", 1e3, (1.0, 0.37), 32, 3, (55 * muL, muL))
    print("%-9s viscous solves: %d, coarsening used: %s" % (name, len(used), sorted(set(used))))
