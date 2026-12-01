"""E: how much pressure work do the cost cases contain?  Outer Schur iterations, multigrid cycles (both methods),
and the size of the pressure the prototype's stages find, at N = 32, 6 steps."""
import sys, os, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.getcwd())
import numpy as np
from prototypes.mac_v2 import cost as C
for row, kind in (("W2", "inviscid"), ("W2", "viscous"), ("W3", "couette"), ("W3", "poiseuille")):
    p = C.prototype(row, kind, 32, 6, 1); c = C.current(row, kind, 32, 6, 1)
    m, k = p["split"], c["split"]
    print("%-3s %-10s prototype: outer its/step %.1f, pressure calls %.1f, MG its %.1f | current: projections %.1f, pressure solves %.1f, cycles %.1f, viscous cycles %.1f"
          % (row, kind, m["outer_iterations"]["mean"], m["pressure_calls"]["mean"], m["pressure_iterations"]["mean"],
             k["projections"]["mean"], k["pressure_solves"]["mean"], k["pressure_cycles"]["mean"], k["viscous_cycles"]["mean"]))
