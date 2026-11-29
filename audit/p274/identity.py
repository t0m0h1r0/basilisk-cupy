"""既定（算術平均）が main とビット一致か：二相の 2 つの流れを 40 ステップ。 PYTHONPATH=<木> python identity.py out.npy"""
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
from basilisk_cupy.interface.fractions import fraction
from basilisk_cupy.interface.two_phase import TwoPhase
from basilisk_cupy.time.basilisk_centered import CenteredNS

out = []
for coupled in ({}, dict(coupled_iterations=3, coupled_tolerance=0.0)):
    g = CartesianGrid((32, 32))
    ns = CenteredNS(g, periodic=(0, 1), tolerance=1e-9, mu=1e-2, **coupled)
    f = fraction(g, lambda x, y: 0.2 ** 2 - (x - 0.51) ** 2 - (y - 0.506) ** 2, refine=4)
    tp = TwoPhase(ns, CellField.from_interior(g, f, BoundaryConditions.periodic(2)), rho1=1.0, rho2=1e-3, mu1=1e-2,
                  mu2=1e-2 / 55, conserving=True, conserving_consistent=True, conserving_slope_limit=3.0)
    tp.add_surface_tension(1.0)
    ns.start()
    for _ in range(40):
        ns.step()
    out += [np.array(c.interior) for c in ns.u] + [np.array(tp.f.interior), np.array(ns.p.interior)]
np.save(sys.argv[1], np.stack(out))
