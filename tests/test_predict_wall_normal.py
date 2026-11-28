"""#205: BCG's face-velocity prediction (``TwoPhase(conserving_predict=True)``) left an O(dt) normal velocity on the
faces of slip / no-slip walls, which the Neumann projection cannot remove (the multigrid ran to its iteration limit).
The normal face velocity there is now the boundary condition's value."""

import math

import numpy as np
import pytest

from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
from basilisk_cupy.boundary import Dirichlet, Neumann, Periodic
from basilisk_cupy.interface import two_phase as tp_mod
from basilisk_cupy.interface.two_phase import TwoPhase
from basilisk_cupy.time.basilisk_centered import CenteredNS

pytestmark = pytest.mark.xdist_group("predict_wall_normal")


def _run(walls, steps=5, n=32):
    grid = CartesianGrid((n, n))
    tang = {"bottom": Dirichlet(0.0), "top": Dirichlet(0.0)} if walls == "no-slip" else None
    ns = CenteredNS(grid, periodic=(0, 1) if walls == "periodic" else (0,), tangential=tang, tolerance=1e-10)
    bc = BoundaryConditions()
    for side in (0, 1):
        bc.set((0, side), Periodic())
        bc.set((1, side), Periodic() if walls == "periodic" else Neumann(0.0))
    x = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(x, x, indexing="ij")
    f0 = (Y < 0.5 + 0.05 * np.cos(2 * math.pi * X)).astype(float)
    TwoPhase(ns, CellField.from_interior(grid, f0, bc), rho1=1.0, rho2=1e-3, conserving=True, conserving_predict=True)
    ns.u[0].interior = np.sin(2 * math.pi * X) * np.sin(math.pi * Y)
    ns.u[1].interior = np.cos(2 * math.pi * X) * np.sin(math.pi * Y) ** 2
    seen, iters = [], []
    adv = tp_mod.vof_advection

    def spy(ifaces, uf, dt, i):
        seen.append([np.array(c) for c in uf.components])
        return adv(ifaces, uf, dt, i)

    tp_mod.vof_advection = spy
    try:
        ns.start()
        for _ in range(steps):
            ns.step()
            iters.append(ns.mgpf.i)
    finally:
        tp_mod.vof_advection = adv
    return seen, iters


@pytest.mark.parametrize("walls", ["slip", "no-slip"])
def test_carrying_velocity_has_no_flux_through_walls(walls):
    seen, iters = _run(walls)
    for ux, uy in seen:
        assert np.abs(uy[:, 0]).max() == 0.0 and np.abs(uy[:, -1]).max() == 0.0
    per = _run("periodic")[1]
    assert max(iters) <= 2 * max(per) + 2, (iters, per)
