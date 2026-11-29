"""#174: host syncs removed before the performance measurement (the results do not change)."""

import math

import numpy as np
import pytest

from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
from basilisk_cupy.interface.cls import min_width
from basilisk_cupy.interface.curvature import curvature
from basilisk_cupy.interface.fractions import fraction

pytestmark = pytest.mark.xdist_group("host_syncs")


def test_min_width_uniform_is_the_cell_width():
    g = CartesianGrid((32, 16), length=(1.0, 2.0))
    assert min_width(g) == pytest.approx(1.0 / 32)


def test_curvature_without_fits_matches_the_host_path():
    """A circle at N = 64: every interfacial cell has heights (no fit); the device-only return equals the full path
    (forced by a stats dict that still counts)."""
    n = 64
    g = CartesianGrid((n, n))
    f = np.asarray(fraction(g, lambda x, y: 0.3 ** 2 - (x - 0.5) ** 2 - (y - 0.5) ** 2, refine=8))
    c = CellField.from_interior(g, f, BoundaryConditions.periodic(2))
    st = {}
    k = curvature(c.interior, c.bc, g, 1.0, stats=st)
    assert st["f"] == 0 and st["a"] == 0 and st["c"] == 0 and st["h"] > 0
    ok = np.asarray(k) < 1e29
    assert np.allclose(np.asarray(k)[ok], 1.0 / 0.3, rtol=0.05)


@pytest.mark.gpu
def test_rho_floor_on_gpu_is_reported_when_read():
    cp = pytest.importorskip("cupy")
    from basilisk_cupy.interface.two_phase import TwoPhase
    from basilisk_cupy.time.basilisk_centered import CenteredNS

    n = 16
    g = CartesianGrid((n, n), backend="cupy")
    ns = CenteredNS(g, periodic=(0, 1), tolerance=1e-10)
    f0 = np.zeros((n, n))
    f0[4:8, :] = 1.0
    f0[0, 0] = -0.01
    tp = TwoPhase(ns, CellField.from_interior(g, cp.asarray(f0), BoundaryConditions.periodic(2)), rho1=1.0,
                  rho2=1e-3, conserving=True, conserving_consistent=True, conserving_slope_limit=3.0)
    ns.u[0].interior = 1.0 + 0.0 * ns.u[0].interior
    ns.start()
    ns.step()
    with pytest.warns(RuntimeWarning, match="floor"):
        assert tp.rho_floor_hits > 0
