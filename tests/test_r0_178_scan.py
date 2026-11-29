"""#178 design/178 14.3: the scan's placements, the axis control and the place of the growth (no solver run)."""

import numpy as np
import pytest

from cases import r0_178_scan as Sc
from cases.r0_178_p import axis_fixed_x, where_growth

pytestmark = pytest.mark.xdist_group("r0_178_scan")


def test_the_stages_numbers():
    assert [len(Sc.placements(s)) for s in (1, 2, 3, 4, 5)] == [16, 18, 8, 8, 4]
    assert [len(Sc.jobs(s)) for s in (1, 2, 3, 4, 5)] == [64, 72, 32, 16, 8]
    p1 = Sc.placements(1)
    assert (45.0, 32, 0.0, 0, 0.0, Sc.FORMS4) not in p1                    # m = s = 0: through the corner
    assert {(n, m) for _, n, _, m, _, _ in p1} == {(32, 0), (32, 3), (32, 6), (64, 0), (64, 3), (64, 10)}


def test_the_axis_control_is_restored_and_stops_the_tie():
    import importlib

    H = importlib.import_module("basilisk_cupy.interface.heights")
    tp = importlib.import_module("basilisk_cupy.interface.two_phase")
    orig = H.position
    with axis_fixed_x() as pos:
        assert H.position is pos and tp.position is pos and pos is not orig
    assert H.position is orig and tp.position is orig
    k = Sc.static_k(45.0, 32, 3.25)
    assert k["library"] > 0.5 and k["axis_x"] < 1e-3                       # design/178 14.2 (and the audit's)


def test_where_growth_regions():
    n = 32
    f = np.zeros((n, n))
    f[10, 10] = 0.5                                                       # one mixed cell
    sp = np.zeros((n, n))
    sp[0, 0] = 1.0                                                        # corner square (side 2 cells)
    sp[16, 0] = 1.0                                                       # near the wall point (16, -0.5)
    sp[12, 12] = 1.0                                                      # 2 cells from the mixed cell: the band
    sp[25, 25] = 1.0
    w = where_growth(sp, f, [(16.0, -0.5)], corner=2.0, near=2.0)
    assert w["share"] == pytest.approx({"corner": 0.25, "wall_point": 0.25, "interface": 0.25, "other": 0.25})
