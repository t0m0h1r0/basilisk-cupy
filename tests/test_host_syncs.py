"""#174: host syncs removed before the performance measurement (the results do not change)."""

import gc
import warnings

import numpy as np
import pytest

from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
from basilisk_cupy.interface import cls as cls_mod
from basilisk_cupy.interface import curvature as curv_mod
from basilisk_cupy.interface.cls import min_width
from basilisk_cupy.interface.curvature import curvature
from basilisk_cupy.interface.fractions import fraction

pytestmark = pytest.mark.xdist_group("host_syncs")


def _circle(n, r=0.3):
    g = CartesianGrid((n, n))
    f = np.asarray(fraction(g, lambda x, y: r ** 2 - (x - 0.5) ** 2 - (y - 0.5) ** 2, refine=8))
    return g, CellField.from_interior(g, f, BoundaryConditions.periodic(2))


def test_min_width_uniform_does_not_build_the_cell_widths(monkeypatch):
    """On a uniform grid min(h) is returned without building (and syncing) the cell widths; same value."""
    g = CartesianGrid((32, 16), length=(1.0, 2.0))
    ref = min(float(np.min(np.asarray(cls_mod.cell_widths(g, ax)))) for ax in range(2))

    def no(*a, **k):
        raise AssertionError("cell_widths called on a uniform grid")

    monkeypatch.setattr(cls_mod, "cell_widths", no)
    assert min_width(g) == ref == pytest.approx(1.0 / 32)


def test_curvature_without_fits_does_not_go_to_the_host(monkeypatch):
    """A circle at N = 64: every interfacial cell has heights; no array is transferred (to_numpy not called)."""
    g, c = _circle(64)
    calls = []
    orig = curv_mod.to_numpy
    monkeypatch.setattr(curv_mod, "to_numpy", lambda a: calls.append(1) or orig(a))
    st = {}
    curvature(c.interior, c.bc, g, 1.0, stats=st)
    assert st["f"] == 0 and st["a"] == 0 and st["c"] == 0 and st["h"] > 0
    assert calls == []


@pytest.mark.parametrize("n", [64, 16])
def test_curvature_device_return_equals_the_host_path(monkeypatch, n):
    """The early return (N = 64: no fits) and the host path (forced with _DEVICE_RETURN = False) give the same
    array and counts; at N = 16 (fits needed) both settings take the host path, so they agree trivially and the
    counts show fits."""
    g, c = _circle(n)
    st_dev = {}
    k_dev = np.asarray(curvature(c.interior, c.bc, g, 2.5, stats=st_dev))
    monkeypatch.setattr(curv_mod, "_DEVICE_RETURN", False)
    st_host = {}
    k_host = np.asarray(curvature(c.interior, c.bc, g, 2.5, stats=st_host))
    assert np.array_equal(k_dev, k_host)
    assert st_dev == st_host
    assert (st_host["f"] + st_host["a"] + st_host["c"] == 0) == (n == 64)
    ok = k_host < 1e29
    assert np.allclose(k_host[ok], 2.5 / 0.3, rtol=0.05 if n == 64 else 0.3)


def _floor_case(xp, n=16, events=None):
    from basilisk_cupy.interface.two_phase import TwoPhase
    from basilisk_cupy.time.basilisk_centered import CenteredNS

    g = CartesianGrid((n, n), backend="numpy" if xp is np else "cupy")
    ns = CenteredNS(g, periodic=(0, 1), tolerance=1e-10)
    f0 = np.zeros((n, n))
    f0[4:8, :] = 1.0
    f0[0, 0] = -0.01                     # far below 0: rho_lin < min(rho) / 2 at ratio 1000
    tp = TwoPhase(ns, CellField.from_interior(g, xp.asarray(f0), BoundaryConditions.periodic(2)), rho1=1.0,
                  rho2=1e-3, conserving=True, conserving_consistent=True, conserving_slope_limit=3.0)
    ns.u[0].interior = 1.0 + 0.0 * ns.u[0].interior
    ns.start(events=events)
    return ns, tp


def _floor_warnings(rec):
    return [w for w in rec if issubclass(w.category, RuntimeWarning) and "floor" in str(w.message)]


@pytest.mark.gpu
def test_rho_floor_on_gpu_waits_on_the_device_and_is_reported_every_k_steps(monkeypatch):
    """GPU: no warning (no sync) in the steps between reports; without reading rho_floor_hits the count is warned
    about at step FLOOR_REPORT_EVERY (and at the first step, which ends at the start's alignment time, an event of
    the clock), and the total equals NumPy's."""
    cp = pytest.importorskip("cupy")
    from basilisk_cupy.interface.two_phase import TwoPhase

    monkeypatch.setattr(TwoPhase, "FLOOR_REPORT_EVERY", 3)
    ns, tp = _floor_case(cp)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        ns.step()                               # ends at the start's alignment time (an event): reported
        assert len(_floor_warnings(rec)) == 1
        ns.step()
        assert len(_floor_warnings(rec)) == 1   # step 2: on the device, no sync
        assert tp._floor_box[0] is not None
        ns.step()                               # step 3 = FLOOR_REPORT_EVERY: reported
        assert len(_floor_warnings(rec)) == 2
    assert tp._floor_box[0] is None
    hits = tp.rho_floor_hits                    # nothing pending: no new warning
    assert hits > 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ns2, tp2 = _floor_case(np)
        for _ in range(3):
            ns2.step()
    assert tp2.rho_floor_hits == hits


@pytest.mark.gpu
def test_rho_floor_on_gpu_is_reported_at_an_event_time():
    """The step that ends at the event (t = 0.004, the second step; this case's dt then collapses) is reported, the
    next one (no event, before FLOOR_REPORT_EVERY) is not."""
    cp = pytest.importorskip("cupy")
    ns, tp = _floor_case(cp, events=[0.004])
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        ns.step()
        n1 = len(_floor_warnings(rec))
        ns.step()
        assert ns.clock.t == pytest.approx(0.004, abs=1e-15)
        assert len(_floor_warnings(rec)) == n1 + 1 and tp._floor_box[0] is None
        ns.step()
        assert len(_floor_warnings(rec)) == n1 + 1 and tp._floor_box[0] is not None
    assert tp.rho_floor_hits > 0


@pytest.mark.gpu
def test_rho_floor_on_gpu_is_reported_when_read_or_collected():
    """A count still on the device (step 2: no event, before FLOOR_REPORT_EVERY) is warned about when
    rho_floor_hits is read, or when the TwoPhase is collected."""
    cp = pytest.importorskip("cupy")
    for read in (True, False):
        ns, tp = _floor_case(cp)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ns.step()                                   # reported at the alignment time
        ns.step()
        assert tp._floor_box[0] is not None
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            if read:
                assert tp.rho_floor_hits > 0
            else:
                del ns, tp
                gc.collect()
            assert len(_floor_warnings(rec)) == 1
