"""#640 A-1: small checks of the 1-D transport experiment base (prototypes/transport1d)."""
import numpy as np

from prototypes.transport1d import base as B
from prototypes.transport1d.methods import Upwind1, Central2


def test_exact_translate_periodic():
    for prof in ("smooth", "band"):
        for lay in ("cell", "node"):
            a = B.exact(prof, 10, 32, lay, 0.3 / 32, 0.0)
            b = B.exact(prof, 10, 32, lay, 0.3 / 32, 1.0)
            assert np.abs(a - b).max() < 1e-12


def test_band_cell_average_mass():
    for N in (32, 64):
        r = B.band_cell_avg(1000, N, 0.37 / N, 0.123)
        assert abs(r.sum() / N - (0.7 + 0.3 * 1000)) < 1e-9


def test_controls_conserve_and_keep_constant_field():
    for meth in (Upwind1(), Central2()):
        for prof in ("smooth", "band"):
            rec = B.run(meth, prof, 1000, 32, 0.4 / 32, 1.0 / 3.0, 0.5, (0.25, 0.5))
            last = rec["measure"][-1]
            assert abs(last["drift"]["mass"]) < 1e-12
            assert abs(last["drift"]["momentum"]) < 1e-12
            assert last["const_u"] < 1e-10
            assert rec["time_alignment"] == "OK"


def test_method_mouth():
    for meth in (Upwind1(), Central2()):
        Q = B.exact("smooth", 10, 16, meth.layout, 0.0, 0.0)
        d = meth.rhs(Q, B.U, 1.0 / 16)
        assert d.shape == Q.shape and meth.layout in ("cell", "node") and meth.default_time in B.TIME


def test_band_rhophi_cell_average_matches_quadrature():
    N, ratio, x0, sh = 16, 10, 0.37 / 16, 0.21
    exact = B.band_cell_avg_rhophi(ratio, N, x0, sh)
    xs = (np.arange(N * 4000) + 0.5) / (N * 4000)
    f = B.rho0("band", ratio, xs - sh, x0) * B.phi0(xs - sh - x0)
    fine = f.reshape(N, 4000).mean(axis=1)
    assert np.abs(exact - fine).max() < 5e-3 * ratio   # midpoint rule on a discontinuity: O(1 / 4000) per cut cell


def test_ratio_one_still_carries_a_shape():
    Q = B.exact("smooth", 1, 32, "cell", 0.0, 0.0)
    assert np.ptp(Q[0]) == 0 and np.ptp(Q[2]) > 1.0


def test_scalar_drift_finite_at_ratio_one():
    rec = B.run(Central2(), "smooth", 1, 32, 0.4 / 32, 0.0, 0.5, (0.5,))
    assert abs(rec["measure"][-1]["drift"]["scalar"]) < 1e-12


def _sep(meth, N, ratio=1, phase=0.0):
    h = 1.0 / N
    runs = [B.run(meth, "smooth", ratio, N, 0.4 * h * f, phase, 1.0, (1.0,)) for f in (1, 0.5, 0.25)]
    return B.separate(runs)


def test_known_answer_kb_second_order_and_rk4():
    """K-b (2nd-order central, RK4) at ratio 1: the space error e_s halves twice per grid doubling (ratio 3.6..4.4) and
    the measured time order is 4 (E #650 7734435918). A wrong flux coefficient / neighbour / RK4 coefficient fails."""
    a, b = _sep(Central2(), 32), _sep(Central2(), 64)
    assert 3.6 <= a["e_s"]["Linf"] / b["e_s"]["Linf"] <= 4.4
    assert abs(a["p_t"] - 4.0) < 0.1 and abs(b["p_t"] - 4.0) < 0.1


def test_known_answer_ka_first_order_and_ssprk3():
    """K-a (1st-order upwind, SSPRK3) at ratio 1 (the 1st-order known answer is read at rho = 1; rho = 1000 is not
    asymptotic at N <= 256): e_s ratio 1.3..1.8 on 64 -> 128, and the measured time order 3."""
    a, b = _sep(Upwind1(), 64), _sep(Upwind1(), 128)
    assert 1.3 <= a["e_s"]["Linf"] / b["e_s"]["Linf"] <= 1.8
    assert abs(a["p_t"] - 3.0) < 0.1 and abs(b["p_t"] - 3.0) < 0.1
