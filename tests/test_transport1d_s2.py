"""#640 stage 2 (the 2nd-order comparison model, NOT CCD): small checks of prototypes/transport1d/s2.py."""
import numpy as np
import pytest

pytest.importorskip("scipy")
from prototypes.transport1d import s2  # noqa: E402


@pytest.mark.parametrize("r", [1, 1000])
def test_semi_discrete_identities(r):
    """1^T (Kdot + R) = 0, R + R^T + Kdot = 0, R 1 = 0 (D's spec, sec. 2)."""
    m = s2.Model(32, r, 0.37, 0.62)
    for t in (0.0, 0.0123):
        Kd, A, R, Kl, *_ = m.dense_ops(t)
        one = np.ones(len(Kl))
        scale = np.abs(A).max()
        assert np.abs(one @ A).max() <= 1e-13 * scale
        assert np.abs(R + R.T + (A - R)).max() <= 1e-13 * scale
        assert np.abs(R @ one).max() == 0.0


def test_constant_field_across_the_periodic_wrap():
    """the X_2 point passes x = 1 near t = 0.38 (N = 32, phases (0.37, 0.62)): the re-keying of the slots across that
    crossing (a rotation of the slots) keeps the constant field (the bug found by K-3 on 12-15)."""
    m = s2.Model(32, 10, 0.37, 0.62, const=True)
    out = {}
    m.run(0.5, [0.5], on_measure=lambda mm, t: out.__setitem__(t, mm.snapshot(t)))
    assert np.abs(out[0.5]["w"] - 1).max() < 1e-11


def test_no_swap_variant_breaks():
    """K-4 (no exchange at the crossings) must break the run that the spec's exchange keeps bounded."""
    res = {}
    for v in ("body", "K4"):
        m = s2.Model(32, 1000, 0.37, 0.62, variant=v)
        m.run(0.125, [0.125], on_measure=lambda mm, t, v=v: res.__setitem__(v, np.abs(mm.snapshot(t)["e"]).max()))
    assert res["body"] < 0.1 < res["K4"]
