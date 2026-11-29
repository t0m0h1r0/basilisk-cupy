"""#252: the coarse levels' density of Basilisk's viscosity() multigrid (``rho_coarsening``)."""

import numpy as np
import pytest

from basilisk_cupy.linear.multigrid import NITERMAX, restrict_cell
from basilisk_cupy.linear.viscosity import RHO_COARSENINGS, restrict_density
from basilisk_cupy.time.basilisk_centered import CenteredNS

pytestmark = pytest.mark.xdist_group("viscous_rho_coarsening")


def test_restrict_density():
    rng = np.random.default_rng(0)
    fine = 10.0 ** rng.uniform(-3, 0, (8, 8))
    assert np.array_equal(restrict_density(fine, "mean"), restrict_cell(fine))      # the default: bit for bit
    blk = fine.reshape(4, 2, 4, 2).transpose(0, 2, 1, 3).reshape(4, 4, 4)
    assert np.allclose(restrict_density(fine, "harmonic"), 4.0 / (1.0 / blk).sum(-1), rtol=1e-14)
    assert np.array_equal(restrict_density(fine, "min"), blk.min(-1))
    with pytest.raises(ValueError):
        restrict_density(fine, "geometric")
    assert CenteredNS.viscous_rho_coarsening == "mean" and RHO_COARSENINGS == ("mean", "harmonic", "min")


def _r10(mode, position="centre", direct_steps=(2,)):
    from cases.r0_252 import layers

    return layers(kind="poiseuille", drive="force", ratio=(1000.0, 1.0), position=position, n=16, mode=mode,
                  direct_steps=direct_steps)


def test_the_r10_set_up_diverges_with_the_mean():
    """R10 (1000, 1), the interface in a cell's centre, N = 16: with the child average the viscous multigrid reaches
    its limit at step 2 and the velocity blows up (C Basilisk does the same, audit #252)."""
    r = _r10("mean", direct_steps=())
    assert r["diverged_at"] == 2
    assert r["per_step"][1]["cycles"] >= NITERMAX and r["per_step"][1]["resa"] > r["per_step"][1]["resb"]


@pytest.mark.parametrize("mode", ["harmonic", "min"])
@pytest.mark.parametrize("position", ["centre", "0.3h"])
def test_the_r10_set_up_converges_and_matches_the_direct_solve(mode, position):
    """The harmonic mean / the minimum: every viscous solve converges below the limit, to t = 0.07, and step 2's
    solution equals the direct solve of the same system (|diff| <= 1e-9; measured <= 2e-13)."""
    r = _r10(mode, position)
    assert r["diverged_at"] is None and r["not_converged_steps"] == []
    assert r["cycles_max"] < NITERMAX and r["per_step"][-1]["t"] == pytest.approx(0.07)
    assert r["direct"] and r["direct"][0]["step"] == 2 and r["direct"][0]["max_diff"] <= 1e-9


def test_the_interface_on_a_face_is_unchanged():
    """On a face the three coarsenings give the same run (the coarse cells' children are of one phase until the
    coarsest levels; measured at N = 16: identical cycles, velocities within 2.4e-12 <= 2 S tol)."""
    runs = [_r10(m, position="face", direct_steps=()) for m in RHO_COARSENINGS]
    assert len({r["cycles_total"] for r in runs}) == 1
    for r in runs[1:]:
        assert np.abs(np.array(r["u"]) - np.array(runs[0]["u"])).max() <= 2 * r["steps"] * r["tolerance"]
