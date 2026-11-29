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


def _two_phase_input(n=16, seed=0, backend="numpy"):
    """A viscous solve's input across a density ratio 1000 with the interface in cells' centres (the coarse densities
    give different iterates), random right-hand side, no-slip walls."""
    from basilisk_cupy import CartesianGrid, FaceField
    from basilisk_cupy.fields import VectorField
    from basilisk_cupy.boundary import BoundaryConditions, Dirichlet

    g = CartesianGrid((n, n), backend=backend)
    xp = g.xp
    bc = BoundaryConditions()
    for ax in (0, 1):
        for side in (0, 1):
            bc.set((ax, side), Dirichlet(0.0))
    u = VectorField.zeros(g, [bc, bc], "u")
    rng = np.random.default_rng(seed)
    for c in u.components:
        c.interior = xp.asarray(rng.standard_normal((n, n)))
    u.fill_ghosts()
    yc = (np.arange(n) + 0.5) / n
    rho = xp.asarray(np.where(yc[None, :] < 0.5 + 1.5 / n, 1.0, 1e-3) * np.ones((n, n)))   # coarse cells across it
    mu = FaceField(g, [xp.full((n + 1, n), 1.0), xp.full((n, n + 1), 1.0)], "mu")
    return u, mu, rho, 0.5 / n


def _solve(mode=None, **kw):
    from basilisk_cupy.linear.viscosity import viscosity

    u, mu, rho, dt = _two_phase_input(**kw)
    args = {} if mode is None else {"rho_coarsening": mode}
    viscosity(u, mu, rho, dt, tolerance=1e-10, nitermax=12, **args)
    return np.stack([np.asarray(getattr(c.interior, "get", lambda: c.interior)()) for c in u.components])


def test_the_default_is_the_child_average():
    """E's Major 1 (PR #274): viscosity() and ViscosityProblem without the argument use the child average (bit for bit
    the explicit "mean"), and that is not the minimum (the iterates differ at 12 cycles)."""
    from basilisk_cupy.linear.viscosity import ViscosityProblem

    default, mean, mini = _solve(), _solve("mean"), _solve("min")
    assert np.array_equal(default, mean) and not np.array_equal(default, mini)
    u, mu, rho, dt = _two_phase_input()
    assert ViscosityProblem(u, mu, rho, dt).rho_coarsening == "mean"
    assert ViscosityProblem.reuse(u, mu, rho, dt).rho_coarsening == "mean"


@pytest.mark.parametrize("coupled", [0, 5])
def test_the_solver_passes_its_setting_on_every_path(monkeypatch, coupled):
    """E's Major 2 (PR #274): CenteredNS passes viscous_rho_coarsening to every viscosity() call, in the splitting and
    in the coupled outer iterations; the problem actually solved has that coarsening."""
    import basilisk_cupy.linear.viscosity as lv
    from basilisk_cupy.time import basilisk_centered as bcm

    used = []
    orig = lv.ViscosityProblem.reuse.__func__

    def reuse(cls, *a, **k):
        p = orig(cls, *a, **k)
        used.append(p.rho_coarsening)
        return p

    monkeypatch.setattr(lv.ViscosityProblem, "reuse", classmethod(reuse))
    monkeypatch.setattr(bcm.CenteredNS, "viscous_rho_coarsening", "min")
    kw = dict(coupled_iterations=coupled, coupled_tolerance=1e-10, coupled_criterion="residual") if coupled else {}
    r = _r10_steps(kw)
    assert used and set(used) == {"min"} and len(used) >= r


def _r10_steps(kw, steps=3):
    from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
    from basilisk_cupy.boundary import Dirichlet, Neumann, Periodic
    from basilisk_cupy.interface.two_phase import TwoPhase
    from basilisk_cupy.time.basilisk_centered import CenteredNS

    n = 16
    g = CartesianGrid((n, n))
    ns = CenteredNS(g, periodic=(0,), uf_normal={"bottom": 0.0, "top": 0.0},
                    tangential={"bottom": Dirichlet(0.0), "top": Dirichlet(0.0)}, tolerance=1e-10, mu=1.0, **kw)
    bc = BoundaryConditions()
    for side in (0, 1):
        bc.set((0, side), Periodic())
        bc.set((1, side), Neumann(0.0))
    f0 = np.tile(np.clip((0.5 + 0.5 / n - np.arange(n) / n) * n, 0.0, 1.0), (n, 1))
    TwoPhase(ns, CellField.from_interior(g, f0, bc), rho1=1.0, rho2=1e-3, mu1=1.0, mu2=1.0 / 55, conserving=True)
    ns.DT = 0.5 / n
    ns.start()
    for _ in range(steps):
        ns.step()
    return steps


@pytest.mark.gpu
def test_gpu_reuse_rebuilds_when_the_setting_changes():
    """E's Major 2 (PR #274): on a GPU the problem kept on the velocity field is rebuilt when the coarsening changes:
    the coarse densities are the requested ones (the minimum's differ from the child average's)."""
    pytest.importorskip("cupy")
    from basilisk_cupy.linear.viscosity import restrict_density, viscosity

    u, mu, rho, dt = _two_phase_input(backend="cupy")
    viscosity(u, mu, rho, dt, tolerance=1e-10, nitermax=4, rho_coarsening="mean")
    p_mean = u._viscosity_problem
    viscosity(u, mu, rho, dt, tolerance=1e-10, nitermax=4, rho_coarsening="min")
    p = u._viscosity_problem
    assert p.rho_coarsening == "min" and p is not p_mean
    want = restrict_density(rho, "min")
    assert bool((p.rho[-2] == want).all()) and not bool((p_mean.rho[-2] == want).all())
