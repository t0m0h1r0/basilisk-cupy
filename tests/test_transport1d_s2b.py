"""#640 stage 2b (the COMPARISON model with the degree-2 reconstruction; NOT CCD): known answers of s2b.py.
Only the set without the constraint ("U") is allowed to run now (B 7745603026); the constrained set's code is tested
for its matrices only."""
import numpy as np
import pytest

pytest.importorskip("scipy")
from prototypes.transport1d import mtrun, s2b  # noqa: E402


def test_reference_mass_matrix_exact():
    assert np.allclose(s2b._mat(s2b._MH, np.float64) * 30, [[4, 2, -1], [2, 16, 2], [-1, 2, 4]], atol=0, rtol=0)


@pytest.mark.parametrize("variant", ["U", "C", "A"])
def test_element_identity(variant):
    """R_e + R_e^T + Kdot_e = diag(rho c_a, 0, -rho c_b) on every element (the transport identity)."""
    m = s2b.Model(32, 1000, 0.37, 0.62, variant=variant)
    t = 0.013
    idx, Kl, KDl, Rl, x, L, rho, lab = m.elements(t)
    S = Rl + np.transpose(Rl, (0, 2, 1)) + KDl
    off = S.copy()
    off[:, 0, 0] = 0; off[:, 2, 2] = 0
    assert np.abs(off).max() < 1e-12 * np.abs(Rl).max()
    assert np.abs(S[:, 1, 1]).max() < 1e-12 * np.abs(Rl).max()


@pytest.mark.parametrize("variant", ["U", "C", "A"])
def test_fast_reduction_equals_dense(variant):
    """the per-element reduction (rhs / sigma_hat hot path) equals T^T M T built from the global sparse T."""
    m = s2b.Model(32, 1000, 0.37, 0.62, variant=variant)
    out = []

    def cb(mm, t):
        Kr, Ar, *_ = mm.dense_ops(t)
        idx, Kl, KDl, Rl, *_ = mm.elements(t)
        P, ridx, nr = mm._lmap()
        Kf = mm._red_sparse(mm._red_local(Kl, P), ridx, nr).toarray()
        Af = mm._red_sparse(mm._red_local(KDl + Rl, P), ridx, nr).toarray()
        q = np.random.default_rng(0).standard_normal(nr)
        out.append((np.abs(Kf - Kr).max() / np.abs(Kr).max(), np.abs(Af - Ar).max() / np.abs(Ar).max(),
                    np.abs(mm.rhs(t, q) - Ar @ np.linalg.solve(Kr, q)).max() / np.abs(Ar @ np.linalg.solve(Kr, q)).max()))
    m.run(0.02, [0.005, 0.02], on_measure=cb)
    assert max(max(o) for o in out) < 1e-12


def test_u_conserves_mass_and_momentum_and_constant():
    """U (no constraint, implicit): mass and the physical momentum to round-off; a constant field stays constant."""
    x = mtrun.one_run("s2b_u", 32, 1000, (0.37, 0.62), times=(0.125,))
    mm = x["measure"][-1]
    assert x["time_alignment"] == "OK"
    assert abs(mm["d_mass"]) < 1e-13 and abs(mm["d_momentum"]) < 1e-13
    assert x["cross"]["n"] > 0 and x["cross"]["mom_jump_max"] < 1e-13
    c = mtrun.one_run("s2b_u", 32, 1000, (0.37, 0.62), const=True, times=(0.125,))
    assert c["measure"][-1]["max_w_minus_1"] < 1e-8


def test_u_is_float64_only():
    with pytest.raises(ValueError):
        s2b.Model(32, 1, 0.37, 0.62, variant="U", dtype=np.longdouble)


def test_u_ring_order_depends_on_time():
    """the ring (no interface points): the point error is O(h^2) at t = 1/8 (the spurious branch, phase speed ~ -5,
    beats with the physical one) and looks O(h^4) at t = 1/2 (a multiple of the beat period ~1/6) -- s2b_ring_beat."""
    r = [mtrun.one_run("s2b_u", N, 1, (0.0, 0.0), variant="K1", times=(0.125, 0.5))["measure"] for N in (64, 128)]
    o = [np.log2(r[0][i]["norms"]["all"]["Linf"] / r[1][i]["norms"]["all"]["Linf"]) for i in (0, 1)]
    assert 1.8 < o[0] < 2.2 and 3.7 < o[1] < 4.3


def test_ring_beat_dispersion():
    from prototypes.transport1d import s2b_ring_beat
    b = s2b_ring_beat.bloch(N=64, ks=(1,))[1]
    assert abs(b[1] - 1) < 1e-6 and -5.1 < b[0] < -4.9
