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


def test_delta_is_h_squared():
    """B 7745729687: delta = h^2 as a relation; the constant 0.01 is refused."""
    assert s2b.Model(64, 1, 0.37, 0.62, variant="C").delta == (1 / 64) ** 2
    with pytest.raises(ValueError):
        s2b.Model(64, 1, 0.37, 0.62, variant="C", delta=0.01)
    assert s2b.Model(64, 1, 0.37, 0.62, variant="C", delta_pow=3).delta == (1 / 64) ** 3     # B 7763720616
    with pytest.raises(ValueError):
        s2b.Model(64, 1, 0.37, 0.62, variant="C", delta_pow=3, delta=(1 / 64) ** 2)
    assert mtrun.MODELS["s2b_c3"][0](64, 1, 0.37, 0.62).delta == (1 / 64) ** 3


@pytest.mark.parametrize("dtype,tol", [(np.longdouble, 1e-17), (np.float64, 1e-14)])
@pytest.mark.parametrize("r", [1, 1000])
def test_projection_switch_known_answers(dtype, tol, r):
    """E 7745767127 / B 7745789048 known answers of the projection: at every switch the physical momentum is kept to
    round-off, the energy does not increase and equals -1/2 (c^T u)^2 / (c^T K^-1 c), the new constraint holds
    (c^T P u = 0); OFF keeps the function (dE = dP = 0 exactly)."""
    m = s2b.Model(64, r, 0.37, 0.62, variant="C", dtype=dtype)   # N = 32, r = 1000 hits the sigma_hat zero (#640 7746731671)
    m.run(0.07, [0.07])
    on = [s for s in m.switches if s["kind"] == "on"]
    off = [s for s in m.switches if s["kind"] == "off"]
    assert on and off
    assert max(abs(s["dP_rel"]) for s in m.switches) < tol
    assert max(s["dE_rel"] for s in on) <= 1e-12
    eps = float(np.finfo(dtype).eps)                       # the energy difference agrees with the formula to round-off
    assert all(abs(s["dE"] - s["proj"][0]["dE_formula"]) <= 50 * eps * s["E0"] for s in on)
    assert any(abs(s["proj"][0]["dE_formula"]) > 1e-11 * s["E0"] for s in on)   # and the check is not vacuous
    assert max(s["constraint_resid"] for s in on) < 100 * tol
    assert all(s["dE"] == 0 and s["dP"] == 0 for s in off)


def test_projection_mutant_overwrite_breaks_momentum(monkeypatch):
    """the tool row must break: the ON switch as the overwrite m := m* (the withdrawn map) changes the momentum."""
    def overwrite(self, t, wf, new_status):
        self._cons_lab, self._cons = new_status()
        return self._apply_constraints(wf), [{"e": 0, "cu": 1.0, "cKc": 1.0, "dE_formula": -0.5}], 0.0
    monkeypatch.setattr(s2b.Model, "_project", overwrite)
    m = s2b.Model(64, 1000, 0.37, 0.62, variant="C", dtype=np.longdouble)
    m.run(0.07, [0.07])
    assert max(abs(s["dP_rel"]) for s in m.switches) > 1e-12


def test_u_longdouble_conserves():
    m = s2b.Model(32, 1000, 0.37, 0.62, variant="U", dtype=np.longdouble)
    s0 = m.snapshot(np.longdouble(0))
    snaps = []
    m.run(0.07, [0.07], on_measure=lambda mm, t: snaps.append(mm.snapshot(t)))
    for k in ("mass", "momentum"):
        assert abs(float((snaps[-1]["raw"][k] - s0["raw"][k]) / s0["raw"][k])) < 1e-17


def test_ring_order_and_initial_rule():
    """K-1q / K-7b (E 7746011230): the ring with the corrected initial midpoints (C 7745966760: m = u + L^2 u''/48) is
    4th order at t = 1/8 and 1/2; the standard interpolation gives 2.00 at t = 1/8 (the beat) and 4 at t = 1/2."""
    def orders(name):
        r = [mtrun.one_run(name, N, 1, (0.0, 0.0), variant="K1", times=(0.125, 0.5))["measure"] for N in (64, 128)]
        return [np.log2(r[0][i]["norms"]["all"]["Linf"] / r[1][i]["norms"]["all"]["Linf"]) for i in (0, 1)]
    oc, os_ = orders("s2b_c"), orders("s2b_cstd")
    assert 3.7 < oc[0] < 4.3 and 3.7 < oc[1] < 4.3
    assert 1.9 < os_[0] < 2.1 and 3.7 < os_[1] < 4.3


def test_u0pp_is_the_second_derivative():
    x = np.linspace(0.01, 0.99, 50)
    h = 1e-4
    fd = (s2b.u0(x + h) - 2 * s2b.u0(x) + s2b.u0(x - h)) / h ** 2
    assert np.abs(fd - s2b.u0pp(x)).max() < 1e-4 * np.abs(s2b.u0pp(x)).max()
    assert np.all(s2b.u0pp(x, const=True) == 0)


def test_ring_beat_dispersion():
    from prototypes.transport1d import s2b_ring_beat
    b = s2b_ring_beat.bloch(N=64, ks=(1,))[1]
    assert abs(b[1] - 1) < 1e-6 and -5.1 < b[0] < -4.9


@pytest.mark.parametrize("variant", ["C", "A"])
@pytest.mark.parametrize("N,r", [(32, 1000), (64, 1), (64, 1000)])
def test_sigma_hat_bounds_the_spectral_radius(variant, N, r):
    """C 7746835995: lambda_min(D^-1/2 K_red D^-1/2) >= c_J and sigma_hat >= rho(K_red^-1 (Kdot+R)_red), along a run
    (including N = 32, r = 1000 through the point where the old row-sum denominator crossed zero, t = 0.06283)."""
    m = s2b.Model(N, r, 0.37, 0.62, variant=variant)
    ts = [0.0628, 0.06282, 0.0628281, 0.06284, 0.07]
    out = []

    def cb(mm, t):
        Kr, Ar, *_ = mm.dense_ops(t)
        d = 1 / np.sqrt(np.diag(Kr))
        lam = np.linalg.eigvalsh(d[:, None] * Kr * d[None, :]).min()
        rho = np.abs(np.linalg.eigvals(np.linalg.solve(Kr, Ar))).max()
        out.append((lam, float(mm.sigma_hat(t)) / rho))
    m.run(ts[-1], ts, on_measure=cb)
    if variant == "C":
        assert min(o[0] for o in out) >= s2b.Model.C_J
    else:                                   # "A" (record only): lambda_min ~ 0.205 < c_J -- the proof's premise fails
        assert s2b.Model.C_J_A <= min(o[0] for o in out) < s2b.Model.C_J   # c_J = 0.18 for this set (C 7746900930)
    assert all(1 <= o[1] < (10 if variant == "C" else 25) for o in out)     # A: 1/c_J = 5.6 (2.5x of C's 2.2)


def test_delta_h3_projection_known_answers():
    """delta = h^3 (B 7763720616): the switches still conserve the momentum to round-off and do not raise the energy."""
    m = s2b.Model(64, 1000, 0.37, 0.62, variant="C", dtype=np.longdouble, delta_pow=3)
    m.run(0.07, [0.07])
    on = [s for s in m.switches if s["kind"] == "on"]
    assert on and max(abs(s["dP_rel"]) for s in m.switches) < 1e-17 and max(s["dE_rel"] for s in on) <= 1e-12
    assert all(s["proj"][0]["L_over_h"] <= (1 / 64) ** 3 * (1 + 1e-9) for s in on)


def test_dtread_recovers_a_known_time_order(tmp_path):
    """s2b_dtread: e_f = e_s + C (dt/f)^p with p = 4 gives p_t = 4 and the space error e_s back (known answer); a
    record whose dt levels sit on different points is refused."""
    import json
    from prototypes.transport1d import s2b_dtread
    rng = np.random.default_rng(1)
    runs = []
    for N in (32, 64, 128, 256):
        x = list(np.linspace(0, 1, N + 2, endpoint=False))
        es = rng.standard_normal(N + 2) * N ** -2.0
        c = rng.standard_normal(N + 2)
        for f in (1, 2, 4, 8):
            runs.append({"N": N, "phase": [0.37, 0.62], "c1": 0.05 / f, "time_alignment": "OK",
                         "points": [{"t": 0.125, "e": list(es + c * (0.01 / f) ** 4), "x": x, "wgt": [1.0] * (N + 2)}]})
    p = tmp_path / "r.json"
    json.dump({"model": "fake", "dtype": "float64", "files_sha256": {}, "runs": runs}, open(p, "w"))
    o = s2b_dtread.read(str(p))
    for g in o["groups"]:
        assert abs(g["p_t_248"] - 4) < 1e-6 and abs(g["p_t_124"] - 4) < 1e-6 and g["extrap_check"] < 1e-8
    runs[1]["points"][0]["x"] = [v + 1e-3 for v in runs[1]["points"][0]["x"]]
    json.dump({"model": "fake", "dtype": "float64", "files_sha256": {}, "runs": runs}, open(p, "w"))
    with pytest.raises(AssertionError):
        s2b_dtread.read(str(p))
