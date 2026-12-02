"""#319 V-3 (design/319 17.2): the prototype's pieces -- the PLIC phase flux, Grid3 (walls on either axis), gravity
in the jump form."""

import math
import warnings

import numpy as np

warnings.filterwarnings("ignore")


def test_plic_flux_equals_layer_flux():
    from prototypes.mac_v2.runs import layer_fraction
    from prototypes.mac_v2.tp import TwoPhaseGrid
    from prototypes.mac_v2.transport import heavy_flux_x, heavy_flux_y
    from prototypes.mac_v3.transport3 import plic_phase_flux

    g = TwoPhaseGrid(16, "walls", rho=(1, 1e-3), mu=(0, 0))
    f = layer_fraction(16, 0.5 + 0.3 / 16)
    u = np.full((16, 16), 0.7)
    v = np.zeros((16, 17))
    v[:, 1:-1] = 0.3
    assert np.abs(plic_phase_flux(g, f, u, 0.01, 0) - heavy_flux_x(g, f, u, 0.01)).max() < 1e-15
    assert np.abs(plic_phase_flux(g, f, v, 0.01, 1) - heavy_flux_y(g, f, v, 0.01)).max() < 1e-15


def test_grid3_equals_v2_and_is_transpose_symmetric():
    from prototypes.mac_v2.s1 import S1TwoPhase
    from prototypes.mac_v2.tp import TwoPhaseGrid
    from prototypes.mac_v3.grid3 import Grid3, S1Box
    from prototypes.mac_v3.transport3 import Transport3
    from prototypes.mac_v3.y0 import initial_fraction

    n, rng = 16, np.random.default_rng(1)
    f = initial_fraction(n, "drop")
    g2, g3 = TwoPhaseGrid(n, "walls", rho=(1, 1e-3), mu=(0, 0)), Grid3(n, True, False, rho=(1, 1e-3))
    u, v = g2.zeros()
    u, v, _ = g2.project(u + rng.random(u.shape), v + rng.random(v.shape), f, 1e-12)
    from prototypes.mac_v3.s1v3 import S1V3

    I2 = S1V3(g2, tol=1e-10)                                  # both with A_T (PR #417)
    a, b = I2.step(f, u, v, 0, 0.004), S1Box(g3, tol=1e-10).step(f, u, v, 0, 0.004)
    assert max(np.abs(x - y).max() for x, y in zip(a, b)) < 1e-13
    g = Grid3(n, False, False, rho=(1, 1e-3))
    f = np.roll(f, 2, 0)
    u, v = g.zeros()
    u, v = g.zero_walls(u + 0.3 * rng.random(u.shape), v + 0.3 * rng.random(v.shape))
    u, v, _ = g.project(u, v, f, 1e-12)
    I, J = S1Box(g, tol=1e-13), S1Box(g, tol=1e-13)
    J.T.order = 1                                         # the transposed problem sweeps y first
    fa, ua, va, fb, ub, vb = f, u, v, f.T.copy(), v.T.copy(), u.T.copy()
    m0 = f.sum()
    for s in range(5):
        fa, ua, va = I.step(fa, ua, va, s * 0.004, 0.004)
        fb, ub, vb = J.step(fb, ub, vb, s * 0.004, 0.004)
    assert np.abs(fa - fb.T).max() < 1e-12 and np.abs(ua - vb.T).max() < 1e-12
    assert abs(fa.sum() - m0) / m0 < 1e-14 and g.h * np.abs(g.div(ua, va)).max() < 1e-11


def test_gravity_jump_form_balances_every_angle():
    """design/319 4.4 (B2): the jump form balances a planar interface at any angle to rounding; the plain form
    leaves 0.49 / 0.23 / 0.11 of g at 15 / 30 / 37 degrees."""
    from prototypes.mac_v3 import gravity as Gv
    from prototypes.mac_v3.grid3 import Grid3, c2f

    n = 16
    g = Grid3(n, False, False, rho=(1, 1e-3))
    for deg, plain in ((0, 0.0), (15, 0.49), (30, 0.23), (37, 0.11), (45, 0.0)):
        th = math.radians(deg)
        nv = (math.sin(th), math.cos(th))
        d = 0.5 * (nv[0] + nv[1])
        f = Gv.half_plane_fraction(n, nv, d)
        G = (-nv[0], -nv[1])
        for mode in ("exact", "hf", "hfx"):
            Fu, Fv = Gv.gravity_force(g, f, G, mode, d)
            assert Gv.residual_acceleration(g, f, Fu, Fv) < 1e-11
        rho = g.rho1 * f + g.rho2 * (1 - f)
        r = Gv.residual_acceleration(g, f, c2f(rho, False) * G[0], c2f(rho.T, False).T * G[1])
        assert abs(r - plain) < 0.03 if plain else r < 1e-11       # N = 16: 0.473, 0.229, 0.115


def test_node_viscosity_area_fraction_is_v2_at_layers():
    """PR #409: the control-volume area fraction equals V-2's harmonic_line at a layer (face, centre, 0.3 h)."""
    from prototypes.mac_v2.runs import layer_fraction
    from prototypes.mac_v3.viscosity3 import TwoPhaseGridV3

    for walls in ("walls", "periodic"):
        for yi in (0.5, 0.5 + 0.5 / 16, 0.5 + 0.3 / 16):
            f = layer_fraction(16, yi)
            a = TwoPhaseGridV3(16, walls, mu=(1, 1 / 55.0), shear="harmonic_line").viscosities(f)[1]
            b = TwoPhaseGridV3(16, walls, mu=(1, 1 / 55.0), shear="area").viscosities(f)[1]
            assert np.abs(a - b).max() == 0.0


def test_errors3_y01_y02():
    """Y0-1 (error-free -> 0) and Y0-2 (d, 2 d -> 2.000000; one interface cell -> the band's max, interiors 0)."""
    from prototypes.mac_v3.y0 import y01, y02

    assert y01()["pass"]
    assert y02()["pass"]


def test_surface_tension_exact_curvature_balances():
    """CSF with the exact curvature: a static drop balances to rounding, the pressure jump sigma / R."""
    from prototypes.mac_v3.grid3 import Grid3
    from prototypes.mac_v3.surface import tension_force
    from prototypes.mac_v3.y0 import initial_fraction

    n = 32
    g = Grid3(n, True, True, rho=(1, 1e-3))
    f = initial_fraction(n, "drop")
    Fu, Fv = tension_force(g, f, 1.0, "exact", 5.0)
    mu_, mv = g.face_mass(f)
    pu, pv, phi = g.project(g.V * Fu / mu_, g.V * Fv / mv, f, 1e-13)
    assert max(np.abs(pu).max(), np.abs(pv).max()) < 1e-11
    X = (np.arange(n) + 0.5) / n
    Xc, Yc = np.meshgrid(X, X, indexing="ij")
    r = np.hypot(Xc - 0.5, Yc - 0.5)
    assert abs(phi[r < 0.1].mean() - phi[r > 0.35].mean() - 5.0) < 1e-9


def test_y03_regions():
    """Y0-3 (PR #416): the drop and the box plane's physical band area within 2 %; the integer-normal periodic band's
    band cell count equals the lattice formula and its area is within 2 / N of 4 d0 |n|; the cell band shrinks as h."""
    from prototypes.mac_v3.y0 import y03

    assert y03()["pass"]


def test_y09_eprime():
    """Y0-9: the E' tool (0 for the same fields, 1/2 eps^2 sum m for a uniform du, the model's E'(0) for L and S)."""
    from prototypes.mac_v3.y0 import y09

    assert y09()["pass"]


def test_y08_reading_tool():
    """Y0-8 (17.6a (3)): the reading tool returns the table's word in all 26 rows (90 synthetic cases)."""
    from prototypes.mac_v3.y08 import y08

    r = y08()
    assert r["pass"], r["failed"][:3]


def test_y05_seed_reading():
    """Y0-5: the seed rule's reference self-tests pass; the tool returns the reference's values and words."""
    from prototypes.mac_v3.y0 import y05

    assert y05()["pass"]


def test_y010_advect_rate_T():
    """Y0-10a-c (PR #417): A_T = A_c at layers and at density ratio 1, 0 for a uniform flow, within 2x of the
    density-ratio-1 value on Y5."""
    from prototypes.mac_v3.y0 import y010

    assert y010()["pass"]


def test_y011_config_is_c_s():
    """Y0-11's configuration (#420): the initial face values are discretely divergence-free and a run of zero steps
    returns them."""
    from prototypes.mac_v3.y0 import y011_run
    from prototypes.mac_v3.viscosity3 import TwoPhaseGridV3

    u, v = y011_run(1.0, n=16, T=0.0)
    g = TwoPhaseGridV3(16, "periodic", rho=(1, 1), mu=(0.01, 0.01), shear="area")
    assert g.h * np.abs(g.div(u, v)).max() < 1e-13


def test_dt19_reading_calls_the_reference_and_regions_partition():
    """#420 19: the reading uses the reference implementation (its self-test passes), and the three regions of
    19.1 partition the faces."""
    from prototypes.mac_v3 import dt19

    assert dt19.reference().self_test()
    for n in dt19.GRIDS:
        r, _ = dt19.regions("S0", n)
        total = r["band"].astype(int) + r["interior_heavy"] + r["interior_light"]
        assert (total == 1).all()
        assert ((r["mixed_t0"].astype(int) + r["not_mixed_t0"]) == 1).all()


def test_force_timing_calls_and_phibar():
    """#445: the predictor gets (f^n, None), the corrections (f^{n+1}, f^n); phi_bar's rule (design/240 3.2)."""
    from prototypes.mac_v3.y012 import calls, phibar_rule
    assert calls()["pass"]
    assert phibar_rule()["pass"]


def test_v5_read_keeps_e3_and_survives_crashed(tmp_path):
    """#453 (E's major 1): read() lists E3's records and does not stop on CRASHED records."""
    import json
    from prototypes.mac_v3 import v5

    def w(item, key, c, r):
        json.dump(dict(r, item=item, key=key, carry=c, commit="abc"),
                  open(tmp_path / ("%s_%s_%s.json" % (item, key, c)), "w"))
    for c in v5.FORMS:
        w("E3", "drop_r1000_n32", c, {"status": "DONE", "dev_max": 1e-14})
        for item, key in (("E1", "i_n32_k6"), ("E4i", "r1000_L"), ("E4ii", "r1000_dtn0.125"), ("E5", "moving_n32")):
            w(item, key, c, {"status": "CRASHED"})
    r = v5.read(str(tmp_path))
    assert r["E3"]["KA|drop_r1000_n32"]["dev_max"] == 1e-14
    assert r["E1"]["KA|i|n32"]["missing_or_crashed"][6] == "CRASHED"
    assert r["E5"]["KA|moving|n32"]["status"] == "CRASHED"


def test_v5_ratio_zero_denominator():
    from prototypes.mac_v3.v5 import _ratio
    assert _ratio(1.0, 0.0) is None and _ratio(None, 1.0) is None and _ratio(2.0, 4.0) == 0.5


def test_time_tap_tt1_tt2():
    """#319 F's order 4: the two time-tap tests for V-5 (E's method page): the design passes, every mutant fails."""
    from prototypes.mac_v3.timetap import run_all

    r = run_all()
    assert r["TT-1"]["design"]["pass"] and not r["TT-1"]["mutant no_fold"]["pass"]
    for carry, v in r["TT-2"].items():
        assert v["design"]["pass"], (carry, v["design"]["diff"])
        assert not v["mutant c1_old_f"]["pass"] and not v["mutant force_fn_only"]["pass"], carry
    for carry, v in r["TT-3"].items():
        assert v["design"]["pass"], (carry, v["design"]["checks"])
        assert not v["mutant c1_no_fold"]["pass"] and not v["mutant c2_no_fold"]["pass"], carry
    p = r["P1b"]                                                    # #180 V-5b
    assert p["design"]["pass"], p["design"]["diff"]
    assert not p["mutant V1"]["pass"] and not p["mutant c1_old_f"]["pass"]
    assert p["TT-3"]["pass"] and not p["TT-3 mutant c2_no_fold"]["pass"]
