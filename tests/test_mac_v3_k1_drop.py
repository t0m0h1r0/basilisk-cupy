"""prototypes/mac_v3/k1_drop (G4 K-1, #482 E 7669889179): the four cases on artificial histories (E 5 (2)), each of the
five guards knocked out one at a time removes "緩和" (E 5 (3)), the windows, the centroid's axes, and the fixed numbers."""

import math

import numpy as np
import pytest

from prototypes.mac_v3 import k1_drop as K

W6 = range(6)


def test_cases_known():
    assert K.classify([0.1 ** k for k in W6], [0.1 ** k for k in W6], True) == "緩和"
    assert K.classify([1.0, 0.8, 0.6, 0.5, 0.5, 0.5], [1.0, 0.8, 0.6, 0.5, 0.5, 0.5], True) == "持続"
    assert K.classify([1.0, 0.8, 0.6, 0.5, 0.5, 0.7], [1] * 6, True) == "増加"
    assert K.classify([1.0, 0.5, 0.2, 0.1, 0.05, 0.02], [1] * 6, True) == "決まらない"
    assert K.classify([1.0, None, 0.1], [1, 1, 1], True) == "決まらない"
    # the edges: P_L = 1e-3 P0 relaxes (with monotone K); a non-monotone K is not relaxation
    P = [1.0, 0.1, 0.01, 0.005, 0.002, 1e-3]
    assert K.classify(P, P, True) == "緩和"
    assert K.classify(P, [1, 0.1, 0.2, 0.01, 0.001, 1e-4], True) != "緩和"
    assert K.classify(P, P, False).startswith("速度は小さくなったが")


def _states(**over):
    base = {"0": {"volume": 1.0, "shape_error": 0.01, "drift_over_R": 0.0, "kappa_std": 1.0},
            "1": {"volume": 1.0, "shape_error": 0.01, "drift_over_R": 0.0, "kappa_std": 0.9, "momentum_abs": 0.0},
            "48": {"volume": 1.0, "shape_error": 0.02, "drift_over_R": 0.001, "kappa_std": 0.4, "momentum_abs": 1e-9}}
    for k, v in over.items():
        base["48"][k] = v
    return base


def test_guards_one_at_a_time():
    win = K.WINDOWS
    P = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7]
    assert K.guards(_states(), win, P, 1.0, 1.0, f_change_max=0.04)["ok"]
    bad = {"volume": 1.0 + 2e-4, "drift_over_R": 0.02, "kappa_std": 0.6, "momentum_abs": 1e-6}
    for k, v in bad.items():
        g = K.guards(_states(**{k: v}), win, P, 1.0, 1.0, f_change_max=0.04)
        assert not g["ok"], k
        relax = K.classify([0.1 ** i for i in W6], [0.1 ** i for i in W6], g["ok"])
        assert relax != "緩和", k
    assert not K.guards(_states(), win, P, 1.0, 1.0, f_change_max=0.051)["ok"]       # (ii): f_change_max <= 0.05
    assert not K.guards(_states(), win, P, 1.0, 1.0, f_change_max=None)["ok"]


def test_window_max():
    t = np.arange(0.0, 6.0, 0.25)
    q = np.arange(t.size, dtype=float)
    assert K.window_max(t, q, ((0.5, 1.0), (4.0, 5.0), (7.0, 8.0))) == [4.0, 20.0, None]


def test_fixed_numbers():
    assert K.T_END == 48.0 and (K.TAU_R, K.TAU_D) == (4.0, 16.0) and K.KAPPA_EXACT == 5.0 and K.N == 32
    assert K.WINDOWS == ((0.5, 1.0), (4.0, 5.0), (9.0, 10.0), (19.0, 20.0), (29.0, 30.0), (47.0, 48.0))
    assert K.LINES == {"relax": 1e-3, "persist": 0.1, "flat": (0.8, 1.25), "grow": 1.25, "volume": 1e-4,
                       "f_change": 0.05, "drift": 0.01, "kstd": 0.5}
    assert K.Y3_RECORD == 8.747886435438978e-12


def test_centroid_axes_and_shape():
    fc = K.circle_fraction(32, 0.31, 0.62, 0.15)
    c = K.centroid(fc)
    assert abs(c[0] - 0.31) < 2e-3 and abs(c[1] - 0.62) < 2e-3                         # f[i, j] at (x_i, y_j)
    f0 = K.circle_fraction(32, 0.5, 0.5, 0.2)
    s = K.shape_state(f0, np.full_like(f0, np.nan))
    assert s["shape_error"] < 1e-4 and s["drift_over_R"] < 1e-12 and s["kappa_mean"] is None
    assert abs(s["volume"] - math.pi * 0.04) / (math.pi * 0.04) < 1e-4
    moved = K.circle_fraction(32, 0.55, 0.5, 0.2)
    assert abs(K.shape_state(moved, np.full_like(f0, np.nan))["drift_over_R"] - 0.25) < 1e-3


def test_main_reduced_end_to_end():
    """E 5 (4) / #611's type: main from the start to the record file on a reduced setting (t_end = 0.05), read back."""
    import json
    import os
    import shutil
    import tempfile
    d = tempfile.mkdtemp()
    try:
        out = os.path.join(d, "k1.json")
        assert K.main([out, "--no-tools", "--t-end", "0.05"]) == 0
        rec = json.load(open(out))
        assert rec["run"]["status"] == "DONE" and rec["case"] and "0" in rec["states"]
        assert "a_perp" in rec["states"]["0"] and isinstance(rec["f_change_max"], float)
        assert "a_perp_warnings" in rec["states"]["0"]          # the diagnostic's warnings, not the run's
        assert set(rec["guards"]) >= {"ok", "volume", "f_change", "drift", "kappa_std", "momentum"}
        assert K.main([out, "--no-tools", "--t-end", "0.05"]) == 2                       # the output exists
    finally:
        shutil.rmtree(d)


def test_probe_does_not_change_the_run():
    """The widened probe (curvature, a_perp, shape at the window ends) leaves the run itself unchanged: the same speed
    history bit for bit and the same status as stage1.drop_run with its own FaceProbe."""
    from prototypes.mac_v3.stage1 import FaceProbe, drop_run
    a = FaceProbe(0.0, None)
    ra, _ = drop_run(32, curvature="hf", t_end=0.05, probe=a)
    b = K.K1Probe(((0.0, 0.02), (0.02, 0.05)))
    rb, _ = drop_run(32, curvature="hf", t_end=0.05, probe=b)
    assert ra["status"] == rb["status"] == "DONE"
    assert a.p.q["speed"] == b.p.q["speed"] and a.p.t == b.p.t
    assert len(b.states) == 3                                                            # t = 0 and the two ends


def test_volume_guard_reads_every_state():
    """E #612 7670152044 Minor (1): the volume guard is the max change over ALL the states, not only the last."""
    st = _states()
    st["1"]["volume"] = 1.0 + 2e-4                                                     # a middle state off, the last fine
    assert not K.guards(st, K.WINDOWS, [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7], 1.0, 1.0, f_change_max=0.04)["volume"]


def test_a_perp_is_this_times_f_only():
    """E Minor (2): a_perp is gravity.residual_acceleration of THIS f and its own "hf" tension (a zero force gives 0)."""
    import warnings
    from prototypes.mac_v3.gravity import residual_acceleration
    from prototypes.mac_v3.surface import tension_force
    pr = K.K1Probe(((0.0, 0.01),))
    f = K.circle_fraction(32, 0.5, 0.5, 0.2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        st = pr._state(f)
        want = residual_acceleration(pr.gf, f, *tension_force(pr.gf, f, 1.0, "hf"))
        zero = residual_acceleration(pr.gf, f, np.zeros_like(tension_force(pr.gf, f, 1.0, "hf")[0]),
                                     np.zeros_like(tension_force(pr.gf, f, 1.0, "hf")[1]))
    assert st["a_perp"] == want and want > 0.0 and zero == 0.0 and isinstance(st["a_perp_warnings"], int)


def test_window_states_are_their_own_times():
    """E Minor (3): each window's state is taken from the f of the first step at or after its end (not t = 0's)."""
    pr = K.K1Probe(((0.0, 0.1), (0.1, 0.2)))
    f0 = K.circle_fraction(32, 0.5, 0.5, 0.2)
    pr.set_f0(f0)
    z = np.zeros((32, 32))
    m = np.ones((32, 32))
    fa, fb = K.circle_fraction(32, 0.52, 0.5, 0.2), K.circle_fraction(32, 0.5, 0.55, 0.18)
    pr.step(0.05, z, z, m, m, f0)
    pr.step(0.1, z, z, m, m, fa)                                                         # the first window's end
    pr.step(0.15, z, z, m, m, f0)
    pr.step(0.2, z, z, m, m, fb)                                                         # the second window's end
    s0, s1, s2 = pr.states["0"], pr.states["0.1"], pr.states["0.2"]
    assert abs(s1["centroid"][0] - 0.52) < 2e-3 and abs(s2["centroid"][1] - 0.55) < 2e-3
    assert s2["volume"] < s1["volume"] and s0["centroid"] != s1["centroid"]


def test_dt_scale_halves_the_step():
    """K-3 (B #482 7672947532): --dt-scale 0.5 runs the same setting with the time step halved (twice the steps) and
    records it; the default keeps K-1's step (the K-1 record's commit is unchanged by this option)."""
    import json
    import os
    import shutil
    import tempfile
    d = tempfile.mkdtemp()
    try:
        a, b = os.path.join(d, "a.json"), os.path.join(d, "b.json")
        assert K.main([a, "--no-tools", "--t-end", "0.05"]) == 0
        assert K.main([b, "--no-tools", "--t-end", "0.05", "--dt-scale", "0.5"]) == 0
        ra, rb = json.load(open(a)), json.load(open(b))
        assert ra["dt_scale"] == 1.0 and rb["dt_scale"] == 0.5
        assert rb["run"]["dt"] == pytest.approx(0.5 * ra["run"]["dt"])
        assert rb["run"]["steps"] == round(0.05 / rb["run"]["dt"]) and rb["run"]["status"] == "DONE"   # drop_run's round
        assert rb["run"]["steps"] >= 2 * ra["run"]["steps"] - 1
    finally:
        shutil.rmtree(d)


def test_k3_cases_and_premise():
    """E 7672995256 2: K-3's three cases on artificial pairs, the edges, and the premise."""
    P1 = [0.0465, 0.0535, 0.0802, 0.229]
    assert K.k3_case(P1, [0.0465, 0.04, 0.05, 0.05], 1.0, 0.5, True).startswith("時間の側")
    assert K.k3_case(P1, [0.0465, 0.06, 0.09, 0.22], 1.0, 0.5, True).startswith("空間の側")
    assert K.k3_case(P1, [0.0465, 0.05, 0.07, 0.14], 1.0, 0.5, True) == "どちらとも言えない"
    assert K.k3_case(P1, [0.0465, 0, 0, 0.5 * 0.229], 1.0, 0.5, True).startswith("時間の側")      # P3 = 0.5 P1 is inside
    assert K.k3_case(P1, [0.0465, 0, 0, 0.7 * 0.229], 1.0, 0.5, True).startswith("空間の側")      # 0.7 is inside
    for args in ((1.0, 0.6, True), (1.0, 0.5, False)):
        assert K.k3_case(P1, [0.0465, 0.04, 0.05, 0.05], *args).endswith("（始めの状態が違う）")
    assert K.k3_case(P1, [0.1, 0.04, 0.05, 0.05], 1.0, 0.5, True).endswith("（始めの状態が違う）")  # first ratio 2.15
    assert (K.K3_T_END, K.K3_DT_SCALE) == (20.0, 0.5) and K.K3_LINES == {"time": 0.5, "space": 0.7, "first": (0.5, 1.5)}


def test_main_k3_with_a_k1_record():
    """K-3's main writes the comparison against a K-1 record (a fake record with the same dt; reduced t_end)."""
    import json
    import os
    import shutil
    import tempfile
    d = tempfile.mkdtemp()
    try:
        a = os.path.join(d, "k1.json")
        assert K.main([a, "--no-tools", "--t-end", "0.05"]) == 0
        k1 = json.load(open(a))
        b = os.path.join(d, "k3.json")
        assert K.main([b, "--no-tools", "--t-end", "0.05", "--dt-scale", "0.5", "--k1", a]) == 0
        r = json.load(open(b))["k3"]
        assert r["dt3"] == 0.5 * r["dt1"] == 0.5 * k1["run"]["dt"] and r["case"] and len(r["P3_over_P1"]) == len(r["P1"])
    finally:
        shutil.rmtree(d)


def test_k3_needs_both_p_and_g():
    """E #616 Minor: each side needs BOTH lines ("かつ g"): P3 at the line alone is not enough when g fails, and the
    other way round."""
    P1 = [0.0465, 0.0535, 0.0802, 0.229]                                  # g1 = 4.92
    # P3(last) <= 0.5 P1(last) but g3 > 0.5 g1 (the first window smaller): not "時間の側"
    assert K.k3_case(P1, [0.0240, 0.03, 0.05, 0.11], 1.0, 0.5, True) == "どちらとも言えない"
    # g3 <= 0.5 g1 but P3(last) > 0.5 P1(last): not "時間の側"
    assert K.k3_case(P1, [0.0690, 0.05, 0.08, 0.15], 1.0, 0.5, True) == "どちらとも言えない"
    # P3(last) >= 0.7 P1(last) but g3 < 0.7 g1 (the first window larger): not "空間の側"
    assert K.k3_case(P1, [0.0690, 0.06, 0.09, 0.17], 1.0, 0.5, True) == "どちらとも言えない"
    # g3 >= 0.7 g1 but P3(last) < 0.7 P1(last): not "空間の側"
    assert K.k3_case(P1, [0.0240, 0.03, 0.06, 0.15], 1.0, 0.5, True) == "どちらとも言えない"


def test_run_default_keeps_k1_step():
    """E #616 Minor: run()'s default dt_scale is 1.0 (K-1's step); main without --dt-scale passes 1.0."""
    import inspect
    assert inspect.signature(K.run).parameters["dt_scale"].default == 1.0
    assert inspect.signature(K.run).parameters["t_end"].default == K.T_END == 48.0
