"""#145 G1 the no-slip wall formal run (D's #518 sec. 92, head ccfda45; F #482 7466167351): prototypes/g1/wall_t6_ns.py
-- the one change against #573, the manufactured solutions, D's numbers copied, the words at their edges."""

import math

import numpy as np
import pytest

from prototypes.g1 import wall_t6 as W
from prototypes.g1 import wall_t6_ns as NS


def test_the_one_change():
    """The slip form of y_ops is #573's y_ops; the no-slip form differs only in Luy (all vertex columns)."""
    for form in ("C10", "L"):
        s, a = NS.y_ops(32, form, "slip"), W.y_ops(32, form)
        assert all(np.array_equal(x, y) for x, y in zip(s, a))
        ns = NS.y_ops(32, form, "noslip")
        for i in (0, 1, 3, 4, 5):
            assert np.array_equal(ns[i], a[i]), (form, i)
        assert not np.allclose(ns[2], a[2])
        p = W.PAIRS[form](32)
        Ddiv, Ggr = p["D"] / p["Hc"][:, None], p["G"]
        assert np.array_equal(ns[2], Ddiv @ Ggr)


def test_fields():
    y = np.array([0.0, 1.0])
    for s in NS.SOLS:
        for m in (0, 1):
            assert np.abs(NS.g_deriv(y, m, NS.SOL_DEF[s][1])).max() <= 1e-14
    from prototypes.g1 import formal_wn as FW
    for part in ("q", "f"):
        for a, b in zip(NS.fields(16, 0.2, part, "N1"), FW.fields(16, 0.2, part)):
            assert np.abs(a - b).max() <= 1e-14
    # N2: P2 = y^2 (1 - y)^2 (1 + 3y) / 2 (D 92.2), x wave number 2k
    yy = np.linspace(0, 1, 7)
    assert np.allclose(np.polynomial.polynomial.polyval(yy, NS._P2), 0.5 * yy ** 2 * (1 - yy) ** 2 * (1 + 3 * yy))
    assert NS.SOL_DEF["N2"][0] == 2 and NS.SOL_DEF["N1"][0] == 1


def test_n2_divergence_free_exactly():
    """N2's velocity is the curl of psi = sin(2kx) g2(y): its exact cell divergence vanishes (u_x + v_y = 0)."""
    x, y = 0.37, 0.61
    a = 2 * NS.K
    g = lambda m: NS.g_deriv(np.array([y]), m, NS._P2)[0]       # noqa: E731
    ux = a * math.cos(a * x) * g(1)
    vy = -a * math.cos(a * x) * g(1)
    assert abs(ux + vy) <= 1e-12


def test_copy_of_d_numbers():
    d = {k: v["D"] for k, v in NS.PRED.items()}
    assert "N = 32・64 で 1e-12、128 で 3e-12、256 で 6e-12" in d["K1"] and NS.LINE_W == {32: 1e-12, 64: 1e-12, 128: 3e-12,
                                                                                    256: 6e-12}
    assert "≤ 1 + 1e-10" in d["K2"] and NS.K2_LINE == 1e-10
    assert "[3.6, 4.6]" in d["K3"] and "[1.7, 2.3]" in d["K3"] and NS.K3_BAND == (3.6, 4.6) and NS.K3_CONTROL == (1.7, 2.3)
    assert "≤ 0.01" in d["前提"] and NS.PREMISE == 0.01
    assert "[3.3, 4.7]" in d["K4"] and NS.K4_BAND == (3.3, 4.7)
    assert "N = 128 で ≤ 0.005、N = 256 で ≤ 0.001" in d["K5"] and NS.K5_LINE == {128: 0.005, 256: 0.001}
    assert NS.KNOWN_N32 == {("C10", "N1"): 4.318357e-05, ("L", "N1"): 2.208680e-03, ("C10", "N2"): 3.021092e-04,
                            ("L", "N2"): 4.733424e-03} and NS.KNOWN_TOL == 1e-4
    assert NS.SLIP_REC == 6.581173107e-05 and NS.T16 == 16384 and NS.NS == (32, 64, 128, 256)
    assert NS.TIME_STEPS == (16, 32, 64, 128) and NS.SOLS == ("N1", "N2")


def test_runs():
    ks = NS.runs()
    assert len(ks) == len(set(ks)) == 2 * (2 * 4 + 4) + 1 + 4
    assert ("C10", "N1", 256, 8192) in ks and ("C5", "N2", 32, NS.T16) not in ks


# ---------------------------------------------------------------- words on synthetic records
def R_fake(slope_main=4.2, slope_ctrl=1.95, t_ratio=4.0, prem=0.001):
    R = {}
    for form, s, e0 in (("C10", slope_main, 4e-5), ("L", slope_ctrl, 2e-3), ("C5", 3.95, 6e-5)):
        for sol in NS.SOLS:
            for i, n in enumerate(NS.NS):
                R[(form, sol, n, NS.T16)] = {"error": e0 * 2.0 ** (-s * i), "div_max": 1e-14,
                                             "field": (np.zeros((2, 2)), np.zeros((2, 2)))}
    for form in ("C10", "L"):
        acc = 0.0
        for j, st in enumerate(NS.TIME_STEPS):
            R[(form, "N1", 64, st)] = {"error": 1e-6, "div_max": 1e-14, "field": (np.full((2, 2), acc), np.zeros((2, 2)))}
            acc += 1e-5 / t_ratio ** j
    e256 = R[("C10", "N1", 256, NS.T16)]["error"]
    R[("C10", "N1", 256, 8192)] = {"error": e256, "div_max": 1e-14,
                                   "field": (np.full((2, 2), 3 * prem * e256), np.zeros((2, 2)))}
    for k in [k for k in R if k[0] == "C5" and k[1] == "N2"]:
        R.pop(k)
    return R


AMP = {("C10", NS.T16): 1 - 1.5e-5, ("C10", 16): 1 - 1.5e-2, ("L", NS.T16): 1 - 1.5e-5, ("L", 16): 1 - 1.5e-2}


def test_words_hit():
    w = NS.words(R_fake(), AMP)
    for k in ("K1", "K2", "K3_C10_N1", "K3_C10_N2", "K3_L_N1", "K3_L_N2", "K4_C10", "K4_L", "K5_N1", "K5_N2"):
        assert w[k]["word"] == "当たり", (k, w[k])
    assert w["K6"]["word"] == "記録" and w["C5"]["word"] == "記録"


@pytest.mark.parametrize("kw,key,word", [
    (dict(slope_main=4.7), "K3_C10_N1", "外れ"),
    (dict(slope_main=3.5), "K3_C10_N2", "外れ"),
    (dict(slope_ctrl=2.4), "K3_L_N1", "外れ"),
    (dict(prem=0.011), "K3_C10_N1", "確かめられない（時間の誤差）"),
    (dict(t_ratio=4.8), "K4_C10", "外れ"),
])
def test_words_edges(kw, key, word):
    assert NS.words(R_fake(**kw), AMP)[key]["word"] == word


def test_words_k1_k2_k5():
    R = R_fake()
    R[("L", "N2", 256, NS.T16)]["div_max"] = 7e-12
    w = NS.words(R, AMP)
    assert w["K1"]["word"] == "外れ" and w["K3_L_N2"]["word"] == "確かめられない（本が無効）"
    assert NS.words(R_fake(), {**AMP, ("L", 16): 1 + 2e-10})["K2"]["word"] == "外れ"
    R = R_fake(slope_main=3.0)                     # main / control at 256 grows above 0.001 (2.2e-3)
    assert NS.words(R, AMP)["K5_N1"]["word"] == "外れ"
    R = R_fake()
    R.pop(("C10", "N2", 128, NS.T16))
    w = NS.words(R, AMP)
    assert w["K1"]["word"] == "確かめられない（欠け）" and w["K3_C10_N2"]["word"] == "確かめられない（本が欠けている）"


def test_tools_ok_needs_every_row():
    out = {k: {"ok": True} for k in NS.TOOL_ROWS}
    assert NS.tools_ok(out)
    for k in NS.TOOL_ROWS:
        o = dict(out)
        o.pop(k)
        assert not NS.tools_ok(o)
        o[k] = {"ok": False}
        assert not NS.tools_ok(o)


def _boom(*a, **k):
    raise AssertionError("must not be called")


def test_main_refuses_a_non_empty_place(tmp_path, monkeypatch):
    monkeypatch.setattr(NS, "tools", _boom)
    monkeypatch.setattr(NS, "_do", _boom)
    d = tmp_path / "runs"
    d.mkdir()
    (d / "x").write_text("x")
    assert NS.main([str(d), str(tmp_path / "o.json")]) == 2


def test_main_keeps_an_existing_record(tmp_path, monkeypatch):
    monkeypatch.setattr(NS, "tools", _boom)
    monkeypatch.setattr(NS, "_do", _boom)
    out = tmp_path / "o2.json"
    out.write_text("keep")
    assert NS.main([str(tmp_path / "runs2"), str(out)]) == 2 and out.read_text() == "keep"


def test_main_stops_on_a_tool_row(tmp_path, monkeypatch):
    bad = {k: {"ok": True} for k in NS.TOOL_ROWS}
    bad["known"] = {"ok": False}
    monkeypatch.setattr(NS, "tools", lambda: bad)
    monkeypatch.setattr(NS, "_do", _boom)
    out3 = tmp_path / "o3.json"
    assert NS.main([str(tmp_path / "runs3"), str(out3)]) == 1
    import json
    assert json.load(open(out3))["words"] == {"all": "読まない（道具の行）"}


def test_main_pool_is_spawn(tmp_path, monkeypatch):
    """The pool of the runs uses spawn (the tool rows initialise CUDA in the parent: #573's fork failure)."""
    import concurrent.futures as cf
    seen = {}

    class Pool:
        def __init__(self, workers, mp_context=None):
            seen["ctx"] = mp_context.get_start_method()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def map(self, f, xs):
            return []
    monkeypatch.setattr(cf, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(NS, "tools", lambda: {k: {"ok": True} for k in NS.TOOL_ROWS})
    monkeypatch.setattr(NS, "amplification", lambda n, s, f: 1.0)
    assert NS.main([str(tmp_path / "r"), str(tmp_path / "o.json")]) == 0
    assert seen["ctx"] == "spawn" and NS.POOL_CONTEXT == "spawn"


def test_tool_lines_pinned():
    assert NS.TOOL_LINES == {"walls": 1e-14, "fields_n1": 1e-14, "sym": 1e-12, "slip": 1e-8, "gpu_cpu": 1e-10,
                             "border_lambda": 1e-12}


def test_cheap_tool_rows_true():
    assert NS.walls_row()["ok"] and NS.fields_row()["ok"] and NS.sym_neg_row()["ok"] and NS.border_row()["ok"]


def test_sym_neg_needs_negative_eigenvalues():
    v = {"sym_u": 0.0, "sym_v": 0.0, "eig_u": -1.0, "eig_v": -1.0}
    assert NS.sym_neg_ok(v)
    assert not NS.sym_neg_ok({**v, "eig_u": 1e-3}) and not NS.sym_neg_ok({**v, "eig_v": 0.0})
    assert not NS.sym_neg_ok({**v, "sym_u": 2e-12})


def test_amplification_uses_the_mass_weights():
    """K2 reads the norm in the H weights: without them the value changes."""
    w = NS.amplification(16, 16, "C10")
    real = NS.y_ops

    def flat(n, form, wall="noslip"):
        o = list(real(n, form, wall))
        o[4], o[5] = np.ones_like(o[4]), np.ones_like(o[5])
        return tuple(o)
    import unittest.mock as um
    with um.patch.object(NS, "y_ops", flat):
        w0 = NS.amplification(16, 16, "C10")
    assert w <= 1 + NS.K2_LINE and abs(w - w0) > 1e-6


def test_run_cpu_known_answer():
    """The run loop itself (numpy): N = 32, T/16384 against D's value (catches the force times and the border)."""
    e = NS.run(32, NS.T16, "N1", "C10", xp_name="numpy")["error"]
    assert abs(e / NS.KNOWN_N32[("C10", "N1")] - 1) <= NS.KNOWN_TOL


# ---------------------------------------------------------------- words: each part read
def test_k1_line_per_n():
    R = R_fake()
    R[("C10", "N1", 256, NS.T16)]["div_max"] = 4e-12          # under 256's 6e-12: valid
    assert NS.words(R, AMP)["K1"]["word"] == "当たり"
    R[("C10", "N1", 128, NS.T16)]["div_max"] = 4e-12          # over 128's 3e-12
    assert NS.words(R, AMP)["K1"]["word"] == "外れ"


def test_k3_reads_the_last_two_pairs():
    R = R_fake()
    e = R[("C10", "N1", 32, NS.T16)]
    e["error"] *= 2.0 ** 1.5                                   # the first pair (32 -> 64) out of the band: not read
    assert NS.words(R, AMP)["K3_C10_N1"]["word"] == "当たり"
    R = R_fake()
    R[("C10", "N1", 256, NS.T16)]["error"] *= 2.0 ** -0.5     # the last pair 4.2 + 0.5 = 4.7 > 4.6
    w = NS.words(R, AMP)["K3_C10_N1"]
    assert w["word"] == "外れ"
    R = R_fake()
    R[("C10", "N2", 64, NS.T16)]["error"] *= 2.0 ** 0.5       # the middle pair 64 -> 128: 4.7
    assert NS.words(R, AMP)["K3_C10_N2"]["word"] == "外れ"


def test_premise_divides_by_three():
    assert NS.words(R_fake(prem=0.0099), AMP)["premise"]["ok"]
    assert not NS.words(R_fake(prem=0.0101), AMP)["premise"]["ok"]
    assert abs(NS.words(R_fake(prem=0.005), AMP)["premise"]["value"] - 0.005) < 1e-12


def test_border_ok_reads_the_line_of_each_n():
    """E #586: the constraint's line is #469's of that n (1e-12 at 32 / 64, 3e-12 at 128, 6e-12 at 256)."""
    assert NS.border_ok({32: {"lambda": 0.0, "Cx": 9e-13}, 256: {"lambda": 0.0, "Cx": 5e-12}})
    assert not NS.border_ok({32: {"lambda": 0.0, "Cx": 2e-12}})
    assert not NS.border_ok({64: {"lambda": 0.0, "Cx": 1.5e-12}})
    assert NS.border_ok({128: {"lambda": 0.0, "Cx": 2.9e-12}}) and not NS.border_ok({128: {"lambda": 0.0, "Cx": 3.1e-12}})
    assert not NS.border_ok({32: {"lambda": 2e-12, "Cx": 0.0}})
