"""#145 F (c-1) the band translation in the prototype (D's #518 sec. 94, head beb4879; E's cell words #145 7467077018):
prototypes/mac_v3/band_c1.py -- the cell word (E's spec), D's model table copied, the phases, the stops."""

import json
import math

import numpy as np
import pytest

pytest.importorskip("scipy")

from prototypes.mac_v3 import band_c1 as BC   # noqa: E402


def test_word_spec():
    w = BC.word
    assert w(4.0, 8.0, 0.0) == "当たり" and w(4.0, 8.01, 0.0) == "読めない（位相で散る）"     # spread 2.0 passes
    assert w(3.3, 4.0, 0.0) == "当たり" and w(3.29, 4.0, 0.0) == "外れ"                     # a = 0: the smaller
    assert w(3.0, 3.7, BC.A23) == "当たり" and w(3.0, 3.6, BC.A23) == "外れ"                 # a = 2/3: sqrt(r1 r2)
    assert w(4.0, 4.0, 0.0, d=[1e-3, 1e-4, 5e-12]) == "読めない（退化）"
    assert w(-1.0, 4.0, 0.0) == "読めない（退化）" and w(float("nan"), 4.0, 0.0) == "読めない（退化）"
    assert (BC.WORD_SPREAD, BC.WORD_LINE, BC.WORD_FLOOR) == (2.0, 3.3, 1e-11)


def test_model_table_counts_are_es():
    """E's 4: the word on D's 36 cells gives P 5・2・5, (A1m) 5・2・5, the control 0・0・12."""
    rows = {k + (f,): {"word": BC.word(r1, r2, k[2])} for k, v in BC.D_CELLS.items() for f, (r1, r2) in v.items()}
    for f, want in BC.D_COUNTS.items():
        assert BC.counts(rows, f) == want, f
    assert len(BC.D_CELLS) == 12 and set(BC.D_COUNTS) == {"P", "A1m", "base"}
    # the unreadable ones are not hits (E's spec)
    assert rows[(100.0, "L", BC.A23, "P")]["word"] == "読めない（位相で散る）"


def test_copy_of_d_numbers():
    d = {k: v["D"] for k, v in BC.PRED.items()}
    assert "5・2・5" in d["升目"] and "0・0・12" in d["升目"]
    assert "0.3333・0.6667・0.3333・0.6667" in d["位相"]
    assert "max(1e-9, 100 × 密度比 × 4n × ε)" in d["堅い"]
    assert BC.K3_D == {"P": (1.633e-03, 4.078e-04, 1.028e-04), "A1m": (1.416e-03, 3.485e-04, 8.695e-05)}
    assert BC.TOOL_LINES == {"shift": 1e-12, "flux": 1e-12, "K3": 1e-3, "S1": 0.1}
    assert BC.CS == (0.25, 0.125, 0.0625, 0.03125) and BC.RATIOS == (10.0, 100.0, 1e3) and BC.N == 32
    assert BC.D_HEAD == "beb4879"


def test_phases_are_ds():
    assert BC.phases() == {"0.25": [0.3333], "0.125": [0.6667], "0.0625": [0.3333], "0.03125": [0.6667]}


def test_hard_line():
    assert BC.hard_line(10.0) == 1e-9
    assert abs(BC.hard_line(1e6) - 100 * 1e6 * 128 * np.finfo(float).eps) < 1e-18


def test_band_and_flux():
    B = BC.Band(32, 100.0, BC.A23, 0.25)
    assert np.abs(B.f[-1] - np.roll(B.f[0], 1, 0)).max() <= 1e-12
    assert max(B.flux_residual(k) for k in range(B.nc)) <= 1e-12
    F = B.flux(0)
    assert np.all(F > 0)                                   # every CV has inflow and outflow (D 94.1)


def test_steps_keep_the_constraint_momentum_and_uniform():
    B = BC.Band(16, 100.0, BC.A23, 0.25)
    u = BC.init_pert(B, "L")
    m2 = 16 * 16
    one = np.concatenate([np.ones(m2), np.zeros(m2)])
    for form in ("P", "A1m"):
        u1 = BC.STEPS[form](B, 0, u)
        assert np.abs(B.D @ u1).max() <= 1e-10
        assert abs((B.m[1][:m2] * u1[:m2]).sum() - (B.m[0][:m2] * u[:m2]).sum()) <= 1e-12
        assert np.abs(BC.STEPS[form](B, 0, one) - one).max() <= 1e-10


def test_matrix_rhs_equals_columns():
    B = BC.Band(8, 10.0, 0.0, 0.25)
    rng = np.random.default_rng(0)
    U = np.stack([B.project(B.m[0], rng.standard_normal(128)) for _ in range(3)], 1)
    for form in ("P", "A1m"):
        M = BC.STEPS[form](B, 0, U)
        for j in range(3):
            assert np.abs(M[:, j] - BC.STEPS[form](B, 0, U[:, j])).max() <= 1e-12


def fake_rows(word_override=None):
    rows = {}
    for (ratio, ic, a), v in BC.D_CELLS.items():
        for f, (r1, r2) in v.items():
            d = [1e-3, 1e-3 / r1, 1e-3 / r1 / r2]
            rows[(ratio, ic, a, f)] = {"d": d, "r": [r1, r2], "gm": math.sqrt(r1 * r2), "word": BC.word(r1, r2, a, d)}
    return rows


def fake_hard(bad=None):
    v = {"growth_minus_1": 1e-15, "line": 1e-9, "mass": 0.0, "momentum": 1e-16, "uniform": 1e-15}
    h = {"%s_%s" % (f, a): {r: dict(v) for r in BC.HARD_RATIOS} for f in ("P", "A1m") for a in ("0", "2/3")}
    if bad:
        h[bad[0]][1e6][bad[1]] = bad[2]
    return h


def test_words():
    w = BC.words(fake_hard(), fake_rows())
    s = w["summary"]
    assert s["升目_P"] == "5・2・5" and s["升目_A1m"] == "5・2・5" and s["升目_base"] == "0・0・12"
    assert s["全体_P"] == "成立しない" and s["堅い_P_0"] == "当たり"
    assert w["same_as_model"] == {"P": 12, "A1m": 12, "base": 12}
    for key, val in (("growth_minus_1", 2e-9), ("mass", 2e-12), ("momentum", 2e-12), ("uniform", 2e-12)):
        assert BC.words(fake_hard(("A1m_2/3", key, val)), fake_rows())["summary"]["堅い_A1m_2/3"] == "外れ"
    rows = fake_rows()
    for k in rows:
        rows[k]["word"] = "当たり"
    assert BC.words(fake_hard(), rows)["summary"]["全体_P"] == "成立"


def test_main_guards(tmp_path, monkeypatch):
    out = tmp_path / "o.json"
    out.write_text("keep")
    monkeypatch.setattr(BC, "tools", lambda: (_ for _ in ()).throw(AssertionError("ran")))
    assert BC.main([str(out)]) == 2 and out.read_text() == "keep"
    monkeypatch.setattr(BC, "tools", lambda: ({"K1": False}, {}))
    monkeypatch.setattr(BC, "hard_rows", lambda *a: (_ for _ in ()).throw(AssertionError("ran")))
    out2 = tmp_path / "o2.json"
    assert BC.main([str(out2)]) == 1
    assert json.load(open(out2))["words"] == {"all": "読まない（道具の行）"}


def test_l_column_is_ds():
    """C #588: L sits at D's column 3n//8 + 1 (N = 32: 13, next to the band's front edge), not eprime's x index 25."""
    assert BC.L_COL(32) == 13 and BC.L_COL(64) == 25
    u, v = BC.y7_pert(32, "L")
    cols = sorted(set(np.nonzero(np.abs(u) + np.abs(v) > 0)[0].tolist()))
    assert cols == [12, 13]                                  # v at columns 12, 13 (psi differenced in x), u at 13
    assert BC.K3_L == (30.0, (1.690e-03, 4.589e-04, 1.134e-04))


# ---------------------------------------------------------------- E #588 7468130700
def test_seqd_gives_one_difference_per_pair(monkeypatch):
    monkeypatch.setattr(BC, "march", lambda r, C, a, ic, form, n=BC.N: np.full(3, 1.0 / C))
    d = BC.seqd(10.0, 0.0, "S", "P")
    assert len(d) == len(BC.CS) - 1 == 3
    assert d == pytest.approx([abs(1 / a - 1 / b) * math.sqrt(3) for a, b in zip(BC.CS, BC.CS[1:])])


def test_cell_rows_ratios_and_word(monkeypatch):
    """Known differences d = (8, 2, 0.5) give r = (4, 4), the geometric mean 4 and the word 当たり."""
    monkeypatch.setattr(BC, "seqd", lambda ratio, a, ic, form, Cs=BC.CS: [8.0, 2.0, 0.5])
    rows = BC.cell_rows(forms=("P",))
    assert len(rows) == 12
    for v in rows.values():
        assert v["r"] == [4.0, 4.0] and v["gm"] == 4.0 and v["word"] == "当たり"
    monkeypatch.setattr(BC, "seqd", lambda ratio, a, ic, form, Cs=BC.CS: [8.0, 4.0, 0.5])
    v = BC.cell_rows(forms=("P",))[(10.0, "L", 0.0, "P")]
    assert v["r"] == [2.0, 8.0] and v["word"] == "読めない（位相で散る）"


def test_overall_word_needs_no_unreadable():
    rows = fake_rows()
    for k in rows:
        rows[k]["word"] = "当たり"
    k = next(k for k in rows if k[3] == "A1m")
    rows[k]["word"] = "読めない（位相で散る）"
    s = BC.words(fake_hard(), rows)["summary"]
    assert s["全体_A1m"] == "成立しない" and s["全体_P"] == "成立"
    rows[k]["word"] = "外れ"
    assert BC.words(fake_hard(), rows)["summary"]["全体_A1m"] == "成立しない"
