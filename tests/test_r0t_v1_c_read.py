"""PR #314 E's review: the reading tables of cases.r0t_v1_c_read on absent / non-finite / unusable inputs, and the
rows of design/240 17.2 that must not be confused (no run, no saved field)."""


import numpy as np
import pytest

from cases import r0t_v1_c_read as V

NAN = float("nan")


def c1(cls, r_t=4.0, readable=True):
    return {"max": {"class": cls, "r_T": r_t, "readable": readable}}


def rho(a=0.05, b=0.1):
    return {"num": {"max": a, "L2": a}, "den": {"max": b, "L2": b}}


def c3(r=2.39, n=0.001):
    return {"r_prime": r, "n_over_d_den": n}


def test_a1_and_a3_and_back_to_d():
    assert V.table_a(c1("T2*"), rho(), c3(), 2.385).startswith("(A-1)")
    assert V.table_a(c1("T1*", 2.0), rho(), c3(), 2.385).startswith("(A-3)")
    assert V.table_a(c1("T12*", 3.0), rho(), c3(2.8), 2.385).startswith("back to D")


def test_a1_shape_with_c3_of_a2_shape_is_no_row():
    """17.2's example: c1 and c2 of the (A-1) shape, c3 alone of the (A-2) shape: no row (not (A-2))."""
    r = V.table_a(c1("T2*"), rho(), c3(3.5, 0.5), 2.385)
    assert r.startswith("not in the table") and "(A-2)" not in r


def test_a2_only_when_c1_c2_not_a1_shape():
    assert V.table_a(c1("T12*", 3.0), rho(), c3(3.5, 0.5), 2.385).startswith("not in the table (rows A-2+D")
    assert V.table_a(c1("T1*", 2.0), rho(), c3(3.5, 0.5), 2.385).startswith("(A-2)")
    r = V.table_a(c1("unreadable", 4.0, False), rho(), c3(3.5, 0.5), 2.385)    # overlaps the "back to D" row
    assert r.startswith("not in the table") and "A-2" in r and "D" in r


@pytest.mark.parametrize("rh", [rho(0.05, NAN), rho(NAN, 0.05), {"num": None, "den": rho()["den"]}, None])
def test_a_nonfinite_or_absent_rho_is_incomplete(rh):
    assert V.table_a(c1("T2*"), rh, c3(), 2.385).startswith("incomplete")


def test_a_absent_c3_or_nonfinite_is_incomplete():
    assert V.table_a(c1("T2*"), rho(), None, 2.385).startswith("incomplete: c3 could not be done")
    assert V.table_a(c1("T2*"), rho(), c3(NAN), 2.385).startswith("incomplete")
    assert V.table_a(c1("T2*"), rho(), c3(2.39, NAN), 2.385).startswith("incomplete")


def test_b_rows_and_incomplete():
    g = {"max": {"readable": True, "r_T": 3.9}}
    assert V.table_b(g, rho(), 48.0).startswith("(B-1)")
    for rh in (None, {"num": None, "den": None}, rho(0.05, NAN)):          # E's Minor 1 and Major 2
        assert V.table_b(g, rh, 48.0) == "incomplete"
    assert V.table_b({"max": {"readable": False, "r_T": 4.0}}, rho(0.9, 3.0), 48.0).startswith("(B-3)")


def test_unusable_run_is_not_read(monkeypatch, tmp_path):
    kw = dict(case="mix", nu=0.1, n=8, cfl=0.5)
    k = V._key(kw)
    monkeypatch.setattr(V, "FIELDS", str(tmp_path))
    np.savez_compressed(tmp_path / (k.replace("|", "_").replace("=", "-") + ".npz"), t1=np.ones((2, 8, 8)))
    monkeypatch.setattr(V, "_USABLE", {k: False})
    assert V.field(kw, 1) is None
    monkeypatch.setattr(V, "_USABLE", {})                                    # no record: not read either
    assert V.field(kw, 1) is None
    monkeypatch.setattr(V, "_USABLE", {k: True})
    assert V.field(kw, 1) is not None


def test_c3_scale_falls_back_to_tenth_then_none(monkeypatch):
    s100 = {V._key(kw): True for kw in V.c3_runs(0.01)}
    s10 = {V._key(kw): True for kw in V.c3_runs(0.1)}
    monkeypatch.setattr(V, "_USABLE", {**s100, **s10})
    assert V.c3_scale() == 0.01
    one_bad = dict(s100)
    one_bad[next(iter(one_bad))] = False                                     # one 1/100 run unconverged
    monkeypatch.setattr(V, "_USABLE", {**one_bad, **s10})
    assert V.c3_scale() == 0.1
    monkeypatch.setattr(V, "_USABLE", one_bad)
    assert V.c3_scale() is None


def test_extrap_nonfinite_field_is_absent(monkeypatch):
    f = np.ones((2, 8, 8))
    g = np.ones((2, 16, 16))
    g[0, 0, 0] = NAN
    monkeypatch.setattr(V, "D", lambda case, nu, n, cfl, t, **e: f if n == 8 else g)
    assert V.extrap("mix", 0.1, 8, 0.5, 1, 1) is None
