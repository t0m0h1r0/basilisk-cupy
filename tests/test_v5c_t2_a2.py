"""#180 G2a (a-2), note 169: the reading (judge) of prototypes/mac_v3/v5c_t2_a2.py on synthetic records whose time
dependence is known (q_k = base + a tau_k + c tau_k^2): (L-ii) a first-order term, (L-iii) second order only, (L-iv)
split over the read times, (L-i) the gate / T / floor; T4 (MA's m_w); the fit's condition number. Mutants of the lines."""

import json
import os

import numpy as np
import pytest

from prototypes import dossier as DS
from prototypes.mac_v3 import v5c_t2_a2 as A
from prototypes.time_alignment import time_dict

T2, TAU0 = A.T2, A.TAU0
SCH = {"KA1": "Transport3", "KAf": "SubstepTransport", "MA": "TransportMA"}


def regions(n, f):
    m = n * n * 2
    i = np.arange(m)
    return {"重い相の内部": i % 3 == 0, "軽い相の内部": i % 3 == 1, "帯": i % 3 == 2}


def write_group(d, plan, form, ratio, n, a, c, a2=None, c2=None, mw=None, floor_eps=1e-14, mod=None):
    """The 5 runs and the floor of one group with q(tau) = base + a tau + c tau^2 at T (a2, c2 at T - j tau0)."""
    os.makedirs(d, exist_ok=True)
    base = np.random.default_rng(1).standard_normal((n, n))
    a2 = a if a2 is None else a2
    c2 = c if c2 is None else c2
    for k in list(range(5)) + ["floor"]:
        kk = 4 if k == "floor" else k
        key = "%s_r%g_n%d_p0_k%d%s%s" % (form, ratio, n, kk, "_floor" if k == "floor" else "", "" if mw is None else "_mw%d" % mw)
        ex = plan[key]["expect"]
        m = ex["steps"]
        tau = TAU0 / 2 ** kk
        u = base + a * tau + c * tau ** 2 + (floor_eps if k == "floor" else 0.0)
        u2 = base + a2 * tau + c2 * tau ** 2 + (floor_eps if k == "floor" else 0.0)
        settings = {"case": "Y5", "N": n, "rho": [1.0, 1.0 / ratio], "mu": [0.01, 0.01], "uniform_mu": True,
                    "translate": True, "U": [1.0, 0.37], "nvec": [1, 2], "tol": ex["tol"], "t_end_periods": 1.0,
                    "band_shift_cells": 0.0, "read2_step": ex["read2_step"], "ratio": ratio}
        if form == "MA":
            settings["m_w"] = ex["m_w"]
        if form == "KAf":
            settings["h_fix"] = ex["h_fix"]
        dos = DS.make(time_dict(m, T2 / m, 0.0, [m // 4, m // 2]), settings,
                      {"integrator": "S1V3", "form": "P1c", "carry": "KA", "transport": SCH[form], "code": "abc"},
                      {"unconverged": 0, "status": "DONE", "finite": True, "warnings": 0})
        tr = {"t_end_target": T2, "t_measure_target": [T2 / 4, T2 / 2]}
        if mod:
            mod(k, dos, tr)
        np.savez(os.path.join(d, key + ".npz"), f=np.zeros((n, n)), u=u, v=np.zeros((n, n)), f2=np.zeros((n, n)),
                 u2=u2, v2=np.zeros((n, n)), status="DONE", time_record=json.dumps(tr), dossier=json.dumps(dos))
    return d


@pytest.fixture
def env(monkeypatch):
    from prototypes.mac_v3 import v5b_run as R
    monkeypatch.setattr(R, "_regions", regions)
    return A.load_plan()


def words(res, name):
    return {reg: r["max"]["word"][0] for reg, r in res["groups"][name]["regions"].items()}


def run_case(tmp, plan, **kw):
    d = write_group(str(tmp), plan, kw.pop("form", "KA1"), kw.pop("ratio", 1000.0), kw.pop("n", 32), **kw)
    return A.read(d, ("A",))


def test_first_order_remains(tmp_path, env):
    res = run_case(tmp_path / "a", env, a=1.0, c=0.0)
    assert set(words(res, "KA1_r1000_n32_p0").values()) == {"L-ii"}
    t = res["groups"]["KA1_r1000_n32_p0"]["regions"]["帯"]["max"]["times"]["T"]
    assert abs(t["B"] - 1.0) < 1e-6 and abs(t["cond"] - 3.118) < 1e-2


def test_second_order_only(tmp_path, env):
    res = run_case(tmp_path / "b", env, a=0.0, c=50.0)
    assert set(words(res, "KA1_r1000_n32_p0").values()) == {"L-iii"}


def test_split_over_read_times(tmp_path, env):
    # T: first order; T - j tau0: second order with a 5 % first-order share (B > 0 at both, share 1.0 and 0.05)
    d0_2nd = 50.0 * 0.75 * TAU0 ** 2
    a2 = 0.05 * d0_2nd / (0.5 * TAU0) / 0.95
    res = run_case(tmp_path / "c", env, a=1.0, c=0.0, a2=a2, c2=50.0)
    assert set(words(res, "KA1_r1000_n32_p0").values()) == {"L-iv"}


def test_width_includes_zero(tmp_path, env):
    """B of opposite signs at the two read times (each first-order share above 0.1, all differences positive so the norm
    keeps the sign of B): the width includes 0 -> (L-iii)."""
    res = run_case(tmp_path / "z", env, a=0.04, c=50.0, a2=-0.03, c2=50.0)
    t = res["groups"]["KA1_r1000_n32_p0"]["regions"]["帯"]["max"]
    assert t["B_range"][0] < 0 < t["B_range"][1]
    assert set(words(res, "KA1_r1000_n32_p0").values()) == {"L-iii"}


def test_line_at_ten_percent(tmp_path, env):
    d0_2nd = 50.0 * 0.75 * TAU0 ** 2
    for share, want in ((0.12, "L-ii"), (0.08, "L-iii")):
        a = share * d0_2nd / (0.5 * TAU0) / (1 - share)
        res = run_case(tmp_path / ("s%g" % share), env, a=a, c=50.0)
        assert set(words(res, "KA1_r1000_n32_p0").values()) == {want}, (share, words(res, "KA1_r1000_n32_p0"))


def test_gate_T_floor(tmp_path, env):
    def wrong_transport(k, dos, tr):
        if k == 2:
            dos["scheme"]["transport"] = "Transport3Box"
    res = run_case(tmp_path / "g", env, a=1.0, c=0.0, mod=wrong_transport)
    assert set(words(res, "KA1_r1000_n32_p0").values()) == {"L-i"}

    def other_T(k, dos, tr):                                    # self-consistent records, T 1e-6 off the period
        Tn = T2 * (1 + 1e-6)
        tr["t_end_target"] = Tn
        tr["t_measure_target"] = [Tn / 4, Tn / 2]
        dos["time"]["dt"] = Tn / dos["time"]["steps"]
    res = run_case(tmp_path / "t", env, a=1.0, c=0.0, mod=other_T)
    assert set(words(res, "KA1_r1000_n32_p0").values()) == {"L-i"}
    res = run_case(tmp_path / "f", env, a=1e-9, c=0.0, floor_eps=1e-11)     # d_3 under 30 x the floor
    assert set(words(res, "KA1_r1000_n32_p0").values()) == {"L-i"}

    def wrong_mw(k, dos, tr):
        dos["settings"]["m_w"] = 8
    res = run_case(tmp_path / "m", env, form="MA", a=1.0, c=0.0, mod=wrong_mw)
    assert set(words(res, "MA_r1000_n32_p0").values()) == {"L-i"}


def test_t4_mw(tmp_path, env):
    d = str(tmp_path / "w")
    write_group(d, env, "MA", 1000.0, 32, a=1.0, c=0.0)
    write_group(d, env, "MA", 1000.0, 32, a=1.02, c=0.0, mw=8)
    write_group(d, env, "MA", 1000.0, 32, a=0.98, c=0.0, mw=64)
    res = A.read(d, ("A", "T4"))
    assert res["T4"]["ok"] is True and set(words(res, "MA_r1000_n32_p0").values()) == {"L-ii"}
    write_group(d, env, "MA", 1000.0, 32, a=1.10, c=0.0, mw=64)
    res = A.read(d, ("A", "T4"))
    assert res["T4"]["ok"] is False and set(words(res, "MA_r1000_n32_p0").values()) == {"L-i"}


MUTANTS = [
    ("line 0.1", "all(x >= 0.1 for x in shares)", "all(x >= 0.05 for x in shares)"),
    ("line 0.1 (iii)", "all(x < 0.1 for x in shares)", "all(x < 0.05 for x in shares)"),
    ("half", "shares = [0.5 * abs(B) * TAU0 / d0", "shares = [abs(B) * TAU0 / d0"),
    ("excl0", "excl0 = min(Bs) > 0 or max(Bs) < 0", "excl0 = True"),
    ("floor 30", "\"under_floor\": d[3] < 30 * fl", "\"under_floor\": d[3] < 0 * fl"),
    ("T check", "T_ok = abs(T - T2) <= 1e-12 * T2", "T_ok = True"),
    ("plan expect", "{\"free\": [], \"expect\": plan[keys[x]][\"expect\"]}", "{\"free\": []}"),
    ("relative weights", "X = np.array([0.75 * t ** 2, 0.5 * t]).T / (t[:, None] ** 2)", "X = np.array([0.75 * t ** 2, 0.5 * t]).T"),
    ("T4 5 %", "m <= 0.05", "m <= 0.5"),
    ("T4 ignored", "    if res[\"T4\"][\"ok\"] is False:", "    if False:"),
]


@pytest.mark.parametrize("name,old,new", MUTANTS)
def test_mutants_fail(name, old, new, tmp_path, monkeypatch):
    src = open(A.__file__, encoding="utf-8").read()
    assert old in src, name
    mod = type(A)("a2_mut")
    mod.__dict__["__file__"] = A.__file__
    exec(compile(src.replace(old, new), "a2_mut", "exec"), mod.__dict__)
    monkeypatch.setattr(A, "read", mod.read)
    monkeypatch.setattr(A, "fit", mod.fit)
    env = A.load_plan()
    from prototypes.mac_v3 import v5b_run as R
    monkeypatch.setattr(R, "_regions", regions)
    failed = False
    for fn in (test_first_order_remains, test_second_order_only, test_split_over_read_times, test_line_at_ten_percent,
               test_gate_T_floor, test_t4_mw, test_width_includes_zero):
        try:
            fn(tmp_path / fn.__name__, env)
        except AssertionError:
            failed = True
    assert failed, name


def test_y5_run_new_arguments():
    """note 169 6: band_shift_cells (default 0 = as before, bit for bit; 1/3 moves the band, the volume kept, recorded)
    and keep_steps (the fields at those steps)."""
    from prototypes.mac_v3.ka import default_ka
    from prototypes.mac_v3.p1b import default_form
    from prototypes.mac_v3.stage1 import y5_run
    kw = dict(n=16, translate=True, uniform_mu=True, n_steps=4, t_end_periods=4 / 148, keep_fields=True)
    with default_ka(), default_form("P1c"):
        a = y5_run(**kw)
        b = y5_run(band_shift_cells=0.0, keep_steps=(2,), **kw)
        c = y5_run(band_shift_cells=1.0 / 3, **kw)
    assert all(np.array_equal(x, y) for x, y in zip(a["fields"], b["fields"]))
    assert "fields_at" not in a and sorted(b["fields_at"]) == [2]
    assert not np.array_equal(b["fields_at"][2][1], b["fields"][1])
    assert np.abs(a["fields"][0] - c["fields"][0]).max() > 0.05
    assert abs(a["fields"][0].sum() - c["fields"][0].sum()) < 1e-9
    assert c["dossier"]["settings"]["band_shift_cells"] == 1.0 / 3 and a["dossier"]["settings"]["band_shift_cells"] == 0.0
