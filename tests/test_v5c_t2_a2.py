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


def write_group(d, plan, form, ratio, n, a, c, a2=None, c2=None, mw=None, floor_eps=1e-14, mod=None, status=None, W=None):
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
        w = 1.0 if W is None else np.asarray(W, float).reshape(n, n)      # a spatial weight of the tau terms
        u = base + w * (a * tau + c * tau ** 2) + (floor_eps if k == "floor" else 0.0)
        u2 = base + w * (a2 * tau + c2 * tau ** 2) + (floor_eps if k == "floor" else 0.0)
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
                 u2=u2, v2=np.zeros((n, n)), status=(status or {}).get(k, "DONE"), time_record=json.dumps(tr), dossier=json.dumps(dos))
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


G = "KA1_r1000_n32_p0"


def test_group_gate_mixed_runs(tmp_path, env):
    """E's (1) on #533: a run of another N / density ratio / position / form in the group makes the group gate fail;
    a floor run differing in more than tol makes the floor gate fail."""
    def one(k_bad, change):
        def mod(k, dos, tr):
            if k == k_bad:
                change(dos)
        return mod
    changes = {"N": lambda d: d["settings"].update(N=64),
               "ratio": lambda d: d["settings"].update(rho=[1.0, 0.01], ratio=100.0),
               "position": lambda d: d["settings"].update(band_shift_cells=1.0 / 3),
               "form": lambda d: d["scheme"].update(transport="TransportMA")}
    for name, ch in changes.items():
        res = run_case(tmp_path / ("g" + name), env, a=1.0, c=0.0, mod=one(2, ch))
        assert res["groups"][G]["tools"]["group"] != "OK", name
        res = run_case(tmp_path / ("f" + name), env, a=1.0, c=0.0, mod=one("floor", ch))
        assert res["groups"][G]["tools"]["floor"] != "OK", name
        assert set(words(res, G).values()) == {"L-i"}, name


def test_group_and_floor_gates_decide_the_word(tmp_path, env):
    """E's (2): the per-run gates all OK, only the group (or the floor) gate fails (another code) -> (L-i)."""
    for k_bad, which in ((2, "group"), ("floor", "floor")):
        def mod(k, dos, tr, k_bad=k_bad):
            if k == k_bad:
                dos["scheme"]["code"] = "other"
        res = run_case(tmp_path / ("c%s" % which), env, a=1.0, c=0.0, mod=mod)
        t = res["groups"][G]["tools"]
        assert all(g == "OK" for g in t["gates"].values()) and t[which] != "OK" and t["ok"] is False, which
        assert set(words(res, G).values()) == {"L-i"}, which


def test_not_done_run_is_not_read(tmp_path, env):
    """E's (3): one run not DONE (stopped / diverged) -> (L-i), though every gate is OK."""
    for k_bad in (1, "floor"):
        res = run_case(tmp_path / ("s%s" % k_bad), env, a=1.0, c=0.0, status={k_bad: "STOPPED"})
        t = res["groups"][G]["tools"]
        assert all(g == "OK" for g in t["gates"].values()) and t["group"] == "OK" and t["floor"] == "OK"
        assert t["ok"] is False and set(words(res, G).values()) == {"L-i"}


def _w(n, on=1.0, off=0.5):
    w = np.full(n * n, off)
    w[:3] = on                                                     # the largest weight once in each region
    return w


def test_l2_norm_is_its_own(tmp_path, env):
    """E's (4): with a non-uniform difference, the L2 row is the root mean square (not the max)."""
    res = run_case(tmp_path / "n", env, a=1.0, c=0.0, W=_w(32))
    r = res["groups"][G]["regions"]["帯"]
    dmax, dl2 = r["max"]["times"]["T"]["d"][0], r["L2"]["times"]["T"]["d"][0]
    m = int(regions(32, None)["帯"].sum())
    nz = (np.arange(32 * 32 * 2)[regions(32, None)["帯"]] < 32 * 32).sum()   # faces carrying u (v is 0)
    w = _w(32)[np.arange(32 * 32 * 2)[regions(32, None)["帯"]][:nz]]
    want = dmax * np.sqrt((w ** 2).sum() / m)
    assert dl2 < 0.9 * dmax and abs(dl2 - want) < 1e-9 * dmax


def test_small_region_is_not_read(tmp_path, env):
    """E's (5): a region of fewer than 10 faces -> (L-i) for that region, the others read."""
    from prototypes.mac_v3 import v5b_run as R
    saved = R._regions

    def small(n, f):
        g = regions(n, f)
        b = np.zeros_like(g["帯"])
        b[np.flatnonzero(g["帯"])[:9]] = True
        g["帯"] = b
        return g
    R._regions = small
    try:
        res = run_case(tmp_path / "r", env, a=1.0, c=0.0)
    finally:
        R._regions = saved
    r = res["groups"][G]["regions"]
    assert r["帯"].get("word", (None,))[0] == "L-i" and r["帯"]["faces"] == 9
    assert r["重い相の内部"]["max"]["word"][0] == "L-ii"


def test_t4_l2_and_none(tmp_path, env):
    """E's (6): T4 looks at L2 too (same max, other root mean square -> not OK); without the T4 runs it is None."""
    d = str(tmp_path / "w")
    write_group(d, env, "MA", 1000.0, 32, a=1.0, c=0.0, W=_w(32))
    res = A.read(d, ("A", "T4"))
    assert res["T4"]["ok"] is None and res["T4"]["max_rel_dev"] is None
    write_group(d, env, "MA", 1000.0, 32, a=1.0, c=0.0, mw=8, W=_w(32))
    write_group(d, env, "MA", 1000.0, 32, a=1.0, c=0.0, mw=64, W=_w(32, off=0.3))
    res = A.read(d, ("A", "T4"))
    mx = res["groups"]["MA_r1000_n32_p0_mw64"]["regions"]["帯"]["max"]["times"]["T"]["d"]
    mx0 = res["groups"]["MA_r1000_n32_p0"]["regions"]["帯"]["max"]["times"]["T"]["d"]
    assert np.allclose(mx, mx0, rtol=1e-9) and res["T4"]["ok"] is False


def test_shares_from_known_ratio(tmp_path, env):
    """E's (7) (C's minor 2 on #532): R = d_2/d_3 = 2 (first order only) -> (4-R)/R = 1, 2/R = 1; R = 4 (second
    order only) -> 0 and 1/2."""
    for (a, c), (s, b) in (((1.0, 0.0), (1.0, 1.0)), ((0.0, 50.0), (0.0, 0.5))):
        res = run_case(tmp_path / ("q%g" % a), env, a=a, c=c)
        t = res["groups"][G]["regions"]["帯"]["max"]["times"]["T"]
        assert abs(t["share_if_rest_2nd"] - s) < 1e-6 and abs(t["share_bound"] - b) < 1e-6


def test_shares_use_the_finest_pair(tmp_path, env):
    """E's S1 on #533 (7366316210): first and second order mixed, R changes with k; the share columns use the finest
    pair R = d_2/d_3 (hand computed from d), not d_1/d_2."""
    c = 2.0 / (TAU0 / 2)                                           # c tau_1^2 = 2 a tau_1 with a = 1: R varies with k
    res = run_case(tmp_path / "mix", env, a=1.0, c=c)
    t = res["groups"][G]["regions"]["帯"]["max"]["times"]["T"]
    d = t["d"]
    R = d[2] / d[3]
    assert abs(d[1] / d[2] - R) > 0.01 * R                         # the two pairs differ in this record
    assert abs(t["share_if_rest_2nd"] - (4 - R) / R) < 1e-9 and abs(t["share_bound"] - 2 / R) < 1e-9


def test_t4_not_read_is_none(tmp_path, env):
    """E's T2 on #533: T4 not read -> the record's T4.ok is None (never true): stage A only; and the T4 runs present
    but no region readable (every region under 10 faces, so no d to compare)."""
    d = str(tmp_path / "n")
    write_group(d, env, "MA", 1000.0, 32, a=1.0, c=0.0)
    write_group(d, env, "MA", 1000.0, 32, a=1.0, c=0.0, mw=8)
    write_group(d, env, "MA", 1000.0, 32, a=1.0, c=0.0, mw=64)
    res = A.read(d, ("A",))
    assert res["T4"]["ok"] is None and res["T4"]["max_rel_dev"] is None
    from prototypes.mac_v3 import v5b_run as R
    saved = R._regions

    def tiny(n, f):
        g = regions(n, f)
        for key in g:
            b = np.zeros_like(g[key])
            b[np.flatnonzero(g[key])[:5]] = True
            g[key] = b
        return g
    R._regions = tiny
    try:
        res = A.read(d, ("A", "T4"))
    finally:
        R._regions = saved
    assert res["T4"]["ok"] is None and res["T4"]["max_rel_dev"] is None


def test_default_tiers_without_c():
    """F's decision on #533 (7366091265): stage C is not run and e_k not read; the default tiers are A and T4."""
    import inspect
    assert inspect.signature(A.read).parameters["tiers"].default == ("A", "T4")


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
    ("G1 group N free", "{\"free\": [\"dt\", \"steps\", \"read2_step\"], \"relations\"",
     "{\"free\": [\"dt\", \"steps\", \"read2_step\", \"N\"], \"relations\""),
    ("G1' floor N free", "{\"free\": [\"tol\"]}", "{\"free\": [\"tol\", \"N\"]}"),
    ("G2 group ignored", " and grp[\"status\"] == \"OK\"", ""),
    ("G3 floor ignored", " and flo[\"status\"] == \"OK\"", ""),
    ("G4 DONE ignored", "all(\n            v[\"status\"] == \"DONE\" for v in L.values())", "True"),
    ("N1 L2 is max", "dc.norm(q[k] - q[k + 1], None, kind)", "dc.norm(q[k] - q[k + 1], None, \"max\")"),
    ("R1 small region", "if int(m.sum()) < 10:", "if int(m.sum()) < 0:"),
    ("T1 T4 max only", "for kind in (\"max\", \"L2\"):\n                if kind not in r", "for kind in (\"max\",):\n                if kind not in r"),
    ("T2 T4 None true", "return {\"ok\": None, \"max_rel_dev\": None}", "return {\"ok\": True, \"max_rel_dev\": None}"),
    ("S share bound", "\"share_bound\": 2 / Rr if Rr", "\"share_bound\": d[1] / d[2] if Rr"),
    ("S1 share bound d1/d2", "Rr = d[2] / d[3] if d[3] > 0 else None", "Rr = d[1] / d[2] if d[2] > 0 else None"),
    ("T2 T4 None true at the end", "return {\"ok\": None if m is None else m <= 0.05", "return {\"ok\": (m is None or m <= 0.05)"),
    ("T2' nothing compared is False", "return {\"ok\": None if m is None else m <= 0.05", "return {\"ok\": (m is not None and m <= 0.05)"),
    ("S share", "\"share_if_rest_2nd\": (4 - Rr) / Rr if Rr", "\"share_if_rest_2nd\": (4 - Rr) / 4 if Rr"),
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
    monkeypatch.setattr(A, "t4", mod.t4)
    env = A.load_plan()
    from prototypes.mac_v3 import v5b_run as R
    monkeypatch.setattr(R, "_regions", regions)
    failed = False
    for fn in (test_first_order_remains, test_second_order_only, test_split_over_read_times, test_line_at_ten_percent,
               test_gate_T_floor, test_t4_mw, test_width_includes_zero, test_group_gate_mixed_runs,
               test_group_and_floor_gates_decide_the_word, test_not_done_run_is_not_read, test_l2_norm_is_its_own,
               test_small_region_is_not_read, test_t4_l2_and_none, test_shares_from_known_ratio,
               test_shares_use_the_finest_pair, test_t4_not_read_is_none):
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
