"""#319 V-1: the fixed-MAC prototype (prototypes/mac_v1, outside the library) - the properties the controls rely on."""

import os

import numpy as np
import pytest

from prototypes.mac_v1.flows import Flow
from prototypes.mac_v1.mac import Grid, Integrator, StageSolver


def _rand(g, seed=0):
    rng = np.random.default_rng(seed)
    u, v = g.zeros()
    u[...] = rng.standard_normal(u.shape)
    v[...] = rng.standard_normal(v.shape)
    if not g.periodic:
        u[0], u[-1], v[:, 0], v[:, -1] = 0, 0, 0, 0
    return u, v


def _walls0(g, a, b):
    if not g.periodic:
        a[0], a[-1], b[:, 0], b[:, -1] = 0, 0, 0, 0
    return a, b


@pytest.mark.parametrize("periodic", [True, False])
def test_exact_solves_and_adjoint(periodic):
    g = Grid(16, periodic)
    u, v = _rand(g)
    xu, xv = g.helmholtz(u, v, 3.0, 0.7)
    lu, lv = g.lap(xu, xv)
    ru, rv = _walls0(g, 3.0 * xu - 0.7 * lu - u, 3.0 * xv - 0.7 * lv - v)
    assert max(np.abs(ru).max(), np.abs(rv).max()) < 1e-11
    pu, pv, _ = g.project(u, v)
    assert g.h * np.abs(g.div(pu, pv)).max() < 1e-12
    q = np.random.default_rng(1).standard_normal((16, 16))
    gu, gv = g.grad(q)
    assert abs((q * g.div(u, v)).sum() + (gu * u).sum() + (gv * v).sum()) < 1e-10      # D = -G^T


@pytest.mark.parametrize("periodic", [True, False])
def test_stage_solve_meets_both_equations(periodic):
    g = Grid(16, periodic)
    u, v = _rand(g, 2)
    S = StageSolver(g, 0.05, 1e-13)
    fu, fv = g.zeros()
    U, V, P = S.solve(u, v, fu, fv, 0.01)
    assert g.h * np.abs(g.div(U, V)).max() <= 1e-13
    lu, lv = g.lap(U, V)
    gu, gv = g.grad(P)
    ru, rv = _walls0(g, (U - u) / 0.01 - 0.05 * lu + gu, (V - v) / 0.01 - 0.05 * lv + gv)
    assert max(np.abs(ru).max(), np.abs(rv).max()) < 1e-9
    if periodic:
        assert S.iterations == [1]                     # Cahouet-Chabard is exact for the periodic case


def test_transport_free_stream_and_momentum():
    g = Grid(16, True)
    u, v = g.zeros()
    au, av = g.advect(u + 1.0, v + 0.37)
    assert np.abs(au).max() == 0.0 and np.abs(av).max() == 0.0
    fl = Flow("mix", g, 0.05)
    u, v = fl.velocity(0.3)
    au, av = g.advect(u, v)
    assert abs(au.sum()) < 1e-12 and abs(av.sum()) < 1e-12


def test_flows_are_discretely_divergence_free():
    for name, per in (("mix", True), ("box", False)):
        g = Grid(16, per)
        u, v = Flow(name, g, 0.05).velocity(0.4)
        assert g.h * np.abs(g.div(u, v)).max() < 1e-13


def _diffs(name, scheme, dts, T=0.25, n=16, **kw):
    g = Grid(n, name == "mix")
    fl = Flow(name, g, 0.05)
    out = []
    for dt in dts:
        I = Integrator(g, 0.05, fl.force, scheme=scheme, tol=1e-12 * fl.speed_ref(), **kw)
        u, v = fl.velocity(0.0)
        for s in range(int(round(T / dt))):
            u, v = I.step(u, v, s * dt, dt)
        out.append((u, v))
    d = [max(np.abs(out[k][0] - out[k + 1][0]).max(), np.abs(out[k][1] - out[k + 1][1]).max()) for k in range(len(out) - 1)]
    return [d[k] / d[k + 1] for k in range(len(d) - 1)]


def test_time_orders_of_the_switches():
    dts = (1 / 64, 1 / 128, 1 / 256)
    assert 3.3 <= _diffs("box", "sdirk2", dts)[0] <= 4.7
    assert 1.7 <= _diffs("box", "be", dts)[0] <= 2.5
    assert 3.3 <= _diffs("box", "sdirk2", dts, advect=False)[0] <= 4.7
    assert _diffs("box", "sdirk2", dts, advect=False, split=True)[0] <= 2.5      # K4: the wall splitting error
    fine = (1 / 128, 1 / 256, 1 / 512)                                           # explicit: past the pre-asymptotic dt
    assert 3.3 <= _diffs("mix", "heun", fine)[0] <= 4.7
    assert 1.7 <= _diffs("mix", "euler", fine)[0] <= 2.5
    assert 3.3 <= _diffs("mix", "ssprk32", fine)[0] <= 4.7                      # design/319 11.11
    assert 1.7 <= _diffs("mix", "euler2", fine)[0] <= 2.5
    assert 3.3 <= _diffs("box", "ssprk32", fine)[0] <= 4.7
    assert 1.7 <= _diffs("box", "euler2", fine)[0] <= 2.5


def test_rounding_scale_keeps_the_field_discrete():
    """11.11: the initial stream function x (1 +- 2^-50): still divergence free, walls 0, a rounding-size change."""
    from prototypes.mac_v1.controls import ETA
    for name, per in (("mix", True), ("box", False)):
        g = Grid(32, per)
        fl = Flow(name, g, 0.05)
        u, v = fl.velocity(0.0, 1 + ETA)
        u0, v0 = fl.velocity(0.0)
        assert g.h * np.abs(g.div(u, v)).max() < 1e-13
        d = max(np.abs(u - u0).max(), np.abs(v - v0).max())
        assert 0 < d < 1e-13


@pytest.mark.parametrize("power,want", [(2, "予測の内"), (1, "止める")])
def test_reader_on_synthetic_fields(monkeypatch, power, want):
    """The reading wiring (controls.verdicts) on fields with a known time error e = dt^power * s(x)."""
    from prototypes.mac_v1 import controls as K

    def fake_load(k, t):
        parts = dict(p.split("=") for p in k.split("|") if "=" in p)
        n, dt = int(parts["n"]), 1.0 / float(parts["dt"].split("/")[1])
        g = Grid(n, True)
        (xu, yu), (xv, yv) = g.face_positions()
        floor = "K5" in k
        e = dt ** power * (1.0 + 0.5 * np.sin(2 * np.pi * xu) * np.cos(2 * np.pi * yu))
        return (e + (1e-16 if floor else 0.0), dt ** power * np.cos(2 * np.pi * xv) + (1e-16 if floor else 0.0))

    monkeypatch.setattr(K, "load", fake_load)
    monkeypatch.setattr(K, "status_of", lambda k: "ok")
    rows = K.verdicts("K1a", "C", 0.01, ("K1a", "K5a"), K._reading_module())
    assert rows and all(r["verdict"] == want for r in rows), {r["verdict"] for r in rows}
    res = K.judge(rows, ["C"])["K1a|C"]
    assert res["condition_met"] is (want == "予測の内")


# --- PR #352 E's review: the reading never confirms on absent / failed inputs ----------------------------------------
def _write_fields(K, tmp_path, monkeypatch, power=2, floor=1e-16, skip=(), diverged=()):
    """Real field files (periodic C setting, nu 0.01) for K1a and K5a, written through ``_path``; records in RUNS."""
    monkeypatch.setattr(K, "FIELDS", str(tmp_path))
    K.RUNS.clear()
    cf = K.CONF["C"]
    for control in ("K1a", "K5a"):
        for n in cf["grids"]:
            g = Grid(n, True)
            (xu, yu), (xv, yv) = g.face_positions()
            for dt in cf["dts"]:
                k = K.key(control, "C", 0.01, n, dt)
                if k in skip:
                    continue
                e = dt ** power * (1.0 + 0.5 * np.sin(2 * np.pi * xu))
                add = floor if control == "K5a" else 0.0
                f = {"u_t%g" % t: e + add for t in cf["times"]}
                f.update({"v_t%g" % t: dt ** power * np.cos(2 * np.pi * xv) + add for t in cf["times"]})
                np.savez_compressed(K._path(k), key=np.array(k), **f)
                K.RUNS[k] = {"error": "diverged at step 3"} if k in diverged else {"steps": 1}


def test_floor_runs_absent_is_unreadable(tmp_path, monkeypatch):
    from prototypes.mac_v1 import controls as K

    k = K.key("K5a", "C", 0.01, 64, K.CONF["C"]["dts"][2])
    _write_fields(K, tmp_path, monkeypatch, skip=(k,))
    rows = K.verdicts("K1a", "C", 0.01, ("K1a", "K5a"), K._reading_module())
    n64 = [r for r in rows if r.get("n") == 64]
    assert n64 and all(r["verdict"] == "読めない（床が測れない）" for r in n64)
    res = K.judge(rows, ["C"])["K1a|C"]
    assert res["condition_met"] is False and "floor" in res["note"]       # not left out by the 1/4 rule
    assert K.k5(rows)["K5|K1a|C"]["condition_met"] is False


def test_k5_counts_per_region():
    from prototypes.mac_v1 import controls as K

    def row(reg, ratio, nu=0.05):
        return dict(control="K1a", conf="D", nu=nu, n=128, t=1.0, region=reg, norm="max", d=[1, 1, 1, ratio],
                    floor_max=1.0)
    rows = [row("band", 10, nu) for nu in (0.05, 0.18) for _ in range(2)] + [row("interior", 1e3) for _ in range(12)]
    res = K.k5(rows)["K5|K1a|D"]
    assert res["condition_met"] is False and res["per_region"]["band"] == (4, 4)


def test_a_diverged_record_is_not_read_even_with_an_old_file(tmp_path, monkeypatch):
    from prototypes.mac_v1 import controls as K

    k = K.key("K1a", "C", 0.01, 128, K.CONF["C"]["dts"][0])
    _write_fields(K, tmp_path, monkeypatch, diverged=(k,))
    assert os.path.exists(K._path(k)) and K.load(k, 0.125) is None
    rows = K.verdicts("K1a", "C", 0.01, ("K1a", "K5a"), K._reading_module())
    assert rows and all(r["verdict"] == "diverged" for r in rows)
    res = K.judge(rows, ["C"])["K1a|C"]
    assert res["condition_met"] is False and "diverged" in res["note"]


def test_judge_conditions_and_k5(tmp_path, monkeypatch):
    from prototypes.mac_v1 import controls as K

    _write_fields(K, tmp_path, monkeypatch)
    R = K._reading_module()
    rows = K.verdicts("K1a", "C", 0.01, ("K1a", "K5a"), R)
    assert K.judge(rows, ["C"])["K1a|C"]["condition_met"] is True
    assert K.k5(rows)["K5|K1a|C"]["condition_met"] is True
    fake = [dict(r, control="K3a|0.003") for r in rows]                   # eps 0.003: a "予測の内" row fails it
    assert K.judge(fake, ["C"])["K3a|0.003|C"]["condition_met"] is False
    fake = [dict(r, control="K2a") for r in rows]
    assert K.judge(fake, ["C"])["K2a|C"]["condition_met"] is False
    _write_fields(K, tmp_path, monkeypatch, floor=1e-6)                     # a large floor: unreadable, K5 not met
    rows = K.verdicts("K1a", "C", 0.01, ("K1a", "K5a"), R)
    assert K.judge(rows, ["C"])["K1a|C"]["condition_met"] is False
    assert K.k5(rows)["K5|K1a|C"]["condition_met"] is False


def test_a_field_file_of_another_key_is_not_read(tmp_path, monkeypatch):
    from prototypes.mac_v1 import controls as K

    monkeypatch.setattr(K, "FIELDS", str(tmp_path))
    K.RUNS.clear()
    k = K.key("K1a", "C", 0.01, 64, 1 / 512)
    K.RUNS[k] = {"steps": 1}
    np.savez_compressed(K._path(k), key=np.array("another"), u_t0=np.zeros(2), v_t0=np.zeros(2))
    assert K.load(k, 0) is None


def _rows_with_rounding(K, tmp_path, monkeypatch, round_floor, skip_r=False):
    """K1a fields with a dt^2 error and, for the rounding floor runs, a constant offset ``round_floor``."""
    monkeypatch.setattr(K, "FIELDS", str(tmp_path))
    K.RUNS.clear()
    cf = K.CONF["C"]
    for control, off in (("K1a", 0.0), ("K5a", 0.0), ("K1a_r1", round_floor), ("K1a_r2", -round_floor)):
        if skip_r and control == "K1a_r2":
            continue
        for n in cf["grids"]:
            g = Grid(n, True)
            (xu, yu), (xv, yv) = g.face_positions()
            for dt in cf["dts"]:
                k = K.key(control, "C", 0.01, n, dt)
                f = {"u_t%g" % t: dt ** 2 * (1.0 + 0.5 * np.sin(2 * np.pi * xu)) + off for t in cf["times"]}
                f.update({"v_t%g" % t: dt ** 2 * np.cos(2 * np.pi * xv) + off for t in cf["times"]})
                np.savez_compressed(K._path(k), key=np.array(k), **f)
                K.RUNS[k] = {"steps": 1}
    return K.verdicts("K1a", "C", 0.01, K.FLOOR_A, K._reading_module())


def test_rounding_floor_enters_and_its_absence_is_unreadable(tmp_path, monkeypatch):
    from prototypes.mac_v1 import controls as K

    rows = _rows_with_rounding(K, tmp_path, monkeypatch, 0.0)
    assert all(r["verdict"] == "予測の内" for r in rows)
    rows = _rows_with_rounding(K, tmp_path, monkeypatch, 1e-6)               # a large rounding floor: unreadable
    assert all(r["verdict"].startswith("読めない") for r in rows)
    assert all(r["verdict_tolerance_floor"] == "予測の内" for r in rows)
    rows = _rows_with_rounding(K, tmp_path, monkeypatch, 0.0, skip_r=True)  # 11.11 (4a): one floor run absent
    assert all(r["verdict"] == "読めない（床が測れない）" for r in rows)


def test_unreadable_rows_that_failed_without_the_rounding_floor_are_kept():
    """11.11 (4c): a row unreadable with the new floor whose reading without it did not meet the condition."""
    from prototypes.mac_v1 import controls as K

    base = dict(control="K2a", conf="D", nu=0.05, n=64, t=1.0, norm="max")
    rows = [dict(base, region="band", verdict="止める", verdict_tolerance_floor="止める") for _ in range(7)]
    rows.append(dict(base, region="band", verdict="読めない（r・q：床の 30 倍未満）", verdict_tolerance_floor="予測の内"))
    res = K.judge(rows, ["D"])["K2a|D"]
    assert res["condition_met"] is False and "4c" in res["note"]
    rows[-1]["verdict_tolerance_floor"] = "止める"
    assert K.judge(rows, ["D"])["K2a|D"]["condition_met"] is True


def test_explicit_control_path_uses_the_rounding_floor_and_is_judged(tmp_path, monkeypatch):
    """PR #355 E's minor 1: the 11.11 explicit controls read with FLOOR_B_SSP (rounding floor only) and are judged."""
    from prototypes.mac_v1 import controls as K

    assert K.FLOOR_B_SSP["tol"] is None and len(K.FLOOR_B_SSP["round"]) == 2
    monkeypatch.setattr(K, "FIELDS", str(tmp_path))
    K.RUNS.clear()
    cf = K.CONF["C"]
    for control, off in (("K1b_ssp", 0.0), ("K1b_ssp_r1", 1e-6), ("K1b_ssp_r2", -1e-6)):
        for n in cf["grids"]:
            g = Grid(n, True)
            (xu, yu), (xv, yv) = g.face_positions()
            for dt in cf["dts"]:
                k = K.key(control, "C", 0.0, n, dt)
                f = {"u_t%g" % t: dt ** 2 * (1.0 + 0.5 * np.sin(2 * np.pi * xu)) + off for t in cf["times"]}
                f.update({"v_t%g" % t: dt ** 2 * np.cos(2 * np.pi * xv) + off for t in cf["times"]})
                np.savez_compressed(K._path(k), key=np.array(k), **f)
                K.RUNS[k] = {"steps": 1}
    rows = K.verdicts("K1b_ssp", "C", 0.0, K.FLOOR_B_SSP, K._reading_module())
    assert rows and all(r["verdict"].startswith("読めない") for r in rows)     # the rounding floor is used
    assert K._requirement("K1b_ssp")("予測の内") and K._requirement("K2b_e2")("止める")
    assert K._requirement("K3b_ssp|0.01")("止める") and not K._requirement("K3b_ssp|0.003")("予測の内")
    assert K.judge(rows, ["C"])["K1b_ssp|C"]["condition_met"] is False
    del K.RUNS[K.key("K1b_ssp_r2", "C", 0.0, 64, cf["dts"][0])]               # (4a): a floor run absent
    rows = K.verdicts("K1b_ssp", "C", 0.0, K.FLOOR_B_SSP, K._reading_module())
    assert all(r["verdict"] == "読めない（床が測れない）" for r in rows if r.get("n") == 64)


# --- the main V-1 reading (prototypes/mac_v1/v1.py, design/319 10.6) -------------------------------------------------
def _v1_fields(K, tmp_path, monkeypatch, power=2, diverged=(), absent=()):
    monkeypatch.setattr(K, "FIELDS", str(tmp_path))
    K.RUNS.clear()
    cf = K.CONF["C"]
    for control, off in (("V1", 0.0), ("V1t13", 0.0), ("V1_r1", 1e-17), ("V1_r2", -1e-17),
                         ("K1a", 0.0), ("K5a", 0.0), ("K1a_r1", 1e-17), ("K1a_r2", -1e-17)):
        for n in cf["grids"]:
            g = Grid(n, True)
            (xu, yu), (xv, yv) = g.face_positions()
            for dt in cf["dts"]:
                k = K.key(control, "C", 0.01, n, dt)
                if k in absent:
                    continue
                f = {"u_t%g" % t: dt ** power * (1.0 + 0.5 * np.sin(2 * np.pi * xu)) + off for t in cf["times"]}
                f.update({"v_t%g" % t: dt ** power * np.cos(2 * np.pi * xv) + off for t in cf["times"]})
                np.savez_compressed(K._path(k), key=np.array(k), **f)
                K.RUNS[k] = {"error": "diverged at step 2"} if k in diverged else {"steps": 1}


@pytest.mark.parametrize("case,want", [("dt2", "予測の内"), ("dt1", "悪い側の外れ（止める）"),
                                       ("diverged", "不成立（止める）：本が発散した"),
                                       ("absent", "確かめられない（本の欠け）")])
def test_main_reading_conclusion(tmp_path, monkeypatch, case, want):
    from prototypes.mac_v1 import controls as K
    from prototypes.mac_v1 import v1

    k = K.key("V1", "C", 0.01, 128, K.CONF["C"]["dts"][0])
    _v1_fields(K, tmp_path, monkeypatch, power=1 if case == "dt1" else 2,
               diverged=(k,) if case == "diverged" else (), absent=(k,) if case == "absent" else ())
    rows = K.verdicts("V1", "C", 0.01, v1.FLOOR_V1, K._reading_module())
    for r in rows:
        r["row"] = "C1"
    assert v1.conclusion(rows, K.RUNS)["C1"]["reading"] == want


def test_main_reading_floor_absent_is_not_confirmed(tmp_path, monkeypatch):
    from prototypes.mac_v1 import controls as K
    from prototypes.mac_v1 import v1

    _v1_fields(K, tmp_path, monkeypatch, absent=(K.key("V1_r2", "C", 0.01, 64, K.CONF["C"]["dts"][1]),))
    rows = K.verdicts("V1", "C", 0.01, v1.FLOOR_V1, K._reading_module())
    for r in rows:
        r["row"] = "C1"
    assert v1.conclusion(rows, K.RUNS)["C1"]["reading"].startswith("確かめられない")


def test_lid_and_carry_split_reach_the_same_steady_state():
    """B1/B2 smoke: the lid-driven box (N = 16) is steady and the carried-pressure split agrees with the coupled form."""
    from prototypes.mac_v1.flows import lid_profile
    out = {}
    for split in (False, "carry"):
        g = Grid(16, False, lid=lid_profile(16))
        fl = Flow("lid", g, 0.1)
        I = Integrator(g, 0.1, fl.force, tol=1e-12, split=split)
        u, v = g.zeros()
        dt = 0.5 / 16
        for s in range(5000):
            un, vn = I.step(u, v, s * dt, dt)
            ch = max(np.abs(un - u).max(), np.abs(vn - v).max()) / dt
            u, v = un, vn
            if ch <= 1e-9:
                break
        assert ch <= 1e-9
        out[split] = u
    assert np.abs(out[False] - out["carry"]).max() < 1e-6


# --- PR #356 E's minor 2: every branch of the main reading ------------------------------------------------------------
def _row(verdict, region="all", tolv=None, row="C1"):
    return dict(control="V1", conf="C", nu=0.01, n=64, t=0.5, region=region, norm="max", row=row, verdict=verdict,
                verdict_tolerance_floor=tolv if tolv is not None else verdict)


def test_conclusion_branches():
    from prototypes.mac_v1 import v1

    ok = [_row("予測の内") for _ in range(8)]
    assert v1.conclusion(ok, {})["C1"]["reading"] == "予測の内"
    assert v1.conclusion([], {})["C1"]["reading"].startswith("確かめられない")             # no rows
    one_bad = ok[:6] + [_row("読めない（φ3：床の 300 倍未満）")] * 2                         # 2 / 8: left out
    assert v1.conclusion(one_bad, {})["C1"]["reading"] == "予測の内"
    many = ok[:5] + [_row("読めない（φ3：床の 300 倍未満）")] * 3                            # 3 / 8 > 1/4
    assert v1.conclusion(many, {})["C1"]["reading"].startswith("確かめられない")
    floorless = ok[:7] + [_row("読めない（床が測れない）")]                                  # never left out
    assert v1.conclusion(floorless, {})["C1"]["reading"].startswith("確かめられない")
    c4 = ok[:7] + [_row("読めない（r・q：床の 30 倍未満）", tolv="確かめられない")]          # (4c)
    assert v1.conclusion(c4, {})["C1"]["reading"].startswith("確かめられない")
    unconfirmed = ok[:7] + [_row("確かめられない")]
    assert v1.conclusion(unconfirmed, {})["C1"]["reading"] == "確かめられない"
    assert v1.conclusion(ok[:7] + [_row("止める")], {})["C1"]["reading"].startswith("悪い側")
    assert v1.conclusion(ok[:7] + [_row("diverged")], {})["C1"]["reading"].startswith("不成立")
    band = [_row("止める", region="band", row="D2")] + [_row("予測の内", region="interior", row="D1")]
    c = v1.conclusion(band, {})
    assert c["D2"]["reading"].startswith("悪い側") and c["D1"]["reading"] == "予測の内"


def test_a_rows_against_the_planned_list():
    from prototypes.mac_v1 import controls as K
    from prototypes.mac_v1 import v1

    ok_i = [{"n": 64, "item": "x", "mean_change": 0.0, "field_max": 1.0, "bound": 1e-14}]
    cfg = K.CONF["C"]
    periodic = {K.key("V1", "C", nu, n, dt): {"divergence_max": 1e-13, "a2_ii_ratio_max": 0.5,
                                               "a2_delta_final": 2e-12 * (1 + 0.1 * k), "helmholtz_solves": 100}
                for nu in K.NU[("a", "C")] for n in cfg["grids"] for k, dt in enumerate(cfg["dts"])}
    box = {"V1|D|nu=0.05|n=64|dt=1/1024": {"divergence_max": 1e-13}}
    planned = list(periodic) + list(box)
    good = {**periodic, **box}
    a = v1.a_rows(good, planned, a2i=ok_i)
    assert a["A1"] == "予測の内" and a["A2"] == "予測の内"
    miss = dict(good)
    del miss[planned[0]]
    assert v1.a_rows(miss, planned, a2i=ok_i)["A2"].startswith("確かめられない")       # an absent periodic run
    assert v1.a_rows(dict(good, **{planned[-1]: {"error": "diverged"}}), planned, a2i=ok_i)["A1"].startswith("不成立")
    big = dict(good, **{planned[0]: dict(periodic[planned[0]], a2_ii_ratio_max=2.0)})       # A2-ii over
    assert v1.a_rows(big, planned, a2i=ok_i)["A2"].startswith("悪い側")
    bad_i = [dict(ok_i[0], mean_change=1e-12)]                                              # A2-i over
    assert v1.a_rows(good, planned, a2i=bad_i)["A2"].startswith("悪い側")
    dep = dict(good, **{planned[0]: dict(periodic[planned[0]], a2_delta_final=1e-9)})       # A2-iii only
    assert v1.a_rows(dep, planned, a2i=ok_i)["A2"] == "確かめられない（A2-iii）"
    d3 = "D3|D|nu=0.05|n=64|dt=1/1024"                                                    # record only: not counted
    r = v1.a_rows(dict(good, **{d3: {"error": "diverged"}}), planned + [d3], a2i=ok_i)
    assert r["A1"] == "予測の内" and r["record_only_missing_or_diverged"] == [d3]


def test_overall_and_b1_and_e1_and_c4():
    from prototypes.mac_v1 import v1

    c = {k: {"reading": "予測の内"} for k in ("C1", "D1", "D2")}
    a = {"A1": "予測の内", "A2": "予測の内"}
    assert v1.overall(c, a, "予測の内")["V-1"] == "成立"
    assert v1.overall(c, a, "確かめられない")["V-1"] == "確かめられない"
    assert v1.overall(c, dict(a, A2="悪い側の外れ（止める）"), "予測の内")["V-1"] == "不成立（止める）"
    assert v1.b1_row({}) .startswith("確かめられない")
    assert v1.b1_row({"B1|x": {"reading": "予測の内"}, "B2|x": {"reading": "外れ"}}) == "予測の内"
    assert v1.b1_row({"B1|x": {"reading": "不成立（発散）"}}).startswith("不成立")
    e = v1.e1_reading([{"iterations": 6}, {"iterations": 14}])
    assert e["reading"].startswith("外れ")
    assert v1.e1_reading([{"iterations": 6}, {"iterations": 8}])["reading"] == "予測の内"
    assert v1._c4([None, None])["reading"].startswith("確かめられない")
    assert v1._c4([{"all": {"L2": 4.0, "max": 4.0}}, {"all": {"L2": 1.0, "max": 1.0}}])["reading"] == "予測の内"


def test_read_end_to_end_wiring(tmp_path, monkeypatch):
    """PR #356 E's minor 2: read() maps the band to D2, uses the planned list and the real B1 row, and builds V-1."""
    import json as _json
    from prototypes.mac_v1 import controls as K
    from prototypes.mac_v1 import v1

    planned = [j["key"] for j in v1.jobs()]
    runs = {k: {"divergence_max": 1e-13, "a2_ii_ratio_max": 0.1, "a2_delta_final": 1e-13, "helmholtz_solves": 10}
            for k in planned[1:]}                                            # the first planned run is absent
    rec = tmp_path / "main.json"
    rec.write_text(_json.dumps({"meta": {}, "runs": runs}))
    monkeypatch.setattr(v1, "RECORDS", str(rec))
    monkeypatch.setattr(v1, "READ_OUT", str(tmp_path / "out.json"))
    monkeypatch.setattr(K, "RECORDS", str(tmp_path / "none.json"))

    def fake_verdicts(control, c, nu, fc, R):
        regs = ("all",) if c == "C" else ("band", "interior")
        return [dict(control=control, conf=c, nu=nu, n=64, t=0.5, region=reg, norm="max",
                     verdict="止める" if reg == "band" else "予測の内", verdict_tolerance_floor="予測の内")
                for reg in regs]
    monkeypatch.setattr(K, "verdicts", fake_verdicts)
    for name in ("spatial", "absolute", "f_rows"):
        monkeypatch.setattr(v1, name, lambda runs: {})
    monkeypatch.setattr(v1, "e1", lambda: [{"iterations": 6}])
    monkeypatch.setattr(v1, "a2_i", lambda: [{"n": 64, "item": "x", "mean_change": 0.0, "field_max": 1.0,
                                              "bound": 1e-14}])
    out = v1.read()
    assert out["conclusion"]["D2"]["reading"].startswith("悪い側") and out["conclusion"]["D1"]["reading"] == "予測の内"
    assert out["A"]["A1"].startswith("確かめられない") and out["A"]["missing"] == [planned[0]]
    assert out["B1_row"].startswith("確かめられない")                           # no lid fields: B not confirmed
    assert out["V-1"]["V-1"] == "不成立（止める）"


def test_lid_run_stops_a_finite_blow_up(tmp_path, monkeypatch):
    from prototypes.mac_v1 import controls as K
    from prototypes.mac_v1 import mac
    from prototypes.mac_v1 import v1

    monkeypatch.setattr(K, "FIELDS", str(tmp_path))
    monkeypatch.setattr(mac.Integrator, "step", lambda self, u, v, t, dt: (u + 5e3, v))
    j = dict(key="B1|lid|nu=4|n=16|c=0.5", lid=True, flow="lid", nu=4.0, n=16, dt=0.5 / 16, c=0.5, tol=1e-10,
             kw=dict(scheme="sdirk2", advect=True, split=False))
    r = v1.run_lid(j)
    assert r.get("error", "").startswith("diverged")


def test_main_floor_tol_excludes_the_k1a_floor(tmp_path, monkeypatch):
    """PR #356 C's important 1: a first-order group whose rows become unreadable through a large K1a floor is not
    left out by (4c): the reading without the rounding floor uses the main run's own tolerance floor only."""
    from prototypes.mac_v1 import controls as K
    from prototypes.mac_v1 import v1

    monkeypatch.setattr(K, "FIELDS", str(tmp_path))
    K.RUNS.clear()
    cf = K.CONF["C"]
    for nu in K.NU[("a", "C")]:
        for control in ("V1", "V1t13", "V1_r1", "V1_r2", "K1a", "K5a", "K1a_r1", "K1a_r2"):
            for n in cf["grids"]:
                g = Grid(n, True)
                (xu, yu), (xv, yv) = g.face_positions()
                for dt in cf["dts"]:
                    k = K.key(control, "C", nu, n, dt)
                    p = 1 if (nu == 0.01 and n == 64) else 2                # one first-order group
                    off = 1.0 if (control == "K5a" and nu == 0.01 and n == 64) else 0.0   # a large K1a floor there
                    f = {"u_t%g" % t: dt ** p * (1.0 + 0.5 * np.sin(2 * np.pi * xu)) + off for t in cf["times"]}
                    f.update({"v_t%g" % t: dt ** p * np.cos(2 * np.pi * xv) + off for t in cf["times"]})
                    np.savez_compressed(K._path(k), key=np.array(k), **f)
                    K.RUNS[k] = {"steps": 1}
    R = K._reading_module()
    rows = []
    for nu in K.NU[("a", "C")]:
        rows += K.verdicts("V1", "C", nu, v1.FLOOR_V1, R)
    for r in rows:
        r["row"] = "C1"
    bad = [r for r in rows if r["nu"] == 0.01 and r["n"] == 64]
    assert bad and all(r["verdict"].startswith("読めない") for r in bad)
    assert all(r["verdict_tolerance_floor"] == "止める" for r in bad)          # own floor: still read as stop
    assert not v1.conclusion(rows, K.RUNS)["C1"]["reading"] == "予測の内"


def test_same_point_comparison_on_exact_fields(tmp_path, monkeypatch):
    """F at the same points: the error fields are made against each representation's exact values first, so an exact
    prototype field and an exact current field give 0 at the common points."""
    from prototypes.mac_v1 import controls as K
    from prototypes.mac_v1 import v1
    from prototypes.mac_v1.flows import Flow

    n, nu, dt, t = 16, 0.05, 1 / 1024, 0.5
    monkeypatch.setattr(K, "FIELDS", str(tmp_path))
    monkeypatch.setattr(v1, "CURRENT_FIELDS", str(tmp_path))
    K.RUNS.clear()
    k = K.key("V1", "D", nu, n, dt)
    g = Grid(n, False)
    u, v = Flow("box", g, nu).velocity(t)
    np.savez_compressed(K._path(k), key=np.array(k), **{"u_t%g" % t: u, "v_t%g" % t: v})
    K.RUNS[k] = {"steps": 1}
    from cases.r0_box_exact import cell_averages
    ue, ve = cell_averages(n, t)
    name = "case-box_cfl-%s_n-%d_nu-%s.npz" % (repr(dt * 4 * n), n, nu)
    np.savez_compressed(tmp_path / name, **{"t%g" % t: np.stack([ue, ve])})
    r = v1.same_point_errors("box", nu, n, dt, t)
    assert r is not None and r["current_file"] == name
    for where in ("cell", "face"):                     # PR #359 C's important 1: two error-free methods give 0 at both
        assert r[where]["prototype"]["max"] < 1e-14 and r[where]["current"]["max"] < 1e-14


def test_t1_bands_distance():
    """design/319 10.15 T1: the distance from the nearest wall, and the bands cover [0, 0.5]."""
    from prototypes.mac_v1 import t1_bands as T

    assert T._dist(np.array(0.0), np.array(0.3)) == 0.0 and abs(T._dist(np.array(0.5), np.array(0.5)) - 0.5) < 1e-15
    assert T.BANDS[0] == 0.0 and T.BANDS[-1] == 0.5 and len(T.BANDS) == 9


def test_t1_bands_error_free_fields_give_zero():
    """PR #374 C's minor 4 (design/319 12.7): error-free fields give 0 in every band (both methods); T1' against the
    exact point values gives the face-average / point-value difference only."""
    from prototypes.mac_v1 import t1_bands as T
    from prototypes.mac_v1 import v1

    n, nu, t = 16, 0.05, 0.5
    f = v1._exact("box", n, nu, t)
    cur = v1._exact_cells("box", nu, n, t)
    r = T.bands_from(f, cur, nu, n, t)
    assert all(b["prototype"] == 0.0 and b["current"] == 0.0 for b in r["bands"])
    assert all(0.0 < b["prototype_point"] < 0.05 for b in r["bands"])     # (h^2/24) d2u/dtau2, N = 16


def test_v1b_e7_and_list():
    """design/319 15: E-7's force against finite differences, the wall's d2u/dn2, and the run lists (58 + 48)."""
    import math

    from cases import r0_box_e7 as E
    from cases import r0t_v1_b as B
    from prototypes.mac_v1 import v1b

    c = E.check(0.18)
    assert c["force"] < 1e-6 and c["divergence"] < 1e-6
    x, t, h = 0.37, 0.5, 1e-3
    d2 = (E.velocity(x, 2 * h, t)[0] - 2 * E.velocity(x, h, t)[0] + E.velocity(x, 0.0, t)[0]) / h ** 2
    assert abs(d2 / (6 * math.pi ** 3 * math.sin(math.pi * x) ** 3 * E._A(t)[0]) - 1) < 1e-3
    assert len(v1b.jobs()) == 62 and len(B.jobs("V1b-C1")) == 48
    fa = E.force_face_avg(8, t, 0.05)
    assert fa[0].shape == (9, 8) and fa[1].shape == (8, 9)


def test_r0t_v1_b_keeps_failed_runs(tmp_path, monkeypatch):
    """PR #397 E's important 1: a failed current run stays in the records with its key and is not run again."""
    import json as _json

    from cases import r0t_v1_b as B

    calls = []

    def fake_run(**kw):
        calls.append(kw["n"])
        if kw["n"] == 64:
            raise RuntimeError("injected")
        return {"errors": [{"max": 1.0}], "fields": {}, "seconds": 0.0}
    monkeypatch.setattr(B, "run", fake_run)
    monkeypatch.setattr(B, "FIELDS", str(tmp_path / "f"))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "docs" / "figures").mkdir(parents=True)
    monkeypatch.setattr(B, "jobs", lambda w: [dict(case="box7", nu=0.05, n=n, cfl=0.1, t_ends=(0.5,)) for n in (32, 64, 128)])

    class P:                                                  # an in-process pool
        def __init__(self, *a):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def imap_unordered(self, f, it):
            return map(f, it)

    import multiprocessing as mp
    monkeypatch.setattr(mp, "get_context", lambda *_: type("C", (), {"Pool": P}))
    monkeypatch.setattr("sys.argv", ["x", "V1b-C1"])
    B.main()
    recs = _json.load(open(tmp_path / "docs" / "figures" / "r0t_v1_b_V1b-C1.json"))
    assert len(recs) == 3 and sum(1 for r in recs if r.get("error")) == 1 and all("key" in r for r in recs)
    calls.clear()
    B.main()                                                  # a restart runs nothing again
    assert calls == []


def test_v1b_read_regions_and_references():
    """V-1b's reading: the regions (components disjoint, inside the band; the 8 distance bands cover every non-wall
    unknown), the exact face averages equal the flow's initial face values, error-free fields give 0."""
    from prototypes.mac_v1 import v1b_read as V
    from prototypes.mac_v1.flows import Flow
    from prototypes.mac_v1.mac import Grid

    for regs, n in ((V.face_regions(16), 16), (V.cell_regions(16), 16)):
        for c in (0, 1):
            par, nor, band = regs["band_parallel"][c], regs["band_normal"][c], regs["band"][c]
            assert not (par & nor).any() and not (par & ~band).any() and not (nor & ~band).any()
            dist = sum(regs["dist%d" % k][c].astype(int) for k in range(8))
            assert dist.max() == 1
    g = Grid(16, False)
    u, v = Flow("box7", g, 0.05).velocity(0.3)
    eu, ev = V.exact_faces(16, 0.3, "average")
    assert np.abs(u - eu).max() < 1e-14 and np.abs(v - ev).max() < 1e-14


def test_v1b_read_current_extrapolation(tmp_path, monkeypatch):
    """15.4: a field u = exact + a dt gives p0 = p1 = 1, the premises met, the extrapolated field exact."""
    from prototypes.mac_v1 import v1b_read as V

    n, nu, t = 16, 0.05, 0.5
    ex = np.stack(V.exact_cells(n, t, "average"))
    recs = {}
    monkeypatch.setattr(V, "CUR_FIELDS", str(tmp_path))
    for dt in (1 / 1024, 1 / 2048, 1 / 4096, 1 / 8192):
        k = V._cur_key("box7", nu, n, dt)
        recs[k] = {"key": k, "usable": True}
        np.savez(tmp_path / (k.replace("|", "_").replace("=", "-") + ".npz"), **{"t%g" % t: ex + 3.0 * dt})
    ext, prem, st = V.cur_extrapolated(recs, "box7", nu, n, t)
    assert st == "ok" and np.abs(ext - ex).max() < 1e-12
    p = prem["average|interior|max"]
    assert abs(p["p0"] - 1) < 1e-9 and p["premise0"] and p["premise1"]


def test_v1b_read_k2_first_order_passes(tmp_path, monkeypatch):
    """K2': fields u = exact + a dt (first order) give r = 2 in every row -> passes; P1 with u = exact + b dt^2 and
    floor runs at the rounding level -> D1b / D2b r = 4."""
    from prototypes.mac_v1 import controls as K
    from prototypes.mac_v1 import v1b_read as V

    monkeypatch.setattr(K, "FIELDS", str(tmp_path))
    K.RUNS.clear()
    R = K._reading_module()
    nu = 0.05
    for n in (64, 128):
        ex = {t: V.exact_faces(n, t, "average") for t in V.TIMES}
        for ctl, f in (("K2p", lambda dt: 3.0 * dt), ("P1", lambda dt: 50.0 * dt * dt)):
            for dt in V.DTS:
                k = K.key(ctl, "E7", nu, n, dt)
                K.RUNS[k] = {"key": k}
                arrs = {}
                for t in V.TIMES:
                    arrs["u_t%g" % t], arrs["v_t%g" % t] = ex[t][0] + f(dt) * (1 + 0 * ex[t][0]), ex[t][1] + f(dt)
                np.savez(K._path(k), key=np.array(k), **arrs)
        for ctl, eps in (("F13", 1e-15), ("Fr1", 2e-15), ("Fr2", -2e-15)):
            k = K.key(ctl, "E7", nu, n, V.DTS[-1])
            K.RUNS[k] = {"key": k}
            arrs = {}
            for t in V.TIMES:
                arrs["u_t%g" % t] = ex[t][0] + 50.0 * V.DTS[-1] ** 2 + eps
                arrs["v_t%g" % t] = ex[t][1] + 50.0 * V.DTS[-1] ** 2 + eps
            np.savez(K._path(k), key=np.array(k), **arrs)
    k2 = V.time_rows("K2p", nu, R)
    assert k2 and all(r["verdict"] == "通る" for r in k2)
    p1 = V.time_rows("P1", nu, R)
    assert p1 and all(abs(x - 4) < 1e-6 for r in p1 for x in r["r"])
    assert {r["row"] for r in p1} == {"D1b", "D2b"}
    K.RUNS.clear()


def test_v1b_read_premise_first_and_current_failures(monkeypatch):
    """PR #400 C: D4b reads only values whose grids meet the 1 % premise (no stop from unread values); a failed
    current run stops the conclusion; an incomplete current list is not "成り立つ"."""
    from prototypes.mac_v1 import v1b_read as V

    def fake(nu, t, force, ok=False, ratio=2.0):
        out = {}
        for n in (32, 64, 128):
            e = {k: {"max": {32: 1.0, 64: 1.0 / ratio, 128: 1.0 / ratio ** 2}[n]} for k in ("band", "interior")}
            out[n] = {"point": e, "average": e, "A": 1.0,
                      "time_premise": {r: {"band": {"max": ok, "rms": ok}} for r in ("point", "average")}}
        return out
    monkeypatch.setattr(V, "proto_errors", lambda nu, t, f: fake(nu, t, f, ok=False))
    r = V.d4b(0.05, 0.5)
    assert r["reading"] == "確かめられない（時間の誤差が残る）" and r["values_not_read"] == 4
    monkeypatch.setattr(V, "proto_errors", lambda nu, t, f: fake(nu, t, f, ok=True))
    assert V.d4b(0.05, 0.5)["reading"] == "成り立たない（止める）"
    base = {"W0": {"table_reproduced": True, "premise_line_met": True}, "errors": {},
            "D1b": {"reading": "予測の内"}, "D2b": {"reading": "予測の内"}, "K2p": {"pass": {"band": True, "interior": True}},
            "D4b": {"x": {"reading": "予測の内"}}, "current_records": {"count": 48, "errors": []}}
    assert V.conclusion(base) == "成り立つ"
    assert V.conclusion(dict(base, current_records={"count": 48, "errors": ["k"]})).startswith("成り立たない")
    assert V.conclusion(dict(base, current_records={"count": 47, "errors": []})).startswith("確かめられない")


def test_v1b_read_nonfinite_current_and_p3_premise(tmp_path, monkeypatch):
    """PR #400 E: a current record with non-finite errors (no exception) stops the conclusion; P3 takes the same grid's
    P1 / P2 premise, and a missing dt = 1/8192 run leaves it unmet (no ratio)."""
    from prototypes.mac_v1 import controls as K
    from prototypes.mac_v1 import v1b_read as V

    assert V._nonfinite({"errors": [{"max": float("nan"), "L2": 1.0}]})
    base = {"W0": {"table_reproduced": True, "premise_line_met": True}, "errors": {},
            "D1b": {"reading": "予測の内"}, "D2b": {"reading": "予測の内"}, "K2p": {"pass": {"band": True, "interior": True}},
            "D4b": {"x": {"reading": "予測の内"}}, "current_records": {"count": 48, "errors": [], "non_finite": ["k"]}}
    assert V.conclusion(base).startswith("成り立たない")
    monkeypatch.setattr(K, "FIELDS", str(tmp_path))
    K.RUNS.clear()
    nu, t, n = 0.05, 0.5, 64
    ex = V.exact_faces(n, t, "average")
    for ctl, flow, dts in (("P1", "E7", (V.DTS[-1],)), ("P3", "E7f", (V.DTS[-1],))):     # P1's 1/8192 is missing
        for dt in dts:
            k = K.key(ctl, flow, nu, n, dt)
            K.RUNS[k] = {"key": k}
            np.savez(K._path(k), key=np.array(k), **{"u_t%g" % t: ex[0] + 1e-3, "v_t%g" % t: ex[1] + 1e-3})
    pe = V.proto_errors(nu, t, "average")
    assert pe[n] is not None and pe[n]["time_premise"] is None and not V._prem(pe[n], "point", "band")
    K.RUNS.clear()


def test_v1b_read_runaway_current_is_diverged():
    """PR #400 C / E's minor 1: a finite runaway current run (error or speed above 1e3 x U_ref) counts as diverged."""
    from prototypes.mac_v1 import v1b_read as V

    ok = {"errors": [{"max": 1e-2, "L2": 1e-3}], "advective_cfl_max": 0.5, "dt": 1 / 1024, "n": 64}
    assert not V._nonfinite(ok)
    assert V._nonfinite(dict(ok, errors=[{"max": 1e4, "L2": 1.0}]))
    assert V._nonfinite(dict(ok, advective_cfl_max=1e5))
