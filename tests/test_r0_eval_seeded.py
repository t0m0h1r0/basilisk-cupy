"""#264 (design/264 sections 2.2-2.5 and 7): the seeded runs of the evaluation entry.

1. The perturbation: drawn once with default_rng(20261129) in the shape (component, i, j), added after start(); the
   unperturbed run of the compound job is bit-identical to the row's own run; eps1 and the linearity on a real run.
2. The retries: eps x 10 up to 1e-6, every attempt kept, S2 also at eps = 1e-6.
3. The state table, row by row, in its order (synthetic records), the breakdown I / A / X, the combination (F1, F2).
4. R7: the median after the three runs' states (a diverged run is never dropped by the median)."""

import copy
import math

import numpy as np
import pytest

from cases import r0_eval as E
from cases import r0_eval_seeded as S
from cases.r0_eval_judge import FAIL, INVALID, MISSING, NOT_RUN, PASS

pytestmark = pytest.mark.xdist_group("r0_eval_seeded")
CONF = E.config("r0")
SOLVES = {"solves": 100, "unconverged": 0, "at_limit": 0, "nonfinite": 0, "max_cycles": 8, "max_residual": 9e-11,
          "max_residual_over_tolerance": 0.9, "first_unconverged_step": None, "unconverged_steps": 0}


def fake_sub(intervals, eps=0.0, eps1=None, run_max=None):
    """A sub-run record in the shape of run_one's output with a probe (one entry of ``intervals`` per quantity)."""
    out = {"completion": {"reached": True, "nan": False, "t": 1.0, "t_target": 1.0, "steps": 100},
           "monitor": {"umax_max": 1e-12}, "solves": {k: dict(SOLVES) for k in ("viscous", "pressure")}}
    out["probe"] = {"eps": eps, "eps1": eps1, "intervals": {q: list(v) for q, v in intervals.items()},
                    "window_max": {q: max(v) for q, v in intervals.items()},
                    "run_max": dict(run_max) if run_max else {q: max(v) for q, v in intervals.items()}}
    return out


def fake_seeded(quantities=("speed",), n0=1e-15, mU=None, m1=None, ratio=10.0, eps=1e-12):
    """A seeded record that PASSes: U at the noise level, S1 decaying from eps, S2 = ratio x S1."""
    mU = mU or [n0] + [n0 * 0.9] * 7
    m1 = m1 or [eps / (k + 1) for k in range(8)]
    rec = {"seeded": True, "row": "R", "quantities": list(quantities), "window": [0.0, 1.0], "attempts": [],
           "U": fake_sub({q: mU for q in quantities}), "n0": {q: mU[0] for q in quantities}, "eps0": eps,
           "breakdown_only": False}
    s1 = fake_sub({q: m1 for q in quantities}, eps, eps)
    s2 = fake_sub({q: [ratio * v for v in m1] for q in quantities}, 10 * eps, 10 * eps)
    ok = {"eps1": eps, "eps1_ok": True, "m1": {}, "m1_ok": {}, "ok": True}
    rec["attempts"].append({"eps": eps, "S1": s1, "S2": s2, "checks_S1": dict(ok), "checks_S2": dict(ok)})
    return rec


def status(rec):
    return S.seeded_state(rec)["status"]


# 1. the perturbation -------------------------------------------------------------------------------------------------
def test_the_perturbation_is_drawn_once_after_start():
    from basilisk_cupy import CartesianGrid
    from basilisk_cupy.time.basilisk_centered import CenteredNS

    n, eps = 8, 1e-9
    ns = CenteredNS(CartesianGrid((n, n)), periodic=(0, 1))
    ns.start()
    before = np.stack([np.asarray(c.interior).copy() for c in ns.u.components])
    p = S.Probe(eps)
    p.start(ns)
    after = np.stack([np.asarray(c.interior) for c in ns.u.components])
    want = eps * (2.0 * np.random.default_rng(20261129).random((2, n, n)) - 1.0)
    assert np.array_equal(after - before, want) and p.drawn_shape == [2, n, n]
    for c in ns.u.components:                          # the ghosts filled again (periodic copies of the interior)
        d = np.asarray(c.data)
        g = (d.shape[0] - n) // 2
        assert np.array_equal(d[:g, g:-g], d[n:n + g, g:-g])
    p.start(ns)                                        # a second start of the same probe adds nothing
    assert np.array_equal(np.stack([np.asarray(c.interior) for c in ns.u.components]), after)


HYDRO = dict(kind="smooth", theta_deg=0.0, gravity="reduced", n=16, offset=0.3 / 16, t_end=0.25, samples=(0.25,))


def test_a_real_compound_run():
    r = E.run_one(CONF, "seeded", dict(row="R5", fn="hydrostatic", kw=HYDRO, window=(0.0, 0.25),
                                       quantities=("speed",)))
    plain = E.run_one(CONF, "hydrostatic", dict(HYDRO))
    assert r["U"]["monitor"]["series"] == plain["monitor"]["series"]         # U is the row's own run
    assert r["U"]["history"] == plain["history"]
    a = r["attempts"][-1]
    assert r["eps0"] == max(1e-12, 100 * r["n0"]["speed"])
    assert a["checks_S1"]["eps1"] >= 0.1 * a["eps"] and a["S1"]["probe"]["seed"] == 20261129
    lin = S.seeded_state(r)["quantities"]["speed"]["linearity"]
    assert lin and all(9.0 < x < 11.0 for _, x in lin)
    assert S.seeded_state(r)["status"] in (PASS, FAIL)
    assert len(r["U"]["probe"]["intervals"]["speed"]) == 8 and None not in r["U"]["probe"]["intervals"]["speed"]


# 2. the retries ------------------------------------------------------------------------------------------------------
def _fake_run_one(eps1_of, m1_of, diverge_at=None):
    def run_one(conf, fn, kw):
        p = E._PROBE["p"]
        p.nsid = 1
        p.t = [k / 8.0 for k in range(1, 9)]
        m = 1e-15 if p.eps == 0 else m1_of(p.eps)
        p.q = {"speed": [m] * 8}
        p.eps1 = p.eps if p.ref_first is None else eps1_of(p.eps)
        p.first = np.zeros(1)
        out = fake_sub({"speed": [m] * 8})
        if diverge_at is not None and p.eps >= diverge_at:
            out["diverged"] = [{"reason": "speed"}]
        return out
    return run_one


def test_retries_ten_times_up_to_the_cap(monkeypatch):
    monkeypatch.setattr(E, "run_one", _fake_run_one(lambda e: 0.0, lambda e: e))        # eps1 never enters
    r = S.run_seeded(CONF, "R5", "hydrostatic", {}, (0.0, 1.0), ("speed",))
    eps = [a["eps"] for a in r["attempts"]]
    assert eps[0] == 1e-12 and eps[-1] == pytest.approx(1e-6) and len(eps) == 7
    assert all(b == pytest.approx(10 * a) for a, b in zip(eps, eps[1:]))
    assert all("S2" not in a for a in r["attempts"])                                  # S1 failed its checks
    assert status(r) == INVALID


def test_a_retry_that_succeeds(monkeypatch):
    monkeypatch.setattr(E, "run_one", _fake_run_one(lambda e: e if e >= 0.99e-10 else 0.0, lambda e: e))
    r = S.run_seeded(CONF, "R5", "hydrostatic", {}, (0.0, 1.0), ("speed",))
    assert [a["eps"] for a in r["attempts"]] == pytest.approx([1e-12, 1e-11, 1e-10])
    assert r["attempts"][-1]["S2"]["probe"]["eps"] == pytest.approx(1e-9)


def test_s2_also_at_the_cap(monkeypatch):
    monkeypatch.setattr(E, "run_one", _fake_run_one(lambda e: e if e >= 1e-6 * 0.99 else 0.0, lambda e: e))
    r = S.run_seeded(CONF, "R5", "hydrostatic", {}, (0.0, 1.0), ("speed",))
    assert r["attempts"][-1]["eps"] == pytest.approx(1e-6)
    assert r["attempts"][-1]["S2"]["probe"]["eps"] == pytest.approx(1e-5)


def test_a_diverged_seeded_run_stops_and_fails(monkeypatch):
    monkeypatch.setattr(E, "run_one", _fake_run_one(lambda e: e, lambda e: e, diverge_at=1e-12))
    r = S.run_seeded(CONF, "R5", "hydrostatic", {}, (0.0, 1.0), ("speed",))
    assert len(r["attempts"]) == 1 and status(r) == FAIL


def test_noise_above_1e8_does_not_run_the_pair(monkeypatch):
    run = _fake_run_one(lambda e: e, lambda e: e)

    def noisy(conf, fn, kw):
        out = run(conf, fn, kw)
        E._PROBE["p"].q = {"speed": [2e-8] * 8}
        return out
    monkeypatch.setattr(E, "run_one", noisy)
    r = S.run_seeded(CONF, "R5", "hydrostatic", {}, (0.0, 1.0), ("speed",))
    assert r["attempts"] == [] and "n0" in r["seeded_not_run"]
    st = S.seeded_state(r)
    assert st["status"] == FAIL and st["seeded"].startswith("NOT RUN")


# 3. the state table --------------------------------------------------------------------------------------------------
def test_the_passing_record_passes():
    assert status(fake_seeded()) == PASS
    assert status(fake_seeded(("parasitic", "drift"))) == PASS


def _att(rec, s):
    return rec["attempts"][-1][s]


def test_row1_diverged_before_everything():
    rec = fake_seeded()
    _att(rec, "S2")["diverged"] = [{"reason": "speed"}]
    _att(rec, "S1")["solves"]["pressure"]["unconverged"] = 3            # row 2 would be INVALID: row 1 first
    st = S.seeded_state(rec)
    assert st["status"] == FAIL and "unconverged" in st


def test_row2_unconverged_before_the_absolute_condition():
    rec = fake_seeded(mU=[1e-15] * 7 + [2e-8])                           # U above 1e-8 (row 3) ...
    rec["U"]["solves"]["viscous"]["unconverged"] = 1                     # ... with an unconverged solve: INVALID
    assert status(rec) == INVALID
    rec = fake_seeded()
    _att(rec, "S1")["completion"]["nan"] = True
    assert status(rec) == INVALID


def test_row3_u_above_the_limit_is_fail_and_the_pair_is_breakdown_only():
    rec = fake_seeded(mU=[1e-15] * 7 + [2e-8])
    rec["breakdown_only"] = True
    _att(rec, "S2")["solves"]["pressure"]["unconverged"] = 2             # a breakdown-only run: not counted
    assert status(rec) == FAIL


def test_row4_missing():
    rec = fake_seeded()
    del rec["attempts"][-1]["S2"]
    assert status(rec) == MISSING
    rec = fake_seeded()
    del _att(rec, "S1")["completion"]
    assert status(rec) == MISSING
    assert status(None) == MISSING and status({"rows": 1}) == MISSING


def test_row5_checks_not_met():
    rec = fake_seeded()
    rec["attempts"][-1]["checks_S1"]["ok"] = False
    del rec["attempts"][-1]["S2"]
    assert status(rec) == INVALID


def test_row6_non_finite_m():
    rec = fake_seeded()
    _att(rec, "S1")["probe"]["intervals"]["speed"][4] = math.nan
    assert status(rec) == INVALID


@pytest.mark.parametrize("ratio, want", [(3.001, PASS), (29.99, PASS), (2.99, INVALID), (30.1, INVALID)])
def test_row7_linearity_range(ratio, want):
    assert status(fake_seeded(ratio=ratio)) == want


def test_row7_linearity_reads_only_intervals_above_ten_floors():
    rec = fake_seeded(n0=1e-13)
    for k in range(1, 8):                                              # below 10 x 3 n0 in both: not read
        _att(rec, "S1")["probe"]["intervals"]["speed"][k] = 2e-13
        _att(rec, "S2")["probe"]["intervals"]["speed"][k] = 2e-13
    st = S.seeded_state(rec)
    assert [k for k, _ in st["quantities"]["speed"]["linearity"]] == [1] and st["status"] == PASS


def test_row7_g_verdicts_differ_is_invalid_with_g_written():
    m = [1e-12, 1e-12, 1e-12, 1e-12, 1e-12, 1e-12, 1e-12, 1.4e-12]
    rec = fake_seeded(m1=m)
    _att(rec, "S2")["probe"]["intervals"]["speed"][7] = 1.6e-11      # S2's g 1.6, S1's 1.4; ratios 10 and 11.4
    st = S.seeded_state(rec)
    assert st["status"] == INVALID and "g above 1.5" in st["quantities"]["speed"]["note"]


@pytest.mark.parametrize("last, want", [(1.5e-12, PASS), (1.51e-12, FAIL)])
def test_row8_9_g_threshold(last, want):
    m = [1e-12] * 7 + [last]
    assert status(fake_seeded(m1=m)) == want


def test_g_floor_three_n0_and_zero_floor():
    n0 = 1e-13
    m = [1e-12, 1e-12, 1e-14, 1e-14, 1e-14, 4e-13, 1e-14, 1e-14]       # 1e-14 read as 3e-13; 4e-13 / 3e-13 = 1.33
    rec = fake_seeded(n0=n0, m1=m)
    q = S.seeded_state(rec)["quantities"]["speed"]
    assert q["floor"] == pytest.approx(3e-13) and q["g_S1"] == pytest.approx(4.0 / 3.0)
    rec = fake_seeded(n0=0.0, mU=[0.0] * 8)
    assert S.seeded_state(rec)["quantities"]["speed"]["floor"] == 1e-14


def test_r6_both_quantities_must_pass():
    rec = fake_seeded(("parasitic", "drift"))
    for s in ("S1", "S2"):
        _att(rec, s)["probe"]["intervals"]["drift"][7] *= 100
    st = S.seeded_state(rec)
    assert st["quantities"]["parasitic"]["status"] == PASS and st["status"] == FAIL


# breakdown and combination --------------------------------------------------------------------------------------------
@pytest.mark.parametrize("f1, f2, want", [(PASS, PASS, PASS), (FAIL, INVALID, FAIL), (INVALID, PASS, INVALID),
                                          (PASS, MISSING, MISSING), (MISSING, INVALID, INVALID),
                                          (NOT_RUN, PASS, NOT_RUN)])
def test_combine(f1, f2, want):
    assert S.combine(f1, f2) == want


def test_breakdown_none_for_pass():
    rec = fake_seeded()
    m = S.placement(rec, PASS)
    assert m["status"] == PASS and m["breakdown"]["class"] == "none"


def test_breakdown_i_by_g():
    rec = fake_seeded(m1=[1e-12] * 7 + [3e-12])
    m = S.placement(rec, PASS)
    assert m["status"] == FAIL and m["breakdown"]["class"] == "I"


def test_breakdown_a_and_x_by_the_shape_of_u():
    mU = [1e-12, 2e-12, 3e-12, 4e-12, 5e-12, 6e-12, 7e-12, 8e-12]       # linear: m8/m4 = 2, m8/m1 = 8
    rec = fake_seeded(mU=mU, n0=1e-12, eps=1e-10, m1=[1e-10 / (k + 1) for k in range(8)])
    assert S.placement(rec, FAIL)["breakdown"]["class"] == "A"           # (F1) failed, (F2) passed: A
    fast = [1e-12, 1e-12, 1e-12, 1e-12, 2e-12, 4e-12, 8e-12, 1.6e-11]   # m8/m4 = 16 > 2.5
    rec = fake_seeded(mU=fast, n0=1e-12, eps=1e-10, m1=[1e-10 / (k + 1) for k in range(8)])
    assert S.placement(rec, FAIL)["breakdown"]["class"] == "X"
    rec = fake_seeded(mU=mU, n0=1e-12, eps=1e-10, ratio=50.0)            # (F2) INVALID: X
    assert S.placement(rec, FAIL)["breakdown"]["class"] == "X"


def test_breakdown_i_by_u_growing_faster_than_linear_above_the_limit():
    fast = [1e-12, 1e-12, 1e-12, 1e-10, 1e-9, 4e-9, 1e-8, 3e-8]
    rec = fake_seeded(mU=fast, n0=1e-12, eps=1e-10, m1=[1e-10 / (k + 1) for k in range(8)])
    rec["breakdown_only"] = True
    m = S.placement(rec, FAIL)
    assert m["f2"]["status"] == FAIL and m["breakdown"]["class"] == "I"
    rec["U"]["solves"]["pressure"]["unconverged"] = 1                    # with an unconverged solve: X
    assert S.placement(rec, FAIL)["breakdown"]["class"] == "X"


def test_breakdown_i_by_a_clean_divergence():
    rec = fake_seeded()
    _att(rec, "S2")["diverged"] = [{"reason": "speed"}]
    assert S.placement(rec, PASS)["breakdown"]["class"] == "I"
    _att(rec, "S2")["solves"]["viscous"]["unconverged"] = 4
    assert S.placement(rec, PASS)["breakdown"]["class"] == "X"


def test_breakdown_zero_ratios():
    assert S._ratio(0.0, 0.0) == 1.0 and S._ratio(1.0, 0.0) == math.inf
    rec = fake_seeded(mU=[0.0] * 8, n0=0.0)
    assert S.placement(rec, FAIL)["breakdown"]["class"] == "A"


# 4. R7 -----------------------------------------------------------------------------------------------------------------
def _drop(par):
    return {"parasitic": {"max": par}, "drift": {"max": par / 10}, "completion": {"reached": True, "nan": False},
            "monitor": {}, "solves": {k: dict(SOLVES) for k in ("viscous", "pressure")}}


def test_r7_the_median_does_not_drop_a_diverged_run():
    res = {"a": _drop(1.00e-2), "b": _drop(1.01e-2), "c": dict(_drop(1e6), diverged=[{"reason": "speed"}])}
    assert S._pos_value(res, ["a", "b", "c"], ("parasitic", "max"))[0] == FAIL
    res["c"] = _drop(1e6)
    st, med, spread, _ = S._pos_value(res, ["a", "b", "c"], ("parasitic", "max"))
    assert st is None and med == pytest.approx(1.01e-2) and spread == pytest.approx(1e6 - 1e-2)
    res["c"]["solves"]["pressure"]["unconverged"] = 1
    assert S._pos_value(res, ["a", "b", "c"], ("parasitic", "max"))[0] == INVALID
    assert S._pos_value(res, ["a", "b", "zz"], ("parasitic", "max"))[0] == MISSING


def test_r7_jobs_have_three_seeds_at_every_position():
    keys = [k for k, *_ in E.r7_jobs(CONF, False)]
    for c in E._cmp_confs(CONF):
        for n in (32, 64, 128):
            for p in E.DROP_OFFSETS:
                for s in E.SPREAD_SEEDS:
                    assert E.r7_seed_key(c["name"], n, p, s) in keys
    jobs = {k: kw for k, c, fn, kw in E.r7_jobs(CONF, False)}
    kw = jobs[E.r7_seed_key(CONF["name"], 64, (0.3, 0.2), 2)]
    assert kw == dict(n=64, curvature="numerical", offset=(0.3, 0.2), perturb=1e-12, seed=2)


def test_r5_r6_seeded_jobs():
    r5 = {k: kw for k, c, fn, kw in E.r5_jobs(CONF, False) if fn == "seeded"}
    assert len(r5) == 6 and all(kw["window"] == (0.0, 20.0) and kw["kw"]["t_end"] == 20.0 for kw in r5.values())
    r6 = {k: kw for k, c, fn, kw in E.r6_jobs(CONF, False) if fn == "seeded"}
    z = [k for k in r6 if k.startswith("R6z|")]
    assert len(z) == 4 and all(r6[k]["window"] == (0.5, 1.0) and r6[k]["quantities"] == ("parasitic", "drift")
                               for k in z)
    assert len([k for k in r6 if k.startswith("R6zx|")]) == 3
    assert not [k for k, c, fn, kw in E.r5_jobs(CONF, True) + E.r6_jobs(CONF, True) if fn == "seeded"]


# 5. the rows on the synthetic data of test_r0_eval_judge: a broken seeded record never PASSes -------------------------
def _sub_corruptions(sub):
    yield "diverged", dict(sub, diverged=[{"reason": "speed"}])
    yield "stopped", dict(sub, failed="blow-up")
    yield "error", dict(sub, error="x")
    yield "nan in a step", dict(sub, completion=dict(sub["completion"], nan=True))
    yield "half-way", dict(sub, completion=dict(sub["completion"], reached=False))
    yield "no completion", {a: b for a, b in sub.items() if a != "completion"}
    yield "unconverged", dict(sub, solves=dict(sub["solves"], viscous=dict(SOLVES, unconverged=1)))
    yield "no solves", {a: b for a, b in sub.items() if a != "solves"}
    p = sub["probe"]
    q = next(iter(p["intervals"]))
    yield "nan interval", dict(sub, probe=dict(p, intervals={**p["intervals"], q: [math.nan] * 8}))
    yield "short intervals", dict(sub, probe=dict(p, intervals={**p["intervals"], q: [None] * 8}))


@pytest.mark.parametrize("row, prefix", [("R5", "R5z|"), ("R6", "R6z|")])
def test_a_broken_seeded_record_never_passes(row, prefix):
    from tests.test_r0_eval_judge import RES, judge

    k = next(x for x in RES if x.startswith(prefix))
    if row == "R6":
        assert judge(row, RES)["status"] == PASS
    assert judge(row, {a: b for a, b in RES.items() if a != k})["status"] != PASS
    for part in ("U", "S1", "S2"):
        for what, bad in _sub_corruptions(_att(RES[k], part) if part != "U" else RES[k]["U"]):
            rec = copy.deepcopy(RES[k])
            if part == "U":
                rec["U"] = bad
            else:
                rec["attempts"][-1][part] = bad
            v = judge(row, {**RES, k: rec})
            assert v["status"] != PASS, (part, what)
            if what == "diverged":
                assert v["measures"]["placement|" + k.replace("z|", "|", 1)]["status"] == FAIL, part


def test_r7_a_broken_perturbed_run_never_passes():
    from tests.test_r0_eval_judge import RES, judge

    assert judge("R7", RES)["status"] == PASS
    k = E.r7_seed_key(CONF["name"], 64, (0.3, 0.2), 2)
    for what, bad in _sub_corruptions(dict(RES[k], probe={"intervals": {"x": [1.0] * 8}})):
        if what in ("nan interval", "short intervals"):
            continue
        assert judge("R7", {**RES, k: bad})["status"] != PASS, what
    v = judge("R7", {**RES, k: dict(RES[k], diverged=[{"reason": "speed"}])})
    assert v["measures"]["median|parasitic|N64"]["status"] == FAIL
    assert judge("R7", {a: b for a, b in RES.items() if a != k})["status"] != PASS
    res = copy.deepcopy(RES)
    for s in E.SPREAD_SEEDS:
        res[E.r7_seed_key(CONF["name"], 64, (0.3, 0.2), s)]["parasitic"]["max"] = 1.0
    v = judge("R7", res)
    assert v["measures"]["median|parasitic|N64"]["status"] == FAIL and v["status"] == FAIL
    assert v["measures"]["parasitic|N64"]["status"] == PASS                # (F1) unchanged: the base runs
