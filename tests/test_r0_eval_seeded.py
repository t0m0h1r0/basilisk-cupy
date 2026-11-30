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
           "monitor": {"umax_max": 1e-12, "divergence_max": 1e-12, "divergence_t0": 1e-12, "uref": [1.0]}, "solves": {k: dict(SOLVES) for k in ("viscous", "pressure")}}
    out["tolerance"] = 1e-10
    out["probe"] = {"eps": eps, "eps1": eps1, "seed": S.SEED if eps > 0 else None,
                    "intervals": {q: list(v) for q, v in intervals.items()},
                    "window_max": {q: max(v) for q, v in intervals.items()},
                    "run_max": dict(run_max) if run_max else {q: max(v) for q, v in intervals.items()}}
    return out


def fake_seeded(quantities=("speed",), n0=1e-15, mU=None, m1=None, ratio=10.0, eps=1e-12, s0=False):
    """A seeded record that PASSes: U at the noise level, S1 decaying from eps, S2 = ratio x S1. ``s0``: the
    procedure of design/264 section 9 (the probe S0 flat at n0)."""
    mU = mU or [n0] + [n0 * 0.9] * 7
    m1 = m1 or [eps / (k + 1) for k in range(8)]
    rec = {"seeded": True, "row": "R", "quantities": list(quantities), "window": [0.0, 1.0], "attempts": [],
           "U": fake_sub({q: mU for q in quantities}), "n0": {q: mU[0] for q in quantities}, "eps0": eps,
           "breakdown_only": False}
    s1 = fake_sub({q: m1 for q in quantities}, eps, eps)
    s2 = fake_sub({q: [ratio * v for v in m1] for q in quantities}, 10 * eps, 10 * eps)
    ok = {"eps1": eps, "eps1_ok": True, "m1": {}, "m1_ok": {}, "ok": True}
    rec["attempts"].append({"eps": eps, "S1": s1, "S2": s2, "checks_S1": dict(ok), "checks_S2": dict(ok)})
    if s0:
        rec["procedure"] = S.PROCEDURE_S0
        rec["rule_E"] = S.RULE_E
        rec["S0"] = fake_sub({q: [mU[0]] * 8 for q in quantities}, 1e-12, 1e-12)
        rec["S0"]["probe"]["eps1_q"] = {q: 1e-12 for q in quantities}
        rec["checks_S0"] = {"eps1": 1e-12, "eps1_ok": True}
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
    assert r["attempts"] == [] and "A_U(1)" in r["seeded_not_run"]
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


# 6. E's review of PR #288 (M1: R4 reads the compound records; minor 1: conditions fixed by a test; minor 2: resume)
def _r4_measures(v, k):
    return {m: x for m, x in v["measures"].items() if m.startswith(k + "|")}


def test_the_synthetic_compound_records_have_the_real_shape():
    from tests.test_r0_eval_judge import RES

    real = E.run_one(CONF, "seeded", dict(row="R6", fn="static_drop", kw=dict(n=16, curvature="exact",
                                                                             offset=(0.3, 0.2), t_end=0.5),
                                          window=(0.25, 0.5), quantities=("parasitic", "drift"), probe_s0=True, rule_e=True))
    fake = RES[next(k for k in RES if k.startswith("R6z|"))]
    assert set(fake) <= set(real) and "completion" not in real and "monitor" not in real
    assert "divergence_abs_max" in real["U"]["monitor"] and real["U"]["monitor"]["uref"]
    REAL["R6"] = real


REAL = {}


def test_r4_reads_every_run_of_a_compound_record():
    from tests.test_r0_eval_judge import RES, judge

    k = next(x for x in RES if x.startswith("R6z|"))
    v = judge("R4", RES)
    assert v["status"] == PASS
    assert set(_r4_measures(v, k)) == {k + "|U", k + "|S0", k + "|a0|S1", k + "|a0|S2"}
    for part in ("S1", "S2"):
        bad = copy.deepcopy(RES[k])
        bad["attempts"][-1][part]["monitor"]["divergence_max"] = 1.0
        assert judge("R4", {**RES, k: bad})["measures"][k + "|a0|" + part]["status"] == FAIL
    bad = copy.deepcopy(RES[k])                          # a discarded attempt enters R4 too (D's decision pending)
    bad["attempts"].insert(0, copy.deepcopy(bad["attempts"][0]))
    bad["attempts"][0]["S1"]["monitor"]["divergence_max"] = 1.0
    assert judge("R4", {**RES, k: bad})["measures"][k + "|a0|S1"]["status"] == FAIL
    assert judge("R4", {a: b for a, b in RES.items() if a != k})["status"] != PASS


def test_r4_on_a_real_compound_record():
    from tests.test_r0_eval_judge import RES, judge

    real = REAL.get("R6") or E.run_one(CONF, "seeded", dict(
        row="R6", fn="static_drop", kw=dict(n=16, curvature="exact", offset=(0.3, 0.2), t_end=0.5),
        window=(0.25, 0.5), quantities=("parasitic", "drift"), probe_s0=True, rule_e=True))
    k = next(x for x in RES if x.startswith("R6z|"))
    v = judge("R4", {**RES, k: real})
    ms = _r4_measures(v, k)
    names = {k + "|U", k + "|S0"} | {k + "|a%d|%s" % (i, s) for i, a in enumerate(real["attempts"]) for s in ("S1", "S2")
                          if a.get(s)}
    assert set(ms) == names and all(m["status"] in (PASS, FAIL) for m in ms.values())
    assert ms[k + "|U"]["status"] == PASS


def test_resume_runs_a_compound_record_with_an_error_inside_again():
    rec = fake_seeded()
    assert not E._errored(rec)
    _att(rec, "S1")["error"] = "MemoryError()"
    assert E._errored(rec)
    rec = fake_seeded()
    rec["U"]["error"] = "x"
    assert E._errored(rec) and E._errored({"error": "x"}) and not E._errored({"x": 1})


def test_r6_f1_reads_the_drift_too():
    from tests.test_r0_eval_judge import RES, judge

    k = next(x for x in RES if x.startswith("R6|r0|"))
    bad = copy.deepcopy(RES)
    bad[k]["drift"]["late_max"] = 2e-8
    m = judge("R6", bad)["measures"]["placement|" + k]
    assert m["f1"] == FAIL and m["status"] == FAIL


def _n0_run_one(n0s, m1_of=lambda e: e):
    """U with the given n0 per quantity; S runs answering eps."""
    def run_one(conf, fn, kw):
        p = E._PROBE["p"]
        p.nsid, p.first = 1, np.zeros(1)
        p.t = [k / 8.0 for k in range(1, 9)]
        p.q = {q: [(n if p.eps == 0 else m1_of(p.eps))] * 8 for q, n in n0s.items()}
        p.eps1 = p.eps
        return fake_sub({q: v for q, v in p.q.items()})
    return run_one


def test_eps_from_the_larger_n0(monkeypatch):
    monkeypatch.setattr(E, "run_one", _n0_run_one({"parasitic": 1e-13, "drift": 1e-11}))
    r = S.run_seeded(CONF, "R6", "static_drop", {}, (0.0, 1.0), ("parasitic", "drift"))
    assert r["eps0"] == pytest.approx(1e-9) and r["attempts"][0]["eps"] == pytest.approx(1e-9)
    monkeypatch.setattr(E, "run_one", _n0_run_one({"speed": 3e-15}))
    r = S.run_seeded(CONF, "R5", "hydrostatic", {}, (0.0, 1.0), ("speed",))
    assert r["eps0"] == 1e-12                                      # max(1e-12, 100 n0)


def test_the_m1_check_drives_a_retry(monkeypatch):
    # S's m_1 = eps / 1000: m_1 >= 30 n0 = 3e-13 needs eps >= 3e-10
    monkeypatch.setattr(E, "run_one", _n0_run_one({"drift": 1e-14}, m1_of=lambda e: e / 1000))
    r = S.run_seeded(CONF, "R6", "static_drop", {}, (0.0, 1.0), ("drift",))
    assert [a["eps"] for a in r["attempts"]] == pytest.approx([1e-12, 1e-11, 1e-10, 1e-9])
    assert not r["attempts"][0]["checks_S1"]["m1_ok"]["drift"]


def test_the_cap_attempt_is_not_skipped(monkeypatch):
    monkeypatch.setattr(E, "run_one", _n0_run_one({"speed": 3e-14}, m1_of=lambda e: 0.0))
    r = S.run_seeded(CONF, "R5", "hydrostatic", {}, (0.0, 1.0), ("speed",))
    eps = [a["eps"] for a in r["attempts"]]
    assert eps[0] == pytest.approx(3e-12) and eps[-2] == pytest.approx(3e-7) and eps[-1] == pytest.approx(1e-6)


def test_s2_checks_are_read():
    rec = fake_seeded()
    rec["attempts"][-1]["checks_S2"]["ok"] = False
    assert status(rec) == INVALID


def test_linearity_is_read_beyond_the_first_interval():
    # E's minor 1 on PR #288: only interval 8's ratio broken (2.86), g of both runs kept at 1 (<= 1.4)
    rec = fake_seeded(m1=[1e-12] * 8)
    _att(rec, "S2")["probe"]["intervals"]["speed"][7] = 2.86e-12
    st = S.seeded_state(rec)
    q = st["quantities"]["speed"]
    assert q["g_S1"] <= 1.4 and q["g_S2"] <= 1.4 and not q["linearity_ok"] and st["status"] == INVALID
    _att(rec, "S2")["probe"]["intervals"]["speed"][7] = 1e-11      # the same input with the ratio inside: PASS
    assert status(rec) == PASS


def test_g_reads_the_second_interval():
    m = [1e-11, 1e-12] + [1.6e-12] * 6                             # only m_k / m_2 exceeds 1.5
    assert status(fake_seeded(m1=m)) == FAIL


def test_n0_must_be_us_first_interval():
    rec = fake_seeded()
    rec["n0"]["speed"] *= 2
    assert status(rec) == INVALID


# 7. design/264 section 8 (U_ref of a perturbed run, R5's absolute quantity A_U, eps capped)
def test_a_perturbed_run_uses_the_placements_uref():
    r = REAL.get("R6") or E.run_one(CONF, "seeded", dict(
        row="R6", fn="static_drop", kw=dict(n=16, curvature="exact", offset=(0.3, 0.2), t_end=0.5),
        window=(0.25, 0.5), quantities=("parasitic", "drift"), probe_s0=True, rule_e=True))
    assert r["U"]["monitor"]["uref"] == [1.0]                            # at rest: 1
    for a in r["attempts"]:
        for s in ("S1", "S2"):
            if a.get(s):
                assert a[s]["monitor"]["uref"] == [1.0], (a["eps"], s)  # not the seed's size
                assert a[s]["monitor"]["uref_source"] == ["placement (design/264 8.1)"]
    sp = E.run_one(CONF, "static_drop", dict(n=16, curvature="numerical", t_end=0.05, perturb=1e-12, seed=1))
    assert sp["monitor"]["uref"] == [1.0]
    sp = E.run_one(CONF, "static_drop", dict(n=16, curvature="numerical", t_end=0.05, perturb=1e-12, seed=1,
                                             U=(1.0, 0.37)))
    assert sp["monitor"]["uref"] == [pytest.approx(math.hypot(1.0, 0.37))]
    assert E.placement_uref("static_drop", {"perturb": 0.0}) is None


def _with_component(rec, comp_window, comp_first=None):
    rec["abs_quantities"] = ["component"]
    p = rec["U"]["probe"]
    p["intervals"]["component"] = [comp_first if comp_first is not None else comp_window] + [comp_window] * 7
    p["window_max"]["component"] = max(p["intervals"]["component"])
    p["run_max"]["component"] = p["window_max"]["component"]
    return rec


def test_r5_absolute_condition_reads_the_component():
    rec = _with_component(fake_seeded(), 0.9e-8)
    rec["U"]["probe"]["window_max"]["speed"] = 1.2e-8                    # the speed above, the component not
    assert status(rec) == PASS
    rec = _with_component(fake_seeded(), 1.1e-8)                         # the component above in the window: FAIL
    st = S.seeded_state(rec)
    assert st["status"] == FAIL and "U above" in st["why"]


def test_not_run_reads_a_u1_and_eps_is_capped(monkeypatch):
    def run(speed_n0, comp1):
        def run_one(conf, fn, kw):
            p = E._PROBE["p"]
            p.nsid, p.first = 1, np.zeros(1)
            p.t = [k / 8.0 for k in range(1, 9)]
            p.q = {"speed": [speed_n0 if p.eps == 0 else p.eps] * 8,
                   "component": [comp1 if p.eps == 0 else p.eps] * 8}
            p.eps1 = p.eps
            return fake_sub(dict(p.q))
        return run_one
    monkeypatch.setattr(E, "run_one", run(1.2e-8, 0.9e-8))               # speed n0 > 1e-8, A_U(1) not
    r = S.run_seeded(CONF, "R5", "hydrostatic", {}, (0.0, 1.0), ("speed",), abs_quantities=("component",))
    assert "seeded_not_run" not in r and r["attempts"][0]["eps"] == 1e-6 and len(r["attempts"]) == 1
    monkeypatch.setattr(E, "run_one", run(0.9e-8, 1.1e-8))               # A_U(1) > 1e-8: NOT RUN
    r = S.run_seeded(CONF, "R5", "hydrostatic", {}, (0.0, 1.0), ("speed",), abs_quantities=("component",))
    assert r["attempts"] == [] and "A_U(1)" in r["seeded_not_run"]
    assert S.seeded_state(r)["status"] == FAIL


def test_breakdown_reads_a_u():
    mU = [1e-12, 2e-12, 3e-12, 4e-12, 5e-12, 6e-12, 7e-12, 8e-12]
    rec = fake_seeded(mU=mU, n0=1e-12, eps=1e-10, m1=[1e-10 / (k + 1) for k in range(8)])
    _with_component(rec, 5e-9)
    assert S.placement(rec, FAIL)["breakdown"]["class"] == "A"
    _with_component(rec, 2e-8)
    assert S.placement(rec, FAIL)["breakdown"]["class"] != "A"


def test_r5_jobs_carry_the_component():
    r5 = [kw for k, c, fn, kw in E.r5_jobs(CONF, False) if fn == "seeded"]
    assert all(kw["abs_quantities"] == ("component",) and kw["quantities"] == ("speed",) for kw in r5)



# 8. E's minors 2 and 3 on PR #288: an absent run of a compound record is never skipped by R4; a failed job
def test_r4_an_absent_run_of_a_compound_record_is_missing():
    from tests.test_r0_eval_judge import RES, judge

    k = next(x for x in RES if x.startswith("R6z|"))
    for part, value in (("S2", None), ("S1", None), ("S2", "drop"), ("S1", "drop")):
        rec = copy.deepcopy(RES[k])
        if value == "drop":
            del rec["attempts"][-1][part]
        else:
            rec["attempts"][-1][part] = None
        v = judge("R4", {**RES, k: rec})
        assert v["measures"][k + "|a0|" + part]["status"] == MISSING and v["status"] != PASS, (part, value)
    rec = copy.deepcopy(RES[k])                       # a discarded attempt whose S1 is absent
    rec["attempts"].insert(0, {"eps": 1e-13, "S1": None, "checks_S1": {"ok": False}})
    assert judge("R4", {**RES, k: rec})["measures"][k + "|a0|S1"]["status"] == MISSING
    rec = copy.deepcopy(RES[k])                       # U absent
    rec["U"] = None
    assert judge("R4", {**RES, k: rec})["measures"][k + "|U"]["status"] == MISSING


def test_r4_an_s2_not_run_after_failed_checks_is_not_expected():
    from tests.test_r0_eval_judge import RES, judge

    k = next(x for x in RES if x.startswith("R6z|"))
    rec = copy.deepcopy(RES[k])
    first = copy.deepcopy(rec["attempts"][0])
    del first["S2"]
    first["checks_S1"] = dict(first["checks_S1"], ok=False)
    rec["attempts"].insert(0, first)
    v = judge("R4", {**RES, k: rec})
    assert k + "|a0|S2" not in v["measures"] and v["status"] == PASS


def test_a_failed_compound_job_is_invalid_and_run_again(monkeypatch):
    from tests.test_r0_eval_judge import RES, judge

    def boom(*a, **k):
        raise RuntimeError("boom")
    monkeypatch.setattr(S, "run_seeded", boom)
    rec = E.run_one(CONF, "seeded", dict(row="R5", fn="hydrostatic", kw={}, window=(0.0, 1.0),
                                         quantities=("speed",)))
    assert rec["seeded"] and "boom" in rec["error"] and E._errored(rec)
    assert S.seeded_state(rec)["status"] == INVALID
    k = next(x for x in RES if x.startswith("R6z|"))
    v = judge("R4", {**RES, k: rec})
    assert v["measures"][k]["status"] == INVALID
    k5 = next(x for x in RES if x.startswith("R5z|"))
    m = judge("R5", {**RES, k5: rec})["measures"]["placement|" + k5.replace("z|", "|", 1)]
    assert m["status"] == INVALID


# 9. design/264 section 9 (PR #295; NOT the formal procedure until B decides): the probe run S0
def _noise_run_one(noise=3e-10):
    """U exactly 0; every perturbed run settles at the noise level (proportional to the solvers' tolerance) or at its
    seed, whichever is larger."""
    def run_one(conf, fn, kw):
        p = E._PROBE["p"]
        p.nsid, p.first = 1, np.zeros(1)
        p.t = [k / 8.0 for k in range(1, 9)]
        tol = kw.get("tolerance") or 1e-10
        v = 0.0 if p.eps == 0 else max(noise * tol / 1e-10, p.eps)
        p.q = {"speed": [v] * 8, "component": [v] * 8}
        p.eps1, p.eps1_q = p.eps, {"speed": p.eps}
        out = fake_sub(dict(p.q))
        out["tolerance"] = tol
        return out
    return run_one


def test_s0_sets_n0_from_the_noise(monkeypatch):
    monkeypatch.setattr(E, "run_one", _noise_run_one())
    r = S.run_seeded(CONF, "R5", "hydrostatic", {}, (0.0, 1.0), ("speed",), abs_quantities=("component",),
                     probe_s0=True, rule_e=True)
    assert r["procedure"] == S.PROCEDURE_S0 and r["S0"]["probe"]["eps"] == 1e-12
    assert "S0t" in r and r["S0t"]["tolerance"] == pytest.approx(1e-11)   # S0 rose; the noise fell with it
    assert r["n0_parts"] == {"U": {"speed": 0.0}, "S0": {"speed": 3e-10}}
    assert r["n0"] == {"speed": 3e-10} and r["eps0"] == pytest.approx(3e-8)
    st = S.seeded_state(r)
    assert st["status"] == PASS and st["procedure"] == S.PROCEDURE_S0
    off = S.run_seeded(CONF, "R5", "hydrostatic", {}, (0.0, 1.0), ("speed",), abs_quantities=("component",))
    assert "S0" not in off and off["eps0"] == 1e-12                      # the formal procedure: unchanged
    assert S.seeded_state(off)["status"] == INVALID                       # the hole of section 9.1 (ratio 1)


def test_s0_is_a_judged_run(monkeypatch):
    monkeypatch.setattr(E, "run_one", _noise_run_one())
    r = S.run_seeded(CONF, "R5", "hydrostatic", {}, (0.0, 1.0), ("speed",), probe_s0=True)
    assert ("S0", r["S0"]) in S.sub_runs(r)
    bad = copy.deepcopy(r)
    bad["S0"]["solves"]["pressure"]["unconverged"] = 1
    assert status(bad) == INVALID
    bad = copy.deepcopy(r)
    del bad["S0"]["completion"]
    assert status(bad) == MISSING
    bad = copy.deepcopy(r)
    bad["S0"] = None
    assert ("S0", None) in S.sub_runs(bad) and status(bad) == MISSING
    bad = copy.deepcopy(r)
    bad["n0"]["speed"] = 0.0                                              # n0 must be max(U, S0)
    assert status(bad) == INVALID



# 10. design/264 section 9 as the formal procedure (judge 2026-11-30h): S0's precondition, rules L and G
def test_the_rows_use_section_9():
    for kw in [kw for k, c, fn, kw in E.r5_jobs(CONF, False) + E.r6_jobs(CONF, False) if fn == "seeded"]:
        assert kw["probe_s0"] is True
    from cases.r0_eval_judge import JUDGE_VERSION
    assert JUDGE_VERSION == "2026-11-30i"                                  # i: R4 includes t = 0 (#247)


def test_a_version_g_record_keeps_its_rules():
    rec = fake_seeded()                                                      # no procedure tag: version g
    rec["S0"] = fake_sub({"speed": [1.0] * 8})                               # an S0 there is not read by g
    assert "procedure" not in rec and status(rec) == PASS


def test_rule_l():
    # n0 = 1e-15 (floor 3e-15, 30 n0 = 3e-14): interval 8 has S1 above 30 n0 and S2 below it (ratio < 1)
    m = [1e-12] * 7 + [1e-12]
    rec = fake_seeded(m1=m, s0=True)
    _att(rec, "S2")["probe"]["intervals"]["speed"][7] = 2e-14
    q = S.seeded_state(rec)
    assert q["status"] == INVALID and q["quantities"]["speed"]["rule"] == "L"
    assert q["quantities"]["speed"]["rule_L_intervals"] == [8]
    old = copy.deepcopy(rec)                                                 # version g: S2 below 30 n0 not read
    del old["procedure"], old["S0"]
    assert status(old) == PASS
    assert S.placement(rec, PASS)["breakdown"]["class"] == "X"


@pytest.mark.parametrize("k, ratio, want", [(1, 10.0, PASS), (4, 10.0, PASS), (4, 10.01, INVALID),
                                            (7, 50.0, INVALID), (0, 50.0, PASS)])
def test_rule_g(k, ratio, want):
    rec = fake_seeded(s0=True)
    n0 = rec["n0"]["speed"]
    rec["S0"]["probe"]["intervals"]["speed"][k] = ratio * n0                 # interval 1 (k = 0) is n0 itself
    if k == 0:
        rec["S0"]["probe"]["intervals"]["speed"][0] = n0                     # n0 = max(U, S0) first interval
    st = S.seeded_state(rec)
    assert st["status"] == want, st
    if want == INVALID:
        assert st["quantities"]["speed"]["rule"] == "G"


def test_rule_g_does_not_touch_fail():
    rec = fake_seeded(m1=[1e-12] * 7 + [3e-12], s0=True)                     # both g > 1.5: FAIL
    rec["S0"]["probe"]["intervals"]["speed"][5] = 100 * rec["n0"]["speed"]
    assert status(rec) == FAIL


def test_rule_g_reads_each_quantity_with_its_n0():
    rec = fake_seeded(("parasitic", "drift"), s0=True)
    rec["S0"]["probe"]["intervals"]["drift"][3] = 20 * rec["n0"]["drift"]
    st = S.seeded_state(rec)
    assert st["status"] == INVALID and st["quantities"]["drift"]["rule"] == "G"
    assert st["quantities"]["parasitic"]["status"] == PASS


@pytest.mark.parametrize("e1, want", [(1e-12, PASS), (1e-13, PASS), (0.99e-13, INVALID), (0.0, INVALID)])
def test_s0_precondition_one(e1, want):
    rec = fake_seeded(s0=True)
    rec["S0"]["probe"]["eps1"] = e1
    assert status(rec) == want


def test_s0_diverged_is_fail_and_breakdown_only_s0_does_not_count():
    rec = fake_seeded(s0=True)
    rec["S0"]["diverged"] = [{"reason": "speed"}]
    assert status(rec) == FAIL
    rec = fake_seeded(s0=True, mU=[1e-15] * 7 + [2e-8])                      # U above 1e-8: FAIL
    rec["breakdown_only"] = True
    rec["S0"]["solves"]["pressure"]["unconverged"] = 1                       # breakdown-only S0: not counted
    rec["n0"] = {"speed": 1e-15}
    assert status(rec) == FAIL


def test_the_loop_with_s0_records_its_checks(monkeypatch):
    monkeypatch.setattr(E, "run_one", _noise_run_one())
    r = S.run_seeded(CONF, "R5", "hydrostatic", {}, (0.0, 1.0), ("speed",), abs_quantities=("component",),
                     probe_s0=True)
    assert r["checks_S0"]["eps1_ok"] and "breakdown_only" in r
    assert len(r["S0"]["probe"]["intervals"]["speed"]) == 8                  # S0 runs the whole window


# C's important 1 on PR #297: a rule (L / G) on one quantity never hides a FAIL of another
@pytest.mark.parametrize("rule", ["L", "G"])
def test_a_rule_on_drift_does_not_hide_a_parasitic_fail(rule):
    rec = fake_seeded(("parasitic", "drift"), s0=True)
    for s in ("S1", "S2"):                                                 # parasitic: both g > 1.5 -> FAIL
        _att(rec, s)["probe"]["intervals"]["parasitic"][7] *= 100
    if rule == "L":
        _att(rec, "S2")["probe"]["intervals"]["drift"][0] = 9.9 * _att(rec, "S1")["probe"]["intervals"]["drift"][0]
        _att(rec, "S2")["probe"]["intervals"]["drift"][7] = 2e-14          # S1 >= 30 n0, S2 below
    else:
        rec["S0"]["probe"]["intervals"]["drift"][4] = 20 * rec["n0"]["drift"]
    st = S.seeded_state(rec)
    assert st["quantities"]["parasitic"]["status"] == FAIL and st["quantities"]["drift"]["rule"] == rule
    assert st["status"] == FAIL
    assert S.placement(rec, PASS)["status"] == FAIL


def test_a_rule_still_stops_a_pass_of_two_quantities():
    rec = fake_seeded(("parasitic", "drift"), s0=True)
    rec["S0"]["probe"]["intervals"]["drift"][4] = 20 * rec["n0"]["drift"]
    assert status(rec) == INVALID


# E's minors on PR #297
def test_compare_keeps_every_old_placement_and_checks_the_pair():
    from cases.r0_264_compare import check_pair, compare
    from tests.test_r0_eval_judge import RES

    rows = E.judge_rows(CONF, ["R5", "R6"], RES, False)
    old = {"config": {"name": "r0"}, "meta": {"judge_version": "2026-11-29g"}, "rows": rows, "runs": RES}
    new = copy.deepcopy(old)
    new["meta"]["judge_version"] = "2026-11-30h"
    k = next(n for n in rows["R5"]["measures"] if n.startswith("placement|"))
    del new["rows"]["R5"]["measures"][k]
    old["rows"]["R5"]["measures"][k]["status"] = "FAIL"
    out = compare(old, new)
    assert out[k]["section_9"]["placement"] == "MISSING" and out[k]["placement_verdict"] == "FAIL"
    check_pair(old, new)
    with pytest.raises(SystemExit):
        check_pair(old, dict(new, config={"name": "r0-min"}))
    with pytest.raises(SystemExit):
        check_pair(new, old)


def test_rejudge_never_overwrites_a_record_of_another_version(tmp_path):
    import json

    from cases.r0_eval_judge import JUDGE_VERSION
    from tests.test_r0_eval_judge import RES

    p = tmp_path / "g.json"
    p.write_text(json.dumps({"config": CONF, "runs": {}, "rows": {"R5": {}}, "meta": {"judge_version": "2026-11-29g"}}))
    with pytest.raises(SystemExit):
        E.rejudge(str(p))
    assert json.loads(p.read_text())["meta"]["judge_version"] == "2026-11-29g"
    E.rejudge(str(p), out=str(tmp_path / "h.json"))
    assert json.loads((tmp_path / "h.json").read_text())["meta"]["judge_version"] == JUDGE_VERSION


# 11. design/264 9.8.2 rule E (3rd edition, PR #298): prepared, NOT the formal procedure until B decides
def _rule_e_rec(rise=20.0, drop=None, s0t=True):
    rec = fake_seeded(s0=True)                                           # U flat at n0 = 1e-15
    rec["rule_E"] = S.RULE_E
    rec["S0"]["probe"]["eps1_q"] = {"speed": 1e-12}                      # entry level = the seed
    m0 = [1e-12] * 8
    m0[1] = rise * 1e-12                                                 # S0 rises in interval 2
    rec["S0"]["probe"]["intervals"]["speed"] = m0
    rec["n0"] = {"speed": max(rec["U"]["probe"]["intervals"]["speed"][0], m0[0])}
    rec["n0_parts"] = {"U": {"speed": rec["U"]["probe"]["intervals"]["speed"][0]}, "S0": {"speed": m0[0]}}
    for s in ("S1", "S2"):                                               # rule G: keep S0 <= 10 n0
        pass
    if s0t:
        mt = list(m0)
        if drop is not None:
            mt[1] = m0[1] * drop
        rec["S0t"] = fake_sub({"speed": mt}, 1e-12, 1e-12)
        rec["S0t"]["tolerance"] = 1e-11
        rec["S0t"]["probe"]["eps1_ref"] = "Ut"                           # 9.8.2: read against Ut
        rec["Ut"] = fake_sub({"speed": list(rec["U"]["probe"]["intervals"]["speed"])})
        rec["Ut"]["tolerance"] = 1e-11
    return rec


def test_rule_e_is_on_in_version_h():
    assert S.RULE_E_ENABLED is True
    for kw in [kw for k, c, fn, kw in E.r5_jobs(CONF, False) + E.r6_jobs(CONF, False) if fn == "seeded"]:
        assert kw["rule_e"] is True and kw["probe_s0"] is True


@pytest.mark.parametrize("rise, drop, want, path", [
    (1.4, None, PASS, "E-1 not raised"),                                 # within 1.5 r_k: not raised
    (8.0, 0.3, PASS, "E-2 rose, fell with the tolerance"),               # fell to 1/3 or below
    (8.0, 0.34, INVALID, None),                                          # did not fall enough (8/3 > 1.5)
    (1.6, 0.9, PASS, "E-2 rose, fell with the tolerance"),               # 1.44 r_k after the drop: within 1.5 r_k
    (1.6, 0.95, INVALID, None),                                          # 1.52 r_k: above max(m0/3, 1.5 r_k)
])
def test_rule_e(rise, drop, want, path):
    rec = _rule_e_rec(rise, drop)
    rec["n0"] = {"speed": 1e-12}                                         # rule G's guard: S0 <= 10 n0
    st = S.seeded_state(rec)
    q = st["quantities"]["speed"]
    assert st["status"] == want, q
    if path:
        assert q["rule_E_path"] == path
    else:
        assert q["rule"] == "E"


def test_rule_e_s0t_missing_invalid_and_entry_absent():
    rec = _rule_e_rec(8.0, s0t=False)
    rec["n0"] = {"speed": 1e-12}
    assert status(rec) == MISSING
    rec = _rule_e_rec(8.0, 0.1)
    rec["n0"] = {"speed": 1e-12}
    rec["S0t"]["solves"]["pressure"]["unconverged"] = 1
    assert status(rec) == INVALID
    rec = _rule_e_rec(1.0)
    rec["n0"] = {"speed": 1e-12}
    rec["S0"]["probe"]["eps1_q"] = {}                                    # never the speed's value for another
    assert status(rec) == MISSING
    rec = _rule_e_rec(8.0, 0.1)
    rec["n0"] = {"speed": 1e-12}
    rec["S0t"]["probe"]["eps1"] = 0.0                                    # E's minor: S0t's precondition (1)
    assert status(rec) == INVALID


def test_rule_e_does_not_touch_fail():
    rec = _rule_e_rec(8.0, 1.0)
    rec["n0"] = {"speed": 1e-12}
    for s in ("S1", "S2"):
        _att(rec, s)["probe"]["intervals"]["speed"][7] *= 100           # both g > 1.5: FAIL
    assert status(rec) == FAIL


def test_the_loop_runs_s0t_only_where_s0_rose(monkeypatch):
    calls = []

    def run_one(conf, fn, kw):
        p = E._PROBE["p"]
        calls.append((p.eps, kw.get("tolerance")))
        p.nsid, p.first = 1, np.zeros(1)
        p.t = [k / 8.0 for k in range(1, 9)]
        v = 0.0 if p.eps == 0 else p.eps
        p.q = {"speed": [v] * 8, "component": [v] * 8}
        if p.eps == 1e-12 and kw.get("tolerance") is None:
            p.q["speed"][3] = 9e-12                                       # S0 rises (9 > 1.5 x 1e-12)
        p.eps1, p.eps1_q = p.eps, {"speed": p.eps}
        return fake_sub(dict(p.q))
    monkeypatch.setattr(E, "run_one", run_one)
    r = S.run_seeded(CONF, "R5", "hydrostatic", {}, (0.0, 1.0), ("speed",), abs_quantities=("component",),
                     probe_s0=True, rule_e=True)
    assert "S0t" in r and (1e-12, pytest.approx(1e-11)) in calls       # the tolerance x 1/10
    assert ("S0t", r["S0t"]) in S.sub_runs(r)
    calls.clear()
    off = S.run_seeded(CONF, "R5", "hydrostatic", {}, (0.0, 1.0), ("speed",), abs_quantities=("component",),
                       probe_s0=True)
    assert "S0t" not in off and "rule_E" not in off


def test_pass_paths_are_counted_apart():
    from cases.r0_264_compare import pass_paths

    rows = {"a": {"section_9": {"placement": "PASS", "rule_E_path": {"speed": "E-1 not raised"}}},
            "b": {"section_9": {"placement": "PASS", "rule_E_path": {"speed": "E-2 rose, fell with the tolerance"}}},
            "c": {"section_9": {"placement": "INVALID"}}}
    out = pass_paths(rows)
    assert out["PASS: E-1 not raised"]["count"] == 1
    assert out["PASS: E-2 rose, fell with the tolerance"]["placements"] == ["b"]
    rows["d"] = {"section_9": {"placement": "PASS (limit 3)", "rule_E_path": {"speed": "E-1 not raised"}}}
    assert pass_paths(rows)["PASS (limit 3): E-1 not raised"]["placements"] == ["d"]



# 12. #264, the user's conditions 2 and 6: the limit (3) targets are their own status, never counted as a pass
def test_a_limit3_target_is_its_own_status():
    from cases.r0_eval_judge import PASS_L3, worst

    rec = fake_seeded(s0=True, mU=[0.0] * 8, n0=0.0)                     # U exactly 0: a limit (3) target
    rec["n0"] = {"speed": 1e-15}
    rec["S0"]["probe"]["intervals"]["speed"] = [1e-15] * 8                # n0 from S0 (9.2)
    m = S.placement(rec, PASS)
    assert m["status"] == PASS_L3 and m["limit3_quantities"] == ["speed"] and m["f2"]["status"] == PASS
    assert S.placement(fake_seeded(s0=True), PASS)["status"] == PASS     # U not exactly 0: an ordinary PASS
    assert S.placement(rec, FAIL)["status"] == FAIL                       # only a PASS becomes PASS (limit 3)
    old = fake_seeded(mU=[0.0] * 8, n0=0.0)                               # version g: no limit (3) status
    assert S.placement(old, PASS)["status"] == PASS
    assert worst([PASS, PASS_L3]) == PASS_L3 and worst([FAIL, PASS_L3]) == FAIL


def test_a_limit3_row_is_not_a_pass_of_the_row_or_the_overall():
    from cases.r0_eval_judge import PASS_L3
    from tests.test_r0_eval_judge import RES

    k = next(x for x in RES if x.startswith("R5z|"))
    rec = copy.deepcopy(RES[k])
    rec["U"]["probe"]["intervals"]["speed"] = [0.0] * 8
    rec["U"]["probe"]["window_max"]["speed"] = 0.0
    rec["n0"] = {"speed": rec["S0"]["probe"]["intervals"]["speed"][0]}
    res = {**RES, k: rec}
    v = E.judge_rows(CONF, ["R5"], res, False)
    assert v["R5"]["measures"]["placement|" + k.replace("z|", "|", 1)]["status"] == PASS_L3
    assert v["R5"]["status"] != PASS
    every = E.judge_rows(CONF, list(E.JUDGES) + list(E.NOT_IMPLEMENTED), res, False)
    assert every["_overall"]["status"] != PASS


# 13. PR #297's second review: design/264 9.9.1's limit (3) definition; S0t's checks only inside rule E
def test_limit3_is_n0_set_by_the_probe():
    from cases.r0_eval_judge import PASS_L3

    rec = fake_seeded(s0=True)                                           # U and S0 equal in interval 1: ordinary
    assert S.placement(rec, PASS)["status"] == PASS
    rec = fake_seeded(s0=True)                                           # E's 7: U not 0 (1e-15), S0 above it
    rec["S0"]["probe"]["intervals"]["speed"][0] = 2e-15
    rec["n0"] = {"speed": 2e-15}
    m = S.placement(rec, PASS)
    assert m["status"] == PASS_L3 and m["limit3_quantities"] == ["speed"]
    r = m["limit3_record"]
    assert r["quantities"]["speed"] == {"m1_U": 1e-15, "m1_S0": 2e-15} and r["eps_rule_g"] == 1e-12
    assert "eps_h_first" in r


def test_limit3_r6_either_quantity():
    from cases.r0_eval_judge import PASS_L3

    rec = fake_seeded(("parasitic", "drift"), s0=True)
    rec["S0"]["probe"]["intervals"]["drift"][0] = 2 * rec["U"]["probe"]["intervals"]["drift"][0]
    rec["n0"]["drift"] = rec["S0"]["probe"]["intervals"]["drift"][0]
    m = S.placement(rec, PASS)
    assert m["status"] == PASS_L3 and m["limit3_quantities"] == ["drift"]


def test_s0t_precondition_does_not_turn_a_fail_into_invalid():
    rec = _rule_e_rec(8.0, 0.1)
    rec["n0"] = {"speed": 1e-12}
    for s in ("S1", "S2"):
        _att(rec, s)["probe"]["intervals"]["speed"][7] *= 100             # both g > 1.5: FAIL
    rec["S0t"]["probe"]["eps1"] = 0.0                                    # S0t fails its precondition (1)
    assert status(rec) == FAIL                                           # C's important 1


@pytest.mark.parametrize("what", ["eps", "seed", "tolerance", "eps1"])
def test_s0t_wiring_is_checked_from_the_record(what):
    rec = _rule_e_rec(8.0, 0.1)
    rec["n0"] = {"speed": 1e-12}
    assert status(rec) == PASS
    p = rec["S0t"]["probe"]
    if what == "eps":
        p["eps"] = 0.0
    elif what == "seed":
        p["seed"] = None
    elif what == "tolerance":
        rec["S0t"]["tolerance"] = 1e-10                                  # not 1/10 of U's
    else:
        p["eps1"] = 1e-14
    st = S.seeded_state(rec)
    assert st["status"] == INVALID and st["quantities"]["speed"]["rule"] == "E"


def test_a_section_9_record_without_the_rule_e_mark_is_missing():
    rec = fake_seeded(s0=True)
    del rec["rule_E"]
    assert status(rec) == MISSING


# 14. design/264 9.8.2 with PR #305: S0t's precondition (1) is read against Ut (the same tolerance, no seed)
@pytest.mark.parametrize("what, want", [("ok", PASS), ("Ut absent", MISSING), ("Ut unconverged", INVALID),
                                        ("Ut no completion", MISSING), ("read against U", INVALID),
                                        ("Ut tolerance", INVALID), ("Ut diverged", INVALID)])
def test_s0t_against_ut(what, want):
    rec = _rule_e_rec(8.0, 0.1)
    rec["n0"] = {"speed": 1e-12}
    if what == "Ut absent":
        del rec["Ut"]
    elif what == "Ut unconverged":
        rec["Ut"]["solves"]["pressure"]["unconverged"] = 1
    elif what == "Ut no completion":
        del rec["Ut"]["completion"]
    elif what == "read against U":
        rec["S0t"]["probe"]["eps1_ref"] = "U"
    elif what == "Ut tolerance":
        rec["Ut"]["tolerance"] = 1e-10
    elif what == "Ut diverged":
        rec["Ut"]["diverged"] = [{"reason": "speed"}]
    st = S.seeded_state(rec)
    assert st["status"] == want, (what, st)
    if want != PASS:
        assert st["quantities"]["speed"]["rule"] == "E"


def test_a_ut_problem_does_not_turn_a_fail_into_invalid():
    rec = _rule_e_rec(8.0, 0.1)
    rec["n0"] = {"speed": 1e-12}
    for s in ("S1", "S2"):
        _att(rec, s)["probe"]["intervals"]["speed"][7] *= 100
    rec["Ut"]["solves"]["pressure"]["unconverged"] = 1
    assert status(rec) == FAIL


def test_the_loop_runs_ut_then_s0t_against_it(monkeypatch):
    calls = []

    def run_one(conf, fn, kw):
        p = E._PROBE["p"]
        calls.append((p.eps, kw.get("tolerance"), p.ref_name))
        p.nsid, p.first = 1, np.zeros(1)
        p.t = [k / 8.0 for k in range(1, 9)]
        v = 0.0 if p.eps == 0 else p.eps
        p.q = {"speed": [v] * 8, "component": [v] * 8}
        if p.eps == 1e-12 and kw.get("tolerance") is None:
            p.q["speed"][3] = 9e-12
        p.eps1, p.eps1_q = p.eps, {"speed": p.eps}
        out = fake_sub(dict(p.q))
        out["tolerance"] = kw.get("tolerance") or 1e-10
        return out
    monkeypatch.setattr(E, "run_one", run_one)
    r = S.run_seeded(CONF, "R5", "hydrostatic", {}, (0.0, 1.0), ("speed",), abs_quantities=("component",),
                     probe_s0=True, rule_e=True)
    assert "Ut" in r and "S0t" in r
    assert calls[2] == (0.0, pytest.approx(1e-11), None)                  # U, S0, then Ut: no seed, the tolerance / 10
    assert calls[3] == (1e-12, pytest.approx(1e-11), "Ut")                # S0t: compared with Ut
    assert r["S0t"]["probe"]["eps1_ref"] == "Ut"
    assert ("Ut", r["Ut"]) in S.sub_runs(r)
