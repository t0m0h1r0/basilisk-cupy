"""#168 (C's and E's reviews of PR #235, the user's decision of 2026-11-29): the verdicts of cases/r0_eval never PASS
on abnormal data, and every condition is fixed at its threshold.

1. For every row, synthetic runs that PASS are built from the row's own job list (in the shape of the real outputs:
   a completion record and the per-step monitor on every run; checked against small real runs below).
2. One thing at a time is broken (a diverged run, NaN, a missing run, a missing comparison, a run stopped half-way,
   NaN met in a step, a program error, an inconsistent reference): the row must not PASS.
3. Each condition just inside its threshold PASSes and just outside FAILs (E5: the mutations of the judge must fail).
4. Every status is one of the five strings."""

import copy
import math

import pytest

from cases import r0_eval as E
from cases.r0_eval_judge import FAIL, INVALID, MISSING, NOT_RUN, PASS, STATUSES, growth, not_worse, worst

pytestmark = pytest.mark.xdist_group("r0_eval_judge")
CONF = E.config("r0")
ROWS_PASSING = ("R1", "R2", "R3", "R4", "R6", "R7", "R8", "R9", "S3", "A1", "A7", "A8")
ROWS_HELD = ("R5", "R10", "R11", "A5")              # a part on hold / not implemented: never PASS (E4)
SOLVES = {"solves": 100, "unconverged": 0, "at_limit": 0, "nonfinite": 0, "max_cycles": 8, "max_residual": 9e-11,
          "max_residual_over_tolerance": 0.9, "first_unconverged_step": None, "unconverged_steps": 0}
MON = {"momentum_max": 1e-13, "mass_max": 1e-14, "ke_increase_max": 1e-5, "umax_max": 1.0, "divergence_max": 1e-12,
       "divergence_t0": 1e-12, "dt_min": 1e-3, "dt_last": 1e-3}   # t0: judge 2026-11-30i (#247)


def _drop(n):
    iv = [1e-3 / k for k in range(1, 9)]                    # decreasing: g < 1, old < 1
    q = {"max": 1.0 / n, "late_max": 1e-12, "end": 1e-12, "intervals": iv, "halves": (1e-4, 1e-3)}
    return {"parasitic": dict(q), "drift": dict(q, max=0.5 / n), "old": dict(q)}


def _fake(key, kw):
    p = key.split("|")[0]
    n = kw.get("N") or (kw.get("n") if isinstance(kw.get("n"), int) else None) or 32
    if p == "R1a":
        return {"errors": [{"max": 1.0 / n ** 2, "rms": 0.5 / n ** 2, "steps": 10 * n} for _ in range(3)]}
    if p == "R1b":
        return {"pairs": [{"a1_max": 1.0 / n}, {"a1_max": 1.0 / n}]}
    if p == "R2":
        return {"velocity_error": 1e-12, "mass": 0.0, "momentum": 1e-13}
    if p == "R3v":
        return {"momentum_change": 1e-13}
    if p == "R5":
        return {"u_t1": 0.0, "u_t20": 0.0}
    if p in ("R5z", "R6z", "R6zx"):                       # #264: a seeded record that PASSes
        from tests.test_r0_eval_seeded import fake_seeded

        return fake_seeded(tuple(kw["quantities"]), s0=bool(kw.get("probe_s0")))
    if p in ("R6", "R6x", "R7", "R7s", "R7m", "R7x", "A7", "A7x", "A8"):
        return _drop(n)
    if p == "R8":
        return {"dt_first": 1e-3}
    if p in ("R9", "R9s"):
        return {"wave_errors": {"period": 1e-3, "damping": 1e-3, "amplitude": 1e-3}}
    if p == "R10":
        return {"rows": [{"error": {"all": {"L2": (k + 1.0) / n}}} for k in range(3)]}
    if p in ("R11", "R11t"):
        return {"v_max": 0.2417, "yc_end": 1.081, "t": 3.0}
    if p == "S3":
        return {"rows": [{"all": {"L2": 1.0 / n}, "gap": 1.0 / n} for _ in range(3)]}
    if p == "S3long":
        return {"rows": [{"gap_max_since_last": 1e-3} for _ in range(5)]}
    if p == "A1":
        return {"max_err": 1e-12}
    if p == "A5":
        return {"err_max": 1e-3}
    raise KeyError(p)


def fake_run(key, kw):
    out = _fake(key, kw)
    if out.get("seeded"):                    # #264: a compound record as the real one (no top-level completion etc.)
        return out
    out["completion"] = {"reached": True, "nan": False, "t": 1.0, "t_target": 1.0, "steps": 100, "steps_target": None}
    out["monitor"] = dict(MON)
    out["solves"] = {k: dict(SOLVES) for k in ("viscous", "pressure")}
    return out


def build():
    res, keys = {}, {}
    for r, jobs in E.ROWS.items():
        if not jobs:
            continue
        keys[r] = []
        for key, c, fn, kw in jobs(CONF, False):
            res[key] = fake_run(key, kw)
            keys[r].append(key)
    return res, keys


RES, KEYS = build()


def judge(row, res):
    return E.judge_rows(CONF, [row], res, False)[row]


def statuses(v):
    out = [v.get("status")]
    for m in (v.get("measures") or {}).values():
        out.append(m.get("status"))
    return out


@pytest.mark.parametrize("row", ROWS_PASSING)
def test_synthetic_runs_pass(row):
    v = judge(row, RES)
    assert v["status"] == PASS, [(k, m["status"]) for k, m in v["measures"].items() if m["status"] != PASS][:5]


@pytest.mark.parametrize("row", ROWS_HELD)
def test_held_rows_never_pass(row):
    assert judge(row, RES)["status"] != PASS


def test_every_status_is_one_of_five():
    out = E.judge_rows(CONF, list(E.JUDGES) + list(E.NOT_IMPLEMENTED), RES, False)
    for r, v in out.items():
        for st in statuses(v):
            assert st in STATUSES, (r, st)
    assert out["_overall"]["status"] != PASS


def _corruptions(row):
    own = [k for ks in KEYS.values() for k in ks] if row == "R4" else KEYS.get(row, [])
    k0 = own[0]
    yield "diverged", {**RES, k0: {**RES[k0], "failed": "blow-up at t = 0.1"}}
    yield "program error", {**RES, k0: {**RES[k0], "error": "ZeroDivisionError()"}}
    yield "stopped by the monitor", {**RES, k0: {**RES[k0], "diverged": [{"reason": "speed 1e+30", "step": 2}]}}
    bad = copy.deepcopy(RES)

    def nanify(x):
        if isinstance(x, dict):
            return {a: nanify(b) for a, b in x.items()}
        if isinstance(x, list):
            return [nanify(b) for b in x]
        return math.nan if isinstance(x, float) else x

    bad[k0] = dict(nanify({k: v for k, v in bad[k0].items() if k != "completion"}), completion=bad[k0]["completion"])
    yield "nan values", bad
    yield "nan met in a step", {**RES, k0: {**RES[k0], "completion": {**RES[k0]["completion"], "nan": True}}}
    yield "stopped half-way", {**RES, k0: {**RES[k0], "completion": {**RES[k0]["completion"], "reached": False}}}
    yield "no completion record", {**RES, k0: {a: b for a, b in RES[k0].items() if a != "completion"}}
    yield "an unconverged solve", {**RES, k0: {**RES[k0], "solves": {**RES[k0]["solves"], "viscous": {
        **SOLVES, "unconverged": 3, "unconverged_steps": 3, "max_residual_over_tolerance": 4.9e4}}}}
    yield "a non-finite residual", {**RES, k0: {**RES[k0], "solves": {**RES[k0]["solves"], "pressure": {
        **SOLVES, "nonfinite": 1, "unconverged": 1}}}}
    yield "no record of the solves", {**RES, k0: {a: b for a, b in RES[k0].items() if a != "solves"}}
    yield "missing", {k: v for k, v in RES.items() if k != k0}
    others = [k for k in own if ("|basilisk|" in k or "|conserving-base|" in k) and not k.split("|")[0].endswith("x")]
    if others and row in ("R7", "R9", "R11", "A7"):         # the rows whose verdict compares (R6 only records)
        yield "missing comparison", {k: v for k, v in RES.items() if k not in others}
        yield "comparison error", {**RES, others[0]: {**RES[others[0]], "error": "x"}}
    if row == "R9":
        yield "inconsistent reference", {**RES, k0: {**RES[k0], "invalid_reference": "1 of 999 samples"}}


@pytest.mark.parametrize("row", ROWS_PASSING)
def test_abnormal_data_never_passes(row):
    for what, broken in _corruptions(row):
        st = judge(row, broken)["status"]
        assert st in (FAIL, MISSING, INVALID, NOT_RUN), (row, what, st)


@pytest.mark.parametrize("row", ROWS_PASSING)
def test_stopped_by_the_monitor_is_fail(row):
    """#252: a run the monitor stopped (multigrid / speed cap) makes its row FAIL (not INVALID, not PASS)."""
    own = [k for ks in KEYS.values() for k in ks] if row == "R4" else KEYS.get(row, [])
    k0 = own[0]
    broken = {**RES, k0: {**RES[k0], "diverged": [{"reason": "mgu: 100 cycles, residual 6.4 -> 4.9e+37", "step": 2}],
                          "completion": {**RES[k0]["completion"], "reached": False}}}
    assert judge(row, broken)["status"] == FAIL, row


def test_r3_and_r4_read_the_other_rows():
    # E1: R3 reads R2's and R8's momentum; C2: R4 is MISSING when another row's runs are absent
    for k in KEYS["R2"][:1] + KEYS["R8"][:1]:
        bad = {**RES, k: {**RES[k], "monitor": {**MON, "momentum_max": 1.0}}}
        assert judge("R3", bad)["status"] == FAIL
    only = {k: v for k, v in RES.items() if k.startswith("R2|")}
    assert judge("R4", only)["status"] == MISSING


def test_not_applicable_is_not_run():
    k = KEYS["R2"][0]
    assert judge("R2", {**RES, k: {"not_run": "face_density = mean"}})["status"] == NOT_RUN


# --- E5: each condition just inside / just outside its threshold ----------------------------------------------------
def _set(res, key, path, value):
    r = copy.deepcopy(res[key])
    x = r
    for p in path[:-1]:
        x = x[p]
    x[path[-1]] = value
    return {**res, key: r}


BOUNDARIES = [
    # (row, key prefix, path, inside, outside)
    ("R2", "R2|", ("velocity_error",), 1e-8, 1.01e-8),
    ("R2", "R2|", ("monitor", "mass_max"), 1e-10, 1.01e-10),
    ("R2", "R2|", ("monitor", "momentum_max"), 1e-9, 1.01e-9),
    ("R3", "R3v|", ("monitor", "momentum_max"), 1e-9, 1.01e-9),
    ("R4", "R2|", ("monitor", "divergence_max"), 1e-8, 1.01e-8),
    ("R6", "R6|r0|", ("parasitic", "late_max"), 1e-8, 1.01e-8),
    ("R6", "R6|r0|", ("drift", "late_max"), 1e-8, 1.01e-8),
    ("R8", "R8|64|0.5", ("monitor", "ke_increase_max"), 0.01, 0.0101),
    ("R8", "R8|", ("monitor", "umax_max"), 10.0, 10.01),
    ("R8", "R8|", ("monitor", "mass_max"), 1e-10, 1.01e-10),
    ("R8", "R8|", ("monitor", "dt_min"), 1e-6, 0.99e-6),
    ("A1", "A1|", ("max_err",), 1e-8, 1.01e-8),
    ("S3", "S3|", ("monitor", "mass_max"), 1e-10, 1.01e-10),
    ("S3", "S3|", ("monitor", "momentum_max"), 1e-9, 1.01e-9),
    ("S3", "S3|", ("monitor", "divergence_max"), 1e-8, 1.01e-8),
]


@pytest.mark.parametrize("row,prefix,path,inside,outside", BOUNDARIES)
def test_thresholds(row, prefix, path, inside, outside):
    key = [k for k in RES if k.startswith(prefix)][0]
    assert judge(row, _set(RES, key, path, inside))["status"] == PASS
    assert judge(row, _set(RES, key, path, outside))["status"] == FAIL


def test_r1_order_thresholds():
    for p, want in ((1.81, PASS), (1.79, FAIL)):            # (a): slope over N >= 96 >= 1.8
        res = copy.deepcopy(RES)
        for k in KEYS["R1"]:
            if k.startswith("R1a|"):
                n = int(k.split("|")[3])
                for e in res[k]["errors"]:
                    e["max"] = e["rms"] = n ** -p
        assert judge("R1", res)["status"] == want
    for p, want in ((0.81, PASS), (0.79, FAIL)):            # (b): order of the dt coefficient >= 0.8
        res = copy.deepcopy(RES)
        for k in KEYS["R1"]:
            if k.startswith("R1b|"):
                n = int(k.split("|")[2])
                res[k]["pairs"][0]["a1_max"] = n ** -p
        assert judge("R1", res)["status"] == want


def test_r7_not_worse_and_decreasing():
    res = copy.deepcopy(RES)
    k = [k for k in KEYS["R7"] if k.startswith("R7|r0|32|")][1]     # not the spread's base position
    res[k]["parasitic"]["max"] = 1.0 / 32 * 1.01
    assert judge("R7", res)["status"] == FAIL
    res = copy.deepcopy(RES)
    for k in KEYS["R7"]:
        if k.startswith("R7|") and "|128|" in k:
            res[k]["parasitic"]["max"] = 1.0 / 64
    assert judge("R7", res)["status"] == FAIL


def test_a7_growth_thresholds():
    for g, want in ((1.5, PASS), (1.51, FAIL)):
        res = copy.deepcopy(RES)
        for k in KEYS["A7"]:                                # every configuration alike (the size comparison)
            if k.startswith("A7|"):
                res[k]["parasitic"]["intervals"] = [1e-3] * 7 + [1e-3 * g]
        assert judge("A7", res)["status"] == want
    for old, want in ((1.1, PASS), (1.11, FAIL)):
        res = copy.deepcopy(RES)
        for k in KEYS["A7"]:
            if k.startswith("A7|"):
                res[k]["drift"]["halves"] = (1e-3 * old, 1e-3)
        assert judge("A7", res)["status"] == want


def test_r9_and_r10_conditions():
    res = copy.deepcopy(RES)
    k = [k for k in KEYS["R9"] if k.startswith("R9|r0|64|")][1]
    res[k]["wave_errors"]["damping"] = 1.01e-3
    assert judge("R9", res)["status"] == FAIL
    res = copy.deepcopy(RES)
    k = [k for k in KEYS["R10"] if "poiseuille/force" in k and "centre" in k and k.endswith("|128")][0]
    res[k]["rows"][2]["error"]["all"]["L2"] = 1.0
    v = judge("R10", res)
    assert any(m["status"] == FAIL for m in v["measures"].values())


def test_s3_conditions():
    res = copy.deepcopy(RES)
    k = [k for k in KEYS["S3"] if k.startswith("S3|") and k.endswith("|256")][0]
    res[k]["rows"][1]["all"]["L2"] = 1.0
    assert judge("S3", res)["status"] == FAIL
    res = copy.deepcopy(RES)
    k = [k for k in KEYS["S3"] if k.startswith("S3long|")][0]
    res[k]["rows"][4]["gap_max_since_last"] = 1.2e-3
    assert judge("S3", res)["status"] == FAIL


def test_helpers():
    assert growth(None)[0] == MISSING
    assert growth([1e-3] * 7)[0] == MISSING
    assert growth([1e-3] * 7 + [float("nan")])[0] == INVALID
    assert growth([1e-3] * 8, (1e-3, 1e-3))[0] == PASS
    assert growth([1e-3] * 8)[0] == MISSING
    assert not_worse(1.0, {}) == MISSING
    assert not_worse(1.0, {"a": None}) == MISSING
    assert not_worse(float("nan"), {"a": 1.0}) == INVALID
    assert worst([PASS, "weird"]) == INVALID
    assert worst([]) == MISSING


def test_config_check():
    with pytest.raises(ValueError):
        E.check_config(dict(E.config("r0"), fix=True))
    with pytest.raises(ValueError):
        E.check_config(dict(E.config("r0"), time="d1"))
    out = E.run_one(dict(E.config("r0"), face_density="mean"), "capwave", dict(n=16, t_end=0.01))
    assert out.get("not_run")


@pytest.mark.parametrize("fn,kw", [
    ("static_drop", dict(n=16, curvature="numerical", t_end=0.01)),
    ("drop_translation", dict(n=16, U=(1.0, 0.0), periods=0.05)),
    ("free_stream", dict(name="square", ratio=1e3, U=(1.0, 0.0), n=16, cfl=0.5, steps=3)),
])
def test_real_outputs_have_the_judged_keys(fn, kw):
    """E2: the synthetic runs' shape is the real one (a completion record and the monitor on every run)."""
    out = E.run_one(E.config("r0"), fn, kw)
    assert out["completion"]["reached"] is True and out["completion"]["nan"] is False
    for k in MON:
        if k == "ke_increase_max" and fn == "static_drop":
            continue                                        # at rest at t = 0: no relative kinetic energy
        assert k in out["monitor"], k


def test_nan_in_a_real_run_is_caught():
    """E2: NaN injected into a real case: the run is not usable (and its row can not PASS)."""
    from basilisk_cupy.time import basilisk_centered as bcm

    orig = bcm.CenteredNS.step
    count = [0]

    def step(self):
        orig(self)
        count[0] += 1
        if count[0] == 2:
            self.u[0].interior = self.u[0].interior * math.nan

    bcm.CenteredNS.step = step
    try:
        out = E.run_one(E.config("r0"), "free_stream", dict(name="square", ratio=1e3, U=(1.0, 0.0), n=16, cfl=0.5,
                                                            steps=4))
    finally:
        bcm.CenteredNS.step = orig
    st = judge("A1", {**RES, KEYS["A1"][0]: out})["status"]
    assert st != PASS and (out["completion"]["nan"] or not out["completion"]["reached"])


@pytest.mark.parametrize("rows", [["R2"], ["R2", "A1"], ROWS_PASSING])
def test_overall_over_every_mandatory_row(rows):
    """#168 C2 (E): judging some rows only never gives an overall PASS; the rows not judged are MISSING and listed."""
    out = E.judge_rows(CONF, list(rows), RES, False)
    assert all(out[r]["status"] == PASS for r in rows if r in ROWS_PASSING)
    ov = out["_overall"]
    assert ov["status"] != PASS
    every = set(E.JUDGES) | set(E.NOT_IMPLEMENTED)
    assert set(ov["not_judged_now"]) == every - set(rows)


def test_r1b_reads_both_cfl_pairs():
    """#168 C3 (E): design/168 R1 (b) (#251) reads both CFL pairs (4 orders); the second pair at order 0 fails."""
    bad = copy.deepcopy(RES)
    for k in KEYS["R1"]:
        if k.startswith("R1b|"):
            bad[k]["pairs"][1]["a1_max"] = 1.0                 # no h dependence in the second pair
    v = judge("R1", bad)
    assert v["status"] == FAIL
    assert any("CFL 0.25/0.125" in m and s["status"] == FAIL for m, s in v["measures"].items())
    assert all(s["status"] == PASS for m, s in v["measures"].items() if "CFL 0.5/0.25" in m)


def test_r4_needs_r11_at_the_common_tolerance():
    """#168 C3 (E): R4 includes R11's N = 32 run at 1e-10 (R11t); without it R4 is MISSING, with a large divergence
    in it R4 fails; R11's 1e-6 runs stay out of R4."""
    k = [x for x in RES if x.startswith("R11t|")]
    assert len(k) == 1
    assert judge("R4", {a: b for a, b in RES.items() if a != k[0]})["status"] == MISSING
    assert judge("R4", {**RES, k[0]: {**RES[k[0]], "monitor": {**MON, "divergence_max": 1e-6}}})["status"] == FAIL
    r11 = [x for x in RES if x.startswith("R11|")][0]
    assert judge("R4", {**RES, r11: {**RES[r11], "monitor": {**MON, "divergence_max": 1e-6}}})["status"] == PASS


def test_r3_of_a_non_conserving_configuration_is_not_run():
    """#168 M1 (E): (i)'s R3 has no drop in the vortex: NOT RUN, never PASS on R2 and R8 alone."""
    conf = E.config("basilisk")
    jobs = []
    for r in ("R2", "R3", "R8"):
        jobs += E.ROWS[r](conf, False)
    res = {k: fake_run(k, kw) for k, _, _, kw in jobs}
    v = E.judge_rows(conf, ["R3"], res, False)["R3"]
    assert v["measures"]["vortex"]["status"] == NOT_RUN and v["status"] == NOT_RUN


def test_r11_case2_a_comparison_stopped_half_way_is_not_left_out():
    """#168 M2 (E): a comparison run that stopped before t = 3 without a divergence makes case 2 MISSING; a confirmed
    divergence (the monitor's stop or NaN) is left out as design/168 R11 says."""
    others = [k for k in RES if k.startswith("R11|") and "|2|" in k and "|r0|" not in k]
    assert others
    half = {**RES}
    for k in others:
        half[k] = {**RES[k], "completion": {**RES[k]["completion"], "reached": False}}
    v = judge("R11", half)
    assert all(v["measures"]["case2|%d" % n]["status"] == MISSING for n in (32, 64, 128))
    div = {**RES}
    for k in others:
        div[k] = {**RES[k], "completion": {**RES[k]["completion"], "reached": False, "nan": True}}
    v = judge("R11", div)
    assert all(v["measures"]["case2|%d" % n]["status"] == PASS for n in (32, 64, 128))


# --- #168 M3 (E's surviving mutations): the measures fixed one by one -------------------------------------------------
def test_r7_drift_is_compared():
    res = copy.deepcopy(RES)
    k = [k for k in KEYS["R7"] if k.startswith("R7|r0|32|")][1]
    res[k]["drift"]["max"] = 0.5 / 32 * 1.01
    v = judge("R7", res)
    assert v["status"] == FAIL and v["measures"]["drift|N32"]["status"] == FAIL
    assert v["measures"]["parasitic|N32"]["status"] == PASS


def test_wave_errors_mark_a_reference_that_does_not_cover_the_samples():
    """E6 through _wave_errors itself (not a hand-set mark): a sample time without a reference value."""
    ref, _ = E.capwave_reference(32, 0.0)
    ts = sorted(ref)[:20]
    good = {"n": 32, "dy": 0.0, "amplitude": [(t, ref[t]) for t in ts], "period": None, "damping": None}
    e = E._wave_errors(good)
    assert e is not None and e["amplitude"] == 0.0 and "invalid_reference" not in good
    bad = dict(good, amplitude=good["amplitude"] + [(ts[-1] + 1.23e-4, 0.0)])
    assert E._wave_errors(bad) is None and "1 of 21" in bad["invalid_reference"]


@pytest.mark.parametrize("dv,want", [(0.005, PASS), (0.015, FAIL)])
def test_r11_case2_agreement_one_percent(dv, want):
    res = copy.deepcopy(RES)
    for n in (32, 64, 128):
        k = E._K("R11", "r0", 2, n)
        res[k]["v_max"] = res[k]["v_max"] * (1 + dv)
    v = judge("R11", res)
    assert all(v["measures"]["case2|%d" % n]["status"] == want for n in (32, 64, 128))


def test_r11_case2_speed_bound():
    res = copy.deepcopy(RES)
    k = E._K("R11", "r0", 2, 64)
    res[k]["monitor"] = {**MON, "umax_max": 10.0 * math.sqrt(0.98 * 0.5) * 1.01}
    v = judge("R11", res)
    assert v["measures"]["case2|64|umax"]["status"] == FAIL
    assert v["measures"]["case2|32|umax"]["status"] == PASS


@pytest.mark.parametrize("u1,u20,want", [(1e-8, 1.1e-8, PASS), (1.01e-8, 1e-9, FAIL), (1e-9, 1.11e-9, FAIL)])
def test_r5_measures(u1, u20, want):
    res = copy.deepcopy(RES)
    k = [k for k in KEYS["R5"]][0]
    res[k]["u_t1"], res[k]["u_t20"] = u1, u20
    assert judge("R5", res)["measures"][k]["status"] == want


@pytest.mark.parametrize("ratio,want", [(1.005, PASS), (1.02, FAIL)])
def test_a5_one_percent(ratio, want):
    res = copy.deepcopy(RES)
    k = E._K("A5", 1e-7)
    res[k]["err_max"] = res[E._K("A5", None)]["err_max"] * ratio
    assert judge("A5", res)["measures"]["tg"]["status"] == want


def test_no_pressure_solve_recorded_is_missing():
    """#168 (E's minor 1): a record with zero pressure solves is not a record (a moved call site): MISSING."""
    k0 = KEYS["R2"][0]
    bad = {**RES, k0: {**RES[k0], "solves": {"viscous": dict(SOLVES), "pressure": {**SOLVES, "solves": 0}}}}
    assert judge("R2", bad)["status"] == MISSING


@pytest.mark.parametrize("dv,want", [(0.005, PASS), (0.015, FAIL)])
def test_r11_case1_one_percent(dv, want):
    """#168 (E's minor 4): R11 case 1's agreement with Hysing within 1% is fixed per measure (the row can not PASS
    while the circularity is missing)."""
    res = copy.deepcopy(RES)
    from cases.r0_parts import HYSING

    for n in (32, 64, 128):
        k = E._K("R11", "r0", 1, n)
        res[k]["v_max"] = HYSING[1]["v_max"] * (1 + dv)
        res[k]["yc_end"] = 1.081
    v = judge("R11", res)
    assert all(v["measures"]["case1|%d|values" % n]["status"] == want for n in (64, 128))
    assert v["measures"]["case1|32|values"]["status"] == PASS          # N = 32 is recorded, not judged


def test_diverged_with_unconverged_solves_is_noted():
    """#168 (E's minor 1): a run that diverged with an unconverged solve stays FAIL, and its row measure says so."""
    k0 = KEYS["R8"][0]
    bad = {**RES, k0: {**RES[k0], "diverged": [{"reason": "speed", "step": 2}], "diverged_with_unconverged_solves": True,
                       "solves": {**RES[k0]["solves"], "viscous": {**SOLVES, "unconverged": 2}}}}
    m = judge("R8", bad)["measures"]["run|" + k0]
    assert m["status"] == FAIL and "solve did not converge" in m["note"]


# PR #325 E's Major 1 / Minor: every measure reading divergence_max treats a record without t = 0 the same way
def _drop_t0(rec):
    import copy as _c

    r = _c.deepcopy(rec)

    def walk(x):
        if isinstance(x, dict):
            if "divergence_max" in x:
                x.pop("divergence_t0", None)
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(r)
    return r


@pytest.mark.parametrize("row,prefix", [("R4", "R2|"), ("R2", "R2|"), ("S3", "S3|"), ("R4", "R5z|")])
def test_a_pass_without_t0_is_missing(row, prefix):
    res = {k: (_drop_t0(v) if k.startswith(prefix) else v) for k, v in RES.items()}
    v = judge(row, res)
    hit = [m for name, m in v["measures"].items() if m.get("status") == MISSING and "t = 0" in (m.get("note") or "")]
    assert hit, (row, prefix)
    assert judge(row, RES)["status"] == PASS
