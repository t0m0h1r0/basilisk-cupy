"""#168 (C's review of PR #235, the user's decision of 2026-11-29): the verdicts of cases/r0_eval never PASS on
abnormal data. For every row, synthetic runs that PASS are built from the row's own job list; then one thing at a
time is broken (a diverged run, NaN, a missing run, an empty comparison, a run stopped half-way, an inconsistent
reference) and the row must not PASS."""

import copy
import math

import pytest

from cases import r0_eval as E
from cases.r0_eval_judge import FAIL, INVALID, MISSING, NOT_RUN, PASS, growth, not_worse

pytestmark = pytest.mark.xdist_group("r0_eval_judge")
CONF = E.config("r0")
ROWS_PASSING = ("R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "R10", "S3", "A1", "A7")


def _drop(n):
    iv = [1e-3 / k for k in range(1, 9)]                   # decreasing: g < 1, old < 1
    q = {"max": 1.0 / n, "late_max": 1e-12, "end": 1e-12, "intervals": iv, "halves": (1e-4, 1e-3)}
    return {"parasitic": dict(q), "drift": dict(q, max=0.5 / n), "old": dict(q), "divergence": 1e-12}


def fake_run(key, kw):
    out = _fake(key, kw)
    out.setdefault("divergence", 1e-12)
    if "t_end" in kw:
        out["t"], out["t_end"] = kw["t_end"], kw["t_end"]
    if "steps" in kw and key.split("|")[0] in ("A7", "A7x"):
        out["steps"], out["steps_asked"] = kw["steps"], kw["steps"]
    return out


def _fake(key, kw):
    p = key.split("|")[0]
    n = kw.get("N") or (kw.get("n") if isinstance(kw.get("n"), int) else None) or 32
    if p == "R1a":
        return {"errors": [{"max": 1.0 / n ** 2, "rms": 0.5 / n ** 2, "steps": 10 * n} for _ in range(3)]}
    if p == "R1b":
        return {"errors": [{"max": 1e-3, "rms": 1e-3, "steps": 10 * n}]}
    if p == "R2":
        return {"velocity_error": 1e-12, "mass": 0.0, "momentum": 1e-13, "divergence": 1e-12}
    if p == "R3v":
        return {"momentum_change": 1e-13, "divergence": 1e-12}
    if p == "R5":
        return {"u_t1": 0.0, "u_t20": 0.0}
    if p in ("R6", "R6x", "R7", "R7s", "R7x", "A7", "A7x"):
        return dict(_drop(n), t=1.0, t_end=1.0)
    if p == "R8":
        return {"momentum_max": 1e-13, "divergence": 1e-12, "t": 2.0, "umax": 1.0, "dt_min": 1e-3, "dt_first": 1e-3,
                "ke_increase_max": 1e-5}
    if p in ("R9", "R9s"):
        return {"wave_errors": {"period": 1e-3, "damping": 1e-3, "amplitude": 1e-3}, "divergence": 1e-12}
    if p == "R10":
        return {"rows": [{"error": {"all": {"L2": (k + 1.0) / n}}} for k in range(3)], "divergence": 1e-12}
    if p == "R11":
        return {"v_max": 0.2417, "yc_end": 1.081, "mass": 0.0, "t": 3.0}
    if p == "S3":
        return {"rows": [{"mass": 0.0, "momentum": 0.0, "divergence": 1e-12, "all": {"L2": 1.0 / n},
                          "gap": 1.0 / n} for _ in range(3)]}
    if p == "S3long":
        return {"rows": [{"gap_max_since_last": 1e-3} for _ in range(5)]}
    if p == "A1":
        return {"max_err": 1e-12}
    if p == "A5":
        return {"err_max": 1e-3}
    raise KeyError(p)


def build(row):
    res = {}
    keys = []
    for r in (row,) if row != "R4" else E.JUDGES:
        if not E.ROWS.get(r):
            continue
        for key, c, fn, kw in E.ROWS[r](CONF, False):
            res[key] = fake_run(key, kw)
            keys.append(key)
    return res, keys


def judge(row, res, keys):
    own = keys if row == "R4" else [k for k, *_ in E.ROWS[row](CONF, False)]
    return E.JUDGES[row](CONF, res, False, own)["status"]


@pytest.mark.parametrize("row", ROWS_PASSING)
def test_synthetic_runs_pass(row):
    res, keys = build(row)
    assert judge(row, res, keys) == PASS


def _corruptions(row, res, keys):
    own = keys if row == "R4" else [k for k, *_ in E.ROWS[row](CONF, False)]
    k0 = own[0]
    yield "diverged", {**res, k0: {**res[k0], "failed": "blow-up at t = 0.1"}}
    bad = copy.deepcopy(res)

    def nanify(x):
        if isinstance(x, dict):
            return {a: nanify(b) for a, b in x.items()}
        if isinstance(x, list):
            return [nanify(b) for b in x]
        return math.nan if isinstance(x, float) else x

    bad[k0] = nanify(bad[k0])
    yield "nan", bad
    yield "missing", {k: v for k, v in res.items() if k != k0}
    others = [k for k in own if ("|basilisk|" in k or "|conserving-base|" in k) and not k.split("|")[0].endswith("x")]
    if others:
        yield "empty comparison", {k: v for k, v in res.items() if k not in others}
    stopped = copy.deepcopy(res)
    for k in own:
        if "rows" in stopped[k]:
            stopped[k]["rows"] = stopped[k]["rows"][:1]
        for q in ("parasitic", "drift"):
            if q in stopped[k]:
                stopped[k][q]["intervals"] = stopped[k][q]["intervals"][:3]
                stopped[k][q]["late_max"] = None
        if "errors" in stopped[k]:
            stopped[k]["errors"] = stopped[k]["errors"][:1]
        if "u_t20" in stopped[k]:
            stopped[k]["u_t20"] = None
        if "t_end" in stopped[k]:
            stopped[k]["t"] = 0.5 * stopped[k]["t_end"]
        if "steps_asked" in stopped[k]:
            stopped[k]["steps"] = stopped[k]["steps_asked"] // 2
    if stopped != res:
        yield "stopped half-way", stopped
    ref = copy.deepcopy(res)
    touched = False
    for k in own:
        if "wave_errors" in ref[k]:
            ref[k]["wave_errors"] = {"period": None, "damping": float("inf"), "amplitude": None}
            touched = True
    if touched and row == "R9":                            # the rows that use a reference
        yield "inconsistent reference", ref


@pytest.mark.parametrize("row", ROWS_PASSING)
def test_abnormal_data_never_passes(row):
    res, keys = build(row)
    for what, broken in _corruptions(row, res, keys):
        st = judge(row, broken, keys)
        assert st != PASS, (row, what)
        assert st in (FAIL, MISSING, INVALID), (row, what, st)


def test_rows_that_can_not_pass_yet():
    for row in ("R11", "A5"):
        res, keys = build(row)
        assert judge(row, res, keys) != PASS                # the circularity / the second set-up are not implemented


def test_helpers():
    assert growth(None)[0] == MISSING
    assert growth([1e-3] * 7)[0] == MISSING
    assert growth([1e-3] * 7 + [float("nan")])[0] == INVALID
    assert growth([1e-3] * 8, (1e-3, 1e-3))[0] == PASS
    assert growth([1e-3] * 7 + [1e-2], (1e-2, 1e-3))[0] == FAIL
    assert growth([1e-3] * 8)[0] == MISSING                 # the old reading is required
    assert not_worse(1.0, {})[0:] == MISSING
    assert not_worse(1.0, {"a": None}) == MISSING
    assert not_worse(float("nan"), {"a": 1.0}) == INVALID
    assert not_worse(1.0, {"a": 2.0}) == PASS
    assert not_worse(2.0, {"a": 1.0}) == FAIL


def test_quick_is_not_run():
    res, keys = build("R2")
    assert E.JUDGES["R2"](CONF, res, True, keys)["status"] == NOT_RUN
