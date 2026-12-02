"""#180 E's method (7347147899): the tests of check_time_alignment and of the checked readings, with the mutation
self-tests (a mutant must make at least one of the battery's checks fail)."""

import math

import numpy as np
import pytest

from prototypes import time_alignment as TA

T2 = 0.5747126436781609


def _ceil_steps(t, dt):
    x = t / dt
    k = round(x)
    return int(k) if abs(x - k) <= 1e-9 * max(1.0, abs(x)) else int(math.ceil(x))


def _t2_group():
    return [{"steps": _ceil_steps(T2, 0.125 / 32 / 2 ** k), "dt": 0.125 / 32 / 2 ** k, "t0": 0.0} for k in range(5)]


def battery(check):
    """E's section 4; returns the list of failed expectations (empty = all hold)."""
    fails = []
    tg = {"t_end": T2}
    # (b) the form T / dt integer -> OK
    gb = [{"steps": 148 * 2 ** k, "dt": T2 / (148 * 2 ** k), "t0": 0.0} for k in range(4)]
    if check(gb, tg)["status"] != "OK":
        fails.append("(b) aligned")
    # (a) the last step shortened -> OK
    ga = []
    for k in range(4):
        dt = 0.125 / 32 / 2 ** k
        n = _ceil_steps(T2, dt)
        ga.append({"steps": n, "dt": dt, "last_dt": T2 - (n - 1) * dt, "t0": 0.0})
    if check(ga, tg)["status"] != "OK":
        fails.append("(a) shortened last step")
    # the current T2 group -> INVALID, max mismatch about 3.4e-3
    r = check(_t2_group(), tg)
    if r["status"] != "INVALID" or not (r["max_mismatch"] and abs(r["max_mismatch"] - 3.41e-3) < 1e-4):
        fails.append("T2 INVALID")
    # the boundary: offsets 1e-10, 5e-10 OK; 2e-9, 1e-6 INVALID
    for off, want in ((1e-10, "OK"), (5e-10, "OK"), (2e-9, "INVALID"), (1e-6, "INVALID")):
        g = [{"steps": 100, "dt": (1.0 + off) / 100, "t0": 0.0}, {"steps": 200, "dt": (1.0 + off) / 200, "t0": 0.0}]
        if check(g, {"t_end": 1.0})["status"] != want:
            fails.append("boundary %g" % off)
    # runs agree with each other but not with the target -> INVALID
    g = [{"steps": 10, "dt": 0.11, "t0": 0.0}, {"steps": 20, "dt": 0.055, "t0": 0.0}]
    if check(g, {"t_end": 1.0})["status"] != "INVALID":
        fails.append("agree but off target")
    # runs disagree with each other although each is within its own tolerance of the target? (spread test)
    g = [{"steps": 1, "dt": 1.0 + 0.9e-9, "t0": 0.0}, {"steps": 1, "dt": 1.0 - 0.9e-9, "t0": 0.0}]
    if check(g, {"t_end": 1.0})["status"] != "INVALID":
        fails.append("spread between runs")
    # the intermediate measurement off -> INVALID
    g = [{"steps": 100, "dt": 0.01, "t0": 0.0, "measure_steps": [26]}, {"steps": 200, "dt": 0.005, "t0": 0.0, "measure_steps": [50]}]
    if check(g, {"t_end": 1.0, "t_measure": [0.25]})["status"] != "INVALID":
        fails.append("measurement off")
    # missing / NaN -> 確かめられない
    for bad in ({"steps": 10, "t0": 0.0}, {"steps": 10, "dt": float("nan"), "t0": 0.0}, {"dt": 0.1, "t0": 0.0}):
        if check([bad, {"steps": 10, "dt": 0.1, "t0": 0.0}], {"t_end": 1.0})["status"] != "確かめられない":
            fails.append("missing %s" % sorted(bad))
    return fails


def test_check_battery():
    assert battery(TA.check_time_alignment) == []


def test_readings_go_through_the_check():
    q = [np.full(4, 1.0 + 0.01 * 2.0 ** -k) for k in range(4)]
    tg = {"t_end": T2}
    bad = _t2_group()[:4]
    w, a, info, chk = TA.grid_word_checked(q, 0.125 / 32, 0.0, bad, tg)
    assert w.startswith("INVALID") and a is None
    c = TA.classify_checked(q, q, 0.125 / 32, bad, bad, tg)
    assert c["word"].startswith("INVALID") and "s" not in c
    good = [{"steps": 148 * 2 ** k, "dt": T2 / (148 * 2 ** k), "t0": 0.0} for k in range(4)]
    w, a, info, chk = TA.grid_word_checked(q, T2 / 148, 0.0, good, tg)
    assert chk["status"] == "OK" and not w.startswith("INVALID")
    c = TA.classify_checked(q, q, T2 / 148, good, good, tg)
    assert c["time_check"]["status"] == "OK"
    miss = [{"steps": 10, "t0": 0.0}] * 4
    assert TA.classify_checked(q, q, 0.1, miss, miss, tg)["word"].startswith("確かめられない")


@pytest.mark.parametrize("mutant", ["always_ok", "loose_rtol", "missing_ok", "no_spread"])
def test_mutants_fail_the_battery(mutant):
    real = TA.check_time_alignment
    if mutant == "always_ok":
        def m(g, t, rtol=TA.RTOL):
            return {"valid": True, "status": "OK", "reasons": [], "max_mismatch": 0.0, "per_run": []}
    elif mutant == "loose_rtol":
        def m(g, t, rtol=TA.RTOL):
            return real(g, t, 1e-3)
    elif mutant == "missing_ok":
        def m(g, t, rtol=TA.RTOL):
            r = real(g, t, rtol)
            return dict(r, status="OK", valid=True) if r["status"] == "確かめられない" else r
    else:
        def m(g, t, rtol=TA.RTOL):
            r = real(g, t, rtol)
            if r["status"] == "INVALID" and all(x.startswith("時刻") for x in r["reasons"]):
                return dict(r, status="OK", valid=True, reasons=[])
            return r
    assert battery(m) != []


def test_bypass_mutant_is_caught(monkeypatch):
    """The reading without the check (a bypass) must be caught: with the check replaced by always-OK the INVALID group
    would read a type word, which the reading test forbids."""
    monkeypatch.setattr(TA, "check_time_alignment",
                        lambda g, t, rtol=TA.RTOL: {"valid": True, "status": "OK", "reasons": [], "max_mismatch": 0.0, "per_run": []})
    q = [np.full(4, 1.0 + 0.01 * 2.0 ** -k) for k in range(4)]
    c = TA.classify_checked(q, q, 0.125 / 32, _t2_group()[:4], _t2_group()[:4], {"t_end": T2})
    assert not c["word"].startswith("INVALID")          # the bypass reads a word: the reading test above catches it
