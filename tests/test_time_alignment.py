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


# --- #496: E's six uncovered points and their mutants; C's correspondence; the roster of direct calls ----------------

def battery2(check):
    fails = []
    # (i) t0 != 0: the end t0 + sum dts
    g = [{"steps": 10, "dt": 0.07, "t0": 0.3}, {"steps": 20, "dt": 0.035, "t0": 0.3}]
    if check(g, {"t_end": 1.0})["status"] != "OK":
        fails.append("(i) t0 = 0.3 aligned")
    if check(g, {"t_end": 0.7})["status"] != "INVALID":
        fails.append("(i) t0 ignored")
    # (ii) all runs at the same WRONG intermediate time -> INVALID
    g = [{"steps": 100, "dt": 0.01, "t0": 0.0, "measure_steps": [30]}, {"steps": 200, "dt": 0.005, "t0": 0.0, "measure_steps": [60]}]
    if check(g, {"t_end": 1.0, "t_measure": [0.25]})["status"] != "INVALID":
        fails.append("(ii) same wrong measurement")
    # (iii) the number of measurements differs from the targets -> 確かめられない
    g = [{"steps": 100, "dt": 0.01, "t0": 0.0, "measure_steps": [25, 50]}, {"steps": 200, "dt": 0.005, "t0": 0.0, "measure_steps": [50, 100]}]
    if check(g, {"t_end": 1.0, "t_measure": [0.25]})["status"] != "確かめられない":
        fails.append("(iii) measurement count")
    # (iv) only the intermediate times differ between the runs (both within the target bound of their own) -> INVALID
    g = [{"steps": 2, "dts": [0.25 + 0.6e-9, 0.75 - 0.6e-9], "t0": 0.0, "measure_steps": [1]},
         {"steps": 2, "dts": [0.25 - 0.6e-9, 0.75 + 0.6e-9], "t0": 0.0, "measure_steps": [1]}]
    if check(g, {"t_end": 1.0, "t_measure": [0.25]})["status"] != "INVALID":
        fails.append("(iv) measurement spread")
    # (v) the floor max(|t|, 1): t_end = 100 (5e-8 OK, 2e-7 INVALID); t_end = 0.01 (5e-10 OK)
    for T_, off, want in ((100.0, 5e-8, "OK"), (100.0, 2e-7, "INVALID"), (0.01, 5e-10, "OK")):
        g = [{"steps": 1, "dt": T_ + off, "t0": 0.0}, {"steps": 2, "dt": (T_ + off) / 2, "t0": 0.0}]
        if check(g, {"t_end": T_})["status"] != want:
            fails.append("(v) %g %g" % (T_, off))
    # (vi) non-integer steps -> 確かめられない
    if check([{"steps": 2.5, "dt": 0.4, "t0": 0.0}], {"t_end": 1.0})["status"] != "確かめられない":
        fails.append("(vi) non-integer steps")
    return fails


def test_check_battery2():
    assert battery2(TA.check_time_alignment) == []


def _strip_measure(g, t):
    return [dict(r, measure_steps=[]) for r in g], dict(t, t_measure=[])


@pytest.mark.parametrize("mutant", ["ignore_t0", "ignore_measure_target", "ignore_measure_count", "spread_end_only",
                                    "no_floor", "allow_nonint_steps"])
def test_mutants2_fail(mutant):
    real = TA.check_time_alignment
    if mutant == "ignore_t0":
        def m(g, t, rtol=TA.RTOL):
            return real([dict(r, t0=0.0) for r in g], t, rtol)
    elif mutant == "ignore_measure_target":
        def m(g, t, rtol=TA.RTOL):
            r = real(g, t, rtol)
            if r["status"] == "INVALID" and all("途中の測定" in x for x in r["reasons"]):
                return dict(r, status="OK", valid=True, reasons=[])
            return r
    elif mutant == "ignore_measure_count":
        def m(g, t, rtol=TA.RTOL):
            n = len(t.get("t_measure") or [])
            return real([dict(r, measure_steps=(r.get("measure_steps") or [])[:n]) for r in g], t, rtol)
    elif mutant == "spread_end_only":
        def m(g, t, rtol=TA.RTOL):
            r = real(g, t, rtol)
            if r["status"] == "INVALID" and all(x.startswith("時刻") and not x.startswith("時刻 0") for x in r["reasons"]):
                return dict(r, status="OK", valid=True, reasons=[])
            return r
    elif mutant == "no_floor":
        def m(g, t, rtol=TA.RTOL):
            te = abs(float(t["t_end"]))
            return real(g, t, rtol * te if te < 1.0 else rtol)
    else:
        def m(g, t, rtol=TA.RTOL):
            return real([dict(r, steps=int(r["steps"]) if isinstance(r.get("steps"), float) else r.get("steps")) for r in g],
                        t, rtol)
    assert battery(m) + battery2(m) != []


def test_correspondence():
    q = [np.full(4, 1.0 + 0.01 * 2.0 ** -k) for k in range(4)]
    good = [{"steps": 148 * 2 ** k, "dt": T2 / (148 * 2 ** k), "t0": 0.0} for k in range(4)]
    tg = {"t_end": T2}
    assert TA.classify_checked(q, q, T2 / 148, good, good, tg)["time_check"]["status"] == "OK"
    assert TA.classify_checked(q, q, 0.125 / 32, good, good, tg)["word"].startswith("確かめられない")   # dt0 differs
    assert TA.classify_checked(q, q, T2 / 148, good[:3], good, tg)["word"].startswith("確かめられない")  # 3 runs, 4 fields
    assert TA.grid_word_checked(q, 0.125 / 32, 0.0, good, tg)[0].startswith("確かめられない")


def test_group_from_records_uses_the_actual_record():
    recs = [{"time_record": {"steps": 148, "dt": 0.125 / 32, "t0": 0.0}}]      # an old ceil-like record: dt not T/148
    g = TA.group_from_records(recs)
    assert TA.check_time_alignment(g, {"t_end": T2})["status"] == "INVALID"
    assert TA.check_time_alignment(TA.group_from_records([{}]), {"t_end": T2})["status"] == "確かめられない"


# The roster (C's important 2, E's minor on #496): the files that call D's dt_coefficient classify / grid_word DIRECTLY,
# i.e. without prototypes.time_alignment. Only the fixed PAST scripts below are allowed (their results are listed in
# docs/notes/166 / docs/figures/t_end_survey.json); a NEW direct call anywhere fails this test -- new readings go
# through grid_word_checked / classify_checked.
ROSTER = {
    "prototypes/mac_v3/dt19.py": "固定済みの過去の台本（#420）。新しい読みは通す",
    "prototypes/mac_v3/v5b_run.py": "固定済み（V-5b #472）",
    "prototypes/mac_v3/v5b_t3.py": "固定済み（V-5b T3）",
    "prototypes/mac_v3/v5b_t3b.py": "固定済み（T3 の直し）",
    "prototypes/mac_v3/v5c_run_b.py": "固定済み（P1c #495）",
    "prototypes/v5b/exact_swap.py": "固定済みの診断（#180、結果なし）",
    "prototypes/v5b/sweep_order.py": "固定済みの診断（#488）",
    "design/checks/180_p1c_base.py": "D の模型（固定済み）",
    "design/checks/180_v5b_corrector_form.py": "D の模型",
    "design/checks/180_v5b_light_phase.py": "D の模型",
    "design/checks/180_v5b_lte_attribution.py": "D の模型",
    "design/checks/180_v5b_position_sampling.py": "D の模型",
    "design/checks/180_v5b_stage_mass.py": "D の模型",
    "design/checks/180_v5b_stage_time.py": "D の模型",
    "design/checks/180_v5b_time_form.py": "D の模型",
    "design/checks/180_v5b_viscosity_jump.py": "D の模型",
    "design/checks/180_v5b_viscous_resistance.py": "D の模型",
}


# Not D's time-order reading (C's minor 1 on #498): their own different functions of the same name, or the definition.
NOT_D_READING = {
    "design/checks/319_dt_coefficient.py": "classify・grid_word の定義そのものと、その自己試験（合成の場）",
    "prototypes/mac_v2/sigma.py": "自前の classify（V-2 の列の型の分け方）：D の時間の型の読みではない",
    "cases/r0t_v1_b_read.py": "自前の classify（R0-T の q・r の分け方）：D の時間の型の読みではない",
}


def test_no_new_direct_calls():
    """Any call of classify( / grid_word( (any prefix or none) or an import of them, outside time_alignment.py, must be in
    ROSTER (the fixed past scripts) or NOT_D_READING (other functions of the same name); otherwise it fails."""
    import os
    import re
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    pat = re.compile(r"(?<![A-Za-z0-9_])(?:[A-Za-z_][A-Za-z0-9_.]*\.)?(?:classify|grid_word)\s*\(|"
                     r"import[^\n]*\b(?:classify|grid_word)\b")
    defn = re.compile(r"def\s+(?:classify|grid_word)\s*\(")
    found = set()
    for top in ("prototypes", "design/checks", "cases"):
        for dp, _, fs in os.walk(os.path.join(root, top)):
            for fn in fs:
                if not fn.endswith(".py"):
                    continue
                path = os.path.relpath(os.path.join(dp, fn), root).replace(os.sep, "/")
                if path == "prototypes/time_alignment.py":
                    continue
                for line in open(os.path.join(dp, fn), encoding="utf-8"):
                    if pat.search(line) and not defn.search(line):
                        found.add(path)
                        break
    new = sorted(found - set(ROSTER) - set(NOT_D_READING))
    assert not new, "calls of classify / grid_word outside the roster (use prototypes.time_alignment): %s" % new


# Stage 2 (E's dossier method 3): a reading through the TIME gate only (classify_checked / grid_word_checked) bypasses the
# dossier; only the fixed stage-1 scripts and the dossier module may call them directly.
STAGE1_ROSTER = {
    "prototypes/dossier.py": "the dossier gate calls the time-gated readings after check_dossier",
    "prototypes/mac_v3/v5c_t23_aligned.py": "the stage-1 rerun script (#499; fixed before stage 2)",
    "prototypes/mac_v3/v5c_t2_rerun.py": "the stage-1 rerun with controls (#499; fixed before stage 2)",
}


GATE_ONLY_PAT = r"\b(?:classify_checked|grid_word_checked)\b"     # any mention: a call, an import, an alias


def _time_only_callers(texts, pat=GATE_ONLY_PAT):
    import re
    rx = re.compile(pat)
    return {p for p, txt in texts.items() if p != "prototypes/time_alignment.py" and rx.search(txt)}


def _repo_texts():
    import os
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    out = {}
    for top in ("prototypes", "design/checks", "cases"):
        for dp, _, fs in os.walk(os.path.join(root, top)):
            for fn in fs:
                if fn.endswith(".py"):
                    path = os.path.relpath(os.path.join(dp, fn), root).replace(os.sep, "/")
                    out[path] = open(os.path.join(dp, fn), encoding="utf-8").read()
    return out


SYN = {"prototypes/x_call.py": "w = TA.classify_checked(a, b, dt0, g1, g2, tg)",
       "prototypes/x_alias.py": "from prototypes.time_alignment import grid_word_checked as gw\nw = gw(f, dt0, 0, g, tg)",
       "prototypes/x_gated.py": "from prototypes.dossier import classify_gated\nw = classify_gated(a, b, dt0, d1, d2, tg, exp)",
       "prototypes/time_alignment.py": "def classify_checked(...): ..."}


def test_scanner_finds_calls_and_aliases():
    assert _time_only_callers(SYN) == {"prototypes/x_call.py", "prototypes/x_alias.py"}


def test_scanner_mutant_call_only_misses_the_alias():
    """Instruction 30-2: the earlier pattern (a call 'name(' only) misses an aliased import -- the mutant fails."""
    assert _time_only_callers(SYN, r"(?:classify_checked|grid_word_checked)\s*\(") != {"prototypes/x_call.py", "prototypes/x_alias.py"}


def test_no_new_time_only_readings():
    new = sorted(_time_only_callers(_repo_texts()) - set(STAGE1_ROSTER))
    assert not new, "readings through the time gate only (use prototypes.dossier.classify_gated): %s" % new


def test_group_from_records_keeps_dts_and_last_dt():
    """#422 F: group_from_records copies "dts" and "last_dt"; a run whose last step was shortened to land on T is
    OK through the gate, and the same record without them (the old copy) is judged by steps x dt (INVALID)."""
    from prototypes.time_alignment import check_time_alignment, group_from_records
    T, dt = 1.0, 0.3
    tr_last = {"steps": 4, "dt": dt, "last_dt": T - 3 * dt, "t0": 0.0, "measure_steps": []}
    tr_dts = {"steps": 4, "dts": [dt, dt, dt, T - 3 * dt], "dt": dt, "t0": 0.0, "measure_steps": []}
    g = group_from_records([{"time_record": tr_last}, {"time_record": tr_dts}])
    assert g[0]["last_dt"] == T - 3 * dt and g[1]["dts"][-1] == T - 3 * dt
    assert check_time_alignment(g, {"t_end": T, "t_measure": []})["status"] == "OK"
    old = [{k: v for k, v in e.items() if k not in ("dts", "last_dt")} for e in g]     # the copy before the fix
    assert check_time_alignment(old, {"t_end": T, "t_measure": []})["status"] == "INVALID"
    assert group_from_records([{"time_record": {"steps": 2, "dt": 0.5, "t0": 0.0}}])[0].keys() == {
        "steps", "dt", "t0", "measure_steps"}                                           # absent keys stay absent


T_FORMS = {   # E on #519: the five forms of a time entry (T = 1, the intermediate targets 1/4 and 1/2 where measured)
    "fixed dt": ({"steps": 8, "dt": 0.125, "t0": 0.0, "measure_steps": [2, 4]}, {"t_end": 1.0, "t_measure": [0.25, 0.5]}),
    "dts uniform": ({"steps": 4, "dts": [0.25] * 4, "dt": 0.25, "t0": 0.0, "measure_steps": [1, 2]},
                    {"t_end": 1.0, "t_measure": [0.25, 0.5]}),
    "dts non-uniform": ({"steps": 4, "dts": [0.25, 0.25, 0.3, 0.2], "dt": 0.25, "t0": 0.0, "measure_steps": [1, 2]},
                        {"t_end": 1.0, "t_measure": [0.25, 0.5]}),
    "last_dt": ({"steps": 4, "dt": 0.3, "last_dt": 0.1, "t0": 0.0, "measure_steps": []}, {"t_end": 1.0, "t_measure": []}),
    "t0 != 0": ({"steps": 8, "dt": 0.125, "t0": 0.5, "measure_steps": [2, 4]}, {"t_end": 1.5, "t_measure": [0.75, 1.0]}),
}


@pytest.mark.parametrize("form", sorted(T_FORMS))
def test_group_from_records_loses_nothing(form):
    """E on #519 (hole 1): every form goes through group_from_records unchanged -- the same entry and the same gate
    result as the direct path (OK); and moving the record's t0 or a measure step makes both paths INVALID."""
    from prototypes.time_alignment import check_time_alignment, group_from_records, time_dict
    tr, tg = T_FORMS[form]
    g = group_from_records([{"time_record": tr}, {"time_record": dict(tr)}])
    for e in g:
        assert all(e[k] == tr[k] for k in tr), (form, e)
    assert check_time_alignment([tr, tr], tg)["status"] == check_time_alignment(g, tg)["status"] == "OK"
    for bad in (dict(tr, t0=tr["t0"] + 0.01), dict(tr, measure_steps=[m + 1 for m in tr["measure_steps"]]) if tr[
            "measure_steps"] else None):
        if bad is None:
            continue
        gb = group_from_records([{"time_record": bad}, {"time_record": tr}])
        assert check_time_alignment([bad, tr], tg)["status"] == check_time_alignment(gb, tg)["status"] == "INVALID"
    rebuilt = time_dict(tr["steps"], tr["dt"], tr["t0"], tr["measure_steps"], tr.get("dts"), tr.get("last_dt"))
    assert {k: rebuilt[k] for k in tr} == tr


def test_drivers_make_both_time_entries_from_one_maker(monkeypatch):
    """E on #519 (hole 2): y0.y011_run and stage1.y5_run build the time_record and the dossier's time from
    time_alignment.time_dict -- a maker that adds last_dt reaches both."""
    import prototypes.time_alignment as TA
    from prototypes.mac_v3.y0 import y011_run
    real = TA.time_dict
    monkeypatch.setattr(TA, "time_dict", lambda *a, **k: dict(real(*a, **k), last_dt=0.123))
    _, _, tr = y011_run(0.25 / 4, n=8, T=0.25, time_record=True)
    assert tr["last_dt"] == 0.123 and tr["dossier"]["time"]["last_dt"] == 0.123
    from prototypes.mac_v3.ka import default_ka
    from prototypes.mac_v3.p1b import default_form
    from prototypes.mac_v3.stage1 import y5_run
    with default_ka(), default_form("P1c"):
        r = y5_run(n=8, translate=True, uniform_mu=True, n_steps=4, t_end_periods=4 / 148)
    assert r["time_record"]["last_dt"] == 0.123 and r["dossier"]["time"]["last_dt"] == 0.123
    monkeypatch.undo()
    _, _, tr = y011_run(0.25 / 4, n=8, T=0.25, time_record=True)
    assert "last_dt" not in tr and {k: tr[k] for k in ("steps", "dt", "t0", "measure_steps")} == tr["dossier"]["time"]
