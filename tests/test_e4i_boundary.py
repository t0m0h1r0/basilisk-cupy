"""#145 F 7363795510: the reading of prototypes/mac_v3/e4i_boundary.py on synthetic records (the gate, the fixed lines
of D's one-sided prediction, the row over both disturbances), with mutants of the lines."""

import json
import os

import pytest

from prototypes import dossier as DS
from prototypes.mac_v3 import e4i_boundary as B
from prototypes.time_alignment import time_dict

DT = 0.25 / 64


def rec(form, ratio, ic, status="DONE", step=None, carry="KA", steps_planned=1024):
    steps = 1024 if status == "DONE" else step
    sch = {"integrator": "S1Box", "form": "P1c" if form == "P1c" else "plain", "carry": carry, "code": "abc"}
    d = DS.make(time_dict(steps, DT, 0.0, []), {"case": "Y7", "N": 64, "ratio": ratio, "ic": ic}, sch,
                {"unconverged": 0, "status": status, "finite": status == "DONE", "warnings": 0})
    return {"status": status, "steps": steps, "steps_planned": steps_planned, "dt": DT, "dossier": d,
            "blew": None if status == "DONE" else "at step %d" % step, "r_max": 1.0, "t_r_max": 0.0, "P": [1.0] * 4,
            "inf_ratio_max": 1.0, "margin_min": 0.0, "W_min": 0.0, "unconverged": 0, "r_step1": 1.0,
            "unperturbed_dev_max": 0.0}


def big(r, rmax):
    return dict(r, r_max=rmax)


def write(d, over=None):
    os.makedirs(d, exist_ok=True)
    over = over or {}
    for form, ratio, ic in B.jobs():
        k = B.key(form, ratio, ic)
        r = over.get(k, rec(form, ratio, ic))
        if r is None:
            continue
        with open(os.path.join(d, k + ".json"), "w") as fh:
            json.dump(r, fh)
    return B.read(d)


def test_all_done_hits(tmp_path):
    res = write(str(tmp_path / "a"))
    assert res["rows"] == {"P1c_r10000": "当たり", "P1c_r100000": "当たり", "P1c_r10000_L_r_max": "外れ",
                           "P1c_r100000_L_r_max": "外れ"}
    assert res["runs"]["KA_r10000_L"]["hit"] is None and res["runs"]["KA_r10000_L"]["gate"] == "OK"


def test_1e4_stop_is_a_miss(tmp_path):
    res = write(str(tmp_path / "b"), {"P1c_r10000_S": rec("P1c", 1e4, "S", "STOPPED", 1020)})
    assert res["rows"]["P1c_r10000"] == "外れ" and res["runs"]["P1c_r10000_S"]["stop_step"] == 1020
    assert abs(res["runs"]["P1c_r10000_S"]["t_stop"] - 1020 * DT) < 1e-12


def test_1e5_line_at_900(tmp_path):
    for step, want in ((899, "外れ"), (900, "当たり"), (1000, "当たり")):
        res = write(str(tmp_path / ("c%d" % step)), {"P1c_r100000_L": rec("P1c", 1e5, "L", "STOPPED", step)})
        assert res["rows"]["P1c_r100000"] == want, step


def test_r_max_lines(tmp_path):
    """The second prediction (D 7366592436): P1c, L: r_max >= 1.7 (1e4), >= 180 (1e5); S not read for it."""
    for (r4, r5), want in (((1.7, 180.0), ("当たり", "当たり")), ((1.69, 179.9), ("外れ", "外れ"))):
        res = write(str(tmp_path / ("x%g" % r4)), {"P1c_r10000_L": big(rec("P1c", 1e4, "L"), r4),
                                                  "P1c_r100000_L": big(rec("P1c", 1e5, "L", "STOPPED", 950), r5),
                                                  "P1c_r10000_S": big(rec("P1c", 1e4, "S"), 1e9)})
        assert (res["rows"]["P1c_r10000_L_r_max"], res["rows"]["P1c_r100000_L_r_max"]) == want
    res = write(str(tmp_path / "y"), {"P1c_r10000_L": dict(big(rec("P1c", 1e4, "L"), 1e3), status="UNCONVERGED")})
    assert res["rows"]["P1c_r10000_L_r_max"] == "確かめられない"
    assert res["runs"]["P1c_r100000_S"].get("r_step1") == 1.0 and "unperturbed_dev_max" in res["runs"]["P1c_r100000_S"]


def test_gate(tmp_path):
    cases = {
        "missing": None,
        "unconverged": dict(rec("P1c", 1e4, "L"), status="UNCONVERGED"),
        "short": rec("P1c", 1e4, "L", steps_planned=2048),
        "carry": rec("P1c", 1e4, "L", carry="donor"),
        "form": rec("KA", 1e4, "L"),
        "stepmismatch": dict(rec("P1c", 1e4, "L", "STOPPED", 500), blew="at step 501"),
    }
    for name, r in cases.items():
        res = write(str(tmp_path / name), {"P1c_r10000_L": r})
        assert res["runs"]["P1c_r10000_L"]["gate"] != "OK", name
        assert res["runs"]["P1c_r10000_L"]["hit"] is None, name
        assert res["rows"]["P1c_r10000"] == "確かめられない", name
    res = write(str(tmp_path / "kaform"), {"KA_r10000_L": rec("P1c", 1e4, "L")})
    assert res["runs"]["KA_r10000_L"]["gate"] != "OK"


def test_miss_wins_over_unreadable(tmp_path):
    res = write(str(tmp_path / "m"), {"P1c_r10000_L": rec("P1c", 1e4, "L", "STOPPED", 300),
                                      "P1c_r10000_S": None})
    assert res["rows"]["P1c_r10000"] == "外れ"


MUTANTS = [
    ("1e5 line", "LINE_1E5 = 900", "LINE_1E5 = 899"),
    ("1e5 ge", "s >= LINE_1E5", "s > LINE_1E5"),
    ("1e4 stop", "return \"当たり\" if r[\"status\"] == \"DONE\" else \"外れ\"", "return \"当たり\""),
    ("status gate", "if r.get(\"status\") not in (\"DONE\", \"STOPPED\"):", "if False:"),
    ("steps gate", "if r[\"status\"] == \"DONE\" and r.get(\"steps\") != r.get(\"steps_planned\"):", "if False:"),
    ("stop step gate", "if r[\"status\"] == \"STOPPED\" and stop_step(r) != r.get(\"steps\"):", "if False:"),
    ("carry", "{\"scheme.carry\": \"KA\"}", "{}"),
    ("form", "if (d.get(\"scheme\", {}).get(\"form\") == \"P1c\") != (form == \"P1c\"):", "if False:"),
    ("miss first", "        if \"外れ\" in hs:\n            w = \"外れ\"\n        elif", "        if False:\n            w = \"外れ\"\n        elif"),
    ("all hit", "elif all(h == \"当たり\" for h in hs):", "elif any(h == \"当たり\" for h in hs):"),
    ("r_max 1e4", "R_LINE = {1e4: 1.7, 1e5: 180.0}", "R_LINE = {1e4: 1.69, 1e5: 180.0}"),
    ("r_max 1e5", "R_LINE = {1e4: 1.7, 1e5: 180.0}", "R_LINE = {1e4: 1.7, 1e5: 179.0}"),
    ("r_max ge", "r[\"r_max\"] >= R_LINE[ratio]", "r[\"r_max\"] > R_LINE[ratio]"),
    ("r_max gate", "rec[\"hit_r_max\"] = None if g != \"OK\" else", "rec[\"hit_r_max\"] = None if r is None else"),
    ("hit only after gate", "rec[\"hit\"] = hit(form, ratio, r) if g == \"OK\" else None", "rec[\"hit\"] = hit(form, ratio, r) if r else None"),
]


@pytest.mark.parametrize("name,old,new", MUTANTS)
def test_mutants_fail(name, old, new, tmp_path, monkeypatch):
    src = open(B.__file__, encoding="utf-8").read()
    assert src.count(old) == 1, name
    mod = type(B)("e4b_mut")
    mod.__dict__["__file__"] = B.__file__
    exec(compile(src.replace(old, new), "e4b_mut", "exec"), mod.__dict__)
    monkeypatch.setattr(B, "read", mod.read)
    failed = False
    for fn in (test_all_done_hits, test_1e4_stop_is_a_miss, test_1e5_line_at_900, test_gate, test_miss_wins_over_unreadable,
               test_r_max_lines):
        try:
            fn(tmp_path / fn.__name__)
        except (AssertionError, KeyError, TypeError):
            failed = True
    assert failed, name


# ---- the margin set (#145 F 7366996949; D's prediction 7367123725) -------------------------------------------------
def mrec(form, ratio, ic, dt_h, status="DONE", step=None, r1=None, rmax=None, rend=0.5, **over):
    pr = B.PRED_MARGIN.get(B.key(form, ratio, ic, dt_h))
    r = rec(form, ratio, ic, status, step)
    dt = dt_h / 64
    steps = r["steps"]
    sch = {"integrator": "S1Box", "form": "P1c" if form == "P1c" else "plain", "carry": "KA", "code": "abc"}
    settings = {"case": "Y7", "N": 64, "ratio": ratio, "ic": ic, "dt_h": dt_h}
    settings.update(over.pop("settings", {}))
    r["dossier"] = DS.make(time_dict(steps, dt, 0.0, []), settings, sch,
                           {"unconverged": 0, "status": status, "finite": status == "DONE", "warnings": 0})
    r["dt"] = dt
    r["r_step1"] = r1 if r1 is not None else (sum(pr["r1"]) / 2 if pr else 1.0)
    r["r_max"] = rmax if rmax is not None else (pr["rmax"][1] if pr else 1.0)
    r["r"] = [1.0, r["r_step1"], rend]
    r.update(over)
    return r


def mwrite(d, over=None):
    os.makedirs(d, exist_ok=True)
    over = over or {}
    for form, ratio, ic, dt_h in B.MARGIN:
        k = B.key(form, ratio, ic, dt_h)
        r = over.get(k, mrec(form, ratio, ic, dt_h))
        if r is None:
            continue
        with open(os.path.join(d, k + ".json"), "w") as fh:
            json.dump(r, fh)
    return B.read_margin(d)["runs"]


def test_margin_set_and_table():
    """The 10 runs of F 7366996949 and D's table copied (8 P1c rows; K-A's 2 without a prediction)."""
    keys = [B.key(*j) for j in B.MARGIN]
    assert keys == ["P1c_r2000_L", "P1c_r2000_S", "P1c_r3000_L", "P1c_r3000_S", "P1c_r5000_L", "P1c_r5000_S",
                    "P1c_r1000_L_dt0.5", "P1c_r1000_S_dt0.5", "KA_r5000_L", "KA_r1000_L_dt0.5"]
    assert sorted(B.PRED_MARGIN) == sorted(keys[:8])
    assert B.PRED_MARGIN["P1c_r3000_L"]["r1"] == (1.37, 1.52) and B.PRED_MARGIN["P1c_r2000_L"]["rmax"] == ("<=", 4.0)
    assert B.PRED_MARGIN["P1c_r1000_L_dt0.5"]["rmax"] == (">=", 10.0)


def mtest_all_hit(tmp):
    runs = mwrite(str(tmp / "h"))
    for k in B.PRED_MARGIN:
        assert (runs[k]["hit_r_step1"], runs[k]["hit_r_max"], runs[k]["hit_stop"]) == ("当たり",) * 3, k
    assert runs["KA_r5000_L"]["hit_r_max"] is None and runs["KA_r5000_L"]["gate"] == "OK"
    assert runs["P1c_r2000_L"]["r_end"] == 0.5


def mtest_columns_apart(tmp):
    """r_step1 just outside both sides; r_max on the wrong side (upper bound for 2e3, lower for 3e3); a stop: each
    column alone."""
    o = {"P1c_r3000_L": mrec("P1c", 3e3, "L", 0.25, r1=1.369),
         "P1c_r3000_S": mrec("P1c", 3e3, "S", 0.25, r1=1.044),
         "P1c_r2000_L": mrec("P1c", 2e3, "L", 0.25, rmax=4.01),
         "P1c_r5000_L": mrec("P1c", 5e3, "L", 0.25, rmax=39.9),
         "P1c_r5000_S": mrec("P1c", 5e3, "S", 0.25, "STOPPED", 700, rmax=1e9)}
    runs = mwrite(str(tmp / "c"), o)
    assert (runs["P1c_r3000_L"]["hit_r_step1"], runs["P1c_r3000_L"]["hit_r_max"]) == ("外れ", "当たり")
    assert runs["P1c_r3000_S"]["hit_r_step1"] == "外れ"
    assert (runs["P1c_r2000_L"]["hit_r_max"], runs["P1c_r2000_L"]["hit_r_step1"]) == ("外れ", "当たり")
    assert runs["P1c_r5000_L"]["hit_r_max"] == "外れ"
    s = runs["P1c_r5000_S"]
    assert (s["hit_stop"], s["hit_r_max"], s["stop_step"]) == ("外れ", "当たり", 700)
    o = {"P1c_r2000_L": mrec("P1c", 2e3, "L", 0.25, rmax=4.0), "P1c_r3000_L": mrec("P1c", 3e3, "L", 0.25, rmax=40.0),
         "P1c_r3000_S": mrec("P1c", 3e3, "S", 0.25, r1=1.043), "P1c_r5000_L": mrec("P1c", 5e3, "L", 0.25, r1=3.94)}
    runs = mwrite(str(tmp / "e"), o)                                  # the lines themselves are hits
    assert runs["P1c_r2000_L"]["hit_r_max"] == runs["P1c_r3000_L"]["hit_r_max"] == "当たり"
    assert runs["P1c_r3000_S"]["hit_r_step1"] == runs["P1c_r5000_L"]["hit_r_step1"] == "当たり"


def _done_short(r, steps=1000):
    """E's minor 2 on #538: a DONE run of 1000 steps (its record self-consistent) with the plan's 1024."""
    r["steps"] = steps
    r["dossier"]["time"] = time_dict(steps, r["dt"], 0.0, [])
    return r


def _other_dt(r):
    """A self-consistent record (time and dt) of dt = 0.25 h under the settings of dt_h = 0.5: only expect's dt sees it."""
    r["dt"] = 0.25 / 64
    r["dossier"]["time"] = time_dict(1024, r["dt"], 0.0, [])
    return r


def mtest_expect_gate(tmp):
    """E's minor 1 on #536: a run of another ratio / disturbance / dt / form / planned steps does not pass."""
    k = "P1c_r1000_L_dt0.5"
    bad = {"ratio": mrec("P1c", 1e3, "L", 0.5, settings={"ratio": 2000.0}),
           "ic": mrec("P1c", 1e3, "L", 0.5, settings={"ic": "S"}),
           "dt_h": mrec("P1c", 1e3, "L", 0.5, settings={"dt_h": 0.25}),
           "dt": _other_dt(mrec("P1c", 1e3, "L", 0.5)),
           "planned": mrec("P1c", 1e3, "L", 0.5, steps_planned=2048),
           "form": mrec("KA", 1e3, "L", 0.5),
           "status": mrec("P1c", 1e3, "L", 0.5, "UNCONVERGED", 1024),
           "stopstep": mrec("P1c", 1e3, "L", 0.5, "STOPPED", 500, blew="at step 501"),
           "N": mrec("P1c", 1e3, "L", 0.5, settings={"N": 32}),
           "done_steps": _done_short(mrec("P1c", 1e3, "L", 0.5)),
           "missing": None}
    for name, r in bad.items():
        runs = mwrite(str(tmp / name), {k: r})
        assert runs[k]["gate"] != "OK" and runs[k]["hit_r_max"] == "確かめられない", name
    runs = mwrite(str(tmp / "kaform"), {"KA_r5000_L": mrec("P1c", 5e3, "L", 0.25)})
    assert runs["KA_r5000_L"]["gate"] != "OK"


def test_margin_all_hit(tmp_path):
    mtest_all_hit(tmp_path)


def test_margin_columns_apart(tmp_path):
    mtest_columns_apart(tmp_path)


def test_margin_expect_gate(tmp_path):
    mtest_expect_gate(tmp_path)


MMUTANTS = [
    ("r1 low", "lo <= r[\"r_step1\"] <= hi", "lo < r[\"r_step1\"] <= hi"),
    ("r1 high", "lo <= r[\"r_step1\"] <= hi", "lo <= r[\"r_step1\"]"),
    ("side le", "x <= v if op == \"<=\"", "x < v if op == \"<=\""),
    ("side ge", "else x >= v)", "else x > v)"),
    ("side swapped", "x <= v if op == \"<=\" else x >= v", "x >= v if op == \"<=\" else x <= v"),
    ("stop", "(r[\"status\"] == \"DONE\") == (pr[\"stop\"] == \"止まらない\")", "True"),
    ("expect ratio", "\"ratio\": ratio, \"ic\": ic, \"dt_h\": dt_h,", "\"ic\": ic, \"dt_h\": dt_h,"),
    ("expect ic", "\"ratio\": ratio, \"ic\": ic, \"dt_h\": dt_h,", "\"ratio\": ratio, \"dt_h\": dt_h,"),
    ("expect dt_h", "\"ratio\": ratio, \"ic\": ic, \"dt_h\": dt_h,", "\"ratio\": ratio, \"ic\": ic,"),
    ("expect dt", "\"dt\": [dt_h / 64, 1e-12],", ""),
    ("expect form", "\"scheme.form\": \"P1c\" if form == \"P1c\" else \"plain\", ", ""),
    ("planned", "if r.get(\"steps_planned\") != 1024:", "if False:"),
    ("m status", "if r.get(\"status\") not in {\"DONE\", \"STOPPED\"}:", "if False:"),
    ("m stop step", "if r[\"status\"] == \"STOPPED\" and r.get(\"steps\") != stop_step(r):", "if False:"),
    ("hit after gate", "if g == \"OK\" and pr is not None:", "if r is not None and pr is not None:"),
    ("N (E 1)", "ex = {\"case\": \"Y7\", \"N\": 64, \"ratio\": ratio, \"ic\": ic, \"dt_h\": dt_h,",
     "ex = {\"case\": \"Y7\", \"ratio\": ratio, \"ic\": ic, \"dt_h\": dt_h,"),
    ("DONE steps (E 2)", "if r[\"status\"] == \"DONE\" and r.get(\"steps\") != 1024:", "if False:"),
    ("copy 3e3 L r_max (E 3)", "\"rmax\": (\">=\", 40.0), \"stop\": \"止まらない\"},\n    \"P1c_r3000_S\"",
     "\"rmax\": (\">=\", 4.0), \"stop\": \"止まらない\"},\n    \"P1c_r3000_S\""),
    ("table 3e3 L r1", "\"P1c_r3000_L\": {\"lin_r1\": 1.444, \"r1\": (1.37, 1.52)",
     "\"P1c_r3000_L\": {\"lin_r1\": 1.444, \"r1\": (1.36, 1.52)"),
]


@pytest.mark.parametrize("name,old,new", MMUTANTS)
def test_margin_mutants_fail(name, old, new, tmp_path, monkeypatch):
    src = open(B.__file__, encoding="utf-8").read()
    assert src.count(old) == 1, name
    mod = type(B)("e4m_mut")
    mod.__dict__["__file__"] = B.__file__
    exec(compile(src.replace(old, new), "e4m_mut", "exec"), mod.__dict__)
    monkeypatch.setattr(B, "read_margin", mod.read_margin)
    monkeypatch.setattr(B, "PRED_MARGIN", mod.PRED_MARGIN)
    failed = False
    for fn in (mtest_all_hit, mtest_columns_apart, mtest_expect_gate, lambda t: test_margin_set_and_table(),
               lambda t: test_copies_fixed_to_ds_comments()):
        try:
            fn(tmp_path / getattr(fn, "__name__", "t"))
        except (AssertionError, KeyError, TypeError):
            failed = True
    assert failed, name


# ---- the MA set on path (i) (#145 F 7367523959; D's prediction 7367691323) ----------------------------------------
def prec(form, ratio, ic, status="DONE", step=None, r1=None, rmax=None, settings=None, scheme=None, **over):
    pr = B.PRED_PATH1[B.key(form, ratio, ic)]
    r = rec("P1c", ratio, ic, status, step)
    sch = {"integrator": "S1V3", "form": "plain" if form == "iKA" else "P1c", "carry": "KA",
           "transport": "TransportMA" if form == "iMA" else "Transport3", "code": "abc"}
    sch.update(scheme or {})
    st = {"case": "Y7", "N": 64, "ratio": ratio, "ic": ic, "dt_h": 0.25, "path": "i",
          "m_w": B.M_W if form == "iMA" else None}
    st.update(settings or {})
    r["dossier"] = DS.make(time_dict(r["steps"], DT, 0.0, []), st, sch,
                           {"unconverged": 0, "status": status, "finite": status == "DONE", "warnings": 0})
    r["r_step1"] = r1 if r1 is not None else sum(pr["r1"]) / 2
    if rmax is None:
        rmax = 1.0 if pr["rmax"] is not None and pr["rmax"][0] == "<=" else max(1.0, r["r_step1"])
    r["r_max"] = rmax
    r["r_end"] = 0.1
    r.update(over)
    return r


def pwrite(d, over=None):
    os.makedirs(d, exist_ok=True)
    over = over or {}
    for form, ratio, ic, dt_h in B.PATH1:
        k = B.key(form, ratio, ic)
        r = over.get(k, prec(form, ratio, ic))
        if r is None:
            continue
        with open(os.path.join(d, k + ".json"), "w") as fh:
            json.dump(r, fh)
    return B.read_path1(d)


def test_path1_set_and_table():
    keys = [B.key(*j[:3]) for j in B.PATH1]
    assert keys == ["iMA_r1000_L", "iMA_r1000_S", "iMA_r3000_L", "iMA_r3000_S", "iMA_r10000_L", "iMA_r10000_S",
                    "iKA1_r1000_L", "iKA1_r3000_L", "iKA1_r10000_L", "iKA_r1000_L"]
    assert sorted(B.PRED_PATH1) == sorted(keys) and B.M_W == 16
    assert B.PRED_PATH1["iMA_r1000_L"]["r1"] == (21.0, 23.2) and B.PRED_PATH1["iMA_r1000_S"]["rmax"] is None
    assert B.PRED_PATH1["iKA_r1000_L"]["rmax"] == ("<=", 1.0 + 1e-6)


def ptest_all_hit_and_e4i(tmp):
    res = pwrite(str(tmp / "a"))
    assert res["tool_row"]["ok"] is True
    for k, v in res["runs"].items():
        assert v["hit_r_step1"] == "当たり" and v["hit_stop"] == "当たり", k
        assert v["hit_r_max"] == (None if B.PRED_PATH1[k]["rmax"] is None else "当たり"), k
    assert res["runs"]["iMA_r1000_L"]["e4i"] == "増幅がある"
    assert res["runs"]["iKA1_r1000_L"]["e4i"] == res["runs"]["iKA_r1000_L"]["e4i"] == "過渡の増幅は無い"
    o = {"iKA_r1000_L": prec("iKA", 1e3, "L", rmax=1.0 + 2e-6), "iKA1_r1000_L": prec("iKA1", 1e3, "L", margin_min=-1e-3)}
    res = pwrite(str(tmp / "b"), o)
    assert res["runs"]["iKA_r1000_L"]["e4i"] == "増幅がある" and res["runs"]["iKA_r1000_L"]["hit_r_max"] == "外れ"
    assert res["runs"]["iKA1_r1000_L"]["e4i"] == "確かめられない（前提）"
    o = {"iMA_r10000_L": prec("iMA", 1e4, "L", "STOPPED", 600, rmax=1e7)}
    res = pwrite(str(tmp / "c"), o)
    v = res["runs"]["iMA_r10000_L"]
    assert (v["hit_stop"], v["hit_r_max"], v["e4i"][:7]) == ("外れ", "当たり", "確かめられない"[:7])


def ptest_tool_row_stops_reading(tmp):
    for k in B.TOOL_ROW:
        lo, hi = B.PRED_PATH1[k]["r1"]
        form, ratio = k.split("_")[0], float(k.split("_")[1][1:])
        for bad in (lo * 0.999, hi * 1.001):
            res = pwrite(str(tmp / ("%s%g" % (k, bad))), {k: prec(form, ratio, "L", r1=bad)})
            assert res["tool_row"]["ok"] is False, (k, bad)
            assert res["runs"]["iMA_r1000_L"]["hit_r_step1"] == "読まない（道具の行が外れ）", k
    res = pwrite(str(tmp / "edge"), {"iKA_r1000_L": prec("iKA", 1e3, "L", r1=0.0725)})
    assert res["tool_row"]["ok"] is True                                # the edge is inside


def ptest_columns_apart(tmp):
    o = {"iMA_r1000_L": prec("iMA", 1e3, "L", r1=20.9, rmax=20.95),
         "iMA_r3000_L": prec("iMA", 3e3, "L", r1=176.0, rmax=167.9),
         "iMA_r1000_S": prec("iMA", 1e3, "S", r1=1.0391, rmax=1e3)}
    res = pwrite(str(tmp / "c"), o)["runs"]
    assert (res["iMA_r1000_L"]["hit_r_step1"], res["iMA_r1000_L"]["hit_r_max"]) == ("外れ", "外れ")
    assert (res["iMA_r3000_L"]["hit_r_step1"], res["iMA_r3000_L"]["hit_r_max"]) == ("当たり", "外れ")
    assert (res["iMA_r1000_S"]["hit_r_step1"], res["iMA_r1000_S"]["hit_r_max"]) == ("外れ", None)
    assert res["iMA_r1000_S"]["e4i"] == "増幅がある"


def ptest_gate(tmp):
    k = "iMA_r1000_L"
    bad = {"transport": prec("iMA", 1e3, "L", scheme={"transport": "Transport3"}),
           "m_w": prec("iMA", 1e3, "L", settings={"m_w": 8}),
           "path": prec("iMA", 1e3, "L", settings={"path": "ii"}),
           "integrator": prec("iMA", 1e3, "L", scheme={"integrator": "S1Box"}),
           "ratio": prec("iMA", 1e3, "L", settings={"ratio": 3000.0}),
           "ic": prec("iMA", 1e3, "L", settings={"ic": "S"}),
           "form": prec("iMA", 1e3, "L", scheme={"form": "plain"}),
           "status": prec("iMA", 1e3, "L", "UNCONVERGED", 1024),
           "N": prec("iMA", 1e3, "L", settings={"N": 32}),
           "done_steps": _done_short(prec("iMA", 1e3, "L")),
           "missing": None}
    for name, r in bad.items():
        res = pwrite(str(tmp / name), {k: r})
        assert res["runs"][k]["gate"] != "OK" and res["runs"][k]["hit_r_step1"] == "確かめられない", name
    res = pwrite(str(tmp / "kaform"), {"iKA_r1000_L": prec("iKA", 1e3, "L", scheme={"form": "P1c"})})
    assert res["runs"]["iKA_r1000_L"]["gate"] != "OK" and res["tool_row"]["ok"] is False
    res = pwrite(str(tmp / "ka1tr"), {"iKA1_r3000_L": prec("iKA1", 3e3, "L", scheme={"transport": "TransportMA"})})
    assert res["runs"]["iKA1_r3000_L"]["gate"] != "OK" and res["tool_row"]["ok"] is False


def test_path1_all_hit_and_e4i(tmp_path):
    ptest_all_hit_and_e4i(tmp_path)


def test_path1_tool_row(tmp_path):
    ptest_tool_row_stops_reading(tmp_path)


def test_path1_columns(tmp_path):
    ptest_columns_apart(tmp_path)


def test_path1_gate(tmp_path):
    ptest_gate(tmp_path)


PMUTANTS = [
    ("tool row ignored", "if rec[\"gate\"] == \"OK\" and out[\"tool_row\"][\"ok\"]:", "if rec[\"gate\"] == \"OK\":"),
    ("tool row any", "out[\"tool_row\"] = {\"ok\": all(tool.values())", "out[\"tool_row\"] = {\"ok\": any(tool.values())"),
    ("tool row low", "PRED_PATH1[k][\"r1\"][0] <= r[\"r_step1\"] <= PRED_PATH1[k][\"r1\"][1]", "r[\"r_step1\"] <= PRED_PATH1[k][\"r1\"][1]"),
    ("tool row high", "PRED_PATH1[k][\"r1\"][0] <= r[\"r_step1\"] <= PRED_PATH1[k][\"r1\"][1]", "PRED_PATH1[k][\"r1\"][0] <= r[\"r_step1\"]"),
    ("tool row gate", "tool[k] = out[\"runs\"][k][\"gate\"] == \"OK\" and ", "tool[k] = "),
    ("p r1", "\"当たり\" if pr[\"r1\"][0] <= r[\"r_step1\"] <= pr[\"r1\"][1] else", "\"当たり\" if pr[\"r1\"][0] <= r[\"r_step1\"] else"),
    ("p stop", "(pr[\"stop\"] == \"止まらない\") == (r[\"status\"] == \"DONE\")", "True"),
    ("e4i line", "elif r[\"r_max\"] > E4I_LINE:", "elif r[\"r_max\"] > 1.01:"),
    ("e4i pre", "            elif not pre:\n", "            elif False:\n"),
    ("e4i done", "            if r[\"status\"] != \"DONE\":\n                rec[\"e4i\"]", "            if False:\n                rec[\"e4i\"]"),
    ("ex transport", "\"scheme.transport\": \"TransportMA\" if form == \"iMA\" else \"Transport3\"}", "}"),
    ("ex m_w", "        ex[\"m_w\"] = M_W\n", "        pass\n"),
    ("ex path", "\"dt\": [0.25 / 64, 1e-12], \"path\": \"i\",", "\"dt\": [0.25 / 64, 1e-12],"),
    ("ex N", "ex = {\"case\": \"Y7\", \"N\": 64, \"ratio\": ratio, \"ic\": ic, \"dt_h\": 0.25,",
     "ex = {\"case\": \"Y7\", \"ratio\": ratio, \"ic\": ic, \"dt_h\": 0.25,"),
    ("copy iMA 3e3 S", "\"iMA_r3000_S\": {\"lin_r1\": 0.9900, \"r1\": (0.940, 1.039)",
     "\"iMA_r3000_S\": {\"lin_r1\": 0.9900, \"r1\": (0.940, 1.049)"),
    ("ex integrator", "\"scheme.integrator\": \"S1V3\", ", ""),
    ("ex form", "\"scheme.form\": \"plain\" if form == \"iKA\" else \"P1c\",", "\"scheme.form\": \"plain\" if form == \"iKA\" else \"P1c\"} or {"),
    ("table MA 1e3 L", "\"iMA_r1000_L\": {\"lin_r1\": 22.14, \"r1\": (21.0, 23.2), \"rmax\": (\">=\", 21.0)",
     "\"iMA_r1000_L\": {\"lin_r1\": 22.14, \"r1\": (20.9, 23.2), \"rmax\": (\">=\", 20.9)"),
]


@pytest.mark.parametrize("name,old,new", PMUTANTS)
def test_path1_mutants_fail(name, old, new, tmp_path, monkeypatch):
    src = open(B.__file__, encoding="utf-8").read()
    assert src.count(old) == 1, name
    mod = type(B)("e4p_mut")
    mod.__dict__["__file__"] = B.__file__
    exec(compile(src.replace(old, new), "e4p_mut", "exec"), mod.__dict__)
    monkeypatch.setattr(B, "read_path1", mod.read_path1)
    monkeypatch.setattr(B, "PRED_PATH1", mod.PRED_PATH1)
    failed = False
    for fn in (ptest_all_hit_and_e4i, ptest_tool_row_stops_reading, ptest_columns_apart, ptest_gate,
               lambda t: test_path1_set_and_table(), lambda t: test_copies_fixed_to_ds_comments()):
        try:
            fn(tmp_path / getattr(fn, "__name__", "t"))
        except (AssertionError, KeyError, TypeError):
            failed = True
    assert failed, name


def test_copies_fixed_to_ds_comments():
    """E's minor 3 on #538: the copied prediction tables written here again from D's comments (#482 7367123725 and
    7367691323), so a changed value in the script fails."""
    m = {"P1c_r2000_L": (0.6286, (0.597, 0.660), 1.0, ("<=", 4.0)), "P1c_r2000_S": (0.9931, (0.943, 1.043), 1.0, ("<=", 4.0)),
         "P1c_r3000_L": (1.444, (1.37, 1.52), 3.99e3, (">=", 40.0)), "P1c_r3000_S": (0.9931, (0.943, 1.043), 18.8, (">=", 1.9)),
         "P1c_r5000_L": (4.151, (3.94, 4.36), 6.5e12, (">=", 40.0)), "P1c_r5000_S": (0.9931, (0.943, 1.043), 5.1e9, (">=", 2.0)),
         "P1c_r1000_L_dt0.5": (0.6621, (0.629, 0.695), 1.1e14, (">=", 10.0)),
         "P1c_r1000_S_dt0.5": (0.9908, (0.941, 1.040), 5.8e11, (">=", 2.0))}
    assert {k: (v["lin_r1"], v["r1"], v["lin_rmax"], v["rmax"]) for k, v in B.PRED_MARGIN.items()} == m
    assert all(v["stop"] == "止まらない" for v in B.PRED_MARGIN.values())
    p = {"iMA_r1000_L": (22.14, (21.0, 23.2), (">=", 21.0)), "iMA_r1000_S": (0.9892, (0.940, 1.039), None),
         "iMA_r3000_L": (176.6, (168.0, 185.0), (">=", 168.0)), "iMA_r3000_S": (0.9900, (0.940, 1.039), None),
         "iMA_r10000_L": (1878.0, (1785.0, 1972.0), (">=", 1785.0)), "iMA_r10000_S": (0.9925, (0.943, 1.042), None),
         "iKA1_r1000_L": (0.1732, (0.165, 0.182), ("<=", 1.0 + 1e-6)), "iKA1_r3000_L": (1.444, (1.37, 1.52), (">=", 1.37)),
         "iKA1_r10000_L": (17.20, (16.3, 18.1), (">=", 16.3)), "iKA_r1000_L": (0.0763, (0.0725, 0.0801), ("<=", 1.0 + 1e-6))}
    assert {k: (v["lin_r1"], v["r1"], v["rmax"]) for k, v in B.PRED_PATH1.items()} == p
    assert all(v["stop"] == "止まらない" for v in B.PRED_PATH1.values())
