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
