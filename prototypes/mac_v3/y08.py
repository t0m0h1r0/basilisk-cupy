"""#319 V-3 Y0-8 (design/319 17.6a (3)): the reading tool (reading3) on synthetic records, the 26 rows of the
table, each applied to every row it names once; the returned word must equal the table's."""

from __future__ import annotations

import copy

from prototypes.mac_v3 import reading3 as R3

_ST = {}


def seeded(scen_key, row="Y3"):
    """seeded_state of a synthetic record made by the entry's seeded_loop (prototypes.mac_v3.y05b; design/319 17.9 (4)):
    the Y3_seed / Y2_seed rows hold these, never hand-written words."""
    from prototypes.mac_v3.y05b import state, synth_seeded
    scen = {"pass": {}, "g1.5": {"g": {"drift": 1.5}}, "g1.5x1.001": {"g": {"drift": 1.5 * 1.001}},
            "g1.6": {"g": {"drift": 1.6, "parasitic": 1.25}}, "S1 stopped": {"stopped": "S1"},
            "linearity": {"lin": 400.0}, "rule G": {"s0_rise": True}, "S2 absent": {"drop_S2": True},
            "premise": {"m1_low": True}, "S0 stopped": {"stopped": "S0"}}[scen_key]
    key = (row, scen_key)
    if key not in _ST:
        _ST[key] = state(synth_seeded(row, scen))
    return dict(_ST[key])


def run(st="DONE", **kw):
    return dict({"status": st}, **kw)


def base():
    """Every ★ value at 1/2 of its limit, ◆ the same, Y4 PASS, Y5 (ii) decreasing, the records DONE."""
    y4pos = {p: {"U": run(parasitic=1e-3, drift=1e-3), "perturbed": [run(parasitic=1e-3, drift=1e-3)] * 3,
                 "tolerance": [run(parasitic=1e-3, drift=1e-3)] * 2} for p in range(5)}
    ex = {k: {"parasitic": 2e-2, "drift": 2e-2, "spread_parasitic": 1e-3, "spread_drift": 1e-3,
              "runs": [run(parasitic=2e-2, drift=2e-2)]} for k in ("i", "ii")}
    return {"Y1": [run(div_max=5e-9) for _ in range(8)],
            "Y2_0": [run(vmax_t1=5e-9) for _ in range(3)],
            "Y2_obl": [run(vmax_t1=5e-9) for _ in range(4)],
            "Y3_U": [run(parasitic=5e-9, drift=5e-9) for _ in range(2)],
            "Y3_seed": [seeded("pass")],
            "Y2_seed": [seeded("pass", "Y2")],
            "Y4": {"positions": y4pos, "existing": ex, "parasitic_by_n": [3e-3, 2e-3, 1e-3]},
            "Y5_i": [run(mass=5e-11, momentum=5e-10, div=5e-9) for _ in range(4)],
            "Y5_ii": {"T/4": [4e-3, 2e-3, 1e-3, 5e-4], "T/2": [4e-3, 2e-3, 1e-3, 5e-4], "T": [4e-3, 2e-3, 1e-3, 5e-4]},
            "records": [run() for _ in range(3)]}


STAR_VALUE = {"Y1": ("div_max", 1e-8), "Y2_0": ("vmax_t1", 1e-8), "Y3_U": ("parasitic", 1e-8),
              "Y3_U2": ("drift", 1e-8), "Y5_i": ("mass", 1e-10), "Y5_i2": ("momentum", 1e-9), "Y5_i3": ("div", 1e-8)}


def cases():
    """(row number, label, record, expected word, expected conclusion or None, expected flag or None)."""
    C = []

    def add(no, label, rec, word, concl=None, flag=None, planned=None):
        C.append((no, label, rec, word, concl, flag, planned))
    add(1, "all 1/2", base(), "要件の内", "成立")
    for key, (field, lim) in STAR_VALUE.items():
        row = key.rstrip("23")
        for factor, no, word in ((1.0, 2, "要件の内"), (1.001, 3, "悪い側の外れ → 止める")):
            r = base()
            r[row][0][field] = lim * factor
            add(no, "%s %s x%g" % (row, field, factor), r, word)
    r = base()                                                   # 17.9 (4): rows 2, 3 and 6 in seeded_state's words
    r["Y3_seed"] = [seeded("g1.5")]
    add(2, "Y3 seeded g = 1.5", r, "要件の内", "成立")
    r = base()
    r["Y3_seed"] = [seeded("g1.5x1.001")]
    add(3, "Y3 seeded g = 1.5 x 1.001", r, "悪い側の外れ → 止める", "不成立")
    r = base()
    r["Y3_seed"] = [seeded("premise")]
    add(6, "Y3 seeded premise not met (INVALID)", r, "確かめられない", "確かめられない")
    # C's important 1 (stage-1 plan v2): a DONE run whose recorded solves have an unconverged one
    for row in ("Y1", "Y2_0", "Y3_U", "Y5_i"):
        r = base()
        r[row][0] = dict(r[row][0], solves={"pressure": {"solves": 10, "unconverged": 3, "nonfinite": 0}})
        add(6, "%s DONE with 3 unconverged solves" % row, r, "確かめられない")
    r = base()
    r["Y4"]["positions"][0]["U"] = dict(r["Y4"]["positions"][0]["U"],
                                        solves={"pressure": {"solves": 10, "unconverged": 1, "nonfinite": 0}})
    add(17, "Y4 DONE with an unconverged solve", r, "INVALID", "確かめられない")
    r = base()
    r["Y3_seed"] = [seeded("pass")]
    add(27, "Y3 seeded PASS", r, "要件の内", "成立")
    r = base()
    r["Y3_seed"] = [seeded("g1.6")]
    add(28, "Y3 seeded drift g 1.6 (parasitic 1.25)", r, "悪い側の外れ → 止める", "不成立")
    r = base()
    r["Y3_seed"] = [seeded("S1 stopped")]
    add(29, "Y3 seeded S1 STOPPED", r, "不成立 → 止める", "不成立")
    for k in ("linearity", "rule G", "S2 absent"):
        r = base()
        r["Y3_seed"] = [seeded(k)]
        add(30, "Y3 seeded %s" % k, r, "確かめられない", "確かめられない")
    r = base()
    r["Y3_U"][0]["parasitic"] = 1.001e-8
    r["Y3_seed"] = [seeded("linearity")]
    add(31, "Y3_U 1.001e-8 + seeded INVALID", r, "悪い側の外れ → 止める", "不成立")
    r = base()
    r["Y2_seed"] = [seeded("S0 stopped", "Y2")]
    add(32, "Y2 seeded S0 STOPPED (a record row)", r, "要件の内", "成立", flag="F に上げる（記録の行の発散・非有限）")
    r = base()
    r["Y5_ii"]["T/2"] = [4e-3, 2e-3, 2.1e-3, 5e-4]
    add(4, "Y5 (ii) one increase at one time", r, "悪い側の外れ → 止める")
    for row in ("Y1", "Y2_0", "Y3_U", "Y5_i"):
        for st in ("STOPPED", "NONFINITE"):
            r = base()
            r[row][0] = run(st)
            add(5, "%s %s" % (row, st), r, "不成立 → 止める")
        for st, kw in (("UNCONVERGED", {}), ("DONE", {"time_premise": False}), ("DONE", {"seed_premise": False}),
                       ("DONE", {"points_ok": False})):
            r = base()
            r[row][0] = dict(r[row][0], status=st, **kw)
            add(6, "%s %s %s" % (row, st, kw), r, "確かめられない")
        r = base()
        r[row][0] = None
        add(7, "%s missing" % row, r, "確かめられない")
        r = base()
        r[row][0] = run("INTERRUPTED")
        add(7, "%s INTERRUPTED" % row, r, "確かめられない")
        r = base()
        r[row][0] = run("CRASHED")
        add(24, "%s CRASHED" % row, r, "確かめられない", flag="止めて F に上げる（CRASHED）")
    r = base()
    r["Y1"] = r["Y1"][:7]
    add(7, "Y1 one projection configuration absent", r, "確かめられない", planned=8)
    r = base()
    r["Y2_obl"][0]["vmax_t1"] = 1.001e-8
    add(8, "◆ 1.001e-8", r, "止めて、D に戻す", "確かめられない")
    for st in ("STOPPED", "NONFINITE"):
        r = base()
        r["Y2_obl"][0] = run(st)
        add(9, "◆ %s" % st, r, "止めて、D に戻す", "確かめられない")
    for st in ("UNCONVERGED", "INTERRUPTED", None):
        r = base()
        r["Y2_obl"][0] = None if st is None else run(st)
        add(10, "◆ %s" % st, r, "確かめられない")
    r = base()
    r["Y4"]["positions"][2]["U"]["parasitic"] = 0.03
    add(11, "Y4 parasitic worse", r, "FAIL → 止める")
    r = base()
    r["Y4"]["positions"][2]["U"]["drift"] = 0.03
    add(12, "Y4 drift worse", r, "FAIL → 止める")
    r = base()
    r["Y4"]["positions"][2]["U"]["parasitic"] = 0.0205                       # within the spread
    add(13, "Y4 within the spread", r, "要件の内", "成立")
    r = base()
    r["Y4"]["parasitic_by_n"] = [3e-3, 3.1e-3, 1e-3]
    add(14, "Y4 not monotone", r, "FAIL → 止める")
    r = base()
    r["Y4"]["positions"][1]["perturbed"] = [run(parasitic=0.03, drift=1e-3)] * 2 + [run(parasitic=1e-3, drift=1e-3)]
    add(15, "Y4 median only", r, "FAIL → 止める")
    for where in ("U", "perturbed", "existing"):
        r = base()
        _put(r, where, run("STOPPED"))
        add(16, "Y4 STOPPED in %s" % where, r, "FAIL → 止める")
        for st in ("UNCONVERGED", "NONFINITE", "INTERRUPTED", "CRASHED"):
            r = base()
            _put(r, where, run(st))
            add(17 if st != "CRASHED" else 26, "Y4 %s in %s" % (st, where), r, "INVALID", "確かめられない",
                flag="止めて F に上げる（CRASHED）" if st == "CRASHED" else None)
    r = base()
    del r["Y4"]["positions"][4]
    add(18, "Y4 one position absent", r, "MISSING", "確かめられない")
    r = base()
    r["Y4"]["positions"][0]["perturbed"] = r["Y4"]["positions"][0]["perturbed"][:2]
    add(18, "Y4 one perturbed absent", r, "MISSING", "確かめられない")
    r = base()
    r["Y4"]["positions"][0]["tolerance"] = r["Y4"]["positions"][0]["tolerance"][:1]
    add(18, "Y4 one tolerance run absent", r, "MISSING", "確かめられない")
    r = base()
    r["prediction_miss"] = ["Y5 (ii) slope"]
    add(19, "prediction only", r, "要件の内", "成立")
    for st in ("STOPPED", "NONFINITE"):
        r = base()
        r["records"][0] = run(st)
        add(20, "record row %s" % st, r, "要件の内", "成立", flag="F に上げる（記録の行の発散・非有限）")
    r = base()
    r["Y1"][0]["div_max"] = 1.001e-8
    r["Y3_U"][1] = None
    add(21, "★ 1.001x + another ★ absent", r, "悪い側の外れ → 止める", "不成立")
    r = base()
    _put(r, "U", run("STOPPED"))
    del r["Y4"]["positions"][4]
    add(22, "Y4 STOPPED + absent", r, "FAIL → 止める")
    r = base()
    r["Y1"][0]["div_max"] = 1.001e-8
    r["Y2_obl"][0]["vmax_t1"] = 1.001e-8
    add(23, "★ 1.001x + ◆ 1.001e-8", r, "悪い側の外れ → 止める", "不成立")
    r = base()
    r["Y2_obl"][0] = run("CRASHED")
    add(25, "◆ CRASHED", r, "確かめられない", "確かめられない", flag="止めて F に上げる（CRASHED）")
    return C


def _put(r, where, rr):
    if where == "U":
        r["Y4"]["positions"][0]["U"] = rr
    elif where == "perturbed":
        r["Y4"]["positions"][0]["perturbed"] = [rr] + r["Y4"]["positions"][0]["perturbed"][1:]
    else:
        r["Y4"]["existing"]["i"]["runs"] = [rr]


def y08():
    rows, ok = [], True
    for no, label, rec, word, concl, flag, planned in cases():
        got = R3.read(copy.deepcopy(rec), planned_y1=planned)
        good = got["word"] == word and (concl is None or got["conclusion"] == concl) and \
            (flag is None or flag in got["flags"]) and (flag is not None or not got["flags"])
        ok = ok and good
        rows.append({"row": no, "case": label, "expected": [word, concl, flag], "got": [got["word"],
                     got["conclusion"], got["flags"]], "ok": bool(good)})
    return {"cases": len(rows), "rows_covered": sorted({r["row"] for r in rows}), "failed": [r for r in rows
                                                                                               if not r["ok"]],
            "pass": bool(ok and sorted({r["row"] for r in rows}) == list(range(1, 33)))}
