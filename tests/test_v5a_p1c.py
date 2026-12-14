"""#527 (E's important 1): read() of prototypes/mac_v3/v5a_p1c.py -- the judge of the 28 V-5a runs -- on synthetic
records of every run's shape: the normal set gives every word; each line is tested on both sides; a missing / not
DONE / gate-failing run gives no word; failing controls stop E3. Mutants of the lines are in test_mutants_fail."""

import copy
import json
import os

import pytest

from prototypes import dossier as DS
from prototypes.mac_v3 import v5a_p1c as V
from prototypes.time_alignment import time_dict

EPS = V.EPS
T = V.T_Y5
SCH = {"integrator": "S1V3", "form": "P1c", "carry": "KA", "advect": True, "code": "abc"}
CONV = {"unconverged": 0, "status": "DONE", "finite": True, "warnings": 0}
Y5S = {"case": "Y5", "rho": [1.0, 0.001], "mu": [0.01, 0.01 / 55.0], "translate": False, "uniform_mu": False,
       "ratio": None, "U": [0.0, 0.0], "nvec": [1, 2], "tol": 1e-10, "t_end_periods": 1.0}                                            # stage1._y5_dossier's settings (the plan's names)


def _dos(steps, dt, settings, ms=(), **over):
    d = DS.make(time_dict(steps, dt, 0.0, list(ms)), dict(settings), dict(SCH), dict(CONV))
    for path, v in over.items():
        part, key = path.split("__")
        d[part][key] = v
    return d


def normal():
    """{(item, key): record} -- every run as it should read."""
    R = {}
    for n in (32, 64):
        R[("Z1", "n%d" % n)] = {"max_relative_difference": 1e-9, "scheme": dict(SCH)}
    R[("Z2", "y010f")] = {"rows": [{"ok": True}] * 52}
    R[("Z3", "k011_share")] = {"k011": {"worst_rel": 0.0}, "ratio1_interior_share": 1.0}
    for item, key, kw in V.jobs():
        if item in ("E3", "C+", "C-"):
            dev = {"E3": 1e-14, "C+": 0.0, "C-": 1e-6}[item]
            R[(item, key)] = {"status": "DONE", "dev_max": dev, "t_target": 1.0,
                              "dossier": _dos(128, 1.0 / 128, {"case": item, "N": 32, "ratio": kw["ratio"], "eps": kw["eps"],
                                                               "shape": str(kw["shape"])})}
        elif item == "E4i":
            R[(item, key)] = {"status": "DONE", "r_max": 1.0, "margin_min": 1e-3, "W_min": 1e-3, "t_target": 1024 * 0.25 / 64,
                              "dossier": _dos(1024, 0.25 / 64, {"case": "Y7", "N": 64, "ratio": kw["ratio"], "ic": kw["ic"]})}
        elif item == "E4ii":
            Te = V.y5_period(kw["ratio"])                        # the Y5 (viscosity ratio 55) period, not T2's
            m = V.e4ii_steps(32, kw["dtn"], Te)
            R[(item, key)] = {"status": "DONE", "time_record": {"t_end_target": Te, "t_measure_target": [Te / 4, Te / 2],
                                                                "steps": m, "dt": Te / m},
                              "dossier": _dos(m, Te / m, dict(Y5S, N=32, rho=[1.0, 1.0 / kw["ratio"]], ratio=kw["ratio"]),
                                              (m // 4, m // 2))}
        elif item == "E5":
            n = kw["n"]
            m = 148 * n // 32
            base = {32: 0.1, 64: 0.05, 128: 0.025}[n]
            Te = V.y5_period(None, kw["translate"])              # each group's own period (still differs)
            R[(item, key)] = {"status": "DONE", "time_record": {"t_end_target": Te, "t_measure_target": [Te / 4, Te / 2],
                                                                "steps": m, "dt": Te / m},
                              "dossier": _dos(m, Te / m, dict(Y5S, N=n, translate=kw["translate"],
                                                              U=[1.0, 0.37] if kw["translate"] else [0.0, 0.0]), (m // 4, m // 2)),
                              "samples": {k: {"tangential_L2_all": base} for k in ("t0.25", "t0.5", "t1", V.e5_shift_key(n))}}
    return R


def write(d, R):
    os.makedirs(d, exist_ok=True)
    for (item, key), r in R.items():
        if r is not None:
            json.dump(r, open(os.path.join(d, "%s_%s.json" % (item, key)), "w"))
    return d


def words(tmp_path, R, name="x"):
    return V.read(write(str(tmp_path / name), R))


NORMAL_WORDS = {"Z1": "退化する", "Z2": "予測の段の率は、輸送の作用素と同じ", "Z3": "1 ステップが別の式と一致",
                "E4ii": "8 組中 8 組が終わりまで流れる", "Z4・E1": "G2 待ち"}


def battery(read):
    """The failed expectations (empty = the judge behaves)."""
    f = []
    import shutil
    import tempfile
    tmp = tempfile.mkdtemp()                                    # removed at the end (a /tmp inode leak on #529)
    try:
        return _battery(read, f, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _battery(read, f, tmp):
    n = 0

    def rd(R):
        nonlocal n
        n += 1
        d = os.path.join(tmp, "c%d" % n)
        return read(write(d, R))

    def chk(name, cond):
        if not cond:
            f.append(name)
    W = rd(normal())["words"]
    for k, v in NORMAL_WORDS.items():
        chk("normal " + k, W[k] == v)
    chk("normal E3", set(W["E3"].values()) == {"自由流を保つ"} and len(W["E3"]) == 4)
    chk("normal E4i", set(W["E4i"].values()) == {"過渡の増幅は無い"} and len(W["E4i"]) == 4)
    chk("normal E5", all(W["E5"][t]["word"] == "格子で減る" for t in ("moving", "still")))

    def one(mod):
        R = normal()
        mod(R)
        return rd(R)
    # Z1: 1e-6 on both sides; the scheme mark
    chk("Z1 at 1e-6", one(lambda R: R[("Z1", "n32")].update(max_relative_difference=1e-6))["words"]["Z1"] == "退化する")
    chk("Z1 above", one(lambda R: R[("Z1", "n32")].update(max_relative_difference=1.01e-6))["words"]["Z1"] == "退化しない")
    chk("Z1 scheme", one(lambda R: R[("Z1", "n64")]["scheme"].update(form="P1b"))["words"]["Z1"].startswith("確かめられない"))
    chk("Z1 missing", one(lambda R: R.update({("Z1", "n64"): None}))["words"]["Z1"].startswith("確かめられない"))
    # Z2: a row not ok, a row missing
    chk("Z2 not ok", one(lambda R: R[("Z2", "y010f")].update(rows=[{"ok": True}] * 51 + [{"ok": False}]))["words"]["Z2"].startswith("同じでない"))
    chk("Z2 rows", one(lambda R: R[("Z2", "y010f")].update(rows=[{"ok": True}] * 51))["words"]["Z2"].startswith("確かめられない"))
    # Z3: 1e-12 on both sides, the share
    chk("Z3 at 1e-12", one(lambda R: R[("Z3", "k011_share")]["k011"].update(worst_rel=1e-12))["words"]["Z3"] == "1 ステップが別の式と一致")
    chk("Z3 above", one(lambda R: R[("Z3", "k011_share")]["k011"].update(worst_rel=1.01e-12))["words"]["Z3"].startswith("一致しない"))
    chk("Z3 share", one(lambda R: R[("Z3", "k011_share")].update(ratio1_interior_share=0.99))["words"]["Z3"].startswith("一致しない"))
    # E3: 10 r eps on both sides (r = 1e3)
    line = 10 * 1e3 * EPS
    chk("E3 at line", one(lambda R: R[("E3", "drop_r1000")].update(dev_max=line))["words"]["E3"]["drop_r1000"] == "自由流を保つ")
    chk("E3 above", one(lambda R: R[("E3", "drop_r1000")].update(dev_max=line * 1.01))["words"]["E3"]["drop_r1000"] == "保たない")
    chk("E3 r1e6 line", one(lambda R: R[("E3", "drop_r1e+06")].update(dev_max=line * 100))["words"]["E3"]["drop_r1e+06"] == "自由流を保つ")
    # the controls
    chk("C+ at 10 eps", one(lambda R: R[("C+", "drop_r1")].update(dev_max=10 * EPS))["controls"]["C+"]["ok"])
    chk("C+ above", one(lambda R: R[("C+", "drop_r1")].update(dev_max=11 * EPS))["words"]["E3"]["drop_r1000"] == "読めない：対照")
    chk("C- at 1e-7", one(lambda R: R[("C-", "drop_r1000_eps")].update(dev_max=1e-7))["controls"]["C-"]["ok"])
    chk("C- below", one(lambda R: R[("C-", "drop_r1000_eps")].update(dev_max=0.99e-7))["words"]["E3"]["band12_r1000"] == "読めない：対照")
    chk("C- not DONE", one(lambda R: R[("C-", "drop_r1000_eps")].update(status="STOPPED"))["words"]["E3"]["drop_r1000"] == "読めない：対照")
    # E4i: 1 + 1e-6 on both sides, the premises
    chk("E4i at line", one(lambda R: R[("E4i", "r1000_L")].update(r_max=1 + 1e-6))["words"]["E4i"]["r1000_L"] == "過渡の増幅は無い")
    chk("E4i above", one(lambda R: R[("E4i", "r1000_L")].update(r_max=1 + 1.1e-6))["words"]["E4i"]["r1000_L"].startswith("増幅がある"))
    chk("E4i margin<0", one(lambda R: R[("E4i", "r1000_S")].update(margin_min=-1e-9))["words"]["E4i"]["r1000_S"] == "確かめられない（前提）")
    chk("E4i W missing", one(lambda R: R[("E4i", "r1000_S")].update(W_min=None))["words"]["E4i"]["r1000_S"] == "確かめられない（前提）")
    chk("E4i STOPPED", one(lambda R: R[("E4i", "r1e+06_L")].update(status="STOPPED"))["words"]["E4i"]["r1e+06_L"].startswith("確かめられない（本が"))
    chk("E4i gate", one(lambda R: R[("E4i", "r1000_L")]["dossier"]["scheme"].update(form="P1b"))["words"]["E4i"]["r1000_L"].startswith("INVALID"))
    # E4ii: one run not DONE, one with the wrong scheme
    chk("E4ii one STOPPED", one(lambda R: R[("E4ii", "r1e+06_dtn0.25")].update(status="STOPPED"))["words"]["E4ii"] == "8 組中 7 組が終わりまで流れる")
    chk("E4ii P1b", one(lambda R: R[("E4ii", "r1000_dtn0.125")]["dossier"]["scheme"].update(form="P1b"))["words"]["E4ii"] == "8 組中 7 組が終わりまで流れる")
    # E5: strictly decreasing at each of the 4 times; the shifted key; the gate
    for tk in ("t0.25", "t0.5", "t1", "shift"):
        for name, vals in (("equal", (0.1, 0.05, 0.05)), ("increase", (0.1, 0.05, 0.06))):
            def mod(R, tk=tk, vals=vals):
                for n, v in zip((32, 64, 128), vals):
                    k = V.e5_shift_key(n) if tk == "shift" else tk
                    R[("E5", "moving_n%d" % n)]["samples"][k]["tangential_L2_all"] = v
            w = one(mod)["words"]["E5"]["moving"]["word"]
            chk("E5 %s %s" % (tk, name), w.startswith("減らない"))
    chk("E5 shift key missing", one(lambda R: R[("E5", "still_n64")]["samples"].pop(V.e5_shift_key(64)))["words"]["E5"]["still"]["word"].startswith("減らない"))
    chk("E5 time gate", one(lambda R: R[("E5", "moving_n64")]["dossier"]["time"].update(dt=T / 296 * 1.001))["words"]["E5"]["moving"]["word"].startswith(("INVALID", "確かめられない")))
    chk("E5 scheme", one(lambda R: R[("E5", "still_n32")]["dossier"]["scheme"].update(form="P1b"))["words"]["E5"]["still"]["word"].startswith("INVALID"))
    def all_s1box(R):
        for n in (32, 64, 128):
            R[("E5", "moving_n%d" % n)]["dossier"]["scheme"]["integrator"] = "S1Box"
    chk("E5 integrator", one(all_s1box)["words"]["E5"]["moving"]["word"].startswith("INVALID"))
    def consistent(r, m, Te):                                   # a record self-consistent in time (the gate passes)
        r["time_record"].update(steps=m, dt=Te / m, t_end_target=Te, t_measure_target=[Te / 4, Te / 2])
        r["dossier"]["time"].update(steps=m, dt=Te / m, measure_steps=[m // 4, m // 2])
    # #422 F: only the table check catches these (each record is consistent in itself)
    chk("E4ii table dtN", one(lambda R: consistent(R[("E4ii", "r10000_dtn0.125")], V.e4ii_steps(32, 0.125, T),
                                                     V.y5_period(1e4)))["words"]["E4ii"] == "8 組中 7 組が終わりまで流れる")
    chk("E4ii table period", one(lambda R: consistent(R[("E4ii", "r1e+06_dtn0.125")], 128,
                                                       KNOWN_PERIOD[(1e6, False)] * (1 + 1e-6)))["words"]["E4ii"]
        == "8 組中 7 組が終わりまで流れる")                         # steps and dtN as planned: only the period table
    def e5_double(R):
        for n in (32, 64, 128):
            consistent(R[("E5", "still_n%d" % n)], 2 * 148 * n // 32, V.y5_period(None, False))
    chk("E5 table steps", one(e5_double)["words"]["E5"]["still"]["word"].startswith("INVALID"))
    def e5_period(R):
        for n in (32, 64, 128):
            consistent(R[("E5", "still_n%d" % n)], 148 * n // 32, 0.5)
    chk("E5 table period", one(e5_period)["words"]["E5"]["still"]["word"].startswith("INVALID"))
    # E on #529 (important 1): every quantity of the plan table refuses a run that differs in it, one test each
    def setting(item, key, k, v):
        return lambda R: R[(item, key)]["dossier"]["settings"].update({k: v})
    for k, v in (("U", [0.1, 0.0]), ("nvec", [1, 1]), ("tol", 1e-12), ("t_end_periods", 0.5)):
        chk("plan E4ii %s" % k, one(setting("E4ii", "r1000_dtn0.25", k, v))["words"]["E4ii"] == "8 組中 7 組が終わりまで流れる")
        chk("plan E5 %s" % k, one(setting("E5", "moving_n64", k, v))["words"]["E5"]["moving"]["word"].startswith("INVALID"))
    chk("plan E3 shape", one(setting("E3", "drop_r1000", "shape", "(1, 2)"))["words"]["E3"]["drop_r1000"].startswith("INVALID"))
    def steps_of(item, key, m, t_end=None):
        def mod(R):
            r = R[(item, key)]
            Te = r.get("t_target") if t_end is None else t_end
            r["dossier"]["time"].update(steps=m, dt=Te / m)
            if "time_record" in r:
                r["time_record"].update(steps=m, dt=Te / m)
        return mod
    chk("plan E3 steps", one(steps_of("E3", "band12_r1000", 132))["words"]["E3"]["band12_r1000"].startswith("INVALID"))
    chk("plan E4i steps", one(steps_of("E4i", "r1000_S", 1020))["words"]["E4i"]["r1000_S"].startswith("INVALID"))
    for m in (124, 132):                                         # 127 / 129 are not multiples of 4 (the samples fail)
        def e4(R, m=m):
            r = R[("E4ii", "r1000_dtn0.125")]
            Te = r["time_record"]["t_end_target"]
            r["time_record"].update(steps=m, dt=Te / m, t_measure_target=[Te / 4, Te / 2])
            r["dossier"]["time"].update(steps=m, dt=Te / m, measure_steps=[m // 4, m // 2])
        chk("plan E4ii steps %d" % m, one(e4)["words"]["E4ii"] == "8 組中 7 組が終わりまで流れる")
    chk("E4ii no target", one(lambda R: R[("E4ii", "r1000_dtn0.25")]["time_record"].pop("t_end_target"))["words"]["E4ii"]
        == "8 組中 7 組が終わりまで流れる")                         # E's minor on #528
    chk("E5 no target", not one(lambda R: [R[("E5", "moving_n%d" % n)]["time_record"].pop("t_end_target") for n in (32, 64, 128)])
        ["words"]["E5"]["moving"]["word"].startswith("格子で減る"))
    chk("E5 targets differ", one(lambda R: R[("E5", "still_n64")]["time_record"].update(t_end_target=0.5))["words"]["E5"]["still"]["word"].startswith("確かめられない"))
    chk("E5 not DONE", one(lambda R: R[("E5", "still_n128")].update(status="UNCONVERGED"))["words"]["E5"]["still"]["word"].startswith("確かめられない"))
    # E3: missing run, gate
    chk("E3 missing", one(lambda R: R.update({("E3", "band12_r1e+06"): None}))["words"]["E3"]["band12_r1e+06"].startswith("確かめられない"))
    chk("E3 gate", one(lambda R: R[("E3", "drop_r1000")]["dossier"]["scheme"].update(carry="donor"))["words"]["E3"]["drop_r1000"].startswith("INVALID"))
    return f


def test_battery():
    assert battery(V.read) == []


KNOWN_PERIOD = {(1e3, False): 0.49960836664019886, (1e4, False): 0.49930790321744695,
                (1e5, False): 0.4992781359869166, (1e6, False): 0.49927516201998057,
                (None, False): 0.49960836664019886, (None, True): 0.5747126436781609}


def test_known_periods_and_steps():
    """E on #529: the expected values written out (cases.r0_shear Shear(...).period(), computed once by A and E apart),
    not made by the functions under test."""
    for (ratio, tr), T_ in KNOWN_PERIOD.items():
        assert abs(V.y5_period(ratio, tr) - T_) <= 1e-15 * T_, (ratio, tr)
    for ratio in (1e3, 1e4, 1e5, 1e6):
        T_ = KNOWN_PERIOD[(ratio, False)]
        assert V.e4ii_steps(32, 0.125, T_) == 128 and V.e4ii_steps(32, 0.25, T_) == 64
    assert V.e4ii_steps(32, 0.125, 0.5747126436781609) == 148          # the old rule's count (T2's period)


def test_period_line_is_tight(tmp_path):
    """E on #529: a target 1e-9 (relative) off the table's period is refused (a 1e-2 tolerance would pass it)."""
    R = normal()
    for n in (32, 64, 128):
        r = R[("E5", "still_n%d" % n)]
        Te = KNOWN_PERIOD[(None, False)] * (1 + 1e-9)
        m = 148 * n // 32
        r["time_record"].update(steps=m, dt=Te / m, t_end_target=Te, t_measure_target=[Te / 4, Te / 2])
        r["dossier"]["time"].update(steps=m, dt=Te / m, measure_steps=[m // 4, m // 2])
    r = R[("E4ii", "r1e+06_dtn0.125")]
    Te = KNOWN_PERIOD[(1e6, False)] * (1 + 1e-9)
    r["time_record"].update(steps=128, dt=Te / 128, t_end_target=Te, t_measure_target=[Te / 4, Te / 2])
    r["dossier"]["time"].update(steps=128, dt=Te / 128, measure_steps=[32, 64])
    W = words(tmp_path, R)["words"]
    assert W["E5"]["still"]["word"].startswith("INVALID") and W["E4ii"] == "8 組中 7 組が終わりまで流れる"


SRC_MUTANTS = [
    ("ceil to floor", "return 4 * math.ceil(T * n / (4 * dtn))", "return 4 * math.floor(T * n / (4 * dtn))"),
    ("plus 4", "return 4 * math.ceil(T * n / (4 * dtn))", "return 4 * math.ceil(T * n / (4 * dtn)) + 4"),
    ("period tolerance 1e-2 (E4ii)", "abs(trr[\"t_end_target\"] - Tt) <= 1e-12 * Tt", "abs(trr[\"t_end_target\"] - Tt) <= 1e-2 * Tt"),
    ("period tolerance 1e-2 (E5)", "abs(Tg - Tt) > 1e-12 * Tt", "abs(Tg - Tt) > 1e-2 * Tt"),
    ("period ignores ratio", "rho = RHO if ratio is None else (1.0, 1.0 / ratio)", "rho = RHO"),
    ("period ignores translate", "U=(1.0, 0.37) if translate else (0.0, 0.0)", "U=(0.0, 0.0)"),
]


@pytest.mark.parametrize("name,old,new", SRC_MUTANTS)
def test_known_value_mutants_fail(name, old, new, tmp_path):
    src = open(V.__file__, encoding="utf-8").read()
    assert old in src, name
    mod = type(V)("v5a_mut2")
    mod.__dict__["__file__"] = V.__file__
    exec(compile(src.replace(old, new), "v5a_mut2", "exec"), mod.__dict__)
    failed = False
    saved = dict(globals())
    try:
        globals()["V"] = mod
        try:
            test_known_periods_and_steps()
            test_period_line_is_tight(tmp_path)
            assert battery(mod.read) == []
        except AssertionError:
            failed = True
    finally:
        globals()["V"] = saved["V"]
    assert failed, name


def test_shift_keys():
    assert [V.e5_shift_key(n) for n in (32, 64, 128)] == ["step39", "step76", "step150"]
    assert V.stage0_z2_rows() == 52


MUTANTS = [
    ("Z1 line", "r[\"max_relative_difference\"] <= 1e-6", "r[\"max_relative_difference\"] < 1e-6"),
    ("Z1 scheme", "r[\"scheme\"].get(\"form\") == \"P1c\"", "True"),
    ("Z2 rows", "elif len(z2[\"rows\"]) != stage0_z2_rows():", "elif False:"),
    ("Z3 line", "wr <= 1e-12", "wr <= 1e-11"),
    ("Z3 share", "sh == 1.0)", "True)"),
    ("E3 line", "r[\"dev_max\"] <= 10 * kw[\"ratio\"] * EPS", "r[\"dev_max\"] <= 100 * kw[\"ratio\"] * EPS"),
    ("C+ line", "cp[\"dev_max\"] <= 10 * EPS", "cp[\"dev_max\"] <= 100 * EPS"),
    ("C- line", "cm[\"dev_max\"] >= 1e-7", "cm[\"dev_max\"] >= 1e-8"),
    ("controls all", "if not all(ctl.values()):", "if not any(ctl.values()):"),
    ("E4i line", "r[\"r_max\"] <= 1 + 1e-6", "r[\"r_max\"] <= 1 + 1e-5"),
    ("E4i premise", "r[\"margin_min\"] >= 0) and", "True) and"),
    ("E5 strict", "v[0] > v[1] > v[2]", "v[0] >= v[1] >= v[2]"),
    ("E5 shifted", "vals[\"shifted\"] = shifted", "pass"),
    ("E5 key", "return \"step%d\" % (148 * n // 32 // 4 + 2)", "return \"step%d\" % (148 * n // 32 // 4)"),
    ("gate required", "REQ = {\"scheme.form\": \"P1c\", \"scheme.carry\": \"KA\"}", "REQ = {}"),
    ("E4ii gate", "m += int(done(r) and g[\"status\"] == \"OK\" and table_ok)", "m += int(done(r) and table_ok)"),
    ("E4i gate", "        g = gate_one(r, \"E4i_\" + k, PL)", "        g = {\"status\": \"OK\"}"),
    ("E5 own period", "plan_g = dict(plan, relations=[DS.product(\"dt\", \"N\"), DS.product(\"dt\", \"steps\", Tg)])", "plan_g = dict(plan, relations=[DS.product(\"dt\", \"N\"), DS.product(\"dt\", \"steps\", T_Y5)])"),
    ("E4ii own period", "g = (gate_one(r, \"E4ii_\" + k, PL, trr.get(\"t_end_target\"),", "g = (gate_one(r, \"E4ii_\" + k, PL, T_Y5,"),
    ("E4ii table", "m += int(done(r) and g[\"status\"] == \"OK\" and table_ok)", "m += int(done(r) and g[\"status\"] == \"OK\")"),
    ("E5 table period", "if Tg is None or abs(Tg - Tt) > 1e-12 * Tt:", "if Tg is None:"),
    ("plan ignored", "{\"free\": [], \"required\": REQ, \"expect\": ex}", "{\"free\": [], \"required\": REQ}"),
    ("plan missing passes", "return {\"status\": \"確かめられない\", \"reasons\": [\"計画の表にこの本が無い：%s\" % name]}",
     "ex = {}"),
    ("E5 per-run plan skipped", "if any(x[\"status\"] != \"OK\" for x in per):", "if False:"),
    ("E5 integrator", "\"required\": dict(REQ, **{\"scheme.integrator\": \"S1V3\"})}", "\"required\": dict(REQ)}"),
]


def missing_plan_refused(mod):
    """A run with no entry in the plan table is not gated as OK (確かめられない)."""
    r = normal()[("E3", "drop_r1000")]
    return mod.gate_one(r, "E3_no_such_run", {"E3_drop_r1000": {}})["status"] == "確かめられない"


def test_missing_plan_entry():
    assert missing_plan_refused(V)
    assert set(V.load_plan()) == {"%s_%s" % (i, k) for i, k, _ in V.jobs() if i not in ("Z1", "Z2", "Z3")}


@pytest.mark.parametrize("name,old,new", MUTANTS)
def test_mutants_fail(name, old, new):
    import importlib.util
    src = open(V.__file__, encoding="utf-8").read()
    assert old in src, name
    mod = type(V)("v5a_mut")
    mod.__dict__["__file__"] = V.__file__
    exec(compile(src.replace(old, new), "v5a_mut", "exec"), mod.__dict__)
    assert battery(mod.read) != [] or not missing_plan_refused(mod), name
