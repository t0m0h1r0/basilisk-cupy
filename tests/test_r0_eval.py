"""#168 (design/168 section 7): the entry point's --quick values against the recorded ones
(docs/figures/r0_eval_<config>_quick.json, the values before the R0 changes; no verdict)."""

import copy
import json
import os

import pytest

from cases.r0_eval import config, run_one
from cases import r0_eval as E

pytestmark = pytest.mark.xdist_group("r0_eval")
ROWS = {  # run key -> (function, arguments) of cases.r0_eval's --quick jobs
    "R2|(1.0, 0.37)|0.01|32": ("drop_translation", dict(n=32, U=(1.0, 0.37), mu=(1e-2, 1e-2 / 55.0), periods=1)),
    "R6|{name}|32|(0.3, 0.2)": ("static_drop", dict(n=32, curvature="exact", offset=(0.3, 0.2))),
    "A1|square|(1.0, 0.37)|0.5|0.0": ("free_stream", dict(name="square", ratio=1e3, U=(1.0, 0.37), n=32, cfl=0.5,
                                                          steps=60, mu=(0.0, 0.0))),
}
KEYS = ("velocity_error", "mass", "momentum", "umax", "max_err", "steps")


@pytest.mark.parametrize("name", ["r0", "conserving-base", "basilisk"])
@pytest.mark.parametrize("key", list(ROWS))
def test_quick_values(name, key):
    rec = json.load(open(os.path.join("docs", "figures", "r0_eval_%s_quick.json" % name)))["runs"][key.format(name=name)]
    fn, kw = ROWS[key]
    got = run_one(config(name), fn, kw)
    assert not got.get("failed")
    for k in KEYS:
        if k in rec:
            assert got[k] == pytest.approx(rec[k], rel=1e-6, abs=1e-13), k


def test_missing_rows_are_reported():
    rec = json.load(open(os.path.join("docs", "figures", "r0_eval_r0_quick.json")))
    for row in ("A2", "A3", "A4"):
        assert "missing" in rec["rows"][row] and rec["rows"][row]["status"] == "NOT RUN"


def test_the_d1_floor_count_is_in_every_record():
    """#174: the D1 floor count is recorded in the monitor of the r0 configuration (D1 on), not in basilisk's."""
    fn, kw = ROWS["A1|square|(1.0, 0.37)|0.5|0.0"]
    kw = dict(kw, steps=5)
    got = run_one(config("r0"), fn, kw)
    assert got["monitor"]["rho_floor_hits"] == 0
    got = run_one(config("basilisk"), fn, kw)
    assert "rho_floor_hits" not in got["monitor"]


@pytest.mark.parametrize("cap", [None, 1e300])
def test_a_diverging_viscous_multigrid_stops_as_fail(monkeypatch, cap):
    """#252: R10's (1000, 1) with the interface in a cell's centre diverges at step 2 (the viscous multigrid); the
    monitor stops the run (by the speed cap, or with the cap off by the multigrid at its limit with its residual
    grown) and the run is judged FAIL; the interface on a face runs to its end."""
    import cases.r0_eval as ev
    from cases.r0_eval_judge import FAIL, run_state

    if cap is not None:
        monkeypatch.setattr(ev, "SPEED_CAP", cap)
    from basilisk_cupy.time import basilisk_centered as bcm

    class TooLong(BaseException):                        # #168 minor 2: fail instead of running without end
        pass

    orig = bcm.CenteredNS.step

    def capped(self, *a, **k):
        if self.clock.i >= 20:
            raise TooLong("no stop after 20 steps")
        return orig(self, *a, **k)

    monkeypatch.setattr(bcm.CenteredNS, "step", capped)
    kw = dict(kind="poiseuille", n=16, ratio=(1000.0, 1.0), tolerance=1e-10, mu1=1.0, drive="force")
    got = run_one(config("r0"), "layers", dict(kw, position="centre"))
    assert got["diverged"][0]["step"] <= 3
    assert ("speed" if cap is None else "mgu") in got["diverged"][0]["reason"]
    assert got["completion"]["reached"] is False
    assert got.get("diverged_with_unconverged_solves") is True      # set by run_one itself (E's minor 2)
    assert run_state({"k": got}, "k")[0] == FAIL
    assert run_state({"k": got}, "k", divergence_is_fail=False)[0] == FAIL
    ok = run_one(config("r0"), "layers", dict(kw, position="face"))
    assert "diverged" not in ok and ok["completion"]["reached"] and run_state({"k": ok}, "k")[0] is None


def test_every_solve_is_recorded_and_an_unconverged_one_is_invalid():
    """#168 C1 (E): R10 (1000, 55), common pressure gradient, the interface in a cell's centre, N = 16: 3 of the 13
    viscous solves end above the tolerance (4.9e4 times) -> the run is INVALID; on a face every solve converges."""
    from cases.r0_eval_judge import INVALID, run_state

    kw = dict(kind="poiseuille", n=16, ratio=(1000.0, 55.0), tolerance=1e-10, mu1=1.0, drive="force")
    bad = run_one(config("r0"), "layers", dict(kw, position="centre"))
    v = bad["solves"]["viscous"]
    assert v["solves"] == 13 and v["unconverged"] == 3 and v["first_unconverged_step"] == 2
    assert v["max_residual_over_tolerance"] > 1e4 and bad["solves"]["pressure"]["unconverged"] == 0
    assert run_state({"k": bad}, "k", divergence_is_fail=True)[0] == INVALID
    ok = run_one(config("r0"), "layers", dict(kw, position="face"))
    assert all(x["unconverged"] == 0 and x["solves"] > 0 for x in ok["solves"].values())
    assert run_state({"k": ok}, "k", divergence_is_fail=True)[0] is None


def test_the_configured_tolerance_reaches_the_solver():
    """#168 M3 (E3): the configuration's tolerance is the one the solver used (the monitor's record) and every solve
    is checked against it."""
    fn, kw = ROWS["A1|square|(1.0, 0.37)|0.5|0.0"]
    got = run_one(config('{"conserving": true, "fixes": true, "project_start": true, "tolerance": 1e-7}'), fn,
                  dict(kw, steps=5))
    assert got["monitor"]["tolerance"] == [1e-7]
    assert got["solves"]["pressure"]["solves"] > 0 and got["solves"]["pressure"]["unconverged"] == 0


def test_resume_only_with_the_same_code_design_and_references():
    """#168 (E's M1): a partial file is resumed only with the same configuration, the same clean commit and the same
    design / reference files; a change of any of them (or a dirty tree) refuses."""
    import copy

    from cases import r0_eval as ev

    conf = config("r0")
    meta = ev.metadata(conf)
    meta["implementation"] = {"commit": "abc", "dirty": False}
    old = {"config": json.loads(json.dumps(conf)), "quick": False, "meta": copy.deepcopy(meta)}
    assert ev.resumable(old, conf, False, meta)
    for change in ("design", "reference", "commit", "dirty", "config", "quick"):
        m, o = copy.deepcopy(meta), copy.deepcopy(old)
        if change == "design":
            m["inputs_sha256"]["design/168_r0_tests.md"] = "changed"
        elif change == "reference":
            m["inputs_sha256"]["docs/figures/capwave_exact_10periods.json"] = "changed"
        elif change == "commit":
            m["implementation"]["commit"] = "def"
        elif change == "dirty":
            m["implementation"]["dirty"] = True
            o["meta"]["implementation"]["dirty"] = True
        elif change == "config":
            o["config"] = dict(o["config"], tolerance=1e-8)
        else:
            o["quick"] = True
        assert not ev.resumable(o, conf, False, m), change
    assert set(meta["inputs_sha256"]) == set(ev.INPUT_FILES) and "design/168_r0_tests.md" in ev.INPUT_FILES


def _clean_git(monkeypatch):
    """The tests run in a working tree that may be dirty: report it clean to the resume check (only ``status``)."""
    from cases import r0_eval as ev

    orig = ev._git
    monkeypatch.setattr(ev, "_git", lambda *a: "" if a and a[0] == "status" else orig(*a))
    return ev


def _strip(x):
    if isinstance(x, dict):
        return {k: _strip(v) for k, v in x.items() if k not in ("seconds",)}
    if isinstance(x, list):
        return [_strip(v) for v in x]
    return x


def test_interrupted_and_resumed_equals_uninterrupted(tmp_path, monkeypatch):
    """#168 (E's M2): evaluate() stopped after 2 finished runs and started again resumes them, and the result equals
    an uninterrupted evaluation (timings aside)."""
    ev = _clean_git(monkeypatch)
    conf = config("r0")
    out = str(tmp_path / "r.json")
    with pytest.raises(KeyboardInterrupt):
        ev.evaluate(conf, ["R10"], quick=True, procs=2, out=out, stop_after=2)
    saved = json.load(open(out + ".partial"))["runs"]
    assert len(saved) >= 2
    doc = ev.evaluate(conf, ["R10"], quick=True, procs=2, out=out)
    assert doc["meta"]["resumed"]["runs"] == len(saved)
    ref = ev.evaluate(conf, ["R10"], quick=True, procs=2, out=str(tmp_path / "ref.json"))
    assert "resumed" not in ref["meta"]
    def norm(x):                                      # as written to the JSON (the resumed runs come from it)
        return _strip(json.loads(json.dumps(x, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v))))

    assert norm(doc["runs"]) == norm(ref["runs"]) and norm(doc["rows"]) == norm(ref["rows"])


@pytest.mark.parametrize("change", ["reference", "design", "dirty"])
def test_a_refused_resume_leaves_the_partial_file(tmp_path, monkeypatch, change):
    """#168 (E's M1, M2 through evaluate()): with the design / a reference changed or the tree dirty, evaluate() stops
    (ResumeRefused) and the partial file is byte for byte as before; with refused="aside" it is moved aside and the
    run starts afresh."""
    ev = _clean_git(monkeypatch)
    conf = config("r0")
    out = str(tmp_path / "r.json")
    with pytest.raises(KeyboardInterrupt):
        ev.evaluate(conf, ["R10"], quick=True, procs=2, out=out, stop_after=1)
    before = open(out + ".partial", "rb").read()
    if change == "dirty":
        monkeypatch.setattr(ev, "_git", lambda *a: " M design/168_r0_tests.md" if a and a[0] == "status" else "x")
    else:
        f = {"reference": "docs/figures/capwave_exact_10periods.json", "design": "design/168_r0_tests.md"}[change]
        orig = ev.inputs_sha256
        monkeypatch.setattr(ev, "inputs_sha256", lambda: dict(orig(), **{f: "changed"}))
    with pytest.raises(ev.ResumeRefused):
        ev.evaluate(conf, ["R10"], quick=True, procs=2, out=out)
    assert open(out + ".partial", "rb").read() == before
    doc = ev.evaluate(conf, ["R10"], quick=True, procs=2, out=out, refused="aside")
    assert "resumed" not in doc["meta"] and doc["meta"]["refused_partial_moved_to"].startswith("r.json.partial.refused-")
    moved = [p for p in os.listdir(tmp_path) if p.startswith("r.json.partial.refused-")]
    assert len(moved) == 1 and open(tmp_path / moved[0], "rb").read() == before


def _fake_rows(ev, monkeypatch):
    """Two small rows of two R10 quick runs each (the parent builds the job lists; the workers run ``layers``)."""
    kw = dict(kind="poiseuille", n=16, ratio=(1000.0, 55.0), position="face", tolerance=1e-10, mu1=1.0)
    monkeypatch.setitem(ev.ROWS, "T1", lambda conf, quick: [("T1|%s" % d, conf, "layers", dict(kw, drive=d))
                                                             for d in ("accel", "force")])
    monkeypatch.setitem(ev.ROWS, "T2", lambda conf, quick: [("T2|%s" % k, conf, "layers", dict(kw, kind=k, drive="accel"))
                                                             for k in ("couette",)])


def test_other_rows_runs_are_kept(tmp_path, monkeypatch):
    """#168 (E's M1, 12:43): running other rows with the same output keeps the saved runs of the first rows, in the
    partial file and in the final JSON (with the previous verdicts kept)."""
    ev = _clean_git(monkeypatch)
    _fake_rows(ev, monkeypatch)
    conf = config("r0")
    out = str(tmp_path / "r.json")
    with pytest.raises(KeyboardInterrupt):
        ev.evaluate(conf, ["T1"], quick=True, procs=2, out=out, stop_after=1)
    first = set(json.load(open(out + ".partial"))["runs"])
    doc = ev.evaluate(conf, ["T2"], quick=True, procs=2, out=out)
    assert first <= set(json.load(open(out + ".partial"))["runs"]) and first <= set(doc["runs"])
    full = ev.evaluate(conf, ["T1"], quick=True, procs=2, out=str(tmp_path / "f.json"))
    doc2 = ev.evaluate(conf, ["T2"], quick=True, procs=2, out=str(tmp_path / "f.json"))
    assert set(full["runs"]) <= set(doc2["runs"]) and "previous_rows" in doc2["meta"]
    assert doc2["meta"]["resumed"]["from"] in ("f.json", "f.json.partial")


def test_an_error_run_is_run_again(tmp_path, monkeypatch):
    """#168 (E's minor 2): a run saved with a program error is run again when the evaluation is resumed."""
    ev = _clean_git(monkeypatch)
    _fake_rows(ev, monkeypatch)
    conf = config("r0")
    out = str(tmp_path / "r.json")
    with pytest.raises(KeyboardInterrupt):
        ev.evaluate(conf, ["T1"], quick=True, procs=2, out=out, stop_after=1)
    d = json.load(open(out + ".partial"))
    k = next(iter(d["runs"]))
    d["runs"][k] = {"error": "MemoryError()"}
    json.dump(d, open(out + ".partial", "w"))
    doc = ev.evaluate(conf, ["T1"], quick=True, procs=2, out=out)
    assert "error" not in doc["runs"][k] and doc["runs"][k]["completion"]["reached"]


def test_dirty_watches_the_design_and_the_references(monkeypatch):
    """#168 (E's minor 2): the dirty check asks git about the code AND the design / reference files."""
    from cases import r0_eval as ev

    seen = []
    monkeypatch.setattr(ev, "_git", lambda *a: seen.append(a) or "")
    ev.metadata(config("r0"))
    status = [a for a in seen if a and a[0] == "status"]
    assert status and all(f in status[0] for f in ev.INPUT_FILES)


def test_the_environment_is_compared_and_the_command_is_relative(monkeypatch):
    """#168 (E's minor 2 and minor 1): another Python / NumPy / platform / device refuses; the recorded command has
    no absolute path (also for --out=... and paths that do not exist yet)."""
    import copy
    import sys

    from cases import r0_eval as ev

    conf = config("r0")
    meta = ev.metadata(conf)
    meta["implementation"]["dirty"] = False
    old = {"config": json.loads(json.dumps(conf)), "quick": False, "meta": copy.deepcopy(meta)}
    assert ev.resumable(old, conf, False, meta)
    for k in ("python", "numpy", "platform", "device"):
        m = copy.deepcopy(meta)
        m["environment"][k] = "other"
        assert not ev.resumable(old, conf, False, m), k
    monkeypatch.setattr(sys, "argv", ["/abs/tree/cases/r0_eval.py", "--out", "/abs/not/yet.json",
                                      "--out=/abs/x/y.json", "--config", "r0"])
    cmd = ev._command()
    assert cmd.startswith("python -m cases.r0_eval ") and " /abs" not in cmd and "=/abs" not in cmd


def test_the_final_json_path(tmp_path, monkeypatch):
    """#168 (E's minor 2, PR #235): with only the final JSON (no .partial, the usual state of a committed result):
    other rows' runs are carried on, its own runs are reused, an error run is run again, the previous verdicts and the
    rejudge history are kept; a change refuses and leaves the file as it is; --fresh moves it aside unchanged."""
    ev = _clean_git(monkeypatch)
    _fake_rows(ev, monkeypatch)
    conf = config("r0")
    out = str(tmp_path / "f.json")
    ev.evaluate(conf, ["T1"], quick=True, procs=2, out=out)
    os.remove(out + ".partial")
    ev.rejudge(out)                                      # a history entry
    d = json.load(open(out))
    assert len(d["history"]) == 1
    k_err = next(iter(d["runs"]))
    d["runs"][k_err] = {"error": "MemoryError()"}
    json.dump(d, open(out, "w"))
    doc = ev.evaluate(conf, ["T1", "T2"], quick=True, procs=2, out=out)
    assert doc["meta"]["resumed"]["from"] == "f.json" and doc["meta"]["resumed"]["runs"] == 1
    assert "error" not in doc["runs"][k_err]                         # run again
    assert set(d["runs"]) <= set(doc["runs"]) and "previous_rows" in doc["meta"]
    assert len(doc["history"]) == 2                                   # the rejudge history + the previous verdicts
    os.remove(out + ".partial")
    before = open(out, "rb").read()
    orig = ev.inputs_sha256
    monkeypatch.setattr(ev, "inputs_sha256", lambda: dict(orig(), **{"design/168_r0_tests.md": "changed"}))
    with pytest.raises(ev.ResumeRefused):
        ev.evaluate(conf, ["T2"], quick=True, procs=2, out=out)
    assert open(out, "rb").read() == before
    doc = ev.evaluate(conf, ["T2"], quick=True, procs=2, out=out, refused="aside")
    moved = [p for p in os.listdir(tmp_path) if p.startswith("f.json.refused-")]
    assert len(moved) == 1 and open(tmp_path / moved[0], "rb").read() == before
    assert doc["meta"]["refused_output_moved_to"] == moved[0] and "resumed" not in doc["meta"]


def test_the_recorded_command_has_no_outside_path(tmp_path, monkeypatch):
    """#168 (E's minor 1): an --out outside the tree is recorded by its file name only; the metadata carries it."""
    import sys

    from cases import r0_eval as ev

    outside = str(tmp_path / "deep" / "x.json")
    monkeypatch.setattr(sys, "argv", ["cases/r0_eval.py", "--out", outside, "--out=" + outside])
    cmd = ev._command()
    assert str(tmp_path) not in cmd and "x.json" in cmd and ".." not in cmd
    assert ev.metadata(config("r0"))["command"] == cmd


def test_the_minimum_coarse_density_configuration(monkeypatch):
    """#168 / #252: the configuration r0-min sets the solver's viscous coarse density to the minimum (every problem
    solved uses it), and R10 (1000, 1) with the interface in a cell's centre then converges (r0 diverges)."""
    import basilisk_cupy.linear.viscosity as lv
    from cases.r0_eval_judge import run_state

    used = []
    orig = lv.ViscosityProblem.__init__

    def init(self, *a, **k):
        orig(self, *a, **k)
        used.append(self.rho_coarsening)

    monkeypatch.setattr(lv.ViscosityProblem, "__init__", init)
    kw = dict(kind="poiseuille", n=16, ratio=(1000.0, 1.0), position="centre", tolerance=1e-10, mu1=1.0, drive="force")
    got = run_one(config("r0-min"), "layers", kw)
    assert used and set(used) == {"min"}
    assert "diverged" not in got and got["completion"]["reached"] and run_state({"k": got}, "k", True)[0] is None


# F's decision on #168: the large records are kept as .json.gz; every reader takes both forms
def test_json_and_json_gz_roundtrip(tmp_path):
    import gzip

    doc = {"a": [1.0, 2.5e-12], "b": {"c": "x"}}
    for name in ("r.json", "r.json.gz"):
        p = tmp_path / name
        E.dump_json(doc, str(p))
        assert E.load_json(str(p)) == doc
    with gzip.open(tmp_path / "r.json.gz", "rt") as fh:                 # a real gzip file
        assert json.load(fh) == doc


def test_rejudge_reads_and_writes_gz(tmp_path):
    from cases.r0_eval_judge import JUDGE_VERSION

    conf = E.config("r0")
    src = tmp_path / "g.json.gz"
    E.dump_json({"config": conf, "runs": {}, "rows": {"R5": {}}, "meta": {"judge_version": "2026-11-29g"}}, str(src))
    with pytest.raises(SystemExit):                                     # another judge version: never overwritten
        E.rejudge(str(src))
    out = tmp_path / "h.json.gz"
    E.rejudge(str(src), out=str(out))
    assert E.load_json(str(out))["meta"]["judge_version"] == JUDGE_VERSION
    assert E.load_json(str(src))["meta"]["judge_version"] == "2026-11-29g"


def test_compare_reads_gz(tmp_path, monkeypatch):
    import sys

    from cases import r0_264_compare as C

    conf = E.config("r0")
    for name, ver in (("g.json.gz", "2026-11-29g"), ("h.json", "2026-11-30h")):
        E.dump_json({"config": conf, "runs": {}, "rows": {"R5": {"measures": {}}, "R6": {"measures": {}}},
                     "meta": {"judge_version": ver, "implementation": {"commit": "x"}}}, str(tmp_path / name))
    monkeypatch.setattr(sys, "argv", ["x", str(tmp_path / "g.json.gz"), str(tmp_path / "h.json")])
    C.main()


def test_evaluate_writes_gz_and_resumes_from_it(tmp_path, monkeypatch):
    """C's important point on PR #318: ``--out x.json.gz`` writes a real gzip file, which is read back, resumed (an
    interruption, then a finished run) and extended again without being replaced by plain text."""
    import gzip

    ev = _clean_git(monkeypatch)
    conf = config("r0")
    out = str(tmp_path / "r.json.gz")
    with pytest.raises(KeyboardInterrupt):
        ev.evaluate(conf, ["R10"], quick=True, procs=2, out=out, stop_after=2)
    saved = ev.load_json(out + ".partial")["runs"]
    assert len(saved) >= 2
    doc = ev.evaluate(conf, ["R10"], quick=True, procs=2, out=out)
    assert doc["meta"]["resumed"]["runs"] == len(saved)
    with open(out, "rb") as fh:
        assert fh.read(2) == b"\x1f\x8b"                                  # gzip, not plain JSON
    with gzip.open(out, "rt") as fh:
        assert json.load(fh)["rows"] == ev.load_json(out)["rows"]
    again = ev.evaluate(conf, ["R10"], quick=True, procs=2, out=out)      # extend the finished .gz record
    assert again["meta"]["resumed"]["runs"] == len(doc["runs"])         # every run read back (none run again)
    with open(out, "rb") as fh:
        assert fh.read(2) == b"\x1f\x8b"
    assert ev.load_json(out)["runs"].keys() == doc["runs"].keys()


# #247 E's Major 1: design/168 1's divergence includes t = 0 (after start); judge version 2026-11-30i
A1_KEY = "A1|square|(1.0, 0.37)|0.5|0.0"
A1_KW = dict(name="square", ratio=1e3, U=(1.0, 0.37), n=32, cfl=0.5, steps=5, mu=(0.0, 0.0))


def test_r4_reads_the_divergence_at_t0(monkeypatch):
    """A fault injected right after start (h div u_f ~ 1e-2 on one face, removed by the first projection): R4 FAIL."""
    from basilisk_cupy.time import basilisk_centered as bcm

    orig = bcm.CenteredNS.start

    def start(self, *a, **k):
        r = orig(self, *a, **k)
        self.uf.components[0][5, 5] += 1e-2
        return r

    monkeypatch.setattr(bcm.CenteredNS, "start", start)
    got = run_one(config("r0"), "free_stream", A1_KW)
    mon = got["monitor"]
    assert mon["divergence_t0"] > 1e-3 and mon["divergence_max"] >= mon["divergence_t0"]
    m = E.j_r4(config("r0"), {A1_KEY: got}, False, [A1_KEY])["measures"][A1_KEY]
    assert m["status"] == "FAIL"


def test_r4_clean_run_records_t0_and_passes():
    got = run_one(config("r0"), "free_stream", A1_KW)
    assert got["monitor"]["divergence_t0"] <= 1e-8
    assert E.j_r4(config("r0"), {A1_KEY: got}, False, [A1_KEY])["measures"][A1_KEY]["status"] == "PASS"


def test_r4_an_older_record_without_t0_is_missing():
    """A record written before 2026-11-30i has no t = 0 value: R4 can not read it (MISSING, not PASS)."""
    got = run_one(config("r0"), "free_stream", A1_KW)
    del got["monitor"]["divergence_t0"]
    m = E.j_r4(config("r0"), {A1_KEY: got}, False, [A1_KEY])["measures"][A1_KEY]
    assert m["status"] == "MISSING" and "t = 0" in m["note"]


def test_r4_an_older_record_keeps_its_fail_and_invalid():
    """PR #325 C's important point: without t = 0 only a PASS is unknown; an older record over the level stays FAIL,
    one with an unconverged solve stays INVALID."""
    got = run_one(config("r0"), "free_stream", A1_KW)
    del got["monitor"]["divergence_t0"]
    over = copy.deepcopy(got)
    over["monitor"]["divergence_max"] = 1e-6
    assert E.j_r4(config("r0"), {A1_KEY: over}, False, [A1_KEY])["measures"][A1_KEY]["status"] == "FAIL"
    bad = copy.deepcopy(got)
    bad["solves"]["pressure"]["unconverged"] = 1
    assert E.j_r4(config("r0"), {A1_KEY: bad}, False, [A1_KEY])["measures"][A1_KEY]["status"] == "INVALID"
