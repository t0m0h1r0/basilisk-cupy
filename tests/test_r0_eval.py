"""#168 (design/168 section 7): the entry point's --quick values against the recorded ones
(docs/figures/r0_eval_<config>_quick.json, the values before the R0 changes; no verdict)."""

import json
import os

import pytest

from cases.r0_eval import config, run_one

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
