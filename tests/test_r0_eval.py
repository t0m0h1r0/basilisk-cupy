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
    kw = dict(kind="poiseuille", n=16, ratio=(1000.0, 1.0), tolerance=1e-10, mu1=1.0, drive="force")
    got = run_one(config("r0"), "layers", dict(kw, position="centre"))
    assert got["diverged"][0]["step"] <= 3
    assert ("speed" if cap is None else "mgu") in got["diverged"][0]["reason"]
    assert got["completion"]["reached"] is False
    assert run_state({"k": got}, "k")[0] == FAIL
    assert run_state({"k": got}, "k", divergence_is_fail=False)[0] == FAIL
    ok = run_one(config("r0"), "layers", dict(kw, position="face"))
    assert "diverged" not in ok and ok["completion"]["reached"] and run_state({"k": ok}, "k")[0] is None
