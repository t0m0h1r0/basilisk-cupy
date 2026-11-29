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
