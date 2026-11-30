"""#178 design/178 14.3: the scan's placements, the axis control and the place of the growth (no solver run)."""

import numpy as np
import pytest

from cases import r0_178_scan as Sc
from cases.r0_178_p import axis_fixed_x, where_growth

pytestmark = pytest.mark.xdist_group("r0_178_scan")


def test_the_stages_numbers():
    assert [len(Sc.placements(s)) for s in (1, 2, 3, 4, 5)] == [16, 18, 8, 8, 4]
    assert [len(Sc.jobs(s)) for s in (1, 2, 3, 4, 5)] == [64, 72, 32, 16, 8]
    p1 = Sc.placements(1)
    assert (45.0, 32, 0.0, 0, 0.0, Sc.FORMS4) not in p1                    # m = s = 0: through the corner
    assert {(n, m) for _, n, _, m, _, _ in p1} == {(32, 0), (32, 3), (32, 6), (64, 0), (64, 3), (64, 10)}


def test_the_axis_control_is_restored_and_stops_the_tie():
    import importlib

    H = importlib.import_module("basilisk_cupy.interface.heights")
    tp = importlib.import_module("basilisk_cupy.interface.two_phase")
    orig = H.position
    with axis_fixed_x() as pos:
        assert H.position is pos and tp.position is pos and pos is not orig
    assert H.position is orig and tp.position is orig
    k = Sc.static_k(45.0, 32, 3.25)
    assert k["library"] > 0.5 and k["axis_x"] < 1e-3                       # design/178 14.2 (and the audit's)


def test_where_growth_regions():
    n = 32
    f = np.zeros((n, n))
    f[10, 10] = 0.5                                                       # one mixed cell
    sp = np.zeros((n, n))
    sp[0, 0] = 1.0                                                        # corner square (side 2 cells)
    sp[16, 0] = 1.0                                                       # near the wall point (16, -0.5)
    sp[12, 12] = 1.0                                                      # 2 cells from the mixed cell: the band
    sp[25, 25] = 1.0
    w = where_growth(sp, f, [(16.0, -0.5)], corner=2.0, near=2.0)
    assert w["share"] == pytest.approx({"corner": 0.25, "wall_point": 0.25, "interface": 0.25, "other": 0.25})


# E's review of PR #296 (M1: an incomplete scan never gets a row; minors 1-3)
def _doc():
    import json
    import os

    path = os.path.join("docs", "figures", "r0_178_scan_1.json")
    if not os.path.exists(path):
        pytest.skip("the stage 1 record is not in this tree")
    return json.load(open(path))


def test_the_complete_stage_1_is_read_as_recorded():
    from cases.r0_178_scan_read import read

    res = read(1, _doc())
    assert res["complete"] and all(v[0].startswith("not in the table") for q in ("question1", "question2")
                                   for v in res[q].values())


def test_an_incomplete_scan_gets_no_row():
    import random

    from cases.r0_178_scan_read import read

    doc = _doc()
    keys = sorted(doc["jobs"])
    rng = random.Random(0)
    for trial in range(20):                      # any one job missing, or errored: its combinations get no row
        k = rng.choice(keys)
        part = dict(doc, jobs={a: b for a, b in doc["jobs"].items() if a != k})
        res = read(1, part)
        assert not res["complete"] and k in res["missing"]
        hit = [v[0] for q in ("question1", "question2") for name, v in res[q].items()]
        assert any(h.startswith("incomplete") for h in hit)
        err = dict(doc, jobs=dict(doc["jobs"], **{k: dict(doc["jobs"][k], error="x")}))
        assert k in read(1, err)["errored"]
    full = read(1, doc)
    for trial in range(30):                      # E's example: random subsets (15 dropped, or 1 dropped)
        drop = set(rng.sample(keys, rng.choice((1, 15))))
        res = read(1, dict(doc, jobs={a: b for a, b in doc["jobs"].items() if a not in drop}))
        for q in ("question1", "question2"):
            for name, (row, vals) in res[q].items():
                n = int(name.split()[0][2:])
                forms = name.split()[1].split("/")
                touched = [k for k in drop if "|n=%d|" % n in k and any(k.endswith("|form=" + f) for f in forms)]
                if touched:
                    assert row.startswith("incomplete"), (name, row)
                else:
                    assert row == full[q][name][0], (name, row)


def test_only_stage_1_is_read():
    from cases.r0_178_scan_read import read

    with pytest.raises(SystemExit):
        read(2, {"jobs": {}})


def test_a_blow_up_is_a_divergence():
    from cases.r0_178_scan import _sub
    from cases.r0_eval_seeded import Probe

    p = Probe(0.0)
    p.t, p.q = [1.0], {"speed": [1.0], "component": [1.0]}
    out = _sub({"failed": "blow-up", "solves": {}}, p, (0.0, 20.0), ["speed", "component"])
    assert out["diverged"] and out["diverged"][0]["reason"] == "blow-up"


# E's review of 75562cb (M1: only a blow-up / the step limit is a divergence; a program error is never "grows")
@pytest.mark.parametrize("failed, diverged", [("blow-up", True),
                                              ("RuntimeError('step limit: the time step collapsed at t = 3')", True),
                                              ("MemoryError()", False), ("ValueError('x')", False)])
def test_only_the_solvers_own_stops_are_divergences(failed, diverged):
    from cases.r0_178_scan import _sub
    from cases.r0_eval_seeded import Probe

    p = Probe(0.0)
    p.t, p.q = [1.0], {"speed": [1.0], "component": [1.0]}
    out = _sub({"failed": failed, "solves": {}}, p, (0.0, 20.0), ["speed", "component"])
    assert bool(out.get("diverged")) == diverged and bool(out.get("error")) == (not diverged)


def test_a_program_error_inside_a_job_makes_its_combination_incomplete():
    import copy

    from cases.r0_178_scan_read import job_class, read

    doc = _doc()
    k = next(x for x in doc["jobs"] if x.endswith("|form=P2") and "|n=32|" in x and "offset_cells=3.0|" in x)
    bad = copy.deepcopy(doc)
    bad["jobs"][k]["attempts"][-1]["S1"]["error"] = "MemoryError()"
    res = read(1, bad)
    assert k in res["errored"] and res["question1"]["N=32 P2/P2x"][0].startswith("incomplete")
    assert job_class(bad["jobs"][k])[0] != "grows"


def test_a_record_that_is_not_its_keys_job_or_empty():
    import copy

    from cases.r0_178_scan_read import read

    doc = _doc()
    ks = sorted(doc["jobs"])
    bad = copy.deepcopy(doc)
    bad["jobs"][ks[0]] = copy.deepcopy(doc["jobs"][ks[1]])           # another job's record under this key
    assert ks[0] in read(1, bad)["errored"]
    bad = copy.deepcopy(doc)
    bad["jobs"][ks[0]] = {}
    assert ks[0] in read(1, bad)["errored"]


def test_resume_needs_clean_trees_and_a_commit():
    from cases.r0_178_scan import resumable

    m = {"commit": "a", "dirty": False, "judge_version": "g", "python": "3", "numpy": "2"}
    assert resumable(dict(m), m)
    assert not resumable(dict(m, dirty=True), m)                     # made in a dirty tree
    assert not resumable(dict(m), dict(m, dirty=True))
    assert not resumable(dict(m, commit=""), dict(m, commit=""))     # outside git
    assert not resumable(None, m) and not resumable(dict(m, commit="b"), m)


# E's minor on PR #296 (1504cfe): an error inside a job runs it again; design/178 15.5's stage 2'
def test_needs_run():
    import copy

    from cases.r0_178_scan import jobs, key, needs_run

    doc = _doc()
    k, rec = next(iter(doc["jobs"].items()))
    j = next(x for x in jobs(1) if key(x) == k)
    assert not needs_run(rec, j)
    assert needs_run(None, j) and needs_run({}, j) and needs_run(dict(rec, error="x"), j)
    bad = copy.deepcopy(rec)
    bad["U"]["error"] = "MemoryError()"
    assert needs_run(bad, j)
    bad = copy.deepcopy(rec)
    bad["attempts"][0]["S1"]["error"] = "x"
    assert needs_run(bad, j)
    other = next(x for x in jobs(1) if key(x) != k)
    assert needs_run(rec, other)                                      # another job's record under this key


def test_stage_2p_jobs():
    from collections import Counter

    from cases.r0_178_scan import jobs, key

    J = jobs("2p")
    assert len(J) == 36 and len({key(j) for j in J}) == 36
    assert Counter(j["group"] for j in J) == {"a": 10, "b": 6, "c": 3, "d": 3, "e": 2, "f": 1, "g": 4, "h": 7}
    f = [j for j in J if j["group"] == "f"][0]
    assert f["dt_scale"] == 0.5 and f["form"] == "P0x" and f["offset_cells"] == 6.25 and key(f).endswith("0.5")
    assert {j["form"] for j in J if j["group"] in ("d", "e")} == {"P0xg", "P0g"}


# design/178 15.5: the reading of stage 2' (cases.r0_178_scan2p_read)
def test_stage_2p_hit_rules():
    from cases.r0_178_scan2p_read import hit
    from cases.r0_178_scan_read import GROWS, NOT, UNDEC

    assert hit(GROWS, (0.1, 0.4), GROWS, 0.2) and not hit(GROWS, (0.1, 0.4), GROWS, 0.5)
    assert not hit(GROWS, (0.1, 0.4), NOT, 0.2) and hit(NOT, None, NOT, None) and not hit(NOT, None, GROWS, 0.1)
    assert hit(GROWS, None, UNDEC, 0.2) is None
    assert hit(GROWS, (0.08, 0.34), GROWS, 0.18, extra=False) is False


def test_stage_2p_reading_and_incomplete():
    import copy
    import json
    import os

    from cases.r0_178_scan2p_read import read

    path = os.path.join("docs", "figures", "r0_178_scan_2p.json")
    if not os.path.exists(path):
        pytest.skip("the stage 2' record is not in this tree")
    doc = json.load(open(path))
    s1 = _doc()
    res = read(doc, s1)
    assert res["complete"] and res["R1_3"].startswith("(R-3)") and res["R4_5"].startswith("(R-4)")
    assert sum(v["hit"] is True for v in res["predictions"].values()) == 16
    k = next(x for x in doc["jobs"] if "offset_cells=6.75|form=P0x" in x)
    part = copy.deepcopy(doc)
    del part["jobs"][k]
    res = read(part, s1)
    assert not res["complete"] and res["R1_3"].startswith("incomplete") and res["R4_5"].startswith("incomplete")


# E's review of PR #303: a record with a run / field missing is incomplete (no row) and runs again
@pytest.mark.parametrize("breaks", ["attempts empty", "U probe", "S1 solves", "seeded mark", "S1 absent", "U absent"])
def test_a_broken_job_is_incomplete_and_runs_again(breaks):
    import copy
    import json
    import os

    from cases.r0_178_scan import jobs, key, needs_run
    from cases.r0_178_scan2p_read import read

    path = os.path.join("docs", "figures", "r0_178_scan_2p.json")
    if not os.path.exists(path):
        pytest.skip("the stage 2' record is not in this tree")
    doc = json.load(open(path))
    k = next(x for x in doc["jobs"] if "offset_cells=6.98|form=P0x" in x)
    bad = copy.deepcopy(doc)
    rec = bad["jobs"][k]
    if breaks == "attempts empty":
        rec["attempts"] = []
    elif breaks == "U probe":
        del rec["U"]["probe"]
    elif breaks == "S1 solves":
        del rec["attempts"][-1]["S1"]["solves"]
    elif breaks == "seeded mark":
        del rec["seeded"]
    elif breaks == "S1 absent":
        del rec["attempts"][-1]["S1"]
    else:
        del rec["U"]
    res = read(bad, _doc())
    assert k in res["errored"] and res["R1_3"].startswith("incomplete"), breaks
    j = next(x for x in jobs("2p") if key(x) == k)
    assert needs_run(rec, j)


def test_stage_2p_without_stage_1_is_incomplete_not_a_miss():
    import json
    import os

    from cases.r0_178_scan2p_read import read

    path = os.path.join("docs", "figures", "r0_178_scan_2p.json")
    if not os.path.exists(path):
        pytest.skip("the stage 2' record is not in this tree")
    res = read(json.load(open(path)), None)
    f = [v for k, v in res["predictions"].items() if "'f'" in k][0]
    assert f["result"] == "incomplete" and res["R1_3"].startswith("incomplete")


def test_stage_2p_a_missing_sigma_is_incomplete_not_a_miss():
    import copy
    import json
    import os

    from cases.r0_178_scan2p_read import read

    path = os.path.join("docs", "figures", "r0_178_scan_2p.json")
    if not os.path.exists(path):
        pytest.skip("the stage 2' record is not in this tree")
    doc = json.load(open(path))
    k = next(x for x in doc["jobs"] if "offset_cells=6.02|form=P0x" in x)
    bad = copy.deepcopy(doc)
    bad["jobs"][k]["attempts"][-1]["S1"]["sigma"] = None
    res = read(bad, _doc())
    p = [v for kk, v in res["predictions"].items() if "6.02, 'P0x'" in kk][0]
    assert p["result"] == "incomplete" and "hit" not in p and res["R1_3"].startswith("incomplete")
