"""#640 stage 2b base: the model-independent runner (mtrun) and reader (mtread) on the stage-2 model."""
import json
import os

import numpy as np
import pytest

pytest.importorskip("scipy")
from prototypes.transport1d import mtrun, mtread, s2_run  # noqa: E402


def test_mouth_of_registered_models():
    for name in mtrun.MODELS:
        assert mtrun.check_model(name) == []


def test_mtrun_matches_the_stage2_runner():
    """the same configuration through mtrun and through s2_run gives the same errors (the runner adds nothing)."""
    a = mtrun.one_run("s2", 32, 1000, (0.37, 0.62), times=(0.125,))
    b = s2_run.one_run(32, 1000, (0.37, 0.62), times=(0.125,))
    assert a["measure"][-1]["norms"] == b["measure"][-1]["norms"]
    assert a["time_alignment"] == "OK" and a["stats"]["steps"] == b["stats"]["steps"]


def test_invariant_drifts_taken_in_longdouble():
    """B 2b-3: the drifts are taken in the model's number type (longdouble: below the float64 floor of ~1e-16)."""
    x = mtrun.one_run("s2", 32, 10, (0.37, 0.62), times=(0.125,), dtype=np.longdouble)
    m = x["measure"][-1]
    assert abs(m["d_mass"]) < 1e-17 and abs(m["d_momentum"]) < 1e-17


def test_reader_on_small_records(tmp_path, monkeypatch):
    """mtread reads mtrun's record format (a reduced grid set) and refuses records of other code."""
    monkeypatch.setattr(mtrun, "NS", (32, 64, 128, 256))
    monkeypatch.setattr(mtread, "NS", [32, 64, 128, 256])
    monkeypatch.setattr(mtrun, "TIMES", (0.125,))
    monkeypatch.setattr(mtread, "TS", [0.125])
    monkeypatch.setattr(mtrun, "PHASES", ((0.37, 0.62),))
    monkeypatch.setattr(mtread, "PH", [(0.37, 0.62)])
    monkeypatch.setattr(mtread, "RS", [10])
    monkeypatch.setattr(mtrun, "DT_NS", (32, 64))
    monkeypatch.setattr(mtread, "DT_NS", [32, 64])
    p = tmp_path / "s2_body_float64_r10.json"
    mtrun.job("s2", "body", str(p), rs=(10,))
    out, table, words = mtread.read("s2", "float64", str(tmp_path))
    assert out["time_alignment"] == {"OK": 4} and len(words) == 8
    rec = json.load(open(p)); rec["files_sha256"]["s2.py"] = "0" * 64; json.dump(rec, open(p, "w"))
    with pytest.raises(SystemExit):
        mtread.read("s2", "float64", str(tmp_path))


def _small(monkeypatch):
    monkeypatch.setattr(mtrun, "NS", (32, 64, 128, 256))
    monkeypatch.setattr(mtread, "NS", [32, 64, 128, 256])
    monkeypatch.setattr(mtrun, "TIMES", (0.125,))
    monkeypatch.setattr(mtread, "TS", [0.125])
    monkeypatch.setattr(mtrun, "PHASES", ((0.37, 0.62),))
    monkeypatch.setattr(mtread, "PH", [(0.37, 0.62)])
    monkeypatch.setattr(mtread, "RS", [10])


def test_time_gate_used_by_the_reader(tmp_path, monkeypatch):
    """E 7737628559: a run whose time gate is not OK makes its quantities unreadable (the reason names the gate)."""
    _small(monkeypatch)
    p = tmp_path / "s2_body_float64_r10.json"
    mtrun.job("s2", "body", str(p), rs=(10,))
    rec = json.load(open(p)); rec["runs"][-1]["time_alignment"] = "INVALID"; json.dump(rec, open(p, "w"))
    out, table, words = mtread.read("s2", "float64", str(tmp_path))
    assert all(w == "読めない" for w in words.values())
    assert all("時刻の門" in t["why"] for t in table.values())


def test_dt_check_reports_a_change(tmp_path, monkeypatch):
    """E 7737628559: a synthetic dtcheck record whose dt run differs by 5 % from the dt/2 run is reported (> 0.01)."""
    _small(monkeypatch)
    mtrun.job("s2", "body", str(tmp_path / "s2_body_float64_r10.json"), rs=(10,))
    p = tmp_path / "s2_dtcheck_float64_r10.json"
    mtrun.job("s2", "dtcheck", str(p), rs=(10,))
    rec = json.load(open(p))
    for x in rec["runs"]:
        if abs(x["c1"] - 0.05) < 1e-12:                        # the dt (factor 1) run: every error x 1.05
            for m in x["measure"]:
                for reg in m["norms"].values():
                    for k in list(reg):
                        if isinstance(reg[k], float):
                            reg[k] *= 1.05
    json.dump(rec, open(p, "w"))
    out, _, _ = mtread.read("s2", "float64", str(tmp_path))
    assert 0.04 < out["dt_check"]["max_rel_change_halving"] < 0.05


def test_all_zero_drifts_stop_the_reader(tmp_path, monkeypatch):
    _small(monkeypatch)
    p = tmp_path / "s2_body_float64_r10.json"
    mtrun.job("s2", "body", str(p), rs=(10,))
    rec = json.load(open(p))
    for x in rec["runs"]:
        for m in x["measure"]:
            m["d_mass"] = m["d_momentum"] = m["d_energy"] = 0.0
    json.dump(rec, open(p, "w"))
    with pytest.raises(SystemExit):
        mtread.read("s2", "float64", str(tmp_path))


def test_compare_same_model_is_one(tmp_path, monkeypatch):
    _small(monkeypatch)
    mtrun.job("s2", "body", str(tmp_path / "s2_body_float64_r10.json"), rs=(10,))
    rows = mtread.compare("s2", "float64", "s2", "float64", str(tmp_path))
    assert rows and all(v["e_last_ratio_b_over_a"] == 1.0 and v["word_a"] == v["word_b"] for v in rows.values())


def test_crossing_records_fn_jump_and_location():
    """stage 2: the reconstructed function does not jump at a crossing (0 by construction, measured); the L-inf
    location and the scaled mass condition number are recorded."""
    x = mtrun.one_run("s2", 32, 1000, (0.37, 0.62), times=(0.125,), ops=True)
    assert x["cross"]["n"] > 0 and x["cross"]["fn_jump_max"] < 1e-12
    w = x["measure"][-1]["linf_where"]
    assert w["dist_cells"] is not None and 0.0 <= w["share_sq_near4"] <= 1.0
    assert x["ops"]["after"]["cond_mass_scaled"] > 1 and x["ndof"] == 34


def test_compare_direction(tmp_path, monkeypatch):
    """E 7738198297 (minor): compare returns e_b / e_a (not e_a / e_b): a synthetic model "s2x" whose records are the
    s2 records with every error doubled gives 2 against s2."""
    _small(monkeypatch)
    pa = tmp_path / "s2_body_float64_r10.json"
    mtrun.job("s2", "body", str(pa), rs=(10,))
    rec = json.load(open(pa))
    rec["model"] = "s2x"
    for x in rec["runs"]:
        for m in x["measure"]:
            for reg in m["norms"].values():
                for k in list(reg):
                    if isinstance(reg[k], float):
                        reg[k] *= 2.0
    json.dump(rec, open(tmp_path / "s2x_body_float64_r10.json", "w"))
    monkeypatch.setitem(mtrun.MODELS, "s2x", mtrun.MODELS["s2"])
    rows = mtread.compare("s2", "float64", "s2x", "float64", str(tmp_path))
    assert rows and all(abs(v["e_last_ratio_b_over_a"] - 2.0) < 1e-12 for v in rows.values())
    back = mtread.compare("s2x", "float64", "s2", "float64", str(tmp_path))      # a and b exchanged: 1/2
    assert all(abs(v["e_last_ratio_b_over_a"] - 0.5) < 1e-12 for v in back.values())
    assert all(v["o2_a"] == v["o2_b"] and v["word_a"] == v["word_b"] for v in rows.values())  # each side's own reading
