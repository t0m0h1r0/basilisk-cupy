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
    p = tmp_path / "s2_body_float64_r10.json"
    mtrun.job("s2", "body", str(p), rs=(10,))
    out, table, words = mtread.read("s2", "float64", str(tmp_path))
    assert out["time_alignment"] == {"OK": 4} and len(words) == 8
    rec = json.load(open(p)); rec["files_sha256"]["s2.py"] = "0" * 64; json.dump(rec, open(p, "w"))
    with pytest.raises(SystemExit):
        mtread.read("s2", "float64", str(tmp_path))
