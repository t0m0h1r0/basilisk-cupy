"""#180 G2a N = 128: the fixed branch (B 15:31, corrected by F その 36: (a) is not 成立) is exhaustive and in the stated
order (every combination of the region classes and the tool rows gets exactly one of the branches), one example per
branch; and T0 reads #499's N = 64 records (no dossier) as not reusable."""

import itertools

from prototypes.mac_v3 import v5c_t2_n128 as M

CLASSES = ["(0)", "(a)", "残る", "定まらない", "床より小さい", "確かめられない（門）", "領域が小さい"]
BRANCHES = {"G-i", "G-ii0", "G-iia", "G-iii", "G-iv"}


def test_every_combination_has_one_branch():
    seen = set()
    for combo in itertools.product(CLASSES, repeat=3):
        for tools in (True, False):
            b, word = M.branch(dict(zip(M.REGIONS, combo)), tools)
            assert b in BRANCHES and word
            seen.add(b)
            if not tools or any(w in ("定まらない", "確かめられない（門）", "領域が小さい") for w in combo):
                assert b == "G-i"
            if b in ("G-ii0", "G-iia"):
                assert "成立" not in word or "成立とは書かない" in word
    assert seen == BRANCHES


def test_examples():
    r = lambda h, l, b: dict(zip(M.REGIONS, (h, l, b)))           # noqa: E731
    assert M.branch(r("(0)", "(0)", "(0)"), True)[0] == "G-ii0"
    assert M.branch(r("(0)", "床より小さい", "(0)"), True)[0] == "G-ii0"
    assert M.branch(r("(a)", "(0)", "(a)"), True)[0] == "G-iia"
    assert "成立とは書かない" in M.branch(r("(a)", "(a)", "(a)"), True)[1]
    assert M.branch(r("床より小さい", "床より小さい", "床より小さい"), True)[0] == "G-iv"
    assert M.branch(r("(a)", "残る", "床より小さい"), True)[0] == "G-iii"
    assert M.branch(r("残る", "残る", "(0)"), True)[0] == "G-iv"
    assert M.branch(r("(0)", "(0)", "(0)"), False)[0] == "G-i"
    assert M.branch(r("(0)", "定まらない", "(0)"), True)[0] == "G-i"


def test_rclass():
    assert M.rclass({"word": "(a) hΔt 型"}) == "(a)" and M.rclass({"word": "(0) 無い"}) == "(0)"
    assert M.rclass({"word": "(b) Δt 型"}) == "残る" and M.rclass({"word": "(c) 係数が増える"}) == "残る"
    assert M.rclass({"word": "INVALID（身上書の不一致）"}) == "確かめられない（門）"
    assert M.rclass({"word": "定まらない（…）", "coarse": "NOISE", "fine": "NOISE"}) == "床より小さい"
    assert M.rclass({"word": "定まらない（…）", "coarse": "LINEAR", "fine": "NOISE"}) == "定まらない"


def test_t0_old_records_without_dossier_are_not_reused(tmp_path):
    import json
    import numpy as np
    from prototypes.mac_v3 import v5b_run as R
    for k in range(4):
        r = ("T2", "P1c", "-", M.NS[0], k, 1e-10)
        np.savez(tmp_path / (R._name(r) + ".npz"), f=np.zeros((2, 2)), u=np.zeros((2, 2)), v=np.zeros((2, 2)),
                 status="DONE", t_end_error=0.0, steps=148 * 2 ** k, time_record=json.dumps({"steps": 148 * 2 ** k}))
    ok, c = M.reuse_old_64(str(tmp_path), 0.5747126436781609)
    assert not ok and c["status"] == "確かめられない"


# ---- E on #511: plans(T) with the complete dt column, and read() end to end on synthetic records ----------------
T2 = 0.5747126436781609


def _dossier(n, k, tol=1e-10, **over):
    from prototypes import dossier as DS
    steps = 148 * 2 ** k
    d = DS.make({"steps": steps, "dt": T2 / steps, "t0": 0.0, "measure_steps": [steps // 4, steps // 2]},
                {"case": "Y5", "N": n, "rho": [1.0, 0.001], "uniform_mu": True, "tol": tol, "ratio": None},
                {"integrator": "S1V3", "form": "P1c", "carry": "KA", "advect": True, "code": "abc"},
                {"unconverged": 0, "status": "DONE", "finite": True, "warnings": 0})
    for path, v in over.items():
        part, key = path.split("__")
        d[part][key] = v
    return d


def test_plans_use_the_complete_dt_column():
    from prototypes import dossier as DS
    plan = M.plans(T2)[0]
    tg = {"t_end": T2, "t_measure": [T2 / 4, T2 / 2]}
    assert DS.check_dossier([_dossier(64, k) for k in range(4)], tg, plan)["status"] == "OK"
    assert DS.check_dossier([_dossier(64, k) for k in (0, 1, 3)], tg, plan)["status"] == "INVALID"           # one missing
    assert DS.check_dossier([_dossier(64, k) for k in (0, 1, 1, 2, 3)], tg, plan)["status"] == "INVALID"     # one twice
    assert DS.check_dossier([_dossier(64, k, scheme__form="P1b") for k in range(4)], tg, plan)["status"] == "INVALID"


def _write(d, n, k, tol, q_scale, dossier):
    import json
    import numpy as np
    from prototypes.mac_v3 import v5b_run as R
    r = ("T2", "P1c", "-", n, k, tol)
    rng = np.random.default_rng(1)
    base = rng.standard_normal((n, n))
    dt = T2 / (148 * 2 ** k)
    u = base + q_scale * dt + (1e-15 if tol < 1e-10 else 0.0)               # q(dt) = base + a dt, a = q_scale
    np.savez(os.path.join(d, R._name(r) + ".npz"), f=np.zeros((n, n)), u=u, v=np.zeros((n, n)), status="DONE",
             t_end_error=0.0, steps=148 * 2 ** k,
             time_record=json.dumps({"steps": 148 * 2 ** k, "dt": dt, "t0": 0.0, "t_measure_target": [T2 / 4, T2 / 2]}),
             dossier=json.dumps(dossier))


import os  # noqa: E402


def _records(tmp_path, a_coarse, a_fine, fine_over=None):
    os.makedirs(str(tmp_path), exist_ok=True)
    d = str(tmp_path)
    for n, a in ((64, a_coarse), (128, a_fine)):
        for k in range(4):
            _write(d, n, k, 1e-10, a, _dossier(n, k, **(fine_over or {}) if n == 128 and k == 2 else {}))
        _write(d, n, 3, 1e-11, a, _dossier(n, 3, tol=1e-11))
    return d


def _regions(n, f):
    import numpy as np
    m = n * n * 2
    idx = np.arange(m)
    return {"重い相の内部": idx % 3 == 0, "軽い相の内部": idx % 3 == 1, "帯": idx % 3 == 2}


def test_read_end_to_end(tmp_path, monkeypatch):
    """(a) hΔt: the dt coefficient halves with h (a(64) = 2 a(128)) -> every region (a), (i) 時間 1 次 on both grids,
    the branch G-iia; the same with the coefficient equal on both grids -> (b) everywhere -> G-iv; a fine run with
    another scheme -> the gate refuses (G-i); the floor run with another scheme -> T4 fails (G-i)."""
    monkeypatch.setattr(M.R, "_regions", _regions)
    r = M.read(_records(tmp_path / "a", 1.0, 0.5), str(tmp_path / "a"), "rerun")
    assert r["tool"]["T1"]["ok"] and r["tool"]["T2"]["ok"] and r["tool"]["T4"]["ok"]
    assert all(v["ii_class"] == "(a)" and v["i_time_order"] == {"64": "時間 1 次", "128": "時間 1 次"}
               for v in r["T2"]["regions"].values()), r["T2"]["regions"]
    assert r["branch"][0] == "G-iia" and "成立とは書かない" in r["branch"][1]
    r = M.read(_records(tmp_path / "b", 1.0, 1.0), str(tmp_path / "b"), "rerun")
    assert all(v["ii_class"] == "残る" for v in r["T2"]["regions"].values()) and r["branch"][0] == "G-iv"
    r = M.read(_records(tmp_path / "c", 1.0, 0.5, {"scheme__form": "P1b"}), str(tmp_path / "c"), "rerun")
    assert r["branch"][0] == "G-i" and all(v["ii_class"] == "確かめられない（門）" for v in r["T2"]["regions"].values())
    d = _records(tmp_path / "e", 1.0, 0.5)
    _write(d, 128, 3, 1e-11, 0.5, _dossier(128, 3, tol=1e-11, scheme__form="P1b"))
    r = M.read(d, d, "rerun")
    assert not r["tool"]["T4"]["ok"] and r["branch"][0] == "G-i"


def test_floor_gate_refuses_another_dt_or_grid(tmp_path, monkeypatch):
    """E on #511: the floor plan lets only tol differ -- a floor run of another dt (k = 2) or another N is refused."""
    monkeypatch.setattr(M.R, "_regions", _regions)
    for tag, dos in (("dt", _dossier(128, 2, tol=1e-11)), ("N", _dossier(64, 3, tol=1e-11))):
        d = _records(tmp_path / tag, 1.0, 0.5)
        _write(d, 128, 3, 1e-11, 0.5, dos)
        r = M.read(d, d, "rerun")
        assert not r["tool"]["T4"]["ok"] and r["branch"][0] == "G-i", tag


def test_reproduction_row_enters_the_branch(tmp_path, monkeypatch):
    """E on #511: a rerun N = 64 that differs from #499's records (T2 false) stops the reading (G-i)."""
    import numpy as np
    from prototypes.mac_v3 import v5b_run as R
    monkeypatch.setattr(M.R, "_regions", _regions)
    d = _records(tmp_path / "new", 1.0, 0.5)
    old = _records(tmp_path / "old", 1.0, 0.5)
    p = os.path.join(old, R._name(("T2", "P1c", "-", 64, 1, 1e-10)) + ".npz")
    z = dict(np.load(p))
    z["u"] = z["u"] + 1e-6
    np.savez(p, **z)
    r = M.read(d, old, "rerun")
    assert not r["tool"]["T2"]["ok"] and r["branch"][0] == "G-i"
    assert M.read(d, d, "rerun")["branch"][0] == "G-iia"
