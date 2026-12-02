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
