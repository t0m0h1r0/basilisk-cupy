"""#180 G2a N = 128: the fixed branch of B's reading is exhaustive and in the stated order (every combination of the
region words and the tool rows gets exactly one of G-i..G-iv), with one example per branch."""

import itertools

from prototypes.mac_v3 import v5c_t2_n128 as M

WORDS = ["無い", "残る", "定まらない", "床より小さい", "確かめられない（門）", "領域が小さい"]


def test_every_combination_has_one_branch():
    seen = set()
    for combo in itertools.product(WORDS, repeat=3):
        for tools in (True, False):
            b, word = M.branch(dict(zip(M.REGIONS, combo)), tools)
            assert b in ("G-i", "G-ii", "G-iii", "G-iv") and word
            seen.add(b)
            if not tools or any(w in ("定まらない", "確かめられない（門）", "領域が小さい") for w in combo):
                assert b == "G-i"
    assert seen == {"G-i", "G-ii", "G-iii", "G-iv"}


def test_examples():
    r = lambda h, l, b: dict(zip(M.REGIONS, (h, l, b)))           # noqa: E731
    assert M.branch(r("無い", "無い", "無い"), True)[0] == "G-ii"
    assert M.branch(r("無い", "床より小さい", "無い"), True)[0] == "G-ii"
    assert M.branch(r("床より小さい", "床より小さい", "床より小さい"), True)[0] == "G-iv"      # no region read: outside B's split
    assert M.branch(r("無い", "残る", "床より小さい"), True)[0] == "G-iii"
    assert M.branch(r("残る", "残る", "無い"), True)[0] == "G-iv"
    assert M.branch(r("無い", "無い", "無い"), False)[0] == "G-i"
    assert M.branch(r("無い", "定まらない", "無い"), True)[0] == "G-i"
