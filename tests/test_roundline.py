"""#145 B 7480842399 6: prototypes/roundline -- the roundoff lines only through the common function, and the check
before a run."""

import numpy as np
import pytest

from prototypes import roundline as RL


def test_forms_are_the_sources():
    eps = np.finfo(float).eps
    assert RL.Line("matrix", ratio=10.0, n=32).value == 1e-9                     # the floor
    assert RL.Line("matrix", ratio=1e6, n=32).value == pytest.approx(100 * 1e6 * 128 * eps)
    assert RL.Line("steps", nsteps=64).value == 1e-12                           # the short runs' line
    assert RL.Line("steps", nsteps=4096).value == pytest.approx(100 * 1.3e-16 * 4096)
    assert RL.PRE_FRACTION == 0.1 and RL.FORMS == ("matrix", "steps")


def test_bare_numbers_are_refused():
    with pytest.raises(TypeError):
        RL.ok(1e-12, 1e-13)
    with pytest.raises(TypeError):
        RL.precheck({"x": (1e-12, 1e-13)})
    with pytest.raises(ValueError):
        RL.Line("custom", value=1e-12)
    with pytest.raises(ValueError):
        RL.Line("matrix", ratio=0.5, n=32)
    with pytest.raises(ValueError):
        RL.Line("steps", nsteps=0)


def test_ok_and_precheck():
    L = RL.Line("matrix", ratio=1e6, n=32)
    assert RL.ok(L, 0.5 * L.value) and not RL.ok(L, 1.1 * L.value)
    good, t = RL.precheck({"uniform": (L, 0.009 * L.value), "norm": (L, 1e-12)})
    assert good and t["uniform"]["ratio"] == pytest.approx(0.009) and t["uniform"]["line"]["form"] == "matrix"
    good, t = RL.precheck({"uniform": (L, 0.11 * L.value)})
    assert not good                                       # above 1/10 of the line: the run does not start
    good, _ = RL.precheck({"uniform": (L, 0.2 * L.value)}, fraction=0.3)
    assert good


def test_the_two_errors_this_prevents():
    """With the values in the records: #589's uniform-field row (3e-8 at ratio 1e6, N = 32) is 0.01 of the common
    matrix line -- the run passes (the hand line 1e-12 failed it after the run). #581's momentum row (1.44e-12 at
    4096 steps) is 0.027 of the common steps line (F #593 7481013365: the factor 100, as the matrix form): the run
    passes the check, with a factor 3.7 to spare under the 1/10."""
    good, t = RL.precheck({"uniform": (RL.Line("matrix", ratio=1e6, n=32), 3e-8)})
    assert good and t["uniform"]["ratio"] < 0.02
    good, t = RL.precheck({"momentum": (RL.Line("steps", nsteps=4096), 1.44e-12)})
    assert good and t["momentum"]["ratio"] == pytest.approx(1.44e-12 / (100 * 1.3e-16 * 4096))   # 0.027 (F #593)


def test_c_593_refusals():
    """C #593 7480914589: a signed value, an infinite line and an empty check do not pass."""
    L = RL.Line("matrix", ratio=10.0, n=32)
    with pytest.raises(ValueError):
        RL.ok(L, -1.0)
    with pytest.raises(ValueError):
        RL.precheck({"x": (L, -1e-3)})
    with pytest.raises(ValueError):
        RL.ok(L, float("nan"))
    with pytest.raises(ValueError):
        RL.Line("matrix", ratio=float("inf"), n=32)
    with pytest.raises(ValueError):
        RL.Line("steps", nsteps=10 ** 400)
    assert RL.precheck({}) == (False, {})
    assert RL.ok(L, 0.0)                                  # max(0, norm - 1) of a non-growing map


def test_e_593_edges():
    """E #593: n = 0, the boundaries (equality passes), the table's value and the line's arguments."""
    with pytest.raises(ValueError):
        RL.Line("matrix", ratio=10.0, n=0)
    L = RL.Line("matrix", ratio=1e6, n=32)
    assert RL.ok(L, L.value) and not RL.ok(L, np.nextafter(L.value, np.inf))
    good, t = RL.precheck({"q": (L, 0.1 * L.value)})
    assert good                                            # value / line == 1/10 passes
    good, _ = RL.precheck({"q": (L, np.nextafter(0.1 * L.value, np.inf))})
    assert not good
    _, t = RL.precheck({"q": (L, 2.5e-8)})
    assert t["q"]["value"] == 2.5e-8 and t["q"]["line"] == {"form": "matrix", "args": {"ratio": 1e6, "n": 32},
                                                             "value": L.value}
    S = RL.Line("steps", nsteps=4096)
    assert S.to_json()["args"] == {"nsteps": 4096}
